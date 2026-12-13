import { randomUUID } from "node:crypto";
import Redis from "ioredis";
import { getRedisConnectionOptions } from "../../config/redis.js";

export const DOCUMENT_LOCK_KEY_PREFIX = "embed:doc-lock:";
export const RETRIEVAL_PAUSE_GLOBAL_KEY = "embed:migration-paused:global";
export const RETRIEVAL_PAUSE_DOC_PREFIX = "embed:migration-paused:doc:";

const DEFAULT_LOCK_TTL_MS = 300_000;
const LOCK_RENEW_INTERVAL_MS = 60_000;

const RELEASE_LOCK_KEY_LUA = `
if redis.call("get", KEYS[1]) == ARGV[1] then
  return redis.call("del", KEYS[1])
end
return 0
`;

export class MigrationLockError extends Error {
  readonly documentId: string;

  constructor(documentId: string, message?: string) {
    super(
      message ??
        `Could not acquire strict Redis migration lock for document ${documentId}`
    );
    this.name = "MigrationLockError";
    this.documentId = documentId;
  }
}

export interface RetrievalPauseState {
  paused: boolean;
  reason?: string;
}

function createShortTimeoutRedisClient(timeoutMs = 500): Redis {
  const client = new Redis({
    ...getRedisConnectionOptions(),
    maxRetriesPerRequest: 1,
    connectTimeout: timeoutMs,
    lazyConnect: true,
    retryStrategy: () => null,
  });
  client.on("error", () => {
    // Handled explicitly by callers.
  });
  return client;
}

export async function isRetrievalPausedByMigration(
  documentId?: string
): Promise<RetrievalPauseState> {
  if (
    String(process.env.RETRIEVAL_PAUSED || "")
      .trim()
      .toLowerCase() === "true"
  ) {
    return {
      paused: true,
      reason: "Semantic retrieval is paused (RETRIEVAL_PAUSED=true).",
    };
  }

  const client = createShortTimeoutRedisClient(400);
  try {
    await client.connect();
    const keys = [RETRIEVAL_PAUSE_GLOBAL_KEY];
    if (documentId) {
      keys.push(`${RETRIEVAL_PAUSE_DOC_PREFIX}${documentId}`);
    }
    const values = await client.mget(...keys);
    const activeReason = values.find((v) => typeof v === "string" && v.length > 0);
    if (activeReason) {
      return {
        paused: true,
        reason: activeReason,
      };
    }
    return { paused: false };
  } catch {
    // If Redis is unreachable, DB provider-consistency checks in vector-search still guard mixed vectors.
    return { paused: false };
  } finally {
    await client.quit().catch(() => {});
  }
}

/**
 * Acquires shared per-document worker locks (`embed:doc-lock:<documentId>`)
 * for all target documents plus the semantic-retrieval pause flags in Redis.
 * Fails strictly if Redis is unavailable so unguarded competing runs cannot happen.
 */
export async function acquireStrictMigrationLocks(
  documentIds: string[],
  options: {
    ttlMs?: number;
    pauseReason?: string;
    redisClientFactory?: () => Redis;
  } = {}
): Promise<() => Promise<void>> {
  const sortedIds = Array.from(new Set(documentIds.filter(Boolean))).sort();
  if (sortedIds.length === 0) {
    throw new Error("At least one documentId is required to acquire migration locks");
  }

  const primaryDocId = sortedIds[0];
  const ttlMs = options.ttlMs ?? DEFAULT_LOCK_TTL_MS;
  const token = `migration:${randomUUID()}`;
  const pausePayload = JSON.stringify({
    token,
    documentIds: sortedIds,
    reason:
      options.pauseReason ??
      "Semantic retrieval is temporarily paused while document embeddings are being migrated.",
    startedAt: new Date().toISOString(),
  });

  const client = options.redisClientFactory
    ? options.redisClientFactory()
    : createShortTimeoutRedisClient(1500);

  const acquiredLockKeys: string[] = [];
  const docPauseKeys: string[] = [];

  try {
    await client.connect();
    const pong = await client.ping();
    if (pong !== "PONG") {
      throw new MigrationLockError(
        primaryDocId,
        `Unexpected Redis PING response during migration lock acquisition: ${pong}`
      );
    }

    for (const docId of sortedIds) {
      const docLockKey = `${DOCUMENT_LOCK_KEY_PREFIX}${docId}`;
      const acquired = await client.set(docLockKey, token, "PX", ttlMs, "NX");
      if (acquired !== "OK") {
        throw new MigrationLockError(
          docId,
          `Document ${docId} is already locked in Redis (${docLockKey}); another worker or migration is active.`
        );
      }
      acquiredLockKeys.push(docLockKey);
    }

    await client.set(RETRIEVAL_PAUSE_GLOBAL_KEY, pausePayload, "PX", ttlMs);
    for (const docId of sortedIds) {
      const pauseKey = `${RETRIEVAL_PAUSE_DOC_PREFIX}${docId}`;
      await client.set(pauseKey, pausePayload, "PX", ttlMs);
      docPauseKeys.push(pauseKey);
    }
  } catch (error) {
    for (const lockKey of acquiredLockKeys) {
      await client.eval(RELEASE_LOCK_KEY_LUA, 1, lockKey, token).catch(() => {});
    }
    await client.quit().catch(() => {});
    if (error instanceof MigrationLockError) {
      throw error;
    }
    throw new MigrationLockError(
      primaryDocId,
      `Redis is required for safe migration locking and retrieval pause, but connection failed: ${
        error instanceof Error ? error.message : String(error)
      }`
    );
  }

  const renewTimer = setInterval(() => {
    for (const lockKey of acquiredLockKeys) {
      client
        .eval(
          `if redis.call("get", KEYS[1]) == ARGV[1] then return redis.call("pexpire", KEYS[1], ARGV[2]) end return 0`,
          1,
          lockKey,
          token,
          String(ttlMs)
        )
        .catch(() => {});
    }
    for (const pauseKey of [RETRIEVAL_PAUSE_GLOBAL_KEY, ...docPauseKeys]) {
      client
        .eval(
          `if redis.call("get", KEYS[1]) == ARGV[1] then return redis.call("pexpire", KEYS[1], ARGV[2]) end return 0`,
          1,
          pauseKey,
          pausePayload,
          String(ttlMs)
        )
        .catch(() => {});
    }
  }, LOCK_RENEW_INTERVAL_MS);
  renewTimer.unref();

  let released = false;
  return async () => {
    if (released) return;
    released = true;
    clearInterval(renewTimer);
    try {
      for (const lockKey of acquiredLockKeys) {
        await client
          .eval(RELEASE_LOCK_KEY_LUA, 1, lockKey, token)
          .catch(() => {});
      }
      for (const pauseKey of [RETRIEVAL_PAUSE_GLOBAL_KEY, ...docPauseKeys]) {
        await client
          .eval(RELEASE_LOCK_KEY_LUA, 1, pauseKey, pausePayload)
          .catch(() => {});
      }
    } finally {
      await client.quit().catch(() => {});
    }
  };
}

export async function acquireStrictDocumentMigrationLock(
  documentId: string,
  options: {
    ttlMs?: number;
    pauseReason?: string;
    redisClientFactory?: () => Redis;
  } = {}
): Promise<() => Promise<void>> {
  return acquireStrictMigrationLocks([documentId], options);
}
