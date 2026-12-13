import Redis, { type RedisOptions } from "ioredis";
import { env } from "./env.js";

export function getRedisConnectionOptions(): RedisOptions {
  const forceIpv4 =
    env.redisHost === "localhost" || env.redisHost === "127.0.0.1";
  return {
    host: env.redisHost,
    port: env.redisPort,
    username: env.redisUsername,
    password: env.redisPassword,
    db: env.redisDb,
    ...(env.redisTls ? { tls: {} } : {}),
    ...(forceIpv4 ? { family: 4 } : {}),
    maxRetriesPerRequest: null,
    enableReadyCheck: false,
  };
}

export function createRedisClient(): Redis {
  return new Redis(getRedisConnectionOptions());
}

export async function isRedisAvailable(timeoutMs: number = 1500): Promise<boolean> {
  const base = getRedisConnectionOptions();
  const client = new Redis({
    ...base,
    maxRetriesPerRequest: 1,
    connectTimeout: timeoutMs,
    lazyConnect: true,
    retryStrategy: () => null,
  });

  client.on("error", () => {
    // Handled cleanly via false return.
  });

  try {
    await client.connect();
    const pong = await client.ping();
    return pong === "PONG";
  } catch {
    return false;
  } finally {
    await client.quit().catch(() => {});
  }
}
