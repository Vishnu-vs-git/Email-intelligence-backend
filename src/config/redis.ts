import Redis, { type RedisOptions } from "ioredis";
import { env } from "./env.js";

export function getRedisConnectionOptions(): RedisOptions {
  return {
    host: env.redisHost,
    port: env.redisPort,
    password: env.redisPassword,
    maxRetriesPerRequest: null,
    enableReadyCheck: false,
  };
}

export function createRedisClient(): Redis {
  return new Redis(getRedisConnectionOptions());
}

export async function isRedisAvailable(timeoutMs: number = 1500): Promise<boolean> {
  const client = new Redis({
    host: env.redisHost,
    port: env.redisPort,
    password: env.redisPassword,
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
