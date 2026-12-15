import path from "node:path";

const BACKEND_ROOT = path.resolve(process.cwd());

function parseRedisEnv() {
  const redisUrl = process.env.REDIS_URL?.trim();
  if (redisUrl) {
    const parsed = new URL(redisUrl);
    const dbNum =
      parsed.pathname && parsed.pathname.length > 1
        ? Number(parsed.pathname.slice(1))
        : undefined;
    return {
      redisUrl,
      redisHost: parsed.hostname || "127.0.0.1",
      redisPort: parsed.port ? Number(parsed.port) : 6379,
      redisUsername: parsed.username ? decodeURIComponent(parsed.username) : undefined,
      redisPassword: parsed.password ? decodeURIComponent(parsed.password) : undefined,
      redisDb: Number.isInteger(dbNum) ? dbNum : undefined,
      redisTls: parsed.protocol === "rediss:",
    };
  }
  return {
    redisUrl: undefined,
    redisHost: process.env.REDIS_HOST || "127.0.0.1",
    redisPort: Number(process.env.REDIS_PORT || 6379),
    redisUsername: process.env.REDIS_USERNAME || undefined,
    redisPassword: process.env.REDIS_PASSWORD || undefined,
    redisDb: process.env.REDIS_DB ? Number(process.env.REDIS_DB) : undefined,
    redisTls: false,
  };
}

const redisConfig = parseRedisEnv();

export const env = {
  nodeEnv: process.env.NODE_ENV || "development",
  port: Number(process.env.PORT || 3000),
  frontendUrl: process.env.FRONTEND_URL || process.env.FRONTEND_ORIGIN || "http://localhost:5173",
  storageRoot: path.resolve(process.env.STORAGE_ROOT || path.join(BACKEND_ROOT, "storage")),
  clamscanPath:
    process.env.CLAMSCAN_PATH || "C:\\Program Files\\ClamAV\\clamscan.exe",
  pythonBin:
    process.env.PYTHON_BIN ||
    path.join(
      BACKEND_ROOT,
      "src",
      "python",
      "document-processing",
      "venv",
      "Scripts",
      "python.exe"
    ),
  pythonMainScript: path.join(
    BACKEND_ROOT,
    "src",
    "python",
    "document-processing",
    "main.py"
  ),
  ...redisConfig,
  answerProvider: (process.env.ANSWER_PROVIDER || "ollama").toLowerCase(),
  verificationProvider: (
    process.env.VERIFICATION_PROVIDER || "ollama"
  ).toLowerCase(),
  rerankProvider: (process.env.RERANK_PROVIDER || "fastembed").toLowerCase(),
  localRerankerUrl:
    process.env.LOCAL_RERANKER_URL || "http://127.0.0.1:8001",
  localRerankerTimeoutMs: Number(
    process.env.LOCAL_RERANKER_TIMEOUT_MS || 15000
  ),
  qaDefaultMaxContextChunks: Number(
    process.env.QA_DEFAULT_MAX_CONTEXT_CHUNKS || 3
  ),
  ollamaQwen35Model:
    process.env.OLLAMA_QWEN35_MODEL || "qwen3.5:4b",
  ollamaVerificationTimeoutMs: Number(
    process.env.OLLAMA_VERIFICATION_TIMEOUT_MS ||
      process.env.OLLAMA_QWEN35_TIMEOUT_MS ||
      600000
  ),
  embeddingProvider: (process.env.EMBEDDING_PROVIDER || "gemini").toLowerCase(),
  ollamaUrl: process.env.OLLAMA_URL || "http://localhost:11434",
  ollamaEmbeddingModel:
    process.env.OLLAMA_EMBEDDING_MODEL || "nomic-embed-text",
  ollamaEmbeddingDimensions: Number(
    process.env.OLLAMA_EMBEDDING_DIMENSIONS || 768
  ),
  ollamaEmbeddingBatchSize: Number(
    process.env.OLLAMA_EMBEDDING_BATCH_SIZE || 5
  ),
  ollamaEmbeddingTimeoutMs: Number(
    process.env.OLLAMA_EMBEDDING_TIMEOUT_MS || 60000
  ),
  geminiEmbeddingModel:
    process.env.GEMINI_EMBEDDING_MODEL || "gemini-embedding-001",
  geminiEmbeddingDimensions: Number(
    process.env.GEMINI_EMBEDDING_DIMENSIONS || 768
  ),
  geminiGenerationModel:
    process.env.GEMINI_GENERATION_MODEL || "gemini-3.8-flash",
};
