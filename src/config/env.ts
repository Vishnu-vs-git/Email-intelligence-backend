import path from "node:path";

const BACKEND_ROOT = path.resolve(process.cwd());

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
  redisHost: process.env.REDIS_HOST || "127.0.0.1",
  redisPort: Number(process.env.REDIS_PORT || 6379),
  redisPassword: process.env.REDIS_PASSWORD || undefined,
  geminiEmbeddingModel:
    process.env.GEMINI_EMBEDDING_MODEL || "gemini-embedding-001",
  geminiEmbeddingDimensions: Number(
    process.env.GEMINI_EMBEDDING_DIMENSIONS || 768
  ),
  geminiGenerationModel:
    process.env.GEMINI_GENERATION_MODEL || "gemini-3.8-flash",
};
