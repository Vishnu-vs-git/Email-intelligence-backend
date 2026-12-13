import "dotenv/config";
import prisma from "../src/config/database.js";
import {
  DEFAULT_MIGRATION_BATCH_SIZE,
  FULL_CORPUS_MIGRATION_TARGETS,
  runCorpusGeminiToOllamaMigration,
  TARGET_OLLAMA_MODEL,
} from "../src/services/embedding/embedding-migration.service.js";

function parseArgs(argv: string[]) {
  const docArg = argv.find((a) => a.startsWith("--document-id="));
  const documentId = docArg
    ? docArg.slice("--document-id=".length).trim()
    : "";
  const confirmMigrate = argv.includes("--confirm-migrate");
  return { documentId, confirmMigrate };
}

async function main() {
  const { documentId, confirmMigrate } = parseArgs(process.argv.slice(2));

  const targets = documentId
    ? FULL_CORPUS_MIGRATION_TARGETS.filter((t) => t.documentId === documentId)
    : FULL_CORPUS_MIGRATION_TARGETS;

  if (targets.length === 0) {
    throw new Error(
      `Unsupported --document-id="${documentId}". Supported targets: ${FULL_CORPUS_MIGRATION_TARGETS.map(
        (t) => `${t.label ?? t.documentId} (${t.documentId})`
      ).join(", ")}`
    );
  }

  if (!confirmMigrate) {
    throw new Error(
      "Explicit confirmation required: pass --confirm-migrate to execute the Gemini-to-Ollama migration."
    );
  }

  const totalExpected = targets.reduce((s, t) => s + t.expectedChunkCount, 0);
  console.log(
    `Starting Gemini -> Ollama (${TARGET_OLLAMA_MODEL}) migration across ${targets.length} document(s), ${totalExpected} total chunk(s)...`
  );

  const corpusStats = await runCorpusGeminiToOllamaMigration({
    targets,
    batchSize: DEFAULT_MIGRATION_BATCH_SIZE,
    model: TARGET_OLLAMA_MODEL,
    onProgress: (p) => {
      if (p.batchesProcessed % 10 === 0 || p.remaining === 0) {
        console.log(
          `[Migration progress] doc=${p.documentId} batch=${p.batchesProcessed} succeeded=${p.succeeded}/${p.pendingToMigrate} skipped=${p.skippedAlreadyMigrated} remaining=${p.remaining}`
        );
      }
    },
  });

  console.log(JSON.stringify({ status: "COMPLETED", stats: corpusStats }, null, 2));
}

main()
  .catch((err) => {
    const partialCorpus = (err as Error & { corpusStats?: unknown })?.corpusStats;
    if (partialCorpus) {
      console.error(
        "Partial migration stats before safe halt:",
        JSON.stringify(partialCorpus, null, 2)
      );
    }
    console.error("Migration halted:", err instanceof Error ? err.message : err);
    process.exitCode = 1;
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
