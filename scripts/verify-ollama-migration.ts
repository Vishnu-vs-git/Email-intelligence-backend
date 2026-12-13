import "dotenv/config";
import prisma from "../src/config/database.js";
import {
  FULL_CORPUS_MIGRATION_TARGETS,
  verifyCorpusOllamaMigration,
  verifyOllamaMigration,
} from "../src/services/embedding/embedding-migration.service.js";

function parseArgs(argv: string[]) {
  const docArg = argv.find((a) => a.startsWith("--document-id="));
  const documentId = docArg
    ? docArg.slice("--document-id=".length).trim()
    : "";
  return { documentId };
}

async function main() {
  const { documentId } = parseArgs(process.argv.slice(2));

  if (documentId) {
    const match = FULL_CORPUS_MIGRATION_TARGETS.find(
      (t) => t.documentId === documentId
    );
    if (!match) {
      throw new Error(`Unknown target documentId: ${documentId}`);
    }
    const report = await verifyOllamaMigration(
      match.documentId,
      match.expectedChunkCount,
      match.requireCompletedPages ?? true
    );
    console.log(JSON.stringify(report, null, 2));
    if (!report.passed) {
      process.exitCode = 1;
    }
    return;
  }

  const corpusReport = await verifyCorpusOllamaMigration(
    FULL_CORPUS_MIGRATION_TARGETS
  );
  console.log(JSON.stringify(corpusReport, null, 2));
  if (!corpusReport.passed) {
    process.exitCode = 1;
  }
}

main()
  .catch((err) => {
    console.error("Migration verification failed:", err);
    process.exitCode = 1;
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
