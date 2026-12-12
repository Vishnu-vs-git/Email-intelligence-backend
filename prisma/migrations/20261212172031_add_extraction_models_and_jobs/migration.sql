-- CreateEnum
CREATE TYPE "ProcessingJobType" AS ENUM ('EMAIL_PROCESS', 'ATTACHMENT_SECURITY', 'PDF_EXTRACTION', 'EMBEDDING_GENERATION');

-- CreateEnum
CREATE TYPE "ProcessingJobStatus" AS ENUM ('QUEUED', 'RUNNING', 'COMPLETED', 'FAILED');

-- AlterTable
ALTER TABLE "Document" ADD COLUMN     "metadata" JSONB,
ADD COLUMN     "pageCount" INTEGER,
ADD COLUMN     "processedAt" TIMESTAMP(3),
ADD COLUMN     "processingError" TEXT;

-- AlterTable
ALTER TABLE "DocumentChunk" ADD COLUMN     "confidence" DOUBLE PRECISION,
ADD COLUMN     "contentHash" TEXT,
ADD COLUMN     "contentType" TEXT NOT NULL DEFAULT 'NARRATIVE',
ADD COLUMN     "extractionMethod" TEXT,
ADD COLUMN     "headingContext" TEXT,
ADD COLUMN     "metadata" JSONB,
ADD COLUMN     "sourceCoordinates" JSONB;

-- AlterTable
ALTER TABLE "DocumentPage" ADD COLUMN     "classification" TEXT[] DEFAULT ARRAY[]::TEXT[],
ADD COLUMN     "classificationConf" DOUBLE PRECISION,
ADD COLUMN     "classificationEvidence" JSONB,
ADD COLUMN     "extractionConfidence" DOUBLE PRECISION,
ADD COLUMN     "extractionMethod" TEXT,
ADD COLUMN     "height" DOUBLE PRECISION,
ADD COLUMN     "printedPageNumber" TEXT,
ADD COLUMN     "rotation" INTEGER,
ADD COLUMN     "structuredContent" JSONB,
ADD COLUMN     "width" DOUBLE PRECISION;

-- CreateTable
CREATE TABLE "ExtractedTable" (
    "id" UUID NOT NULL,
    "documentId" UUID NOT NULL,
    "documentPageId" UUID NOT NULL,
    "tableKey" TEXT NOT NULL,
    "pageNumber" INTEGER NOT NULL,
    "numColumns" INTEGER NOT NULL,
    "headerLines" JSONB,
    "columnBoundaries" JSONB,
    "noteColumnBand" JSONB,
    "tableYBounds" JSONB,
    "summary" JSONB,
    "reviewItems" JSONB,
    "extractionMethod" TEXT NOT NULL DEFAULT 'financial_table_pipeline',
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "ExtractedTable_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ExtractedTableRow" (
    "id" UUID NOT NULL,
    "tableId" UUID NOT NULL,
    "rowNumber" INTEGER NOT NULL,
    "yCoord" INTEGER NOT NULL,
    "description" TEXT NOT NULL,
    "notes" JSONB,
    "cells" JSONB NOT NULL,
    "unassignedTokens" JSONB,
    "validationStatus" TEXT NOT NULL,
    "validationIssues" JSONB,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "ExtractedTableRow_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ExtractedChart" (
    "id" UUID NOT NULL,
    "documentId" UUID NOT NULL,
    "documentPageId" UUID NOT NULL,
    "chartKey" TEXT NOT NULL,
    "pageNumber" INTEGER NOT NULL,
    "title" TEXT NOT NULL,
    "bbox" JSONB NOT NULL,
    "axisLabels" JSONB,
    "legendItems" JSONB,
    "dataLabels" JSONB,
    "rawText" TEXT,
    "imagePath" TEXT NOT NULL,
    "extractionMethod" TEXT NOT NULL,
    "confidence" DOUBLE PRECISION,
    "needsReview" BOOLEAN NOT NULL DEFAULT true,
    "reviewReason" TEXT,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "ExtractedChart_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ExtractedImage" (
    "id" UUID NOT NULL,
    "documentId" UUID NOT NULL,
    "documentPageId" UUID NOT NULL,
    "imageKey" TEXT NOT NULL,
    "pageNumber" INTEGER NOT NULL,
    "bbox" JSONB NOT NULL,
    "format" TEXT NOT NULL,
    "width" INTEGER NOT NULL,
    "height" INTEGER NOT NULL,
    "sha256" TEXT NOT NULL,
    "storagePath" TEXT NOT NULL,
    "extractionMethod" TEXT NOT NULL,
    "confidence" DOUBLE PRECISION,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "ExtractedImage_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ProcessingJob" (
    "id" UUID NOT NULL,
    "jobType" "ProcessingJobType" NOT NULL,
    "idempotencyKey" TEXT NOT NULL,
    "bullJobId" TEXT,
    "status" "ProcessingJobStatus" NOT NULL DEFAULT 'QUEUED',
    "attempts" INTEGER NOT NULL DEFAULT 0,
    "error" TEXT,
    "payload" JSONB,
    "result" JSONB,
    "emailId" UUID,
    "attachmentId" UUID,
    "documentId" UUID,
    "startedAt" TIMESTAMP(3),
    "completedAt" TIMESTAMP(3),
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "ProcessingJob_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "ExtractedTable_documentPageId_tableKey_key" ON "ExtractedTable"("documentPageId", "tableKey");

-- CreateIndex
CREATE UNIQUE INDEX "ExtractedTableRow_tableId_rowNumber_key" ON "ExtractedTableRow"("tableId", "rowNumber");

-- CreateIndex
CREATE UNIQUE INDEX "ExtractedChart_documentPageId_chartKey_key" ON "ExtractedChart"("documentPageId", "chartKey");

-- CreateIndex
CREATE UNIQUE INDEX "ExtractedImage_documentPageId_imageKey_key" ON "ExtractedImage"("documentPageId", "imageKey");

-- CreateIndex
CREATE UNIQUE INDEX "ProcessingJob_idempotencyKey_key" ON "ProcessingJob"("idempotencyKey");

-- AddForeignKey
ALTER TABLE "ExtractedTable" ADD CONSTRAINT "ExtractedTable_documentId_fkey" FOREIGN KEY ("documentId") REFERENCES "Document"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExtractedTable" ADD CONSTRAINT "ExtractedTable_documentPageId_fkey" FOREIGN KEY ("documentPageId") REFERENCES "DocumentPage"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExtractedTableRow" ADD CONSTRAINT "ExtractedTableRow_tableId_fkey" FOREIGN KEY ("tableId") REFERENCES "ExtractedTable"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExtractedChart" ADD CONSTRAINT "ExtractedChart_documentId_fkey" FOREIGN KEY ("documentId") REFERENCES "Document"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExtractedChart" ADD CONSTRAINT "ExtractedChart_documentPageId_fkey" FOREIGN KEY ("documentPageId") REFERENCES "DocumentPage"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExtractedImage" ADD CONSTRAINT "ExtractedImage_documentId_fkey" FOREIGN KEY ("documentId") REFERENCES "Document"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExtractedImage" ADD CONSTRAINT "ExtractedImage_documentPageId_fkey" FOREIGN KEY ("documentPageId") REFERENCES "DocumentPage"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ProcessingJob" ADD CONSTRAINT "ProcessingJob_documentId_fkey" FOREIGN KEY ("documentId") REFERENCES "Document"("id") ON DELETE SET NULL ON UPDATE CASCADE;
