-- STEP 1: Email ownership, metadata columns, default alignment, and scoped unique indexes
ALTER TABLE "Email"
  ADD COLUMN "tenantId" TEXT,
  ADD COLUMN "ownerId" TEXT,
  ADD COLUMN "messageId" TEXT,
  ADD COLUMN "cc" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
  ADD COLUMN "bcc" TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
  ADD COLUMN "bodyText" TEXT,
  ADD COLUMN "bodyHtml" TEXT,
  ADD COLUMN "mimeStructure" JSONB;

UPDATE "Email"
SET "tenantId" = 'legacy:unscoped',
    "ownerId" = 'legacy:unscoped'
WHERE "tenantId" IS NULL OR "ownerId" IS NULL;

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM "Email" WHERE "tenantId" IS NULL OR "ownerId" IS NULL) THEN
    RAISE EXCEPTION 'Email ownership backfill failed';
  END IF;
END $$;

ALTER TABLE "Email"
  ALTER COLUMN "tenantId" SET NOT NULL,
  ALTER COLUMN "ownerId" SET NOT NULL,
  ALTER COLUMN "to" SET DEFAULT ARRAY[]::TEXT[];

DROP INDEX IF EXISTS "Email_fileHash_key";
CREATE UNIQUE INDEX "Email_tenantId_ownerId_fileHash_key" ON "Email"("tenantId", "ownerId", "fileHash");
CREATE UNIQUE INDEX "Email_id_tenantId_ownerId_key" ON "Email"("id", "tenantId", "ownerId");
CREATE INDEX "Email_tenantId_ownerId_idx" ON "Email"("tenantId", "ownerId");

-- STEP 2: Add Attachment columns with attachmentIndex NULLABLE first and NO default
ALTER TABLE "Attachment"
  ADD COLUMN "tenantId" TEXT,
  ADD COLUMN "ownerId" TEXT,
  ADD COLUMN "attachmentIndex" INTEGER,
  ADD COLUMN "detectedMimeType" TEXT,
  ADD COLUMN "contentDisposition" TEXT,
  ADD COLUMN "contentId" TEXT,
  ADD COLUMN "isPdf" BOOLEAN NOT NULL DEFAULT false,
  ADD COLUMN "documentId" UUID,
  ADD COLUMN "documentTenantId" TEXT,
  ADD COLUMN "documentOwnerId" TEXT;

-- STEP 3: Backfill Attachment ownership and sequential 0-based attachmentIndex
WITH ranked AS (
  SELECT a."id",
         e."tenantId",
         e."ownerId",
         (ROW_NUMBER() OVER (PARTITION BY a."emailId" ORDER BY a."createdAt" ASC, a."id" ASC) - 1)::INTEGER AS idx
  FROM "Attachment" a
  JOIN "Email" e ON e."id" = a."emailId"
)
UPDATE "Attachment" a
SET "tenantId" = ranked."tenantId",
    "ownerId" = ranked."ownerId",
    "attachmentIndex" = ranked.idx
FROM ranked
WHERE a."id" = ranked."id";

-- STEP 4: Validate backfill before applying NOT NULL and unique constraints
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM "Attachment"
    WHERE "tenantId" IS NULL OR "ownerId" IS NULL OR "attachmentIndex" IS NULL
  ) THEN
    RAISE EXCEPTION 'Attachment backfill failed: NULL ownership or attachmentIndex remains';
  END IF;
  IF EXISTS (
    SELECT 1 FROM "Attachment"
    GROUP BY "emailId", "attachmentIndex"
    HAVING COUNT(*) > 1
  ) THEN
    RAISE EXCEPTION 'Validation failed: duplicate (emailId, attachmentIndex) detected';
  END IF;
END $$;

-- STEP 5: Enforce NOT NULL and create (emailId, attachmentIndex) unique index (NO DEFAULT on attachmentIndex)
ALTER TABLE "Attachment"
  ALTER COLUMN "tenantId" SET NOT NULL,
  ALTER COLUMN "ownerId" SET NOT NULL,
  ALTER COLUMN "attachmentIndex" SET NOT NULL;

DROP INDEX IF EXISTS "Attachment_emailId_fileHash_key";
CREATE UNIQUE INDEX "Attachment_emailId_attachmentIndex_key" ON "Attachment"("emailId", "attachmentIndex");
CREATE UNIQUE INDEX "Attachment_id_tenantId_ownerId_key" ON "Attachment"("id", "tenantId", "ownerId");
CREATE INDEX "Attachment_emailId_fileHash_idx" ON "Attachment"("emailId", "fileHash");
CREATE INDEX "Attachment_fileHash_idx" ON "Attachment"("fileHash");
CREATE INDEX "Attachment_documentId_idx" ON "Attachment"("documentId");
CREATE INDEX "Attachment_tenantId_ownerId_idx" ON "Attachment"("tenantId", "ownerId");

ALTER TABLE "Attachment" DROP CONSTRAINT "Attachment_emailId_fkey";
ALTER TABLE "Attachment"
  ADD CONSTRAINT "Attachment_emailId_tenantId_ownerId_fkey"
  FOREIGN KEY ("emailId", "tenantId", "ownerId")
  REFERENCES "Email"("id", "tenantId", "ownerId")
  ON DELETE CASCADE ON UPDATE CASCADE;

-- STEP 6: Document ownership, nullable originating attachment composite FK, and CHECK constraint
ALTER TABLE "Document"
  ADD COLUMN "tenantId" TEXT,
  ADD COLUMN "ownerId" TEXT,
  ADD COLUMN "attachmentTenantId" TEXT,
  ADD COLUMN "attachmentOwnerId" TEXT;

UPDATE "Document" d
SET "tenantId" = a."tenantId",
    "ownerId" = a."ownerId",
    "attachmentTenantId" = a."tenantId",
    "attachmentOwnerId" = a."ownerId"
FROM "Attachment" a
WHERE d."attachmentId" = a."id";

UPDATE "Document"
SET "tenantId" = 'legacy:unscoped',
    "ownerId" = 'legacy:unscoped'
WHERE "tenantId" IS NULL OR "ownerId" IS NULL;

DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM "Document" WHERE "tenantId" IS NULL OR "ownerId" IS NULL) THEN
    RAISE EXCEPTION 'Document ownership backfill failed';
  END IF;
  IF EXISTS (
    SELECT 1 FROM "Document"
    GROUP BY "tenantId", "ownerId", "fileHash"
    HAVING COUNT(*) > 1
  ) THEN
    RAISE EXCEPTION 'Validation failed: duplicate Document (tenantId, ownerId, fileHash)';
  END IF;
END $$;

ALTER TABLE "Document"
  ALTER COLUMN "tenantId" SET NOT NULL,
  ALTER COLUMN "ownerId" SET NOT NULL,
  ALTER COLUMN "attachmentId" DROP NOT NULL;

ALTER TABLE "Document" DROP CONSTRAINT "Document_attachmentId_fkey";
ALTER TABLE "Document"
  ADD CONSTRAINT "Document_attachmentId_attachmentTenantId_attachmentOwnerId_fkey"
  FOREIGN KEY ("attachmentId", "attachmentTenantId", "attachmentOwnerId")
  REFERENCES "Attachment"("id", "tenantId", "ownerId")
  ON DELETE SET NULL ON UPDATE CASCADE;

ALTER TABLE "Document"
  ADD CONSTRAINT "Document_attachment_scope_match_chk"
  CHECK (
    ("attachmentId" IS NULL AND "attachmentTenantId" IS NULL AND "attachmentOwnerId" IS NULL) OR
    ("attachmentId" IS NOT NULL AND "attachmentTenantId" = "tenantId" AND "attachmentOwnerId" = "ownerId")
  );

CREATE UNIQUE INDEX "Document_tenantId_ownerId_fileHash_key" ON "Document"("tenantId", "ownerId", "fileHash");
CREATE UNIQUE INDEX "Document_attachmentId_attachmentTenantId_attachmentOwnerId_key" ON "Document"("attachmentId", "attachmentTenantId", "attachmentOwnerId");
CREATE UNIQUE INDEX "Document_id_tenantId_ownerId_key" ON "Document"("id", "tenantId", "ownerId");
CREATE INDEX "Document_fileHash_idx" ON "Document"("fileHash");

-- STEP 7: Backfill Attachment.documentId / documentTenantId / documentOwnerId and enforce composite FK + CHECK
-- Leaves existing unverified rows at isPdf=false until actual bytes are verified on disk.
UPDATE "Attachment" a
SET "documentId" = d."id",
    "documentTenantId" = d."tenantId",
    "documentOwnerId" = d."ownerId"
FROM "Document" d
WHERE d."attachmentId" = a."id"
  AND a."documentId" IS NULL;

ALTER TABLE "Attachment"
  ADD CONSTRAINT "Attachment_documentId_documentTenantId_documentOwnerId_fkey"
  FOREIGN KEY ("documentId", "documentTenantId", "documentOwnerId")
  REFERENCES "Document"("id", "tenantId", "ownerId")
  ON DELETE SET NULL ON UPDATE CASCADE;

ALTER TABLE "Attachment"
  ADD CONSTRAINT "Attachment_document_scope_match_chk"
  CHECK (
    ("documentId" IS NULL AND "documentTenantId" IS NULL AND "documentOwnerId" IS NULL) OR
    ("documentId" IS NOT NULL AND "documentTenantId" = "tenantId" AND "documentOwnerId" = "ownerId")
  );

-- STEP 8: EmailUploadOccurrence table
CREATE TABLE "EmailUploadOccurrence" (
  "id" UUID NOT NULL,
  "emailId" UUID NOT NULL,
  "tenantId" TEXT NOT NULL,
  "ownerId" TEXT NOT NULL,
  "batchId" UUID,
  "uploadedFilename" TEXT NOT NULL,
  "declaredMimeType" TEXT,
  "fileSize" BIGINT NOT NULL,
  "fileHash" TEXT NOT NULL,
  "deduplicated" BOOLEAN NOT NULL DEFAULT false,
  "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT "EmailUploadOccurrence_pkey" PRIMARY KEY ("id"),
  CONSTRAINT "EmailUploadOccurrence_emailId_tenantId_ownerId_fkey"
    FOREIGN KEY ("emailId", "tenantId", "ownerId")
    REFERENCES "Email"("id", "tenantId", "ownerId")
    ON DELETE CASCADE ON UPDATE CASCADE
);

CREATE INDEX "EmailUploadOccurrence_emailId_idx" ON "EmailUploadOccurrence"("emailId");
CREATE INDEX "EmailUploadOccurrence_tenantId_ownerId_createdAt_idx" ON "EmailUploadOccurrence"("tenantId", "ownerId", "createdAt");
CREATE INDEX "EmailUploadOccurrence_batchId_idx" ON "EmailUploadOccurrence"("batchId");

-- STEP 9: ProcessingJob lookup indexes
CREATE INDEX "ProcessingJob_emailId_idx" ON "ProcessingJob"("emailId");
CREATE INDEX "ProcessingJob_attachmentId_idx" ON "ProcessingJob"("attachmentId");
CREATE INDEX "ProcessingJob_documentId_idx" ON "ProcessingJob"("documentId");
