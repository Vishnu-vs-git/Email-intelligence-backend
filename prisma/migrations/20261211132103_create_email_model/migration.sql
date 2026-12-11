-- CreateTable
CREATE TABLE "Email" (
    "id" UUID NOT NULL,
    "originalName" TEXT NOT NULL,
    "storagePath" TEXT NOT NULL,
    "fileHash" TEXT NOT NULL,
    "subject" TEXT,
    "from" TEXT,
    "to" TEXT[],
    "receivedAt" TIMESTAMP(3),
    "status" TEXT NOT NULL DEFAULT 'UPLOADED',
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,

    CONSTRAINT "Email_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "Email_fileHash_key" ON "Email"("fileHash");
