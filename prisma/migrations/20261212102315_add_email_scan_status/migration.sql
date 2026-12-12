-- CreateEnum
CREATE TYPE "EmailScanStatus" AS ENUM ('PENDING', 'SCANNING', 'CLEAN', 'INFECTED', 'ERROR');

-- AlterTable
ALTER TABLE "Email" ADD COLUMN     "scanResult" TEXT,
ADD COLUMN     "scanStatus" "EmailScanStatus" NOT NULL DEFAULT 'PENDING',
ADD COLUMN     "scannedAt" TIMESTAMP(3);
