-- CreateEnum
CREATE TYPE "AttachmentApprovalStatus" AS ENUM ('PENDING', 'APPROVED', 'REJECTED');

-- AlterTable
ALTER TABLE "Attachment" ADD COLUMN     "approvalStatus" "AttachmentApprovalStatus" NOT NULL DEFAULT 'PENDING',
ADD COLUMN     "approvedAt" TIMESTAMP(3),
ADD COLUMN     "approvedStoragePath" TEXT;
