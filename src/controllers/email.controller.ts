import type { Request, Response, NextFunction } from "express";
import prisma from "../config/database.js";
import { isRedisAvailable } from "../config/redis.js";
import { getAuthenticatedActor } from "../middlewares/auth.middleware.js";
import { enqueueEmailProcessing } from "../queues/email.queue.js";
import { deleteEmailSafely } from "../repositories/document.repository.js";
import { processEmailEndToEnd } from "../services/document/document-processing.service.js";
import {
  uploadEmlFile,
  uploadMultipleEmlFiles,
} from "../services/email/email-upload.service.js";

function collectUploadedEmlFiles(req: Request): Express.Multer.File[] {
  if (req.file) {
    return [req.file];
  }
  if (Array.isArray(req.files)) {
    return req.files;
  }
  if (req.files && typeof req.files === "object") {
    const emailFiles = req.files["email"] ?? [];
    const emailsFiles = req.files["emails"] ?? [];
    return [...emailFiles, ...emailsFiles];
  }
  return [];
}

export async function uploadEmlController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const actor = getAuthenticatedActor(req);
    const files = collectUploadedEmlFiles(req);

    if (files.length === 0) {
      res.status(400).json({
        success: false,
        message: "Please upload one or more EML files.",
      });
      return;
    }

    const autoProcess =
      req.query.autoProcess === "true" || req.body?.autoProcess === "true";

    if (files.length === 1 && req.file) {
      const result = await uploadEmlFile(files[0], { actor });
      let queuedJob: unknown = null;
      if (autoProcess && result.scanStatus === "CLEAN" && (await isRedisAvailable())) {
        queuedJob = await enqueueEmailProcessing({
          emailId: result.id,
          asyncFanOut: true,
        });
      }

      res.status(201).json({
        success: true,
        message: result.deduplicated
          ? "Duplicate EML upload linked to existing canonical email."
          : "EML file uploaded successfully.",
        data: queuedJob ? { ...result, queuedJob } : result,
      });
      return;
    }

    const batchResult = await uploadMultipleEmlFiles(files, { actor });

    const queuedJobs: Array<{ emailId: string; jobId?: string; idempotencyKey: string }> = [];
    if (autoProcess && (await isRedisAvailable())) {
      const seenEmailIds = new Set<string>();
      for (const item of batchResult.items) {
        if (
          item.success &&
          item.result &&
          item.result.scanStatus === "CLEAN" &&
          !seenEmailIds.has(item.result.id)
        ) {
          seenEmailIds.add(item.result.id);
          const queued = await enqueueEmailProcessing({
            emailId: item.result.id,
            asyncFanOut: true,
          });
          queuedJobs.push({ emailId: item.result.id, ...queued });
        }
      }
    }

    const statusCode =
      batchResult.succeededCount === 0
        ? 422
        : batchResult.failedCount > 0
          ? 207
          : 201;

    res.status(statusCode).json({
      success: batchResult.succeededCount > 0,
      message:
        batchResult.failedCount > 0
          ? "Batch EML upload completed with partial failures."
          : "EML files uploaded successfully.",
      data: autoProcess ? { ...batchResult, queuedJobs } : batchResult,
    });
  } catch (error) {
    next(error);
  }
}

export async function listEmailsController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const actor = getAuthenticatedActor(req);
    const emails = await prisma.email.findMany({
      where: { tenantId: actor.tenantId, ownerId: actor.ownerId },
      orderBy: { createdAt: "desc" },
      include: {
        uploadOccurrences: {
          orderBy: { createdAt: "desc" },
          select: {
            id: true,
            batchId: true,
            uploadedFilename: true,
            deduplicated: true,
            createdAt: true,
          },
        },
        attachments: {
          orderBy: { attachmentIndex: "asc" },
          select: {
            id: true,
            attachmentIndex: true,
            originalName: true,
            mimeType: true,
            detectedMimeType: true,
            contentDisposition: true,
            isPdf: true,
            fileSize: true,
            fileHash: true,
            scanStatus: true,
            approvalStatus: true,
            documentId: true,
            document: {
              select: { id: true, status: true, pageCount: true },
            },
          },
        },
      },
    });

    const data = emails.map((email) => ({
      ...email,
      attachments: email.attachments.map((att) => ({
        ...att,
        fileSize: Number(att.fileSize),
      })),
    }));

    res.status(200).json({ success: true, data });
  } catch (error) {
    next(error);
  }
}

export async function getEmailByIdController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const actor = getAuthenticatedActor(req);
    const emailId = String(req.params.id);
    const email = await prisma.email.findFirst({
      where: { id: emailId, tenantId: actor.tenantId, ownerId: actor.ownerId },
      include: {
        uploadOccurrences: {
          orderBy: { createdAt: "desc" },
        },
        attachments: {
          orderBy: { attachmentIndex: "asc" },
          include: {
            document: {
              select: { id: true, status: true, pageCount: true, processedAt: true },
            },
          },
        },
      },
    });

    if (!email) {
      res.status(404).json({ success: false, message: "Email record not found." });
      return;
    }

    res.status(200).json({
      success: true,
      data: {
        ...email,
        uploadOccurrences: email.uploadOccurrences.map((occ) => ({
          ...occ,
          fileSize: Number(occ.fileSize),
        })),
        attachments: email.attachments.map((att) => ({
          ...att,
          fileSize: Number(att.fileSize),
        })),
      },
    });
  } catch (error) {
    next(error);
  }
}

export async function processEmailController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const actor = getAuthenticatedActor(req);
    const emailId = String(req.params.id);
    const email = await prisma.email.findFirst({
      where: { id: emailId, tenantId: actor.tenantId, ownerId: actor.ownerId },
      select: { id: true },
    });
    if (!email) {
      res.status(404).json({ success: false, message: "Email record not found." });
      return;
    }

    const pages =
      typeof req.body?.pages === "string" ? req.body.pages : undefined;
    const forceSync = req.query.sync === "true";

    if (!forceSync && (await isRedisAvailable())) {
      const queued = await enqueueEmailProcessing({
        emailId,
        pages,
        asyncFanOut: true,
      });
      res.status(202).json({
        success: true,
        message: "Email processing job queued.",
        data: { mode: "bullmq", ...queued },
      });
      return;
    }

    const result = await processEmailEndToEnd(emailId, { pages });
    res.status(200).json({
      success: true,
      message: "Email processed successfully.",
      data: { mode: "synchronous", ...result },
    });
  } catch (error) {
    next(error);
  }
}

export async function deleteEmailController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const actor = getAuthenticatedActor(req);
    const emailId = String(req.params.id);
    const result = await deleteEmailSafely(emailId, actor);
    res.status(200).json({
      success: true,
      message: "Email deleted safely.",
      data: result,
    });
  } catch (error) {
    next(error);
  }
}
