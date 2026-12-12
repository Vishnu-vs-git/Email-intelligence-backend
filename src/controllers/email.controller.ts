import type { Request, Response, NextFunction } from "express";
import prisma from "../config/database.js";
import { isRedisAvailable } from "../config/redis.js";
import { enqueueEmailProcessing } from "../queues/email.queue.js";
import { processEmailEndToEnd } from "../services/document/document-processing.service.js";
import { uploadEmlFile } from "../services/email/email-upload.service.js";

export async function uploadEmlController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    if (!req.file) {
      res.status(400).json({
        success: false,
        message: "Please upload an EML file.",
      });
      return;
    }

    const result = await uploadEmlFile(req.file);

    res.status(201).json({
      success: true,
      message: "EML file uploaded successfully.",
      data: result,
    });
  } catch (error) {
    next(error);
  }
}

export async function listEmailsController(
  _req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const emails = await prisma.email.findMany({
      orderBy: { createdAt: "desc" },
      include: {
        attachments: {
          select: {
            id: true,
            originalName: true,
            mimeType: true,
            fileSize: true,
            scanStatus: true,
            approvalStatus: true,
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
    const emailId = String(req.params.id);
    const email = await prisma.email.findUnique({
      where: { id: emailId },
      include: {
        attachments: {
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
    const emailId = String(req.params.id);
    const pages =
      typeof req.body?.pages === "string" ? req.body.pages : undefined;
    const forceSync = req.query.sync === "true";

    if (!forceSync && (await isRedisAvailable())) {
      const queued = await enqueueEmailProcessing({ emailId, pages });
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
