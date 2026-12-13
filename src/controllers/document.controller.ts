import type { Request, Response, NextFunction } from "express";
import prisma from "../config/database.js";
import { isRedisAvailable } from "../config/redis.js";
import { enqueueDocumentExtraction } from "../queues/document.queue.js";
import { processApprovedAttachmentDocument } from "../services/document/document-processing.service.js";

export async function listDocumentsController(
  _req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const documents = await prisma.document.findMany({
      orderBy: { createdAt: "desc" },
      include: {
        attachment: {
          select: {
            id: true,
            emailId: true,
            scanStatus: true,
            approvalStatus: true,
            approvedAt: true,
          },
        },
        _count: {
          select: {
            pages: true,
            tables: true,
            charts: true,
            images: true,
            jobs: true,
          },
        },
      },
    });

    res.status(200).json({ success: true, data: documents });
  } catch (error) {
    next(error);
  }
}

export async function getDocumentByIdController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const id = String(req.params.id);
    const document = await prisma.document.findUnique({
      where: { id },
      include: {
        attachment: {
          select: {
            id: true,
            emailId: true,
            originalName: true,
            mimeType: true,
            scanStatus: true,
            approvalStatus: true,
            approvedAt: true,
          },
        },
        pages: {
          orderBy: { pageNumber: "asc" },
          select: {
            id: true,
            pageNumber: true,
            printedPageNumber: true,
            classification: true,
            classificationConf: true,
            extractionMethod: true,
            extractionConfidence: true,
            extractionStatus: true,
            extractionError: true,
            _count: {
              select: {
                chunks: true,
                tables: true,
                charts: true,
                images: true,
              },
            },
          },
        },
      },
    });

    if (!document) {
      res.status(404).json({ success: false, message: "Document not found." });
      return;
    }

    res.status(200).json({ success: true, data: document });
  } catch (error) {
    next(error);
  }
}

export async function getDocumentStatusController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const id = String(req.params.id);
    const document = await prisma.document.findUnique({
      where: { id },
      select: {
        id: true,
        originalName: true,
        status: true,
        pageCount: true,
        processingError: true,
        processedAt: true,
        updatedAt: true,
      },
    });

    if (!document) {
      res.status(404).json({ success: false, message: "Document not found." });
      return;
    }

    const [pageStats, chunkStats, jobs] = await Promise.all([
      prisma.documentPage.groupBy({
        by: ["extractionStatus"],
        where: { documentId: id },
        _count: { _all: true },
      }),
      prisma.documentChunk.groupBy({
        by: ["embeddingStatus"],
        where: { documentPage: { documentId: id } },
        _count: { _all: true },
      }),
      prisma.processingJob.findMany({
        where: { documentId: id },
        orderBy: { createdAt: "desc" },
        take: 10,
      }),
    ]);

    res.status(200).json({
      success: true,
      data: {
        ...document,
        pageStats,
        chunkStats,
        jobs,
      },
    });
  } catch (error) {
    next(error);
  }
}

export async function getDocumentExtractionController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const id = String(req.params.id);
    const document = await prisma.document.findUnique({
      where: { id },
      select: { id: true, originalName: true, status: true, pageCount: true, metadata: true },
    });

    if (!document) {
      res.status(404).json({ success: false, message: "Document not found." });
      return;
    }

    const [pages, tables, charts, images] = await Promise.all([
      prisma.documentPage.findMany({
        where: { documentId: id },
        orderBy: { pageNumber: "asc" },
      }),
      prisma.extractedTable.findMany({
        where: { documentId: id },
        orderBy: { pageNumber: "asc" },
        include: {
          rows: { orderBy: { rowNumber: "asc" } },
        },
      }),
      prisma.extractedChart.findMany({
        where: { documentId: id },
        orderBy: { pageNumber: "asc" },
      }),
      prisma.extractedImage.findMany({
        where: { documentId: id },
        orderBy: { pageNumber: "asc" },
      }),
    ]);

    res.status(200).json({
      success: true,
      data: {
        document,
        pages,
        tables,
        charts,
        images,
      },
    });
  } catch (error) {
    next(error);
  }
}

export async function retryDocumentProcessingController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const id = String(req.params.id);
    const pages =
      typeof req.body?.pages === "string" ? req.body.pages : undefined;
    const forceSync = req.query.sync === "true";

    const document = await prisma.document.findUnique({
      where: { id },
      include: {
        attachments: {
          where: { approvalStatus: "APPROVED" },
          orderBy: { createdAt: "asc" },
          take: 1,
          select: { id: true },
        },
      },
    });
    if (!document) {
      res.status(404).json({ success: false, message: "Document not found." });
      return;
    }

    const effectiveAttachmentId =
      document.attachmentId ?? document.attachments[0]?.id ?? null;

    if (!effectiveAttachmentId) {
      res.status(422).json({
        success: false,
        message: "Document has no linked approved attachment to reprocess.",
      });
      return;
    }

    if (!forceSync && (await isRedisAvailable())) {
      const queued = await enqueueDocumentExtraction({
        attachmentId: effectiveAttachmentId,
        documentId: document.id,
        pages,
      });
      res.status(202).json({
        success: true,
        message: "Document retry job queued.",
        data: { mode: "bullmq", ...queued },
      });
      return;
    }

    const result = await processApprovedAttachmentDocument(effectiveAttachmentId, {
      pages,
    });
    res.status(200).json({
      success: true,
      message: "Document reprocessed successfully.",
      data: { mode: "synchronous", ...result },
    });
  } catch (error) {
    next(error);
  }
}
