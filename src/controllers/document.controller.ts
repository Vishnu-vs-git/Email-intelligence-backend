import { createReadStream } from "node:fs";
import { realpath, stat } from "node:fs/promises";
import path from "node:path";
import type { Request, Response, NextFunction } from "express";
import prisma from "../config/database.js";
import { isRedisAvailable } from "../config/redis.js";
import { resolveSafePath, STORAGE_PATHS } from "../config/storage.js";
import { getAuthenticatedActor } from "../middlewares/auth.middleware.js";
import { enqueueDocumentExtraction } from "../queues/document.queue.js";
import { processApprovedAttachmentDocument } from "../services/document/document-processing.service.js";
import { ApiError } from "../utils/api-error.js";

const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const IMAGE_MIME_BY_EXT: Record<string, string> = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".gif": "image/gif",
};

function assertValidDocumentId(rawId: unknown): string {
  const id = String(rawId ?? "").trim();
  if (!UUID_RE.test(id)) {
    throw new ApiError(400, "Invalid document ID.");
  }
  return id;
}

function sanitizeHeaderFilename(name: string): string {
  return name.replace(/["\\\r\n]/g, "_").trim() || "document.pdf";
}

function parseHttpByteRange(
  rangeHeader: string,
  fileSize: number
): { start: number; end: number } | "unsatisfiable" | "ignore" {
  const trimmed = rangeHeader.trim();
  if (!trimmed.toLowerCase().startsWith("bytes=")) {
    return "ignore";
  }
  const spec = trimmed.slice(6).trim();
  if (!spec || spec.includes(",")) {
    return "unsatisfiable";
  }

  const dashIdx = spec.indexOf("-");
  if (dashIdx === -1) {
    return "unsatisfiable";
  }

  const startStr = spec.slice(0, dashIdx).trim();
  const endStr = spec.slice(dashIdx + 1).trim();

  if (fileSize <= 0) {
    return "unsatisfiable";
  }

  if (startStr === "") {
    if (!/^\d+$/.test(endStr)) return "unsatisfiable";
    const suffixLen = Number(endStr);
    if (!Number.isSafeInteger(suffixLen) || suffixLen <= 0) {
      return "unsatisfiable";
    }
    const start = Math.max(0, fileSize - suffixLen);
    return { start, end: fileSize - 1 };
  }

  if (!/^\d+$/.test(startStr)) return "unsatisfiable";
  const start = Number(startStr);
  if (!Number.isSafeInteger(start) || start >= fileSize) {
    return "unsatisfiable";
  }

  if (endStr === "") {
    return { start, end: fileSize - 1 };
  }

  if (!/^\d+$/.test(endStr)) return "unsatisfiable";
  const parsedEnd = Number(endStr);
  if (!Number.isSafeInteger(parsedEnd) || parsedEnd < start) {
    return "unsatisfiable";
  }

  return { start, end: Math.min(parsedEnd, fileSize - 1) };
}

async function resolveVerifiedFileWithinRoot(
  allowedRoot: string,
  storedTarget: string
): Promise<{ safePath: string; size: number }> {
  let safePath: string;
  try {
    safePath = resolveSafePath(allowedRoot, storedTarget);
  } catch {
    throw new ApiError(403, "Security violation: file path escapes allowed root.");
  }

  const resolvedRootReal = await realpath(path.resolve(allowedRoot)).catch(
    () => path.resolve(allowedRoot)
  );

  let fileStat;
  let realFilePath: string;
  try {
    fileStat = await stat(safePath);
    realFilePath = await realpath(safePath);
  } catch {
    throw new ApiError(404, "Requested file was not found on storage.");
  }

  const rel = path.relative(resolvedRootReal, realFilePath);
  if (rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new ApiError(403, "Security violation: symlink escapes allowed root.");
  }

  if (!fileStat.isFile()) {
    throw new ApiError(404, "Requested resource is not a file.");
  }

  return { safePath: realFilePath, size: fileStat.size };
}

export async function listDocumentsController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const actor = getAuthenticatedActor(req);
    const documents = await prisma.document.findMany({
      where: {
        tenantId: actor.tenantId,
        ownerId: actor.ownerId,
      },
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
    const actor = getAuthenticatedActor(req);
    const id = assertValidDocumentId(req.params.id);

    const document = await prisma.document.findFirst({
      where: {
        id,
        tenantId: actor.tenantId,
        ownerId: actor.ownerId,
      },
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
    const actor = getAuthenticatedActor(req);
    const id = assertValidDocumentId(req.params.id);

    const document = await prisma.document.findFirst({
      where: {
        id,
        tenantId: actor.tenantId,
        ownerId: actor.ownerId,
      },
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
        where: { documentId: document.id },
        _count: { _all: true },
      }),
      prisma.documentChunk.groupBy({
        by: ["embeddingStatus"],
        where: { documentPage: { documentId: document.id } },
        _count: { _all: true },
      }),
      prisma.processingJob.findMany({
        where: { documentId: document.id },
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
    const actor = getAuthenticatedActor(req);
    const id = assertValidDocumentId(req.params.id);

    let requestedPage: number | undefined;
    if (req.query.page !== undefined) {
      const rawPage = String(req.query.page).trim();
      if (!/^\d+$/.test(rawPage)) {
        throw new ApiError(400, "Invalid page query parameter.");
      }
      const parsed = Number(rawPage);
      if (!Number.isInteger(parsed) || parsed < 1 || parsed > 10000) {
        throw new ApiError(400, "Invalid page query parameter.");
      }
      requestedPage = parsed;
    }

    const document = await prisma.document.findFirst({
      where: {
        id,
        tenantId: actor.tenantId,
        ownerId: actor.ownerId,
      },
      select: {
        id: true,
        originalName: true,
        status: true,
        pageCount: true,
        metadata: true,
      },
    });

    if (!document) {
      res.status(404).json({ success: false, message: "Document not found." });
      return;
    }

    const pageWhere =
      requestedPage !== undefined
        ? { documentId: document.id, pageNumber: requestedPage }
        : { documentId: document.id };

    const [pages, tables, charts, images] = await Promise.all([
      prisma.documentPage.findMany({
        where: pageWhere,
        orderBy: { pageNumber: "asc" },
      }),
      prisma.extractedTable.findMany({
        where: pageWhere,
        orderBy: [{ pageNumber: "asc" }, { tableKey: "asc" }],
        include: {
          rows: { orderBy: { rowNumber: "asc" } },
        },
      }),
      prisma.extractedChart.findMany({
        where: pageWhere,
        orderBy: [{ pageNumber: "asc" }, { chartKey: "asc" }],
      }),
      prisma.extractedImage.findMany({
        where: pageWhere,
        orderBy: [{ pageNumber: "asc" }, { imageKey: "asc" }],
      }),
    ]);

    res.status(200).json({
      success: true,
      data: {
        document,
        ...(requestedPage !== undefined ? { requestedPage } : {}),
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

export async function getDocumentFileController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const actor = getAuthenticatedActor(req);
    const id = assertValidDocumentId(req.params.id);

    const document = await prisma.document.findFirst({
      where: {
        id,
        tenantId: actor.tenantId,
        ownerId: actor.ownerId,
      },
      select: {
        id: true,
        originalName: true,
        storageUrl: true,
      },
    });

    if (!document) {
      res.status(404).json({ success: false, message: "Document not found." });
      return;
    }

    const { safePath, size } = await resolveVerifiedFileWithinRoot(
      STORAGE_PATHS.approvedDocuments,
      document.storageUrl
    );

    const safeFilename = sanitizeHeaderFilename(document.originalName);
    res.setHeader("Accept-Ranges", "bytes");
    res.setHeader("Content-Type", "application/pdf");
    res.setHeader("Content-Disposition", `inline; filename="${safeFilename}"`);
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("Cache-Control", "private, max-age=300");

    const rangeHeader = req.headers.range;
    if (typeof rangeHeader === "string" && rangeHeader.trim()) {
      const parsedRange = parseHttpByteRange(rangeHeader, size);
      if (parsedRange === "unsatisfiable") {
        res.status(416);
        res.setHeader("Content-Range", `bytes */${size}`);
        res.end();
        return;
      }
      if (parsedRange !== "ignore") {
        const { start, end } = parsedRange;
        res.status(206);
        res.setHeader("Content-Range", `bytes ${start}-${end}/${size}`);
        res.setHeader("Content-Length", String(end - start + 1));
        const rangeStream = createReadStream(safePath, { start, end });
        rangeStream.on("error", (err) => {
          if (!res.headersSent) next(err);
          else res.destroy(err);
        });
        req.on("close", () => rangeStream.destroy());
        rangeStream.pipe(res);
        return;
      }
    }

    res.status(200);
    res.setHeader("Content-Length", String(size));
    const fullStream = createReadStream(safePath);
    fullStream.on("error", (err) => {
      if (!res.headersSent) next(err);
      else res.destroy(err);
    });
    req.on("close", () => fullStream.destroy());
    fullStream.pipe(res);
  } catch (error) {
    next(error);
  }
}

export async function getDocumentAssetController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    const actor = getAuthenticatedActor(req);
    const id = assertValidDocumentId(req.params.id);
    const assetType = String(req.params.assetType ?? "").trim().toLowerCase();
    const key = String(req.params.key ?? "").trim();

    if (assetType !== "chart" && assetType !== "image") {
      throw new ApiError(400, 'Invalid assetType. Expected "chart" or "image".');
    }
    if (!key || key.includes("..") || key.includes("/") || key.includes("\\")) {
      throw new ApiError(400, "Invalid asset key.");
    }

    const document = await prisma.document.findFirst({
      where: {
        id,
        tenantId: actor.tenantId,
        ownerId: actor.ownerId,
      },
      select: { id: true },
    });

    if (!document) {
      res.status(404).json({ success: false, message: "Document not found." });
      return;
    }

    let rawAssetPath: string | null = null;
    if (assetType === "chart") {
      const chart = await prisma.extractedChart.findFirst({
        where: {
          documentId: document.id,
          document: { tenantId: actor.tenantId, ownerId: actor.ownerId },
          chartKey: key,
        },
        select: { imagePath: true },
      });
      rawAssetPath = chart?.imagePath ?? null;
    } else {
      const img = await prisma.extractedImage.findFirst({
        where: {
          documentId: document.id,
          document: { tenantId: actor.tenantId, ownerId: actor.ownerId },
          imageKey: key,
        },
        select: { storagePath: true },
      });
      rawAssetPath = img?.storagePath ?? null;
    }

    if (!rawAssetPath) {
      res.status(404).json({ success: false, message: "Document asset not found." });
      return;
    }

    const docAssetsRoot = path.join(STORAGE_PATHS.extractedAssets, document.id);
    const { safePath, size } = await resolveVerifiedFileWithinRoot(
      docAssetsRoot,
      rawAssetPath
    );

    const ext = path.extname(safePath).toLowerCase();
    const mimeType = IMAGE_MIME_BY_EXT[ext] ?? "application/octet-stream";

    res.status(200);
    res.setHeader("Content-Type", mimeType);
    res.setHeader("Content-Length", String(size));
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("Cache-Control", "private, max-age=300");

    const stream = createReadStream(safePath);
    stream.on("error", (err) => {
      if (!res.headersSent) next(err);
      else res.destroy(err);
    });
    req.on("close", () => stream.destroy());
    stream.pipe(res);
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
    const actor = getAuthenticatedActor(req);
    const id = assertValidDocumentId(req.params.id);
    const pages =
      typeof req.body?.pages === "string" ? req.body.pages : undefined;
    const forceSync = req.query.sync === "true";

    const document = await prisma.document.findFirst({
      where: {
        id,
        tenantId: actor.tenantId,
        ownerId: actor.ownerId,
      },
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
