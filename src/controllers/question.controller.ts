import type { Request, Response, NextFunction } from "express";
import prisma from "../config/database.js";
import { getAuthenticatedActor } from "../middlewares/auth.middleware.js";
import { askQuestionSchema } from "../validators/question.validator.js";
import { answerQuestion } from "../services/ai/question-answering.service.js";
import { ApiError } from "../utils/api-error.js";
import { createAbortError, isAbortError } from "../utils/abort.js";

export async function askQuestionController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  const abortController = new AbortController();

  const onResponseClose = () => {
    // Only abort if the response has NOT completed writing its HTTP payload.
    if (!res.writableEnded) {
      abortController.abort(
        createAbortError("Client disconnected before response completed")
      );
    }
  };
  const onResponseFinish = () => {
    res.removeListener("close", onResponseClose);
  };

  res.on("close", onResponseClose);
  res.once("finish", onResponseFinish);

  try {
    const actor = getAuthenticatedActor(req);
    const validationResult = askQuestionSchema.safeParse(req.body);

    if (!validationResult.success) {
      res.status(400).json({
        success: false,
        message: "Invalid request",
        errors: validationResult.error.flatten().fieldErrors,
      });
      return;
    }

    const { question, documentId, contentType, pageNumber, maxContextChunks } =
      validationResult.data;

    if (documentId) {
      const targetDoc = await prisma.document.findUnique({
        where: { id: documentId },
        select: { id: true, tenantId: true, ownerId: true },
      });
      if (
        targetDoc &&
        (targetDoc.tenantId !== actor.tenantId || targetDoc.ownerId !== actor.ownerId)
      ) {
        throw new ApiError(403, "Unauthorized access to requested document.");
      }
    }

    const result = await answerQuestion(question, {
      filters: {
        // Always derive tenant and owner scope from server-verified authentication context.
        tenantId: actor.tenantId,
        ownerId: actor.ownerId,
        documentId,
        contentType,
        pageNumber,
      },
      maxContextChunks,
      signal: abortController.signal,
    });

    if (res.writableEnded || res.headersSent || abortController.signal.aborted) {
      return;
    }

    res.status(200).json({
      success: true,
      message: "Question answered successfully",
      data: result,
    });
  } catch (error) {
    if (isAbortError(error) || abortController.signal.aborted) {
      if (!res.writableEnded && !res.headersSent) {
        res.status(499).json({
          success: false,
          message: "Request canceled by client",
        });
      }
      return;
    }
    next(error);
  } finally {
    res.removeListener("close", onResponseClose);
    res.removeListener("finish", onResponseFinish);
  }
}
