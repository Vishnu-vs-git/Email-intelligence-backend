import type { Request, Response, NextFunction } from "express";
import { askQuestionSchema } from "../validators/question.validator.js";
import { answerQuestion } from "../services/ai/question-answering.service.js";

export async function askQuestionController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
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

    const result = await answerQuestion(question, {
      filters: { documentId, contentType, pageNumber },
      maxContextChunks,
    });

    res.status(200).json({
      success: true,
      message: "Question answered successfully",
      data: result,
    });
  } catch (error) {
    next(error);
  }
}
