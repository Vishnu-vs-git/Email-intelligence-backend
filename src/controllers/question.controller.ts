import type { Request, Response, NextFunction } from "express";
import { askQuestionSchema } from "../validators/question.validator.js";
import { answerQuestion } from "../services/ai/question-answering.service.js";

export async function askQuestionController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    // 1. Validate the incoming request
    const validationResult = askQuestionSchema.safeParse(req.body);

    if (!validationResult.success) {
      res.status(400).json({
        success: false,
        message: "Invalid request",
        errors: validationResult.error.flatten().fieldErrors,
      });
      return;
    }

    // 2. Extract the validated question
    const { question } = validationResult.data;

    // 3. Execute the AI question-answering pipeline
    const result = await answerQuestion(question);

    // 4. Return the result
    res.status(200).json({
      success: true,
      message: "Question answered successfully",
      data: result,
    });
  } catch (error) {
    next(error);
  }
}