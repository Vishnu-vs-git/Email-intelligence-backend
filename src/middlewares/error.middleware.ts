import type { Request, Response, NextFunction } from "express";
import { ApiError } from "../utils/api-error.js";
import { isAbortError } from "../utils/abort.js";

export function errorMiddleware(
  error: unknown,
  _req: Request,
  res: Response,
  _next: NextFunction
): void {
  if (isAbortError(error)) {
    if (!res.writableEnded && !res.headersSent) {
      res.status(499).json({
        success: false,
        message: "Request canceled",
      });
    }
    return;
  }

  console.error("API Error:", error);

  if (error instanceof ApiError) {
    res.status(error.statusCode).json({
      success: false,
      message: error.message,
    });
    return;
  }

  res.status(500).json({
    success: false,
    message: "Internal server error",
  });
}