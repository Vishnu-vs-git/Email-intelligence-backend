
import type { Request, Response, NextFunction } from "express";
import { uploadEmlFile } from "../services/email/email-upload.service.js";

export async function uploadEmlController(
  req: Request,
  res: Response,
  next: NextFunction
): Promise<void> {
  try {
    // 1. Check whether a file was uploaded.
    if (!req.file) {
      res.status(400).json({
        success: false,
        message: "Please upload an EML file.",
      });
      return;
    }

    // 2. Process the uploaded EML file.
    const result = await uploadEmlFile(req.file);

    // 3. Return upload result.
    res.status(201).json({
      success: true,
      message: "EML file uploaded successfully.",
      data: result,
    });
  } catch (error) {
    next(error);
  }
}
