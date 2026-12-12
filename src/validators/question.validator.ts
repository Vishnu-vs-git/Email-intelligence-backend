import { z } from "zod";

export const askQuestionSchema = z.object({
  question: z
    .string()
    .trim()
    .min(1, "Question cannot be empty")
    .max(1000, "Question cannot exceed 1000 characters"),
  documentId: z.string().uuid().optional(),
  contentType: z
    .enum(["NARRATIVE", "FINANCIAL_TABLE", "CHART", "IMAGE"])
    .optional(),
  pageNumber: z.number().int().min(1).max(2000).optional(),
  maxContextChunks: z.number().int().min(1).max(20).optional(),
});

export type AskQuestionInput = z.infer<typeof askQuestionSchema>;
