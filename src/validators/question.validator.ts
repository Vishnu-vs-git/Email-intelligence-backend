import { z } from "zod";

export const askQuestionSchema = z.object({
  question: z
    .string()
    .trim()
    .min(1, "Question cannot be empty")
    .max(1000, "Question cannot exceed 1000 characters"),
});

export type AskQuestionInput = z.infer<
  typeof askQuestionSchema
>;