import { Router } from "express";
import { askQuestionController } from "../controllers/question.controller.js";

const router = Router();

router.post("/ask", askQuestionController);

export default router;