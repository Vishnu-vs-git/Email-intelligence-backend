import { Router } from "express";
import { attachAuthenticatedActor } from "../middlewares/auth.middleware.js";
import { askQuestionController } from "../controllers/question.controller.js";

const router = Router();

router.use(attachAuthenticatedActor);
router.post("/ask", askQuestionController);

export default router;