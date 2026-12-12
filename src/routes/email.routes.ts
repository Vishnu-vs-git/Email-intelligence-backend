import { Router } from "express";
import { uploadEml } from "../middlewares/upload.middleware.js";
import {
  getEmailByIdController,
  listEmailsController,
  processEmailController,
  uploadEmlController,
} from "../controllers/email.controller.js";

const router = Router();

router.post("/upload", uploadEml, uploadEmlController);
router.get("/", listEmailsController);
router.get("/:id", getEmailByIdController);
router.post("/:id/process", processEmailController);

export default router;
