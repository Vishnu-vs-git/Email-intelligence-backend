import { Router } from "express";
import { attachAuthenticatedActor } from "../middlewares/auth.middleware.js";
import { uploadEmls } from "../middlewares/upload.middleware.js";
import {
  deleteEmailController,
  getEmailByIdController,
  listEmailsController,
  processEmailController,
  uploadEmlController,
} from "../controllers/email.controller.js";

const router = Router();

router.use(attachAuthenticatedActor);

router.post("/upload", uploadEmls, uploadEmlController);
router.get("/", listEmailsController);
router.get("/:id", getEmailByIdController);
router.post("/:id/process", processEmailController);
router.delete("/:id", deleteEmailController);

export default router;
