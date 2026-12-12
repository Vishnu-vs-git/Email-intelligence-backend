import { Router } from "express";
import { uploadEml } from "../middlewares/upload.middleware.js";
import { uploadEmlController } from "../controllers/email.controller.js";

const router = Router();

router.post(
  "/upload",
  uploadEml,
  uploadEmlController
);

export default router;