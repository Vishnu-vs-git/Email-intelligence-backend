import { Router } from "express";
import {
  getDocumentByIdController,
  getDocumentExtractionController,
  getDocumentStatusController,
  listDocumentsController,
  retryDocumentProcessingController,
} from "../controllers/document.controller.js";

const router = Router();

router.get("/", listDocumentsController);
router.get("/:id", getDocumentByIdController);
router.get("/:id/status", getDocumentStatusController);
router.get("/:id/extraction", getDocumentExtractionController);
router.post("/:id/retry", retryDocumentProcessingController);

export default router;
