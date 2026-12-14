import { Router } from "express";
import { attachAuthenticatedActor } from "../middlewares/auth.middleware.js";
import {
  getDocumentAssetController,
  getDocumentByIdController,
  getDocumentExtractionController,
  getDocumentFileController,
  getDocumentStatusController,
  listDocumentsController,
  retryDocumentProcessingController,
} from "../controllers/document.controller.js";

const router = Router();

router.use(attachAuthenticatedActor);

router.get("/", listDocumentsController);
router.get("/:id", getDocumentByIdController);
router.get("/:id/status", getDocumentStatusController);
router.get("/:id/extraction", getDocumentExtractionController);
router.get("/:id/file", getDocumentFileController);
router.get("/:id/assets/:assetType/:key", getDocumentAssetController);
router.post("/:id/retry", retryDocumentProcessingController);

export default router;
