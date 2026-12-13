import multer from "multer";

const storage = multer.memoryStorage();

const singleUpload = multer({
  storage,
  limits: {
    fileSize: 60 * 1024 * 1024, // 60 MB
    files: 1,
  },
});

const multiUpload = multer({
  storage,
  limits: {
    fileSize: 60 * 1024 * 1024, // 60 MB per file
    files: 20,
  },
});

export const uploadEml = singleUpload.single("email");

/**
 * Accepts either a single "email" field or multiple "emails" / "email" files
 * in a single multipart request without breaking legacy single-file callers.
 */
export const uploadEmls = multiUpload.fields([
  { name: "email", maxCount: 20 },
  { name: "emails", maxCount: 20 },
]);
