import multer from "multer";

const storage = multer.memoryStorage();

const upload = multer({
  storage,
 limits: {
  fileSize: 60 * 1024 * 1024, // 60 MB
  files: 1,
},
});

export const uploadEml = upload.single("email");