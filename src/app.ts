import express from "express";
import cors from "cors";
import helmet from "helmet";
import emailRoutes from "./routes/email.routes.js";
import documentRoutes from "./routes/document.routes.js";
import questionRoutes from "./routes/question.routes.js";
import { errorMiddleware } from "./middlewares/error.middleware.js";

const app = express();

app.use(helmet());

app.use(
  cors({
    origin: process.env.FRONTEND_URL || process.env.FRONTEND_ORIGIN || "http://localhost:5173",
    credentials: true,
  })
);

app.use(express.json({ limit: "1mb" }));
app.use("/api/questions", questionRoutes);
app.use("/api/emails", emailRoutes);
app.use("/api/documents", documentRoutes);

app.get("/api/health", (_req, res) => {
  res.status(200).json({
    success: true,
    message: "Email Intelligence API is running",
    environment: process.env.NODE_ENV || "development",
  });
});

app.use(errorMiddleware);

export default app;
