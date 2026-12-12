import "dotenv/config";
import app from "./app.js";
import prisma from "./config/database.js";
import {
  startBullMQWorkersIfAvailable,
  stopBullMQWorkers,
} from "./queues/indexing.queue.js";
import { closeAllQueues } from "./queues/queue.js";

const PORT = process.env.PORT || 3000;

async function startServer() {
  try {
    await prisma.$connect();
    console.log("PostgreSQL connected successfully");

    const workerStatus = await startBullMQWorkersIfAvailable();
    if (workerStatus.started) {
      console.log("BullMQ workers started successfully");
    } else {
      console.warn(workerStatus.reason);
    }

    const server = app.listen(PORT, () => {
      console.log(`Server running at http://localhost:${PORT}`);
    });

    const shutdown = async () => {
      await stopBullMQWorkers();
      await closeAllQueues();
      await prisma.$disconnect();
      server.close(() => process.exit(0));
    };

    process.on("SIGINT", shutdown);
    process.on("SIGTERM", shutdown);
  } catch (error) {
    console.error("Database connection failed:", error);
    process.exit(1);
  }
}

startServer();
