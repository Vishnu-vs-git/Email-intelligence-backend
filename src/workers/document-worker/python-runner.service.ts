import { spawn } from "node:child_process";
import { mkdir, readFile } from "node:fs/promises";
import path from "node:path";
import { env } from "../../config/env.js";
import { resolveSafePath, STORAGE_PATHS } from "../../config/storage.js";
import type { PythonExtractionOutput } from "../../repositories/document.repository.js";

const DEFAULT_TIMEOUT_MS = Number(
  process.env.PYTHON_EXTRACTION_TIMEOUT_MS || 45 * 60 * 1000
); // 45 minutes for large multi-hundred-page PDFs
const MAX_BUFFER_CHARS = 128 * 1024;

export interface RunPythonDocumentOptions {
  documentId: string;
  pdfPath: string;
  emailId?: string;
  attachmentId?: string;
  pages?: string;
  timeoutMs?: number;
}

export async function runPythonDocumentExtraction(
  options: RunPythonDocumentOptions
): Promise<PythonExtractionOutput> {
  // Enforce approved storage boundary before launching Python extraction.
  const safePdfPath = resolveSafePath(
    STORAGE_PATHS.approvedDocuments,
    options.pdfPath
  );

  const assetDir = resolveSafePath(
    STORAGE_PATHS.extractedAssets,
    options.documentId
  );
  const outputJsonPath = resolveSafePath(assetDir, "extraction_result.json");

  await mkdir(assetDir, { recursive: true });

  const args = [
    env.pythonMainScript,
    "--pdf",
    safePdfPath,
    "--output-dir",
    assetDir,
    "--output-json",
    outputJsonPath,
    "--document-id",
    options.documentId,
  ];

  if (options.emailId && options.emailId.trim()) {
    args.push("--email-id", options.emailId.trim());
  }
  if (options.attachmentId && options.attachmentId.trim()) {
    args.push("--attachment-id", options.attachmentId.trim());
  }
  if (options.pages && options.pages.trim()) {
    args.push("--pages", options.pages.trim());
  }

  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;

  await new Promise<void>((resolve, reject) => {
    let stdout = "";
    let stderr = "";
    let settled = false;
    let timedOut = false;

    const appendCap = (buf: string, chunk: string) =>
      buf.length >= MAX_BUFFER_CHARS
        ? buf
        : buf + chunk.slice(0, MAX_BUFFER_CHARS - buf.length);

    const child = spawn(env.pythonBin, args, {
      shell: false,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        OPENBLAS_NUM_THREADS: "1",
        OMP_NUM_THREADS: "1",
        MKL_NUM_THREADS: "1",
      },
    });

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill();
    }, timeoutMs);

    const finishError = (err: Error) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(err);
    };

    const finishSuccess = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve();
    };

    child.stdout?.setEncoding("utf8");
    child.stderr?.setEncoding("utf8");

    child.stdout?.on("data", (d: string) => {
      stdout = appendCap(stdout, d);
    });
    child.stderr?.on("data", (d: string) => {
      stderr = appendCap(stderr, d);
    });

    child.on("error", (err) => {
      finishError(
        new Error(`Failed to spawn Python document processor: ${err.message}`)
      );
    });

    child.on("close", (code, signal) => {
      if (timedOut) {
        finishError(
          new Error(`Python document extraction timed out after ${timeoutMs}ms.`)
        );
        return;
      }
      if (code !== 0) {
        finishError(
          new Error(
            `Python document extraction failed (code=${code}, signal=${signal}): ${
              stderr.trim() || stdout.trim()
            }`
          )
        );
        return;
      }
      finishSuccess();
    });
  });

  const rawJson = await readFile(outputJsonPath, "utf8");
  return JSON.parse(rawJson) as PythonExtractionOutput;
}
