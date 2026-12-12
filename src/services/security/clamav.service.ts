
import { spawn } from "node:child_process";

export type ClamAVScanResult =
  | {
      status: "CLEAN";
      message: string;
    }
  | {
      status: "INFECTED";
      message: string;
    }
  | {
      status: "ERROR";
      message: string;
    };

const CLAMSCAN_PATH =
  process.env.CLAMSCAN_PATH ||
  "C:\\Program Files\\ClamAV\\clamscan.exe";

const SCAN_TIMEOUT = 120_000; // 2 minutes
const MAX_OUTPUT_SIZE = 64 * 1024; // 64 KB

export function scanFileWithClamAV(
  filePath: string
): Promise<ClamAVScanResult> {
  return new Promise((resolve) => {
    let stdout = "";
    let stderr = "";
    let settled = false;
    let timedOut = false;

    const appendOutput = (current: string, data: string): string => {
      const remaining = MAX_OUTPUT_SIZE - current.length;

      if (remaining <= 0) {
        return current;
      }

      return current + data.slice(0, remaining);
    };

    const finish = (result: ClamAVScanResult) => {
      if (settled) return;

      settled = true;
      clearTimeout(timeout);
      resolve(result);
    };

    let scanner: ReturnType<typeof spawn>;

    try {
      scanner = spawn(CLAMSCAN_PATH, ["--no-summary", filePath], {
        shell: false,
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"],
      });
    } catch (error) {
      finish({
        status: "ERROR",
        message:
          error instanceof Error
            ? error.message
            : "Failed to start ClamAV.",
      });
      return;
    }

    const timeout = setTimeout(() => {
      timedOut = true;
      scanner.kill();
    }, SCAN_TIMEOUT);

    scanner.stdout!.setEncoding("utf8");
    scanner.stderr!.setEncoding("utf8");

    scanner.stdout!.on("data", (data: string) => {
      stdout = appendOutput(stdout, data);
    });

    scanner.stderr!.on("data", (data: string) => {
      stderr = appendOutput(stderr, data);
    });

    scanner.on("error", (error) => {
      finish({
        status: "ERROR",
        message: `ClamAV execution failed: ${error.message}`,
      });
    });

    scanner.on("close", (code, signal) => {
      if (timedOut) {
        finish({
          status: "ERROR",
          message: "ClamAV scan exceeded the 2-minute timeout.",
        });
        return;
      }

      const output = `${stdout}\n${stderr}`.trim();

      if (code === 0) {
        finish({
          status: "CLEAN",
          message: output || "No malware detected.",
        });
        return;
      }

      if (code === 1) {
        finish({
          status: "INFECTED",
          message: output || "ClamAV detected malware.",
        });
        return;
      }

      finish({
        status: "ERROR",
        message:
          output ||
          `ClamAV exited unexpectedly. Exit code: ${code}, signal: ${signal}`,
      });
    });
  });
}
