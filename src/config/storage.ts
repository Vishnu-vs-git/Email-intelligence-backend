import path from "node:path";
import { env } from "./env.js";

export const STORAGE_PATHS = {
  root: env.storageRoot,
  quarantineEmails: path.join(env.storageRoot, "quarantine", "emails"),
  quarantineAttachments: path.join(env.storageRoot, "quarantine", "attachments"),
  approvedDocuments: path.join(env.storageRoot, "approved", "documents"),
  extractedAssets: path.join(env.storageRoot, "approved", "extracted"),
};

/**
 * Resolve a target path and verify it stays strictly inside the allowed root directory.
 */
export function resolveSafePath(allowedRoot: string, targetPath: string): string {
  const resolvedRoot = path.resolve(allowedRoot);
  const resolvedTarget = path.isAbsolute(targetPath)
    ? path.resolve(targetPath)
    : path.resolve(resolvedRoot, targetPath);

  const relative = path.relative(resolvedRoot, resolvedTarget);
  if (
    relative.startsWith("..") ||
    path.isAbsolute(relative)
  ) {
    throw new Error(
      `Security violation: path escapes allowed root (${resolvedRoot})`
    );
  }

  return resolvedTarget;
}
