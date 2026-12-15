export function createAbortError(message: string = "Request aborted"): Error {
  const error = new Error(message);
  error.name = "AbortError";
  return error;
}

export function isAbortError(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

export function throwIfAborted(signal?: AbortSignal, message?: string): void {
  if (signal?.aborted) {
    throw createAbortError(
      typeof signal.reason === "string"
        ? signal.reason
        : message ?? "Request canceled by client"
    );
  }
}
