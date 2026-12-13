import { createHmac, timingSafeEqual } from "node:crypto";
import type { NextFunction, Request, Response } from "express";
import { ApiError } from "../utils/api-error.js";

export interface AuthenticatedActor {
  tenantId: string;
  ownerId: string;
  authSource: "bearer_token" | "local_operator";
}

export interface RequestWithActor extends Request {
  actor?: AuthenticatedActor;
}

const LOCAL_OPERATOR_ACTOR: AuthenticatedActor = {
  tenantId: "local:org",
  ownerId: "local:operator",
  authSource: "local_operator",
};

function verifySignedBearerToken(token: string): AuthenticatedActor {
  const secret = process.env.AUTH_TOKEN_SECRET?.trim();
  if (!secret) {
    throw new ApiError(
      500,
      "Authentication secret is not configured on the server."
    );
  }

  const parts = token.split(".");
  if (parts.length !== 2) {
    throw new ApiError(401, "Invalid authentication token format.");
  }

  const [payloadB64, sigHex] = parts;
  const expectedSigHex = createHmac("sha256", secret)
    .update(payloadB64)
    .digest("hex");

  const sigBuf = Buffer.from(sigHex, "hex");
  const expectedBuf = Buffer.from(expectedSigHex, "hex");
  if (sigBuf.length !== expectedBuf.length || !timingSafeEqual(sigBuf, expectedBuf)) {
    throw new ApiError(401, "Invalid authentication token signature.");
  }

  let parsed: { tenantId?: unknown; ownerId?: unknown; exp?: unknown };
  try {
    parsed = JSON.parse(Buffer.from(payloadB64, "base64url").toString("utf8"));
  } catch {
    throw new ApiError(401, "Malformed authentication token payload.");
  }

  if (
    typeof parsed.tenantId !== "string" ||
    !parsed.tenantId.trim() ||
    typeof parsed.ownerId !== "string" ||
    !parsed.ownerId.trim()
  ) {
    throw new ApiError(401, "Authentication token missing tenant or owner claim.");
  }

  if (
    typeof parsed.exp === "number" &&
    Date.now() > parsed.exp * 1000
  ) {
    throw new ApiError(401, "Authentication token expired.");
  }

  return {
    tenantId: parsed.tenantId.trim(),
    ownerId: parsed.ownerId.trim(),
    authSource: "bearer_token",
  };
}

/**
 * Resolves server-authenticated tenant and owner identity.
 * Never trusts client-supplied tenantId/ownerId query, body, or raw headers.
 */
export function resolveAuthenticatedActor(req: Request): AuthenticatedActor {
  const authHeader = req.headers.authorization;
  if (typeof authHeader === "string" && authHeader.startsWith("Bearer ")) {
    const token = authHeader.slice(7).trim();
    return verifySignedBearerToken(token);
  }

  const requireAuth =
    String(process.env.REQUIRE_AUTH || "")
      .trim()
      .toLowerCase() === "true";

  if (requireAuth) {
    throw new ApiError(401, "Authentication is required.");
  }

  // Local non-authenticated development mode uses a fixed server actor, never client parameters.
  return LOCAL_OPERATOR_ACTOR;
}

export function attachAuthenticatedActor(
  req: Request,
  _res: Response,
  next: NextFunction
): void {
  try {
    (req as RequestWithActor).actor = resolveAuthenticatedActor(req);
    next();
  } catch (error) {
    next(error);
  }
}

export function getAuthenticatedActor(req: Request): AuthenticatedActor {
  const existing = (req as RequestWithActor).actor;
  if (existing) {
    return existing;
  }
  return resolveAuthenticatedActor(req);
}
