import test from "node:test";
import assert from "node:assert/strict";
import {
  isFinalJobAttempt,
  resolveNextJobStatusOnEnqueue,
} from "../../src/repositories/processing.repository.js";
import { EMAIL_WORKER_OPTIONS } from "../../src/workers/email-worker/email.worker.js";
import { SECURITY_WORKER_OPTIONS } from "../../src/workers/security-worker/security.worker.js";

test("resolveNextJobStatusOnEnqueue never downgrades COMPLETED or RUNNING jobs to QUEUED", () => {
  assert.equal(resolveNextJobStatusOnEnqueue("COMPLETED", "QUEUED"), "COMPLETED");
  assert.equal(resolveNextJobStatusOnEnqueue("RUNNING", "QUEUED"), "RUNNING");
  assert.equal(resolveNextJobStatusOnEnqueue("FAILED", "QUEUED"), "QUEUED");
  assert.equal(resolveNextJobStatusOnEnqueue("QUEUED", "QUEUED"), "QUEUED");
  assert.equal(resolveNextJobStatusOnEnqueue(null, "QUEUED"), "QUEUED");
});

test("isFinalJobAttempt identifies intermediate vs exhausted BullMQ attempts", () => {
  assert.equal(isFinalJobAttempt({ attemptsMade: 0, opts: { attempts: 3 } }), false);
  assert.equal(isFinalJobAttempt({ attemptsMade: 1, opts: { attempts: 3 } }), false);
  assert.equal(isFinalJobAttempt({ attemptsMade: 2, opts: { attempts: 3 } }), true);
  assert.equal(isFinalJobAttempt({ attemptsMade: 0, opts: { attempts: 1 } }), true);
  assert.equal(isFinalJobAttempt({ attemptsMade: 0, opts: {} }), true);
});

test("email and security workers configure extended lockDuration and stalled recovery options", () => {
  assert.equal(EMAIL_WORKER_OPTIONS.concurrency, 1);
  assert.ok(EMAIL_WORKER_OPTIONS.lockDuration >= 120_000);
  assert.ok(EMAIL_WORKER_OPTIONS.stalledInterval >= 60_000);
  assert.ok(EMAIL_WORKER_OPTIONS.maxStalledCount >= 2);

  assert.equal(SECURITY_WORKER_OPTIONS.concurrency, 1);
  assert.ok(SECURITY_WORKER_OPTIONS.lockDuration >= 180_000);
  assert.ok(SECURITY_WORKER_OPTIONS.stalledInterval >= 60_000);
  assert.ok(SECURITY_WORKER_OPTIONS.maxStalledCount >= 2);
});
