/** Exceptions thrown by the Blindfold TypeScript SDK. */
import type { ErrorCode } from "@belfort-blindfold/contracts";

export class BlindfoldError extends Error {
  constructor(message: string) {
    super(message);
    this.name = new.target.name;
  }
}

export class ConsentRequiredError extends BlindfoldError {}

export class CipherError extends BlindfoldError {}

export class EmbedderNotInstalledError extends BlindfoldError {}

export interface ApiErrorInit {
  statusCode: number;
  code?: ErrorCode | undefined;
  requestId?: string | undefined;
  details?: Record<string, unknown> | undefined;
  retryAfter?: number | undefined;
}

export class ApiError extends BlindfoldError {
  readonly statusCode: number;
  readonly code: ErrorCode | undefined;
  readonly requestId: string | undefined;
  readonly details: Record<string, unknown> | undefined;
  readonly retryAfter: number | undefined;

  constructor(message: string, init: ApiErrorInit) {
    super(message);
    this.statusCode = init.statusCode;
    this.code = init.code;
    this.requestId = init.requestId;
    this.details = init.details;
    this.retryAfter = init.retryAfter;
  }
}

export interface ModelVersionMismatchInit {
  clientModelVersion: string;
  liveModelVersion?: string | undefined;
  statusCode?: number | undefined;
  requestId?: string | undefined;
  details?: Record<string, unknown> | undefined;
}

export class ModelVersionMismatchError extends ApiError {
  readonly clientModelVersion: string;
  readonly liveModelVersion: string | undefined;

  constructor(message: string, init: ModelVersionMismatchInit) {
    super(message, {
      statusCode: init.statusCode ?? 409,
      code: "model_version_mismatch",
      requestId: init.requestId,
      details: init.details,
    });
    this.clientModelVersion = init.clientModelVersion;
    this.liveModelVersion = init.liveModelVersion;
  }
}
