/** Blindfold TypeScript client for encrypted spam/phishing scoring and opt-in reporting. */
import { createHash } from "node:crypto";

import {
  DEFAULT_MODEL_VERSION,
  MAX_REPORT_MESSAGE_CHARS,
  sigmoid as rawSigmoid,
  type ApiError as ApiErrorPayload,
  type ErrorCode,
  type Health,
  type KeySet,
  type KeySetCreateRequest,
  type ModelInfo,
  type ModelList,
  type ReportAccepted,
  type ReportLabel,
  type ReportPage,
  type ReportRequest,
  type ScoreRequest,
  type ScoreResponse,
  type SignupRequest,
  type SignupResponse,
} from "@belfort-blindfold/contracts";

import { MockV1Cipher, type CipherBackend } from "./cipher.js";
import { TransformersJsEmbedder, type Embedder } from "./embedder.js";
import {
  ApiError,
  CipherError,
  ConsentRequiredError,
  ModelVersionMismatchError,
} from "./errors.js";
import { MemoryKeyStore, type KeyStore, type StoredKeyMaterial } from "./keystore.js";
import type { OrthogonalProjector } from "./projection.js";

const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const VALID_LABELS: ReadonlySet<string> = new Set<ReportLabel>(["spam", "phishing", "not_spam"]);
const EXPIRY_SKEW_MS = 30_000;

/** Numerically stable sigmoid computed client-side after decryption. */
export function sigmoid(logit: number): number {
  if (logit >= 0) return rawSigmoid(logit);
  const expVal = Math.exp(logit);
  return expVal / (1 + expVal);
}

/** Hash a tenant-scoped reporter identifier to lowercase 64-char hex SHA-256. */
export function hashReporterId(reporterId: string, salt = ""): string {
  if (!reporterId) throw new Error("reporterId must be non-empty");
  const material = salt ? `${salt}:${reporterId}` : reporterId;
  return createHash("sha256").update(material, "utf8").digest("hex");
}

export interface ScoreResult {
  readonly logit: number;
  readonly probability: number;
  readonly flagged: boolean;
  readonly threshold: number;
  readonly modelVersion: string;
  readonly keySetId: string;
  readonly requestId: string;
  readonly latencyMs: number;
}

export interface ScoreOptions {
  threshold?: number;
}

export interface ReportOptions {
  /** Must be explicitly `true`, set by the host app after an explicit user action. */
  consent: boolean;
  reporterId?: string;
  reporterIdHash?: string;
  reporterSalt?: string;
  reportedAt?: Date;
}

export interface ListReportsOptions {
  cursor?: string;
  limit?: number;
}

export interface SignupOptions {
  baseUrl?: string;
  fetch?: typeof globalThis.fetch;
}

export interface BlindfoldClientOptions {
  apiKey: string;
  baseUrl?: string;
  modelVersion?: string;
  threshold?: number;
  embedder?: Embedder;
  projector?: OrthogonalProjector;
  keyStore?: KeyStore;
  cipher?: CipherBackend;
  keySetLabel?: string;
  fetch?: typeof globalThis.fetch;
}

/**
 * Drop-in client for the Blindfold encrypted scoring and reporting API.
 *
 * `score()` embeds and encrypts locally so the server never sees unreported message text.
 * `report()` transmits the message **in plaintext** by design and refuses to send anything
 * unless `{ consent: true }` is explicitly provided.
 */
export class BlindfoldClient {
  readonly modelVersion: string;
  readonly threshold: number;
  readonly embedder: Embedder;
  readonly projector: OrthogonalProjector | undefined;
  readonly keyStore: KeyStore;
  readonly cipher: CipherBackend;

  private readonly apiKey: string;
  private readonly baseUrl: string;
  private readonly keySetLabel: string | undefined;
  private readonly fetchImpl: typeof globalThis.fetch;

  constructor(options: BlindfoldClientOptions) {
    if (!options.apiKey || !options.apiKey.trim()) {
      throw new Error("apiKey must be non-empty");
    }
    const threshold = options.threshold ?? 0.5;
    if (threshold < 0 || threshold > 1 || Number.isNaN(threshold)) {
      throw new Error(`threshold must be in [0, 1], got ${threshold}`);
    }
    this.apiKey = options.apiKey;
    this.baseUrl = (options.baseUrl ?? "http://localhost:8000").replace(/\/+$/, "");
    this.modelVersion = options.modelVersion ?? DEFAULT_MODEL_VERSION;
    this.threshold = threshold;
    this.embedder = options.embedder ?? new TransformersJsEmbedder();
    this.projector = options.projector;
    this.keyStore = options.keyStore ?? new MemoryKeyStore();
    this.cipher = options.cipher ?? new MockV1Cipher();
    this.keySetLabel = options.keySetLabel;
    this.fetchImpl = options.fetch ?? globalThis.fetch;
  }

  private authHeaders(hasBody = false): Record<string, string> {
    const headers: Record<string, string> = {
      Authorization: `Bearer ${this.apiKey}`,
      Accept: "application/json",
    };
    if (hasBody) headers["Content-Type"] = "application/json";
    return headers;
  }

  private async raiseForResponse(response: Response): Promise<void> {
    await BlindfoldClient.checkResponse(response, this.modelVersion);
  }

  private static async checkResponse(
    response: Response,
    modelVersion = DEFAULT_MODEL_VERSION,
  ): Promise<void> {
    if (response.ok) return;
    const retryAfterRaw = response.headers.get("retry-after");
    const retryAfter =
      retryAfterRaw && /^\d+$/.test(retryAfterRaw) ? Number.parseInt(retryAfterRaw, 10) : undefined;

    let code: ErrorCode | undefined;
    let message = `HTTP ${response.status}`;
    let requestId: string | undefined;
    let details: Record<string, unknown> | undefined;

    const text = await response.text();
    try {
      const parsed = JSON.parse(text) as Partial<ApiErrorPayload>;
      if (parsed.error && typeof parsed.error.code === "string") {
        code = parsed.error.code;
        message = parsed.error.message;
        requestId = parsed.error.request_id;
        details = parsed.error.details;
      } else if (text) {
        message = text.slice(0, 1024);
      }
    } catch {
      if (text) message = text.slice(0, 1024);
    }

    if (code === "model_version_mismatch") {
      const live =
        typeof details?.live_model_version === "string" ? details.live_model_version : undefined;
      throw new ModelVersionMismatchError(message, {
        clientModelVersion: modelVersion,
        liveModelVersion: live,
        statusCode: response.status,
        requestId,
        details,
      });
    }
    if (code === "consent_required") {
      throw new ConsentRequiredError(message);
    }
    throw new ApiError(message, {
      statusCode: response.status,
      code,
      requestId,
      details,
      retryAfter,
    });
  }

  /** Create a tenant and receive its initial API key secret. */
  static async signup(body: SignupRequest, options: SignupOptions = {}): Promise<SignupResponse> {
    const baseUrl = (options.baseUrl ?? "http://localhost:8000").replace(/\/+$/, "");
    const fetchImpl = options.fetch ?? globalThis.fetch;
    const response = await fetchImpl(`${baseUrl}/v1/signup`, {
      method: "POST",
      headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    await BlindfoldClient.checkResponse(response);
    return (await response.json()) as SignupResponse;
  }

  async health(): Promise<Health> {
    const resp = await this.fetchImpl(`${this.baseUrl}/v1/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    await this.raiseForResponse(resp);
    return (await resp.json()) as Health;
  }

  async listModels(): Promise<ModelList> {
    const resp = await this.fetchImpl(`${this.baseUrl}/v1/models`, {
      method: "GET",
      headers: this.authHeaders(),
    });
    await this.raiseForResponse(resp);
    return (await resp.json()) as ModelList;
  }

  async checkModelVersion(): Promise<ModelInfo> {
    const list = await this.listModels();
    const match = list.models.find((m) => m.model_version === this.modelVersion);
    if (match) return match;
    throw new ModelVersionMismatchError(
      `Client modelVersion "${this.modelVersion}" is not served by the API (live: "${list.live_model_version}")`,
      {
        clientModelVersion: this.modelVersion,
        liveModelVersion: list.live_model_version,
        statusCode: 409,
        details: { live_model_version: list.live_model_version },
      },
    );
  }

  private async loadOrCreateSeed(): Promise<StoredKeyMaterial> {
    const existing = await this.keyStore.load();
    if (existing) return existing;
    const material: StoredKeyMaterial = { seed: this.cipher.generateSeed() };
    await this.keyStore.save(material);
    return material;
  }

  private isCachedKeySetValid(material: StoredKeyMaterial): boolean {
    if (!material.keySetId || material.modelVersion !== this.modelVersion) return false;
    if (!material.expiresAt) return true;
    const expiryMs = Date.parse(material.expiresAt);
    return !Number.isNaN(expiryMs) && Date.now() + EXPIRY_SKEW_MS < expiryMs;
  }

  async ensureKeySet(options: { forceNew?: boolean } = {}): Promise<StoredKeyMaterial> {
    const material = await this.loadOrCreateSeed();
    if (!options.forceNew && this.isCachedKeySetValid(material)) {
      return material;
    }

    const body: KeySetCreateRequest = {
      model_version: this.modelVersion,
      mock_evaluation_key: this.cipher.evaluationKeyB64(material.seed),
      ...(this.keySetLabel !== undefined ? { label: this.keySetLabel } : {}),
    };
    const resp = await this.fetchImpl(`${this.baseUrl}/v1/key-sets`, {
      method: "POST",
      headers: this.authHeaders(true),
      body: JSON.stringify(body),
    });
    await this.raiseForResponse(resp);
    const keySet = (await resp.json()) as KeySet;
    if (keySet.model_version !== this.modelVersion) {
      throw new ModelVersionMismatchError(
        `Server registered key set for "${keySet.model_version}", expected "${this.modelVersion}"`,
        {
          clientModelVersion: this.modelVersion,
          liveModelVersion: keySet.model_version,
        },
      );
    }
    if (keySet.status !== "ready") {
      throw new ApiError(`Key set ${keySet.key_set_id} is not ready (status=${keySet.status})`, {
        statusCode: 409,
        code: "key_set_not_ready",
      });
    }
    const updated: StoredKeyMaterial = {
      seed: material.seed,
      keySetId: keySet.key_set_id,
      modelVersion: keySet.model_version,
      expiresAt: keySet.expires_at,
    };
    await this.keyStore.save(updated);
    return updated;
  }

  async score(text: string, options: ScoreOptions = {}): Promise<ScoreResult> {
    const embedding = await this.embedder.embed(text);
    return this.scoreEmbedding(embedding, options);
  }

  async scoreEmbedding(
    embedding: readonly number[],
    options: ScoreOptions = {},
  ): Promise<ScoreResult> {
    const activeThreshold = options.threshold ?? this.threshold;
    if (activeThreshold < 0 || activeThreshold > 1 || Number.isNaN(activeThreshold)) {
      throw new Error(`threshold must be in [0, 1], got ${activeThreshold}`);
    }
    const features = this.projector ? this.projector.project(embedding) : embedding;
    let material = await this.ensureKeySet();
    let scoreResp: ScoreResponse;
    try {
      scoreResp = await this.postScore(material, features);
    } catch (err) {
      if (
        !(err instanceof ApiError) ||
        (err.code !== "not_found" && err.code !== "key_set_not_ready")
      ) {
        throw err;
      }
      // Scorer may have restarted or evicted the cached key set; re-register once.
      material = await this.ensureKeySet({ forceNew: true });
      scoreResp = await this.postScore(material, features);
    }
    if (scoreResp.model_version !== this.modelVersion) {
      throw new ModelVersionMismatchError(
        `Server scored with "${scoreResp.model_version}", expected "${this.modelVersion}"`,
        {
          clientModelVersion: this.modelVersion,
          liveModelVersion: scoreResp.model_version,
          requestId: scoreResp.request_id,
        },
      );
    }
    if (scoreResp.key_set_id !== material.keySetId) {
      throw new CipherError(
        `Response key_set_id "${scoreResp.key_set_id}" does not match request "${material.keySetId}"`,
      );
    }
    const logit = this.cipher.decryptLogit(material.seed, scoreResp.ciphertext);
    const probability = sigmoid(logit);
    return {
      logit,
      probability,
      flagged: probability >= activeThreshold,
      threshold: activeThreshold,
      modelVersion: scoreResp.model_version,
      keySetId: scoreResp.key_set_id,
      requestId: scoreResp.request_id,
      latencyMs: scoreResp.latency_ms,
    };
  }

  private async postScore(
    material: StoredKeyMaterial,
    features: readonly number[],
  ): Promise<ScoreResponse> {
    if (!material.keySetId) {
      throw new CipherError("Key set registration did not yield a key_set_id");
    }
    const requestBody: ScoreRequest = {
      model_version: this.modelVersion,
      key_set_id: material.keySetId,
      ciphertext_encoding: this.cipher.encoding,
      ciphertext: this.cipher.encryptEmbedding(material.seed, features),
    };
    const resp = await this.fetchImpl(`${this.baseUrl}/v1/score`, {
      method: "POST",
      headers: this.authHeaders(true),
      body: JSON.stringify(requestBody),
    });
    await this.raiseForResponse(resp);
    return (await resp.json()) as ScoreResponse;
  }

  /**
   * Report a message to `/v1/reports` **in plaintext** after explicit user consent.
   *
   * WARNING: Unlike `score()`, `report()` sends `message` in plaintext by design so the
   * training pipeline can learn from user-flagged messages. It refuses to make any network
   * request unless `{ consent: true }` is explicitly passed.
   */
  async report(
    message: string,
    label: ReportLabel,
    options?: ReportOptions,
  ): Promise<ReportAccepted> {
    if (options?.consent !== true) {
      throw new ConsentRequiredError(
        "Reporting sends the message in plaintext and requires explicit { consent: true } " +
          "set by the host app after an explicit user action.",
      );
    }
    if (!message) {
      throw new Error("message must be non-empty");
    }
    if (message.length > MAX_REPORT_MESSAGE_CHARS) {
      let characters = message.length;
      for (const character of message) {
        characters -= character.length - 1;
      }
      if (characters > MAX_REPORT_MESSAGE_CHARS) {
        throw new Error(`message exceeds ${MAX_REPORT_MESSAGE_CHARS} characters (${characters})`);
      }
    }
    if (!VALID_LABELS.has(label)) {
      throw new Error(`Invalid label "${String(label)}"; expected spam, phishing, or not_spam`);
    }

    const reporterIdHash = await this.resolveReporterHash(options);
    const reportedAt = (options.reportedAt ?? new Date()).toISOString();

    const requestBody: ReportRequest = {
      message,
      label,
      consent: true,
      reported_at: reportedAt,
      client_model_version: this.modelVersion,
      embedder_version: this.embedder.version,
      reporter_id_hash: reporterIdHash,
    };
    const resp = await this.fetchImpl(`${this.baseUrl}/v1/reports`, {
      method: "POST",
      headers: this.authHeaders(true),
      body: JSON.stringify(requestBody),
    });
    await this.raiseForResponse(resp);
    return (await resp.json()) as ReportAccepted;
  }

  /** Fetch one page of the authenticated tenant's reports, newest first. */
  async listReports(options: ListReportsOptions = {}): Promise<ReportPage> {
    const params = new URLSearchParams();
    if (options.cursor !== undefined) params.set("cursor", options.cursor);
    if (options.limit !== undefined) params.set("limit", String(options.limit));
    const query = params.toString();
    const response = await this.fetchImpl(`${this.baseUrl}/v1/reports${query ? `?${query}` : ""}`, {
      method: "GET",
      headers: this.authHeaders(),
    });
    await this.raiseForResponse(response);
    return (await response.json()) as ReportPage;
  }

  private async resolveReporterHash(options: ReportOptions): Promise<string> {
    if (options.reporterId !== undefined && options.reporterIdHash !== undefined) {
      throw new Error("Pass either reporterId or reporterIdHash, not both");
    }
    if (options.reporterIdHash !== undefined) {
      if (!SHA256_HEX_RE.test(options.reporterIdHash)) {
        throw new Error("reporterIdHash must be a 64-character lowercase hex SHA-256");
      }
      return options.reporterIdHash;
    }
    if (options.reporterId !== undefined) {
      return hashReporterId(options.reporterId, options.reporterSalt ?? "");
    }
    const material = await this.loadOrCreateSeed();
    const fpHex = this.cipher.fingerprintHex(material.seed);
    return hashReporterId(`key-fp:${fpHex}`, options.reporterSalt ?? "");
  }
}
