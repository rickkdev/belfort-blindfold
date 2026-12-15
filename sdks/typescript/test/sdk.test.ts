import { createHash, randomBytes } from "node:crypto";
import { mkdtemp, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  DEFAULT_MODEL_VERSION,
  EMBEDDER_REVISION,
  EMBEDDER_VERSION,
  mockCiphertext,
  type KeySetCreateRequest,
  type ReportRequest,
  type ScoreRequest,
} from "@belfort-blindfold/contracts";
import { describe, expect, it } from "vitest";

import {
  ApiError,
  BlindfoldClient,
  CallableEmbedder,
  CipherError,
  ConsentRequiredError,
  FileKeyStore,
  MockV1Cipher,
  ModelVersionMismatchError,
  OrthogonalProjector,
  TransformersJsEmbedder,
  hashReporterId,
  l2Normalize,
  normalizeText,
  sigmoid,
} from "../src/index.js";

function deterministicEmbed(text: string): number[] {
  const digest = createHash("sha256").update(text, "utf8").digest();
  const values = Array.from({ length: 384 }, (_, i) => {
    const byte = digest[i % digest.length] ?? 0;
    return ((byte + i) % 251) / 251 - 0.5;
  });
  return l2Normalize(values);
}

function createMockFetch(serverModelVersion = DEFAULT_MODEL_VERSION): {
  fetchImpl: typeof globalThis.fetch;
  reports: ReportRequest[];
  keySetRegistrations: number;
  clearKeySets: () => void;
} {
  const keySets = new Map<string, { seed: Uint8Array; modelVersion: string }>();
  const reports: ReportRequest[] = [];
  const state = { keySetRegistrations: 0 };

  const fetchImpl: typeof globalThis.fetch = async (input, init) => {
    const url =
      typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const path = new URL(url).pathname;
    const method = (init?.method ?? "GET").toUpperCase();
    const bodyText = typeof init?.body === "string" ? init.body : "";

    if (method === "GET" && path === "/v1/models") {
      return jsonResponse(200, {
        live_model_version: serverModelVersion,
        models: [
          {
            model_version: serverModelVersion,
            status: "live",
            embedder: {
              name: "sentence-transformers/all-MiniLM-L6-v2",
              revision: EMBEDDER_REVISION,
              license: "Apache-2.0",
              dimensions: 384,
              max_tokens: 256,
              normalized: true,
            },
            head: {
              architecture: "square_mlp",
              input_dim: 384,
              hidden_dim: 32,
              activation: "square",
              output: "logit",
            },
            ciphertext_encodings: ["mock-v1"],
            created_at: "2026-12-15T10:00:00Z",
          },
        ],
      });
    }

    if (method === "POST" && path === "/v1/key-sets") {
      const req = JSON.parse(bodyText) as KeySetCreateRequest;
      if (req.model_version !== serverModelVersion) {
        return jsonResponse(409, {
          error: {
            code: "model_version_mismatch",
            message: `Unknown model version ${req.model_version}`,
            request_id: "req_mismatch_ks",
            details: { live_model_version: serverModelVersion },
          },
        });
      }
      if (!req.mock_evaluation_key) {
        return jsonResponse(400, {
          error: {
            code: "invalid_request",
            message: "mock_evaluation_key required",
            request_id: "req_bad_ks",
          },
        });
      }
      const keySetId = `ks_${randomBytes(16).toString("hex")}`;
      const seed = new Uint8Array(Buffer.from(req.mock_evaluation_key, "base64"));
      keySets.set(keySetId, { seed, modelVersion: req.model_version });
      state.keySetRegistrations += 1;
      const now = new Date();
      const expires = new Date(now.getTime() + 86_400_000);
      return jsonResponse(201, {
        key_set_id: keySetId,
        model_version: req.model_version,
        status: "ready",
        created_at: now.toISOString(),
        expires_at: expires.toISOString(),
        eml_client_token: null,
      });
    }

    if (method === "POST" && path === "/v1/score") {
      const req = JSON.parse(bodyText) as ScoreRequest;
      if (req.model_version !== serverModelVersion) {
        return jsonResponse(409, {
          error: {
            code: "model_version_mismatch",
            message: `Unknown model version ${req.model_version}`,
            request_id: "req_mismatch_score",
            details: { live_model_version: serverModelVersion },
          },
        });
      }
      const ks = keySets.get(req.key_set_id);
      if (!ks) {
        return jsonResponse(404, {
          error: {
            code: "not_found",
            message: "Unknown key_set_id",
            request_id: "req_missing_ks",
          },
        });
      }
      const values = mockCiphertext.decrypt(
        ks.seed,
        mockCiphertext.fromB64(req.ciphertext),
        mockCiphertext.Kind.INPUT,
      );
      // Deterministic linear+square mock logit for round-trip verification.
      const logit = values.reduce((acc, v, idx) => acc + v * ((idx % 7) - 3) * 0.25, 0.35);
      const outCt = mockCiphertext.toB64(
        mockCiphertext.encrypt(ks.seed, [logit], mockCiphertext.Kind.OUTPUT),
      );
      return jsonResponse(200, {
        request_id: "req_score_ok",
        model_version: serverModelVersion,
        key_set_id: req.key_set_id,
        ciphertext_encoding: "mock-v1",
        ciphertext: outCt,
        latency_ms: 2,
      });
    }

    if (method === "POST" && path === "/v1/reports") {
      const req = JSON.parse(bodyText) as ReportRequest;
      reports.push(req);
      return jsonResponse(202, {
        report_id: `rp_${"a".repeat(26)}`,
        deduplicated: false,
        received_at: "2026-12-15T10:00:01Z",
      });
    }

    return jsonResponse(404, {
      error: { code: "not_found", message: `Unhandled ${method} ${path}`, request_id: "req_404" },
    });
  };

  return {
    fetchImpl,
    reports,
    get keySetRegistrations() {
      return state.keySetRegistrations;
    },
    clearKeySets() {
      keySets.clear();
    },
  };
}

function jsonResponse(status: number, body: unknown, headers?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", ...headers },
  });
}

describe("BlindfoldClient", () => {
  it("signs up without auth and lists reports with auth and pagination", async () => {
    const secret = `bfk_test_${"a".repeat(32)}`;
    const body = { email: "example@example.test", app_name: "SDK QA" };
    const cursor = "opaque+cursor /";
    const page = { reports: [], next_cursor: cursor };
    const fetchImpl: typeof globalThis.fetch = async (input, init) => {
      const url = new URL(String(input));
      const headers = new Headers(init?.headers);
      if (url.pathname === "/v1/signup") {
        expect(init?.method).toBe("POST");
        expect(headers.get("authorization")).toBeNull();
        expect(JSON.parse(String(init?.body))).toEqual(body);
        return jsonResponse(201, { api_key: { secret } });
      }
      expect(url.pathname).toBe("/v1/reports");
      expect(init?.method).toBe("GET");
      expect(headers.get("authorization")).toBe(`Bearer ${secret}`);
      expect(url.searchParams.get("cursor")).toBe(cursor);
      expect(url.searchParams.get("limit")).toBe("1");
      return jsonResponse(200, page);
    };
    const baseUrl = "http://mock.test/";
    const signup = await BlindfoldClient.signup(body, { baseUrl, fetch: fetchImpl });
    const client = new BlindfoldClient({
      apiKey: signup.api_key.secret,
      baseUrl,
      fetch: fetchImpl,
    });
    await expect(client.listReports({ cursor, limit: 1 })).resolves.toEqual(page);
  });

  it("matches the report character limit for non-BMP Unicode", async () => {
    const mock = createMockFetch();
    const client = new BlindfoldClient({
      apiKey: `bfk_test_${"a".repeat(32)}`,
      fetch: mock.fetchImpl,
    });
    const message = "😀".repeat(65_536);
    await client.report(message, "spam", { consent: true });
    await expect(client.report(message + "😀", "spam", { consent: true })).rejects.toThrow(
      "message exceeds 65536 characters (65537)",
    );
    expect(mock.reports.map((report) => report.message)).toEqual([message]);
  });

  it("encrypts, scores, decrypts, applies sigmoid & threshold, and caches key set", async () => {
    const mock = createMockFetch();
    const client = new BlindfoldClient({
      apiKey: `bfk_test_${"a".repeat(32)}`,
      baseUrl: "http://mock.test",
      threshold: 0.5,
      embedder: new CallableEmbedder(deterministicEmbed),
      fetch: mock.fetchImpl,
    });

    const text = "You won a prize! Claim at http://example.test/claim";
    const expectedValues = deterministicEmbed(text);
    const expectedLogit = expectedValues.reduce(
      (acc, v, idx) => acc + v * ((idx % 7) - 3) * 0.25,
      0.35,
    );
    const expectedProb = sigmoid(expectedLogit);

    const res1 = await client.score(text);
    const res2 = await client.score(text, { threshold: 0.99 });

    expect(res1.logit).toBeCloseTo(expectedLogit, 12);
    expect(res1.probability).toBeCloseTo(expectedProb, 12);
    expect(res1.flagged).toBe(expectedProb >= 0.5);
    expect(res1.modelVersion).toBe(DEFAULT_MODEL_VERSION);
    expect(res1.keySetId.startsWith("ks_")).toBe(true);
    expect(res2.keySetId).toBe(res1.keySetId);
    expect(mock.keySetRegistrations).toBe(1);
    expect(res2.flagged).toBe(expectedProb >= 0.99);

    // Simulate scorer restart losing all registered key sets; client must re-register and recover.
    mock.clearKeySets();
    const res3 = await client.score(text);
    expect(res3.keySetId).not.toBe(res1.keySetId);
    expect(mock.keySetRegistrations).toBe(2);
    expect(res3.logit).toBeCloseTo(expectedLogit, 12);
  });

  it("rejects wrong-key decryption in MockV1Cipher", () => {
    const cipher = new MockV1Cipher();
    const seedA = cipher.generateSeed();
    const seedB = cipher.generateSeed();
    const ct = mockCiphertext.toB64(
      mockCiphertext.encrypt(seedA, [1.5], mockCiphertext.Kind.OUTPUT),
    );
    expect(cipher.decryptLogit(seedA, ct)).toBeCloseTo(1.5, 12);
    expect(() => cipher.decryptLogit(seedB, ct)).toThrow(CipherError);
  });

  it("blocks report() client-side without explicit consent: true", async () => {
    let fetchCalls = 0;
    const client = new BlindfoldClient({
      apiKey: `bfk_test_${"b".repeat(32)}`,
      baseUrl: "http://mock.test",
      embedder: new CallableEmbedder(deterministicEmbed),
      fetch: async () => {
        fetchCalls += 1;
        return jsonResponse(202, {});
      },
    });

    await expect(client.report("spam text", "spam")).rejects.toBeInstanceOf(ConsentRequiredError);
    await expect(client.report("spam text", "phishing", { consent: false })).rejects.toBeInstanceOf(
      ConsentRequiredError,
    );
    await expect(
      client.report("spam text", "spam", { consent: 1 as unknown as boolean }),
    ).rejects.toBeInstanceOf(ConsentRequiredError);
    expect(fetchCalls).toBe(0);
  });

  it("sends plaintext report with hashed reporter id when consent: true", async () => {
    const mock = createMockFetch();
    const client = new BlindfoldClient({
      apiKey: `bfk_test_${"c".repeat(32)}`,
      baseUrl: "http://mock.test",
      embedder: new CallableEmbedder(deterministicEmbed),
      fetch: mock.fetchImpl,
    });

    const accepted = await client.report("Click here for free money", "phishing", {
      consent: true,
      reporterId: "user-42",
      reporterSalt: "tenant-x",
      reportedAt: new Date("2026-12-15T10:00:00Z"),
    });

    expect(accepted.report_id).toBe(`rp_${"a".repeat(26)}`);
    expect(mock.reports).toHaveLength(1);
    const sent = mock.reports[0];
    expect(sent?.message).toBe("Click here for free money");
    expect(sent?.label).toBe("phishing");
    expect(sent?.consent).toBe(true);
    expect(sent?.client_model_version).toBe(DEFAULT_MODEL_VERSION);
    expect(sent?.embedder_version).toBe(EMBEDDER_VERSION);
    expect(sent?.reporter_id_hash).toBe(hashReporterId("user-42", "tenant-x"));
    expect(JSON.stringify(sent)).not.toContain("user-42");
  });

  it("surfaces ModelVersionMismatchError on checkModelVersion() and score()", async () => {
    const mock = createMockFetch("square384@0.1.0");
    const client = new BlindfoldClient({
      apiKey: `bfk_test_${"d".repeat(32)}`,
      baseUrl: "http://mock.test",
      modelVersion: "square384@0.2.0",
      embedder: new CallableEmbedder(deterministicEmbed),
      fetch: mock.fetchImpl,
    });

    await expect(client.checkModelVersion()).rejects.toMatchObject({
      name: "ModelVersionMismatchError",
      clientModelVersion: "square384@0.2.0",
      liveModelVersion: "square384@0.1.0",
      code: "model_version_mismatch",
    });

    try {
      await client.score("mismatch message");
      expect.unreachable("Expected ModelVersionMismatchError");
    } catch (err) {
      expect(err).toBeInstanceOf(ModelVersionMismatchError);
      const mismatch = err as ModelVersionMismatchError;
      expect(mismatch.clientModelVersion).toBe("square384@0.2.0");
      expect(mismatch.liveModelVersion).toBe("square384@0.1.0");
      expect(mismatch.statusCode).toBe(409);
    }
  });

  it("persists keys with 0600 permissions in FileKeyStore", async () => {
    const dir = await mkdtemp(join(tmpdir(), "blindfold-sdk-test-"));
    try {
      const keyPath = join(dir, "nested", "keys.json");
      const store = new FileKeyStore(keyPath);
      const mock = createMockFetch();
      const client = new BlindfoldClient({
        apiKey: `bfk_test_${"e".repeat(32)}`,
        baseUrl: "http://mock.test",
        embedder: new CallableEmbedder(deterministicEmbed),
        keyStore: store,
        fetch: mock.fetchImpl,
      });

      const res = await client.score("persist me");
      const info = await stat(keyPath);
      expect(info.mode & 0o777).toBe(0o600);

      const reloaded = await store.load();
      expect(reloaded?.keySetId).toBe(res.keySetId);
      expect(reloaded?.modelVersion).toBe(DEFAULT_MODEL_VERSION);
      expect(reloaded?.seed.length).toBe(32);

      // Overlapping concurrent saves must not collide on temp files or corrupt JSON.
      await Promise.all(
        Array.from({ length: 10 }, (_, idx) =>
          store.save({
            seed: mockCiphertext.generateSeed(),
            keySetId: `ks_${idx.toString(16).padStart(32, "0")}`,
            modelVersion: DEFAULT_MODEL_VERSION,
          }),
        ),
      );
      const afterConcurrent = await store.load();
      expect(afterConcurrent?.seed.length).toBe(32);
      expect(afterConcurrent?.keySetId?.startsWith("ks_")).toBe(true);

      await store.clear();
      expect(await store.load()).toBeUndefined();
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it("builds deterministic orthonormal OrthogonalProjector matrices", () => {
    const p1 = OrthogonalProjector.seeded(16, { inputDim: 64, seed: 42 });
    const p2 = OrthogonalProjector.seeded(16, { inputDim: 64, seed: 42 });
    expect(p1.matrix).toEqual(p2.matrix);

    for (let i = 0; i < 16; i++) {
      for (let j = 0; j < 16; j++) {
        const rowI = p1.matrix[i] ?? [];
        const rowJ = p1.matrix[j] ?? [];
        let dot = 0;
        for (let k = 0; k < 64; k++) dot += (rowI[k] ?? 0) * (rowJ[k] ?? 0);
        expect(dot).toBeCloseTo(i === j ? 1 : 0, 11);
      }
    }

    const projected = p1.project(Array.from({ length: 64 }, (_, i) => i / 64));
    expect(projected).toHaveLength(16);
  });

  it("handles extreme logits, text normalization, and API Retry-After errors", async () => {
    expect(sigmoid(0)).toBe(0.5);
    expect(sigmoid(1000)).toBe(1);
    expect(sigmoid(-1000)).toBe(0);
    expect(normalizeText("  hello \n\t  world  ")).toBe("hello world");

    const embedder = new TransformersJsEmbedder();
    expect(embedder.revision).toBe(EMBEDDER_REVISION);
    expect(embedder.license).toBe("Apache-2.0");

    const client = new BlindfoldClient({
      apiKey: `bfk_test_${"f".repeat(32)}`,
      baseUrl: "http://mock.test",
      embedder: new CallableEmbedder(deterministicEmbed),
      fetch: async () =>
        jsonResponse(
          429,
          {
            error: {
              code: "rate_limited",
              message: "Too many requests",
              request_id: "req_rl",
            },
          },
          { "Retry-After": "12" },
        ),
    });

    try {
      await client.listModels();
      expect.unreachable("Expected ApiError");
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.statusCode).toBe(429);
      expect(apiErr.code).toBe("rate_limited");
      expect(apiErr.retryAfter).toBe(12);
      expect(apiErr.requestId).toBe("req_rl");
    }
  });
});
