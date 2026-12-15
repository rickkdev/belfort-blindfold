import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { parse } from "yaml";
import {
  ALL_LIMITS,
  DEFAULT_MODEL_VERSION,
  EMBEDDER_NAME,
  EMBEDDER_REVISION,
  EMBEDDING_DIM,
  ERROR_CODES,
  HIDDEN_DIM,
  type ScoreRequest,
  mockCiphertext as mc,
} from "../src/index.js";

const root = (p: string) => fileURLToPath(new URL(`../../../${p}`, import.meta.url));
const spec = parse(readFileSync(root("contracts/openapi.yaml"), "utf8"));
const vectors = JSON.parse(readFileSync(root("contracts/test-vectors/mock-v1.json"), "utf8")) as {
  seed_hex: string;
  fingerprint_hex: string;
  evaluation_key_b64: string;
  cases: {
    name: string;
    kind: 1 | 2;
    nonce_hex: string;
    values: number[];
    ciphertext_b64: string;
  }[];
};
const seed = new Uint8Array(Buffer.from(vectors.seed_hex, "hex"));

describe("openapi constants", () => {
  it("limits match x-blindfold-limits", () => {
    expect(spec.info["x-blindfold-limits"]).toEqual(ALL_LIMITS);
  });
  it("model spec matches x-blindfold-model", () => {
    const m = spec.info["x-blindfold-model"];
    expect([m.embedder, m.embedder_revision, m.embedding_dim, m.hidden_dim]).toEqual([
      EMBEDDER_NAME,
      EMBEDDER_REVISION,
      EMBEDDING_DIM,
      HIDDEN_DIM,
    ]);
  });
  it("error codes match the ErrorCode enum", () => {
    expect(ERROR_CODES).toEqual(spec.components.schemas.ErrorCode.enum);
  });
});

describe("mock-v1 codec", () => {
  it("matches the shared Python vectors byte for byte", () => {
    expect(Buffer.from(mc.fingerprint(seed)).toString("hex")).toBe(vectors.fingerprint_hex);
    expect(mc.evaluationKeyB64(seed)).toBe(vectors.evaluation_key_b64);
    for (const c of vectors.cases) {
      const nonce = new Uint8Array(Buffer.from(c.nonce_hex, "hex"));
      expect(mc.toB64(mc.encrypt(seed, c.values, c.kind, nonce)), c.name).toBe(c.ciphertext_b64);
      expect(mc.decrypt(seed, mc.fromB64(c.ciphertext_b64), c.kind), c.name).toEqual(c.values);
    }
  });

  it("round trips a 384-dim embedding into a contract-shaped request", () => {
    const key = mc.generateSeed();
    const embedding = Array.from({ length: EMBEDDING_DIM }, (_, i) => Math.sin(i));
    const blob = mc.encrypt(key, embedding);
    expect(blob.length).toBe(3144);
    const request: ScoreRequest = {
      model_version: DEFAULT_MODEL_VERSION,
      key_set_id: `ks_${"0".repeat(32)}`,
      ciphertext_encoding: "mock-v1",
      ciphertext: mc.toB64(blob),
    };
    expect(mc.decrypt(key, mc.fromB64(request.ciphertext))).toEqual(embedding);
  });

  it("rejects wrong keys and tampering", () => {
    const blob = mc.encrypt(seed, [1, 2, 3]);
    expect(() => mc.decrypt(mc.generateSeed(), blob)).toThrow(/fingerprint/);
    const tampered = new Uint8Array(blob);
    tampered[45] = (tampered[45] ?? 0) ^ 1;
    expect(() => mc.decrypt(seed, tampered)).toThrow(/tag/);
    expect(() => mc.decrypt(seed, blob, mc.Kind.OUTPUT)).toThrow(/kind/);
  });
});
