/** The `mock-v1` ciphertext codec (contracts/mock-ciphertext.md). NOT encryption. Node only. */
import { createHash, createHmac, randomBytes, timingSafeEqual } from "node:crypto";

export const MAGIC = Buffer.from("BBM1", "ascii");
export const SEED_BYTES = 32;
export const FINGERPRINT_BYTES = 16;
export const NONCE_BYTES = 16;
export const TAG_BYTES = 32;
export const HEADER_BYTES = 4 + 1 + 1 + 2 + FINGERPRINT_BYTES + NONCE_BYTES;

export const Kind = { INPUT: 1, OUTPUT: 2 } as const;
export type Kind = (typeof Kind)[keyof typeof Kind];

export class MockCiphertextError extends Error {}

export function generateSeed(): Uint8Array {
  return new Uint8Array(randomBytes(SEED_BYTES));
}

export function fingerprint(seed: Uint8Array): Uint8Array {
  checkSeed(seed);
  const digest = createHash("sha256").update("blindfold-mock-v1/fingerprint").update(seed).digest();
  return new Uint8Array(digest.subarray(0, FINGERPRINT_BYTES));
}

/** The `mock_evaluation_key` a client registers with POST /v1/key-sets. */
export function evaluationKeyB64(seed: Uint8Array): string {
  checkSeed(seed);
  return Buffer.from(seed).toString("base64");
}

export function encrypt(
  seed: Uint8Array,
  values: readonly number[],
  kind: Kind = Kind.INPUT,
  nonce: Uint8Array = randomBytes(NONCE_BYTES),
): Uint8Array {
  checkSeed(seed);
  if (values.length < 1 || values.length > 0xffff) {
    throw new MockCiphertextError("value count must be 1..65535");
  }
  if (nonce.length !== NONCE_BYTES) throw new MockCiphertextError("nonce must be 16 bytes");
  const bodyLength = HEADER_BYTES + 8 * values.length;
  const out = Buffer.alloc(bodyLength + TAG_BYTES);
  MAGIC.copy(out, 0);
  out.writeUInt8(kind, 4);
  out.writeUInt8(0, 5);
  out.writeUInt16BE(values.length, 6);
  out.set(fingerprint(seed), 8);
  out.set(nonce, 24);
  const stream = keystream(seed, nonce, 8 * values.length);
  values.forEach((value, i) => {
    out.writeDoubleBE(value, HEADER_BYTES + 8 * i);
  });
  for (let i = 0; i < stream.length; i++) {
    out[HEADER_BYTES + i] = (out[HEADER_BYTES + i] ?? 0) ^ (stream[i] ?? 0);
  }
  out.set(hmac(seed, out.subarray(0, bodyLength)), bodyLength);
  return new Uint8Array(out);
}

export function decrypt(seed: Uint8Array, blob: Uint8Array, expectedKind?: Kind): number[] {
  checkSeed(seed);
  const buf = Buffer.from(blob);
  if (buf.length < HEADER_BYTES + TAG_BYTES || !buf.subarray(0, 4).equals(MAGIC)) {
    throw new MockCiphertextError("not a mock-v1 ciphertext");
  }
  const kind = buf.readUInt8(4);
  if (kind !== Kind.INPUT && kind !== Kind.OUTPUT) {
    throw new MockCiphertextError(`unknown kind ${kind}`);
  }
  if (expectedKind !== undefined && kind !== expectedKind) {
    throw new MockCiphertextError(`expected kind ${expectedKind}, got ${kind}`);
  }
  const count = buf.readUInt16BE(6);
  if (buf.length !== HEADER_BYTES + 8 * count + TAG_BYTES) {
    throw new MockCiphertextError("length does not match value count");
  }
  if (!timingSafeEqual(buf.subarray(8, 24), fingerprint(seed))) {
    throw new MockCiphertextError("key fingerprint does not match");
  }
  const bodyLength = buf.length - TAG_BYTES;
  if (!timingSafeEqual(buf.subarray(bodyLength), hmac(seed, buf.subarray(0, bodyLength)))) {
    throw new MockCiphertextError("tag check failed");
  }
  const stream = keystream(seed, buf.subarray(24, 40), 8 * count);
  const plain = Buffer.alloc(8 * count);
  for (let i = 0; i < plain.length; i++) {
    plain[i] = (buf[HEADER_BYTES + i] ?? 0) ^ (stream[i] ?? 0);
  }
  return Array.from({ length: count }, (_, i) => plain.readDoubleBE(8 * i));
}

export function toB64(blob: Uint8Array): string {
  return Buffer.from(blob).toString("base64");
}

export function fromB64(value: string): Uint8Array {
  if (!/^[A-Za-z0-9+/]*={0,2}$/.test(value) || value.length % 4 !== 0) {
    throw new MockCiphertextError("ciphertext is not valid base64");
  }
  return new Uint8Array(Buffer.from(value, "base64"));
}

function checkSeed(seed: Uint8Array): void {
  if (seed.length !== SEED_BYTES) throw new MockCiphertextError("secret seed must be 32 bytes");
}

function hmac(seed: Uint8Array, data: Uint8Array): Buffer {
  return createHmac("sha256", seed).update(data).digest();
}

function keystream(seed: Uint8Array, nonce: Uint8Array, length: number): Buffer {
  const blocks: Buffer[] = [];
  for (let i = 0; i * 32 < length; i++) {
    const counter = Buffer.alloc(4);
    counter.writeUInt32BE(i);
    blocks.push(createHash("sha256").update(seed).update(nonce).update(counter).digest());
  }
  return Buffer.concat(blocks).subarray(0, length);
}
