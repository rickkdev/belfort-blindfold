/** Ciphertext backend abstraction and the dev-only `mock-v1` implementation. */
import {
  MAX_CIPHERTEXT_BASE64_CHARS,
  MAX_CIPHERTEXT_BYTES,
  mockCiphertext,
  type CiphertextEncoding,
} from "@belfort-blindfold/contracts";

import { CipherError } from "./errors.js";

export interface CipherBackend {
  readonly encoding: CiphertextEncoding;
  generateSeed(): Uint8Array;
  evaluationKeyB64(seed: Uint8Array): string;
  fingerprintHex(seed: Uint8Array): string;
  encryptEmbedding(seed: Uint8Array, values: readonly number[]): string;
  decryptLogit(seed: Uint8Array, ciphertextB64: string): number;
}

/**
 * Dev-only `mock-v1` codec (`contracts/mock-ciphertext.md`).
 *
 * NOT real encryption: the local mock scorer holds the same seed to unmask inputs.
 * Never send real user data through `mock-v1`.
 */
export class MockV1Cipher implements CipherBackend {
  readonly encoding: CiphertextEncoding = "mock-v1";

  generateSeed(): Uint8Array {
    return mockCiphertext.generateSeed();
  }

  evaluationKeyB64(seed: Uint8Array): string {
    try {
      return mockCiphertext.evaluationKeyB64(seed);
    } catch (err) {
      throw new CipherError(err instanceof Error ? err.message : String(err));
    }
  }

  fingerprintHex(seed: Uint8Array): string {
    try {
      return Buffer.from(mockCiphertext.fingerprint(seed)).toString("hex");
    } catch (err) {
      throw new CipherError(err instanceof Error ? err.message : String(err));
    }
  }

  encryptEmbedding(seed: Uint8Array, values: readonly number[]): string {
    let blob: Uint8Array;
    try {
      blob = mockCiphertext.encrypt(seed, values, mockCiphertext.Kind.INPUT);
    } catch (err) {
      throw new CipherError(err instanceof Error ? err.message : String(err));
    }
    if (blob.length > MAX_CIPHERTEXT_BYTES) {
      throw new CipherError(`Ciphertext exceeds ${MAX_CIPHERTEXT_BYTES} bytes (${blob.length})`);
    }
    const encoded = mockCiphertext.toB64(blob);
    if (encoded.length > MAX_CIPHERTEXT_BASE64_CHARS) {
      throw new CipherError(`Base64 ciphertext exceeds ${MAX_CIPHERTEXT_BASE64_CHARS} chars`);
    }
    return encoded;
  }

  decryptLogit(seed: Uint8Array, ciphertextB64: string): number {
    let values: number[];
    try {
      const blob = mockCiphertext.fromB64(ciphertextB64);
      values = mockCiphertext.decrypt(seed, blob, mockCiphertext.Kind.OUTPUT);
    } catch (err) {
      throw new CipherError(err instanceof Error ? err.message : String(err));
    }
    const logit = values[0];
    if (values.length !== 1 || logit === undefined) {
      throw new CipherError(`Expected 1 decrypted logit, got ${values.length}`);
    }
    return logit;
  }
}
