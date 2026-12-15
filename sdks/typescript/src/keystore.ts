/** Client-side key generation and storage for Blindfold encryption seeds. */
import { randomBytes } from "node:crypto";
import { chmod, mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

import { mockCiphertext } from "@belfort-blindfold/contracts";

import { CipherError } from "./errors.js";

export interface StoredKeyMaterial {
  readonly seed: Uint8Array;
  readonly keySetId?: string | undefined;
  readonly modelVersion?: string | undefined;
  readonly expiresAt?: string | undefined;
}

export interface KeyStore {
  load(): Promise<StoredKeyMaterial | undefined>;
  save(material: StoredKeyMaterial): Promise<void>;
  clear(): Promise<void>;
}

/** In-memory key store (keys are lost when the process exits). */
export class MemoryKeyStore implements KeyStore {
  private material: StoredKeyMaterial | undefined;

  constructor(initial?: StoredKeyMaterial) {
    this.material = initial;
  }

  async load(): Promise<StoredKeyMaterial | undefined> {
    return this.material;
  }

  async save(material: StoredKeyMaterial): Promise<void> {
    this.material = material;
  }

  async clear(): Promise<void> {
    this.material = undefined;
  }
}

interface KeyFilePayload {
  version: number;
  seed_b64: string;
  key_set_id: string | null;
  model_version: string | null;
  expires_at: string | null;
}

/** JSON file key store written atomically with 0o600 permissions on POSIX. */
export class FileKeyStore implements KeyStore {
  readonly path: string;

  constructor(path: string) {
    this.path = path;
  }

  async load(): Promise<StoredKeyMaterial | undefined> {
    let rawText: string;
    try {
      rawText = await readFile(this.path, "utf8");
    } catch (err) {
      if (isNodeError(err) && err.code === "ENOENT") return undefined;
      throw new CipherError(`Failed to read key store at ${this.path}: ${String(err)}`);
    }
    let parsed: Partial<KeyFilePayload>;
    try {
      parsed = JSON.parse(rawText) as Partial<KeyFilePayload>;
    } catch (err) {
      throw new CipherError(`Malformed key store JSON at ${this.path}: ${String(err)}`);
    }
    if (typeof parsed.seed_b64 !== "string") {
      throw new CipherError(`Missing seed_b64 in key store ${this.path}`);
    }
    const seed = new Uint8Array(Buffer.from(parsed.seed_b64, "base64"));
    if (seed.length !== mockCiphertext.SEED_BYTES) {
      throw new CipherError(`Invalid seed length in key store ${this.path}`);
    }
    return {
      seed,
      keySetId: typeof parsed.key_set_id === "string" ? parsed.key_set_id : undefined,
      modelVersion: typeof parsed.model_version === "string" ? parsed.model_version : undefined,
      expiresAt: typeof parsed.expires_at === "string" ? parsed.expires_at : undefined,
    };
  }

  async save(material: StoredKeyMaterial): Promise<void> {
    if (material.seed.length !== mockCiphertext.SEED_BYTES) {
      throw new CipherError(`Secret seed must be ${mockCiphertext.SEED_BYTES} bytes`);
    }
    const dir = dirname(this.path);
    await mkdir(dir, { recursive: true });
    const payload: KeyFilePayload = {
      version: 1,
      seed_b64: Buffer.from(material.seed).toString("base64"),
      key_set_id: material.keySetId ?? null,
      model_version: material.modelVersion ?? null,
      expires_at: material.expiresAt ?? null,
    };
    const unique = randomBytes(8).toString("hex");
    const tmpPath = join(dir, `.blindfold-key.${process.pid}.${unique}.tmp`);
    try {
      await writeFile(tmpPath, `${JSON.stringify(payload, null, 2)}\n`, {
        encoding: "utf8",
        mode: 0o600,
        flag: "wx",
      });
      await chmod(tmpPath, 0o600);
      await rename(tmpPath, this.path);
    } catch (err) {
      await rm(tmpPath, { force: true }).catch(() => undefined);
      throw err;
    }
  }

  async clear(): Promise<void> {
    await rm(this.path, { force: true });
  }
}

function isNodeError(err: unknown): err is NodeJS.ErrnoException {
  return err instanceof Error && "code" in err;
}
