/** Local on-device text embedding (pinned to all-MiniLM-L6-v2, Apache-2.0). */
import {
  EMBEDDER_LICENSE,
  EMBEDDER_MAX_TOKENS,
  EMBEDDER_NAME,
  EMBEDDER_REVISION,
  EMBEDDER_VERSION,
  EMBEDDING_DIM,
  MAX_REPORT_MESSAGE_CHARS,
} from "@belfort-blindfold/contracts";

import { EmbedderNotInstalledError } from "./errors.js";

export function normalizeText(text: string): string {
  return text.slice(0, MAX_REPORT_MESSAGE_CHARS).normalize("NFKC").replace(/\s+/g, " ").trim();
}

export function l2Normalize(values: readonly number[]): number[] {
  let sumSq = 0;
  for (const v of values) sumSq += v * v;
  const norm = Math.sqrt(sumSq);
  if (norm === 0) return values.map(() => 0);
  return values.map((v) => v / norm);
}

export interface Embedder {
  readonly name: string;
  readonly revision: string;
  readonly license: string;
  readonly dimensions: number;
  readonly maxTokens: number;
  readonly version: string;
  embed(text: string): Promise<number[]>;
}

type PipelineOutput = { data: Float32Array | number[] };
type FeatureExtractionPipeline = ((
  text: string,
  options: { pooling: "mean"; normalize: boolean },
) => Promise<PipelineOutput>) & {
  tokenizer?: { model_max_length?: number };
};

interface TransformersModule {
  pipeline(
    task: "feature-extraction",
    model: string,
    options?: { revision?: string; local_files_only?: boolean; dtype?: string },
  ): Promise<FeatureExtractionPipeline>;
}

export interface TransformersJsEmbedderOptions {
  /** Override model id if loading a mirrored ONNX export (defaults to pinned MiniLM). */
  modelId?: string;
  revision?: string;
  localFilesOnly?: boolean;
  dtype?: string;
}

/**
 * On-device MiniLM embedder powered by `@huggingface/transformers` (ONNX Runtime Node/Web).
 *
 * Model: sentence-transformers/all-MiniLM-L6-v2 (~22M params, 384 dims, 256 max tokens)
 * Revision: 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
 * License: Apache-2.0
 */
export class TransformersJsEmbedder implements Embedder {
  readonly name = EMBEDDER_NAME;
  readonly revision: string;
  readonly license = EMBEDDER_LICENSE;
  readonly dimensions = EMBEDDING_DIM;
  readonly maxTokens = EMBEDDER_MAX_TOKENS;
  readonly version = EMBEDDER_VERSION;

  private readonly modelId: string;
  private readonly localFilesOnly: boolean;
  private readonly dtype: string | undefined;
  private extractorPromise: Promise<FeatureExtractionPipeline> | undefined;

  constructor(options: TransformersJsEmbedderOptions = {}) {
    this.modelId = options.modelId ?? EMBEDDER_NAME;
    this.revision = options.revision ?? EMBEDDER_REVISION;
    this.localFilesOnly = options.localFilesOnly ?? false;
    this.dtype = options.dtype;
  }

  private async load(): Promise<FeatureExtractionPipeline> {
    if (!this.extractorPromise) {
      this.extractorPromise = (async () => {
        const modName = "@huggingface/transformers";
        let mod: TransformersModule;
        try {
          mod = (await import(modName)) as unknown as TransformersModule;
        } catch (err) {
          throw new EmbedderNotInstalledError(
            "Local MiniLM embedding requires @huggingface/transformers (ONNX Runtime Node/Web). " +
              "Install with: npm install @huggingface/transformers, " +
              "or pass a custom Embedder to new BlindfoldClient({ embedder }). " +
              `(${err instanceof Error ? err.message : String(err)})`,
          );
        }
        const opts: { revision?: string; local_files_only?: boolean; dtype?: string } = {
          revision: this.revision,
          local_files_only: this.localFilesOnly,
        };
        if (this.dtype !== undefined) {
          opts.dtype = this.dtype;
        }
        const extractor = await mod.pipeline("feature-extraction", this.modelId, opts);
        if (extractor.tokenizer) {
          extractor.tokenizer.model_max_length = this.maxTokens;
        }
        return extractor;
      })().catch((err: unknown) => {
        this.extractorPromise = undefined;
        throw err;
      });
    }
    return this.extractorPromise;
  }

  async embed(text: string): Promise<number[]> {
    const extractor = await this.load();
    const cleaned = normalizeText(text);
    const output = await extractor(cleaned, { pooling: "mean", normalize: true });
    const vec = Array.from(output.data, Number);
    if (vec.length !== this.dimensions) {
      throw new Error(`Expected ${this.dimensions}-dim embedding, got ${vec.length}`);
    }
    return vec;
  }
}

export interface CallableEmbedderOptions {
  dimensions?: number;
  normalize?: boolean;
  name?: string;
  revision?: string;
  license?: string;
  maxTokens?: number;
  version?: string;
}

/** Adapter turning any `(text) => number[] | Promise<number[]>` function into an Embedder. */
export class CallableEmbedder implements Embedder {
  readonly name: string;
  readonly revision: string;
  readonly license: string;
  readonly dimensions: number;
  readonly maxTokens: number;
  readonly version: string;

  private readonly fn: (text: string) => readonly number[] | Promise<readonly number[]>;
  private readonly normalize: boolean;

  constructor(
    fn: (text: string) => readonly number[] | Promise<readonly number[]>,
    options: CallableEmbedderOptions = {},
  ) {
    this.fn = fn;
    this.dimensions = options.dimensions ?? EMBEDDING_DIM;
    this.normalize = options.normalize ?? true;
    this.name = options.name ?? EMBEDDER_NAME;
    this.revision = options.revision ?? EMBEDDER_REVISION;
    this.license = options.license ?? EMBEDDER_LICENSE;
    this.maxTokens = options.maxTokens ?? EMBEDDER_MAX_TOKENS;
    this.version = options.version ?? EMBEDDER_VERSION;
  }

  async embed(text: string): Promise<number[]> {
    const raw = await this.fn(text);
    const vec = Array.from(raw, Number);
    if (vec.length !== this.dimensions) {
      throw new Error(`Expected ${this.dimensions}-dim embedding, got ${vec.length}`);
    }
    return this.normalize ? l2Normalize(vec) : vec;
  }
}
