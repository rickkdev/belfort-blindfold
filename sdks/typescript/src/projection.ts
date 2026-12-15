/**
 * Optional fixed seeded orthogonal projection for client-side dimensionality reduction.
 *
 * Matches the Python SDK's `OrthogonalProjector` bit-for-bit for the same `(inputDim, outputDim, seed)`.
 */
import { createHash } from "node:crypto";

import { EMBEDDING_DIM } from "@belfort-blindfold/contracts";

const DOMAIN = Buffer.from("blindfold-orthogonal-projection-v1", "ascii");
const TWO_PI = 2 * Math.PI;
const U53_SCALE = 2 ** 53;

function deterministicGaussians(count: number, seed: number): number[] {
  const seedBuf = Buffer.alloc(8);
  seedBuf.writeBigUInt64BE(BigInt.asUintN(64, BigInt(seed)));
  const out: number[] = [];
  let counter = 0;

  while (out.length < count) {
    const ctrBuf = Buffer.alloc(4);
    ctrBuf.writeUInt32BE(counter);
    counter += 1;
    const digest = createHash("sha256").update(DOMAIN).update(seedBuf).update(ctrBuf).digest();

    for (const offset of [0, 16] as const) {
      if (out.length >= count) break;
      const a = digest.readBigUInt64BE(offset);
      const b = digest.readBigUInt64BE(offset + 8);
      const u1 = (Number(a >> 11n) + 1) / (U53_SCALE + 1);
      const u2 = Number(b >> 11n) / U53_SCALE;
      const radius = Math.sqrt(-2 * Math.log(u1));
      const theta = TWO_PI * u2;
      out.push(radius * Math.cos(theta));
      if (out.length < count) {
        out.push(radius * Math.sin(theta));
      }
    }
  }
  return out;
}

function orthonormalizeRows(rows: number[][]): readonly (readonly number[])[] {
  const basis: number[][] = [];
  for (const row of rows) {
    const vec = [...row];
    for (const prev of basis) {
      let dot = 0;
      for (let i = 0; i < vec.length; i++) {
        dot += (vec[i] ?? 0) * (prev[i] ?? 0);
      }
      for (let i = 0; i < vec.length; i++) {
        vec[i] = (vec[i] ?? 0) - dot * (prev[i] ?? 0);
      }
    }
    let normSq = 0;
    for (const v of vec) normSq += v * v;
    const norm = Math.sqrt(normSq);
    if (norm === 0) {
      throw new Error("Degenerate projection matrix row during orthonormalization");
    }
    basis.push(vec.map((v) => v / norm));
  }
  return basis;
}

export interface SeededProjectorOptions {
  inputDim?: number;
  seed?: number;
}

/** Fixed linear projection `y = P @ x` with orthonormal rows (`P @ P^T = I`). */
export class OrthogonalProjector {
  readonly inputDim: number;
  readonly outputDim: number;
  readonly matrix: readonly (readonly number[])[];

  constructor(matrix: readonly (readonly number[])[]) {
    const first = matrix[0];
    if (!first || first.length === 0) {
      throw new Error("Projection matrix must be non-empty");
    }
    const inputDim = first.length;
    const copied: number[][] = [];
    for (const row of matrix) {
      if (row.length !== inputDim) {
        throw new Error("Projection matrix rows must all have the same length");
      }
      copied.push(row.map(Number));
    }
    this.matrix = copied;
    this.inputDim = inputDim;
    this.outputDim = copied.length;
  }

  static seeded(outputDim: number, options: SeededProjectorOptions = {}): OrthogonalProjector {
    const inputDim = options.inputDim ?? EMBEDDING_DIM;
    const seed = options.seed ?? 0;
    if (!Number.isInteger(outputDim) || outputDim <= 0 || outputDim > inputDim) {
      throw new Error(`outputDim must be an integer in 1..${inputDim}, got ${outputDim}`);
    }
    const draws = deterministicGaussians(outputDim * inputDim, seed);
    const rawRows: number[][] = [];
    for (let i = 0; i < outputDim; i++) {
      rawRows.push(draws.slice(i * inputDim, (i + 1) * inputDim));
    }
    return new OrthogonalProjector(orthonormalizeRows(rawRows));
  }

  project(vector: readonly number[]): number[] {
    if (vector.length !== this.inputDim) {
      throw new Error(`Expected ${this.inputDim}-dim vector, got ${vector.length}`);
    }
    return this.matrix.map((row) => {
      let acc = 0;
      for (let i = 0; i < this.inputDim; i++) {
        acc += (row[i] ?? 0) * (vector[i] ?? 0);
      }
      return acc;
    });
  }
}
