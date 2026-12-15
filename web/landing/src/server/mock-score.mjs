import { Buffer } from "node:buffer";
import { featureIndices } from "./mock-score-features.mjs";
import artifact from "./mock-score-model.json" with { type: "json" };

function unpack({ intercept, threshold, weights_f32le }) {
  const bytes = Buffer.from(weights_f32le, "base64");
  const weights = Float32Array.from({ length: bytes.length / 4 }, (_, i) =>
    bytes.readFloatLE(i * 4),
  );
  return { intercept, threshold, weights };
}

const models = { email: unpack(artifact.models.email), sms: unpack(artifact.models.sms) };

export function scoreMessage(text, channel) {
  const indices = featureIndices(text);
  if (indices.length === 0) return null;

  const { intercept, threshold, weights } = models[channel];
  let logit = intercept;
  for (const index of indices) logit += weights[index];
  const score = 1 / (1 + Math.exp(-logit));
  return { score, flagged: score >= threshold, threshold };
}
