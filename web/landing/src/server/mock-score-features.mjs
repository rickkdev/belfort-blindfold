export const MAX_TEXT_LENGTH = 8192;
export const FEATURE_COUNT = 8192;

function bucket(feature) {
  let hash = 2166136261;
  for (let i = 0; i < feature.length; i++) {
    hash = Math.imul(hash ^ feature.charCodeAt(i), 16777619);
  }
  return (hash >>> 0) % FEATURE_COUNT;
}

export function featureIndices(text) {
  const words = (
    text
      .slice(0, MAX_TEXT_LENGTH)
      .normalize("NFKC")
      .toLowerCase()
      .replace(/\b(?:https?:\/\/|www\.)\S+/g, " urltoken ")
      .replace(/[0-9]+/g, "0")
      .match(/[a-z0-9]+/g) ?? []
  ).slice(0, 512);
  const features = new Set();
  for (const [i, word] of words.entries()) {
    features.add(bucket(word));
    if (i > 0) features.add(bucket(`${words[i - 1]} ${word}`));
  }
  return [...features].sort((a, b) => a - b);
}
