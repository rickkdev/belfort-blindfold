import { Buffer } from "node:buffer";
import { randomUUID } from "node:crypto";
import { performance } from "node:perf_hooks";
import { TextDecoder } from "node:util";
import { MAX_TEXT_LENGTH } from "../src/server/mock-score-features.mjs";
import { scoreMessage } from "../src/server/mock-score.mjs";

const MAX_BODY_BYTES = MAX_TEXT_LENGTH * 6 + 256;

function json(body, status = 200, headers = {}) {
  return globalThis.Response.json(body, {
    status,
    headers: { ...headers, "Cache-Control": "no-store" },
  });
}

function payloadTooLarge() {
  return json({ error: `Send no more than ${MAX_TEXT_LENGTH} characters of text.` }, 413);
}

export default {
  async fetch(request) {
    const started = performance.now();
    if (request.method !== "POST") return json({ error: "Use POST." }, 405, { Allow: "POST" });
    const type = request.headers.get("content-type")?.split(";", 1)[0]?.trim().toLowerCase();
    if (type !== "application/json") return json({ error: "Use application/json." }, 415);
    if (Number(request.headers.get("content-length")) > MAX_BODY_BYTES) return payloadTooLarge();
    if (!request.body) return json({ error: "Send a JSON object with text and channel." }, 400);

    let payload;
    try {
      const chunks = [];
      let bytes = 0;
      for await (const chunk of request.body) {
        bytes += chunk.byteLength;
        if (bytes > MAX_BODY_BYTES) return payloadTooLarge();
        chunks.push(chunk);
      }
      payload = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(Buffer.concat(chunks)));
    } catch {
      return json({ error: "Send a valid JSON body." }, 400);
    }

    const { text, channel } = payload ?? {};
    if (typeof text !== "string" || !text.trim()) {
      return json({ error: "Enter text to score." }, 400);
    }
    if (text.length > MAX_TEXT_LENGTH) return payloadTooLarge();
    if (channel !== "email" && channel !== "sms") {
      return json({ error: "Choose email or sms." }, 400);
    }

    const result = scoreMessage(text, channel);
    if (!result) {
      return json({ error: "This preview needs text containing letters A–Z or digits 0–9." }, 422);
    }

    return json({
      model_version: "mock-v1",
      ...result,
      request_id: randomUUID(),
      latency_ms: Math.round(performance.now() - started),
    });
  },
};
