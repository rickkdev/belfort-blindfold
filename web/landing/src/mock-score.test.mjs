import { ReadableStream } from "node:stream/web";
import { describe, expect, it } from "vitest";
import handler from "../api/mock-score.mjs";
import { MAX_TEXT_LENGTH } from "./server/mock-score-features.mjs";
import { scoreMessage } from "./server/mock-score.mjs";

const { Request } = globalThis;
const url = "https://example.test/api/mock-score";
const phishing =
  "Urgent: Your account has been suspended. Verify your account information and password immediately at https://example.invalid/verify to restore access.";
const benign =
  "Hi Sam, can we move our project meeting to Thursday afternoon? I'll bring the updated notes. Thanks!";

function post(body) {
  return handler.fetch(
    new Request(url, {
      method: "POST",
      headers: { "Content-Type": "application/json; charset=utf-8" },
      body,
    }),
  );
}

describe("mock-v1 preview scorer", () => {
  it("flags the phishing example but not the benign example", () => {
    const suspicious = scoreMessage(phishing, "email");
    const ordinary = scoreMessage(benign, "email");
    expect(suspicious).toEqual({
      flagged: true,
      score: expect.any(Number),
      threshold: ordinary.threshold,
    });
    expect(suspicious.score).toBeGreaterThanOrEqual(suspicious.threshold);
    expect(suspicious.score).toBeLessThanOrEqual(1);
    expect(ordinary).toMatchObject({ flagged: false });
    expect(ordinary.score).toBeLessThan(ordinary.threshold);
    expect(ordinary.score).toBeGreaterThanOrEqual(0);
  });

  it("uses a separate score and threshold for SMS", () => {
    const text = "Running a few minutes late. See you at the cafe soon!";
    const sms = scoreMessage(text, "sms");
    const email = scoreMessage(text, "email");
    expect(sms.flagged).toBe(false);
    expect(sms.threshold).not.toBe(email.threshold);
    expect(sms.score).not.toBe(email.score);
  });

  it.each(["こんにちは、会議は明日です", "🙂"])(
    "does not score text with no features: %s",
    (text) => {
      expect(scoreMessage(text, "email")).toBeNull();
      expect(scoreMessage(text, "sms")).toBeNull();
    },
  );
});

describe("POST /api/mock-score", () => {
  it.each([
    [phishing, "email", true],
    [benign, "email", false],
    ["Running late. See you soon!", "sms", false],
  ])("returns a preview verdict for %s (%s)", async (text, channel, flagged) => {
    const response = await post(JSON.stringify({ text, channel }));
    expect(response.status).toBe(200);
    expect(response.headers.get("cache-control")).toBe("no-store");
    const result = await response.json();
    expect(result).toEqual({
      model_version: "mock-v1",
      score: expect.any(Number),
      flagged,
      threshold: expect.any(Number),
      request_id: expect.stringMatching(/^[a-f0-9-]{36}$/),
      latency_ms: expect.any(Number),
    });
    expect(result).toMatchObject(scoreMessage(text, channel));
    expect(result.latency_ms).toBeGreaterThanOrEqual(0);
  });

  it("rejects non-POST requests and non-JSON bodies", async () => {
    const wrongMethod = await handler.fetch(new Request(url));
    expect(wrongMethod.status).toBe(405);
    expect(wrongMethod.headers.get("allow")).toBe("POST");
    const wrongType = await handler.fetch(new Request(url, { method: "POST", body: "{}" }));
    expect(wrongType.status).toBe(415);
  });

  it.each([
    "{",
    "null",
    JSON.stringify({ text: " ", channel: "email" }),
    JSON.stringify({ text: "hello", channel: "chat" }),
    JSON.stringify({ text: "hello" }),
  ])("rejects invalid JSON or fields without echoing input: %s", async (body) => {
    const response = await post(body);
    expect(response.status).toBe(400);
    expect(await response.json()).toEqual({ error: expect.any(String) });
  });

  it("accepts text at the limit and rejects longer text", async () => {
    const makeBody = (length) => JSON.stringify({ text: "a".repeat(length), channel: "sms" });
    expect((await post(makeBody(MAX_TEXT_LENGTH))).status).toBe(200);
    expect((await post(makeBody(MAX_TEXT_LENGTH + 1))).status).toBe(413);
  });

  it("returns an unscorable error rather than a verdict for unsupported text", async () => {
    const response = await post(JSON.stringify({ text: "こんにちは", channel: "email" }));
    expect(response.status).toBe(422);
    expect(await response.json()).toEqual({
      error: "This preview needs text containing letters A–Z or digits 0–9.",
    });
  });

  it("caps oversized streamed bodies without Content-Length", async () => {
    const body = new ReadableStream({
      start(controller) {
        controller.enqueue(new Uint8Array(40_000));
        controller.enqueue(new Uint8Array(20_000));
        controller.close();
      },
    });
    const request = new Request(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      duplex: "half",
    });
    expect((await handler.fetch(request)).status).toBe(413);
  });
});
