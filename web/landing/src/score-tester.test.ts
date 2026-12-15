// @vitest-environment happy-dom
import { afterEach, expect, it, vi } from "vitest";
import { connectScoreTester } from "./score-tester";
import { MAX_TEXT_LENGTH } from "./server/mock-score-features.mjs";

afterEach(() => {
  vi.unstubAllGlobals();
});

it("fills an example, sends it to the scoring API and displays the server verdict", async () => {
  const form = document.createElement("form");
  form.action = "/api/mock-score";
  form.innerHTML = `
    <fieldset disabled>
      <select><option value="email">Email</option><option value="sms">SMS</option></select>
      <textarea required></textarea>
      <button type="button" data-example-text="Synthetic example" data-example-channel="sms">Example</button>
    </fieldset>
  `;
  const status = document.createElement("p");
  const fetchMock = vi.fn(async () =>
    Response.json({ model_version: "mock-v1", flagged: true, score: 0.8, threshold: 0.5 }),
  );
  vi.stubGlobal("fetch", fetchMock);
  connectScoreTester(form, status);

  form.querySelector("button")?.click();
  const submit = new Event("submit", { cancelable: true });
  form.dispatchEvent(submit);

  expect(submit.defaultPrevented).toBe(true);
  expect(fetchMock).toHaveBeenCalledWith(form.action, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: "Synthetic example", channel: "sms" }),
  });
  await vi.waitFor(() =>
    expect(status.textContent).toBe("Flagged · Score 0.8000 · Threshold 0.5000"),
  );
});

it.each([
  {
    label: "unsupported text",
    text: "こんにちは",
    error: "This preview needs text containing letters A–Z or digits 0–9.",
    sent: true,
  },
  {
    label: "oversized text",
    text: "x".repeat(MAX_TEXT_LENGTH + 1),
    error: "Message is too long. Use at most 8,192 characters.",
    sent: false,
  },
])("shows a visible error without a verdict for $label", async ({ text, error, sent }) => {
  const form = document.createElement("form");
  form.innerHTML =
    "<fieldset><select><option value=email>Email</option></select><textarea></textarea></fieldset>";
  const textarea = form.querySelector("textarea");
  if (!textarea) throw new Error("Missing textarea");
  textarea.value = text;
  const status = document.createElement("p");
  const fetchMock = vi.fn(async () => Response.json({ error }, { status: 422 }));
  vi.stubGlobal("fetch", fetchMock);
  connectScoreTester(form, status);
  form.dispatchEvent(new Event("submit", { cancelable: true }));
  await vi.waitFor(() => expect(status.textContent).toBe(error));
  expect(textarea.value).toBe(text);
  expect(fetchMock).toHaveBeenCalledTimes(sent ? 1 : 0);
});
