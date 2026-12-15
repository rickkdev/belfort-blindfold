// @vitest-environment happy-dom
import { afterEach, expect, it, vi } from "vitest";
import { connectScoreTester } from "./score-tester";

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
