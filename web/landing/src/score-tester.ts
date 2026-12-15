import { MAX_TEXT_LENGTH } from "./server/mock-score-features.mjs";

type PreviewResult = {
  model_version: "mock-v1";
  score: number;
  threshold: number;
  flagged: boolean;
};

function isPreviewResult(value: unknown): value is PreviewResult {
  if (!value || typeof value !== "object") return false;
  const result = value as Partial<PreviewResult>;
  return (
    result.model_version === "mock-v1" &&
    typeof result.flagged === "boolean" &&
    typeof result.score === "number" &&
    Number.isFinite(result.score) &&
    typeof result.threshold === "number" &&
    Number.isFinite(result.threshold)
  );
}

export function connectScoreTester(form: HTMLFormElement, status: HTMLElement): void {
  const fields = form.querySelector("fieldset");
  const text = form.querySelector("textarea");
  const channel = form.querySelector("select");
  if (!fields || !text || !channel) return;

  fields.disabled = false;
  form.addEventListener("input", () => {
    status.textContent = "";
  });

  for (const example of form.querySelectorAll<HTMLButtonElement>("[data-example-text]")) {
    example.addEventListener("click", () => {
      text.value = example.dataset.exampleText ?? "";
      channel.value = example.dataset.exampleChannel ?? "email";
      status.textContent = "";
      text.focus();
    });
  }

  let pending = false;
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (pending || !form.reportValidity()) return;
    if (!text.value.trim()) {
      status.textContent = "Enter a synthetic message to score.";
      return;
    }
    if (text.value.length > MAX_TEXT_LENGTH) {
      status.textContent = `Message is too long. Use at most ${MAX_TEXT_LENGTH.toLocaleString("en-US")} characters.`;
      return;
    }

    pending = true;
    fields.disabled = true;
    status.textContent = "Scoring…";
    try {
      const response = await fetch(form.action, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text.value, channel: channel.value }),
      });
      if (response.status === 413 || response.status === 422) {
        const problem: unknown = await response.json();
        if (
          problem &&
          typeof problem === "object" &&
          "error" in problem &&
          typeof problem.error === "string"
        ) {
          status.textContent = problem.error;
          return;
        }
      }
      if (!response.ok) throw new Error("Scoring request failed");
      const result: unknown = await response.json();
      if (!isPreviewResult(result)) throw new Error("Unexpected scoring response");

      const verdict = result.flagged ? "Flagged" : "Not flagged";
      status.textContent = `${verdict} · Score ${result.score.toFixed(4)} · Threshold ${result.threshold.toFixed(4)}`;
    } catch {
      status.textContent = "The preview server could not score this message. Try again.";
    } finally {
      fields.disabled = false;
      pending = false;
    }
  });
}
