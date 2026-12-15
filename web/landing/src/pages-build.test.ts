import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { Window } from "happy-dom";
import { expect, it } from "vitest";

it("exports the landing page with working asset URLs under a Pages project path", () => {
  const outDir = mkdtempSync(join(tmpdir(), "blindfold-pages-"));
  const landingDir = fileURLToPath(new URL("../", import.meta.url));
  const basePath = "/belfort-blindfold";
  try {
    execFileSync(process.execPath, ["scripts/astro.mjs", "build", "--outDir", outDir], {
      cwd: landingDir,
      env: { ...process.env, BASE_URL: undefined, PAGES_BASE_PATH: basePath },
    });

    const html = readFileSync(join(outDir, "index.html"), "utf8");
    expect(html).not.toContain('action="/api/mock-score"');
    const assets = [...html.matchAll(/(?:href|src)="([^"]*\/_astro\/[^"]+)"/g)].map(
      ([, url]) => url,
    );
    expect(assets.some((url) => url.endsWith(".css"))).toBe(true);
    for (const url of assets) {
      expect(url.startsWith(`${basePath}/_astro/`)).toBe(true);
      expect(existsSync(join(outDir, url.slice(basePath.length + 1)))).toBe(true);
    }

    const { document } = new Window();
    document.body.innerHTML = html;
    expect(document.querySelector("nav a:last-child")?.getAttribute("href")).toBe(
      `${basePath}/benchmark/`,
    );
    expect(document.querySelector('nav a[href="#faq"]')?.textContent).toBe("FAQ");
    expect(document.querySelector("#hero-benchmark")?.getAttribute("href")).toBe(
      `${basePath}/benchmark/`,
    );
    const faqHeadings = Array.from(
      document.querySelectorAll("#faq h3"),
      (heading) => heading.textContent,
    );
    expect(faqHeadings).toHaveLength(4);
    expect(faqHeadings).not.toContain(
      "Could E2E messaging teams like Signal build this FHE stack in-house?",
    );
    expect(document.querySelector("#faq a")?.getAttribute("href")).toBe(`${basePath}/benchmark/`);
    expect(
      Array.from(
        document.querySelectorAll("#how-it-works .signal-path li span"),
        (label) => label.textContent,
      ),
    ).toEqual(["Device", "Server", "Device"]);
    expect(document.querySelectorAll("#use-cases dt")).toHaveLength(5);
    expect(document.querySelectorAll("#reporting ol li")).toHaveLength(3);

    const benchmarkHtml = readFileSync(join(outDir, "benchmark", "index.html"), "utf8");
    expect(benchmarkHtml).toContain(assets.find((url) => url.endsWith(".css")));
    document.body.innerHTML = benchmarkHtml;
    expect(document.querySelector("nav .brand")?.getAttribute("href")).toBe(`${basePath}/`);
    expect(document.querySelector("h1")?.textContent).toBe("Local vs. encrypted scoring");
    const rowCells = (table: number) =>
      Array.from(document.querySelectorAll("table")[table].querySelectorAll("tbody tr"), (row) =>
        Array.from(row.children, (cell) => cell.textContent),
      );
    expect(rowCells(0)).toEqual([
      ["Accuracy", "95%", "95%"],
      ["Spam recall", "90%", "90%"],
      ["False-positive rate", "0%", "0%"],
    ]);
    expect(rowCells(1)).toContainEqual(["Client wall-clock", "192.51", "324.76"]);
    expect(document.querySelector("main")?.textContent).toContain(
      "Local plaintext scoring was not timed",
    );
    expect(document.querySelector("#local-benchmark")?.textContent).toBe("10,000 held-out emails");
    expect(rowCells(2)).toContainEqual([
      "Square 384",
      "0.9918",
      "0.1%",
      "99.35%",
      "76.03%",
      "0.282%",
    ]);
    expect(rowCells(2)).toContainEqual([
      "TF-IDF + LR",
      "0.9965",
      "1.0%",
      "98.48%",
      "93.47%",
      "0.814%",
    ]);
    expect(
      document
        .querySelector('[aria-labelledby="local-benchmark"]')
        ?.textContent?.replace(/\s+/g, " "),
    ).toContain("It used no Belfort credits and did not run encrypted inference.");
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
}, 30_000);

it("puts the interactive scoring demo immediately after the intro in the root export", () => {
  const outDir = mkdtempSync(join(tmpdir(), "blindfold-root-"));
  const landingDir = fileURLToPath(new URL("../", import.meta.url));
  try {
    execFileSync(process.execPath, ["scripts/astro.mjs", "build", "--outDir", outDir], {
      cwd: landingDir,
      env: { ...process.env, BASE_URL: undefined, PAGES_BASE_PATH: undefined },
    });

    const { document } = new Window();
    document.body.innerHTML = readFileSync(join(outDir, "index.html"), "utf8");
    expect(document.querySelector("nav .brand + div a")?.getAttribute("href")).toBe(
      "#score-tester",
    );
    expect(document.querySelector("main > section:nth-child(2)")?.id).toBe("score-tester");
    const heroBenchmark = document.querySelector("main > section:first-child #hero-benchmark");
    expect(heroBenchmark?.getAttribute("href")).toBe("/benchmark/");
    expect(
      Array.from(heroBenchmark?.querySelectorAll("strong") ?? [], (stat) => stat.textContent),
    ).toEqual(["40 ms", "0/40", "15.88 MiB", "0.9918"]);
    expect(heroBenchmark?.textContent).toContain("Plaintext ROC-AUC");
    expect(heroBenchmark?.textContent).toContain("7.65e-6 max logit difference");
    const form = document.querySelector("#score-tester form");
    expect(form?.getAttribute("action")).toBe("/api/mock-score");
    expect(form?.getAttribute("aria-describedby")).toBe("score-warning");
    expect(document.querySelector("#score-warning")?.textContent).toContain("NOT CKKS encryption");
    expect(
      Array.from(form?.querySelectorAll("[data-example-text]") ?? [], (preset) =>
        preset.textContent?.trim(),
      ),
    ).toEqual(["Phishing DM", "Payment scam", "Normal chat"]);
    expect(document.querySelector("#contact-form")).toBeNull();
    expect(document.querySelector("footer a")?.getAttribute("href")).toBe(
      "https://github.com/rickkdev/belfort-blindfold",
    );
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
}, 30_000);
