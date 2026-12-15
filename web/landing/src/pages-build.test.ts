import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

it("exports the landing page with working asset URLs under a Pages project path", () => {
  const outDir = mkdtempSync(join(tmpdir(), "blindfold-pages-"));
  const landingDir = fileURLToPath(new URL("../", import.meta.url));
  const basePath = "/belfort-blindfold";
  try {
    execFileSync(process.execPath, ["scripts/astro.mjs", "build", "--outDir", outDir], {
      cwd: landingDir,
      env: { ...process.env, PAGES_BASE_PATH: basePath },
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
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
}, 30_000);
