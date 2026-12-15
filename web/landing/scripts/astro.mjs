import { spawnSync } from "node:child_process";
import process from "node:process";

const [command, ...args] = process.argv.slice(2);
const result = spawnSync("astro", [command, ...args], {
  env: { ...process.env, ASTRO_TELEMETRY_DISABLED: "1" },
  shell: process.platform === "win32",
  stdio: "inherit",
});
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
