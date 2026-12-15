import tailwindcss from "@tailwindcss/postcss";
import { defineConfig } from "astro/config";
import process from "node:process";

export default defineConfig({
  output: "static",
  base: process.env.PAGES_BASE_PATH || "/",
  vite: { css: { postcss: { plugins: [tailwindcss()] } } },
});
