import tailwindcss from "@tailwindcss/postcss";
import { defineConfig } from "astro/config";

export default defineConfig({
  output: "static",
  vite: { css: { postcss: { plugins: [tailwindcss()] } } },
});
