# Landing page

Static belfort-blindfold landing page built with Astro and Tailwind CSS. From the repository root, run `npm ci` with Node.js 20 or later.

| Command                                   | Purpose                        |
| ----------------------------------------- | ------------------------------ |
| `npm run dev --workspace web/landing`     | Start the local dev server.    |
| `npm run build --workspace web/landing`   | Export to `web/landing/dist/`. |
| `npm run preview --workspace web/landing` | Preview the static export.     |

These scripts also work without `--workspace` from this directory. The export has no analytics, external fonts, or backend. The contact form validates locally and sends nothing. The API key section links to local mock setup; it does not issue hosted keys.
