import path from "node:path";

import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

/**
 * Vitest configuration (roadmap P8, decision Q4).
 *
 * Test command is `npm test` = `vitest run` (non-watch, CI-friendly);
 * `npm run test:watch` runs the interactive watcher for local iteration.
 *
 * No global test `environment` is set (Vitest's default `node` applies):
 * the P8 data-module tests are pure Node (fs/process/env/fetch), and
 * importing jsdom inside every test worker proved unreliable on this
 * repo's slow WSL/drvfs filesystem (intermittent "Timeout waiting for
 * worker to respond" during worker startup — a worker cannot report ready
 * while it is still importing jsdom; observed with both the default forks
 * pool and `pool: "threads"`). DOM-rendering tests (milestones P9+,
 * @testing-library/react) must opt in per file with a
 * `// @vitest-environment <env>` docblock, which is Vitest's standard
 * mechanism and keeps the DOM implementation out of non-DOM workers.
 *
 * Environment caveat: jsdom specifically does NOT work in this repo — its
 * full import measures ~104s on this WSL/drvfs filesystem, longer than
 * Vitest's hardcoded 60s worker-start budget, so a jsdom worker can never
 * report ready in time. happy-dom boots in ~30s and is the working
 * per-file opt-in for DOM tests (the P10 chart-primitive tests use
 * `// @vitest-environment happy-dom`); use happy-dom for any new DOM test
 * file.
 */
export default defineConfig({
  plugins: [react()],
  resolve: {
    // Mirror tsconfig.json's `@/*` path alias so Vitest resolves the same
    // value imports the source files use (e.g. `@/routes`, `@/data/...`).
    // Next.js honours the tsconfig `paths` entry at build time; Vitest does
    // not, so without this alias a test that value-imports from `@/` fails
    // with "Failed to resolve import" (type-only imports are erased and
    // therefore never hit it).
    alias: {
      "@": path.join(process.cwd(), "src"),
    },
  },
});
