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
 * `// @vitest-environment jsdom` docblock, which is Vitest's standard
 * mechanism and keeps jsdom out of non-DOM workers.
 */
export default defineConfig({
  plugins: [react()],
});
