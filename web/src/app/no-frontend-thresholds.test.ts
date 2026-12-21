// no-frontend-thresholds.test.ts — source guard for the v7 levels.
//
// Asserts that no source file under web/src still contains the removed
// frontend threshold constants, classifier or component names. The forbidden
// substrings are assembled from pieces so this guard file itself does not
// contain them.

import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

/** Root scanned by the guard: all TS/TSX under web/src. */
const SRC_DIR = path.join(process.cwd(), "src");

/**
 * Recursively collects TS/TSX files under a directory.
 *
 * @param dir - Absolute directory to walk.
 * @returns Absolute file paths, sorted for deterministic output.
 * @throws Propagates fs errors on unreadable directories/files.
 */
function collectTsFiles(dir: string): string[] {
  const out: string[] = [];
  const entries = readdirSync(dir, { withFileTypes: true }).sort((a, b) =>
    a.name.localeCompare(b.name),
  );
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectTsFiles(full));
    } else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) {
      out.push(full);
    }
  }
  return out;
}

describe("no frontend veto-sensitivity thresholds remain", () => {
  const forbidden = [
    "SENSITIVITY" + "_",
    "vetoSensitivity" + "Level",
    "VetoSensitivity" + "Indicator",
  ];

  it("scans a non-empty set of source files", () => {
    expect(collectTsFiles(SRC_DIR).length).toBeGreaterThan(0);
  });

  it("contains no forbidden threshold identifiers anywhere under web/src", () => {
    const hits: string[] = [];
    for (const file of collectTsFiles(SRC_DIR)) {
      const text = readFileSync(file, "utf8");
      for (const token of forbidden) {
        if (text.includes(token)) {
          hits.push(`${path.relative(process.cwd(), file)}: ${token}`);
        }
      }
    }
    expect(hits).toEqual([]);
  });
});
