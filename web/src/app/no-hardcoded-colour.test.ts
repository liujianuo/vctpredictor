// no-hardcoded-colour.test.ts — P40 guard (task 128, plan checklist 12).
//
// Walks non-test .ts/.tsx files under web/src and fails on:
//   - hex / rgb / hsl / oklch colour literals,
//   - Tailwind palette colour utilities,
//   - removed fixed A/B class and token names,
//   - inline text colour or Tailwind text utility driven by a team
//     variable (`color: var(--vct-team…)`, `text-[var(--vct-team…)`).
//
// The new `--vct-team-a/-b` properties and `vct-swatch-a/-b` classes are
// allowed; only the removed fixed colour tokens/classes are forbidden.

import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

/** Root scanned by the guard: non-test TS/TSX under web/src. */
const SRC_DIR = path.join(process.cwd(), "src");

/** One scanned source file. */
interface SourceFile {
  /** Path relative to web/ for readable failure messages. */
  name: string;
  /** File text. */
  text: string;
}

/**
 * Recursively collects non-test `.ts` / `.tsx` files under a directory,
 * sorted for deterministic failure output.
 *
 * @param dir - Absolute directory to walk.
 * @returns Relative-name/text pairs for every scanned file.
 * @throws Propagates fs errors on unreadable directories/files.
 */
function collectSourceFiles(dir: string): SourceFile[] {
  const out: SourceFile[] = [];
  const entries = readdirSync(dir, { withFileTypes: true }).sort((a, b) =>
    a.name.localeCompare(b.name),
  );
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectSourceFiles(full));
    } else if (
      (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) &&
      !entry.name.includes(".test.")
    ) {
      out.push({
        name: path.relative(process.cwd(), full),
        text: readFileSync(full, "utf8"),
      });
    }
  }
  return out;
}

/** Hex literal regex: 3/4/6/8 hex digits, not an HTML entity or anchor. */
const HEX_LITERAL_RE =
  /(?<![&\w])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})\b/;

/** Functional colour literal regex. */
const FUNCTIONAL_COLOUR_RE = /\b(?:rgba?|hsla?|oklch)\(/;

/** Tailwind palette utility regex (from plan checklist 2). */
const PALETTE_CLASS_RE =
  /\b(?:text|bg|border|fill|stroke|ring|outline|from|to|via|decoration|divide|shadow)-(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose|black|white)(?:-[0-9]+)?\b/;

/** Removed fixed-team token/class names. */
const REMOVED_NAME_RE =
  /\bvct-side-[ab]\b|--vct-color-team-[ab]\b/;

/** Team variable used as text colour (inline or Tailwind utility). */
const TEAM_TEXT_COLOUR_RE =
  /(?<![-\w])color\s*:\s*var\(--vct-team|text-\[var\(--vct-team/;

/**
 * Returns all lines of a file that match a pattern.
 *
 * @param file - The scanned source file.
 * @param pattern - The regular expression to test each line against.
 * @returns Matching lines trimmed, each prefixed with `file:line`, for
 *   readable assertion output.
 * @throws Nothing.
 */
function matchingLines(file: SourceFile, pattern: RegExp): string[] {
  const hits: string[] = [];
  file.text.split(/\r?\n/).forEach((line, index) => {
    if (pattern.test(line)) {
      hits.push(`${file.name}:${index + 1}: ${line.trim()}`);
    }
  });
  return hits;
}

describe("no hard-coded colours or removed colour names in web/src", () => {
  const files = collectSourceFiles(SRC_DIR);

  it("scans a non-empty set of source files", () => {
    expect(files.length).toBeGreaterThan(0);
  });

  it("contains no hex / rgb / hsl / oklch colour literals", () => {
    const hits = files.flatMap((file) => [
      ...matchingLines(file, HEX_LITERAL_RE),
      ...matchingLines(file, FUNCTIONAL_COLOUR_RE),
    ]);
    expect(hits).toEqual([]);
  });

  it("contains no Tailwind palette colour utilities", () => {
    const hits = files.flatMap((file) =>
      matchingLines(file, PALETTE_CLASS_RE),
    );
    expect(hits).toEqual([]);
  });

  it("contains no removed vct-side or fixed team-a/b token names", () => {
    const hits = files.flatMap((file) =>
      matchingLines(file, REMOVED_NAME_RE),
    );
    expect(hits).toEqual([]);
  });

  it("never uses a team variable as text colour", () => {
    const hits = files.flatMap((file) =>
      matchingLines(file, TEAM_TEXT_COLOUR_RE),
    );
    expect(hits).toEqual([]);
  });
});
