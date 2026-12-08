// contrast.test.ts — P25 WCAG contrast audit of the design tokens
// (plan item 10b).
//
// happy-dom has no layout, so axe's color-contrast rule cannot run there.
// This test computes WCAG 1.4.3 / 1.4.11 contrast ratios directly from the
// hex tokens in tokens.css, for both the light and dark palettes:
//
//   - text colours (text, text-muted, accent) reach >= 4.5:1 against both
//     surface and surface-raised (WCAG 1.4.3 AA for normal text);
//   - data-mark colours (team-a, team-b, regulation, overtime) reach
//     >= 3:1 against both (WCAG 1.4.11 for non-text contrast);
//   - border is decorative and exempt.
//
// One known-answer check pins the luminance formula itself (#000 vs #fff
// is exactly 21:1).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

/** Token names that carry text and must clear the 4.5:1 text bar. */
const TEXT_TOKENS = ["text", "text-muted", "accent"] as const;

/** Token names that are data marks and must clear the 3:1 mark bar. */
const MARK_TOKENS = ["team-a", "team-b", "regulation", "overtime"] as const;

/** The two surfaces every colour is checked against. */
const SURFACE_TOKENS = ["surface", "surface-raised"] as const;

/**
 * Reads tokens.css as UTF-8 text.
 *
 * @returns The file's full text content.
 * @throws Propagates the fs error if the file is missing or unreadable.
 */
function readCss(): string {
  return readFileSync(
    path.join(process.cwd(), "src", "app", "tokens.css"),
    "utf8",
  );
}

/**
 * Extracts every `--vct-color-<name>: #hex` declaration in a CSS block.
 *
 * The `--vct-color-` prefix is exact, so the focus-ring
 * (`--vct-focus-ring-color`) and texture (`--vct-texture-overtime`)
 * tokens are not captured.
 *
 * @param block - The CSS text to scan.
 * @returns A map from token name (without `--vct-color-`) to its hex
 *   value (lowercased, with leading `#`).
 * @throws Nothing.
 */
function extractColors(block: string): Record<string, string> {
  const out: Record<string, string> = {};
  const re = /--vct-color-([a-z-]+):\s*(#[0-9a-fA-F]{6})/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(block)) !== null) {
    out[match[1]] = match[2].toLowerCase();
  }
  return out;
}

/** The dark-mode media-query opening, with its brace so the comment
 *  mention of the query (which has no brace) cannot match it. */
const DARK_MEDIA_RE = /@media \(prefers-color-scheme: dark\)\s*\{/;

/**
 * Returns the light palette (the first `:root` block, before the dark
 * media query).
 *
 * @param css - The full tokens.css text.
 * @returns The light-palette name-to-hex map.
 * @throws Nothing.
 */
function lightPalette(css: string): Record<string, string> {
  return extractColors(css.split(DARK_MEDIA_RE)[0]);
}

/**
 * Returns the dark palette (the `:root` inside the dark media query).
 *
 * @param css - The full tokens.css text.
 * @returns The dark-palette name-to-hex map.
 * @throws Nothing.
 */
function darkPalette(css: string): Record<string, string> {
  return extractColors(css.split(DARK_MEDIA_RE)[1] ?? "");
}

/**
 * Computes the WCAG relative luminance of a hex colour.
 *
 * @param hex - A `#rrggbb` hex string.
 * @returns The relative luminance in [0, 1].
 * @throws Nothing — valid hex is assumed (the tokens are hand-checked).
 */
function relativeLuminance(hex: string): number {
  const channel = (start: number): number => {
    const value = parseInt(hex.slice(start, start + 2), 16) / 255;
    return value <= 0.03928
      ? value / 12.92
      : ((value + 0.055) / 1.055) ** 2.4;
  };
  const r = channel(1);
  const g = channel(3);
  const b = channel(5);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/**
 * Computes the WCAG contrast ratio between two hex colours.
 *
 * @param a - A `#rrggbb` hex string.
 * @param b - A `#rrggbb` hex string.
 * @returns The contrast ratio in [1, 21].
 * @throws Nothing — valid hex is assumed.
 */
function contrastRatio(a: string, b: string): number {
  const la = relativeLuminance(a);
  const lb = relativeLuminance(b);
  const lighter = Math.max(la, lb);
  const darker = Math.min(la, lb);
  return (lighter + 0.05) / (darker + 0.05);
}

describe("WCAG relative luminance formula", () => {
  it("known answer: #000 vs #fff is 21:1", () => {
    expect(contrastRatio("#000000", "#ffffff")).toBeCloseTo(21, 5);
  });
});

describe("text-token contrast (light and dark)", () => {
  const css = readCss();
  const palettes = [
    ["light", lightPalette(css)],
    ["dark", darkPalette(css)],
  ] as const;

  for (const [scheme, palette] of palettes) {
    for (const token of TEXT_TOKENS) {
      for (const surface of SURFACE_TOKENS) {
        it(`${scheme} ${token} clears 4.5:1 against ${surface}`, () => {
          const ratio = contrastRatio(palette[token], palette[surface]);
          expect(ratio, `${token} on ${surface} = ${ratio.toFixed(3)}`).toBeGreaterThanOrEqual(4.5);
        });
      }
    }
  }
});

describe("data-mark contrast (light and dark)", () => {
  const css = readCss();
  const palettes = [
    ["light", lightPalette(css)],
    ["dark", darkPalette(css)],
  ] as const;

  for (const [scheme, palette] of palettes) {
    for (const token of MARK_TOKENS) {
      for (const surface of SURFACE_TOKENS) {
        it(`${scheme} ${token} clears 3:1 against ${surface}`, () => {
          const ratio = contrastRatio(palette[token], palette[surface]);
          expect(ratio, `${token} on ${surface} = ${ratio.toFixed(3)}`).toBeGreaterThanOrEqual(3);
        });
      }
    }
  }
});
