// contrast.test.ts — WCAG contrast and palette guards (P25; extended by
// task 128 / P40).
//
// happy-dom has no layout, so axe's color-contrast rule cannot run there.
// This test computes WCAG 1.4.3 / 1.4.11 contrast ratios directly from the
// hex tokens in tokens.css, for both the light and dark palettes:
//
//   - text colours (text, text-muted, accent) reach >= 4.5:1 against both
//     surface and surface-raised (WCAG 1.4.3 AA for normal text);
//   - data-mark colours (team-neutral, regulation, overtime) reach >= 3:1
//     against both (WCAG 1.4.11 for non-text contrast);
//   - border is decorative and exempt;
//   - every hex literal in tokens.css / globals.css is grayscale (R=G=B);
//   - the surface envelope matches what shipped team colours are clamped
//     against (light surfaces >= #f2f2f2 luminance, dark <= #2a2a2a);
//   - the focus ring clears 3:1 against both surfaces per theme;
//   - every shipped contract team colour clears 3:1 against both surfaces
//     of its own theme and against the in-segment label halo
//     (`ON_FILL_HALO`); the label ink (`ON_FILL_LABEL_INK`) is the text
//     token, so it clears 4.5:1 against the surface halo it is painted on.
//
// One known-answer check pins the luminance formula itself (#000 vs #fff
// is exactly 21:1).

import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import {
  ON_FILL_HALO,
  ON_FILL_LABEL_INK,
} from "@/components/charts/svgSupport";

/** Token names that carry text and must clear the 4.5:1 text bar. */
const TEXT_TOKENS = ["text", "text-muted", "accent"] as const;

/** Token names that are data marks and must clear the 3:1 mark bar. */
const MARK_TOKENS = ["team-neutral", "regulation", "overtime"] as const;

/** The two surfaces every colour is checked against. */
const SURFACE_TOKENS = ["surface", "surface-raised"] as const;

/**
 * Reads one CSS file from src/app as UTF-8 text.
 *
 * @param fileName - Basename under `src/app` ("tokens.css" or "globals.css").
 * @returns The file's full text content.
 * @throws Propagates the fs error if the file is missing or unreadable.
 */
function readCssFile(fileName: string): string {
  return readFileSync(
    path.join(process.cwd(), "src", "app", fileName),
    "utf8",
  );
}

/**
 * Reads tokens.css as UTF-8 text.
 *
 * @returns The file's full text content.
 * @throws Propagates the fs error if the file is missing or unreadable.
 */
function readCss(): string {
  return readCssFile("tokens.css");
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

/**
 * Extracts one named custom property's six-digit hex value from a CSS block.
 *
 * @param block - The CSS text to scan.
 * @param name - Full custom-property name without leading `--`
 *   (e.g. `"vct-focus-ring-color"`).
 * @returns The lowercased `#rrggbb` value.
 * @throws Error — when the declaration is absent or not a 6-digit hex.
 */
function extractHexToken(block: string, name: string): string {
  const re = new RegExp(`--${name}:\\s*(#[0-9a-fA-F]{6})\\b`);
  const match = re.exec(block);
  if (match === null) {
    throw new Error(`missing hex token --${name}`);
  }
  return match[1].toLowerCase();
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
 * Returns the light-palette half of tokens.css (before the first dark
 * media query).
 *
 * @param css - The full tokens.css text.
 * @returns The CSS text before the dark media block.
 * @throws Nothing.
 */
function lightCssBlock(css: string): string {
  return css.split(DARK_MEDIA_RE)[0];
}

/**
 * Returns the dark-palette half of tokens.css (after the first dark media
 * query starts).
 *
 * @param css - The full tokens.css text.
 * @returns The CSS text following the dark media opening.
 * @throws Nothing.
 */
function darkCssBlock(css: string): string {
  return css.split(DARK_MEDIA_RE).slice(1).join("");
}

/**
 * Expands a 3- or 6-digit hex colour to lowercase 6-digit form.
 *
 * @param hex - A `#rgb` or `#rrggbb` string.
 * @returns The lowercase `#rrggbb` string.
 * @throws Error — for any other length.
 */
function expandHex(hex: string): string {
  const body = hex.slice(1).toLowerCase();
  if (body.length === 3) {
    return `#${body[0]}${body[0]}${body[1]}${body[1]}${body[2]}${body[2]}`;
  }
  if (body.length === 6) {
    return `#${body}`;
  }
  throw new Error(`unexpected hex length: ${hex}`);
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

/** One team colour pair as shipped in a contract artifact. */
interface ShippedTeamColor {
  light: string;
  dark: string;
}

/**
 * Collects every non-null team colour pair from one parsed artifact.
 *
 * Reads `fixtures[].team_a/team_b` and `results[].team_a/team_b` only
 * (the contract v5 identity fields); any missing/malformed field is
 * skipped so a non-artifact JSON cannot crash the scan.
 *
 * @param artifact - Parsed artifact JSON value.
 * @returns Every non-null `{light, dark}` pair found in the artifact.
 * @throws Nothing — unknown shapes are ignored defensively.
 */
function collectTeamColors(artifact: unknown): ShippedTeamColor[] {
  const out: ShippedTeamColor[] = [];
  if (typeof artifact !== "object" || artifact === null) {
    return out;
  }
  const record = artifact as Record<string, unknown>;
  for (const key of ["fixtures", "results"]) {
    const rows = record[key];
    if (!Array.isArray(rows)) {
      continue;
    }
    for (const row of rows) {
      if (typeof row !== "object" || row === null) {
        continue;
      }
      const rowRecord = row as Record<string, unknown>;
      for (const teamKey of ["team_a", "team_b"]) {
        const team = rowRecord[teamKey];
        if (typeof team !== "object" || team === null) {
          continue;
        }
        const color = (team as Record<string, unknown>).color;
        if (typeof color !== "object" || color === null) {
          continue;
        }
        const pair = color as Record<string, unknown>;
        if (typeof pair.light === "string" && typeof pair.dark === "string") {
          out.push({ light: pair.light, dark: pair.dark });
        }
      }
    }
  }
  return out;
}

/**
 * Loads the shipped team colours from the bundled placeholder artifact,
 * every corpus fixture JSON, and (when present) the live artifact.
 *
 * @returns Each artifact with its parsed team colours, named for readable
 *   assertion messages.
 * @throws Propagates fs / JSON.parse errors on a malformed committed file.
 */
function loadShippedTeamColors(): Array<{
  source: string;
  colors: ShippedTeamColor[];
}> {
  const sources: Array<{ source: string; filePath: string }> = [
    {
      source: "placeholder-artifact.json",
      filePath: path.join(
        process.cwd(),
        "src",
        "data",
        "placeholder-artifact.json",
      ),
    },
  ];
  const corpusDir = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
  );
  for (const name of readdirSync(corpusDir).sort()) {
    if (name.endsWith(".json")) {
      sources.push({
        source: `corpus/${name}`,
        filePath: path.join(corpusDir, name),
      });
    }
  }
  const livePath = path.join(
    process.cwd(),
    "..",
    "data",
    "v1",
    "predictions.json",
  );
  if (existsSync(livePath)) {
    sources.push({ source: "live predictions.json", filePath: livePath });
  }
  return sources.map(({ source, filePath }) => ({
    source,
    colors: collectTeamColors(
      JSON.parse(readFileSync(filePath, "utf8")) as unknown,
    ),
  }));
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

describe("grayscale guard", () => {
  it("every hex literal in tokens.css is R=G=B", () => {
    const css = readCss();
    const matches = css.match(/#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b/g) ?? [];
    expect(matches.length).toBeGreaterThan(0);
    for (const literal of matches) {
      const hex = expandHex(literal);
      const r = hex.slice(1, 3);
      const g = hex.slice(3, 5);
      const b = hex.slice(5, 7);
      expect(r, `${literal} is not gray`).toBe(g);
      expect(g, `${literal} is not gray`).toBe(b);
    }
  });

  it("every hex literal in globals.css is R=G=B", () => {
    const css = readCssFile("globals.css");
    const matches = css.match(/#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b/g) ?? [];
    for (const literal of matches) {
      const hex = expandHex(literal);
      const r = hex.slice(1, 3);
      const g = hex.slice(3, 5);
      const b = hex.slice(5, 7);
      expect(r, `${literal} is not gray`).toBe(g);
      expect(g, `${literal} is not gray`).toBe(b);
    }
  });
});

describe("surface envelope (team colours are clamped against it)", () => {
  const css = readCss();
  const light = lightPalette(css);
  const dark = darkPalette(css);
  const lightFloor = relativeLuminance("#f2f2f2");
  const darkCeiling = relativeLuminance("#2a2a2a");

  for (const surface of SURFACE_TOKENS) {
    it(`light ${surface} is at least as light as #f2f2f2`, () => {
      expect(relativeLuminance(light[surface])).toBeGreaterThanOrEqual(
        lightFloor,
      );
    });

    it(`dark ${surface} is at most as light as #2a2a2a`, () => {
      expect(relativeLuminance(dark[surface])).toBeLessThanOrEqual(
        darkCeiling,
      );
    });
  }
});

describe("focus ring contrast", () => {
  const css = readCss();
  const light = lightPalette(css);
  const dark = darkPalette(css);
  const palettes = [
    ["light", light, extractHexToken(lightCssBlock(css), "vct-focus-ring-color")],
    ["dark", dark, extractHexToken(darkCssBlock(css), "vct-focus-ring-color")],
  ] as const;

  for (const [scheme, palette, ring] of palettes) {
    for (const surface of SURFACE_TOKENS) {
      it(`${scheme} focus ring clears 3:1 against ${surface}`, () => {
        const ratio = contrastRatio(ring, palette[surface]);
        expect(ratio, `ring on ${surface} = ${ratio.toFixed(3)}`).toBeGreaterThanOrEqual(3);
      });
    }
  }
});

describe("shipped team colours clear 3:1 against the surfaces", () => {
  const css = readCss();
  const light = lightPalette(css);
  const dark = darkPalette(css);
  const haloVariable = /^var\(--vct-color-([a-z-]+)\)$/.exec(ON_FILL_HALO);
  const haloToken = haloVariable?.[1] ?? "";
  const inkVariable = /^var\(--vct-color-([a-z-]+)\)$/.exec(
    ON_FILL_LABEL_INK,
  );
  const inkToken = inkVariable?.[1] ?? "";

  it("ON_FILL_HALO resolves to a known colour token", () => {
    expect(haloToken).not.toBe("");
    expect(light[haloToken]).toBeDefined();
    expect(dark[haloToken]).toBeDefined();
  });

  // The in-segment label ink is the ordinary text token, which the text
  // group above already checks clears 4.5:1 on both surfaces; pin it to
  // `text` so the label contrast cannot drift away from text-on-surface.
  it("ON_FILL_LABEL_INK resolves to the text token", () => {
    expect(inkToken).toBe("text");
    expect(light[inkToken]).toBeDefined();
    expect(dark[inkToken]).toBeDefined();
    for (const scheme of ["light", "dark"] as const) {
      const palette = scheme === "light" ? light : dark;
      for (const surface of SURFACE_TOKENS) {
        const ratio = contrastRatio(palette[inkToken], palette[surface]);
        expect(
          ratio,
          `${scheme} label ink on ${surface} = ${ratio.toFixed(3)}`,
        ).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  const groups = loadShippedTeamColors();
  for (const { source, colors } of groups) {
    it(`${source} (${colors.length} team colours) clear 3:1`, () => {
      for (const color of colors) {
        for (const surface of SURFACE_TOKENS) {
          const lightRatio = contrastRatio(color.light, light[surface]);
          expect(
            lightRatio,
            `${source} light ${color.light} on ${surface} = ${lightRatio.toFixed(3)}`,
          ).toBeGreaterThanOrEqual(3);
          const darkRatio = contrastRatio(color.dark, dark[surface]);
          expect(
            darkRatio,
            `${source} dark ${color.dark} on ${surface} = ${darkRatio.toFixed(3)}`,
          ).toBeGreaterThanOrEqual(3);
        }
        const haloLight = contrastRatio(color.light, light[haloToken]);
        expect(
          haloLight,
          `${source} light ${color.light} vs ON_FILL_HALO = ${haloLight.toFixed(3)}`,
        ).toBeGreaterThanOrEqual(3);
        const haloDark = contrastRatio(color.dark, dark[haloToken]);
        expect(
          haloDark,
          `${source} dark ${color.dark} vs ON_FILL_HALO = ${haloDark.toFixed(3)}`,
        ).toBeGreaterThanOrEqual(3);
      }
    });
  }
});
