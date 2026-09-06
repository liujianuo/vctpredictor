import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

// tokens.test.ts — P9 regression guard (plan checklist #5).
//
// Non-DOM test: reads tokens.css / globals.css as UTF-8 text via fs and
// asserts (with named regexes/substrings) that the token groups, the
// dual-channel primitive classes, the global focus/motion rules and the
// dark palette block exist — plus one deliberately narrow absence check
// (no uppercase-eyebrow heading rule). No jsdom needed, so this file runs
// in Vitest's default node environment.
//
// It deliberately does NOT assert hex/px values (roadmap guidance: avoid
// brittle value assertions); it guards presence and structure instead.
//
// cwd is web/ when `npm test` runs (same convention as the P8 tests).

const APP_DIR = path.join(process.cwd(), "src", "app");

/**
 * Reads one of the P9 CSS files from src/app as UTF-8 text.
 *
 * @param fileName — basename of the CSS file under src/app
 *   ("tokens.css" or "globals.css").
 * @returns The file's full text content, ready for substring/regex
 *   assertions.
 * @throws Propagates the fs error if the file is missing or unreadable —
 *   a missing token file failing the test suite is intended behaviour.
 */
function readCss(fileName: "tokens.css" | "globals.css"): string {
  return readFileSync(path.join(APP_DIR, fileName), "utf8");
}

// The raw custom-property groups from plan resolved question 3. Names are
// given without the leading "--"; each must be declared at least once.
const TOKEN_GROUPS: ReadonlyArray<{
  group: string;
  names: readonly string[];
}> = [
  {
    group: "semantic surface/text",
    names: [
      "vct-color-surface",
      "vct-color-surface-raised",
      "vct-color-text",
      "vct-color-text-muted",
      "vct-color-border",
      "vct-color-accent",
    ],
  },
  {
    group: "A/B channel",
    names: ["vct-color-team-a", "vct-color-team-b"],
  },
  {
    group: "regulation/overtime channel",
    names: [
      "vct-color-regulation",
      "vct-color-overtime",
      "vct-texture-overtime",
    ],
  },
  {
    group: "type scale",
    names: [
      "vct-font-size-xs",
      "vct-font-size-sm",
      "vct-font-size-base",
      "vct-font-size-lg",
      "vct-font-size-xl",
      "vct-font-weight-normal",
      "vct-font-weight-medium",
      "vct-font-weight-semibold",
    ],
  },
  {
    group: "spacing",
    names: [
      "vct-space-1",
      "vct-space-2",
      "vct-space-3",
      "vct-space-4",
      "vct-space-6",
      "vct-space-8",
    ],
  },
  {
    group: "focus ring",
    names: ["vct-focus-ring-color", "vct-focus-ring-width"],
  },
  {
    group: "motion",
    names: ["vct-motion-duration-fast", "vct-motion-duration-base"],
  },
];

/**
 * Counts how many times a raw custom property is declared in a CSS file.
 *
 * @param css — the CSS file text to scan.
 * @param name — token name WITHOUT the leading "--" (e.g.
 *   "vct-color-surface").
 * @returns The number of `--<name>:` declarations found. Used by the
 *   dark-palette check: a theme-dependent token must appear twice (light
 *   `:root` plus the dark media block), so a light-only regression drops
 *   its count to one and fails the caller's assertion.
 * @throws Nothing.
 */
function countDeclarations(css: string, name: string): number {
  return css.split(`--${name}:`).length - 1;
}

/**
 * Extracts the body of a CSS rule whose selector starts a line in the
 * file (e.g. ".vct-side-a {").
 *
 * The rule start is located with a line-anchored match rather than a
 * plain substring search so prose in comments that merely mentions a
 * class name (tokens.css restates conventions in its group comments)
 * cannot be mistaken for the rule itself. Body extraction brace-counts
 * so a nested block (none today, but cheap to support) does not truncate
 * the body early.
 *
 * @param css — the CSS file text to scan.
 * @param selector — the selector whose rule body to return (e.g.
 *   ".vct-side-a"; regex metacharacters are escaped internally).
 * @returns The text between the rule's opening `{` and its matching
 *   closing `}`. Returns an empty string when no line starts with the
 *   selector followed by `{`.
 * @throws Nothing.
 */
function ruleBody(css: string, selector: string): string {
  // Our selectors contain only literal dots (e.g. ".vct-side-a");
  // escaping dots is therefore sufficient for the line-anchored match.
  const escaped = selector.replace(/\./g, "\\.");
  const ruleStart = new RegExp(`^${escaped}\\s*\\{`, "m").exec(css);
  if (ruleStart === null) {
    return "";
  }
  const bodyStart = ruleStart.index + ruleStart[0].length;
  let depth = 0;
  for (let i = bodyStart; i < css.length; i++) {
    const ch = css[i];
    if (ch === "{") {
      depth += 1;
    } else if (ch === "}") {
      if (depth === 0) {
        return css.slice(bodyStart, i);
      }
      depth -= 1;
    }
  }
  return css.slice(bodyStart);
}

describe("token groups are declared in tokens.css", () => {
  const tokensCss = readCss("tokens.css");

  // Each group from plan resolved question 3 must be present; if a whole
  // group is deleted wholesale its representative members vanish and the
  // per-group assertion fails with the group name in the message.
  for (const { group, names } of TOKEN_GROUPS) {
    it(`${group} group declares its representative tokens`, () => {
      for (const name of names) {
        expect(tokensCss, `${group} token --${name}`).toContain(`--${name}:`);
      }
    });
  }

  // Tailwind re-exposure: the @theme inline block must map colour and
  // spacing tokens so utilities (bg-surface, text-muted, gap-space-3)
  // consume the same values as hand-written CSS.
  it("@theme inline re-exposes colour + spacing tokens to Tailwind", () => {
    expect(tokensCss).toContain("@theme");
    expect(tokensCss).toContain("--color-surface: var(--vct-color-surface)");
    expect(tokensCss).toContain("--color-muted: var(--vct-color-text-muted)");
    expect(tokensCss).toContain("--spacing-space-3: var(--vct-space-3)");
  });

  // Dark mode must re-declare the semantic tokens, not leave them to fall
  // through — catches "defined light tokens only" regressions. The media
  // query itself must exist AND every theme-dependent token must appear
  // in both palettes (declared twice across the file).
  it("dark palette block re-declares the semantic colour tokens", () => {
    expect(tokensCss).toMatch(/@media\s*\(prefers-color-scheme:\s*dark\)/);
    const themeDependent = [
      "vct-color-surface",
      "vct-color-surface-raised",
      "vct-color-text",
      "vct-color-text-muted",
      "vct-color-border",
      "vct-color-accent",
      "vct-color-team-a",
      "vct-color-team-b",
      "vct-color-regulation",
      "vct-color-overtime",
    ];
    for (const name of themeDependent) {
      const count = countDeclarations(tokensCss, name);
      const message = `--${name} should be declared in light AND dark`;
      expect(count, message).toBeGreaterThanOrEqual(2);
    }
  });
});

describe(
  "globals.css consumes the tokens and carries the global rules",
  () => {
  const globalsCss = readCss("globals.css");

  // body must be wired to the semantic tokens (provably rendered), with
  // no residual --background/--foreground reference.
  it("body consumes the semantic surface/text tokens", () => {
    expect(globalsCss).toContain("background: var(--vct-color-surface)");
    expect(globalsCss).toContain("color: var(--vct-color-text)");
    expect(globalsCss).not.toContain("--background");
    expect(globalsCss).not.toContain("--foreground");
  });

  // Visible keyboard focus (presentation layer §9) consuming the
  // focus-ring tokens from tokens.css.
  it("defines a :focus-visible rule referencing the focus-ring tokens", () => {
    expect(globalsCss).toMatch(/:focus-visible\s*\{/);
    expect(globalsCss).toContain("var(--vct-focus-ring-color)");
    expect(globalsCss).toContain("var(--vct-focus-ring-width)");
  });

  // Reduced motion respected (presentation layer §9).
  it("defines a prefers-reduced-motion media block", () => {
    expect(globalsCss).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)/,
    );
  });
});

describe("dual-channel primitive classes", () => {
  const tokensCss = readCss("tokens.css");

  // A/B (colour half of colour + position + label) and regulation/overtime
  // (colour + texture + label) must exist as greppable utility classes.
  it("declares the four primitive class selectors", () => {
    const expectedSelectors = [
      ".vct-side-a",
      ".vct-side-b",
      ".vct-segment-regulation",
      ".vct-segment-overtime",
    ];
    for (const selector of expectedSelectors) {
      const escaped = selector.replace(/\./g, "\\.");
      expect(tokensCss, selector).toMatch(new RegExp(`${escaped}\\s*\\{`));
    }
  });

  it(".vct-side-a and .vct-side-b set the team colour only", () => {
    const a = ruleBody(tokensCss, ".vct-side-a");
    const b = ruleBody(tokensCss, ".vct-side-b");
    expect(a).toContain("color: var(--vct-color-team-a)");
    expect(b).toContain("color: var(--vct-color-team-b)");
  });

  // The overtime class must carry BOTH channels as independent
  // declarations: deleting either the colour or the texture fails the
  // test, not just deleting the class.
  it(".vct-segment-overtime declares the overtime colour", () => {
    const body = ruleBody(tokensCss, ".vct-segment-overtime");
    expect(body).toContain("background-color: var(--vct-color-overtime)");
  });

  it(".vct-segment-overtime declares the background-image texture", () => {
    const body = ruleBody(tokensCss, ".vct-segment-overtime");
    expect(body).toContain("background-image: var(--vct-texture-overtime)");
  });

  it(".vct-segment-regulation declares a flat regulation colour", () => {
    const body = ruleBody(tokensCss, ".vct-segment-regulation");
    expect(body).toContain("background-color: var(--vct-color-regulation)");
  });
});

describe("deliberate absence: no uppercase-eyebrow heading pattern", () => {
  const tokensCss = readCss("tokens.css");
  const globalsCss = readCss("globals.css");

  // §9 names all-caps eyebrow labels as a failure mode; the plan makes
  // the omission deliberate and testable. Scope is narrow — exactly the
  // two P9 CSS files — so legitimate uppercase use elsewhere (future
  // badges/icons) is not forbidden.
  it("defines no rule whose selector mentions an eyebrow label", () => {
    // Matches a selector that contains "eyebrow" and opens a rule block.
    // Prose in comments does not trip this: a comment mention is not
    // followed by "{" with only word characters between.
    expect(tokensCss).not.toMatch(/[\w-]*eyebrow[\w-]*\s*\{/);
    expect(globalsCss).not.toMatch(/[\w-]*eyebrow[\w-]*\s*\{/);
  });

  it("applies no text-transform: uppercase in either CSS file", () => {
    expect(tokensCss).not.toContain("text-transform: uppercase");
    expect(globalsCss).not.toContain("text-transform: uppercase");
  });
});
