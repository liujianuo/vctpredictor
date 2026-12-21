import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

// tokens.test.ts — P9 regression guard (plan checklist #5).
//
// Non-DOM test: reads tokens.css / globals.css as UTF-8 text via fs and
// asserts (with named regexes/substrings) that the token groups, the
// dual-channel primitive classes, the team colour plumbing, the global
// focus/motion rules and the dark palette block exist — plus two deliberately narrow, SELECTOR-
// SCOPED absence checks: no rule whose selector mentions an eyebrow
// label, and no heading-tag or .vct-* selector that sets
// text-transform: uppercase (see the last describe block). Legitimate
// uppercase use on an unrelated selector (badges, chips, print rules)
// stays allowed. No jsdom needed, so this file runs in Vitest's default
// node environment.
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
    group: "team colour fallback and logo plate",
    names: ["vct-color-team-neutral", "vct-logo-plate"],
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
 * file (e.g. ".vct-segment-overtime {").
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
 *   ".vct-segment-overtime"; regex metacharacters are escaped internally).
 * @returns The text between the rule's opening `{` and its matching
 *   closing `}`. Returns an empty string when no line starts with the
 *   selector followed by `{`.
 * @throws Nothing.
 */
function ruleBody(css: string, selector: string): string {
  // Our selectors contain only literal dots (e.g. ".vct-segment-overtime");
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

interface CssRule {
  /** Trimmed selector prelude, e.g. ".vct-segment-overtime" or "@media (...)". */
  selector: string;
  /** Raw text between the rule's opening "{" and matching "}". */
  body: string;
}

/**
 * Parses CSS text into its constituent rules, including rules nested
 * inside at-rule blocks (@media, @theme, ...), so callers can inspect a
 * rule's selector and body independently of the file's layout.
 *
 * Parsing is structural — comments and quoted strings are skipped while
 * brace-matching, so prose that merely mentions a selector (tokens.css
 * restates conventions in its comments) can never be mistaken for a
 * rule, and a rule nested inside a media query is yielded with its own
 * selector rather than being swallowed by the enclosing at-rule.
 *
 * @param css — the CSS file text to parse.
 * @returns Every rule found at any nesting depth as { selector, body };
 *   selectors are trimmed of surrounding whitespace, bodies are the raw
 *   text between the rule's braces (comments included). At-rule wrappers
 *   themselves (e.g. the whole @media block, selector "@media (...)")
 *   are yielded alongside their inner rules. Returns [] for empty input.
 * @throws Nothing.
 */
function parseRules(css: string): CssRule[] {
  const rules: CssRule[] = [];

  // Index just past the comment ("/* ... */") or quoted string that
  // starts at i (css.length if unterminated). Braces inside comments or
  // strings are not CSS structure and must not affect brace counting.
  const skipCommentOrString = (i: number): number => {
    const ch = css[i];
    if (ch === "/" && css[i + 1] === "*") {
      const end = css.indexOf("*/", i + 2);
      return end === -1 ? css.length : end + 2;
    }
    if (ch === '"' || ch === "'") {
      let j = i + 1;
      while (j < css.length && css[j] !== ch) {
        j += css[j] === "\\" ? 2 : 1;
      }
      return j >= css.length ? j : j + 1;
    }
    return i;
  };

  // Index of the "}" matching the "{" at openIndex (css.length if the
  // file ends before a match — callers still get a usable body).
  const matchingBrace = (openIndex: number): number => {
    let depth = 0;
    for (let i = openIndex; i < css.length; i += 1) {
      const ch = css[i];
      if (
        (ch === "/" && css[i + 1] === "*") ||
        ch === '"' ||
        ch === "'"
      ) {
        const next = skipCommentOrString(i);
        i = next - 1;
        continue;
      }
      if (ch === "{") {
        depth += 1;
      } else if (ch === "}") {
        depth -= 1;
        if (depth === 0) {
          return i;
        }
      }
    }
    return css.length;
  };

  // Scans css[start..end) — initially the whole file, later an at-rule's
  // interior — for "prelude { body }" pairs and records each rule;
  // at-rule interiors are rescanned recursively so their nested rules
  // surface as rules in their own right.
  const collect = (start: number, end: number): void => {
    let segmentStart = start;
    for (let i = start; i < end; i += 1) {
      const ch = css[i];
      if (
        (ch === "/" && css[i + 1] === "*") ||
        ch === '"' ||
        ch === "'"
      ) {
        const next = skipCommentOrString(i);
        i = next - 1;
        continue;
      }
      if (ch === "{") {
        const selector = css.slice(segmentStart, i).trim();
        const close = matchingBrace(i);
        rules.push({ selector, body: css.slice(i + 1, close) });
        if (selector.startsWith("@")) {
          collect(i + 1, close);
        }
        i = close; // loop's i += 1 then lands just past the "}"
        segmentStart = close + 1;
        continue;
      }
      if (ch === ";" || ch === "}") {
        segmentStart = i + 1;
      }
    }
  };

  collect(0, css.length);
  return rules;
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
      "vct-color-team-neutral",
      "vct-logo-plate",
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

  // Regulation/overtime (colour + texture + label) must exist as
  // greppable utility classes.
  it("declares the two segment primitive class selectors", () => {
    const expectedSelectors = [
      ".vct-segment-regulation",
      ".vct-segment-overtime",
    ];
    for (const selector of expectedSelectors) {
      const escaped = selector.replace(/\./g, "\\.");
      expect(tokensCss, selector).toMatch(new RegExp(`${escaped}\\s*\\{`));
    }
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

describe("team colour plumbing (tokens.css section 3b)", () => {
  const tokensCss = readCss("tokens.css");
  const globalsCss = readCss("globals.css");

  it("declares the section-3b selectors", () => {
    for (const selector of [
      ".vct-team-scope",
      ".vct-team-mark",
      ".vct-team-swatch",
      ".vct-swatch-a",
      ".vct-swatch-b",
    ]) {
      const escaped = selector.replace(/\./g, "\\.");
      expect(tokensCss, selector).toMatch(new RegExp(`${escaped}\\s*\\{`));
    }
  });

  it("resolves the scope/mark variables on the same element as inline inputs", () => {
    const scope = ruleBody(tokensCss, ".vct-team-scope");
    expect(scope).toContain("--vct-team-a: var(--vct-team-a-light)");
    expect(scope).toContain("--vct-team-b: var(--vct-team-b-light)");
    const mark = ruleBody(tokensCss, ".vct-team-mark");
    expect(mark).toContain("--vct-team: var(--vct-team-light)");
  });

  it("paints swatches with background-color, never text color", () => {
    expect(ruleBody(tokensCss, ".vct-team-swatch")).toContain(
      "background-color: var(--vct-team)",
    );
    expect(ruleBody(tokensCss, ".vct-swatch-a")).toContain(
      "background-color: var(--vct-team-a)",
    );
    expect(ruleBody(tokensCss, ".vct-swatch-b")).toContain(
      "background-color: var(--vct-team-b)",
    );
  });

  it("re-declares .vct-team-scope/.vct-team-mark inside a dark media block", () => {
    const darkBlocks = tokensCss.split(
      /@media\s*\(prefers-color-scheme:\s*dark\)\s*\{/,
    );
    expect(darkBlocks.length).toBeGreaterThan(1);
    const rest = darkBlocks.slice(1).join("\n");
    expect(rest).toMatch(/\.vct-team-scope\s*\{/);
    expect(rest).toContain("--vct-team-a: var(--vct-team-a-dark)");
    expect(rest).toContain("--vct-team-b: var(--vct-team-b-dark)");
    expect(rest).toMatch(/\.vct-team-mark\s*\{/);
    expect(rest).toContain("--vct-team: var(--vct-team-dark)");
  });

  it("never declares text color from a team variable", () => {
    const textColour = /(?<![-\w])color\s*:\s*var\(--vct-team/;
    expect(tokensCss).not.toMatch(textColour);
    expect(globalsCss).not.toMatch(textColour);
  });

  it("does not declare the removed A/B side selectors", () => {
    expect(tokensCss).not.toMatch(/\.vct-side-[ab]\b/);
    expect(globalsCss).not.toMatch(/\.vct-side-[ab]\b/);
  });
});

// Selector scope for the uppercase-absence check (plan resolved question
// 3, last paragraph): a heading tag (h1..h6) at a selector boundary, or
// any rule carrying a .vct-* class — the two places the all-caps-eyebrow
// failure mode (§9) forbids uppercase. Deliberately does NOT match
// arbitrary selectors, so a legitimate uppercase rule on an unrelated
// selector (a future badge/chip, a print rule) is not policed.
const HEADING_OR_VCT_SELECTOR = /(?:^|[\s>+~,(])(?:h[1-6])|\.vct-/;

describe("deliberate absence: no uppercase eyebrow/heading/vct- pattern", () => {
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

  // §9 also forbids uppercase on generic headings and on the vct-*
  // namespace (the eyebrow-label failure mode). Per plan resolved
  // question 3 the check is selector-scoped, not a whole-file substring
  // ban: each file is parsed into rules and only rules whose selector
  // matches HEADING_OR_VCT_SELECTOR are scanned. A legitimate
  // text-transform: uppercase on an UNRELATED selector must not trip
  // it, but an uppercase rule on a heading or vct- selector must fail.
  it("applies no text-transform: uppercase to heading or vct- selectors", () => {
    const rules = [...parseRules(tokensCss), ...parseRules(globalsCss)];
    const scoped = rules.filter((rule) =>
      HEADING_OR_VCT_SELECTOR.test(rule.selector),
    );
    // Guard against the check silently going vacuous (e.g. a parser
    // regression yielding no rules): tokens.css's .vct-* primitive
    // rules must be found and scanned.
    expect(scoped.length, "vct- rules must be parsed for the scan").toBeGreaterThan(
      0,
    );
    const offenders = scoped
      .filter((rule) => rule.body.includes("text-transform: uppercase"))
      .map((rule) => rule.selector);
    expect(
      offenders,
      "no heading-tag or .vct-* selector may set text-transform: uppercase",
    ).toEqual([]);
  });
});
