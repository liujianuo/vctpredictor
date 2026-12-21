// @vitest-environment happy-dom
// FixtureRow.test.tsx — P11 DOM tests for one composed fixture row
// (plan items 4 + 10).
//
// Environment note: DOM tests use `// @vitest-environment happy-dom` per
// vitest.config.ts. Assertions are structural/textual, never pixel
// snapshots.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";
import { matchHref } from "@/routes";

import { FixtureRow } from "./FixtureRow";

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from), typed as the
 * production `Artifact` so the row is exercised with the real wire shape.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact` (values are the committed
 *   file's, never hand-copied).
 * @throws Propagates the fs error when the fixture is missing/unreadable,
 *   and any JSON.parse error on malformed content.
 */
function readArtifact(fileName: string): Artifact {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
    fileName,
  );
  return JSON.parse(readFileSync(fixturePath, "utf8")) as Artifact;
}

const DEV = readArtifact("dev_artifact.json");
const EDGE = readArtifact("edge_unanimous_favourite.json");

/**
 * Builds the expected local-timezone rendering of a UTC instant using the
 * same Intl options `FixtureTimestamp` documents, so the assertion tracks the
 * test machine's timezone instead of hard-coding one.
 *
 * @param isoWithZone - An unambiguous ISO-8601 instant (with UTC designator).
 * @returns The formatted local label (e.g. "Sep 13, 2026, 06:00 AM EDT").
 * @throws RangeError — only for malformed fixed options, which would be a
 *   genuine test failure.
 */
function expectedLocalLabel(isoWithZone: string): string {
  return new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    timeZoneName: "short",
  }).format(new Date(isoWithZone));
}

/**
 * Strips one trailing slash from an href for comparison.
 *
 * `next/link` applies `next.config.ts`'s `trailingSlash: true` to the
 * rendered `href`, but Vitest does not load that config (it defaults to
 * `false`), so a trailing-slash href from `matchHref` renders without its
 * final slash under test. Normalizing both sides keeps the assertion about
 * the route path without baking in the test environment's config gap.
 *
 * @param href - The rendered href attribute, or null.
 * @returns The href with one trailing slash removed, or null unchanged.
 * @throws Nothing.
 */
function normalizeHref(href: string | null): string | null {
  return href === null ? null : href.replace(/\/$/, "");
}

// Rows live in a list; render one inside a <ul> to keep the DOM valid.
describe("FixtureRow — dev_artifact 9101", () => {
  const fixture = DEV.fixtures[0];

  it("renders the §7.1 fields for one row", () => {
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} />
      </ul>,
    );
    const text = container.textContent ?? "";
    // Both team names, event, best-of.
    expect(text).toContain("Team Alpha");
    expect(text).toContain("Team Bravo");
    expect(text).toContain("VCT 2026 EMEA — Stage 3");
    expect(text).toContain("Bo3");
    // Favourite (team_a at 0.55) with its percentage.
    expect(text).toContain("Favourite");
    expect(text).toContain("55%");
    // v7 display levels: data-backing badge next to the favourite and the
    // veto-impact label with its three-step meter.
    const backing = container.querySelector('[data-data-backing="solid"]');
    expect(backing?.textContent).toBe("Solid history");
    const row = backing?.closest("div.flex-wrap");
    expect(row?.textContent ?? "").toContain("Favourite");
    expect(row?.textContent ?? "").toContain("Team Alpha");
    const impact = container.querySelector('[data-veto-impact="high"]');
    expect(impact?.textContent).toContain("Veto impact: high");
    expect(
      impact?.querySelectorAll('[data-filled="true"]'),
    ).toHaveLength(3);
    // Scheduled time renders a <time> element with the normalised UTC
    // instant; the visible text is the client (post-hydration) local
    // rendering, since testing-library mounts on the client.
    const time = container.querySelector("time");
    expect(time?.getAttribute("dateTime")).toBe("2026-09-13T10:00:00.000Z");
    expect(time?.textContent).toBe(
      expectedLocalLabel("2026-09-13T10:00:00Z"),
    );
  });

  // A/B position is structural: team A's mark precedes team B's in the
  // DOM, each carrying a swatch, a monogram (dev logos are null) and the
  // visible name; the link text still reads "A vs B".
  it("keeps team A before team B with two team marks and intact link text", () => {
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} />
      </ul>,
    );
    const names = Array.from(
      container.querySelectorAll("[data-team-name]"),
    ).map((el) => el.textContent);
    expect(names).toEqual(["Team Alpha", "Team Bravo"]);
    expect(container.querySelectorAll("[data-team-swatch]")).toHaveLength(2);
    expect(container.querySelectorAll("[data-team-monogram]")).toHaveLength(2);
    expect(container.querySelector("img")).toBeNull();
    const link = container.querySelector("a");
    const linkText = (link?.textContent ?? "").replace(/\s+/g, " ").trim();
    expect(linkText).toContain("Team Alpha");
    expect(linkText).toContain("vs");
    expect(linkText).toContain("Team Bravo");
    expect(linkText.indexOf("Team Alpha")).toBeLessThan(linkText.indexOf("vs"));
    expect(linkText.indexOf("vs")).toBeLessThan(linkText.indexOf("Team Bravo"));
  });

  // Edge corpus teams have null tag/logo/colour: the mark falls back to
  // the name initial and the neutral custom-property reference.
  it("renders neutral colour vars and name monograms for edge-file teams", () => {
    const edgeFixture = EDGE.fixtures[0];
    const { container } = render(
      <ul>
        <FixtureRow fixture={edgeFixture} />
      </ul>,
    );
    const marks = container.querySelectorAll(".vct-team-mark");
    expect(marks).toHaveLength(2);
    for (const mark of Array.from(marks)) {
      const element = mark as HTMLElement;
      expect(element.style.getPropertyValue("--vct-team-light")).toBe(
        "var(--vct-color-team-neutral)",
      );
      expect(element.style.getPropertyValue("--vct-team-dark")).toBe(
        "var(--vct-color-team-neutral)",
      );
    }
    expect(
      Array.from(container.querySelectorAll("[data-team-monogram]")).map(
        (el) => el.textContent,
      ),
    ).toEqual(["T", "T"]);
  });

  // The row is a flat <li>: no disclosure/expand control (P13a is out of
  // scope for this milestone). The ONLY interactive element is the team
  // line link to the match detail page.
  it("renders a plain list item with no expand control", () => {
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} />
      </ul>,
    );
    expect(container.querySelectorAll("li").length).toBe(1);
    expect(container.querySelector("button")).toBeNull();
    expect(container.querySelector("details")).toBeNull();
  });

  // The team line is one link to the match detail page, its href built by
  // the shared matchHref helper (trailing slash per next.config.ts).
  it("renders exactly one link to the match detail page", () => {
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} />
      </ul>,
    );
    const links = container.querySelectorAll("a");
    expect(links).toHaveLength(1);
    expect(normalizeHref(links[0].getAttribute("href"))).toBe(
      normalizeHref(matchHref(fixture.match_id)),
    );
  });

  // The link text must be unambiguous (both team names) and the link must
  // not nest any other interactive element (the row has no others).
  it("names both teams in the link and has no interactive descendants", () => {
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} />
      </ul>,
    );
    const link = container.querySelector("a");
    expect(link?.textContent).toContain("Team Alpha");
    expect(link?.textContent).toContain("Team Bravo");
    expect(
      link?.querySelectorAll(
        "a, button, [role='button'], input, select, textarea",
      ),
    ).toHaveLength(0);
  });

  // A team_b-favoured row renders the complementary probability. No committed
  // fixture has p_a < 0.5 (recorded data gap), so this uses a cloned real
  // fixture with only p_a_wins_series flipped, exercising the row's wiring
  // without inventing a fixture file.
  it("renders team B as favourite when p_a is below 0.5", () => {
    const flipped = {
      ...fixture,
      overall: { ...fixture.overall, p_a_wins_series: 0.45 },
    };
    const { container } = render(
      <ul>
        <FixtureRow fixture={flipped} />
      </ul>,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Team Bravo");
    expect(text).toContain("55%");
  });
});

describe("FixtureRow — Bo5 experimental-format marker (P19)", () => {
  it("marks a flagged Bo5 fixture with the muted text suffix", () => {
    const fixture = DEV.fixtures[1]; // 9102: Bo5, bo5_unvalidated true
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} />
      </ul>,
    );
    const marker = container.querySelector("[data-bo5-marker]");
    expect(marker).not.toBeNull();
    expect(marker?.textContent).toBe(" · experimental format");
    // The meta line reads "… · Bo5 · experimental format".
    expect(container.textContent ?? "").toContain(
      "Bo5 · experimental format",
    );
  });

  it("renders no marker for an unflagged Bo3 fixture", () => {
    const fixture = DEV.fixtures[0]; // 9101: Bo3, bo5_unvalidated false
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} />
      </ul>,
    );
    expect(container.querySelector("[data-bo5-marker]")).toBeNull();
  });

  it("renders no marker for a Bo5 fixture with the flag false", () => {
    // D2/D6: key on the flag, never best_of. A Bo5 with the flag false is
    // a validated (post-Phase-8) fixture and must render unmarked.
    const unflagged = { ...DEV.fixtures[1], bo5_unvalidated: false };
    const { container } = render(
      <ul>
        <FixtureRow fixture={unflagged} />
      </ul>,
    );
    expect(container.querySelector("[data-bo5-marker]")).toBeNull();
    expect(container.textContent ?? "").toContain("Bo5");
  });
});

describe("FixtureRow — showEvent (P41b)", () => {
  const fixture = DEV.fixtures[0];

  it("includes the event name by default", () => {
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} />
      </ul>,
    );
    expect(container.textContent).toContain(fixture.event);
  });

  it("omits the event name when showEvent is false", () => {
    const { container } = render(
      <ul>
        <FixtureRow fixture={fixture} showEvent={false} />
      </ul>,
    );
    const text = container.textContent ?? "";
    expect(text).not.toContain(fixture.event);
    expect(text).toContain("Bo3");
  });
});
