// @vitest-environment happy-dom
// MatchDetailView.test.tsx — P15 DOM tests for the composed match view
// (plan items 4 and 6).
//
// Pins the A → note → B → C composition order, the once-per-view note, the
// twice-per-view shared coverage sentence, and the §8 constraint-2 /
// decision-7 guards (no addition affordance, no re-derived aggregate).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact, Fixture } from "@/data/loadArtifact";

import { coverageSentence } from "./coverage";
import { INTERVALS_ABSENT_NOTE } from "./EpistemicMapUncertainty";
import { MatchDetailView } from "./MatchDetailView";
import { formatPercent } from "./SeriesHeadline";

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from), typed as the
 * production `Artifact`.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact`.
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

const UNANIMOUS = readArtifact("edge_unanimous_favourite.json");
const UNANIMOUS_FIXTURE = UNANIMOUS.fixtures[0];
const DEV = readArtifact("dev_artifact.json");
const DEV_FIXTURE = DEV.fixtures[0];

/**
 * Renders the composed view for one fixture.
 *
 * @param fixture - The fixture to display.
 * @param intervalsPresent - `artifact.intervals_present`.
 * @param sampleCount - `artifact.knobs.n_samples`.
 * @returns The rendered container from `@testing-library/react`.
 * @throws Nothing — `MatchDetailView` may throw when a fixture's vectors
 *   are malformed (a "payload and view disagree" failure).
 */
function renderView(
  fixture: Fixture,
  intervalsPresent: boolean,
  sampleCount: number,
) {
  return render(
    <MatchDetailView
      fixture={fixture}
      intervalsPresent={intervalsPresent}
      sampleCount={sampleCount}
    />,
  ).container;
}

/**
 * Counts non-overlapping occurrences of a substring.
 *
 * @param haystack - The text to search.
 * @param needle - The substring to count.
 * @returns The number of non-overlapping occurrences.
 * @throws Nothing.
 */
function countOccurrences(haystack: string, needle: string): number {
  let count = 0;
  let index = haystack.indexOf(needle);
  while (index !== -1) {
    count += 1;
    index = haystack.indexOf(needle, index + needle.length);
  }
  return count;
}

/**
 * Selects the four landmarks in the fixed composition order.
 *
 * @param container - A container rendered by `renderView`.
 * @returns `[overall, note, leverage, vetos]`; entries are `null` when the
 *   corresponding landmark is missing.
 * @throws Nothing.
 */
function landmarks(container: HTMLElement): Array<Element | null> {
  return [
    container.querySelector('section[aria-label="Overall result"]'),
    container.querySelector("[data-reconciliation-note]"),
    container.querySelector('section[aria-label="Map leverage"]'),
    container.querySelector('section[aria-label="Likely vetos"]'),
  ];
}

describe("MatchDetailView — composition", () => {
  it("orders overall → note → leverage → likely vetos", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    const [overall, note, leverage, vetos] = landmarks(container);
    for (const landmark of [overall, note, leverage, vetos]) {
      expect(landmark).not.toBeNull();
    }

    const ordered = [overall, note, leverage, vetos] as Element[];
    for (let i = 0; i < ordered.length - 1; i += 1) {
      expect(
        ordered[i].compareDocumentPosition(ordered[i + 1]) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).not.toBe(0);
    }
  });

  it("renders exactly one reconciliation note", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    expect(
      container.querySelectorAll("[data-reconciliation-note]"),
    ).toHaveLength(1);
  });

  it("shows the shared coverage sentence exactly once per top-N tier", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    const sentence = coverageSentence(
      UNANIMOUS_FIXTURE.top_vetos.length,
      UNANIMOUS_FIXTURE.coverage_mass,
    );
    const [overall, note, leverage, vetos] = landmarks(container);

    expect(countOccurrences(container.textContent ?? "", sentence)).toBe(2);
    expect(overall?.textContent ?? "").not.toContain(sentence);
    expect(note?.textContent ?? "").not.toContain(sentence);
    expect(countOccurrences(leverage?.textContent ?? "", sentence)).toBe(1);
    expect(countOccurrences(vetos?.textContent ?? "", sentence)).toBe(1);
  });

  it("flows sampleCount into the note text", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 42);
    const note = container.querySelector("[data-reconciliation-note]");
    expect(note?.textContent).toContain("averaged over 42 sampled vetos");
  });

  it("reaches the Tier A intervals-absent copy when intervalsPresent is false", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    expect(container.textContent ?? "").toContain(INTERVALS_ABSENT_NOTE);
  });

  it("renders every corpus fixture without throwing", () => {
    const files = [
      "dev_artifact.json",
      "edge_intervals_absent.json",
      "edge_low_coverage.json",
      "edge_stale_generated_at.json",
      "edge_unanimous_favourite.json",
      "edge_zero_backing.json",
    ];
    for (const file of files) {
      const artifact = readArtifact(file);
      for (const fixture of artifact.fixtures) {
        // The 074 fail-loudly branch for the Bo5 band-length data bug
        // is gone: task 075 (P15b) fixed the shared builder so every
        // Bo5 fixture now carries length-6 veto_sensitivity vectors
        // parallel to its series_probabilities (regenerated corpus +
        // golden, guarded by tests/test_presentation_fixture_corpus.py).
        expect(() =>
          render(
            <MatchDetailView
              fixture={fixture}
              intervalsPresent={artifact.intervals_present}
              sampleCount={artifact.knobs.n_samples}
            />,
          ),
        ).not.toThrow();
      }
    }
  });
});

describe("MatchDetailView — Bo5 caveat (P19)", () => {
  const flaggedBo5: Fixture = {
    ...UNANIMOUS_FIXTURE,
    best_of: "Bo5",
    bo5_unvalidated: true,
  };
  const unflaggedBo5: Fixture = {
    ...UNANIMOUS_FIXTURE,
    best_of: "Bo5",
    bo5_unvalidated: false,
  };

  it("renders the caveat before the first section for a flagged fixture", () => {
    const container = renderView(flaggedBo5, false, 30);
    const caveat = container.querySelector("[data-bo5-caveat]");
    const firstSection = container.querySelector("section");
    expect(caveat).not.toBeNull();
    expect(firstSection).not.toBeNull();
    if (caveat === null || firstSection === null) {
      throw new Error("caveat or first section missing");
    }
    expect(
      caveat.compareDocumentPosition(firstSection) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).not.toBe(0);
  });

  it("renders no caveat for an unflagged fixture", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    expect(container.querySelector("[data-bo5-caveat]")).toBeNull();
  });

  it("renders no caveat for a Bo5 fixture with the flag false", () => {
    // D2/D6: key on the flag, never best_of. A validated Bo5 (flag false)
    // renders exactly like a Bo3 — no caveat.
    const container = renderView(unflaggedBo5, false, 30);
    expect(container.querySelector("[data-bo5-caveat]")).toBeNull();
  });
});

describe("MatchDetailView — narrative (P20)", () => {
  it("renders exactly one narrative element with the fixture's text", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    const narratives = container.querySelectorAll("[data-narrative]");
    expect(narratives).toHaveLength(1);
    expect(narratives[0].textContent).toBe(UNANIMOUS_FIXTURE.narrative);
  });

  it("places the narrative inside the first section before the headline", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    const narrative = container.querySelector("[data-narrative]");
    const firstSection = container.querySelector("section");
    const headline = container.querySelector(".text-xl.font-semibold");
    expect(narrative).not.toBeNull();
    expect(firstSection).not.toBeNull();
    expect(headline).not.toBeNull();
    if (narrative === null || firstSection === null || headline === null) {
      throw new Error("narrative/section/headline missing");
    }
    expect(firstSection.contains(narrative)).toBe(true);
    expect(
      narrative.compareDocumentPosition(headline) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).not.toBe(0);
  });

  it("renders no narrative element for an empty narrative", () => {
    const fixture = { ...UNANIMOUS_FIXTURE, narrative: "" };
    const container = renderView(fixture, false, 30);
    expect(container.querySelector("[data-narrative]")).toBeNull();
  });
});

describe("MatchDetailView — §8 constraint 2 and decision 7 guards", () => {
  it("has no addition affordance anywhere in the view", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    expect(container.textContent ?? "").not.toMatch(
      /sums? to|adds? up|\btotal\b/i,
    );
    expect(container.querySelector("tfoot")).toBeNull();
  });

  it("never displays the coverage-weighted average", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);

    // The export-side diagnostic (§8: "Log it; do not display it"):
    // Σ(veto_probability · p_a_wins_series) / coverage_mass. For
    // edge_unanimous_favourite that is ~0.701, i.e. formatPercent "70%".
    const weightedAverage =
      UNANIMOUS_FIXTURE.top_vetos.reduce(
        (acc, veto) => acc + veto.veto_probability * veto.p_a_wins_series,
        0,
      ) / UNANIMOUS_FIXTURE.coverage_mass;
    const weightedAverageText = formatPercent(weightedAverage);

    // NOTE: the plan's "appears nowhere except where it coincides with a
    // per-row value" sub-assertion is intentionally dropped here. The
    // computed value "70%" legitimately coincides with two ranked rows —
    // rank 2 (p_a_wins_series 0.7000000000000001) and rank 3 (0.7) both
    // render "70%" as their own favourite probability — so a text search
    // cannot distinguish an (incorrectly) displayed aggregate from those
    // rows. The meaningful guard that remains: the reconciliation note,
    // the only place this milestone could display a derived average, must
    // not contain it.
    expect(
      container.querySelector("[data-reconciliation-note]")?.textContent,
    ).not.toContain(weightedAverageText);
  });
});

describe("MatchDetailView — headings mode", () => {
  /**
   * Renders the composed view with `headings` on, the mode the match
   * detail page opts into so the page's `<h1>` sits above one `<h2>` per
   * tier.
   *
   * @returns The rendered container from `@testing-library/react`.
   * @throws Nothing — `MatchDetailView` may throw when the fixture's
   *   vectors are malformed (a "payload and view disagree" failure).
   */
  function renderHeadings(): HTMLElement {
    return render(
      <MatchDetailView
        fixture={UNANIMOUS_FIXTURE}
        intervalsPresent={false}
        sampleCount={30}
        headings
      />,
    ).container;
  }

  it("renders exactly three h2 headings in A → B → C order", () => {
    const container = renderHeadings();
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (element) => element.textContent,
    );
    expect(headings).toEqual([
      "Overall result",
      "Map leverage",
      "Likely vetos",
    ]);
  });

  it("points each section's aria-labelledby at its own h2", () => {
    const container = renderHeadings();
    const sections = Array.from(container.querySelectorAll("section"));
    expect(sections).toHaveLength(3);
    for (const section of sections) {
      const labelId = section.getAttribute("aria-labelledby");
      expect(labelId).not.toBeNull();
      const heading = container.querySelector(`#${labelId as string}`);
      expect(heading).not.toBeNull();
      expect(heading?.tagName).toBe("H2");
      expect(section.contains(heading)).toBe(true);
    }
  });

  it("drops aria-label on every section when headings are on", () => {
    const container = renderHeadings();
    for (const section of Array.from(container.querySelectorAll("section"))) {
      expect(section.hasAttribute("aria-label")).toBe(false);
    }
  });

  it("renders no h1 in headings mode (the page owns the h1)", () => {
    const container = renderHeadings();
    expect(container.querySelectorAll("h1")).toHaveLength(0);
  });

  // The default layout is unchanged by the prop: labels stay <p> elements
  // and the sections keep aria-label (no heading hierarchy leaked in).
  it("keeps the default layout label-free of h2 and h1", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    expect(container.querySelectorAll("h1")).toHaveLength(0);
    expect(container.querySelectorAll("h2")).toHaveLength(0);
    const labelParagraphs = Array.from(container.querySelectorAll("p")).filter(
      (element) =>
        element.textContent === "Map leverage" ||
        element.textContent === "Likely vetos",
    );
    expect(labelParagraphs).toHaveLength(2);
  });
});

describe("MatchDetailView — team colour scope (P40)", () => {
  it("puts the scope class and four per-record custom properties on the root", () => {
    const container = renderView(DEV_FIXTURE, true, 30);
    const root = container.firstElementChild as HTMLElement;
    expect(root.classList.contains("vct-team-scope")).toBe(true);
    const colorA = DEV_FIXTURE.team_a.color;
    const colorB = DEV_FIXTURE.team_b.color;
    expect(colorA).not.toBeNull();
    expect(colorB).not.toBeNull();
    if (colorA === null || colorB === null) {
      throw new Error("dev fixture teams must carry shipped colours");
    }
    expect(root.style.getPropertyValue("--vct-team-a-light")).toBe(
      colorA.light,
    );
    expect(root.style.getPropertyValue("--vct-team-a-dark")).toBe(colorA.dark);
    expect(root.style.getPropertyValue("--vct-team-b-light")).toBe(
      colorB.light,
    );
    expect(root.style.getPropertyValue("--vct-team-b-dark")).toBe(colorB.dark);
  });

  it("falls back to neutral vars when the fixture teams have null colours", () => {
    const container = renderView(UNANIMOUS_FIXTURE, false, 30);
    const root = container.firstElementChild as HTMLElement;
    expect(root.classList.contains("vct-team-scope")).toBe(true);
    for (const key of [
      "--vct-team-a-light",
      "--vct-team-a-dark",
      "--vct-team-b-light",
      "--vct-team-b-dark",
    ]) {
      expect(root.style.getPropertyValue(key)).toBe(
        "var(--vct-color-team-neutral)",
      );
    }
  });
});
