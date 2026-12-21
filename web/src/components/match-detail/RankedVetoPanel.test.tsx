// @vitest-environment happy-dom
// RankedVetoPanel.test.tsx — P15 DOM tests for the Tier C section container
// (plan item 3).
//
// Pins the §8 constraint-2 markup: label, then the SHARED coverage
// sentence, then the ranked list `<ol>` — and NOTHING after the list (no
// footer, total row or "sums to" affordance). Fixture values come from the
// committed P7b corpus.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact, Fixture } from "@/data/loadArtifact";

import {
  NO_COVERAGE_SENTENCE,
  coverageSentence,
} from "./coverage";
import {
  RANKED_VETO_LABEL,
  RankedVetoPanel,
} from "./RankedVetoPanel";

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
const LOW = readArtifact("edge_low_coverage.json");
const LOW_FIXTURE = LOW.fixtures[0];

/**
 * Renders the Tier C panel for one fixture.
 *
 * @param fixture - The fixture whose ranked veto list is displayed.
 * @returns The rendered container from `@testing-library/react`.
 * @throws Nothing — the panel and all its helpers are total over the wire
 *   types; `RankedVetoList` may throw when a veto's vectors are malformed.
 */
function renderPanel(fixture: Fixture) {
  return render(<RankedVetoPanel fixture={fixture} />).container;
}

/**
 * Returns the panel's root `<div>` element.
 *
 * @param container - A container rendered by `renderPanel`.
 * @returns The first element child (the panel root), or `null`.
 * @throws Nothing.
 */
function panelRoot(container: HTMLElement): HTMLElement | null {
  return container.firstElementChild as HTMLElement | null;
}

describe("RankedVetoPanel — edge_unanimous_favourite (10 vetos)", () => {
  it("renders label, shared coverage line, then the list as last child", () => {
    const container = renderPanel(UNANIMOUS_FIXTURE);
    const root = panelRoot(container);
    expect(root).not.toBeNull();

    const children = Array.from(root?.children ?? []);
    expect(children[0].textContent).toBe(RANKED_VETO_LABEL);
    expect(children[1].textContent).toBe(
      coverageSentence(
        UNANIMOUS_FIXTURE.top_vetos.length,
        UNANIMOUS_FIXTURE.coverage_mass,
      ),
    );
    expect(children[2].tagName).toBe("OL");
    // §8 constraint 2: nothing is rendered after the <ol>.
    expect(root?.lastElementChild?.tagName).toBe("OL");
  });

  it("renders one row per veto and no aggregate or addition affordance", () => {
    const container = renderPanel(UNANIMOUS_FIXTURE);
    const root = panelRoot(container);
    const list = root?.lastElementChild;
    expect(list?.tagName).toBe("OL");
    expect(list?.children).toHaveLength(UNANIMOUS_FIXTURE.top_vetos.length);

    // veto_probability appears once per row, never as an aggregate.
    const vetoProbabilitySpans = Array.from(
      container.querySelectorAll("span"),
    ).filter((el) => (el.textContent ?? "").includes("Veto probability"));
    expect(vetoProbabilitySpans).toHaveLength(
      UNANIMOUS_FIXTURE.top_vetos.length,
    );

    expect(container.querySelector("tfoot")).toBeNull();
    expect(container.textContent ?? "").not.toMatch(
      /sums? to|adds? up|\btotal\b|\bsums?\b/i,
    );
  });
});

describe("RankedVetoPanel — edge_low_coverage (2 vetos)", () => {
  it("uses the same shared coverage sentence as Tier B", () => {
    const container = renderPanel(LOW_FIXTURE);
    expect(container.textContent ?? "").toContain(
      coverageSentence(
        LOW_FIXTURE.top_vetos.length,
        LOW_FIXTURE.coverage_mass,
      ),
    );
    expect(container.textContent).toContain(
      "These 2 vetos cover 16% of all possible veto sequences.",
    );
    const list = panelRoot(container)?.lastElementChild;
    expect(list?.tagName).toBe("OL");
    expect(list?.children).toHaveLength(2);
  });
});

describe("RankedVetoPanel — empty listing (synthetic)", () => {
  it("shows NO_COVERAGE_SENTENCE above an empty list", () => {
    const emptyFixture: Fixture = {
      ...structuredClone(UNANIMOUS_FIXTURE),
      top_vetos: [],
      coverage_mass: 0,
    };
    const container = renderPanel(emptyFixture);
    const root = panelRoot(container);

    expect(container.textContent ?? "").toContain(NO_COVERAGE_SENTENCE);
    const list = root?.lastElementChild;
    expect(list?.tagName).toBe("OL");
    expect(list?.children).toHaveLength(0);
  });
});

describe("RankedVetoPanel — acting-side swatches (P40)", () => {
  it("threads the fixture team ids down to the expanded veto sequence", () => {
    const container = renderPanel(LOW_FIXTURE);
    const expectedSides: string[] = [];
    for (const veto of LOW_FIXTURE.top_vetos) {
      for (const action of veto.actions) {
        if (action.team === LOW_FIXTURE.team_a.id) {
          expectedSides.push("a");
        } else if (action.team === LOW_FIXTURE.team_b.id) {
          expectedSides.push("b");
        }
      }
    }
    expect(expectedSides.length).toBeGreaterThan(0);
    const sides = Array.from(
      container.querySelectorAll("ol ol [data-side-swatch]"),
    ).map((el) => el.getAttribute("data-side-swatch"));
    expect(sides).toEqual(expectedSides);
  });
});
