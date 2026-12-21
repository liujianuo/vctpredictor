// @vitest-environment happy-dom
// DataBackingBadge.test.tsx — DOM tests for the v7 data-backing badge.

import axe from "axe-core";
import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { DataBacking, DataBackingLevel } from "@/data/loadArtifact";

import {
  DATA_BACKING_DESCRIPTIONS,
  DATA_BACKING_DESCRIPTIONS_WITH_LIMIT,
  DATA_BACKING_LABELS,
  DataBackingBadge,
} from "./DataBackingBadge";

/**
 * Builds a DataBacking fixture for the badge tests.
 *
 * @param level - The shipped backing level.
 * @param matchesA - Team A's completed match count.
 * @param mapsA - Team A's completed map count.
 * @param matchesB - Team B's completed match count.
 * @param mapsB - Team B's completed map count.
 * @returns A DataBacking object with cold-start flags derived from maps.
 * @throws Nothing.
 */
function makeBacking(
  level: DataBackingLevel,
  matchesA = 25,
  mapsA = 30,
  matchesB = 25,
  mapsB = 35,
): DataBacking {
  return {
    level,
    team_a: {
      matches: matchesA,
      maps: mapsA,
      cold_start: mapsA === 0,
    },
    team_b: {
      matches: matchesB,
      maps: mapsB,
      cold_start: mapsB === 0,
    },
    cold_start: mapsA === 0 || mapsB === 0,
  };
}

const LEVELS: DataBackingLevel[] = ["solid", "limited", "no_history"];

describe("DataBackingBadge — labels, descriptions and counts", () => {
  it("renders the grayscale pill text per level", () => {
    for (const level of LEVELS) {
      const { container, unmount } = render(
        <DataBackingBadge
          backing={makeBacking(level)}
          teamAName="Alpha"
          teamBName="Bravo"
        />,
      );
      const pill = container.querySelector(`[data-data-backing="${level}"]`);
      expect(pill?.textContent).toBe(DATA_BACKING_LABELS[level]);
      unmount();
    }
  });

  it("renders nothing when backing is null", () => {
    const { container } = render(
      <DataBackingBadge
        backing={null}
        teamAName="Alpha"
        teamBName="Bravo"
      />,
    );
    expect(container.textContent).toBe("");
    expect(container.querySelector("[data-data-backing]")).toBeNull();
  });

  it("uses the threshold wording when limitedBelowMaps is given", () => {
    for (const level of LEVELS) {
      const { container, unmount } = render(
        <DataBackingBadge
          backing={makeBacking(level)}
          teamAName="Alpha"
          teamBName="Bravo"
          limitedBelowMaps={20}
        />,
      );
      const expected = DATA_BACKING_DESCRIPTIONS_WITH_LIMIT[level].replace(
        "{n}",
        "20",
      );
      expect(container.textContent ?? "").toContain(expected);
      unmount();
    }
  });

  it("drops the threshold wording when limitedBelowMaps is absent", () => {
    for (const level of LEVELS) {
      const { container, unmount } = render(
        <DataBackingBadge
          backing={makeBacking(level)}
          teamAName="Alpha"
          teamBName="Bravo"
        />,
      );
      expect(container.textContent ?? "").toContain(
        DATA_BACKING_DESCRIPTIONS[level],
      );
      unmount();
    }
  });

  it("lists per-team counts with singulars in the full variant", () => {
    const { container } = render(
      <DataBackingBadge
        backing={makeBacking("limited", 1, 1, 2, 5)}
        teamAName="Alpha"
        teamBName="Bravo"
        variant="full"
        limitedBelowMaps={20}
      />,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Alpha: 1 map from 1 match");
    expect(text).toContain("Bravo: 5 maps from 2 matches");
    expect(container.querySelector(".sr-only")).toBeNull();
  });

  it("renders no title attribute and passes axe", async () => {
    const { container } = render(
      <DataBackingBadge
        backing={makeBacking("solid")}
        teamAName="Alpha"
        teamBName="Bravo"
        variant="full"
        limitedBelowMaps={20}
      />,
    );
    expect(container.querySelector("[title]")).toBeNull();
    const results = await axe.run(container, {
      rules: { "color-contrast": { enabled: false } },
    });
    expect(results.violations).toEqual([]);
  });
});
