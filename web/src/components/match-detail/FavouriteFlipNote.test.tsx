// @vitest-environment happy-dom
// FavouriteFlipNote.test.tsx — P12 DOM tests for the conditional flip
// headline (plan item 5).
//
// Environment note: happy-dom per vitest.config.ts. Assertions are
// structural/textual.
//
// Data gap (plan assumption 5): every committed fixture has
// `top_vetos[0].favorite_flips === false` (the flips in dev_artifact and the
// edge files all sit on rank 3 or rank 2, never rank 1), so this branch is
// covered with hand-built synthetic `RankedVeto` props rather than a new
// fixture JSON file — the same precedent P11's BUILD recorded for
// FavouriteBadge's team_b branch.

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { RankedVeto } from "@/data/loadArtifact";

import { FavouriteFlipNote } from "./FavouriteFlipNote";

/**
 * Builds a synthetic top-ranked `RankedVeto` for the flip-note branches the
 * committed corpus cannot exercise.
 *
 * The non-derived fields (`actions`, `per_map`, `series_probabilities`) are
 * filled with the smallest values satisfying the wire type, because
 * `FavouriteFlipNote` reads only `favorite_flips`, `p_a_wins_series` and
 * `veto_probability`.
 *
 * @param overrides - Fields to replace on the default (a rank-1 veto that
 *   flips the favourite to team B with a 0.11 joint probability).
 * @returns A complete `RankedVeto` value.
 * @throws Nothing.
 */
function makeTopVeto(overrides: Partial<RankedVeto>): RankedVeto {
  return {
    rank: 1,
    veto_probability: 0.11,
    actions: [],
    per_map: [],
    series_probabilities: [0.3, 0.25, 0.2, 0.25],
    p_a_wins_series: 0.35,
    favorite_flips: true,
    ...overrides,
  };
}

describe("FavouriteFlipNote — flipped branches (synthetic, data gap)", () => {
  // p_a < 0.5 under the flipped veto: the note names team B, at the
  // complementary percentage, plus the veto's own joint probability.
  it("names team B when the flipped veto favours team B", () => {
    const { container } = render(
      <FavouriteFlipNote
        topVeto={makeTopVeto({})}
        teamAName="Team Alpha"
        teamBName="Team Bravo"
      />,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("flips the favourite");
    expect(text).toContain("Team Bravo");
    expect(text).toContain("65%");
    expect(text).toContain("11.0%");
    expect(text).not.toContain("Team Alpha");
    expect(container.querySelector('[data-side="b"]')?.textContent).toBe(
      "Team Bravo",
    );
    expect(
      container.querySelector('[data-side-swatch="b"]'),
    ).not.toBeNull();
  });

  // p_a > 0.5 under the flipped veto: the note names team A, and the joint
  // probability keeps one decimal so a small value is not erased.
  it("names team A when the flipped veto favours team A", () => {
    const { container } = render(
      <FavouriteFlipNote
        topVeto={makeTopVeto({
          p_a_wins_series: 0.65,
          veto_probability: 0.052,
        })}
        teamAName="Team Alpha"
        teamBName="Team Bravo"
      />,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Team Alpha");
    expect(text).toContain("65%");
    expect(text).toContain("5.2%");
    expect(text).not.toContain("Team Bravo");
  });
});

describe("FavouriteFlipNote — silent branches", () => {
  it("renders nothing when the top veto does not flip the favourite", () => {
    const { container } = render(
      <FavouriteFlipNote
        topVeto={makeTopVeto({ favorite_flips: false })}
        teamAName="Team Alpha"
        teamBName="Team Bravo"
      />,
    );
    expect(container.innerHTML).toBe("");
  });

  it("renders nothing when the top-veto listing is empty", () => {
    const { container } = render(
      <FavouriteFlipNote
        topVeto={undefined}
        teamAName="Team Alpha"
        teamBName="Team Bravo"
      />,
    );
    expect(container.innerHTML).toBe("");
  });

  // A "flip" whose own p_a_wins_series is exactly 0.5 is self-contradictory
  // (nothing is on the opposite side of 0.5 while sitting on 0.5) and cannot
  // name a flipped-to favourite, so the note stays silent rather than
  // inventing a team.
  it("renders nothing for a contradictory flip at exactly 0.5", () => {
    const { container } = render(
      <FavouriteFlipNote
        topVeto={makeTopVeto({ p_a_wins_series: 0.5 })}
        teamAName="Team Alpha"
        teamBName="Team Bravo"
      />,
    );
    expect(container.innerHTML).toBe("");
  });
});
