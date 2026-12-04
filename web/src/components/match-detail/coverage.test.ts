// coverage.test.ts — P15 pure-function tests for the shared coverage module
// (plan item 1).
//
// No DOM: these pin `formatCoverageMass` and `coverageSentence` directly.
// The moved implementation must be behaviour-identical to what
// `MapLeveragePanel` shipped in P14/073, so the existing
// `MapLeveragePanel.test.tsx` assertions keep passing unchanged.

import { describe, expect, it } from "vitest";

import {
  NO_COVERAGE_SENTENCE,
  coverageSentence,
  formatCoverageMass,
} from "./coverage";

describe("formatCoverageMass", () => {
  it("floors tiny masses at 'under 1%' and whole-percent formats the rest", () => {
    expect(formatCoverageMass(0)).toBe("under 1%");
    expect(formatCoverageMass(0.004)).toBe("under 1%");
    // 0.005 is the boundary: not below the floor, so it renders "1%".
    expect(formatCoverageMass(0.005)).toBe("1%");
    expect(formatCoverageMass(0.34)).toBe("34%");
    expect(formatCoverageMass(1)).toBe("100%");
  });
});

describe("coverageSentence", () => {
  it("covers the zero, singular, tiny-mass and normal-mass branches", () => {
    expect(coverageSentence(0, 0)).toBe(NO_COVERAGE_SENTENCE);
    expect(coverageSentence(1, 0.16)).toBe(
      "This veto covers 16% of all possible veto sequences.",
    );
    expect(coverageSentence(3, 0.004)).toBe(
      "These 3 vetos cover under 1% of all possible veto sequences.",
    );
    expect(coverageSentence(2, 0.625)).toBe(
      "These 2 vetos cover 63% of all possible veto sequences.",
    );
  });
});
