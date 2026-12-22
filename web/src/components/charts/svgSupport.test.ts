// svgSupport.test.ts — unit tests for the probability-range formatters
// added for P46 (plan#B2). Pure functions, no DOM environment needed.

import { describe, expect, it } from "vitest";

import {
  formatPercentRange,
  formatPercentWithRange,
  percentRangeBounds,
} from "./svgSupport";

describe("percentRangeBounds — outward rounding", () => {
  // The float guard keeps exact decimal values on their whole percent.
  it("avoids float artefacts at exact whole percents", () => {
    expect(percentRangeBounds(0.29, 0.07)).toEqual([7, 29]);
    expect(percentRangeBounds(0.07, 0.57)).toEqual([7, 57]);
  });

  // Narrow intervals widen outward to the enclosing whole percents.
  it("rounds narrow intervals outward", () => {
    expect(percentRangeBounds(0.411, 0.414)).toEqual([41, 42]);
    expect(percentRangeBounds(0.41, 0.41)).toEqual([41, 41]);
  });
});

describe("formatPercentWithRange — visible text", () => {
  // Exact B2 cases from the plan.
  it("formats a point with its outward-rounded range", () => {
    expect(formatPercentWithRange(0.41, 0.386, 0.44)).toBe("41% (38–44%)");
    expect(formatPercentWithRange(0.412, 0.411, 0.414)).toBe(
      "41% (41–42%)",
    );
    expect(formatPercentWithRange(0.41, 0.41, 0.41)).toBe("41% (41–41%)");
  });

  // A point outside its range is rendered honestly, never stretched.
  it("does not widen the range to include an off-centre point", () => {
    expect(formatPercentWithRange(0.45, 0.38, 0.44)).toBe("45% (38–44%)");
  });

  // A zero lower bound renders as plain 0.
  it("renders a zero lower bound as 0", () => {
    expect(formatPercentWithRange(0.125, 0.0, 0.25)).toBe("13% (0–25%)");
  });

  // Null intervals add nothing at all.
  it("renders the point alone when either bound is null", () => {
    expect(formatPercentWithRange(0.41, null, null)).toBe("41%");
    expect(formatPercentWithRange(0.41, 0.38, null)).toBe("41%");
  });

  // The range separator is an EN DASH, never a hyphen-minus.
  it("uses an EN DASH and no hyphen-minus", () => {
    const range = formatPercentRange(0.38, 0.44);
    expect(range).toBe("38–44%");
    expect(range).toContain("–");
    expect(range).not.toContain("-");
    const combined = formatPercentWithRange(0.41, 0.386, 0.44);
    expect(combined).toContain("\u2013");
    expect(combined).not.toContain("-");
  });
});

describe("percentRangeBounds — containment property", () => {
  // A deterministic grid: outward rounding must never exclude a contained
  // point, and the bounds stay inside [0, 100].
  it("contains the rounded point whenever the raw range contains it", () => {
    const step = 0.0037;
    for (let i = 0; i <= 270; i += 1) {
      const low = i * step;
      for (let j = i; j <= 270; j += 1) {
        const high = j * step;
        const [lo, hi] = percentRangeBounds(low, high);
        expect(0 <= lo).toBe(true);
        expect(lo <= hi).toBe(true);
        expect(hi <= 100).toBe(true);
        for (const p of [low, high, (low + high) / 2]) {
          const rounded = Math.round(p * 100);
          expect(lo).toBeLessThanOrEqual(rounded);
          expect(rounded).toBeLessThanOrEqual(hi);
        }
      }
    }
  });
});
