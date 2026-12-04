// @vitest-environment happy-dom
// MapLeverageGlyph.test.tsx — P14 DOM tests for the conditional-pair glyph
// (plan item 5).
//
// Environment note: happy-dom per vitest.config.ts. Assertions are
// structural/textual — no browser is available, so the "geometry" pinned
// here is the viewBox x coordinates the component emits.
//
// Pins: the two markers sit on the true 0–1 axis in the order their values
// imply (both directions), out-of-range values clamp instead of throwing,
// the <title> sentence is the fallback copy, and the marker pair differs by
// SHAPE (filled circle vs hollow square), not only by fill.
//
// Review 073 finding 1: the glyph no longer carries the per-row shape
// legend. It labels the 50% midline and both axis ends (0% / 100%) and
// nothing else; the shape names live in `MapLeverageShapeKey`, rendered
// once by the panel (pinned in MapLeveragePanel.test.tsx).

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import { MapLeverageGlyph, MapLeverageShapeKey } from "./MapLeverageGlyph";

/** Horizontal inset the axis uses at each end (mirrors the component). */
const MARKER_INSET = 6;
/** Drawing width of the glyph's viewBox (mirrors the component). */
const VIEWBOX_WIDTH = 320;

/**
 * Renders one glyph and returns its container.
 *
 * @param pAGivenPlayed - Team A's series-win chance if the map is played.
 * @param pAGivenNot - Team A's series-win chance if it is not played.
 * @returns The rendered container from `@testing-library/react`.
 * @throws Nothing — the glyph is total over numeric input.
 */
function renderGlyph(pAGivenPlayed: number, pAGivenNot: number) {
  return render(
    <MapLeverageGlyph
      pAGivenPlayed={pAGivenPlayed}
      pAGivenNot={pAGivenNot}
      mapName="Ascent"
      teamAName="Team Alpha"
    />,
  ).container;
}

/**
 * Reads the x coordinate of one marker: `cx` for the played circle, the
 * square's centre (`x + radius`) for the not-played rect.
 *
 * @param container - A container rendered by `renderGlyph`.
 * @param marker - Which marker to read.
 * @returns The marker's horizontal centre in viewBox user units.
 * @throws Error — when the expected marker element is missing (a structural
 *   regression, not a data one).
 */
function markerX(
  container: HTMLElement,
  marker: "played" | "not-played",
): number {
  if (marker === "played") {
    const circle = container.querySelector<SVGCircleElement>(
      'circle[data-marker="played"]',
    );
    if (circle === null) {
      throw new Error("played marker (filled circle) is missing");
    }
    return Number(circle.getAttribute("cx"));
  }
  const rect = container.querySelector<SVGRectElement>(
    'rect[data-marker="not-played"]',
  );
  if (rect === null) {
    throw new Error("not-played marker (hollow square) is missing");
  }
  return (
    Number(rect.getAttribute("x")) +
    Number(rect.getAttribute("width")) / 2
  );
}

describe("MapLeverageGlyph — marker positions follow the values", () => {
  it("puts the played marker left of the not-played marker when it is lower", () => {
    const container = renderGlyph(0.35, 0.62);
    expect(markerX(container, "played")).toBeLessThan(
      markerX(container, "not-played"),
    );
  });

  it("puts the played marker right of the not-played marker when it is higher", () => {
    const container = renderGlyph(0.68, 0.52);
    expect(markerX(container, "played")).toBeGreaterThan(
      markerX(container, "not-played"),
    );
  });

  it("maps 0 and 1 onto the axis ends and 0.5 onto the midline", () => {
    const container = renderGlyph(0, 1);
    expect(markerX(container, "played")).toBeCloseTo(MARKER_INSET, 5);
    expect(markerX(container, "not-played")).toBeCloseTo(
      VIEWBOX_WIDTH - MARKER_INSET,
      5,
    );
  });
});

describe("MapLeverageGlyph — clamping", () => {
  it("clamps out-of-range values into the drawn axis without throwing", () => {
    const container = renderGlyph(1.4, -0.5);
    const played = markerX(container, "played");
    const notPlayed = markerX(container, "not-played");
    expect(Number.isFinite(played)).toBe(true);
    expect(Number.isFinite(notPlayed)).toBe(true);
    for (const x of [played, notPlayed]) {
      expect(x).toBeGreaterThanOrEqual(MARKER_INSET);
      expect(x).toBeLessThanOrEqual(VIEWBOX_WIDTH - MARKER_INSET);
    }
    // Played (1.4 -> 1) is at the right end, not-played (-0.5 -> 0) at the
    // left end: clamping preserves the order the raw values imply.
    expect(played).toBeGreaterThan(notPlayed);
  });
});

describe("MapLeverageGlyph — sentence and shape channels", () => {
  it("renders the exact <title> sentence from the raw values", () => {
    const container = renderGlyph(0.35, 0.614375);
    expect(container.querySelector("title")?.textContent).toBe(
      "If the veto reaches Ascent, Team Alpha wins the series 35% of the " +
        "time; otherwise 61%.",
    );
  });

  it("distinguishes the two markers by shape element, not only by fill", () => {
    const container = renderGlyph(0.35, 0.62);
    const played = container.querySelector('[data-marker="played"]');
    const notPlayed = container.querySelector('[data-marker="not-played"]');
    expect(played?.tagName).toBe("circle");
    expect(notPlayed?.tagName).toBe("rect");
    expect(played?.getAttribute("fill")).not.toBe("none");
    expect(notPlayed?.getAttribute("fill")).toBe("none");
  });

  it("labels only the midline and the axis ends, with no shape legend", () => {
    const container = renderGlyph(0.35, 0.62);
    const labels = Array.from(container.querySelectorAll("text")).map(
      (label) => label.textContent,
    );
    // 0% / 100% are axis ticks; naming them is what keeps positional text
    // from being read as "left means played".
    expect(labels).toHaveLength(3);
    expect(labels).toEqual(
      expect.arrayContaining(["50%", "0%", "100%"]),
    );
    // Review 073 finding 1: no legend inside the glyph (it repeated per row).
    const text = container.textContent ?? "";
    expect(text).not.toContain("If played");
    expect(text).not.toContain("If not played");
  });
});

describe("MapLeverageShapeKey — one true legend for the markers", () => {
  it("names both shapes with swatches matching the glyph's markers", () => {
    const container = render(<MapLeverageShapeKey />).container;
    const played = container.querySelector('[data-shape-key="played"]');
    const notPlayed = container.querySelector(
      '[data-shape-key="not-played"]',
    );

    expect(container.querySelectorAll("[data-shape-key]").length).toBe(2);
    expect(played?.querySelector("circle")).not.toBeNull();
    expect(played?.querySelector("rect")).toBeNull();
    expect(played?.textContent).toContain("If played");
    expect(notPlayed?.querySelector("rect")).not.toBeNull();
    expect(notPlayed?.querySelector("circle")).toBeNull();
    expect(notPlayed?.textContent).toContain("If not played");
    // The swatches are decorative: the adjacent words carry the meaning.
    for (const svg of Array.from(container.querySelectorAll("svg"))) {
      expect(svg.getAttribute("aria-hidden")).toBe("true");
    }
  });
});
