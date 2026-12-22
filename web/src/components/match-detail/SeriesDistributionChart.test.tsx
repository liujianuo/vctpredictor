// @vitest-environment happy-dom
// SeriesDistributionChart.test.tsx — P12 DOM tests for the scoreline
// distribution, the veto-band overlay, the `mean_band_width` scalar and the
// veto-band caption (plan item 3).
//
// Environment note: happy-dom per vitest.config.ts (see the same note in
// every P10/P11 DOM test file). Assertions are structural/textual. Fixture
// values are read from the committed P7b corpus.
//
// Band assertion style follows the existing `BandExtent.test.tsx`: the
// overlay is proven to have been passed through by finding the per-bar
// "spread lo–hi" <title> the BandExtent primitive emits plus the translucent
// region <rect> (the one carrying `fill-opacity`).

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";

import {
  MARGINAL_BANDS_CAPTION,
  SeriesDistributionChart,
} from "./SeriesDistributionChart";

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

const DEV_FIXTURE = readArtifact("dev_artifact.json").fixtures[0];
const OVERALL = DEV_FIXTURE.overall;
const SENSITIVITY = OVERALL.veto_sensitivity;

/** All <title> texts inside a rendered container, for structural assertions. */
function titles(container: HTMLElement): string[] {
  return Array.from(container.querySelectorAll("title")).map(
    (title) => title.textContent ?? "",
  );
}

describe("SeriesDistributionChart — real dev_artifact values (fixture 9101)", () => {
  it("renders the bars, the band overlay, the scalar and the caption", () => {
    const { container } = render(
      <SeriesDistributionChart
        probabilities={OVERALL.series_probabilities}
        labels={DEV_FIXTURE.scoreline_labels}
        bandLow={SENSITIVITY.unweighted_band_low}
        bandHigh={SENSITIVITY.unweighted_band_high}
        meanBandWidth={SENSITIVITY.mean_band_width}
        vetoImpact={DEV_FIXTURE.veto_impact}
      />,
    );

    // Four scoreline bars with their positional tick labels.
    const barRects = Array.from(container.querySelectorAll("rect")).filter(
      (rect) => rect.getAttribute("fill-opacity") === null,
    );
    expect(barRects.length).toBe(4);
    expect(container.textContent).toContain("2-0");
    expect(container.textContent).toContain("0-2");

    // Each bar carries its BandExtent region (translucent rect) and the
    // band values are exposed through the "spread lo–hi" <title> fallback,
    // which proves bandLow/bandHigh were passed through to the chart.
    const bandRects = Array.from(container.querySelectorAll("rect")).filter(
      (rect) => rect.getAttribute("fill-opacity") !== null,
    );
    expect(bandRects.length).toBe(4);
    expect(titles(container)).toContain("spread 0.30–0.50");
    expect(titles(container)).toContain("spread 0.00–0.20");

    // The scalar is real visible DOM text, not a title/aria-only attribute.
    expect(container.textContent).toContain("Mean veto band width: 0.20");

    // The v7 full veto-impact indicator sits above the scalar line.
    expect(container.textContent).toContain("Veto impact: high");
    expect(
      container.querySelectorAll('[data-veto-impact="high"] [data-filled="true"]'),
    ).toHaveLength(3);
    const textBefore = container.textContent ?? "";
    expect(textBefore.indexOf("Veto impact: high")).toBeLessThan(
      textBefore.indexOf("Mean veto band width"),
    );

    // §7.2's anti-overclaim caption, rendered unconditionally, in plain
    // veto-spread language (it must not borrow the per-map refit wording).
    const text = container.textContent ?? "";
    expect(text).toContain(MARGINAL_BANDS_CAPTION);
    expect(text).toContain("likely map vetoes");
    expect(text).toContain("don't combine");
    expect(text).not.toContain("range in brackets");
    expect(text).not.toContain("retrained");
    // P47: "range" is reserved for model uncertainty (P46); veto copy says
    // "band" or "spread".
    expect(text).not.toMatch(/\brange/i);
  });
});

describe("SeriesDistributionChart — fail-loud misalignment", () => {
  // A band array that is not parallel to the scoreline probabilities would
  // silently misalign the overlay, so the P10 primitive throws and the throw
  // must not be swallowed here.
  it("propagates the chart's parallel-array validation error", () => {
    expect(() =>
      render(
        <SeriesDistributionChart
          probabilities={[0.38, 0.17, 0.15, 0.3]}
          labels={["2-0", "2-1", "1-2", "0-2"]}
          bandLow={[0.3, 0.2, 0.1]}
          bandHigh={[0.5, 0.4, 0.3]}
          meanBandWidth={0.2}
          vetoImpact="high"
        />,
      ),
    ).toThrow();
  });
});
