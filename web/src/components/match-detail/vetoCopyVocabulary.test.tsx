// @vitest-environment happy-dom
// vetoCopyVocabulary.test.tsx — P47 guard test for the veto vocabulary.
//
// Rule: "range" is reserved for model uncertainty (P46/P47); veto copy
// says "band" or "spread". `\brange` keeps words like "arrange" or "orange"
// from matching. Every exported veto copy constant and the full rendered
// text (including SVG <title>s) of the veto-spread components must be free
// of it. Components that legitimately show per-map uncertainty ranges
// (`RankedVetoDetail`, `VetoPerMapDetail`, `RankedVetoPanel`) are NOT
// rendered here; only their exported copy constants are checked.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";
import { render } from "@testing-library/react";

import type { Artifact } from "@/data/loadArtifact";

import {
  coverageSentence,
  NO_COVERAGE_SENTENCE,
} from "./coverage";
import {
  formatBanSentence,
  formatDeciderSentence,
  formatPickSentence,
  VetoActionSequence,
} from "./VetoActionSequence";
import {
  LITTLE_EFFECT_NOTE,
  MapLeveragePanel,
  NO_LEVERAGE_NOTE,
  SECTION_LABEL,
  TABLE_CAPTION,
} from "./MapLeveragePanel";
import { RANKED_VETO_LABEL } from "./RankedVetoPanel";
import {
  MARGINAL_BANDS_CAPTION,
  SeriesDistributionChart,
} from "./SeriesDistributionChart";
import { EMPTY_PER_MAP_NOTE } from "./VetoPerMapDetail";
import {
  VETO_SCORELINE_LABEL,
  VetoScorelineDetail,
} from "./VetoScorelineDetail";

/**
 * Reads one committed presentation fixture from the repo-root corpus,
 * resolved relative to web/ (the cwd `npm test` runs from), typed as the
 * production `Artifact`.
 *
 * @param fileName - Basename of the fixture JSON under
 *   `tests/fixtures/presentation/`.
 * @returns The parsed artifact cast to `Artifact` (values come from the
 *   committed file).
 * @throws Propagates the fs error when the fixture is missing/unreadable,
 *   and any JSON.parse error on malformed content — a broken fixture must
 *   fail these tests loudly.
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
const LOW_FIXTURE = readArtifact("edge_low_coverage.json").fixtures[0];
const ABSENT_FIXTURE = readArtifact("edge_intervals_absent.json").fixtures[0];

describe("veto copy vocabulary — exported constants", () => {
  it("uses no \"range\" in any exported veto copy string", () => {
    const strings = [
      MARGINAL_BANDS_CAPTION,
      VETO_SCORELINE_LABEL,
      RANKED_VETO_LABEL,
      EMPTY_PER_MAP_NOTE,
      SECTION_LABEL,
      TABLE_CAPTION,
      LITTLE_EFFECT_NOTE,
      NO_LEVERAGE_NOTE,
      formatBanSentence("Team Alpha", "Ascent"),
      formatPickSentence("Team Alpha", "Ascent"),
      formatDeciderSentence("Ascent"),
      NO_COVERAGE_SENTENCE,
      coverageSentence(3, 0.8),
      coverageSentence(0, 0),
    ];
    for (const text of strings) {
      expect(text).not.toMatch(/\brange/i);
    }
  });
});

describe("veto copy vocabulary — rendered components", () => {
  it("renders no \"range\" text in the veto-spread components", () => {
    const emptyLeverage = structuredClone(ABSENT_FIXTURE);
    emptyLeverage.map_leverage = [];
    const overall = DEV_FIXTURE.overall;
    const sensitivity = overall.veto_sensitivity;
    const devVeto = DEV_FIXTURE.top_vetos[0];

    const containers = [
      render(
        <SeriesDistributionChart
          probabilities={overall.series_probabilities}
          labels={DEV_FIXTURE.scoreline_labels}
          bandLow={sensitivity.unweighted_band_low}
          bandHigh={sensitivity.unweighted_band_high}
          meanBandWidth={sensitivity.mean_band_width}
          vetoImpact={DEV_FIXTURE.veto_impact}
        />,
      ).container,
      render(<MapLeveragePanel fixture={LOW_FIXTURE} />).container,
      render(<MapLeveragePanel fixture={emptyLeverage} />).container,
      render(
        <VetoScorelineDetail
          probabilities={devVeto.series_probabilities}
          labels={DEV_FIXTURE.scoreline_labels}
        />,
      ).container,
      render(
        <VetoActionSequence
          actions={devVeto.actions}
          teamAId={DEV_FIXTURE.team_a.id}
          teamBId={DEV_FIXTURE.team_b.id}
        />,
      ).container,
    ];

    for (const container of containers) {
      expect(container.textContent ?? "").not.toMatch(/\brange/i);
    }
  });
});
