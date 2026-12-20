// @vitest-environment happy-dom
// page.test.tsx — P21b tests for the methodology page and its body.

import { readFileSync } from "node:fs";
import path from "node:path";

import { render } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { Artifact } from "@/data/loadArtifact";
import { readMetricsSummary } from "@/components/methodology";

import Home from "../page";
import MatchPage from "../match/[matchId]/page";
import MethodologyPage, { MethodologyBody } from "./page";

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON.
 * @returns The parsed artifact cast to `Artifact`.
 * @throws Propagates the fs error / JSON.parse error on missing/malformed
 *   content.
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

beforeEach(() => {
  process.env.PRESENTATION_DATA_SOURCE = "bundled";
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

afterEach(() => {
  delete process.env.PRESENTATION_DATA_SOURCE;
  delete process.env.PRESENTATION_ARTIFACT_PATH;
});

describe("MethodologyBody — numbered branch (dev_artifact)", () => {
  const artifact = readArtifact("dev_artifact.json");
  const summary = readMetricsSummary(artifact.metrics);
  if (summary === null) {
    throw new Error("dev_artifact metrics should be non-empty");
  }

  it("renders the three tables with fixture-derived values", () => {
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.querySelectorAll("table")).toHaveLength(3);
    expect(container.querySelector('[data-metrics-table="per-map"]')).not.toBeNull();
    expect(container.querySelector('[data-metrics-table="series"]')).not.toBeNull();
    expect(container.querySelector('[data-metrics-table="veto"]')).not.toBeNull();

    const rps = summary.per_map.model.mean_rps;
    expect(container.textContent).toContain(rps.toFixed(4));

    const acc = summary.per_map.model.marginal_binary_accuracy;
    expect(container.textContent).toContain(`${Math.round(acc * 100)}%`);
  });

  it("states the series caption and the ±13 scale caveat from the fixture", () => {
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.textContent).toContain(
      `${summary.series.n_eval} held-out series`,
    );
    expect(container.textContent).toContain(
      `±${Math.round(summary.series.match_accuracy_se * 100)}`,
    );
    expect(container.textContent).toContain("±13");
  });

  it("reads the knobs and the 5,040 constant into the specifics", () => {
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.textContent).toContain(
      `${artifact.knobs.n_samples} sampled veto`,
    );
    expect(container.textContent).toContain(`${artifact.knobs.top_n} most likely`);
    expect(container.textContent).toContain("5,040");
  });

  it("shows no mismatch note when model versions agree", () => {
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.textContent).not.toContain(
      "different model build than the predictions",
    );
  });
});

describe("MethodologyBody — empty branch (edge_off_season)", () => {
  const artifact = readArtifact("edge_off_season.json");

  it("renders the empty state and no table", () => {
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.querySelector("[data-metrics-empty]")).not.toBeNull();
    expect(container.querySelector("table")).toBeNull();
  });

  it("still renders all four specifics and a numberless caveat", () => {
    const { container } = render(<MethodologyBody artifact={artifact} />);
    for (const id of ["sampled", "asymmetry", "coverage", "discrepancy"]) {
      expect(container.querySelector(`[data-specific="${id}"]`)).not.toBeNull();
    }
    const caveat = container.querySelector("[data-scale-caveat]");
    expect(caveat).not.toBeNull();
    expect(caveat?.textContent).not.toMatch(/\d/);

    // Finding 2: the discrepancy copy must not reference a table that
    // does not render in the empty state, and must name the per-map
    // table as the deployed model.
    const discrepancy = container.querySelector(
      '[data-specific="discrepancy"]',
    );
    expect(discrepancy?.textContent).not.toContain("table above");
    expect(discrepancy?.textContent).toContain(
      "deployed, temperature-scaled model",
    );
  });
});

describe("MethodologyBody — mismatch note", () => {
  it("shows the note when model versions differ", () => {
    const base = readArtifact("dev_artifact.json");
    const artifact = {
      ...base,
      model_version: "abc1234",
      metrics: { ...base.metrics, model_version: "deadbeef" },
    };
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.textContent).toContain(
      "different model build than the predictions",
    );
  });

  it("hides the note when either side is unstamped", () => {
    const artifact = readArtifact("dev_artifact.json"); // model_version "unstamped"
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.textContent).not.toContain(
      "different model build than the predictions",
    );
  });

  it.each([
    ["artifact stamped, metrics unstamped", "abc1234", "unstamped"],
    ["artifact unstamped, metrics stamped", "unstamped", "abc1234"],
  ])(
    "hides the note when one side is unstamped (%s)",
    (_label, artifactVersion, metricsVersion) => {
      const base = readArtifact("dev_artifact.json");
      const artifact = {
        ...base,
        model_version: artifactVersion,
        metrics: { ...base.metrics, model_version: metricsVersion },
      };
      const { container } = render(<MethodologyBody artifact={artifact} />);
      expect(container.textContent).not.toContain(
        "different model build than the predictions",
      );
    },
  );
});

describe("MethodologyBody — intervals-absent sentence", () => {
  it("adds the no-bands sentence when intervals_present is false", () => {
    const artifact = readArtifact("edge_intervals_absent.json");
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.textContent).toContain("This build ships no bands.");
  });
});

describe("MethodologyBody — drifted shape", () => {
  it("throws on a non-empty malformed metrics object", () => {
    const artifact = { ...readArtifact("dev_artifact.json"), metrics: { schema_version: 2 } };
    expect(() => render(<MethodologyBody artifact={artifact} />)).toThrow();
  });
});

describe("MethodologyPage — route-level static markup", () => {
  it("renders the metrics tables in the server markup", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const markup = renderToStaticMarkup(await MethodologyPage());
    expect(markup).toContain("data-metrics-table");
  });

  it("is linked from Home and a match page", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const home = renderToStaticMarkup(await Home());
    expect(home).toContain("/methodology");

    const match = renderToStaticMarkup(
      await MatchPage({ params: Promise.resolve({ matchId: "9101" }) }),
    );
    expect(match).toContain("/methodology");
  });
});

describe("MethodologyBody — past-forecasts and daily-retrain sections", () => {
  it("renders the past-forecasts and daily-retrain sections", () => {
    for (const fileName of ["dev_artifact.json", "edge_off_season.json"]) {
      const artifact = readArtifact(fileName);
      const { container, unmount } = render(
        <MethodologyBody artifact={artifact} />,
      );
      const headings = Array.from(container.querySelectorAll("h2")).map(
        (h) => h.textContent,
      );
      expect(headings).toContain("How past forecasts were made");
      expect(headings).toContain("The model retrains daily");
      expect(container.querySelector("#past-forecasts")).not.toBeNull();
      const text = container.textContent ?? "";
      expect(text).toContain("midnight UTC at the start of the match day");
      expect(text).toContain("only matches played before that day");
      expect(text).toContain("trained once per match day");
      expect(text).toContain("team and map statistics used the same");
      expect(text).toContain("never used to make or adjust");
      expect(text).toContain("append-only");
      expect(text).toContain("never rewritten");
      expect(text).toContain("show no uncertainty band");
      expect(text).toContain("retrains daily");
      expect(text).not.toContain("Retrospective");
      expect(text).not.toContain("retrospective");
      expect(text).not.toContain("Live forecast");
      expect(text).not.toContain("re-forecast");
      expect(text).not.toContain("updated model");
      unmount();
    }
  });
});
