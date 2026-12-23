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

  it("renders only the applicable specifics and a numberless caveat", () => {
    const { container } = render(<MethodologyBody artifact={artifact} />);
    for (const id of ["sampled", "coverage"]) {
      expect(container.querySelector(`[data-specific="${id}"]`)).not.toBeNull();
    }
    for (const id of ["asymmetry", "discrepancy"]) {
      expect(container.querySelector(`[data-specific="${id}"]`)).toBeNull();
    }
    const caveat = container.querySelector("[data-scale-caveat]");
    expect(caveat).not.toBeNull();
    expect(caveat?.textContent).not.toMatch(/\d/);
    expect(caveat?.textContent).toContain(
      "The model is trained on a limited number of professional matches, " +
        "so its forecasts carry real uncertainty and small differences " +
        "between teams should not be over-read.",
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

describe("MethodologyBody — model-form summary", () => {
  it("shows the design paragraph, no mismatch note and no discrepancy item", () => {
    const base = readArtifact("dev_artifact.json");
    const artifact = {
      ...base,
      model_version: "abc1234",
      metrics: {
        ...base.metrics,
        model_version: "deadbeef",
        map_model_form: "m48_sep_wide",
      },
    };
    const { container } = render(<MethodologyBody artifact={artifact} />);
    const text = container.textContent ?? "";
    expect(text).toContain(
      "Computed on 2026-01-15 00:00 from matches held out from training: " +
        "the most recent completed matches at that time. The model is " +
        "refit each day on new results with the same design, and these " +
        "numbers describe that design rather than any single day's refit.",
    );
    expect(text).not.toContain(
      "These evaluation numbers were computed for a different model build",
    );
    expect(text).not.toContain("for dataset");
    expect(container.querySelector('[data-specific="discrepancy"]')).toBeNull();
  });
});

describe("MethodologyBody — conditional specifics", () => {
  it("hides the uncertainty-ranges item when intervals_present is false", () => {
    const artifact = readArtifact("edge_intervals_absent.json");
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.querySelector('[data-specific="asymmetry"]')).toBeNull();
    expect(container.textContent).not.toContain("This build ships no bands.");
    expect(container.textContent).not.toContain("Uncertainty ranges");
  });

  it("shows the uncertainty-ranges item with the ci_level percent", () => {
    const base = readArtifact("dev_artifact.json");
    const { container } = render(<MethodologyBody artifact={base} />);
    const block = container.querySelector('[data-specific="asymmetry"]');
    expect(block).not.toBeNull();
    const ci = Math.round(base.knobs.ci_level * 100);
    const text = block?.textContent ?? "";
    expect(text).toContain("Uncertainty ranges");
    expect(text).toContain(`spans the middle ${ci}%`);
    expect(text).toContain("training matches resampled with replacement");
    expect(text).toContain(
      "each refit using the same temperature as the headline probability",
    );
    expect(text).toContain("rounded outward to whole percentages");
    expect(text).toContain(
      "They describe uncertainty in the fitted model only, not in the veto;",
    );
    expect(text).not.toContain("uncalibrated");
  });

  it("uses artifact.knobs.ci_level rather than a hard-coded percent", () => {
    const base = readArtifact("dev_artifact.json");
    const artifact = {
      ...base,
      knobs: { ...base.knobs, ci_level: 0.8 },
    };
    const { container } = render(<MethodologyBody artifact={artifact} />);
    const text =
      container.querySelector('[data-specific="asymmetry"]')?.textContent ?? "";
    expect(text).toContain("spans the middle 80%");
  });

  it("hides the discrepancy item when metrics are empty", () => {
    const artifact = readArtifact("edge_off_season.json");
    const { container } = render(<MethodologyBody artifact={artifact} />);
    expect(container.querySelector('[data-specific="discrepancy"]')).toBeNull();
  });

  it("shows the discrepancy item when metrics are present", () => {
    const artifact = readArtifact("dev_artifact.json");
    const { container } = render(<MethodologyBody artifact={artifact} />);
    const discrepancy = container.querySelector(
      '[data-specific="discrepancy"]',
    );
    expect(discrepancy).not.toBeNull();
    expect(discrepancy?.textContent).not.toContain("table above");
    expect(discrepancy?.textContent).toContain(
      "deployed, temperature-scaled model",
    );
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

describe("MethodologyBody — methodology copy", () => {
  const FORBIDDEN = [
    "retrospective",
    "re-forecast",
    "previously",
    "now uses",
    "switched",
    "v1",
    "world2026",
    "EMEA-only",
    "earlier model",
  ];

  it("renders the exact all-region, forecasts and retrain copy", () => {
    const artifact = readArtifact("edge_off_season.json");
    const { container } = render(<MethodologyBody artifact={artifact} />);
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toContain("Things that look like bugs but aren't");
    expect(headings).toContain("The model retrains daily");
    expect(container.querySelector("#past-forecasts")).not.toBeNull();
    const text = container.textContent ?? "";
    expect(text).toContain(
      "The model is trained on matches from all four VCT leagues — " +
        "Americas, EMEA, Pacific and China — and the international events.",
    );
    expect(text).toContain(
      "Teams from different leagues rarely meet, so the model also " +
        "estimates a strength for each league, overall and for the current " +
        "season, from the matches where teams from different leagues do " +
        "meet.",
    );
    expect(text).toContain(
      "The difference between the two teams' league strengths is one of " +
        "its inputs; for two teams from the same league it is zero.",
    );
    expect(text).toContain(
      "A team with no completed matches in the model's data — a newly " +
        "promoted team, or a team that has replaced most of its roster — " +
        "starts from a rating built from its five players' most recent " +
        "teams. A player arriving from a league team carries that team's " +
        "rating; a player arriving from Challengers or Ascension carries " +
        "their team's result placed on the league's scale. The five are " +
        "averaged and pulled toward the usual level of a newly promoted " +
        "team in that league. A team that keeps at least three players " +
        "from another team's last lineup carries that team's record " +
        "instead. Once a team plays, its own results take over.",
    );
    expect(text).toContain("How forecasts are made");
    expect(text).toContain(
      "Every forecast is made before its match by a model trained only " +
        "on matches completed before that match, and the team and map " +
        "statistics it uses include only matches finished before the " +
        "forecast.",
    );
    expect(text).toContain(
      "Each finished match in the results list is shown next to the " +
        "forecast the model made before it was played. The result itself " +
        "is never used to make or adjust that forecast.",
    );
    expect(text).toContain(
      "Each match shows one forecast: the latest one made before the " +
        "match. Forecasts are kept in an append-only log, so a recorded " +
        "forecast is never rewritten.",
    );
    expect(text).toContain(
      "Once a day the site checks every tracked VCT event — the four " +
        "leagues and the international events — for newly finished " +
        "matches. If there are any, the model is refitted to include them. " +
        "The new model replaces the old one only if every component " +
        "trains cleanly and its accuracy on held-out matches has not got " +
        "worse beyond a small tolerance; otherwise the previous model " +
        "stays in use.",
    );
    expect(text).not.toContain("bootstrap refits");
    expect(text).not.toContain("This build ships no bands.");
  });

  it("contains none of the forbidden change-history strings", () => {
    for (const fileName of ["dev_artifact.json", "edge_off_season.json"]) {
      const artifact = readArtifact(fileName);
      const { container, unmount } = render(
        <MethodologyBody artifact={artifact} />,
      );
      // The dev fixture's metrics table prints its dataset_version as
      // data, not copy; inspect the prose outside the metrics section.
      const clone = container.cloneNode(true) as HTMLElement;
      clone
        .querySelectorAll('section[aria-labelledby="methodology-how-well"]')
        .forEach((node) => node.remove());
      const prose = clone.textContent ?? "";
      for (const forbidden of FORBIDDEN) {
        expect(prose.toLowerCase()).not.toContain(forbidden.toLowerCase());
      }
      expect(prose).not.toContain("Live forecast");
      expect(prose).not.toContain("updated model");
      unmount();
    }
  });

  it("sets the methodology metadata description", async () => {
    const { metadata } = await import("./page");
    expect(metadata.description).toBe(
      "How the VCT Predictor's model forecasts matches across the four VCT " +
        "leagues and the international events, and what to keep in mind " +
        "when reading it.",
    );
  });
});

describe("MethodologyBody — navigation (P41b)", () => {
  it("removes the back link and marks Methodology current", async () => {
    process.env.PRESENTATION_ARTIFACT_PATH =
      "../tests/fixtures/presentation/dev_artifact.json";
    const { container } = render(await MethodologyPage());
    const main = container.querySelector("main");
    const backLinks = Array.from(main?.querySelectorAll("a") ?? []).filter(
      (a) => (a.textContent ?? "").includes("←"),
    );
    expect(backLinks).toEqual([]);
    const current = container.querySelectorAll("[aria-current]");
    expect(current).toHaveLength(1);
    expect(current[0].textContent).toBe("Methodology");
    expect(current[0].getAttribute("aria-current")).toBe("page");
  });
});
