// @vitest-environment happy-dom
// ResultDetailView.test.tsx — P34 prediction-vs-result view tests,
// backed by the committed dev artifact corpus.

import { readFileSync } from "node:fs";
import path from "node:path";

import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { Artifact, CompletedFixture } from "@/data/loadArtifact";

import { ResultDetailView } from "./ResultDetailView";
import { vetoStepText } from "./resultFormat";

/**
 * Reads one committed presentation fixture from the repo-root corpus.
 *
 * @param fileName - Basename of the fixture JSON.
 * @returns The parsed artifact cast to `Artifact`.
 * @throws Propagates the fs error / JSON.parse error on missing or
 *   malformed content.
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

/**
 * Deep-clones a result record for in-test mutation.
 *
 * @param result - The completed match record to clone.
 * @returns A structural clone safe to mutate.
 * @throws Nothing.
 */
function cloneResult(result: CompletedFixture): CompletedFixture {
  return JSON.parse(JSON.stringify(result)) as CompletedFixture;
}

/**
 * Returns a record's non-null comparison, throwing when absent.
 *
 * @param result - The completed match record.
 * @returns The record's comparison.
 * @throws Error — when the record has no comparison (fixture bug).
 */
function comparisonOf(
  result: CompletedFixture,
): NonNullable<CompletedFixture["comparison"]> {
  if (result.comparison === null) {
    throw new Error(`expected ${result.match_id} to carry a comparison`);
  }
  return result.comparison;
}

const DEV = readArtifact("dev_artifact.json");
const RESULT_9201 = DEV.results[0];
const RESULT_9202 = DEV.results[1];

afterEach(() => {
  cleanup();
});

describe("ResultDetailView — heading structure", () => {
  it("renders the five forecast blocks for 9201", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual([
      "Result",
      "Prediction vs result",
      "Series score",
      "Veto",
      "Maps",
    ]);
  });

  it("renders Result and Forecast for 9202 with the no_logged_forecast copy", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9202} headings />,
    );
    const headings = Array.from(container.querySelectorAll("h2")).map(
      (h) => h.textContent,
    );
    expect(headings).toEqual(["Result", "Forecast"]);
    expect(container.textContent).toContain(
      "No forecast was logged for this match.",
    );
  });
});

describe("ResultDetailView — 9201 comparisons", () => {
  it("marks the veto steps that matched and renders all seven", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    const comparison = comparisonOf(RESULT_9201);
    expect(
      container.querySelectorAll('li[data-step-match="true"]'),
    ).toHaveLength(comparison.veto_steps_matched ?? -1);
    const ol = container.querySelector("ol");
    expect(ol?.querySelectorAll("li")).toHaveLength(7);
  });

  it("highlights exactly one actual score bar and states the actual score", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    expect(container.querySelectorAll("[data-actual-score]")).toHaveLength(1);
    const text = container.textContent ?? "";
    expect(text).toContain("Actual score 2-1");
    expect(text).toContain("the model gave it 17%");
  });

  it("states the most likely score and that it was missed", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    const text = container.textContent ?? "";
    expect(text).toContain("Most likely score: 2-0");
    expect(text).toContain("✗ missed");
  });

  it("renders one priced map row per played map with a bar and backing text", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    const rows = Array.from(
      container.querySelectorAll("li[data-map-index]"),
    );
    expect(rows).toHaveLength(RESULT_9201.result.maps.length);
    for (const row of rows) {
      expect(row.querySelector("svg")).not.toBeNull();
      expect(row.textContent ?? "").toMatch(/from \d+ prior maps/);
    }
  });
});

describe("ResultDetailView — malformed or edge-case clones", () => {
  it("shows the unpriced note and no svg for an unpriced map", () => {
    const clone = cloneResult(RESULT_9201);
    const comparison = comparisonOf(clone);
    const map0 = comparison.maps[0];
    map0.forecast_source = null;
    map0.probabilities = null;
    map0.p_a_wins_map = null;
    map0.n_games_backing = null;
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    const row = container.querySelector('li[data-map-index="0"]');
    expect(row?.querySelector("[data-map-unpriced]")).not.toBeNull();
    expect(row?.querySelector("svg")).toBeNull();
  });

  it("shows the highest-ranked-veto note for a top_veto-sourced map", () => {
    const clone = cloneResult(RESULT_9201);
    const comparison = comparisonOf(clone);
    comparison.maps[0].forecast_source = "top_veto";
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    expect(container.textContent).toContain("highest-ranked veto");
    expect(container.textContent).toContain(
      "This map was not in the model's step-by-step most likely veto; " +
        "its forecast comes from the highest-ranked veto that included " +
        "it.",
    );
  });

  it("says the veto was not recorded when result.veto is null", () => {
    const clone = cloneResult(RESULT_9201);
    clone.result.veto = null;
    const comparison = comparisonOf(clone);
    comparison.veto_reference = null;
    comparison.veto_aligned_actions = null;
    comparison.veto_step_swapped = null;
    comparison.veto_step_matches = null;
    comparison.veto_steps_matched = null;
    comparison.actual_veto_rank = null;
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    expect(container.textContent).toContain(
      "The actual veto was not recorded for this match.",
    );
    expect(container.querySelector("ol")).toBeNull();
  });

  it("states the actual veto rank when present", () => {
    const clone = cloneResult(RESULT_9201);
    const comparison = comparisonOf(clone);
    comparison.actual_veto_rank = 2;
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    expect(container.textContent).toContain("#2 most likely");
  });

  it("renders the training-cutoff suffix for both forecast kinds", () => {
    for (const kind of ["live", "retrospective"] as const) {
      const clone = cloneResult(RESULT_9201);
      if (clone.forecast === null) {
        throw new Error("expected 9201 to carry a forecast");
      }
      clone.forecast.forecast_kind = kind;
      const { container, unmount } = render(
        <ResultDetailView result={clone} headings />,
      );
      const text = container.textContent ?? "";
      expect(text).toContain(
        "trained only on matches before 2026-08-30",
      );
      expect(text).not.toContain("Retrospective");
      expect(text).not.toContain("retrospective");
      expect(text).not.toContain("Live");
      unmount();
    }
  });

  it("renders the predicted veto from veto_aligned_actions", () => {
    const clone = cloneResult(RESULT_9201);
    const comparison = comparisonOf(clone);
    if (comparison.veto_aligned_actions === null) {
      throw new Error("expected 9201 to carry veto_aligned_actions");
    }
    const aligned = comparison.veto_aligned_actions;
    const first = aligned[0];
    aligned[0] = aligned[1];
    aligned[1] = first;
    comparison.veto_step_swapped = [
      true,
      true,
      false,
      false,
      false,
      false,
      false,
    ];
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    const rows = container.querySelectorAll("li[data-step-swapped]");
    expect(rows[0]?.textContent).toContain(vetoStepText(aligned[0]));
    expect(
      container.querySelectorAll('li[data-step-swapped="true"]'),
    ).toHaveLength(2);
    const text = container.textContent ?? "";
    expect(text.split("(reordered within stage)")).toHaveLength(3);
    expect(
      container.querySelector("[data-veto-aligned-note]"),
    ).not.toBeNull();
  });

  it("omits the aligned note when no stage was swapped", () => {
    const clone = cloneResult(RESULT_9201);
    const comparison = comparisonOf(clone);
    if (comparison.veto_aligned_actions === null) {
      throw new Error("expected 9201 to carry veto_aligned_actions");
    }
    comparison.veto_step_swapped = comparison.veto_aligned_actions.map(
      () => false,
    );
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    expect(
      container.querySelector("[data-veto-aligned-note]"),
    ).toBeNull();
    expect(
      container.querySelectorAll('li[data-step-swapped="true"]'),
    ).toHaveLength(0);
  });

  it("throws when a recorded veto has no veto_aligned_actions", () => {
    const clone = cloneResult(RESULT_9201);
    const comparison = comparisonOf(clone);
    comparison.veto_aligned_actions = null;
    comparison.veto_step_swapped = null;
    expect(() =>
      render(<ResultDetailView result={clone} headings />),
    ).toThrow(/no veto_aligned_actions/);
  });

  it("throws when comparison.maps is not parallel to result.maps", () => {
    const clone = cloneResult(RESULT_9201);
    const comparison = comparisonOf(clone);
    comparison.maps = comparison.maps.slice(0, 1);
    expect(() =>
      render(<ResultDetailView result={clone} headings />),
    ).toThrow(/not parallel/);
  });
});

describe("ResultDetailView — team colour scope and veto swatches (P40)", () => {
  it("puts the scope class and four per-record custom properties on the root", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    const root = container.firstElementChild as HTMLElement;
    expect(root.classList.contains("vct-team-scope")).toBe(true);
    const colorA = RESULT_9201.team_a.color;
    const colorB = RESULT_9201.team_b.color;
    if (colorA === null || colorB === null) {
      throw new Error("dev result teams must carry shipped colours");
    }
    expect(root.style.getPropertyValue("--vct-team-a-light")).toBe(
      colorA.light,
    );
    expect(root.style.getPropertyValue("--vct-team-a-dark")).toBe(colorA.dark);
    expect(root.style.getPropertyValue("--vct-team-b-light")).toBe(
      colorB.light,
    );
    expect(root.style.getPropertyValue("--vct-team-b-dark")).toBe(colorB.dark);
  });

  it("uses neutral vars when the record teams have null colours", () => {
    const clone = cloneResult(RESULT_9201);
    clone.team_a.color = null;
    clone.team_b.color = null;
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    const root = container.firstElementChild as HTMLElement;
    for (const key of [
      "--vct-team-a-light",
      "--vct-team-a-dark",
      "--vct-team-b-light",
      "--vct-team-b-dark",
    ]) {
      expect(root.style.getPropertyValue(key)).toBe(
        "var(--vct-color-team-neutral)",
      );
    }
  });

  it("shows side swatches for resolved veto teams", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    const swatches = container.querySelectorAll("ol [data-side-swatch]");
    expect(swatches.length).toBeGreaterThan(0);
    const sides = new Set(
      Array.from(swatches).map((el) => el.getAttribute("data-side-swatch")),
    );
    expect(sides.has("a")).toBe(true);
    expect(sides.has("b")).toBe(true);
  });

  it("shows no swatch when the veto step team is null", () => {
    const clone = cloneResult(RESULT_9201);
    const comparison = comparisonOf(clone);
    if (
      clone.result.veto === null ||
      comparison.veto_aligned_actions === null
    ) {
      throw new Error("expected 9201 veto data");
    }
    for (const action of clone.result.veto) {
      action.team = null;
    }
    for (const action of comparison.veto_aligned_actions) {
      action.team = null;
    }
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    expect(container.querySelectorAll("ol [data-side-swatch]")).toHaveLength(0);
  });
});

describe("ResultDetailView — result score line spacing (P41b)", () => {
  it("uses a wrapping flex score line with gap-x-3", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    const scoreLine = Array.from(
      container.querySelectorAll('section[aria-labelledby="result-score"] p'),
    ).find((p) => p.querySelectorAll(".vct-team-mark").length === 2);
    expect(scoreLine).not.toBeUndefined();
    const classes = (scoreLine?.getAttribute("class") ?? "").split(/\s+/);
    expect(classes).toContain("flex");
    expect(classes).toContain("flex-wrap");
    expect(classes).toContain("items-baseline");
    expect(classes).toContain("gap-x-3");
    expect(classes).toContain("text-lg");
  });
});

describe("ResultDetailView — data backing (v7)", () => {
  it("renders the full badge with the threshold wording when present", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings limitedBelowMaps={20} />,
    );
    const badge = container.querySelector('[data-data-backing="solid"]');
    expect(badge?.textContent).toBe("Solid history");
    const text = container.textContent ?? "";
    expect(text).toContain(
      "Both teams have at least 20 completed maps in the model's match data before this forecast.",
    );
    expect(text).toContain("Team Alpha:");
    expect(text).toContain("Team Bravo:");
    expect(container.querySelector("[title]")).toBeNull();
  });

  it("is absent when forecast.data_backing is null", () => {
    const clone = cloneResult(RESULT_9201);
    if (clone.forecast === null) {
      throw new Error("expected 9201 to carry a forecast");
    }
    clone.forecast.data_backing = null;
    const { container } = render(
      <ResultDetailView result={clone} headings />,
    );
    expect(container.querySelector("[data-data-backing]")).toBeNull();
  });

  it("renders no veto-impact UI on the result page", () => {
    const { container } = render(
      <ResultDetailView result={RESULT_9201} headings />,
    );
    expect(container.querySelector("[data-veto-impact]")).toBeNull();
  });
});
