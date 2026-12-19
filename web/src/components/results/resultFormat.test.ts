/*
 * resultFormat.test.ts — unit tests for the P34 pure result-format
 * helpers.
 */

import { describe, expect, it } from "vitest";

import {
  formatPercent,
  formatSeriesScore,
  formatUtc,
  noForecastText,
  priorMapsLabel,
  toFourWayTuple,
  vetoStepText,
} from "./resultFormat";

describe("formatPercent", () => {
  it("uses <1% for small non-zero probabilities", () => {
    expect(formatPercent(0.004)).toBe("<1%");
    expect(formatPercent(0.009)).toBe("<1%");
  });

  it("formats zero and ordinary probabilities as whole percentages", () => {
    expect(formatPercent(0)).toBe("0%");
    expect(formatPercent(0.01)).toBe("1%");
    expect(formatPercent(0.535)).toBe("54%");
    expect(formatPercent(1)).toBe("100%");
  });
});

describe("toFourWayTuple", () => {
  it("returns the same four values as a tuple", () => {
    expect(toFourWayTuple([0.1, 0.2, 0.3, 0.4])).toEqual([
      0.1, 0.2, 0.3, 0.4,
    ]);
  });

  it("throws when the vector is not length four", () => {
    expect(() => toFourWayTuple([0.2, 0.3, 0.5])).toThrow(/exactly 4/);
    expect(() => toFourWayTuple([0.1, 0.2, 0.3, 0.4, 0])).toThrow(
      /exactly 4/,
    );
  });
});

describe("priorMapsLabel", () => {
  it("pluralises singular and plural counts", () => {
    expect(priorMapsLabel(1)).toBe("1 prior map");
    expect(priorMapsLabel(0)).toBe("0 prior maps");
    expect(priorMapsLabel(14)).toBe("14 prior maps");
  });
});

describe("formatSeriesScore", () => {
  it("uses an en dash between the two scores", () => {
    expect(formatSeriesScore([2, 1])).toBe("2–1");
    expect(formatSeriesScore([0, 3])).toBe("0–3");
  });
});

describe("formatUtc", () => {
  it("formats a naive timestamp as UTC with a suffix", () => {
    expect(formatUtc("2026-08-30T12:00:00")).toBe("2026-08-30 12:00 UTC");
  });

  it("throws when the timestamp cannot be parsed", () => {
    expect(() => formatUtc("not-a-timestamp")).toThrow(/unparseable/);
  });
});

describe("vetoStepText", () => {
  it("renders ban and pick steps with the acting team", () => {
    expect(
      vetoStepText({
        action: "ban",
        map_name: "Ascent",
        team_name: "Team Alpha",
      }),
    ).toBe("Team Alpha bans Ascent");
    expect(
      vetoStepText({
        action: "pick",
        map_name: "Lotus",
        team_name: "Team Bravo",
      }),
    ).toBe("Team Bravo picks Lotus");
  });

  it("renders the decider step without a team", () => {
    expect(
      vetoStepText({
        action: "decider",
        map_name: "Sunset",
        team_name: null,
      }),
    ).toBe("Sunset is the decider");
  });

  it("falls back to team_tag and then Unknown team", () => {
    expect(
      vetoStepText({
        action: "ban",
        map_name: "Split",
        team_name: null,
        team_tag: "TA",
      }),
    ).toBe("TA bans Split");
    expect(
      vetoStepText({ action: "ban", map_name: "Split", team_name: null }),
    ).toBe("Unknown team bans Split");
  });

  it("throws for an unknown action", () => {
    expect(() =>
      vetoStepText({ action: "magic", map_name: "Split", team_name: "A" }),
    ).toThrow(/unknown veto action/);
  });
});

describe("noForecastText", () => {
  it("maps every contract reason code to its fixed copy", () => {
    expect(noForecastText("no_logged_forecast")).toBe(
      "No forecast was logged for this match.",
    );
    expect(noForecastText("no_pre_match_forecast")).toBe(
      "No forecast was logged before this match started, so none is shown.",
    );
    expect(noForecastText("forecast_teams_mismatch")).toBe(
      "The logged forecast was for a different pair of teams, so it is " +
        "not shown.",
    );
    expect(noForecastText("forecast_best_of_mismatch")).toBe(
      "The logged forecast assumed a different series length, so it is " +
        "not shown.",
    );
    expect(noForecastText("forecast_invalid")).toBe(
      "The logged forecast failed validation, so it is not shown.",
    );
  });

  it("throws for null and unknown reasons", () => {
    expect(() => noForecastText(null)).toThrow(/unknown no_forecast_reason/);
    expect(() => noForecastText("other")).toThrow(
      /unknown no_forecast_reason/,
    );
  });
});
