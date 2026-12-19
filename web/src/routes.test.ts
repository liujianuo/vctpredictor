// routes.test.ts — unit tests for the shared route-path builder.
//
// Pins the trailing-slash href shape the fixture-list links and the
// match-detail route both rely on, so the links and the route params can
// never drift apart.

import { describe, expect, it } from "vitest";

import {
  METHODOLOGY_HREF,
  PAST_FORECASTS_HREF,
  matchHref,
} from "./routes";

describe("matchHref", () => {
  it("builds a trailing-slash href for a numeric match id", () => {
    expect(matchHref("9101")).toBe("/match/9101/");
  });

  it("percent-encodes ids that contain URL metacharacters", () => {
    expect(matchHref("a/b?c#d")).toBe("/match/a%2Fb%3Fc%23d/");
  });
});

describe("METHODOLOGY_HREF", () => {
  it("is the trailing-slash methodology route", () => {
    expect(METHODOLOGY_HREF).toBe("/methodology/");
  });
});

describe("PAST_FORECASTS_HREF", () => {
  it("is the methodology page's past-forecasts anchor", () => {
    expect(PAST_FORECASTS_HREF).toBe("/methodology/#past-forecasts");
  });
});
