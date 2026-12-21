// routes.test.ts — unit tests for the shared route-path builder.
//
// Pins the trailing-slash href shape the fixture-list links and the
// match-detail route both rely on, so the links and the route params can
// never drift apart.

import { describe, expect, it } from "vitest";

import {
  EVENTS_HREF,
  HOME_HREF,
  METHODOLOGY_HREF,
  PAST_EVENTS_HREF,
  PAST_FORECASTS_HREF,
  eventHref,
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

describe("eventHref", () => {
  it("builds a trailing-slash href for a numeric event key", () => {
    expect(eventHref("3181")).toBe("/events/3181/");
  });

  it("passes an n-fallback key through unchanged", () => {
    expect(eventHref("n-valorant-masters-example-2026-b7c60a43")).toBe(
      "/events/n-valorant-masters-example-2026-b7c60a43/",
    );
  });

  it("percent-encodes keys that contain URL metacharacters", () => {
    expect(eventHref("a/b")).toBe("/events/a%2Fb/");
  });
});

describe("top-level navigation hrefs", () => {
  it("expose the home, events and past-events routes", () => {
    expect(HOME_HREF).toBe("/");
    expect(EVENTS_HREF).toBe("/events/");
    expect(PAST_EVENTS_HREF).toBe("/past/");
  });
});
