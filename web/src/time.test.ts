// time.test.ts — P16 unit tests for the shared date/time helpers moved out
// of FixtureTimestamp.tsx (plan item 1).
//
// The one rule this file exists to pin: an ISO-8601 string with NO timezone
// offset is read as UTC, not as the runtime's local time. That is what keeps
// the stale banner and the fixture timestamp agreeing about corpus values
// like "2026-09-13T10:00:00".

import { describe, expect, it } from "vitest";

import { formatUtcDate, formatUtcDateTime, parseNaiveUtc } from "./time";

describe("parseNaiveUtc", () => {
  it("reads an offset-less value as UTC, not local time", () => {
    const parsed = parseNaiveUtc("2026-09-13T10:00:00");
    expect(parsed).not.toBeNull();
    expect((parsed as Date).toISOString()).toBe("2026-09-13T10:00:00.000Z");
  });

  it("accepts an explicit Z designator unchanged", () => {
    const parsed = parseNaiveUtc("2026-09-13T10:00:00Z");
    expect(parsed).not.toBeNull();
    expect((parsed as Date).toISOString()).toBe("2026-09-13T10:00:00.000Z");
  });

  it("honours a ±HH:MM offset instead of appending Z", () => {
    const parsed = parseNaiveUtc("2026-09-13T10:00:00+02:00");
    expect(parsed).not.toBeNull();
    expect((parsed as Date).toISOString()).toBe("2026-09-13T08:00:00.000Z");
  });

  it("reads a date-only value as midnight UTC", () => {
    const parsed = parseNaiveUtc("2026-09-13");
    expect(parsed).not.toBeNull();
    expect((parsed as Date).toISOString()).toBe("2026-09-13T00:00:00.000Z");
  });

  it("returns null for the empty string", () => {
    expect(parseNaiveUtc("")).toBeNull();
    expect(parseNaiveUtc("   ")).toBeNull();
  });

  it("returns null for garbage input", () => {
    expect(parseNaiveUtc("not-a-timestamp")).toBeNull();
    expect(parseNaiveUtc("2026-99-99T99:99:99")).toBeNull();
  });
});

describe("formatUtcDate", () => {
  it("formats the UTC calendar date as YYYY-MM-DD", () => {
    expect(formatUtcDate(new Date("2026-09-13T10:00:00.000Z"))).toBe(
      "2026-09-13",
    );
  });

  it("does not shift the date across a UTC boundary", () => {
    // 23:30 UTC on the 13th must stay on the 13th (no local-time drift).
    expect(formatUtcDate(new Date("2026-09-13T23:30:00.000Z"))).toBe(
      "2026-09-13",
    );
  });
});

describe("formatUtcDateTime", () => {
  it("formats the UTC date-time as YYYY-MM-DD HH:MM", () => {
    expect(formatUtcDateTime(new Date("2026-09-13T10:00:00.000Z"))).toBe(
      "2026-09-13 10:00",
    );
  });

  it("keeps the hour and minute UTC (no local-time drift)", () => {
    // 23:30 UTC must render 23:30, not a shifted local hour.
    expect(formatUtcDateTime(new Date("2026-09-13T23:30:00.000Z"))).toBe(
      "2026-09-13 23:30",
    );
  });
});
