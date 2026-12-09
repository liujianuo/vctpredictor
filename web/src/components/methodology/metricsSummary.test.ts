// metricsSummary.test.ts — P21b tests for the metrics narrowing gate.

import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { readMetricsSummary } from "./metricsSummary";

/**
 * Reads the dev artifact's populated metrics object.
 *
 * @returns The parsed `metrics` object (an open record).
 * @throws Propagates the fs error / JSON.parse error on missing/malformed
 *   content.
 */
function readDevMetrics(): Record<string, unknown> {
  const fixturePath = path.join(
    process.cwd(),
    "..",
    "tests",
    "fixtures",
    "presentation",
    "dev_artifact.json",
  );
  const artifact = JSON.parse(readFileSync(fixturePath, "utf8")) as {
    metrics: Record<string, unknown>;
  };
  return artifact.metrics;
}

/**
 * Sets one nested key in a deep copy of `metrics` and returns the copy.
 *
 * @param metrics - The metrics object to copy and mutate.
 * @param keys - The sequence of keys to the leaf.
 * @param value - The replacement value.
 * @returns The mutated copy.
 * @throws Nothing.
 */
function setPath(
  metrics: Record<string, unknown>,
  keys: string[],
  value: unknown,
): Record<string, unknown> {
  const copy = structuredClone(metrics) as Record<string, unknown>;
  let node = copy;
  for (const key of keys.slice(0, -1)) {
    node = node[key] as Record<string, unknown>;
  }
  node[keys[keys.length - 1]] = value;
  return copy;
}

/**
 * Removes one nested key from a deep copy of `metrics` and returns it.
 *
 * @param metrics - The metrics object to copy and mutate.
 * @param keys - The sequence of keys to the leaf.
 * @returns The mutated copy.
 * @throws Nothing.
 */
function deletePath(
  metrics: Record<string, unknown>,
  keys: string[],
): Record<string, unknown> {
  const copy = structuredClone(metrics) as Record<string, unknown>;
  let node = copy;
  for (const key of keys.slice(0, -1)) {
    node = node[key] as Record<string, unknown>;
  }
  delete node[keys[keys.length - 1]];
  return copy;
}

describe("readMetricsSummary", () => {
  it("returns null for the {} empty state", () => {
    expect(readMetricsSummary({})).toBeNull();
  });

  it("returns a typed object for the dev artifact's metrics", () => {
    const summary = readMetricsSummary(readDevMetrics());
    expect(summary).not.toBeNull();
    expect(summary?.schema_version).toBe(1);
    expect(summary?.series.n_eval).toBe(15);
    expect(summary?.veto.ban.n_steps).toBe(60);
  });

  it.each([
    ["missing series.match_accuracy_se", deletePath(readDevMetrics(), ["series", "match_accuracy_se"]), "match_accuracy_se"],
    ["schema_version 2", setPath(readDevMetrics(), ["schema_version"], 2), "schema_version"],
    ["a string metric", setPath(readDevMetrics(), ["per_map", "model", "mean_rps"], "x"), "mean_rps"],
    ["a boolean count", setPath(readDevMetrics(), ["veto", "ban", "n_steps"], true), "n_steps"],
    ["NaN", setPath(readDevMetrics(), ["series", "match_accuracy_se"], NaN), "match_accuracy_se"],
    ["a non-integer n_eval", setPath(readDevMetrics(), ["series", "n_eval"], 15.5), "n_eval"],
  ])("throws an Error naming the path for %s", (_label, metrics, pathPart) => {
    expect(() => readMetricsSummary(metrics)).toThrowError(pathPart);
  });
});
