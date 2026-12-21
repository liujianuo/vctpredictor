/*
 * metricsSummary.ts — P21b narrowing of the open `metrics` object.
 *
 * `MetricsSummary` is `Record<string, unknown>` (the open schema object),
 * so nothing on the methodology page may touch a metric until it has been
 * narrowed. `readMetricsSummary` is that single gate: it returns `null`
 * for the `{}` empty state and otherwise checks the full v1 shape
 * (mirroring `presentation/metrics.py`'s summary), throwing an `Error`
 * naming the first bad path. Throwing fails `next build` loudly, the same
 * Q3 doctrine as a bad artifact — Python already validated this object,
 * so a throw here means the Python and TypeScript contracts have drifted.
 *
 * The optional `map_model_form` provenance key (task 133 D2) is passed
 * through when present (string-checked); absent, the key is omitted from
 * the narrowed object, so the v1 shape is unchanged.
 */

import type { MetricsSummary } from "@/data/loadArtifact";

/** The per-map/series metric block (proper scores and accuracy). */
export interface ScoreMetricBlock {
  /** Mean ranked probability score. */
  mean_rps: number;
  /** Mean log loss. */
  mean_log_loss: number;
  /** Mean marginal binary accuracy in [0, 1]. */
  marginal_binary_accuracy: number;
}

/** The veto-step metric block (cross-entropy and top-k accuracies). */
export interface VetoMetricBlock {
  /** Mean cross-entropy. */
  mean_cross_entropy: number;
  /** Top-1 accuracy in [0, 1]. */
  top1_accuracy: number;
  /** Top-3 accuracy in [0, 1]. */
  top3_accuracy: number;
}

/** The narrowed v1 metrics summary, mirroring `presentation/metrics.py`. */
export interface MetricsSummaryV1 {
  /** Schema version, exactly 1. */
  schema_version: 1;
  /** Dataset version, e.g. "v1". */
  dataset_version: string;
  /** Model provenance git SHA (or "unstamped"). */
  model_version: string;
  /** UTC ISO-seconds summarise time. */
  summarized_at: string;
  /** The five source report filenames, in order. */
  source_reports: string[];
  /** Per-map, four-way head-to-head metrics. */
  per_map: {
    n_eval: number;
    model: ScoreMetricBlock;
    baseline: ScoreMetricBlock;
  };
  /** Series (Bo3) two-stage vs flat-baseline metrics. */
  series: {
    n_eval: number;
    two_stage: ScoreMetricBlock;
    flat_baseline: ScoreMetricBlock;
    n_samples: number;
    seed: number;
    match_accuracy_se: number;
  };
  /**
   * Optional model-form design name the summary describes (e.g.
   * "m48_sep_wide"); absent for the v1 shape.
   */
  map_model_form?: string;
  /** Veto step predictors vs their frequency baselines. */
  veto: {
    ban: { n_steps: number; model: VetoMetricBlock; baseline: VetoMetricBlock };
    pick: {
      n_steps: number;
      model: VetoMetricBlock;
      baseline: VetoMetricBlock;
    };
  };
}

/**
 * Returns whether a value is a plain object (not null and not an array).
 *
 * @param value - The value to test.
 * @returns True when `value` is a non-null, non-array object.
 * @throws Nothing.
 */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Returns `value` when it is a string, else throws naming the path.
 *
 * @param value - The value to check.
 * @param path - The diagnostic path.
 * @returns The string value.
 * @throws Error - When `value` is not a string.
 */
function checkString(value: unknown, path: string): string {
  if (typeof value !== "string") {
    throw new Error(`${path} must be a string`);
  }
  return value;
}

/**
 * Returns `value` when it is a finite number, else throws naming the path.
 *
 * @param value - The value to check.
 * @param path - The diagnostic path.
 * @returns The finite number.
 * @throws Error - When `value` is not a finite number (NaN/Infinity and
 *   booleans fail because their `typeof` is not "number").
 */
function checkNumber(value: unknown, path: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`${path} must be a finite number`);
  }
  return value;
}

/**
 * Returns `value` when it is an integer, else throws naming the path.
 *
 * @param value - The value to check.
 * @param path - The diagnostic path.
 * @returns The integer.
 * @throws Error - When `value` is not an integer (strings, booleans, NaN
 *   and fractional numbers all fail).
 */
function checkInteger(value: unknown, path: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new Error(`${path} must be an integer`);
  }
  return value;
}

/**
 * Returns `value` when it is a plain object, else throws naming the path.
 *
 * @param value - The value to check.
 * @param path - The diagnostic path.
 * @returns The object.
 * @throws Error - When `value` is not a non-null, non-array object.
 */
function checkRecord(value: unknown, path: string): Record<string, unknown> {
  if (!isRecord(value)) {
    throw new Error(`${path} must be an object`);
  }
  return value;
}

/**
 * Returns `value` when it is an array of strings, else throws.
 *
 * @param value - The value to check.
 * @param path - The diagnostic path.
 * @returns The string array.
 * @throws Error - When `value` is not an array of strings.
 */
function checkStringArray(value: unknown, path: string): string[] {
  if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) {
    throw new Error(`${path} must be an array of strings`);
  }
  return value as string[];
}

/**
 * Checks one score-metric block and returns it typed.
 *
 * @param value - The value to check.
 * @param path - The diagnostic path.
 * @returns The typed block.
 * @throws Error - When the block is malformed.
 */
function checkScoreBlock(value: unknown, path: string): ScoreMetricBlock {
  const record = checkRecord(value, path);
  return {
    mean_rps: checkNumber(record.mean_rps, `${path}.mean_rps`),
    mean_log_loss: checkNumber(record.mean_log_loss, `${path}.mean_log_loss`),
    marginal_binary_accuracy: checkNumber(
      record.marginal_binary_accuracy,
      `${path}.marginal_binary_accuracy`,
    ),
  };
}

/**
 * Checks one veto-metric block and returns it typed.
 *
 * @param value - The value to check.
 * @param path - The diagnostic path.
 * @returns The typed block.
 * @throws Error - When the block is malformed.
 */
function checkVetoBlock(value: unknown, path: string): VetoMetricBlock {
  const record = checkRecord(value, path);
  return {
    mean_cross_entropy: checkNumber(
      record.mean_cross_entropy,
      `${path}.mean_cross_entropy`,
    ),
    top1_accuracy: checkNumber(record.top1_accuracy, `${path}.top1_accuracy`),
    top3_accuracy: checkNumber(record.top3_accuracy, `${path}.top3_accuracy`),
  };
}

/**
 * Checks one veto arm (ban or pick) and returns it typed.
 *
 * @param value - The value to check.
 * @param path - The diagnostic path.
 * @returns The typed arm.
 * @throws Error - When the arm is malformed.
 */
function checkVetoArm(
  value: unknown,
  path: string,
): { n_steps: number; model: VetoMetricBlock; baseline: VetoMetricBlock } {
  const record = checkRecord(value, path);
  return {
    n_steps: checkInteger(record.n_steps, `${path}.n_steps`),
    model: checkVetoBlock(record.model, `${path}.model`),
    baseline: checkVetoBlock(record.baseline, `${path}.baseline`),
  };
}

/**
 * Narrows the open `metrics` object into `MetricsSummaryV1`.
 *
 * `{}` (no own keys) is the empty state and returns `null`. Any other
 * value must match the full v1 shape; the first mismatch throws an
 * `Error` naming the dotted path (so a Python/TypeScript contract drift
 * fails `next build`, never renders silently). The optional
 * `map_model_form` key is included when present and omitted otherwise.
 *
 * @param metrics - `artifact.metrics`, the open schema object.
 * @returns The typed summary, or `null` for the `{}` empty state.
 * @throws Error - When `metrics` is non-empty but malformed (a missing
 *   key, `schema_version !== 1`, a non-finite/boolean number, a
 *   non-integer count, or a non-string `map_model_form`).
 */
export function readMetricsSummary(
  metrics: MetricsSummary,
): MetricsSummaryV1 | null {
  if (Object.keys(metrics).length === 0) {
    return null;
  }

  const schemaVersion = checkNumber(metrics.schema_version, "metrics.schema_version");
  if (schemaVersion !== 1) {
    throw new Error(`metrics.schema_version must be 1, got ${schemaVersion}`);
  }

  const perMap = checkRecord(metrics.per_map, "metrics.per_map");
  const series = checkRecord(metrics.series, "metrics.series");
  const veto = checkRecord(metrics.veto, "metrics.veto");

  const summary: MetricsSummaryV1 = {
    schema_version: 1,
    dataset_version: checkString(metrics.dataset_version, "metrics.dataset_version"),
    model_version: checkString(metrics.model_version, "metrics.model_version"),
    summarized_at: checkString(metrics.summarized_at, "metrics.summarized_at"),
    source_reports: checkStringArray(
      metrics.source_reports,
      "metrics.source_reports",
    ),
    per_map: {
      n_eval: checkInteger(perMap.n_eval, "metrics.per_map.n_eval"),
      model: checkScoreBlock(perMap.model, "metrics.per_map.model"),
      baseline: checkScoreBlock(perMap.baseline, "metrics.per_map.baseline"),
    },
    series: {
      n_eval: checkInteger(series.n_eval, "metrics.series.n_eval"),
      two_stage: checkScoreBlock(series.two_stage, "metrics.series.two_stage"),
      flat_baseline: checkScoreBlock(
        series.flat_baseline,
        "metrics.series.flat_baseline",
      ),
      n_samples: checkInteger(series.n_samples, "metrics.series.n_samples"),
      seed: checkInteger(series.seed, "metrics.series.seed"),
      match_accuracy_se: checkNumber(
        series.match_accuracy_se,
        "metrics.series.match_accuracy_se",
      ),
    },
    veto: {
      ban: checkVetoArm(veto.ban, "metrics.veto.ban"),
      pick: checkVetoArm(veto.pick, "metrics.veto.pick"),
    },
  };
  if (metrics.map_model_form !== undefined) {
    summary.map_model_form = checkString(
      metrics.map_model_form,
      "metrics.map_model_form",
    );
  }
  return summary;
}
