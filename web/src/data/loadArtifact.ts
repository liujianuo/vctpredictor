import { readFileSync } from "node:fs";
import path from "node:path";

import Ajv, { type ErrorObject, type ValidateFunction } from "ajv";

/**
 * Data-access module for the presentation frontend (roadmap P8, P28).
 *
 * This is the ONE module through which all artifact data flows — pages must
 * not read the bundled JSON file or call `fetch` directly; they import the
 * single exported entry point `getArtifact()`.
 *
 * ## Source selection (decision Q3)
 *
 * `PRESENTATION_DATA_SOURCE` selects the branch:
 * - `"bundled"` (default, also used when the variable is unset): read and
 *   validate the committed placeholder artifact at
 *   `src/data/placeholder-artifact.json` (relative to `process.cwd()`,
 *   which must be the `web/` directory when running `next dev` /
 *   `next build` / `npm test`). When `PRESENTATION_ARTIFACT_PATH` is set
 *   and non-empty, it overrides that default: the value is resolved
 *   against `process.cwd()` and read in its place, so a build can target
 *   another committed corpus fixture (e.g.
 *   `../tests/fixtures/presentation/edge_off_season.json`) without
 *   overwriting the tracked default.
 * - `"http"`: `fetch` the endpoint named by `PRESENTATION_DATA_URL` and
 *   validate the response body.
 *
 * Any other value of `PRESENTATION_DATA_SOURCE` throws `ArtifactSourceError`
 * rather than silently falling back to the default.
 *
 * Both branches funnel through ONE shared ajv validator instance that
 * compiles `presentation/contract.schema.json` — read in place from its
 * canonical location (repo root, outside `web/`) via a relative filesystem
 * path resolved against `process.cwd()` (decision Q2: no copy of the schema
 * anywhere under `web/`). There is exactly one validation call site
 * (`validateArtifact`), not one per branch.
 *
 * ## Bundled-artifact status
 *
 * `src/data/placeholder-artifact.json` is a deliberate, committed,
 * byte-identical copy of the P7b fixture
 * `tests/fixtures/presentation/dev_artifact.json`. It is a PLACEHOLDER,
 * not a second source of truth, and it lives OUTSIDE `public/` so no
 * deploy serves fabricated predictions at `/data/predictions.json`.
 *
 * The real export lands at `data/v1/predictions.json` (repo root) via
 * P23's scheduled workflow. The `build:live` and `dev:live` npm scripts
 * point `PRESENTATION_ARTIFACT_PATH` at `../data/v1/predictions.json`, so
 * the production build and the local story read exactly what the deploy
 * reads; plain `build`/`dev` keep this placeholder for frontend work that
 * needs no export. A manual `PRESENTATION_ARTIFACT_PATH` override still
 * wins, so a build can target another committed corpus fixture (e.g.
 * `../tests/fixtures/presentation/edge_off_season.json`).
 *
 * ## Build-time validation semantics (bundled branch)
 *
 * Under `output: 'export'` there is no server: validation happens during
 * `next build`'s static generation, because the consuming page calls
 * `getArtifact()` from its top-level Server Component render and does NOT
 * catch the thrown error. An uncaught throw during static generation fails
 * `next build` with a non-zero exit and prints the error, which carries the
 * artifact path (or URL) plus the ajv error details. A missing or
 * schema-invalid artifact therefore fails the build loudly — never a page
 * rendered from partial data.
 *
 * ## Runtime failure semantics (http branch, P28)
 *
 * A fetch or validation failure rejects the whole `getArtifact()` promise —
 * callers render the whole-artifact error state, never a partial page. The
 * same is true per fixture: a fixture that fails validation fails the whole
 * artifact (the schema is the only thing standing between the UI and a
 * probability vector of the wrong length). No screen exists yet to
 * demonstrate this (P16 tests the rendering); this module only fixes and
 * documents the failure contract.
 *
 * ## Static-export constraints
 *
 * The "http" mode is a client-side runtime `fetch` against an EXTERNAL URL
 * (`PRESENTATION_DATA_URL`) — there is no same-origin API route to call,
 * because a static export has no server (decision Q5). P28 must not assume
 * a same-origin Next.js route handler is available. Env vars are read at
 * call time via `process.env`; during static generation (Server Component
 * render at `next build`) this works natively. If P28 later needs to select
 * the source from a BROWSER bundle at runtime, the variables must be
 * inlined with the `NEXT_PUBLIC_` prefix (or read from a build-time
 * context); plain `process.env` references are undefined in the browser.
 *
 * ## TypeScript types (decision Q1)
 *
 * TS types are a small set of hand-written interfaces (below), NOT
 * `json-schema-to-ts` `FromSchema` inference over the schema value.
 * json-schema-to-ts was attempted first (plan Q1 option a): it cannot
 * resolve this schema's pervasive internal `$ref`s to
 * `#/definitions/...` (its `references` option only matches `$id`-keyed
 * refs) and it ignores the `if`/`then`/`allOf` conditionals entirely, so
 * `FromSchema` degrades every referenced property to `unknown`. Per the
 * plan's documented fallback, the hand-written interfaces below cover only
 * what ajv's runtime validation already enforces exactly; ajv is the actual
 * gate and the TS types are an honest SUPERTYPE of what ajv accepts (e.g.
 * enum-valued string fields are typed `string`, length-constrained arrays
 * are typed `number[]`, not fixed tuples). The drift guard in
 * `type-drift-guard.ts` proves the committed bundled artifact still
 * type-checks against `Artifact`, so a schema field rename that is
 * forgotten here fails `tsc --noEmit` instead of surfacing only as a
 * runtime ajv error.
 */

/** Schema knobs that produced the artifact (self-describing artifact rule). */
export interface Knobs {
  /** Number of M31 samples drawn for the spread estimate. */
  n_samples: number;
  /** Random seed of the export run. */
  seed: number;
  /** Confidence level for the epistemic intervals (e.g. 0.9). */
  ci_level: number;
  /** How many ranked vetoes the top-N listing shows. */
  top_n: number;
}

/** Per-theme wire colours for one team (contract v5, P39b). */
export interface TeamColor {
  /** Light-theme colour variant: lowercase #rrggbb, >= 3:1 contrast. */
  light: string;
  /** Dark-theme colour variant: lowercase #rrggbb, >= 3:1 contrast. */
  dark: string;
}

/**
 * One side of a fixture: stable team id, derived display name, and
 * non-text presentation identity (contract v5).
 */
export interface Team {
  /** Stable team id (string per the wire schema). */
  id: string;
  /** Derived display name. */
  name: string;
  /** Short team tag (e.g. "SEN"), or null when unknown. */
  tag: string | null;
  /** Site path of the self-hosted 64x64 thumbnail under `/logos/`, or null. */
  logo: string | null;
  /**
   * Theme-clamped colour pair. A non-text channel only (swatch/bar/marker),
   * never text; when null, render the neutral token rather than computing
   * a colour in the frontend.
   */
  color: TeamColor | null;
}

/** One step of a veto sequence. Nullable only on the decider step. */
export interface VetoAction {
  /** 0-based position in the veto sequence. */
  step_index: number;
  /**
   * Acting team's stable id. null ONLY on the decider step (the last
   * remaining map is forced, so no team acts); ajv rejects null on a
   * ban/pick step.
   */
  team: string | null;
  /** Acting team's display name; null ONLY on the decider step. */
  team_name: string | null;
  /** "ban" | "pick" | "decider" (typed as string: see Q1 supertype note). */
  action: string;
  /** The chosen map's normalized name. */
  map_name: string;
}

/** One played map's prediction (length-4 vectors; null = not computed). */
export interface PerMap {
  /** Normalized map name. */
  map_name: string;
  /** Four map-outcome probabilities in OUTCOME_LABELS order. */
  probabilities: number[];
  /** Lower band endpoints; null when no bootstrap replicates. */
  interval_low: number[] | null;
  /** Upper band endpoints; null alongside interval_low. */
  interval_high: number[] | null;
  /** min(games_a, games_b) as-of, map-specific game count. */
  n_games_backing: number;
  /** probabilities[0] + probabilities[1]. */
  p_a_wins_map: number;
  /** probabilities[1] + probabilities[2]. */
  p_overtime: number;
}

/** Structural (M37) spread summary across the sampled veto sequences. */
export interface VetoSensitivity {
  /** Lower band endpoints across vetoes. */
  unweighted_band_low: number[];
  /** Upper band endpoints across vetoes. */
  unweighted_band_high: number[];
  /** Per-veto band widths. */
  band_widths: number[];
  /** Mean of band_widths (the scalar headline). */
  mean_band_width: number;
  /** Probability-weighted mean spread. */
  weighted_mean: number[];
  /** Probability-weighted variance of the spread. */
  weighted_variance: number[];
}

/** The top level of predict()'s PredictionResult after §4.5 reshaping. */
export interface OverallResult {
  /** The best_of+1 scoreline probabilities in outcome_order order. */
  series_probabilities: number[];
  /** Derived: sum where a_wins > b_wins. */
  p_a_wins_series: number;
  /** Spread summary across sampled vetoes. */
  veto_sensitivity: VetoSensitivity;
  /** The greedy veto's played maps, in play order. */
  per_map: PerMap[];
  /** The 7-step greedy veto (not displayed by default, §2). */
  greedy_veto: VetoAction[];
  /** 1-based rank among top_vetos, or null when not displayed (top-N). */
  greedy_rank: number | null;
}

/** One entry of the top-N exact veto listing. */
export interface RankedVeto {
  /** 1-based position in the top-N listing. */
  rank: number;
  /** Exact joint probability of this enumerated sequence. */
  veto_probability: number;
  /** The 7 veto steps in step order. */
  actions: VetoAction[];
  /** This veto's played maps, in play order. */
  per_map: PerMap[];
  /** Exact M30 recursion scoreline distribution (best_of+1 entries). */
  series_probabilities: number[];
  /** Derived: sum where a_wins > b_wins. */
  p_a_wins_series: number;
  /** Opposite side of 0.5 from the overall p_a_wins_series. */
  favorite_flips: boolean;
}

/** One map's veto-leverage attribution (§5.4), ranked by |swing| × p_played. */
export interface MapLeverage {
  /** Normalized map name. */
  map_name: string;
  /** Probability the map is played under this veto. */
  p_played: number;
  /** P(A wins | map played). */
  p_a_given_played: number;
  /** P(A wins | map not played). */
  p_a_given_not: number;
  /** p_a_given_played - p_a_given_not. */
  swing: number;
  /** Whether the two conditional probabilities sit on opposite sides of 0.5. */
  flips_favorite: boolean;
  /** How many top-N entries played this map. */
  n_vetos_backing: number;
}

/** Event status computed in Python relative to generated_at (contract v6). */
export type EventStatus = "current" | "upcoming" | "completed";

/** Event kind vocabulary (contract v6). */
export type EventKind = "regional" | "masters" | "champions" | "other";

/** Event region vocabulary (contract v6). */
export type EventRegion =
  | "emea"
  | "americas"
  | "pacific"
  | "china"
  | "international";

/** Home-window selection mode computed in Python (contract v6). */
export type HomeMode = "window" | "next" | "empty";

/**
 * One event listed in the artifact (contract v6).
 *
 * Only events with at least one fixture or result are listed, ordered
 * current, then upcoming, then completed. `status` is computed in Python
 * relative to `generated_at` (IMMINENT_DAYS = 7); the frontend never
 * computes dates or statuses.
 */
export interface EventSummary {
  /** Stable event key: str(event_id) when resolved, else n-<slug>-<sha8>. */
  key: string;
  /** Resolved VLR event id, or null when the event name is unresolved. */
  event_id: number | null;
  /** Catalog name for resolved events, else the normalised record name. */
  name: string;
  /** Event kind (catalog or inferred from the name), or null. */
  kind: EventKind | null;
  /** Event region (catalog only; never inferred), or null. */
  region: EventRegion | null;
  /** Event season, or null. */
  season: number | null;
  /** "current" | "upcoming" | "completed", computed in Python. */
  status: EventStatus;
  /** Original scheduled_at of the earliest match, or null. */
  first_match_at: string | null;
  /** Original scheduled_at of the latest known match, or null. */
  last_match_at: string | null;
  /** Number of fixture records for this event. */
  n_fixtures: number;
  /** Number of completed result records for this event. */
  n_results: number;
}

/**
 * Which fixtures the Home page lists (contract v6).
 *
 * `window_days` (7), `window_start`, `window_end`, `mode` and `match_ids`
 * are all computed in Python; the frontend lists `match_ids` in order and
 * never computes a window or falls back on its own.
 */
export interface HomeWindow {
  /** Length of the strict home window in days (HOME_WINDOW_DAYS = 7). */
  window_days: number;
  /** Start of the strict window (the artifact's generated_at). */
  window_start: string;
  /** End of the strict window (generated_at + window_days). */
  window_end: string;
  /** "window" | "next" | "empty", computed in Python. */
  mode: HomeMode;
  /** Fixture match ids to list on Home, in display order. */
  match_ids: string[];
}

/** Data-backing level vocabulary computed in Python (contract v7). */
export type DataBackingLevel = "solid" | "limited" | "no_history";

/** Veto-impact level vocabulary computed in Python (contract v7). */
export type VetoImpactLevel = "low" | "moderate" | "high";

/**
 * One team's prior-completion counts and cold-start flag (contract v7).
 * Computed in Python as of the record's cutoff; the frontend never
 * recomputes it.
 */
export interface DataBackingSide {
  /** Completed matches strictly before the record's cutoff. */
  matches: number;
  /** Finished maps strictly before the record's cutoff. */
  maps: number;
  /** True iff maps is zero (cold-start means zero completed maps). */
  cold_start: boolean;
}

/**
 * Display-only data-backing level and inputs (contract v7).
 *
 * Computed in Python from the dataset tables as of the record's cutoff.
 * The level is `solid` / `limited` / `no_history`; the frontend maps the
 * level to copy and never thresholds counts itself.
 */
export interface DataBacking {
  /** Level computed in Python from the weaker side's map count. */
  level: DataBackingLevel;
  /** Team A's counts and cold-start flag. */
  team_a: DataBackingSide;
  /** Team B's counts and cold-start flag. */
  team_b: DataBackingSide;
  /** True iff either team is a cold start. */
  cold_start: boolean;
}

/**
 * Thresholds both display levels use (contract v7), shipped by the
 * artifact so it describes itself. The frontend never thresholds: these
 * are provided for descriptive copy only.
 */
export interface DisplayLevels {
  /** Data-backing thresholds. */
  data_backing: {
    /** Exclusive upper bound for the limited level (integer >= 1). */
    limited_below_maps: number;
  };
  /** Veto-impact thresholds. */
  veto_impact: {
    /** Inclusive lower bound for moderate. */
    moderate_from: number;
    /** Inclusive lower bound for high. */
    high_from: number;
  };
}

/** One upcoming fixture's self-contained prediction record (§6). */
export interface Fixture {
  /** Stable match id. */
  match_id: string;
  /** Event display name. */
  event: string;
  /** Resolved VLR event id, or null when unresolved. */
  event_id: number | null;
  /** Stable event key (resolved id string or n- fallback key). */
  event_key: string;
  /** Whether the fixture is inside the strict 7-day home window. */
  in_home_window: boolean;
  /** ISO-8601 scheduled start. */
  scheduled_at: string;
  /** "Bo1" | "Bo3" | "Bo5" (typed as string: see Q1 supertype note). */
  best_of: string;
  /** 1 | 3 | 5 (typed as number: see Q1 supertype note). */
  best_of_int: number;
  /** Derived — Bo5 is structurally supported but empirically unvalidated. */
  bo5_unvalidated: boolean;
  /** Team A (display position, not a join key). */
  team_a: Team;
  /** Team B (display position, not a join key). */
  team_b: Team;
  /** The best_of+1 terminal (a_wins, b_wins) scorelines in canonical order. */
  outcome_order: number[][];
  /** Derived display labels, parallel to outcome_order. */
  scoreline_labels: string[];
  /** Record discriminator; always "upcoming" for records in fixtures. */
  status: string;
  /** Overall series result (probability + veto/sensitivity shape). */
  overall: OverallResult;
  /** The top-N exact veto listing. */
  top_vetos: RankedVeto[];
  /** Derived: sum of veto_probability over the top-N listing. */
  coverage_mass: number;
  /** Per-map leverage attribution. */
  map_leverage: MapLeverage[];
  /** Deterministic template narrative (§10), filled by the P20 generator; never null. */
  narrative: string;
  /** Display-only data-backing level and counts, or null when not computed (v7). */
  data_backing: DataBacking | null;
  /**
   * Display-only veto-impact level computed in Python from
   * `overall.veto_sensitivity.mean_band_width` (v7).
   */
  veto_impact: VetoImpactLevel;
}

/**
 * Headline evaluation numbers for the methodology page, filled by the
 * P21a generator (presentation/metrics.py) from metrics_summary.json.
 * Loosely typed at P1 (decision D): the schema declares no properties
 * and permits additionalProperties, so any JSON object validates; P21b
 * narrows this type.
 */
export type MetricsSummary = Record<string, unknown>;

/** One step of an actual veto sequence (P33); nullable fields may be null on any step. */
export interface ResultVetoAction {
  /** 0-based position in the veto sequence. */
  step_index: number;
  /** "ban" | "pick" | "decider" (typed as string: Q1 supertype rule). */
  action: string;
  /** The map acted on. */
  map_name: string;
  /** Resolved acting team id, or null for a decider/unresolved tag. */
  team: string | null;
  /** Resolved acting team display name, or null alongside team. */
  team_name: string | null;
  /** Raw vlr.gg abbreviation (e.g. "FNC"), or null for a decider. */
  team_tag: string | null;
}

/** One played map of an actual result, oriented to team_a/team_b (P33). */
export interface ResultMap {
  /** The map's series index. */
  map_index: number;
  /** The map's name. */
  map_name: string;
  /** Rounds won by side A (the fixture's team_a). */
  a_score: number;
  /** Rounds won by side B (the fixture's team_b). */
  b_score: number;
  /** "a" | "b" (typed as string: Q1 supertype rule). */
  winner: string;
  /** Whether min(a_score, b_score) >= 12. */
  overtime: boolean;
  /** Four-way outcome label oriented to A. */
  outcome_label: string;
  /** 0-based index of outcome_label in OUTCOME_LABELS. */
  outcome_index: number;
}

/** Actual result of a completed match, oriented to A/B (P33). */
export interface ResultBlock {
  /** [A maps won, B maps won]. */
  series_score: number[];
  /** "a" | "b" | null (typed as string | null: Q1 supertype rule). */
  winner: string | null;
  /** Actual veto steps in order, or null when absent/malformed. */
  veto: ResultVetoAction[] | null;
  /** Played map rows ordered by map_index. */
  maps: ResultMap[];
  /** True iff the map wins counted from maps equal series_score. */
  maps_complete: boolean;
}

/** The frozen pre-match forecast block (P33). */
export interface Forecast {
  /** "live" | "retrospective" (typed as string: Q1 supertype rule). */
  forecast_kind: string;
  /** The forecast's as-of instant. */
  cutoff: string;
  /** When the entry was appended to the forecast log. */
  logged_at: string;
  /** Model version of this forecast's own log entry. */
  model_version: string;
  /** Dataset version of this forecast's own log entry. */
  dataset_version: string;
  /** Copied from the frozen fixture. */
  bo5_unvalidated: boolean;
  /** Copied from the frozen fixture. */
  overall: OverallResult;
  /** Copied from the frozen fixture. */
  top_vetos: RankedVeto[];
  /** Copied from the frozen fixture. */
  coverage_mass: number;
  /** Copied from the frozen fixture. */
  map_leverage: MapLeverage[];
  /** Copied from the frozen fixture. */
  narrative: string;
  /** Display-only data-backing level and counts at cutoff, or null (v7). */
  data_backing: DataBacking | null;
  /**
   * Display-only veto-impact level computed in Python from
   * `overall.veto_sensitivity.mean_band_width` (v7).
   */
  veto_impact: VetoImpactLevel;
}

/** One map's forecast-vs-actual comparison (P33). */
export interface MapComparison {
  /** The map's series index. */
  map_index: number;
  /** The map's name. */
  map_name: string;
  /** "greedy" | "top_veto" | null (typed as string | null: Q1). */
  forecast_source: string | null;
  /** Forecast probability of the actual outcome label, or null. */
  p_actual_outcome: number | null;
  /** Forecast probability the actual map winner won, or null. */
  p_actual_map_winner: number | null;
  /** Whether the forecast favourite won the map, or null. */
  map_winner_correct: boolean | null;
  /** The four OUTCOME_LABELS-order probabilities the comparison used, or null when no lookup hit (v3). */
  probabilities: number[] | null;
  /** That entry's p_a_wins_map, or null when no lookup hit (v3). */
  p_a_wins_map: number | null;
  /** That entry's n_games_backing, or null when no lookup hit (v3). */
  n_games_backing: number | null;
}

/** Python-computed comparison of a frozen forecast against a result (P33). */
export interface Comparison {
  /** "top_veto" | "greedy" | null (typed as string | null: Q1). */
  veto_reference: string | null;
  /**
   * The reference predicted veto with each reversed stage's two steps
   * swapped to line up with the team that actually acted; list position
   * is the row (v4).
   */
  veto_aligned_actions: VetoAction[] | null;
  /**
   * Parallel to veto_aligned_actions: true where the row was reordered
   * within its stage (v4).
   */
  veto_step_swapped: boolean[] | null;
  /**
   * Per-actual-step match flags against veto_aligned_actions, or null
   * when the veto is null.
   */
  veto_step_matches: boolean[] | null;
  /** Count of true entries in veto_step_matches, or null. */
  veto_steps_matched: number | null;
  /** 1-based rank of the first matching top_vetos entry, or null. */
  actual_veto_rank: number | null;
  /** "a" | "b" | null (typed as string | null: Q1). */
  predicted_winner: string | null;
  /** Forecast probability of the actual series winner, or null. */
  p_actual_winner: number | null;
  /** Whether predicted_winner equals the actual winner, or null. */
  correct_winner: boolean | null;
  /** The outcome_order entry with the largest series probability. */
  predicted_series_score: number[];
  /** Index of predicted_series_score in outcome_order (v3). */
  predicted_score_index: number;
  /** Index of the actual series score in outcome_order, or null. */
  actual_score_index: number | null;
  /** series_probabilities[actual_score_index], or null. */
  p_actual_series_score: number | null;
  /** Whether predicted_series_score equals the actual score, or null. */
  series_score_correct: boolean | null;
  /** Per-map comparison rows, parallel to result.maps. */
  maps: MapComparison[];
  /** Number of map comparisons with non-null map_winner_correct. */
  n_maps_compared: number;
  /** How many of those are true. */
  n_map_winners_correct: number;
}

/** One completed match in the results scope (P33). */
export interface CompletedFixture {
  /** Stable match id. */
  match_id: string;
  /** Event display name. */
  event: string;
  /** Resolved VLR event id, or null when unresolved. */
  event_id: number | null;
  /** Stable event key (resolved id string or n- fallback key). */
  event_key: string;
  /** Actual match date, ISO-8601. */
  scheduled_at: string;
  /** "Bo1" | "Bo3" | "Bo5" (typed as string: Q1 supertype rule). */
  best_of: string;
  /** 1 | 3 | 5 (typed as number: Q1 supertype rule). */
  best_of_int: number;
  /** Team A (orientation used for every oriented field). */
  team_a: Team;
  /** Team B. */
  team_b: Team;
  /** The best_of+1 terminal (a_wins, b_wins) scorelines in canonical order. */
  outcome_order: number[][];
  /** Derived display labels, parallel to outcome_order. */
  scoreline_labels: string[];
  /** Record discriminator; always "completed". */
  status: string;
  /** Actual result of the match. */
  result: ResultBlock;
  /** Frozen pre-match forecast, or null when none is usable. */
  forecast: Forecast | null;
  /** Why forecast is null, or null when a forecast is present. */
  no_forecast_reason: string | null;
  /** Forecast-vs-actual comparison, or null when forecast is null. */
  comparison: Comparison | null;
}


/** Top-level artifact written atomically by the export driver (§5.3). */
export interface Artifact {
  /** Wire contract version (7 for this schema). */
  contract_version: number;
  /** ISO-8601 export run time (== as_of_date). */
  generated_at: string;
  /** git SHA of the training run. */
  model_version: string;
  /** Dataset version, e.g. "v1". */
  dataset_version: string;
  /** The prediction knobs that produced this artifact. */
  knobs: Knobs;
  /** Derived — whether D10's auto-load found bootstrap replicates. */
  intervals_present: boolean;
  /** Upcoming fixtures with self-contained prediction records. */
  fixtures: Fixture[];
  /** Completed matches in the results scope, newest first (P33). */
  results: CompletedFixture[];
  /** Headline evaluation numbers (open object per decision D). */
  metrics: MetricsSummary;
  /** Events with at least one fixture or result, in display order. */
  events: EventSummary[];
  /** Which fixtures the Home page lists (computed in Python). */
  home: HomeWindow;
  /** Thresholds both display levels use (contract v7). */
  display_levels: DisplayLevels;
}

/**
 * Raised when the artifact payload fails ajv validation against
 * `presentation/contract.schema.json`. The message includes the source
 * (filesystem path or URL) and the first few ajv error details, so an
 * uncaught throw during `next build` static generation surfaces both.
 */
export class ArtifactValidationError extends Error {
  /**
   * @param message - Human-readable description including source + ajv errors.
   * @param options - Standard ErrorOptions; `cause` carries the original
   *   ajv error objects or upstream exception when one exists.
   */
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "ArtifactValidationError";
  }
}

/**
 * Raised for configuration problems: an unknown `PRESENTATION_DATA_SOURCE`
 * value, or `http` mode with no `PRESENTATION_DATA_URL` set.
 */
export class ArtifactSourceError extends Error {
  /**
   * @param message - Human-readable description of the misconfiguration.
   */
  constructor(message: string) {
    super(message);
    this.name = "ArtifactSourceError";
  }
}

/**
 * Raised when the artifact cannot be obtained from its source at all —
 * bundled file missing/unreadable/not-valid-JSON, or HTTP fetch failure /
 * non-JSON response body. The message includes the source (path or URL).
 */
export class ArtifactLoadError extends Error {
  /**
   * @param message - Human-readable description including the source.
   * @param options - Standard ErrorOptions; `cause` carries the underlying
   *   error (e.g. the Node fs error or the fetch error).
   */
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "ArtifactLoadError";
  }
}

/** Valid values for PRESENTATION_DATA_SOURCE. */
type DataSource = "bundled" | "http";

/** Relative path (from `web/` cwd) of the committed placeholder artifact. */
const BUNDLED_ARTIFACT_RELATIVE_PATH = path.join(
  "src",
  "data",
  "placeholder-artifact.json",
);

/** Relative path (from `web/` cwd) of the canonical wire schema. */
const SCHEMA_RELATIVE_PATH = path.join("..", "presentation", "contract.schema.json");

/** How many ajv error details to include in a validation-error message. */
const MAX_REPORTED_AJV_ERRORS = 5;

/** Singleton ajv validate function, compiled lazily on first use. */
let sharedValidator: ValidateFunction<unknown> | undefined;

/**
 * Returns the shared ajv validator instance, compiling the canonical
 * `presentation/contract.schema.json` (read in place from the repo root,
 * resolved relative to `process.cwd()`) on first use.
 *
 * @returns An ajv `ValidateFunction` for the wire contract schema.
 * @throws Error — propagated from reading the schema file (e.g. an ENOENT
 *   whose message includes the resolved schema path, if the file is not
 *   reachable from the current working directory) or from ajv's schema
 *   compilation (e.g. if a schema edit breaks draft-07 compliance or
 *   `$ref` resolution). This is intentionally NOT caught: a schema that
 *   cannot even compile must fail any consumer loudly.
 */
function getValidator(): ValidateFunction<unknown> {
  if (sharedValidator === undefined) {
    const schemaPath = path.join(process.cwd(), SCHEMA_RELATIVE_PATH);
    // JSON.parse is safe on our own committed schema; ajv needs the object.
    const schemaObject = JSON.parse(readFileSync(schemaPath, "utf8"));
    // strictTypes: false silences ajv strict-mode warnings about the
    // canonical schema's if/then subschemas omitting sibling `type`
    // keywords (spec-legal; the schema is shared with P1 and not editable
    // here). Only definition-style warnings are suppressed — data
    // validation and other strict checks are unaffected.
    const ajv = new Ajv({ allErrors: true, strictTypes: false });
    sharedValidator = ajv.compile(schemaObject);
  }
  return sharedValidator;
}

/**
 * Reads and returns the value of `PRESENTATION_DATA_SOURCE`, normalised to
 * the supported `DataSource` union. The default is "bundled" when the
 * variable is unset or empty.
 *
 * @returns "bundled" or "http" per the environment variable.
 * @throws ArtifactSourceError — when the variable holds any value other
 *   than "bundled" or "http" (deliberate: an unknown value must not
 *   silently change which artifact the app reads).
 */
function resolveDataSource(): DataSource {
  const raw = process.env.PRESENTATION_DATA_SOURCE;
  if (raw === undefined || raw === "" || raw === "bundled") {
    return "bundled";
  }
  if (raw === "http") {
    return "http";
  }
  throw new ArtifactSourceError(
    `PRESENTATION_DATA_SOURCE must be "bundled" or "http", got "${raw}"`,
  );
}

/**
 * Formats ajv's error array into a compact, readable list for error
 * messages (instancePath, keyword message, and relevant params).
 *
 * @param errors - ajv error objects (may be null/undefined/empty).
 * @returns A newline-joined summary, or "no details" when the list is
 *   empty.
 */
function formatAjvErrors(
  errors: ErrorObject[] | null | undefined,
): string {
  if (errors === null || errors === undefined || errors.length === 0) {
    return "no details";
  }
  const shown = errors.slice(0, MAX_REPORTED_AJV_ERRORS);
  const lines = shown.map(
    (e) => `  - ${e.instancePath || "<root>"}: ${e.message ?? "invalid"}`,
  );
  const omitted = errors.length - shown.length;
  if (omitted > 0) {
    lines.push(`  - … and ${omitted} more error(s)`);
  }
  return lines.join("\n");
}

/**
 * Validates an unknown payload against the shared ajv validator. This is
 * the module's single validation call site — both source branches pass
 * their payloads through here.
 *
 * @param data - The parsed payload to validate (unknown until proven).
 * @param sourceLabel - Human-readable source of the payload (filesystem
 *   path or URL), embedded in the thrown error for build-time surfacing.
 * @returns The payload typed as Artifact once ajv has accepted it.
 * @throws ArtifactValidationError — when the payload fails the schema;
 *   the message includes `sourceLabel` and the formatted ajv errors.
 * @throws Error — propagated from `getValidator()` when the schema itself
 *   cannot be read or compiled.
 */
function validateArtifact(data: unknown, sourceLabel: string): Artifact {
  const validate = getValidator();
  if (!validate(data)) {
    throw new ArtifactValidationError(
      `Presentation artifact from ${sourceLabel} failed schema validation:\n${formatAjvErrors(validate.errors)}`,
      { cause: validate.errors },
    );
  }
  return data as Artifact;
}

/**
 * Resolves the filesystem path of the bundled artifact for the "bundled"
 * source branch.
 *
 * When `PRESENTATION_ARTIFACT_PATH` is set and non-empty, it overrides the
 * committed default (`src/data/placeholder-artifact.json`): the value is
 * resolved against `process.cwd()` (the `web/` directory when running
 * `next dev` / `next build` / `npm test`) and read in place of the
 * default, so a build can target another committed corpus fixture (e.g.
 * `../tests/fixtures/presentation/edge_off_season.json`) without
 * overwriting the tracked default. When unset or empty, the default path
 * is returned unchanged.
 *
 * @returns The absolute filesystem path of the bundled artifact.
 * @throws Nothing.
 */
function resolveBundledArtifactPath(): string {
  const override = process.env.PRESENTATION_ARTIFACT_PATH;
  if (override !== undefined && override !== "") {
    return path.resolve(process.cwd(), override);
  }
  return path.join(process.cwd(), BUNDLED_ARTIFACT_RELATIVE_PATH);
}

/**
 * Loads and validates the bundled artifact from disk (the
 * `PRESENTATION_ARTIFACT_PATH` override when set, otherwise
 * `src/data/placeholder-artifact.json` under `process.cwd()`). This branch runs
 * at build time during `next build` static generation; an uncaught failure
 * here fails the build loudly.
 *
 * @returns The validated artifact.
 * @throws ArtifactLoadError — when the file is missing/unreadable or does
 *   not parse as JSON; the message includes the resolved file path (the
 *   overridden path when `PRESENTATION_ARTIFACT_PATH` is set).
 * @throws ArtifactValidationError — when the parsed payload fails the
 *   schema; propagated from `validateArtifact`.
 * @throws Error — propagated from `validateArtifact` when the schema
 *   cannot be read or compiled.
 */
function loadBundledArtifact(): Artifact {
  const filePath = resolveBundledArtifactPath();
  let raw: string;
  try {
    raw = readFileSync(filePath, "utf8");
  } catch (err) {
    throw new ArtifactLoadError(
      `Failed to read bundled presentation artifact at ${filePath}: ${err instanceof Error ? err.message : String(err)}`,
      { cause: err },
    );
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw) as unknown;
  } catch (err) {
    throw new ArtifactLoadError(
      `Bundled presentation artifact at ${filePath} is not valid JSON: ${err instanceof Error ? err.message : String(err)}`,
      { cause: err },
    );
  }
  return validateArtifact(parsed, filePath);
}

/**
 * Fetches and validates the artifact from the `PRESENTATION_DATA_URL`
 * endpoint. This branch exists for P28's optional API tier; it performs a
 * runtime `fetch` against an external URL (no same-origin route exists
 * under static export).
 *
 * @returns The validated artifact.
 * @throws ArtifactSourceError — when `PRESENTATION_DATA_URL` is unset or
 *   empty in http mode.
 * @throws ArtifactLoadError — when the fetch fails (network error or
 *   non-2xx response) or the response body is not valid JSON; the message
 *   includes the URL.
 * @throws ArtifactValidationError — when the parsed body fails the schema;
 *   propagated from `validateArtifact`.
 * @throws Error — propagated from `validateArtifact` when the schema
 *   cannot be read or compiled.
 */
async function loadHttpArtifact(): Promise<Artifact> {
  const url = process.env.PRESENTATION_DATA_URL;
  if (url === undefined || url === "") {
    throw new ArtifactSourceError(
      "PRESENTATION_DATA_SOURCE=http requires PRESENTATION_DATA_URL to be set",
    );
  }
  let response: Response;
  try {
    response = await fetch(url);
  } catch (err) {
    throw new ArtifactLoadError(
      `Failed to fetch presentation artifact from ${url}: ${err instanceof Error ? err.message : String(err)}`,
      { cause: err },
    );
  }
  if (!response.ok) {
    throw new ArtifactLoadError(
      `Failed to fetch presentation artifact from ${url}: HTTP ${response.status} ${response.statusText}`,
    );
  }
  let parsed: unknown;
  try {
    parsed = (await response.json()) as unknown;
  } catch (err) {
    throw new ArtifactLoadError(
      `Response from ${url} is not valid JSON: ${err instanceof Error ? err.message : String(err)}`,
      { cause: err },
    );
  }
  return validateArtifact(parsed, url);
}

/**
 * THE single exported entry point of the data-access module. Every page
 * that needs artifact data imports this function; no page reads the
 * bundled JSON file or calls `fetch` directly.
 *
 * Branches on `PRESENTATION_DATA_SOURCE` ("bundled" by default, "http"
 * when set) and funnels both branches through the one shared ajv
 * validator that compiles `presentation/contract.schema.json` in place.
 *
 * @returns A promise of the validated artifact.
 * @throws ArtifactSourceError — unknown `PRESENTATION_DATA_SOURCE` value,
 *   or `http` mode without `PRESENTATION_DATA_URL` (rejects).
 * @throws ArtifactLoadError — bundled file missing/unreadable/non-JSON,
 *   or HTTP fetch failure / non-JSON body (rejects).
 * @throws ArtifactValidationError — the payload fails the schema; the
 *   message carries the source (path or URL) plus ajv error details
 *   (rejects). Under `output: 'export'` an uncaught rejection during
 *   static generation fails `next build` loudly with that message.
 * @throws Error — propagated when the schema itself cannot be read or
 *   compiled (rejects).
 */
export async function getArtifact(): Promise<Artifact> {
  const source = resolveDataSource();
  if (source === "http") {
    return loadHttpArtifact();
  }
  return loadBundledArtifact();
}
