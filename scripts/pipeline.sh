#!/usr/bin/env bash
#
# scripts/pipeline.sh — sequence the prediction pipeline end to end.
#
# Four entry points:
#   refresh  the scheduled chain that runs against already-fitted
#            artifacts: discover_events, scrape, reparse_cache,
#            materialize, resolve_identities, labels, scrape_fixtures,
#            export_predictions, append_forecast_log (9 steps). With
#            --all-region --site-version S (P38) it runs the world data
#            head (discover, scoped scrape/reparse, materialize,
#            identities, labels, map-pool drift check) then the live
#            tail (13 steps; 14 with SHADOW_ERA_D00=1, which appends the
#            optional era_d00 shadow forecast after the live tail: site
#            fixtures, team branding, pre-debut identities, cold-start
#            priors, world export to the site dir, forecast log;
#            the fixture scrape also writes the timestamp-free TBD
#            sidecar <output-dir>/<site-version>/tbd_fixtures.json for
#            the event-window gate; team branding, pre-debut
#            identities and cold-start priors are optional steps whose
#            nonzero exit logs a WARNING and lets the chain continue).
#            The pre-debut step
#            runs carry-over-only (--no-split) unless PRE_DEBUT_SPLIT=1
#            (M55 / task 141).
#            refresh --all-region without
#            --site-version is a usage error. `--incremental` (valid
#            only with refresh --all-region) forwards --incremental and
#            --scope to scrape_fixtures for the P42 fixture state reuse,
#            copies tracked_events.json to a temp pre-discovery snapshot
#            and passes --cached-completed-listings <snapshot> to the
#            head scrape so only events already completed before this
#            run reuse their cached listing (a freshly completed event
#            refreshes once, then is cached on later runs).
#   retrain  the explicitly-triggered chain that refits the five
#            export-consumed trainers in a safe order, stamps
#            model_provenance.json last, then runs the refresh tail
#            (16 steps): discover_events, scrape, reparse_cache,
#            materialize, resolve_identities, labels, splits,
#            train_ordinal_logit, train_temperature_scaling,
#            train_conditional_logit_ban, train_conditional_logit_pick,
#            train_bootstrap_replicates, model_provenance,
#            scrape_fixtures, export_predictions, append_forecast_log.
#   daily    the P31 once-a-day chain: the refresh data head, then a
#            training-set check. If new completed matches exist it
#            snapshots the fitted models, retrains, runs the promotion
#            gate (a rejection restores the snapshot, records the
#            rejection, runs the refresh tail and exits 0 as
#            retrained=rejected; --force-promote overrides a
#            metric-only rejection), re-stamps, then runs the refresh
#            tail; otherwise it runs the refresh tail only
#            (retrained=no). With --all-region (P37) daily runs the
#            shadow all-region chain instead: 16 steps ending with the
#            optional train_bootstrap_replicates --only-if-present
#            step after model_provenance, with no
#            refresh tail (8 steps when up to date, 14 on a rejection).
#            With --all-region
#            --site-version S (P38) it appends the six-step live tail
#            (site fixtures, team branding, pre-debut identities,
#            cold-start priors, world export to the site dir, forecast
#            log), totalling 22/14/20 steps on retrain/up-to-date/
#            rejected; SHADOW_ERA_D00=1 appends the shadow train then
#            forecast steps after the live tail, making the totals
#            24/16/22. As in refresh, the
#            pre-debut step runs carry-over-only (--no-split) unless
#            PRE_DEBUT_SPLIT=1.
#   report   the reproducible-results chain (M42), run after `retrain`:
#            refits the two comparison-only trainers, then runs every
#            evaluation/diagnostic driver and summarize_metrics last
#            (19 steps). It never touches the provenance stamp.
#
# By default the refresh/retrain/daily chains use the committed event
# registry: discover_events runs first (no --version/--output-dir),
# scrape passes --tracked-events tracked_events.json --tracked-version
# "$VERSION", and scrape_fixtures passes --tracked-events
# tracked_events.json. --config-events restores the legacy
# config.json event_urls/fixture_event_urls path: no discovery step, no
# registry flags, and the old 8/15/18 step counts.
#
# The script only sequences the existing `python -m drivers.*` CLIs; it
# stops at the first nonzero exit and propagates that code. The drivers
# decide; no driver logic is reimplemented here. There is no retry loop:
# scrape exit 5 (vlr.gg blocked or rate-limited the scrape) stops the
# chain like any other failure, announces that it must not be retried,
# and propagates 5 so CI fails visibly and notifies.
#
# Exit codes: 0 on success, 64 on a usage error, and otherwise the
# failing driver's own exit code.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/pipeline.sh <refresh|retrain|daily|report> \
                        [--version V] [--output-dir D] [--force-promote] \
                        [--all-region [--site-version S]] [--incremental]

Sequence the existing python -m drivers.* CLIs end to end.

  refresh  discovery + data head + fixture scrape + export + forecast
           log (9 steps; 8 with --config-events). With --all-region
           --site-version S: world data head + live tail (13 steps;
           14 with SHADOW_ERA_D00=1, which adds the shadow forecast
           after the live tail); --all-region requires --site-version
           here
  retrain  discovery + data head, splits, the five export-consumed
           trainers, the provenance stamp, then the refresh tail
           (16 steps; 15 with --config-events)
  daily    discovery + data head, training-set check, then (when new
           matches exist) snapshot + retrain + promotion gate + stamp +
           provenance + refresh tail, else refresh tail only. A rejected
           promotion records it, restores the old models and runs the
           refresh tail (retrained=rejected; --force-promote overrides
           a metric-only rejection)
  --all-region     daily or refresh: run the world chain (discover,
                   scoped scrape/reparse, materialize, identities,
                   labels, drift check). daily without --site-version is
                   the P37 shadow chain (16 steps, no refresh tail;
                   8/14 when up to date/rejected). daily with
                   --site-version S appends the live tail (22/14/20
                   steps; 24/16/22 with SHADOW_ERA_D00=1, which adds
                   shadow train then forecast after the live tail).
                   refresh requires --site-version S (13 steps; 14
                   with SHADOW_ERA_D00=1)
  report   re-train the two comparison-only models, run every
           evaluation/diagnostic driver, then summarize_metrics
           (19 steps); run after retrain

Options:
  --version V      dataset version subdirectory (default: v1)
  --site-version S site directory (predictions.json, forecast_log,
                   results_archive); requires --all-region with daily
                   or refresh
  --output-dir D   parent of the version subdirectory (default: data);
                   a relative path resolves against the repo root, not
                   the caller's working directory
  --force-promote  daily only: force a metric-only promotion and ignore
                   the sticky rejection record
  --config-events  refresh/retrain/daily only: use the legacy
                   config.json event_urls/fixture_event_urls path (no
                   discovery step, no registry flags; 8/15/18 steps);
                   mutually exclusive with --all-region
  --incremental    refresh --all-region only: forward --incremental and
                   --scope to scrape_fixtures (reuse fresh fixture
                   state) and pass the pre-discovery tracked_events.json
                   snapshot to the head scrape as
                   --cached-completed-listings <snapshot>
  -h, --help       print this help and exit 0

Environment:
  PRE_DEBUT_SPLIT  0 (the default) runs resolve_pre_debut_identities
                   carry-over-only (--no-split); 1 enables `new`
                   splits. Any other value is a usage error (exit 64)
  SHADOW_ERA_D00   0 (the default) runs no shadow steps; 1 appends
                   the era_d00 shadow forecast after the live tail
                   (refresh --all-region) and shadow train then
                   forecast after the live tail (daily --all-region
                   --site-version). Shadow steps are wrapped in a
                   1200s timeout; any failure is a WARNING and never
                   affects live outputs. Any other value is a usage
                   error (exit 64)

Exit codes:
  0     success
  64    usage error
  2     configuration error: robots.txt fetch failed, an event
        registry/policy file is invalid, or another usage/config check
        failed (see the FAILED line in the run log)
  5     vlr.gg blocked or rate-limited the scrape (403/429 or repeated
        5xx); the chain stops immediately and propagates 5. Do not
        retry in a loop: notify and inspect vlr.gg before a manual run
  other the failing driver's own exit code, propagated verbatim

The interpreter is $PYTHON if set, otherwise python. A nonzero exit
from any driver stops the chain, including scrape/scrape_fixtures exit
3 (robots-disallowed only) and exit 5 (vlr.gg blocked or rate-limited;
never retried), so the export never runs on a stale
upcoming_fixtures.json.
EOF
}

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 64
fi

case "$1" in
  -h|--help)
    usage
    exit 0
    ;;
  refresh|retrain|daily|report)
    SUBCOMMAND="$1"
    shift
    ;;
  *)
    printf 'pipeline: unknown subcommand: %s\n' "$1" >&2
    usage >&2
    exit 64
    ;;
esac

VERSION="v1"
OUTPUT_DIR="data"
FORCE_PROMOTE="no"
CONFIG_EVENTS="no"
ALL_REGION="no"
INCREMENTAL="no"
SITE_VERSION=""
SITE_VERSION_SET="no"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --force-promote)
      FORCE_PROMOTE="yes"
      shift
      ;;
    --config-events)
      CONFIG_EVENTS="yes"
      shift
      ;;
    --all-region)
      ALL_REGION="yes"
      shift
      ;;
    --incremental)
      INCREMENTAL="yes"
      shift
      ;;
    --version)
      if [[ $# -lt 2 ]]; then
        printf 'pipeline: --version requires a value\n' >&2
        usage >&2
        exit 64
      fi
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#--version=}"
      shift
      ;;
    --site-version)
      if [[ $# -lt 2 ]]; then
        printf 'pipeline: --site-version requires a value\n' >&2
        usage >&2
        exit 64
      fi
      SITE_VERSION="$2"
      SITE_VERSION_SET="yes"
      shift 2
      ;;
    --site-version=*)
      SITE_VERSION="${1#--site-version=}"
      SITE_VERSION_SET="yes"
      shift
      ;;
    --output-dir)
      if [[ $# -lt 2 ]]; then
        printf 'pipeline: --output-dir requires a value\n' >&2
        usage >&2
        exit 64
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output-dir=*)
      OUTPUT_DIR="${1#--output-dir=}"
      shift
      ;;
    *)
      printf 'pipeline: unknown flag: %s\n' "$1" >&2
      usage >&2
      exit 64
      ;;
  esac
done

# D10: --version becomes a path component in the stale-stamp removal
# below, so reject empty, dot, dot-dot, a leading dash and anything
# outside the safe set. A leading dash would otherwise be re-parsed as
# a flag by the drivers' argparse, so it must be rejected here before
# any driver runs.
if [[ ! "$VERSION" =~ ^[A-Za-z0-9._][A-Za-z0-9._-]*$ ]] \
    || [[ "$VERSION" == "." || "$VERSION" == ".." ]]; then
  printf 'pipeline: invalid --version: %s\n' "$VERSION" >&2
  usage >&2
  exit 64
fi
if [[ -z "$OUTPUT_DIR" || "$OUTPUT_DIR" == -* ]]; then
  printf 'pipeline: invalid --output-dir: %s\n' "$OUTPUT_DIR" >&2
  usage >&2
  exit 64
fi
if [[ "$SITE_VERSION_SET" == "yes" ]] && { \
    [[ ! "$SITE_VERSION" =~ ^[A-Za-z0-9._][A-Za-z0-9._-]*$ ]] \
    || [[ "$SITE_VERSION" == "." || "$SITE_VERSION" == ".." ]]; }; then
  printf 'pipeline: invalid --site-version: %s\n' "$SITE_VERSION" >&2
  usage >&2
  exit 64
fi
if [[ "$FORCE_PROMOTE" == "yes" && "$SUBCOMMAND" != "daily" ]]; then
  printf 'pipeline: --force-promote is only valid with the daily subcommand\n' >&2
  usage >&2
  exit 64
fi
if [[ "$CONFIG_EVENTS" == "yes" && "$SUBCOMMAND" == "report" ]]; then
  printf 'pipeline: --config-events is only valid with refresh, retrain or daily\n' >&2
  usage >&2
  exit 64
fi
if [[ "$ALL_REGION" == "yes" && "$SUBCOMMAND" != "daily" \
    && "$SUBCOMMAND" != "refresh" ]]; then
  printf 'pipeline: --all-region is only valid with daily or refresh\n' >&2
  usage >&2
  exit 64
fi
if [[ -n "$SITE_VERSION" && "$ALL_REGION" != "yes" ]]; then
  printf 'pipeline: --site-version requires --all-region\n' >&2
  usage >&2
  exit 64
fi
if [[ "$SUBCOMMAND" == "refresh" && "$ALL_REGION" == "yes" \
    && -z "$SITE_VERSION" ]]; then
  printf 'pipeline: refresh --all-region requires --site-version\n' >&2
  usage >&2
  exit 64
fi
if [[ "$ALL_REGION" == "yes" && "$CONFIG_EVENTS" == "yes" ]]; then
  printf 'pipeline: --all-region and --config-events are mutually exclusive\n' >&2
  usage >&2
  exit 64
fi
if [[ "$INCREMENTAL" == "yes" ]] && { \
    [[ "$SUBCOMMAND" != "refresh" ]] || [[ "$ALL_REGION" != "yes" ]]; }; then
  printf 'pipeline: --incremental is only valid with refresh --all-region\n' >&2
  usage >&2
  exit 64
fi
# M55 / task 141: the script default stays carry-over-only for manual
# runs; CI's refresh.yml sets PRE_DEBUT_SPLIT=1 (M55c live). 1 enables
# `new` splits; any other value is a usage error so a typo cannot
# silently keep splits off.
PRE_DEBUT_SPLIT="${PRE_DEBUT_SPLIT:-0}"
if [[ "$PRE_DEBUT_SPLIT" != "0" && "$PRE_DEBUT_SPLIT" != "1" ]]; then
  printf 'pipeline: PRE_DEBUT_SPLIT must be 0 or 1 (got '\''%s'\'')\n' \
    "$PRE_DEBUT_SPLIT" >&2
  usage >&2
  exit 64
fi
# M45 / task 153: opt-in era_d00 shadow steps. Default 0 keeps every
# step count, argv and message unchanged; refresh.yml sets 1. Any other
# value is a usage error so a typo cannot silently skip the shadow.
SHADOW_ERA_D00="${SHADOW_ERA_D00:-0}"
if [[ "$SHADOW_ERA_D00" != "0" && "$SHADOW_ERA_D00" != "1" ]]; then
  printf 'pipeline: SHADOW_ERA_D00 must be 0 or 1 (got '\''%s'\'')\n' \
    "$SHADOW_ERA_D00" >&2
  usage >&2
  exit 64
fi

# D2: `python -m drivers.x` needs the repo root on sys.path, and a
# relative --output-dir is resolved against the repo root.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# D3: allow a test/CI/venv override of the interpreter.
PY="${PYTHON:-python}"
# Number of steps in the all-region live tail (scrape_fixtures,
# fetch_team_branding, resolve_pre_debut_identities,
# build_cold_start_priors, export_predictions, append_forecast_log).
LIVE_TAIL_STEPS=6
# Hard wall-clock cap for each opt-in shadow step (M45 D10); the wrapper
# sends TERM then KILL 30s later, and a failure is only a WARNING.
SHADOW_STEP_TIMEOUT=1200

# The daily chain's snapshot state (created lazily in run_daily). These
# are global so the EXIT trap below can restore the snapshot on any
# failure between the snapshot and check_training_set stamp (finding 2),
# then clean it up after the function's locals are gone.
daily_snapshot=""
daily_restore_pending="no"
daily_fitted_files=()
incremental_snapshot=""
trap 'if [[ "$daily_restore_pending" == "yes" ]]; then
        for f in "${daily_fitted_files[@]}"; do
          if [[ -f "$daily_snapshot/$f" ]]; then
            cp -- "$daily_snapshot/$f" "$OUTPUT_DIR/$VERSION/$f"
          else
            rm -f -- "$OUTPUT_DIR/$VERSION/$f"
          fi
        done
      fi
      if [[ -n "$daily_snapshot" ]]; then rm -rf -- "$daily_snapshot"; fi
      if [[ -n "$incremental_snapshot" ]]; then
        rm -f -- "$incremental_snapshot"
      fi' EXIT

rm_stale_stamp() {
  local stamp="$OUTPUT_DIR/$VERSION/model_provenance.json"
  if [[ -e "$stamp" ]]; then
    rm -f -- "$stamp"
    printf 'pipeline: removed stale model_provenance.json\n' >&2
  fi
}

run_step() {
  local index="$1"
  local total="$2"
  local module="$3"
  shift 3
  local -a argv=("$@")
  local args_label=""
  if (( ${#argv[@]} > 0 )); then
    args_label=" ${argv[*]}"
  fi
  printf 'pipeline: [%s/%s] %s%s\n' \
    "$index" "$total" "$module" "$args_label" >&2
  local rc=0
  "$PY" -m "drivers.$module" ${argv[@]+"${argv[@]}"} || rc=$?
  if (( rc != 0 )); then
    printf 'pipeline: FAILED at [%s/%s] %s%s (exit %s)\n' \
      "$index" "$total" "$module" "$args_label" "$rc" >&2
    if (( rc == 5 )); then
      printf 'pipeline: STOP: vlr.gg blocked or rate-limited the ' >&2
      printf 'scrape or fixture fetch (exit 5); do not retry; ' >&2
      printf 'inspect the run log\n' >&2
    fi
    exit "$rc"
  fi
}

run_optional_step() {
  local index="$1"
  local total="$2"
  local module="$3"
  shift 3
  local -a argv=("$@")
  local args_label=""
  if (( ${#argv[@]} > 0 )); then
    args_label=" ${argv[*]}"
  fi
  printf 'pipeline: [%s/%s] %s%s\n' \
    "$index" "$total" "$module" "$args_label" >&2
  local rc=0
  "$PY" -m "drivers.$module" ${argv[@]+"${argv[@]}"} || rc=$?
  if (( rc != 0 )); then
    printf 'pipeline: WARNING: optional step [%s/%s] %s failed (exit %s); continuing\n' \
      "$index" "$total" "$module" "$rc" >&2
    if (( rc == 5 )); then
      if [[ "$module" == "fetch_team_branding" ]]; then
        printf 'pipeline: WARNING: vlr.gg blocked the logo fetch; do not retry\n' >&2
      else
        printf 'pipeline: WARNING: vlr.gg blocked the %s fetch; do not retry\n' "$module" >&2
      fi
    fi
  fi
  return 0
}

run_shadow_step() {
  local index="$1"
  local total="$2"
  local subcommand="$3"
  shift 3
  local -a argv=("$@")
  local args_label=""
  if (( ${#argv[@]} > 0 )); then
    args_label=" ${argv[*]}"
  fi
  printf 'pipeline: [%s/%s] shadow_era %s%s\n' \
    "$index" "$total" "$subcommand" "$args_label" >&2
  local rc=0
  timeout -k 30 "$SHADOW_STEP_TIMEOUT" \
    "$PY" -m drivers.shadow_era "$subcommand" \
    ${argv[@]+"${argv[@]}"} || rc=$?
  if (( rc != 0 )); then
    printf 'pipeline: WARNING: shadow step [%s/%s] shadow_era %s failed (exit %s); live outputs unaffected\n' \
      "$index" "$total" "$subcommand" "$rc" >&2
  fi
  return 0
}

run_shadow_steps() {
  local index="$1"
  local total="$2"
  local subcommand
  shift 2
  for subcommand in "$@"; do
    index=$((index + 1))
    if [[ "$subcommand" == "forecast" ]]; then
      run_shadow_step "$index" "$total" forecast \
        --version "$VERSION" --site-version "$SITE_VERSION" \
        --output-dir "$OUTPUT_DIR"
    else
      run_shadow_step "$index" "$total" train \
        --version "$VERSION" --output-dir "$OUTPUT_DIR"
    fi
  done
}

run_tail_step() {
  local index="$1"
  local total="$2"
  local step="$3"
  if [[ "$step" == "scrape_fixtures" && "$CONFIG_EVENTS" == "no" ]]; then
    run_step "$index" "$total" "$step" \
      --tracked-events tracked_events.json \
      --version "$VERSION" --output-dir "$OUTPUT_DIR"
  else
    run_step "$index" "$total" "$step" \
      --version "$VERSION" --output-dir "$OUTPUT_DIR"
  fi
}

run_daily() {
  local -a head=(
    discover_events scrape reparse_cache materialize resolve_identities
    labels
  )
  local -a trainers=(
    splits train_ordinal_logit train_temperature_scaling
    train_conditional_logit_ban train_conditional_logit_pick
    train_bootstrap_replicates
  )
  local -a tail=(scrape_fixtures export_predictions append_forecast_log)
  local retrained="no"
  local index=0
  local total=19
  local step
  if [[ "$CONFIG_EVENTS" == "yes" ]]; then
    head=(scrape reparse_cache materialize resolve_identities labels)
    total=18
  fi

  for step in "${head[@]}"; do
    index=$((index + 1))
    if [[ "$step" == "discover_events" \
        || "$step" == "reparse_cache" ]]; then
      run_step "$index" "$total" "$step"
    elif [[ "$step" == "scrape" ]]; then
      if [[ "$CONFIG_EVENTS" == "yes" ]]; then
        run_step "$index" "$total" "$step"
      else
        run_step "$index" "$total" "$step" \
          --tracked-events tracked_events.json \
          --tracked-version "$VERSION"
      fi
    else
      run_step "$index" "$total" "$step" \
        --version "$VERSION" --output-dir "$OUTPUT_DIR"
    fi
  done

  # check_training_set check: exit 10 means "up to date, refresh tail
  # only"; any other nonzero fails the chain.
  index=$((index + 1))
  local check_label="check"
  local -a check_args=(--version "$VERSION" --output-dir "$OUTPUT_DIR")
  if [[ "$FORCE_PROMOTE" == "yes" ]]; then
    check_args+=(--ignore-rejected)
    check_label="check --ignore-rejected"
  fi
  printf 'pipeline: [%s/%s] check_training_set %s --version %s --output-dir %s\n' \
    "$index" "$total" "$check_label" "$VERSION" "$OUTPUT_DIR" >&2
  local check_rc=0
  "$PY" -m drivers.check_training_set check \
    "${check_args[@]}" || check_rc=$?
  if (( check_rc == 10 )); then
    printf 'pipeline: daily: no new completed matches; refresh tail only\n' >&2
    for step in "${tail[@]}"; do
      index=$((index + 1))
      run_tail_step "$index" "$total" "$step"
    done
    printf 'pipeline: daily ok (%s steps, retrained=%s)\n' "$index" "$retrained" >&2
    return 0
  fi
  if (( check_rc != 0 )); then
    printf 'pipeline: FAILED at [%s/%s] check_training_set %s --version %s --output-dir %s (exit %s)\n' \
      "$index" "$total" "$check_label" "$VERSION" "$OUTPUT_DIR" "$check_rc" >&2
    exit "$check_rc"
  fi

  retrained="yes"

  # Snapshot the current fitted files as the promotion baseline. The
  # EXIT trap restores this snapshot on any failure from here until
  # check_training_set stamp succeeds (finding 2).
  daily_snapshot="$(mktemp -d "${TMPDIR:-/tmp}/pipeline-baseline.XXXXXX")"
  daily_fitted_files=(
    ordinal_logit_model.json temperature_scaling_model.json
    conditional_logit_ban_model.json conditional_logit_pick_model.json
    ordinal_bootstrap_replicates.json model_provenance.json
  )
  local f
  for f in "${daily_fitted_files[@]}"; do
    if [[ -f "$OUTPUT_DIR/$VERSION/$f" ]]; then
      cp -- "$OUTPUT_DIR/$VERSION/$f" "$daily_snapshot/$f"
    fi
  done
  daily_restore_pending="yes"

  for step in "${trainers[@]}"; do
    index=$((index + 1))
    if [[ "$step" == "train_ordinal_logit" ]]; then
      rm_stale_stamp
    fi
    run_step "$index" "$total" "$step" \
      --version "$VERSION" --output-dir "$OUTPUT_DIR"
  done

  # Promotion gate. Exit 4 rejects: restore the snapshot, record the
  # rejection, then run the refresh tail with the old models and exit 0
  # (sticky rejection; see D4).
  index=$((index + 1))
  local promo_label=""
  local -a promo_args=(
    --baseline-dir "$daily_snapshot"
    --version "$VERSION" --output-dir "$OUTPUT_DIR"
  )
  if [[ "$FORCE_PROMOTE" == "yes" ]]; then
    promo_args+=(--force)
    promo_label=" --force"
    printf 'pipeline: WARNING: --force-promote set; overriding metric-only rejection\n' >&2
  fi
  printf 'pipeline: [%s/%s] check_model_promotion --baseline-dir %s --version %s --output-dir %s%s\n' \
    "$index" "$total" "$daily_snapshot" "$VERSION" "$OUTPUT_DIR" "$promo_label" >&2
  local promo_rc=0
  "$PY" -m drivers.check_model_promotion \
    "${promo_args[@]}" || promo_rc=$?
  if (( promo_rc == 4 )); then
    for f in "${daily_fitted_files[@]}"; do
      if [[ -f "$daily_snapshot/$f" ]]; then
        cp -- "$daily_snapshot/$f" "$OUTPUT_DIR/$VERSION/$f"
      else
        rm -f -- "$OUTPUT_DIR/$VERSION/$f"
      fi
    done
    daily_restore_pending="no"
    retrained="rejected"
    printf 'pipeline: daily: promotion rejected; previous models restored\n' >&2
    index=$((index + 1))
    run_step "$index" "$total" check_training_set reject \
      --version "$VERSION" --output-dir "$OUTPUT_DIR"
    for step in "${tail[@]}"; do
      index=$((index + 1))
      run_tail_step "$index" "$total" "$step"
    done
    printf 'pipeline: daily ok (%s steps, retrained=%s)\n' "$index" "$retrained" >&2
    return 0
  fi
  if (( promo_rc != 0 )); then
    printf 'pipeline: FAILED at [%s/%s] check_model_promotion --baseline-dir %s (exit %s)\n' \
      "$index" "$total" "$daily_snapshot" "$promo_rc" >&2
    exit "$promo_rc"
  fi

  index=$((index + 1))
  run_step "$index" "$total" check_training_set stamp \
    --version "$VERSION" --output-dir "$OUTPUT_DIR"
  daily_restore_pending="no"
  index=$((index + 1))
  run_step "$index" "$total" model_provenance \
    --version "$VERSION" --output-dir "$OUTPUT_DIR"

  for step in "${tail[@]}"; do
    index=$((index + 1))
    run_tail_step "$index" "$total" "$step"
  done

  printf 'pipeline: daily ok (%s steps, retrained=%s)\n' "$index" "$retrained" >&2
}

run_live_tail() {
  local index="$1"
  local total="$2"
  local -a fixture_extra=()
  if [[ "$INCREMENTAL" == "yes" ]]; then
    fixture_extra+=(--incremental)
  fi
  local -a pre_debut_extra=()
  if [[ "$PRE_DEBUT_SPLIT" != "1" ]]; then
    pre_debut_extra+=(--no-split)
  fi
  index=$((index + 1))
  run_step "$index" "$total" scrape_fixtures \
    --tracked-events tracked_events.json \
    --scope "$VERSION" \
    --version "$VERSION" --select-version site --output-dir "$OUTPUT_DIR" \
    --tbd-out "$OUTPUT_DIR/$SITE_VERSION/tbd_fixtures.json" \
    ${fixture_extra[@]+"${fixture_extra[@]}"}
  index=$((index + 1))
  run_optional_step "$index" "$total" fetch_team_branding \
    --version "$VERSION" --site-version "$SITE_VERSION" \
    --output-dir "$OUTPUT_DIR"
  index=$((index + 1))
  run_optional_step "$index" "$total" resolve_pre_debut_identities \
    --version "$VERSION" --output-dir "$OUTPUT_DIR" --scope "$VERSION" \
    ${pre_debut_extra[@]+"${pre_debut_extra[@]}"}
  index=$((index + 1))
  run_optional_step "$index" "$total" build_cold_start_priors \
    --version "$VERSION" --output-dir "$OUTPUT_DIR"
  index=$((index + 1))
  run_step "$index" "$total" export_predictions \
    --version "$VERSION" --site-version "$SITE_VERSION" \
    --output-dir "$OUTPUT_DIR"
  index=$((index + 1))
  run_step "$index" "$total" append_forecast_log \
    --version "$SITE_VERSION" --output-dir "$OUTPUT_DIR"
}

run_refresh_all_region() {
  local -a head=(
    discover_events scrape reparse_cache materialize resolve_identities
    labels check_map_pool_drift
  )
  local index=0
  local total=13
  local shadow_on="no"
  local step
  local -a scrape_extra=()
  if [[ "$SHADOW_ERA_D00" == "1" ]]; then
    total=14
    shadow_on="yes"
  fi
  if [[ "$INCREMENTAL" == "yes" ]]; then
    # Capture the registry before discover_events can flip an event
    # from ongoing to completed; scrape uses the snapshot to cache
    # listings only for events that were already completed.
    incremental_snapshot="$(
      mktemp "${TMPDIR:-/tmp}/pipeline-events-baseline.XXXXXX"
    )"
    if [[ -f tracked_events.json ]]; then
      cp -- tracked_events.json "$incremental_snapshot"
    else
      rm -f -- "$incremental_snapshot"
    fi
    scrape_extra+=(
      --cached-completed-listings "$incremental_snapshot"
    )
  fi

  for step in "${head[@]}"; do
    index=$((index + 1))
    case "$step" in
      discover_events)
        run_step "$index" "$total" "$step"
        ;;
      scrape)
        run_step "$index" "$total" "$step" \
          --scope "$VERSION" \
          --tracked-events tracked_events.json --delay 3 \
          ${scrape_extra[@]+"${scrape_extra[@]}"}
        ;;
      reparse_cache)
        run_step "$index" "$total" "$step" --scope "$VERSION"
        ;;
      resolve_identities)
        run_step "$index" "$total" "$step" \
          --version "$VERSION" --output-dir "$OUTPUT_DIR" \
          --overrides "team_identity_overrides.$VERSION.json"
        ;;
      *)
        run_step "$index" "$total" "$step" \
          --version "$VERSION" --output-dir "$OUTPUT_DIR"
        ;;
    esac
  done
  run_live_tail "$index" "$total"
  index=$((index + LIVE_TAIL_STEPS))
  if [[ "$shadow_on" == "yes" ]]; then
    run_shadow_steps "$index" "$total" forecast
    index=$((index + 1))
  fi
  printf 'pipeline: refresh ok (%s steps)\n' "$index" >&2
}

run_daily_all_region() {
  local -a head=(
    discover_events scrape reparse_cache materialize resolve_identities
    labels check_map_pool_drift
  )
  local retrained="no"
  local index=0
  local total=16
  local shadow_on="no"
  local step
  if [[ -n "$SITE_VERSION" ]]; then
    total=22
    if [[ "$SHADOW_ERA_D00" == "1" ]]; then
      total=24
      shadow_on="yes"
    fi
  fi

  for step in "${head[@]}"; do
    index=$((index + 1))
    case "$step" in
      discover_events)
        run_step "$index" "$total" "$step"
        ;;
      scrape)
        run_step "$index" "$total" "$step" \
          --scope "$VERSION" \
          --tracked-events tracked_events.json --delay 3
        ;;
      reparse_cache)
        run_step "$index" "$total" "$step" --scope "$VERSION"
        ;;
      resolve_identities)
        run_step "$index" "$total" "$step" \
          --version "$VERSION" --output-dir "$OUTPUT_DIR" \
          --overrides "team_identity_overrides.$VERSION.json"
        ;;
      *)
        run_step "$index" "$total" "$step" \
          --version "$VERSION" --output-dir "$OUTPUT_DIR"
        ;;
    esac
  done

  # check_training_set check: exit 10 means unchanged training set.
  index=$((index + 1))
  local check_label="check"
  local -a check_args=(--version "$VERSION" --output-dir "$OUTPUT_DIR")
  if [[ "$FORCE_PROMOTE" == "yes" ]]; then
    check_args+=(--ignore-rejected)
    check_label="check --ignore-rejected"
  fi
  printf 'pipeline: [%s/%s] check_training_set %s --version %s --output-dir %s\n' \
    "$index" "$total" "$check_label" "$VERSION" "$OUTPUT_DIR" >&2
  local check_rc=0
  "$PY" -m drivers.check_training_set check \
    "${check_args[@]}" || check_rc=$?
  if (( check_rc == 10 )); then
    printf 'pipeline: daily: no new completed matches; all-region models unchanged\n' >&2
    if [[ -n "$SITE_VERSION" ]]; then
      run_live_tail "$index" "$total"
      index=$((index + LIVE_TAIL_STEPS))
      if [[ "$shadow_on" == "yes" ]]; then
        run_shadow_steps "$index" "$total" train forecast
        index=$((index + 2))
      fi
    fi
    printf 'pipeline: daily ok (%s steps, retrained=%s)\n' "$index" "$retrained" >&2
    return 0
  fi
  if (( check_rc != 0 )); then
    printf 'pipeline: FAILED at [%s/%s] check_training_set %s --version %s --output-dir %s (exit %s)\n' \
      "$index" "$total" "$check_label" "$VERSION" "$OUTPUT_DIR" "$check_rc" >&2
    exit "$check_rc"
  fi

  retrained="yes"

  daily_snapshot="$(mktemp -d "${TMPDIR:-/tmp}/pipeline-baseline.XXXXXX")"
  daily_fitted_files=(
    ordinal_logit_model.json temperature_scaling_model.json
    model_form.json
    conditional_logit_ban_model.json conditional_logit_pick_model.json
    model_provenance.json
  )
  local f
  for f in "${daily_fitted_files[@]}"; do
    if [[ -f "$OUTPUT_DIR/$VERSION/$f" ]]; then
      cp -- "$OUTPUT_DIR/$VERSION/$f" "$daily_snapshot/$f"
    fi
  done
  daily_restore_pending="yes"

  # Step 9: splits; steps 10-12: model-form and multi-region veto
  # trainers.
  index=$((index + 1))
  run_step "$index" "$total" splits \
    --version "$VERSION" --output-dir "$OUTPUT_DIR"
  index=$((index + 1))
  rm_stale_stamp
  run_step "$index" "$total" train_model_form \
    --model-form adopted --version "$VERSION" --output-dir "$OUTPUT_DIR"
  index=$((index + 1))
  run_step "$index" "$total" train_conditional_logit_ban \
    --multi-region --version "$VERSION" --output-dir "$OUTPUT_DIR"
  index=$((index + 1))
  run_step "$index" "$total" train_conditional_logit_pick \
    --multi-region --version "$VERSION" --output-dir "$OUTPUT_DIR"

  # Step 13: promotion gate.
  index=$((index + 1))
  local promo_label=""
  local -a promo_args=(
    --baseline-dir "$daily_snapshot"
    --version "$VERSION" --output-dir "$OUTPUT_DIR"
  )
  if [[ "$FORCE_PROMOTE" == "yes" ]]; then
    promo_args+=(--force)
    promo_label=" --force"
    printf 'pipeline: WARNING: --force-promote set; overriding metric-only rejection\n' >&2
  fi
  printf 'pipeline: [%s/%s] check_model_promotion --baseline-dir %s --version %s --output-dir %s%s\n' \
    "$index" "$total" "$daily_snapshot" "$VERSION" "$OUTPUT_DIR" "$promo_label" >&2
  local promo_rc=0
  "$PY" -m drivers.check_model_promotion \
    "${promo_args[@]}" || promo_rc=$?
  if (( promo_rc == 4 )); then
    for f in "${daily_fitted_files[@]}"; do
      if [[ -f "$daily_snapshot/$f" ]]; then
        cp -- "$daily_snapshot/$f" "$OUTPUT_DIR/$VERSION/$f"
      else
        rm -f -- "$OUTPUT_DIR/$VERSION/$f"
      fi
    done
    daily_restore_pending="no"
    retrained="rejected"
    printf 'pipeline: daily: promotion rejected; previous models restored\n' >&2
    index=$((index + 1))
    run_step "$index" "$total" check_training_set reject \
      --version "$VERSION" --output-dir "$OUTPUT_DIR"
    if [[ -n "$SITE_VERSION" ]]; then
      run_live_tail "$index" "$total"
      index=$((index + LIVE_TAIL_STEPS))
      if [[ "$shadow_on" == "yes" ]]; then
        run_shadow_steps "$index" "$total" train forecast
        index=$((index + 2))
      fi
    fi
    printf 'pipeline: daily ok (%s steps, retrained=%s)\n' "$index" "$retrained" >&2
    return 0
  fi
  if (( promo_rc != 0 )); then
    printf 'pipeline: FAILED at [%s/%s] check_model_promotion --baseline-dir %s (exit %s)\n' \
      "$index" "$total" "$daily_snapshot" "$promo_rc" >&2
    exit "$promo_rc"
  fi

  # Step 14: stamp; step 15: provenance.
  index=$((index + 1))
  run_step "$index" "$total" check_training_set stamp \
    --version "$VERSION" --output-dir "$OUTPUT_DIR"
  daily_restore_pending="no"
  index=$((index + 1))
  run_step "$index" "$total" model_provenance \
    --drivers "train_model_form.py,train_conditional_logit_ban.py,train_conditional_logit_pick.py" \
    --version "$VERSION" --output-dir "$OUTPUT_DIR"
  # M52: opt-in refresh of the model-form bootstrap replicates after a
  # promoted retrain only (the tracked file's existence is the switch;
  # --only-if-present is a no-op otherwise). Optional: a failure logs a
  # WARNING and the stale-fingerprint rule turns intervals off.
  index=$((index + 1))
  run_optional_step "$index" "$total" train_bootstrap_replicates \
    --only-if-present --version "$VERSION" --output-dir "$OUTPUT_DIR"
  if [[ -n "$SITE_VERSION" ]]; then
    run_live_tail "$index" "$total"
    index=$((index + LIVE_TAIL_STEPS))
    if [[ "$shadow_on" == "yes" ]]; then
      run_shadow_steps "$index" "$total" train forecast
      index=$((index + 2))
    fi
  fi
  printf 'pipeline: daily ok (%s steps, retrained=%s)\n' "$index" "$retrained" >&2
}

run_chain() {
  local subcommand="$1"
  shift
  local -a entries=("$@")
  local total=${#entries[@]}
  local index=0
  local entry
  for entry in "${entries[@]}"; do
    index=$((index + 1))
    # Each entry is a whitespace-separated "module [extra-args]"
    # string (refresh/retrain use bare module names; report adds
    # per-step args such as `evaluate --model X`). Word-split with
    # `read`, never `eval`.
    local -a parts
    read -r -a parts <<< "$entry"
    local module="${parts[0]}"
    local -a extra=("${parts[@]:1}")
    if [[ "$subcommand" == "retrain" \
        && "$module" == "train_ordinal_logit" ]]; then
      rm_stale_stamp
    fi
    if [[ "$module" == "scrape" || "$module" == "reparse_cache" \
        || "$module" == "discover_events" ]]; then
      run_step "$index" "$total" "$module" ${extra[@]+"${extra[@]}"}
    else
      run_step "$index" "$total" "$module" ${extra[@]+"${extra[@]}"} \
        --version "$VERSION" --output-dir "$OUTPUT_DIR"
    fi
  done
  printf 'pipeline: %s ok (%s steps)\n' "$subcommand" "$total" >&2
}

if [[ "$CONFIG_EVENTS" == "yes" ]]; then
  refresh_modules=(
    scrape reparse_cache materialize resolve_identities labels
    scrape_fixtures export_predictions append_forecast_log
  )
  retrain_modules=(
    scrape reparse_cache materialize resolve_identities labels splits
    train_ordinal_logit train_temperature_scaling
    train_conditional_logit_ban train_conditional_logit_pick
    train_bootstrap_replicates model_provenance
    scrape_fixtures export_predictions append_forecast_log
  )
else
  refresh_modules=(
    discover_events
    "scrape --tracked-events tracked_events.json --tracked-version $VERSION"
    reparse_cache materialize resolve_identities labels
    "scrape_fixtures --tracked-events tracked_events.json"
    export_predictions append_forecast_log
  )
  retrain_modules=(
    discover_events
    "scrape --tracked-events tracked_events.json --tracked-version $VERSION"
    reparse_cache materialize resolve_identities labels splits
    train_ordinal_logit train_temperature_scaling
    train_conditional_logit_ban train_conditional_logit_pick
    train_bootstrap_replicates model_provenance
    "scrape_fixtures --tracked-events tracked_events.json"
    export_predictions append_forecast_log
  )
fi
report_steps=(
  train_binary_logit
  train_multinomial_logit
  "evaluate --model four_way_baseline"
  "evaluate --model ordinal_logit"
  "evaluate --model ordinal_logit_temperature"
  "evaluate --model multinomial_logit"
  diagnose_proportional_odds
  ablate_granularity
  evaluate_temperature_calibration
  evaluate_veto
  evaluate_conditional_logit_ban
  evaluate_conditional_logit_pick
  evaluate_series
  evaluate_stage_isolation
  evaluate_compounding_diagnostics
  evaluate_veto_conditional_variance
  evaluate_reliability_diagrams
  evaluate_bootstrap_intervals
  summarize_metrics
)

if [[ "$SUBCOMMAND" == "refresh" ]]; then
  if [[ "$ALL_REGION" == "yes" ]]; then
    run_refresh_all_region
  else
    run_chain "refresh" "${refresh_modules[@]}"
  fi
elif [[ "$SUBCOMMAND" == "retrain" ]]; then
  run_chain "retrain" "${retrain_modules[@]}"
elif [[ "$SUBCOMMAND" == "daily" ]]; then
  if [[ "$ALL_REGION" == "yes" ]]; then
    run_daily_all_region
  else
    run_daily
  fi
else
  run_chain "report" "${report_steps[@]}"
fi
