#!/usr/bin/env bash
#
# scripts/pipeline.sh — sequence the prediction pipeline end to end.
#
# Three entry points (decision F):
#   refresh  the scheduled chain that runs against already-fitted
#            artifacts: scrape, reparse_cache, materialize,
#            resolve_identities, labels, scrape_fixtures,
#            export_predictions, append_forecast_log (8 steps).
#   retrain  the explicitly-triggered chain that refits the five
#            export-consumed trainers in a safe order, stamps
#            model_provenance.json last, then runs the refresh tail
#            (15 steps): scrape, reparse_cache, materialize,
#            resolve_identities, labels, splits,
#            train_ordinal_logit, train_temperature_scaling,
#            train_conditional_logit_ban, train_conditional_logit_pick,
#            train_bootstrap_replicates, model_provenance,
#            scrape_fixtures, export_predictions, append_forecast_log.
#   report   the reproducible-results chain (M42), run after `retrain`:
#            refits the two comparison-only trainers, then runs every
#            evaluation/diagnostic driver and summarize_metrics last
#            (19 steps). It never touches the provenance stamp.
#
# The script only sequences the existing `python -m drivers.*` CLIs; it
# stops at the first nonzero exit and propagates that code. The drivers
# decide; no driver logic is reimplemented here.
#
# Exit codes: 0 on success, 64 on a usage error, and otherwise the
# failing driver's own exit code.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/pipeline.sh <refresh|retrain|report> \
                        [--version V] [--output-dir D]

Sequence the existing python -m drivers.* CLIs end to end.

  refresh  data head + fixture scrape + export + forecast log (8 steps)
  retrain  data head, splits, the five export-consumed trainers, the
           provenance stamp, then the refresh tail (15 steps)
  report   re-train the two comparison-only models, run every
           evaluation/diagnostic driver, then summarize_metrics
           (19 steps); run after retrain

Options:
  --version V      dataset version subdirectory (default: v1)
  --output-dir D   parent of the version subdirectory (default: data);
                   a relative path resolves against the repo root, not
                   the caller's working directory
  -h, --help       print this help and exit 0

Exit codes:
  0     success
  64    usage error
  other the failing driver's own exit code, propagated verbatim

The interpreter is $PYTHON if set, otherwise python. A nonzero exit
from any driver stops the chain, including scrape/scrape_fixtures exit
3 (robots-disallowed only), so the export never runs on a stale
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
  refresh|retrain|report)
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

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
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

# D2: `python -m drivers.x` needs the repo root on sys.path, and a
# relative --output-dir is resolved against the repo root.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# D3: allow a test/CI/venv override of the interpreter.
PY="${PYTHON:-python}"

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
    exit "$rc"
  fi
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
    if [[ "$module" == "scrape" || "$module" == "reparse_cache" ]]; then
      run_step "$index" "$total" "$module" ${extra[@]+"${extra[@]}"}
    else
      run_step "$index" "$total" "$module" ${extra[@]+"${extra[@]}"} \
        --version "$VERSION" --output-dir "$OUTPUT_DIR"
    fi
  done
  printf 'pipeline: %s ok (%s steps)\n' "$subcommand" "$total" >&2
}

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
  run_chain "refresh" "${refresh_modules[@]}"
elif [[ "$SUBCOMMAND" == "retrain" ]]; then
  run_chain "retrain" "${retrain_modules[@]}"
else
  run_chain "report" "${report_steps[@]}"
fi
