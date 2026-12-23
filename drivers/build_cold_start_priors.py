"""Build the live cold-start priors artifact (M55c2, task 144).

An optional live-tail step: reads the world tables, the committed
tier-2 compact artifact, the upcoming fixtures and the pre-debut
identity artifact, computes the in-corpus D2 priors and the
fixture-cold priors for the current fixtures, and writes
``<output-dir>/<version>/cold_start_priors.json`` for the export to
read (``drivers/export_predictions.py`` passes it to the Predictor).

The driver makes no network calls and imports no ``scraper`` module.

**Delete-first failure policy.** ``--out`` is deleted before any heavy
import or load, so a failed run leaves no stale artifact; the export
then runs flat. The pipeline runs this step through
``run_optional_step``, so any nonzero exit also leaves the refresh
alive.

**In-corpus priors.** The D2 debut keys (first completed side on or
after ``COLD_START_PRIOR_FROM``) get the same priors training, the
bootstrap replicates and the promotion gate apply, each as-of its own
first side.

**Fixture-cold priors.** A fixture page's effective feature key
(mirroring ``make_predictor``: page-key lookup, known keys, applicable
pre-debut overrides and :func:`identity_keys.feature_key_for_page` at
``--as-of``) is fixture-cold when it is absent from
``features.elo.ratings_as_of`` (no completed map before the cutoff).
Its starters come from the pre-debut entry's roster; no roster gives
the anchor (``n_v = 0``). Its region comes from the fixture's tracked
event region, else the starters' majority region, else ``None`` (the
anchor fallback). The in-corpus and fixture-cold key sets are
disjoint by construction and asserted.

Exit codes: ``0`` on success (including no fixtures or a non-model-form
version); ``2`` on a usage error (argparse, including an ``--out``
ending in ``_model.json``); any other failure raises, so the process
exits nonzero.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from drivers import cold_start_priors as dsp
from drivers import evaluate, identity_keys
from features import cold_start_prior as csp
from features import elo
from utils import asof

logger = logging.getLogger(__name__)

# Same value as drivers.scrape_fixtures.UPCOMING_FIXTURES_FILENAME,
# duplicated here so this driver never imports the scraper package.
UPCOMING_FIXTURES_FILENAME = "upcoming_fixtures.json"

# The priors artifact filename under <output-dir>/<version>/.
COLD_START_PRIORS_FILENAME = "cold_start_priors.json"

SCHEMA_VERSION = 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the build_cold_start_priors.py command line.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        An ``argparse.Namespace`` with ``version`` (required ``str``),
        ``output_dir`` (default ``"data"``), ``tier2_dir`` (default
        ``None`` -> ``<output_dir>/tier2``), ``fixtures`` (default
        ``None`` -> ``<output_dir>/<version>/upcoming_fixtures.json``),
        ``pre_debut_identities`` (default ``None`` ->
        ``<output_dir>/<version>/pre_debut_identities.json``),
        ``tracked_events`` (default ``"tracked_events.json"``),
        ``as_of`` (default ``None`` -> now as naive UTC, seconds
        precision) and ``out`` (default ``None`` ->
        ``<output_dir>/<version>/cold_start_priors.json``).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behavior), including an ``--out`` path ending in
            ``_model.json``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build the live cold-start priors artifact "
            "(cold_start_priors.json) for a model-form version."
        )
    )
    parser.add_argument(
        "--version",
        required=True,
        help="input/output subdirectory name under --output-dir",
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help="parent directory the version subdirectory lives under",
    )
    parser.add_argument(
        "--tier2-dir",
        default=None,
        help=(
            "directory holding the compact tier-2 artifact "
            "(default: <output-dir>/tier2)"
        ),
    )
    parser.add_argument(
        "--fixtures",
        default=None,
        help=(
            "upcoming fixtures JSON path (default: "
            "<output-dir>/<version>/upcoming_fixtures.json)"
        ),
    )
    parser.add_argument(
        "--pre-debut-identities",
        default=None,
        help=(
            "pre-debut identity artifact path (default: "
            "<output-dir>/<version>/pre_debut_identities.json)"
        ),
    )
    parser.add_argument(
        "--tracked-events",
        default="tracked_events.json",
        help="tracked events registry JSON (default: tracked_events.json)",
    )
    parser.add_argument(
        "--as-of",
        default=None,
        help=(
            "as-of cutoff (ISO-8601 naive UTC; default: now, seconds "
            "precision)"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "output artifact path (default: "
            "<output-dir>/<version>/cold_start_priors.json)"
        ),
    )
    args = parser.parse_args(argv)
    if args.out is not None and Path(args.out).name.endswith(
        "_model.json"
    ):
        parser.error(
            f"--out path {args.out!r} must not end in '_model.json' "
            "(this driver writes no model artifacts)"
        )
    return args


def _parse_as_of(value: str | None) -> tuple[pd.Timestamp, str]:
    """Parse the ``--as-of`` value or default to now (naive UTC).

    Args:
        value: The explicit ``--as-of`` string, or ``None`` for now.

    Returns:
        A ``(timestamp, iso_string)`` pair (seconds precision).

    Raises:
        ValueError: If ``value`` is unparseable or timezone-aware
            (propagated from :func:`utils.asof.parse_query_date`).
    """
    if value is None:
        now = datetime.now(timezone.utc).replace(  # noqa: UP017
            tzinfo=None, microsecond=0
        )
        value = now.isoformat(timespec="seconds")
    timestamp = asof.parse_query_date(value)
    return timestamp, timestamp.isoformat(timespec="seconds")


def _read_fixture_pages(
    fixtures_path: Path,
) -> list[dict]:
    """Read fixture sides (digit page ids) in first-seen order.

    Each returned dict carries ``page_id``, ``event`` and ``team_name``
    (the scraped side name). Missing, empty or structurally unreadable
    files log INFO and return an empty list. Sides whose id is not a
    digit string (or integer convertible to one) are skipped.

    Args:
        fixtures_path: The upcoming fixtures JSON path.

    Returns:
        A list of page dicts de-duplicated by ``page_id`` in
        first-seen order.

    Raises:
        Nothing; missing/empty files are treated as no fixture pages.
    """
    try:
        raw = json.loads(fixtures_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        logger.info(
            "fixtures file %s missing or empty; no fixture pages",
            fixtures_path,
        )
        return []
    records = raw.get("fixtures") if isinstance(raw, dict) else None
    if not isinstance(records, list) or not records:
        logger.info(
            "fixtures file %s has no fixtures; no fixture pages",
            fixtures_path,
        )
        return []
    pages: list[dict] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        event = record.get("event")
        for id_key, name_key in (
            ("team_a_id", "team_a_name"),
            ("team_b_id", "team_b_name"),
        ):
            value = record.get(id_key)
            if isinstance(value, bool) or not isinstance(
                value, (str, int)
            ):
                continue
            page_id = str(value)
            if not page_id.isdigit() or page_id in seen:
                continue
            seen.add(page_id)
            name = record.get(name_key)
            pages.append(
                {
                    "page_id": page_id,
                    "event": event if isinstance(event, str) else None,
                    "team_name": (
                        name if isinstance(name, str) else page_id
                    ),
                }
            )
    return pages


def _load_pre_debut_soft(
    path: Path,
) -> tuple[
    dict[str, identity_keys.PreDebutEntry] | None,
    dict[str, dict],
]:
    """Load the pre-debut entries and their raw JSON, fail-soft.

    A missing file logs INFO; a malformed file logs WARNING; both
    return ``None`` for the validated entries and an empty raw map.
    The raw map (page_id -> raw entry dict, used only for rosters) is
    read only after the validated load succeeds.

    Args:
        path: The pre-debut identities artifact path.

    Returns:
        A ``(entries, raw_by_page)`` pair.

    Raises:
        Nothing; load failures are caught and logged.
    """
    try:
        entries = identity_keys.load_pre_debut_entries(path)
    except FileNotFoundError:
        logger.info(
            "pre-debut identities artifact %s not found; fixture pages "
            "get anchor-only priors and no splits",
            path,
        )
        return None, {}
    except (OSError, ValueError, KeyError) as exc:
        logger.warning(
            "pre-debut identities artifact %s is malformed (%s); "
            "fixture pages get anchor-only priors and no splits",
            path,
            exc,
        )
        return None, {}
    raw_by_page: dict[str, dict] = {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        for entry in raw.get("entries", []):
            if isinstance(entry, dict) and isinstance(
                entry.get("page_id"), str
            ):
                raw_by_page[entry["page_id"]] = entry
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        logger.warning(
            "could not re-read pre-debut artifact %s for rosters (%s); "
            "fixture pages get anchor-only priors",
            path,
            exc,
        )
        return entries, {}
    return entries, raw_by_page


def _raw_roster(entry: dict | None) -> tuple[str, ...]:
    """Extract a raw pre-debut entry's roster player ids as strings.

    Args:
        entry: The raw entry dict, or ``None`` when the page has no
            pre-debut entry.

    Returns:
        A tuple of player id strings (empty when there is no entry or
        the roster is absent/empty).

    Raises:
        Nothing.
    """
    if not isinstance(entry, dict):
        return ()
    roster = entry.get("roster")
    if not isinstance(roster, list):
        return ()
    ids: list[str] = []
    for value in roster:
        if value is None or isinstance(value, bool):
            continue
        text = str(value).strip()
        if text and text not in ids:
            ids.append(text)
    return tuple(ids)


def _entry_payload(
    prior: csp.ColdStartPrior,
    *,
    kind: str,
    team_name: str,
    page_id: str | None,
    pre_debut_decision: str | None,
    region_source: str | None,
) -> dict:
    """Build one artifact entry dict from a computed prior.

    Args:
        prior: The computed :class:`ColdStartPrior`.
        kind: ``"in_corpus"`` or ``"fixture_cold"``.
        team_name: The team's display name.
        page_id: The fixture page id (``None`` for in-corpus entries).
        pre_debut_decision: The pre-debut entry decision, or ``None``.
        region_source: ``"league"``, ``"fixture_event"``,
            ``"starters"`` or ``None``.

    Returns:
        The JSON-native entry dict.

    Raises:
        Nothing.
    """
    return {
        "key": str(prior.key),
        "kind": kind,
        "team_name": team_name,
        "page_id": page_id,
        "pre_debut_decision": pre_debut_decision,
        "region": prior.region,
        "region_source": region_source,
        "as_of": prior.as_of,
        "region_mean": float(prior.region_mean),
        "cohort_gap": float(prior.cohort_gap),
        "anchor": float(prior.anchor),
        "n_valued": int(prior.n_valued),
        "raw_mean": (
            None if prior.raw_mean is None else float(prior.raw_mean)
        ),
        "weight": float(prior.weight),
        "prior": float(prior.prior),
        "starters": [
            {
                "player_id": starter.player_id,
                "source": starter.source,
                "team_id": starter.team_id,
                "team_region": starter.team_region,
                "value": (
                    None
                    if starter.value is None
                    else float(starter.value)
                ),
            }
            for starter in prior.starters
        ],
    }


def _dataset_max_date(feature_matches: pd.DataFrame) -> str | None:
    """Return the ISO max parsed feature-match date or ``None``.

    Args:
        feature_matches: The identity-keyed world matches table.

    Returns:
        The maximum parsed date as an ISO string, or ``None`` when the
        table is empty.

    Raises:
        ValueError: If a date is null/unparseable (propagated from
            :func:`utils.asof.parse_date_column`).
    """
    if len(feature_matches) == 0:
        return None
    parsed = asof.parse_date_column(feature_matches["date"])
    return pd.Timestamp(parsed.max()).isoformat()


def main(argv: Sequence[str] | None = None) -> int:
    """Build and write the live cold-start priors artifact.

    Args:
        argv: The argument list to parse; ``None`` uses
            ``sys.argv[1:]``.

    Returns:
        ``0`` on success, including a non-model-form version or no
        fixtures.

    Raises:
        ValueError: On a malformed table/artifact or if the in-corpus
            and fixture-cold key sets overlap.
        FileNotFoundError: If a required world table is missing.
        KeyError: If a table lacks a required column.
        OSError: If the artifact cannot be written.
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    version_dir = output_dir / args.version
    out_path = (
        Path(args.out)
        if args.out is not None
        else version_dir / COLD_START_PRIORS_FILENAME
    )
    if out_path.exists():
        out_path.unlink()
    if not (version_dir / "model_form.json").exists():
        logger.info(
            "not a model-form version; no cold-start priors"
        )
        return 0
    as_of_ts, as_of_str = _parse_as_of(args.as_of)
    tier2_dir = (
        Path(args.tier2_dir)
        if args.tier2_dir is not None
        else output_dir / "tier2"
    )
    fixtures_path = (
        Path(args.fixtures)
        if args.fixtures is not None
        else version_dir / UPCOMING_FIXTURES_FILENAME
    )
    pre_debut_path = (
        Path(args.pre_debut_identities)
        if args.pre_debut_identities is not None
        else version_dir / "pre_debut_identities.json"
    )
    feature_matches = evaluate.load_feature_matches_table(
        output_dir, args.version
    )
    raw_matches = evaluate.load_matches_table(
        output_dir, args.version
    )
    identities = evaluate.load_identities_table(
        output_dir, args.version
    )
    maps = evaluate.load_maps_table(output_dir, args.version)
    pms = evaluate.load_player_map_stats_table(
        output_dir, args.version
    )
    compact = dsp.load_compact(tier2_dir)
    params = csp.DEFAULT_PARAMS

    # In-corpus priors (each key as-of its own first side).
    in_requests = dsp.debut_requests(
        feature_matches, pms, dsp.COLD_START_PRIOR_FROM
    )
    in_priors = dsp.compute_cold_start_priors(
        in_requests,
        feature_matches,
        maps,
        pms,
        compact,
        params,
        prior_from=dsp.COLD_START_PRIOR_FROM,
    )
    entries_by_key: dict[str, dict] = {}
    for request in in_requests:
        prior = in_priors[request.key]
        entries_by_key[request.key] = _entry_payload(
            prior,
            kind="in_corpus",
            team_name=request.team_name,
            page_id=None,
            pre_debut_decision=None,
            region_source="league",
        )

    # Fixture pages, effective keys and the pre-debut rosters.
    pages = _read_fixture_pages(fixtures_path)
    entries, raw_by_page = _load_pre_debut_soft(pre_debut_path)
    lookup = identity_keys.build_page_key_lookup(
        raw_matches, identities
    )
    if entries is None:
        pre = None
    else:
        known = set(
            identity_keys.identity_feature_keys(identities).values()
        )
        pre = identity_keys.applicable_pre_debut_keys(
            entries, lookup, known
        )
    ratings_as_of = elo.ratings_as_of(
        as_of_str, feature_matches, maps
    )
    event_regions = dsp.fixture_event_regions(args.tracked_events)
    league_regions = elo.team_league_regions(feature_matches)
    appearances = dsp.build_appearances(feature_matches, pms, compact)
    tier2_matches, _tier2_maps, _dropped = dsp.tier2_elo_frames(compact)
    tier2_dates = asof.parse_date_column(tier2_matches["date"])
    tier2_regions = dsp._latest_tier2_regions(
        tier2_matches, tier2_dates, as_of_ts
    )
    cold_meta: dict[str, dict] = {}
    cold_requests: list[dsp.PriorRequest] = []
    for page in pages:
        page_id = page["page_id"]
        key = identity_keys.feature_key_for_page(
            page_id, as_of_str, lookup, pre_debut=pre
        )
        if key in ratings_as_of:
            continue
        if key in cold_meta:
            continue
        entry = None if entries is None else entries.get(page_id)
        decision = None if entry is None else entry.decision
        starters = _raw_roster(raw_by_page.get(page_id))
        event = page["event"]
        region = None
        region_source = None
        if event is not None:
            region = event_regions.get(event.strip().casefold())
            if region is not None:
                region_source = "fixture_event"
        if region is None and starters:
            region = dsp.starter_majority_region(
                starters,
                appearances,
                league_regions,
                tier2_regions,
                as_of_ts,
            )
            if region is not None:
                region_source = "starters"
        cold_meta[key] = {
            "page_id": page_id,
            "team_name": page["team_name"],
            "pre_debut_decision": decision,
            "region_source": region_source,
            "starters": starters,
        }
        cold_requests.append(
            dsp.PriorRequest(
                key=key,
                team_name=page["team_name"],
                as_of=as_of_ts,
                region=region,
                starters=starters,
            )
        )
    cold_priors = dsp.compute_cold_start_priors(
        cold_requests,
        feature_matches,
        maps,
        pms,
        compact,
        params,
        prior_from=dsp.COLD_START_PRIOR_FROM,
    )
    in_keys = {str(request.key) for request in in_requests}
    cold_keys = {str(request.key) for request in cold_requests}
    overlap = in_keys & cold_keys
    if overlap:
        raise ValueError(
            "in-corpus and fixture-cold key sets overlap: "
            f"{sorted(overlap)}"
        )
    for request in cold_requests:
        meta = cold_meta[request.key]
        entries_by_key[request.key] = _entry_payload(
            cold_priors[request.key],
            kind="fixture_cold",
            team_name=meta["team_name"],
            page_id=meta["page_id"],
            pre_debut_decision=meta["pre_debut_decision"],
            region_source=meta["region_source"],
        )
    entries_sorted = [
        entries_by_key[key] for key in sorted(entries_by_key)
    ]
    with_roster = sum(
        1 for meta in cold_meta.values() if meta["starters"]
    )
    anchor_only = len(cold_meta) - with_roster
    params_dict = dataclasses.asdict(params)
    params_dict["ascension_2025_event_ids"] = list(
        params_dict["ascension_2025_event_ids"]
    )
    computed_at = datetime.now(timezone.utc).replace(  # noqa: UP017
        tzinfo=None, microsecond=0
    ).isoformat(timespec="seconds")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": args.version,
        "computed_at": computed_at,
        "as_of": as_of_str,
        "dataset_max_date": _dataset_max_date(feature_matches),
        "prior_from": dsp.COLD_START_PRIOR_FROM,
        "params": params_dict,
        "tier2_built_at": compact.manifest.get("built_at"),
        "counts": {
            "in_corpus": len(in_requests),
            "fixture_cold": len(cold_requests),
            "fixture_cold_with_roster": with_roster,
            "fixture_cold_anchor_only": anchor_only,
        },
        "entries": entries_sorted,
    }
    dsp.write_cold_start_priors_artifact(out_path, payload)
    logger.info(
        "cold-start priors: in_corpus=%d fixture_cold=%d "
        "(with_roster=%d anchor_only=%d) as_of=%s",
        len(in_requests),
        len(cold_requests),
        with_roster,
        anchor_only,
        as_of_str,
    )
    for request in cold_requests:
        prior = cold_priors[request.key]
        meta = cold_meta[request.key]
        logger.info(
            "fixture-cold key=%s team=%s decision=%s region=%s "
            "source=%s n_v=%d prior=%.4f",
            prior.key,
            meta["team_name"],
            meta["pre_debut_decision"],
            prior.region,
            meta["region_source"],
            prior.n_valued,
            prior.prior,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
