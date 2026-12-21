"""Re-derive display-only artifact fields (P39b/P41a/P43/P44, v7).

Reads ``<output-dir>/<site-version>/predictions.json``, re-applies the
team identities (the same :mod:`presentation.branding` loader and pass
the export uses, with the same ``--branding-overrides`` / ``--logo-root``
defaults), then re-derives the v6 display-only event index and home
window (:func:`presentation.events.apply_event_index` with the catalog
built from ``--tracked-events`` plus the artifact's dataset-version
config scope) and the v7 ``data_backing`` / ``veto_impact`` levels
(:func:`presentation.levels.apply_display_levels`, using the tables
under ``--tables-dir/<dataset_version>``), all using **the artifact's
own ``generated_at``** (never the current time). It sets
``display_levels`` from :func:`presentation.levels.display_levels` and
``contract_version`` to
:data:`presentation.contract.CONTRACT_VERSION`. Writes the result
atomically through :func:`drivers.export_predictions.write_artifact`
(validate + atomic replace). Nothing else is touched, so predictions
stay byte-identical apart from the display-only fields (team identity,
event identity, ``in_home_window``, ``data_backing``, ``veto_impact``,
``display_levels``), the derived ``events``/``home`` objects and the
contract version; a second run is byte-identical (idempotent).

This is how the v5/v6/v7 migrations regenerate ``data/v1/predictions.json``
without re-running the export (as-of-dependent features would move the
forecasts), and how future override edits are reflected in the
committed artifact.

Exit behaviour: :func:`main` returns ``0`` on success; a missing
``predictions.json`` propagates ``FileNotFoundError`` (nonzero exit)
and a non-object JSON top level raises ``ValueError``. Branding and
event-registry data problems remain fail-soft.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from drivers import export_predictions as ep
from presentation import branding, contract, events, levels

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the rebrand_artifact.py command line.

    Args:
        argv: The argument list to parse; ``None`` means
            ``sys.argv[1:]``. Passed explicitly so tests can exercise
            the flags without touching ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with six attributes:
        ``output_dir`` (``str``, default ``"data"``),
        ``site_version`` (``str``, default ``"v1"``),
        ``tables_dir`` (``str``, default ``"data"``, the parent of the
        dataset-version tables), ``branding_overrides`` (``str``,
        default
        :data:`drivers.export_predictions.DEFAULT_BRANDING_OVERRIDES`),
        ``logo_root`` (``str``, default
        :data:`drivers.export_predictions.DEFAULT_LOGO_ROOT`) and
        ``tracked_events`` (``str``, default
        :data:`drivers.export_predictions.DEFAULT_TRACKED_EVENTS`).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behaviour).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Re-derive display-only artifact fields (team identity, "
            "event identity, in_home_window, events, home, "
            "data_backing, veto_impact, display_levels) and bump "
            "contract_version on an existing presentation artifact "
            "without changing forecasts."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help=(
            "parent directory the site-version subdirectory lives "
            "under (default: data)"
        ),
    )
    parser.add_argument(
        "--site-version",
        default="v1",
        help=(
            "site directory holding predictions.json and "
            "team_branding.json (default: v1)"
        ),
    )
    parser.add_argument(
        "--tables-dir",
        default="data",
        help=(
            "parent directory holding the dataset-version tables under "
            "<tables-dir>/<dataset_version> (default: data)"
        ),
    )
    parser.add_argument(
        "--branding-overrides",
        default=str(ep.DEFAULT_BRANDING_OVERRIDES),
        help=(
            "hand-edited team identity overrides file "
            "(default: <repo>/team_branding_overrides.json)"
        ),
    )
    parser.add_argument(
        "--logo-root",
        default=str(ep.DEFAULT_LOGO_ROOT),
        help=(
            "site public root holding logos/<id>.png "
            "(default: <repo>/web/public)"
        ),
    )
    parser.add_argument(
        "--tracked-events",
        default=str(ep.DEFAULT_TRACKED_EVENTS),
        help=(
            "event registry JSON read fail-soft for display metadata "
            "(default: <repo>/tracked_events.json; P41a)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Re-apply team identity to the artifact at the given path.

    Reads ``<output-dir>/<site-version>/predictions.json``, loads the
    site's ``team_branding.json`` and the overrides file fail-soft,
    brands both ``fixtures`` and ``results`` via
    :func:`presentation.branding.apply_identities`, re-derives the v6
    display-only event index and home window with the artifact's own
    ``generated_at`` via
    :func:`presentation.events.apply_event_index` (catalog from
    ``--tracked-events`` plus the dataset version's config scope), then
    re-derives the v7 ``data_backing`` / ``veto_impact`` levels via
    :func:`presentation.levels.apply_display_levels` from the tables
    under ``--tables-dir/<dataset_version>`` (fail-soft: missing tables
    yield null data backing), sets ``display_levels`` to
    :func:`presentation.levels.display_levels` and ``contract_version``
    to :data:`presentation.contract.CONTRACT_VERSION`, and writes the
    artifact atomically via
    :func:`drivers.export_predictions.write_artifact`. No other key is
    modified and a second run is byte-identical.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` on success.

    Raises:
        FileNotFoundError: If ``predictions.json`` does not exist
            (propagated from ``Path.read_text``).
        json.JSONDecodeError: If ``predictions.json`` is not valid JSON
            (a ``ValueError`` subclass).
        ValueError: If the JSON top level is not an object, or if a
            record's ``mean_band_width`` is malformed (propagated from
            :func:`presentation.levels.apply_display_levels`).
        jsonschema.exceptions.ValidationError: If the branded artifact
            fails schema validation (propagated from
            :func:`drivers.export_predictions.write_artifact`).
        OSError: If the artifact cannot be read or written.
        TypeError: If the artifact is not JSON-serializable
            (propagated from ``json.dumps``).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    version_dir = Path(args.output_dir) / args.site_version
    artifact_path = version_dir / ep.ARTIFACT_FILENAME
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    if not isinstance(artifact, dict):
        raise ValueError(  # noqa: TRY004
            f"{artifact_path} top level must be a JSON object"
        )
    branding_doc = branding.load_branding_doc(
        version_dir / ep.BRANDING_FILENAME
    )
    overrides_doc = branding.load_overrides_doc(args.branding_overrides)
    identities = branding.build_identities(
        branding_doc,
        overrides_doc,
        logo_root=Path(args.logo_root),
    )
    fixtures = artifact.get("fixtures", [])
    results = artifact.get("results", [])
    new_fixtures, new_results, stats = branding.apply_identities(
        fixtures, results, identities
    )
    catalog = ep.load_event_catalog(
        args.tracked_events, artifact["dataset_version"]
    )
    indexed_fixtures, indexed_results, event_list, home, event_stats = (
        events.apply_event_index(
            new_fixtures,
            new_results,
            generated_at=artifact["generated_at"],
            catalog=catalog,
        )
    )
    team_history = ep.make_team_history(
        Path(args.tables_dir), artifact["dataset_version"]
    )
    leveled_fixtures, leveled_results, level_stats = (
        levels.apply_display_levels(
            indexed_fixtures,
            indexed_results,
            generated_at=artifact["generated_at"],
            team_history=team_history,
        )
    )
    artifact["contract_version"] = contract.CONTRACT_VERSION
    artifact["fixtures"] = leveled_fixtures
    artifact["results"] = leveled_results
    artifact["events"] = event_list
    artifact["home"] = home
    artifact["display_levels"] = levels.display_levels()
    ep.write_artifact(artifact, artifact_path)
    logger.info(
        "rebranded %s (%s/%s): fixtures=%d results=%d "
        "branded_teams=%d neutral_teams=%d colour_clashes=%d "
        "events=%d events_current=%d events_upcoming=%d "
        "events_completed=%d events_unresolved=%d home_mode=%s "
        "home_fixtures=%d backing_solid=%d backing_limited=%d "
        "backing_no_history=%d backing_null=%d veto_low=%d "
        "veto_moderate=%d veto_high=%d",
        artifact_path,
        args.output_dir,
        args.site_version,
        len(leveled_fixtures),
        len(leveled_results),
        stats["branded"],
        stats["neutral"],
        stats["clashes"],
        event_stats["events"],
        event_stats["current"],
        event_stats["upcoming"],
        event_stats["completed"],
        event_stats["unresolved"],
        event_stats["home_mode"],
        event_stats["home_fixtures"],
        level_stats["backing_solid"],
        level_stats["backing_limited"],
        level_stats["backing_no_history"],
        level_stats["backing_null"],
        level_stats["veto_low"],
        level_stats["veto_moderate"],
        level_stats["veto_high"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
