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

This is how the v5/v6/v7 migrations regenerate ``data/v1``
predictions without re-running the export (as-of-dependent features
would move the forecasts), and how future override edits are reflected
in the committed artifact.

**Opt-in ``--metrics`` flag (D11, task 133).** When ``--metrics`` is
passed, the artifact's ``metrics`` block is replaced with the committed
``<tables-dir>/<dataset_version>/metrics_summary.json`` (loaded and
validated via :func:`presentation.metrics.load_metrics_summary`). A
missing summary raises ``FileNotFoundError`` naming the path; the
summary's optional ``map_model_form`` must equal the live
``model_form.json`` sidecar's ``model_form.name`` in the same tables
version directory (or both be absent), else ``ValueError`` naming both.
Without the flag behaviour is byte-identical to before (the ``metrics``
block is never touched).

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

from drivers import evaluate
from drivers import export_predictions as ep
from presentation import branding, contract, events, levels, metrics

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the rebrand_artifact.py command line.

    Args:
        argv: The argument list to parse; ``None`` means
            ``sys.argv[1:]``. Passed explicitly so tests can exercise
            the flags without touching ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with seven attributes:
        ``output_dir`` (``str``, default ``"data"``),
        ``site_version`` (``str``, default ``"v1"``),
        ``tables_dir`` (``str``, default ``"data"``, the parent of the
        dataset-version tables), ``branding_overrides`` (``str``,
        default
        :data:`drivers.export_predictions.DEFAULT_BRANDING_OVERRIDES`),
        ``logo_root`` (``str``, default
        :data:`drivers.export_predictions.DEFAULT_LOGO_ROOT`),
        ``tracked_events`` (``str``, default
        :data:`drivers.export_predictions.DEFAULT_TRACKED_EVENTS`), and
        ``metrics`` (``bool``, default ``False``; set by ``--metrics``,
        which re-embeds the committed metrics summary).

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
    parser.add_argument(
        "--metrics",
        action="store_true",
        default=False,
        dest="metrics",
        help=(
            "re-embed the committed <tables-dir>/<dataset_version>/"
            "metrics_summary.json into the artifact's metrics block "
            "(fails loudly on a missing summary or a model-form "
            "mismatch; default: leave metrics untouched)"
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
    yield null data backing; the dataset version's
    ``pre_debut_identities.json`` is loaded fail-soft and passed to
    :func:`drivers.export_predictions.make_team_history` when present),
    sets ``display_levels`` to
    :func:`presentation.levels.display_levels` and ``contract_version``
    to :data:`presentation.contract.CONTRACT_VERSION`, and writes the
    artifact atomically via
    :func:`drivers.export_predictions.write_artifact`. No other key is
    modified and a second run is byte-identical. With ``--metrics``, the
    artifact's ``metrics`` block is replaced by the committed summary
    under ``--tables-dir/<dataset_version>/metrics_summary.json``
    (validated, with the summary's ``map_model_form`` checked against
    the live ``model_form.json`` sidecar in that same tables version
    directory) before the atomic write.

    Args:
        argv: The argument list to parse (see :func:`parse_args`);
            ``None`` means ``sys.argv[1:]``.

    Returns:
        ``0`` on success.

    Raises:
        FileNotFoundError: If ``predictions.json`` does not exist
            (propagated from ``Path.read_text``), or if ``--metrics``
            is set and the summary file
            ``<tables-dir>/<dataset_version>/metrics_summary.json`` does
            not exist (message names the path).
        json.JSONDecodeError: If ``predictions.json`` is not valid JSON
            (a ``ValueError`` subclass).
        ValueError: If the JSON top level is not an object, or if a
            record's ``mean_band_width`` is malformed (propagated from
            :func:`presentation.levels.apply_display_levels`); or, with
            ``--metrics``, if the summary is malformed (propagated from
            :func:`presentation.metrics.load_metrics_summary`) or its
            ``map_model_form`` differs from the live sidecar's model
            form name (message names both), or if the sidecar exists
            but fails validation (propagated from
            :func:`drivers.evaluate.load_model_form_artifact`).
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
    if args.metrics:
        tables_root = Path(args.tables_dir)
        dataset_version = artifact["dataset_version"]
        summary_path = (
            tables_root
            / dataset_version
            / metrics.SUMMARY_FILENAME
        )
        summary = metrics.load_metrics_summary(summary_path)
        if summary is None:
            raise FileNotFoundError(
                f"metrics summary {summary_path} is missing; run "
                "`python -m drivers.summarize_metrics` first"
            )
        form_artifact = evaluate.load_model_form_artifact(
            tables_root, dataset_version
        )
        live_form = (
            None
            if form_artifact is None
            else form_artifact["model_form"]["name"]
        )
        summary_form = summary.get("map_model_form")
        if summary_form != live_form:
            raise ValueError(
                "metrics summary describes model form "
                f"{summary_form!r} but the live sidecar model form is "
                f"{live_form!r}"
            )
        artifact["metrics"] = summary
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
    pre_debut_path = (
        Path(args.tables_dir)
        / artifact["dataset_version"]
        / ep.PRE_DEBUT_IDENTITIES_FILENAME
    )
    pre_debut_entries = ep.load_pre_debut_entries_soft(pre_debut_path)
    team_history = ep.make_team_history(
        Path(args.tables_dir),
        artifact["dataset_version"],
        pre_debut_entries=pre_debut_entries,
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
