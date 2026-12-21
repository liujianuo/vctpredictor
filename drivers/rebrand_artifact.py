"""Re-derive display-only artifact fields (P39b/P41a, contract v6).

Reads ``<output-dir>/<site-version>/predictions.json``, re-applies the
team identities (the same :mod:`presentation.branding` loader and pass
the export uses, with the same ``--branding-overrides`` / ``--logo-root``
defaults), then re-derives the v6 display-only event index and home
window (:func:`presentation.events.apply_event_index` with the catalog
built from ``--tracked-events`` plus the artifact's dataset-version
config scope) using **the artifact's own ``generated_at``** (never the
current time), and sets ``contract_version`` to
:data:`presentation.contract.CONTRACT_VERSION`. Writes the result
atomically through :func:`drivers.export_predictions.write_artifact`
(validate + atomic replace). Nothing else is touched, so predictions
stay byte-identical apart from the display-only fields (team identity,
event identity, ``in_home_window``), the derived ``events``/``home``
objects and the contract version; a second run is byte-identical
(idempotent).

This is how the v5/v6 migrations regenerate ``data/v1/predictions.json``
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
from presentation import branding, contract, events

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the rebrand_artifact.py command line.

    Args:
        argv: The argument list to parse; ``None`` means
            ``sys.argv[1:]``. Passed explicitly so tests can exercise
            the flags without touching ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with five attributes:
        ``output_dir`` (``str``, default ``"data"``),
        ``site_version`` (``str``, default ``"v1"``),
        ``branding_overrides`` (``str``, default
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
            "event identity, in_home_window, events, home) and bump "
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
    :func:`presentation.branding.apply_identities`, sets
    ``contract_version`` to :data:`presentation.contract.CONTRACT_VERSION`,
    re-derives the v6 display-only event index and home window with the
    artifact's own ``generated_at`` via
    :func:`presentation.events.apply_event_index` (catalog from
    ``--tracked-events`` plus the dataset version's config scope), and
    writes the artifact atomically via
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
        ValueError: If the JSON top level is not an object.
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
    artifact["contract_version"] = contract.CONTRACT_VERSION
    artifact["fixtures"] = indexed_fixtures
    artifact["results"] = indexed_results
    artifact["events"] = event_list
    artifact["home"] = home
    ep.write_artifact(artifact, artifact_path)
    logger.info(
        "rebranded %s (%s/%s): fixtures=%d results=%d "
        "branded_teams=%d neutral_teams=%d colour_clashes=%d "
        "events=%d events_current=%d events_upcoming=%d "
        "events_completed=%d events_unresolved=%d home_mode=%s "
        "home_fixtures=%d",
        artifact_path,
        args.output_dir,
        args.site_version,
        len(indexed_fixtures),
        len(indexed_results),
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
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
