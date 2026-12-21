"""Re-apply team identity to an existing artifact (P39b, contract v5).

Reads ``<output-dir>/<site-version>/predictions.json``, re-applies the
team identities (the same :mod:`presentation.branding` loader and pass
the export uses, with the same ``--branding-overrides`` / ``--logo-root``
defaults), sets ``contract_version`` to
:data:`presentation.contract.CONTRACT_VERSION`, and writes the result
atomically through :func:`drivers.export_predictions.write_artifact`
(validate + atomic replace). Nothing else is touched, so predictions
stay byte-identical apart from the team identity fields and the
contract version; a second run is byte-identical (idempotent).

This is how the v5 migration regenerates ``data/v1/predictions.json``
without re-running the export (as-of-dependent features would move the
forecasts), and how future override edits are reflected in the
committed artifact.

Exit behaviour: :func:`main` returns ``0`` on success; a missing
``predictions.json`` propagates ``FileNotFoundError`` (nonzero exit)
and a non-object JSON top level raises ``ValueError``. Branding data
problems remain fail-soft via :mod:`presentation.branding`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from drivers import export_predictions as ep
from presentation import branding, contract

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the rebrand_artifact.py command line.

    Args:
        argv: The argument list to parse; ``None`` means
            ``sys.argv[1:]``. Passed explicitly so tests can exercise
            the flags without touching ``sys.argv``.

    Returns:
        An ``argparse.Namespace`` with four attributes:
        ``output_dir`` (``str``, default ``"data"``),
        ``site_version`` (``str``, default ``"v1"``),
        ``branding_overrides`` (``str``, default
        :data:`drivers.export_predictions.DEFAULT_BRANDING_OVERRIDES`)
        and ``logo_root`` (``str``, default
        :data:`drivers.export_predictions.DEFAULT_LOGO_ROOT`).

    Raises:
        SystemExit: On invalid arguments (argparse's standard
            behaviour).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Re-apply team identity (tag/logo/colour) and bump "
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Re-apply team identity to the artifact at the given path.

    Reads ``<output-dir>/<site-version>/predictions.json``, loads the
    site's ``team_branding.json`` and the overrides file fail-soft,
    brands both ``fixtures`` and ``results`` via
    :func:`presentation.branding.apply_identities`, sets
    ``contract_version`` to :data:`presentation.contract.CONTRACT_VERSION`,
    and writes the artifact atomically via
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
    artifact["contract_version"] = contract.CONTRACT_VERSION
    artifact["fixtures"] = new_fixtures
    artifact["results"] = new_results
    ep.write_artifact(artifact, artifact_path)
    logger.info(
        "rebranded %s (%s/%s): fixtures=%d results=%d "
        "branded_teams=%d neutral_teams=%d colour_clashes=%d",
        artifact_path,
        args.output_dir,
        args.site_version,
        len(new_fixtures),
        len(new_results),
        stats["branded"],
        stats["neutral"],
        stats["clashes"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
