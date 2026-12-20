"""Deploy-config structural tests for the P24 Vercel setup (task 082).

The config is JSON/JSON-ish text plus the workflow env, and there is no
Vercel CLI here, so these tests parse the checked-in files with the stdlib
and pin the deploy contract: one `build:live` entry point shared by
Vercel, P23's scheduled gate and local dev, the Node version parity, and
the absence of a public fabricated-artifact copy.
"""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB = REPO_ROOT / "web"
VERCEL_JSON = WEB / "vercel.json"
PACKAGE_JSON = WEB / "package.json"
NEXT_CONFIG = WEB / "next.config.ts"
REFRESH_YML = REPO_ROOT / ".github" / "workflows" / "refresh.yml"
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_json(path):
    """Parse and return a JSON file's contents.

    Args:
        path: The JSON file path.

    Returns:
        The parsed JSON value.

    Raises:
        FileNotFoundError: If ``path`` is missing.
        json.JSONDecodeError: If ``path`` is not valid JSON.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def _site_version_from_workflow(path=None):
    """Extract the ``SITE_VERSION`` value from a workflow file.

    Falls back to the ``DATASET_VERSION`` value when the workflow has no
    ``SITE_VERSION`` line, so the check also passes on the pre-switch v1
    workflow restored by the documented rollback.

    Args:
        path: Optional workflow path; defaults to ``REFRESH_YML``.

    Returns:
        The site directory name (e.g. ``"v1"``).

    Raises:
        FileNotFoundError: If the workflow file is missing.
        AssertionError: If neither a ``SITE_VERSION:`` nor a
            ``DATASET_VERSION:`` line is found.
    """
    workflow_path = REFRESH_YML if path is None else path
    text = workflow_path.read_text(encoding="utf-8")
    for key in ("SITE_VERSION", "DATASET_VERSION"):
        pattern = rf"^\s*{key}:\s*(\S+)\s*$"
        match = re.search(pattern, text, re.MULTILINE)
        if match is not None:
            return match.group(1)
    raise AssertionError(
        "SITE_VERSION and DATASET_VERSION not found in refresh.yml"
    )


def test_vercel_json_shape():
    # (a) web/vercel.json is valid JSON with the Next.js preset, the shared
    # build:live command, npm ci, the P25 headers array, and no
    # env/outputDirectory override (D5: the artifact path must come from
    # the repo, not the dashboard).
    config = _load_json(VERCEL_JSON)
    assert config["framework"] == "nextjs"
    assert config["buildCommand"] == "npm run build:live"
    assert config["installCommand"] == "npm ci"
    assert "headers" in config
    assert isinstance(config["headers"], list)
    assert "env" not in config
    assert "build.env" not in config
    assert "outputDirectory" not in config


def test_build_live_scripts_point_at_real_artifact():
    # (b) build:live and dev:live both read ../data/<v>/predictions.json via
    # the env var, with the same <v> in both scripts.
    pkg = _load_json(PACKAGE_JSON)
    build_live = pkg["scripts"]["build:live"]
    dev_live = pkg["scripts"]["dev:live"]
    pattern = (
        r"^PRESENTATION_ARTIFACT_PATH=\.\./data/(?P<v>[^/]+)/"
        r"predictions\.json next build$"
    )
    match = re.match(pattern, build_live)
    assert match is not None, f"build:live = {build_live!r}"
    version = match.group("v")
    dev_pattern = (
        r"^PRESENTATION_ARTIFACT_PATH=\.\./data/"
        + re.escape(version)
        + r"/predictions\.json next dev$"
    )
    assert re.match(dev_pattern, dev_live), f"dev:live = {dev_live!r}"


def test_build_live_version_matches_workflow():
    # (c) P38 D1: the site directory hard-coded in build:live equals the
    # workflow's SITE_VERSION (the dataset version is world, exported to
    # the site directory v1), so the scheduled gate and Vercel cannot drift.
    pkg = _load_json(PACKAGE_JSON)
    build_live = pkg["scripts"]["build:live"]
    match = re.search(
        r"PRESENTATION_ARTIFACT_PATH=\.\./data/([^/]+)/", build_live
    )
    assert match is not None
    assert match.group(1) == _site_version_from_workflow()
    assert _site_version_from_workflow() == "v1"


def test_site_version_falls_back_to_dataset_version(tmp_path):
    # Rollback (D11) restores the v1 workflow, which has DATASET_VERSION v1
    # and no SITE_VERSION line; the fallback must still return "v1".
    workflow = tmp_path / "refresh.yml"
    workflow.write_text(
        "env:\n  DATASET_VERSION: v1\n", encoding="utf-8"
    )
    assert _site_version_from_workflow(workflow) == "v1"


def test_node_version_parity():
    # (d) web/package.json pins Node 22.x, matching both workflows' Node 22.
    pkg = _load_json(PACKAGE_JSON)
    assert pkg["engines"]["node"] == "22.x"
    for workflow in (REFRESH_YML, CI_YML):
        text = workflow.read_text(encoding="utf-8")
        assert 'node-version: "22"' in text


def test_no_public_json_artifact():
    # (e) The fabricated placeholder no longer lives under public/, so no
    # deploy serves a .json there (D3).
    assert not (WEB / "public" / "data").exists()
    json_files = list((WEB / "public").rglob("*.json"))
    assert json_files == []


def test_header_rules():
    # (P25 D7) the two header rules: immutable _next/static assets, then
    # revalidate-now plus the three security headers for HTML/everything
    # else.
    config = _load_json(VERCEL_JSON)
    headers = config["headers"]
    assert len(headers) == 2

    static = headers[0]
    assert static["source"] == "/_next/static/(.*)"
    static_kv = {h["key"]: h["value"] for h in static["headers"]}
    assert static_kv == {
        "Cache-Control": "public, max-age=31536000, immutable",
    }

    html = headers[1]
    assert html["source"] == "/((?!_next/static/).*)"
    html_kv = {h["key"]: h["value"] for h in html["headers"]}
    assert html_kv["Cache-Control"] == "public, max-age=0, must-revalidate"
    assert html_kv["X-Content-Type-Options"] == "nosniff"
    assert html_kv["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert html_kv["X-Frame-Options"] == "DENY"


def test_html_header_source_excludes_next_static():
    # (P25 D7) the negative lookahead keeps the two Cache-Control rules
    # disjoint: the HTML rule never matches a _next/static asset path.
    config = _load_json(VERCEL_JSON)
    html_source = config["headers"][1]["source"]
    assert re.fullmatch(html_source, "/_next/static/x.js") is None
    assert re.fullmatch(html_source, "/match/9101/") is not None


def test_next_config_still_exports_static():
    # (f) The static-export contract is unchanged by the deploy work.
    text = NEXT_CONFIG.read_text(encoding="utf-8")
    assert re.search(r'output:\s*"export"', text) is not None
