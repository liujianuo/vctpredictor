"""Tests for the P7b presentation fixture corpus (schema + edge cases).

Loads the seven committed artifacts under
``tests/fixtures/presentation/`` (the six edge-case fixtures
``edge_off_season.json`` / ``edge_intervals_absent.json`` /
``edge_zero_backing.json`` / ``edge_unanimous_favourite.json`` /
``edge_low_coverage.json`` / ``edge_stale_generated_at.json`` and the
ordinary ``dev_artifact.json``), produced by
``tests/fixtures/presentation/generate_fixtures.py`` and covers, per
plan item 5:

- (i) **Schema validation** — every one of the seven files loads as
  JSON and passes ``presentation.contract.validate_artifact``;
- (ii) **Edge-case manifestation** — one assertion group per edge
  fixture asserting the *named* condition actually holds in the
  committed data (empty fixture list; every per-map interval null and
  ``intervals_present`` False; every per-map ``n_games_backing``
  zero; all ten ranked vetoes agreeing on the favourite; coverage
  mass below the documented low-coverage cutoff; ``generated_at``
  older than the documented staleness cutoff); and
- (iii) **Dev-artifact ordinary checks** — four fixtures, distinct
  team pairs, a Bo3 and a Bo5, and no fixture matching any of the six
  edge conditions.

The two literal thresholds are documented next to their assertions:
the low-coverage cutoff (0.5 — the golden and dev artifacts sit well
above it, so an accidental re-derivation into the thin-listing
regime fails loudly) and the staleness cutoff (30 days — the stale
artifact's fixed 2025-02-10 ``generated_at`` is ~1.5 years before the
2026 "now" the corpus is set in, so the assertion cannot flake
against wall-clock drift; only the *assertion* compares against
``datetime.now()``, never the fixture generation).

Test functions follow the repo's convention of a plain ``#`` comment
describing what is tested (no docstrings); the non-test helpers below
carry full docstrings.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from presentation import branding, contract, levels, metrics
from tests.fixtures.presentation import generate_fixtures

# The committed-corpus directory, resolved relative to this file so
# the module never depends on the process CWD.
_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "presentation"

# The seven committed artifacts in corpus order: the six edge cases
# then the ordinary dev artifact.
_ARTIFACT_NAMES = (
    "edge_off_season.json",
    "edge_intervals_absent.json",
    "edge_zero_backing.json",
    "edge_unanimous_favourite.json",
    "edge_low_coverage.json",
    "edge_stale_generated_at.json",
    "dev_artifact.json",
)

# The low-coverage cutoff the edge_low_coverage fixture must fall
# below (and the dev/golden artifacts must sit above): a listing whose
# summed veto_probability is under half is the "thin listing" display
# case §8's coverage_mass exists to flag. The committed fixture's mass
# is 0.16; the dev fixtures' masses are 0.63-0.80.
LOW_COVERAGE_CUTOFF = 0.5

# The staleness cutoff: an artifact whose generated_at is more than 30
# days before "now" at test-run time is stale display data. The stale
# fixture pins generated_at to 2025-02-10 (about 1.5 years before the
# corpus's 2026 "now"), so this comparison is never near the edge.
STALE_CUTOFF_DAYS = 30


def _load_artifact(name):
    """Load one committed corpus artifact from disk as JSON.

    Args:
        name: One of :data:`_ARTIFACT_NAMES` (e.g.
            ``"edge_off_season.json"``).

    Returns:
        The parsed artifact dict (the wire shape
            :func:`presentation.contract.validate_artifact` consumes).

    Raises:
        FileNotFoundError: If the named fixture file is missing from
            the corpus directory — propagated unchanged from
            ``Path.read_text``.
        json.JSONDecodeError: If the file is not valid JSON —
            propagated unchanged from ``json.loads``.
        OSError: If the file cannot be read — propagated unchanged.
    """
    path = _FIXTURE_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def _is_neutral_team(team):
    """Report whether a wire Team carries one of the neutral gray pairs.

    Args:
        team: One ``Team`` dict from an artifact fixture or result.

    Returns:
        ``True`` when ``team["color"]`` equals the neutral base pair
        (``#7a7a7a`` both themes) or the per-theme alternative pair
        (``#2e2e2e`` light / ``#d4d4d4`` dark), else ``False``.

    Raises:
        KeyError: If ``team`` lacks ``color`` or the color lacks a
            theme key.
    """
    neutral = {
        ("#7a7a7a", "#7a7a7a"),
        ("#2e2e2e", "#d4d4d4"),
    }
    color_pair = team["color"]
    if color_pair is None:
        return False
    return (color_pair["light"], color_pair["dark"]) in neutral


def _per_map_records(fixture):
    """Yield every per-map record of one wire fixture.

    Walks both places per-map records appear in the reshaped
    contract: the fixture's ``overall["per_map"]`` and every ranked
    entry's ``per_map`` (ranked entries may carry zero records, which
    simply contribute nothing).

    Args:
        fixture: One entry of an artifact's ``fixtures`` list.

    Yields:
        Each ``PerMap`` wire dict reachable under the fixture, in
        overall-then-ranked order.

    Raises:
        KeyError: Propagated unchanged from the subscripts if the
            fixture is not shaped like the wire contract (a committed
            fixture that failed schema validation would surface here).
    """
    yield from fixture["overall"]["per_map"]
    for entry in fixture["top_vetos"]:
        yield from entry["per_map"]


def test_all_seven_artifacts_validate_against_wire_schema():
    # (i) Every committed fixture file — the six edge cases and the
    # dev artifact — loads as JSON and satisfies the P1 wire schema
    # (validate_artifact returns None for a valid artifact).
    for name in _ARTIFACT_NAMES:
        artifact = _load_artifact(name)
        assert contract.validate_artifact(artifact) is None


def test_edge_off_season_has_no_fixtures():
    # (ii) Off-season: decision H's empty state — the artifact is
    # schema-valid (covered above) with an empty fixture list and no
    # intervals flag, the §5.3 "writes a valid artifact with fixtures
    # == []" case.
    artifact = _load_artifact("edge_off_season.json")
    assert artifact["fixtures"] == []
    assert artifact["intervals_present"] is False


def test_edge_intervals_absent_all_per_map_null():
    # (ii) Intervals absent: every per-map record across the fixture —
    # the overall result's and each ranked entry's — carries null
    # interval bands, and the D12 artifact-level flag is False (the
    # "bootstrap replicates never trained" soft-missing case, D19).
    artifact = _load_artifact("edge_intervals_absent.json")
    assert artifact["intervals_present"] is False
    records = [
        record
        for fixture in artifact["fixtures"]
        for record in _per_map_records(fixture)
    ]
    assert records, "expected at least one per-map record to scan"
    for record in records:
        assert record["interval_low"] is None
        assert record["interval_high"] is None


def test_edge_zero_backing_all_maps_zero_games():
    # (ii) Zero backing: some fixture in the artifact has a team where
    # every per-map record — overall and ranked alike — carries
    # n_games_backing == 0 (the weaker side has no as-of history).
    artifact = _load_artifact("edge_zero_backing.json")
    zero_backed_fixtures = [
        fixture
        for fixture in artifact["fixtures"]
        if all(
            record["n_games_backing"] == 0
            for record in _per_map_records(fixture)
        )
    ]
    assert zero_backed_fixtures
    for fixture in zero_backed_fixtures:
        for record in _per_map_records(fixture):
            assert record["n_games_backing"] == 0


def test_edge_unanimous_favourite_ten_agreeing_entries():
    # (ii) Unanimous favourite: the fixture's ten ranked vetoes all
    # put p_a_wins_series on the same side of 0.5 (the A side, like
    # the overall), so favorite_flips is False for all ten — §13's
    # "all ten ranked vetos agreeing" case, and the ten-entry count
    # matches the top_n=10 knob the corpus was generated with.
    artifact = _load_artifact("edge_unanimous_favourite.json")
    assert len(artifact["fixtures"]) == 1
    fixture = artifact["fixtures"][0]
    overall = fixture["overall"]["p_a_wins_series"]
    entries = fixture["top_vetos"]
    assert len(entries) == 10
    assert overall > 0.5
    for entry in entries:
        assert entry["p_a_wins_series"] > 0.5
        assert entry["favorite_flips"] is False


def test_edge_low_coverage_below_cutoff():
    # (ii) Low coverage: the fixture's coverage_mass falls below the
    # documented 0.5 cutoff (it is 0.16 in the committed file — the
    # golden artifact's 0.75 and the dev fixtures' 0.63-0.80 sit well
    # above it), the §8 "thin top-N listing" display case.
    artifact = _load_artifact("edge_low_coverage.json")
    for fixture in artifact["fixtures"]:
        assert fixture["coverage_mass"] < LOW_COVERAGE_CUTOFF


def test_edge_stale_generated_at_older_than_cutoff():
    # (ii) Stale generated_at: the artifact's fixed run stamp
    # (2025-02-10, about one full VCT season before the corpus's 2026
    # "now") is more than the documented 30 days before now at
    # test-run time. The cutoff comparison uses datetime.now() only
    # here — never in the fixture itself — and the fixed stamp is so
    # far in the past that the assertion cannot flake.
    artifact = _load_artifact("edge_stale_generated_at.json")
    generated_at = datetime.fromisoformat(artifact["generated_at"])
    utc = timezone.utc  # noqa: UP017
    now = datetime.now(utc).replace(tzinfo=None, microsecond=0)
    assert (now - generated_at).days > STALE_CUTOFF_DAYS


def test_dev_artifact_is_ordinary_and_diverse():
    # (iii) Dev artifact: three-to-four ordinary fixtures with
    # distinct team pairs, at least one Bo3 and one Bo5, populated
    # intervals on some maps (artifact-level intervals_present True),
    # and no fixture matching any of the six edge conditions.
    artifact = _load_artifact("dev_artifact.json")
    fixtures = artifact["fixtures"]
    assert 3 <= len(fixtures) <= 4
    # At least one Bo3 and one Bo5 among the fixtures.
    best_ofs = {fixture["best_of"] for fixture in fixtures}
    assert {"Bo3", "Bo5"} <= best_ofs
    # Distinct (team_a_id, team_b_id) pairs — the four synthetic
    # orgs pair up differently per fixture.
    pairs = [
        (fixture["team_a"]["id"], fixture["team_b"]["id"])
        for fixture in fixtures
    ]
    assert len(set(pairs)) == len(fixtures)
    # Not off-season (fixtures non-empty — the edge case above
    # asserts the opposite for its own artifact).
    assert fixtures
    # Not intervals-absent: the D12 flag is True and at least one
    # overall per-map record carries non-null interval bands.
    assert artifact["intervals_present"] is True
    assert any(
        record["interval_low"] is not None
        for fixture in fixtures
        for record in fixture["overall"]["per_map"]
    )
    # Not the stale artifact: dev generated_at is the fresh corpus run
    # stamp, strictly newer than the stale fixture's fixed past stamp
    # (compared against the literal, never wall-clock, so no flake).
    assert (
        artifact["generated_at"]
        > _load_artifact("edge_stale_generated_at.json")["generated_at"]
    )
    for fixture in fixtures:
        # Not unanimous: at least one ranked entry flips the overall
        # favourite (favorite_flips True somewhere).
        assert any(
            entry["favorite_flips"] for entry in fixture["top_vetos"]
        )
        # Not zero-backing: at least one per-map record carries a
        # positive n_games_backing.
        assert any(
            record["n_games_backing"] > 0
            for record in _per_map_records(fixture)
        )
        # Not low-coverage: every fixture's coverage_mass sits above
        # the documented 0.5 cutoff.
        assert fixture["coverage_mass"] > LOW_COVERAGE_CUTOFF


def test_all_fixtures_have_parallel_veto_sensitivity_vectors():
    # Guard against the 074/075 Bo5 band-length bug recurring (task 075 /
    # P15b decision 4): for every fixture in the seven corpus artifacts
    # AND the golden artifact, the five veto_sensitivity vector fields and
    # the overall series_probabilities must all share one length (Bo3 ->
    # 4, Bo5 -> 6). The frontend's ScorelineDistributionChart throws
    # "must be parallel to probabilities" when they disagree, which would
    # fail `next build` for a statically generated match page. This test
    # fails against the pre-fix corpus (dev 9102/9104 and golden 9002
    # carried length-4 bands against length-6 series vectors) and passes
    # only once the builder sizes the bands to the series length.
    artifact_paths = [_FIXTURE_DIR / name for name in _ARTIFACT_NAMES]
    artifact_paths.append(
        Path(__file__).parent / "fixtures" / "export_golden_artifact.json"
    )
    for path in artifact_paths:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        for fixture in artifact["fixtures"]:
            sensitivity = fixture["overall"]["veto_sensitivity"]
            if sensitivity is None:
                continue
            series_len = len(fixture["overall"]["series_probabilities"])
            vectors = {
                "unweighted_band_low": sensitivity["unweighted_band_low"],
                "unweighted_band_high": sensitivity["unweighted_band_high"],
                "band_widths": sensitivity["band_widths"],
                "weighted_mean": sensitivity["weighted_mean"],
                "weighted_variance": sensitivity["weighted_variance"],
            }
            for name, vector in vectors.items():
                assert len(vector) == series_len, (
                    f"{path.name} {fixture['match_id']} {name} length "
                    f"{len(vector)} != series_probabilities length "
                    f"{series_len}"
                )


def test_metrics_block_populated_only_in_dev_artifact():
    # P21b D8: dev_artifact carries a validated, generator-authored
    # metrics block; every edge fixture keeps the {} empty state.
    for name in _ARTIFACT_NAMES:
        artifact = _load_artifact(name)
        if name == "dev_artifact.json":
            metrics.validate_metrics_summary(artifact["metrics"])
            assert (
                artifact["metrics"]
                == generate_fixtures.dev_metrics_summary()
            )
        else:
            assert artifact["metrics"] == {}


def test_every_artifact_has_contract_version_7_and_display_levels():
    # task 132 (v7): every committed corpus artifact carries
    # contract_version 7 and the module's display_levels thresholds.
    assert contract.CONTRACT_VERSION == 7
    for name in _ARTIFACT_NAMES:
        artifact = _load_artifact(name)
        assert artifact["contract_version"] == contract.CONTRACT_VERSION
        assert artifact["display_levels"] == levels.display_levels()


def test_every_fixture_has_upcoming_status():
    # P33: every record in the fixtures array is tagged upcoming.
    for name in _ARTIFACT_NAMES:
        artifact = _load_artifact(name)
        for fixture in artifact["fixtures"]:
            assert fixture["status"] == "upcoming"


def test_every_result_has_completed_status():
    # P33: every record in the results array is tagged completed.
    for name in _ARTIFACT_NAMES:
        artifact = _load_artifact(name)
        for record in artifact["results"]:
            assert record["status"] == "completed"


def test_dev_artifact_has_results_with_and_without_forecast():
    # P33: the dev artifact carries at least one result with a frozen
    # forecast and at least one no-forecast result (never dropped).
    artifact = _load_artifact("dev_artifact.json")
    result_records = artifact["results"]
    assert any(r["forecast"] is not None for r in result_records)
    assert any(r["forecast"] is None for r in result_records)


def test_placeholder_artifact_is_byte_identical_to_dev_artifact():
    # P33: web/src/data/placeholder-artifact.json stays a byte-identical
    # copy of the regenerated dev_artifact.json.
    dev = _FIXTURE_DIR / "dev_artifact.json"
    placeholder = (
        Path(__file__).resolve().parent.parent
        / "web"
        / "src"
        / "data"
        / "placeholder-artifact.json"
    )
    assert placeholder.read_bytes() == dev.read_bytes()


def test_dev_artifact_identity_conditions():
    # P39b D12: the dev artifact covers two brand colours with no clash,
    # a rule-2/3 secondary resolution, a rule-4 neutral, a colourless
    # team, and a null tag; all logos are null (logo_root=None).
    artifact = _load_artifact("dev_artifact.json")
    records = artifact["fixtures"] + artifact["results"]
    teams_by_id = {
        team["id"]: team
        for record in records
        for team in (record["team_a"], record["team_b"])
    }
    assert any(
        not _is_neutral_team(record["team_a"])
        and not _is_neutral_team(record["team_b"])
        and branding.palette_delta(
            record["team_a"]["color"], record["team_b"]["color"]
        )
        >= branding.CLASH_DELTA_E
        for record in records
    )
    secondary_light, secondary_dark = branding.theme_pair("#d70035")
    primary_light, primary_dark = branding.theme_pair("#eaba00")
    assert teams_by_id["104"]["color"] == {
        "light": secondary_light,
        "dark": secondary_dark,
    }
    assert teams_by_id["104"]["color"] != {
        "light": primary_light,
        "dark": primary_dark,
    }
    assert any(
        _is_neutral_team(record["team_a"])
        != _is_neutral_team(record["team_b"])
        for record in records
    )
    assert teams_by_id["107"]["color"] is not None
    assert _is_neutral_team(teams_by_id["107"])
    assert any(
        team["tag"] is None for team in teams_by_id.values()
    )
    assert all(
        team["logo"] is None for team in teams_by_id.values()
    )


def test_edge_artifacts_have_unbranded_null_identity():
    # P39b D12: the six edge files stay unbranded (tag/logo/color null
    # on every team), preserving the P40 null-path fixtures.
    edge_names = [
        name for name in _ARTIFACT_NAMES if name != "dev_artifact.json"
    ]
    for name in edge_names:
        artifact = _load_artifact(name)
        for record in artifact["fixtures"] + artifact["results"]:
            for side in ("team_a", "team_b"):
                team = record[side]
                assert team["tag"] is None
                assert team["logo"] is None
                assert team["color"] is None


def test_dev_artifact_has_event_index_and_next_home_window():
    # P41a D13: dev has >=1 event of each status, >=1 resolved and >=1
    # unresolved event, and home.mode == "next".
    artifact = _load_artifact("dev_artifact.json")
    statuses = {event["status"] for event in artifact["events"]}
    assert statuses == {"current", "upcoming", "completed"}
    assert any(event["event_id"] is not None
               for event in artifact["events"])
    assert any(event["event_id"] is None for event in artifact["events"])
    assert artifact["home"]["mode"] == "next"
    fixture_ids = {f["match_id"] for f in artifact["fixtures"]}
    assert set(artifact["home"]["match_ids"]) <= fixture_ids


def test_edge_off_season_has_empty_events_and_home():
    # P41a D13: the off-season artifact lists no events and an empty
    # home window.
    artifact = _load_artifact("edge_off_season.json")
    assert artifact["events"] == []
    assert artifact["home"]["mode"] == "empty"
    assert artifact["home"]["match_ids"] == []


def test_edge_artifacts_use_fallback_event_keys():
    # The edge files pass no catalog, so every event key is an n-
    # fallback key and every record resolves against its event entry.
    for name in _ARTIFACT_NAMES:
        if name in ("dev_artifact.json", "edge_off_season.json"):
            continue
        artifact = _load_artifact(name)
        keys = {event["key"] for event in artifact["events"]}
        assert keys
        assert all(key.startswith("n-") for key in keys)
        for record in artifact["fixtures"]:
            assert record["event_key"] in keys
        for record in artifact["results"]:
            assert record["event_key"] in keys


def test_dev_artifact_covers_all_three_data_backing_levels():
    # The dev artifact covers solid, limited and no_history fixtures and
    # its forecast-carrying results are solid; every dev fixture is
    # veto_impact high (mean_band_width 0.2).
    artifact = _load_artifact("dev_artifact.json")
    fixtures = {f["match_id"]: f for f in artifact["fixtures"]}
    assert fixtures["9101"]["data_backing"]["level"] == "solid"
    assert fixtures["9102"]["data_backing"]["level"] == "limited"
    assert fixtures["9103"]["data_backing"]["level"] == "no_history"
    assert fixtures["9104"]["data_backing"]["level"] == "solid"
    assert {
        f["veto_impact"] for f in artifact["fixtures"]
    } == {"high"}
    for record in artifact["results"]:
        if record["forecast"] is not None:
            assert record["forecast"]["data_backing"]["level"] == "solid"
            assert record["forecast"]["veto_impact"] == "high"


def test_edge_artifacts_have_null_data_backing():
    # Edge files pass team_history=None, so their fixtures have null
    # data_backing (the not-computed path).
    null_files = 0
    for name in _ARTIFACT_NAMES:
        if name == "dev_artifact.json":
            continue
        artifact = _load_artifact(name)
        for fixture in artifact["fixtures"]:
            assert fixture["data_backing"] is None
            null_files += 1
    assert null_files >= 1
