"""Fast synthetic tests for the cold-start prior assembly (M55c1).

Covers the as-of strictness contract (rows dated exactly at or after
``t_k`` never move any prior component), the D2 debut-set rule
(including an identity-split key), first-map-roster starters, cohort
selection (excluding debut and late keys), tier-2 null/tied map
dropping and counting, and determinism.
"""

from __future__ import annotations

import pandas as pd
import pytest

from drivers import cold_start_priors as dsp
from drivers import tier2_data
from features import cold_start_prior as csp

T_K = "2026-08-05T10:00:00"
PRIOR_FROM = "2026-07-01"

_MATCH_COLS = [
    "match_id", "date", "team1_id", "team2_id", "team1_name",
    "team2_name", "status", "region",
]
_MAP_COLS = [
    "match_id", "map_index", "team1_score", "team2_score", "winner",
]
_PMS_COLS = ["match_id", "map_index", "player_id", "team_name"]
_T2_MATCH_COLS = [
    "match_id", "event_id", "date", "region", "team1_id", "team1_name",
    "team2_id", "team2_name",
]
_T2_MAP_COLS = ["match_id", "map_index", "team1_score", "team2_score"]
_T2_ROSTER_COLS = ["match_id", "team_id", "player_id"]


def _league_match(match_id, date, t1, t2, t1_name, t2_name,
                  region="emea", n_maps=3):
    """Build one world match row and its ``n_maps`` finished map rows.

    Args:
        match_id: The match id.
        date: The ISO date string.
        t1: Team 1's feature key.
        t2: Team 2's feature key.
        t1_name: Team 1's display name.
        t2_name: Team 2's display name.
        region: The match region label.
        n_maps: Number of finished maps to emit (team 1 wins each
            13-8).

    Returns:
        A ``(match_row, map_rows)`` tuple.

    Raises:
        Nothing.
    """
    match_row = {
        "match_id": match_id, "date": date, "team1_id": t1,
        "team2_id": t2, "team1_name": t1_name, "team2_name": t2_name,
        "status": "completed", "region": region,
    }
    map_rows = [
        {"match_id": match_id, "map_index": i, "team1_score": 13,
         "team2_score": 8, "winner": t1}
        for i in range(n_maps)
    ]
    return match_row, map_rows


def _synthetic_tables():
    """Build the synthetic world tables and compact tier-2 artifact.

    World league (EMEA): three June-2026 Ascension cohort teams ``c1``,
    ``c2``, ``c3`` (each with >= 10 league maps before any debut), a
    late Ascension team ``late1`` (first side 2026-07-15), and two
    debut keys: ``n1`` (first side :data:`T_K`) and the identity-split
    ``k9@split`` (first side 2026-08-06). Americas teams ``a1``/``a2``
    give a second league region and an international cross map.

    Compact tier-2: a 2025 Ascension event (2519) with ``c1``/``c2``
    and ``late1``/``c3``; three 5-map tier-2 matches between ``T1``
    and ``T2`` in July 2026 (15 maps each, so both qualify for the
    region reference) with rosters tying ``p1``/``p4`` to tier-2 teams.

    Returns:
        A ``(matches_df, maps_df, pms_df, compact)`` 4-tuple.

    Raises:
        Nothing.
    """
    matches = []
    maps = []
    for i, (t1, t2, name1, name2) in enumerate(
        [
            ("c1", "c2", "Team C1", "Team C2"),
            ("c1", "c3", "Team C1", "Team C3"),
            ("c2", "c3", "Team C2", "Team C3"),
            ("c1", "c2", "Team C1", "Team C2"),
            ("c1", "c3", "Team C1", "Team C3"),
            ("c2", "c3", "Team C2", "Team C3"),
        ]
    ):
        mid = f"m{i + 1}"
        date = f"2026-06-{1 + 4 * i:02d}T10:00:00"
        row, map_rows = _league_match(mid, date, t1, t2, name1, name2)
        matches.append(row)
        maps.extend(map_rows)
    extra = [
        ("a1", "a2", "Team A1", "Team A2", "americas",
         "2026-06-02T10:00:00", "ma1", 2),
        ("c1", "a1", "Team C1", "Team A1", "international",
         "2026-07-05T10:00:00", "mi1", 1),
        ("n1", "c1", "New One", "Team C1", "emea", T_K, "m7", 1),
        ("k9@split", "c2", "Split Team", "Team C2", "emea",
         "2026-08-06T10:00:00", "m8", 1),
        ("late1", "c3", "Late One", "Team C3", "emea",
         "2026-07-15T10:00:00", "m9", 1),
    ]
    for t1, t2, name1, name2, region, date, mid, n_maps in extra:
        row, map_rows = _league_match(
            mid, date, t1, t2, name1, name2, region, n_maps
        )
        matches.append(row)
        maps.extend(map_rows)
    matches_df = pd.DataFrame(matches, columns=_MATCH_COLS)
    maps_df = pd.DataFrame(maps, columns=_MAP_COLS)

    pms = [
        # p2's last league appearance before T_K: c1 at m1 (map 0).
        {"match_id": "m1", "map_index": 0, "player_id": "p2",
         "team_name": "Team C1"},
        {"match_id": "m1", "map_index": 0, "player_id": "p5",
         "team_name": "Team C2"},
    ]
    for player in ("p1", "p2", "p3", "p4", "p5"):
        pms.append({
            "match_id": "m7", "map_index": 0, "player_id": player,
            "team_name": "New One",
        })
    pms.append({
        "match_id": "m7", "map_index": 1, "player_id": "p99",
        "team_name": "New One",
    })
    for player in ("p6", "p7", "p8", "p9", "p10"):
        pms.append({
            "match_id": "m8", "map_index": 0, "player_id": player,
            "team_name": "Split Team",
        })
    pms_df = pd.DataFrame(pms, columns=_PMS_COLS)

    t2_matches = [
        {"match_id": "asc1", "event_id": 2519,
         "date": "2025-10-15T10:00:00", "region": "emea",
         "team1_id": "c1", "team1_name": "Team C1",
         "team2_id": "c2", "team2_name": "Team C2"},
        {"match_id": "asc2", "event_id": 2519,
         "date": "2025-10-16T10:00:00", "region": "emea",
         "team1_id": "late1", "team1_name": "Late One",
         "team2_id": "c3", "team2_name": "Team C3"},
        {"match_id": "t2m1", "event_id": 9999,
         "date": "2026-07-20T10:00:00", "region": "emea",
         "team1_id": "T1", "team1_name": "Tier One",
         "team2_id": "T2", "team2_name": "Tier Two"},
        {"match_id": "t2m2", "event_id": 9999,
         "date": "2026-07-22T10:00:00", "region": "emea",
         "team1_id": "T1", "team1_name": "Tier One",
         "team2_id": "T2", "team2_name": "Tier Two"},
        {"match_id": "t2m3", "event_id": 9999,
         "date": "2026-07-24T10:00:00", "region": "emea",
         "team1_id": "T1", "team1_name": "Tier One",
         "team2_id": "T2", "team2_name": "Tier Two"},
    ]
    t2_maps = []
    for match_id in ("asc1", "asc2"):
        t2_maps.append({
            "match_id": match_id, "map_index": 0,
            "team1_score": 13, "team2_score": 8,
        })
    for match_id in ("t2m1", "t2m2", "t2m3"):
        for i in range(5):
            t2_maps.append({
                "match_id": match_id, "map_index": i,
                "team1_score": 13 if i < 4 else 9,
                "team2_score": 8 if i < 4 else 13,
            })
    rosters = [
        {"match_id": "t2m1", "team_id": "T1", "player_id": "p1"},
        {"match_id": "t2m3", "team_id": "T2", "player_id": "p4"},
    ]
    compact = tier2_data.Tier2Compact(
        matches=pd.DataFrame(t2_matches, columns=_T2_MATCH_COLS),
        maps=pd.DataFrame(t2_maps, columns=_T2_MAP_COLS),
        rosters=pd.DataFrame(rosters, columns=_T2_ROSTER_COLS),
        manifest={"schema_version": 1, "scope": "tier2"},
    )
    return matches_df, maps_df, pms_df, compact


def test_debut_requests_rule_and_identity_split():
    # First completed side >= prior_from selects n1, k9@split and
    # late1 (all >= 2026-07-01), excludes c1/c2/c3/a1/a2; the
    # identity-split key appears by its full feature key.
    matches_df, _maps_df, pms_df, _compact = _synthetic_tables()
    requests = dsp.debut_requests(matches_df, pms_df, PRIOR_FROM)
    by_key = {request.key: request for request in requests}
    assert set(by_key) == {"n1", "k9@split", "late1"}
    assert by_key["n1"].as_of == pd.Timestamp(T_K)
    assert by_key["k9@split"].as_of == pd.Timestamp(
        "2026-08-06T10:00:00"
    )
    assert by_key["n1"].region == "emea"
    assert by_key["n1"].team_name == "New One"


def test_starters_come_from_first_map_roster():
    # n1's starters are the five map-0 roster players (p99 on map 1 is
    # not included); the identity-split key has its own five players.
    matches_df, _maps_df, pms_df, _compact = _synthetic_tables()
    requests = dsp.debut_requests(matches_df, pms_df, PRIOR_FROM)
    by_key = {request.key: request for request in requests}
    assert by_key["n1"].starters == ("p1", "p2", "p3", "p4", "p5")
    assert by_key["k9@split"].starters == (
        "p10", "p6", "p7", "p8", "p9"
    )


def test_cohort_selection_excludes_debut_and_late_keys():
    # c1, c2, c3 are Ascension pages with first sides in June; late1
    # is an Ascension page but its first side is >= prior_from, so it
    # is excluded; passing c3 as a debut key excludes it as well.
    matches_df, _maps_df, _pms_df, compact = _synthetic_tables()
    cohort = dsp.cohort_keys(matches_df, compact, PRIOR_FROM, [])
    assert cohort == ("c1", "c2", "c3")
    without_c3 = dsp.cohort_keys(
        matches_df, compact, PRIOR_FROM, ["c3"]
    )
    assert without_c3 == ("c1", "c2")


def test_build_appearances_has_both_sources():
    # The combined appearances frame carries league and tier-2 rows,
    # with p1's tier-2 appearance and p2's league appearance present.
    matches_df, _maps_df, pms_df, compact = _synthetic_tables()
    appearances = dsp.build_appearances(
        matches_df, pms_df, compact
    )
    assert set(appearances["source"]) == {"league", "tier2"}
    p1_sources = set(
        appearances.loc[
            appearances["player_id"] == "p1", "source"
        ]
    )
    assert p1_sources == {"league", "tier2"}


def test_tier2_tied_and_null_maps_dropped_and_counted():
    # Null (either side) and tied scores are dropped and counted; the
    # derived winner is team1 on a higher score, else team2.
    _m, _p, _pms, compact = _synthetic_tables()
    bad_maps = pd.DataFrame(
        [
            {"match_id": "t2m1", "map_index": 9,
             "team1_score": None, "team2_score": 8},
            {"match_id": "t2m1", "map_index": 10,
             "team1_score": 8, "team2_score": None},
            {"match_id": "t2m1", "map_index": 11,
             "team1_score": 13, "team2_score": 13},
        ],
        columns=_T2_MAP_COLS,
    )
    compact = tier2_data.Tier2Compact(
        matches=compact.matches,
        maps=pd.concat([compact.maps, bad_maps], ignore_index=True),
        rosters=compact.rosters,
        manifest=compact.manifest,
    )
    matches, maps, dropped = dsp.tier2_elo_frames(compact)
    assert dropped == 3
    assert len(maps) == len(compact.maps) - 3
    assert set(matches["status"]) == {"completed"}
    t2m3 = maps.loc[maps["match_id"] == "t2m3"]
    winners = dict(zip(t2m3["map_index"], t2m3["winner"]))
    assert winners[0] == "T1"
    assert winners[4] == "T2"


def test_compute_priors_as_of_strict_and_deterministic():
    # Rows dated exactly at or after T_K (league and tier-2 maps,
    # matches and player appearances) never change n1's prior, and
    # repeated calls (and shuffled input rows) give equal results.
    matches_df, maps_df, pms_df, compact = _synthetic_tables()
    requests = [
        request
        for request in dsp.debut_requests(
            matches_df, pms_df, PRIOR_FROM
        )
        if request.key == "n1"
    ]
    assert len(requests) == 1
    base = dsp.compute_cold_start_priors(
        requests, matches_df, maps_df, pms_df, compact
    )
    repeated = dsp.compute_cold_start_priors(
        requests, matches_df, maps_df, pms_df, compact
    )
    assert base == repeated
    poison_match_rows = [
        {"match_id": "poison_leage", "date": T_K, "team1_id": "c1",
         "team2_id": "c2", "team1_name": "Team C1",
         "team2_name": "Team C2", "status": "completed",
         "region": "emea"},
        {"match_id": "poison_after", "date": "2026-08-06T10:00:00",
         "team1_id": "n1", "team2_id": "c3",
         "team1_name": "New One", "team2_name": "Team C3",
         "status": "completed", "region": "emea"},
    ]
    poison_map_rows = [
        {"match_id": "poison_leage", "map_index": i,
         "team1_score": 13, "team2_score": 2, "winner": "c1"}
        for i in range(5)
    ] + [
        {"match_id": "poison_after", "map_index": 0,
         "team1_score": 13, "team2_score": 2, "winner": "n1"}
    ]
    poison_pms_rows = [
        {"match_id": "poison_leage", "map_index": 0,
         "player_id": "p3", "team_name": "Team C2"},
        {"match_id": "poison_after", "map_index": 0,
         "player_id": "p3", "team_name": "New One"},
    ]
    poison_matches = pd.concat(
        [matches_df, pd.DataFrame(poison_match_rows,
                                  columns=_MATCH_COLS)],
        ignore_index=True,
    )
    poison_maps = pd.concat(
        [maps_df, pd.DataFrame(poison_map_rows, columns=_MAP_COLS)],
        ignore_index=True,
    )
    poison_pms = pd.concat(
        [pms_df, pd.DataFrame(poison_pms_rows, columns=_PMS_COLS)],
        ignore_index=True,
    )
    poison_t2_matches = pd.concat(
        [
            compact.matches,
            pd.DataFrame(
                [
                    {"match_id": "pt2a", "event_id": 9999,
                     "date": T_K, "region": "pacific",
                     "team1_id": "T1", "team1_name": "Tier One",
                     "team2_id": "T2", "team2_name": "Tier Two"},
                    {"match_id": "pt2b", "event_id": 9999,
                     "date": "2026-08-06T10:00:00",
                     "region": "americas",
                     "team1_id": "T1", "team1_name": "Tier One",
                     "team2_id": "T2", "team2_name": "Tier Two"},
                ],
                columns=_T2_MATCH_COLS,
            ),
        ],
        ignore_index=True,
    )
    poison_t2_maps = pd.concat(
        [
            compact.maps,
            pd.DataFrame(
                [
                    {"match_id": "pt2a", "map_index": i,
                     "team1_score": 13, "team2_score": 3}
                    for i in range(5)
                ]
                + [
                    {"match_id": "pt2b", "map_index": i,
                     "team1_score": 3, "team2_score": 13}
                    for i in range(5)
                ],
                columns=_T2_MAP_COLS,
            ),
        ],
        ignore_index=True,
    )
    poison_t2_rosters = pd.concat(
        [
            compact.rosters,
            pd.DataFrame(
                [
                    {"match_id": "pt2a", "team_id": "T1",
                     "player_id": "p2"},
                    {"match_id": "pt2a", "team_id": "T2",
                     "player_id": "p3"},
                    {"match_id": "pt2b", "team_id": "T1",
                     "player_id": "p1"},
                ],
                columns=_T2_ROSTER_COLS,
            ),
        ],
        ignore_index=True,
    )
    poison_compact = tier2_data.Tier2Compact(
        matches=poison_t2_matches,
        maps=poison_t2_maps,
        rosters=poison_t2_rosters,
        manifest=compact.manifest,
    )
    poisoned = dsp.compute_cold_start_priors(
        requests, poison_matches, poison_maps, poison_pms,
        poison_compact,
    )
    assert poisoned == base
    shuffled = dsp.compute_cold_start_priors(
        requests,
        matches_df.sample(frac=1.0, random_state=5),
        maps_df.sample(frac=1.0, random_state=5),
        pms_df.sample(frac=1.0, random_state=5),
        compact,
    )
    assert shuffled == base


def test_compute_priors_values_and_initial_ratings():
    # n1 has four valued starters (p1 tier-2 T1, p2 league c1, p4
    # tier-2 T2, p5 league c2) and one unvalued (p3), weight 4/9, and
    # the prior lies inside anchor +/- 200; initial_ratings_from echoes
    # the priors.
    matches_df, maps_df, pms_df, compact = _synthetic_tables()
    requests = dsp.debut_requests(matches_df, pms_df, PRIOR_FROM)
    priors = dsp.compute_cold_start_priors(
        requests, matches_df, maps_df, pms_df, compact
    )
    assert len(priors) == 3
    n1 = priors["n1"]
    assert n1.region == "emea"
    assert n1.n_valued == 4
    assert n1.weight == pytest.approx(4.0 / 9.0)
    assert n1.raw_mean is not None
    assert n1.anchor - 200.0 <= n1.prior <= n1.anchor + 200.0
    sources = {s.player_id: s.source for s in n1.starters}
    assert sources == {
        "p1": "tier2", "p2": "league", "p3": None,
        "p4": "tier2", "p5": "league",
    }
    initial = dsp.initial_ratings_from(priors)
    assert set(initial) == {"n1", "k9@split", "late1"}
    for key, value in initial.items():
        assert value == priors[key].prior


def test_compute_priors_exploratory_switch_runs():
    # anchor_only and add_region_strength produce valid priors; the
    # anchor-only prior is exactly the anchor and the region-strength
    # arm runs the cross-region fit without error.
    matches_df, maps_df, pms_df, compact = _synthetic_tables()
    requests = dsp.debut_requests(matches_df, pms_df, PRIOR_FROM)
    anchor_only = dsp.compute_cold_start_priors(
        requests, matches_df, maps_df, pms_df, compact,
        csp.PriorParams(anchor_only=True),
    )
    for prior in anchor_only.values():
        assert prior.prior == pytest.approx(prior.anchor)
        assert prior.weight == 0.0
    with_strength = dsp.compute_cold_start_priors(
        requests, matches_df, maps_df, pms_df, compact,
        csp.PriorParams(add_region_strength=True),
    )
    assert set(with_strength) == set(anchor_only)
    for prior in with_strength.values():
        assert prior.anchor - 200.0 <= prior.prior <= prior.anchor + 200.0


# --------------------------------------------------------------------------
# M55c2 D5: shared in-corpus helpers, live region helpers, artifact I/O
# --------------------------------------------------------------------------

import json
import logging


def test_in_corpus_initial_ratings_returns_empty_without_loading():
    # No D2 keys -> {} without calling the compact loader at all.
    matches = pd.DataFrame(
        [
            {"match_id": "m1", "date": "2026-01-01T10:00:00",
             "team1_id": "a", "team2_id": "b", "team1_name": "A",
             "team2_name": "B", "status": "completed", "region": "emea"},
        ],
        columns=_MATCH_COLS,
    )
    maps = pd.DataFrame(
        [
            {"match_id": "m1", "map_index": 0, "team1_score": 13,
             "team2_score": 8, "winner": "a"},
        ],
        columns=_MAP_COLS,
    )
    pms = pd.DataFrame(columns=_PMS_COLS)

    def fail_loader():
        """Fail the test if the compact loader is called.

        The D2 key set is empty, so the loader passed to
        :func:`in_corpus_initial_ratings` must never be invoked.

        Takes no arguments.

        Returns:
            Never returns.

        Raises:
            AssertionError: Always, with the message
                ``"compact_loader must not be called"``.
        """
        raise AssertionError("compact_loader must not be called")

    assert dsp.in_corpus_initial_ratings(
        matches, maps, pms, fail_loader
    ) == {}


def test_in_corpus_initial_ratings_soft_missing_tier2_and_loader_error(
    tmp_path, caplog
):
    # Missing tier-2 dir with D2 keys -> WARNING and None; a loader
    # exception is also caught with a WARNING naming the context.
    matches_df, maps_df, pms_df, _compact = _synthetic_tables()
    with caplog.at_level(logging.WARNING):
        result = dsp.in_corpus_initial_ratings_soft(
            matches_df, maps_df, pms_df, tmp_path / "missing",
            context="train_model_form",
        )
    assert result is None
    messages = [
        r.message for r in caplog.records if r.levelname == "WARNING"
    ]
    assert any(
        "train_model_form: cold-start priors unavailable" in m
        and "using the flat default" in m
        for m in messages
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        result_loader = dsp.in_corpus_initial_ratings_soft(
            matches_df, maps_df, pms_df, tmp_path / "missing",
            context="other_context",
        )
    assert result_loader is None
    messages = [
        r.message for r in caplog.records if r.levelname == "WARNING"
    ]
    assert any(
        "other_context: cold-start priors unavailable" in m
        for m in messages
    )


def test_starter_majority_region_majority_tie_and_none():
    # Majority, alphabetical tie-break, and no-region -> None.
    as_of = pd.Timestamp("2026-08-05T00:00:00")
    appearances = pd.DataFrame(
        [
            {"match_id": "m1", "date": pd.Timestamp("2026-07-01"),
             "player_id": "p1", "team_id": "t1", "team_name": "T1",
             "source": "league", "region": "emea"},
            {"match_id": "m1", "date": pd.Timestamp("2026-07-01"),
             "player_id": "p2", "team_id": "t2", "team_name": "T2",
             "source": "league", "region": "emea"},
            {"match_id": "m1", "date": pd.Timestamp("2026-07-01"),
             "player_id": "p3", "team_id": "t3", "team_name": "T3",
             "source": "tier2", "region": "emea"},
            {"match_id": "m1", "date": pd.Timestamp("2026-07-01"),
             "player_id": "p4", "team_id": "t4", "team_name": "T4",
             "source": "league", "region": "americas"},
            {"match_id": "m1", "date": pd.Timestamp("2026-07-01"),
             "player_id": "p5", "team_id": "t5", "team_name": "T5",
             "source": "tier2", "region": "pacific"},
        ]
    )
    league_regions = {
        "t1": "emea", "t2": "emea", "t4": "americas",
    }
    tier2_regions = {"t3": "emea", "t5": "pacific"}
    assert dsp.starter_majority_region(
        ["p1", "p2", "p4"], appearances, league_regions,
        tier2_regions, as_of,
    ) == "emea"
    assert dsp.starter_majority_region(
        ["p1", "p4"], appearances, league_regions, tier2_regions,
        as_of,
    ) == "americas"
    assert dsp.starter_majority_region(
        ["unknown"], appearances, league_regions, tier2_regions, as_of
    ) is None


def test_fixture_event_regions_match_drop_international_and_missing(
    tmp_path, caplog
):
    path = tmp_path / "tracked_events.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "events": [
                    {"name": "VCT 2027: EMEA Kickoff", "region": "emea"},
                    {"name": "  VCT 2027: Americas Kickoff ",
                     "region": "americas"},
                    {"name": "Valorant Masters Seoul 2027",
                     "region": "international"},
                ],
            }
        ),
        encoding="utf-8",
    )
    got = dsp.fixture_event_regions(path)
    assert got == {
        "vct 2027: emea kickoff": "emea",
        "vct 2027: americas kickoff": "americas",
    }
    with caplog.at_level(logging.WARNING):
        missing = dsp.fixture_event_regions(tmp_path / "nope.json")
    assert missing == {}
    assert any(
        r.levelname == "WARNING" for r in caplog.records
    )


def test_cold_start_priors_artifact_round_trip(tmp_path):
    path = tmp_path / "cold_start_priors.json"
    payload = {
        "schema_version": 1,
        "dataset_version": "world",
        "dataset_max_date": "2026-12-20",
        "entries": [
            {"key": "b", "prior": 1510.5},
            {"key": "a", "prior": 1499.0},
        ],
    }
    dsp.write_cold_start_priors_artifact(path, payload)
    loaded = dsp.load_cold_start_priors(path)
    assert loaded.dataset_version == "world"
    assert loaded.dataset_max_date == "2026-12-20"
    assert loaded.mapping == {"b": 1510.5, "a": 1499.0}
    assert tuple(loaded.entries) == tuple(payload["entries"])
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert "\n  \"entries\"" in text


def test_load_cold_start_priors_rejections(tmp_path):
    base = {
        "schema_version": 1,
        "dataset_version": "world",
        "dataset_max_date": "2026-12-20",
        "entries": [{"key": "a", "prior": 1500.0}],
    }

    def write(doc):
        """Write one JSON document and return its path.

        Args:
            doc: The JSON-serializable document.

        Returns:
            The path written.

        Raises:
            Nothing.
        """
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    bad_docs = [
        [1, 2, 3],
        {**base, "schema_version": 2},
        {**base, "entries": "nope"},
        {**base, "entries": ["nope"]},
        {**base, "entries": [{"key": "", "prior": 1500.0}]},
        {**base, "entries": [{"key": 5, "prior": 1500.0}]},
        {**base, "entries": [
            {"key": "a", "prior": 1500.0},
            {"key": "a", "prior": 1501.0},
        ]},
        {**base, "entries": [{"key": "a", "prior": True}]},
        {**base, "entries": [{"key": "a", "prior": "x"}]},
        {**base, "entries": [{"key": "a", "prior": float("nan")}]},
        {k: v for k, v in base.items() if k != "dataset_version"},
        {k: v for k, v in base.items() if k != "dataset_max_date"},
    ]
    for doc in bad_docs:
        with pytest.raises(ValueError):
            dsp.load_cold_start_priors(write(doc))
    with pytest.raises(FileNotFoundError):
        dsp.load_cold_start_priors(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        dsp.load_cold_start_priors(broken)


def test_in_corpus_initial_ratings_deterministic():
    # Two calls give equal mappings.
    matches_df, maps_df, pms_df, compact = _synthetic_tables()
    first = dsp.in_corpus_initial_ratings(
        matches_df, maps_df, pms_df, lambda: compact
    )
    second = dsp.in_corpus_initial_ratings(
        matches_df, maps_df, pms_df, lambda: compact
    )
    assert first == second
    assert set(first) >= {"n1", "k9@split"}


# A3: finite priors outside the inclusive [1000, 2000] range are
# rejected; the exact bounds load.
def test_load_cold_start_priors_range_check(tmp_path):
    def write(value):
        """Write a one-entry artifact with the given prior value.

        Args:
            value: The ``prior`` number to put in the single entry.

        Returns:
            The path written.

        Raises:
            Nothing.
        """
        path = tmp_path / f"prior_{value}.json"
        payload = {
            "schema_version": 1,
            "dataset_version": "world",
            "dataset_max_date": "2026-12-20",
            "entries": [{"key": "a", "prior": value}],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    for value in (1000.0, 2000.0):
        loaded = dsp.load_cold_start_priors(write(value))
        assert loaded.mapping == {"a": value}
    for value in (999.99, 2000.01):
        with pytest.raises(ValueError):
            dsp.load_cold_start_priors(write(value))


# A3: the export's soft loader warns and runs flat for an out-of-range
# prior artifact (no change to export_predictions.py).
def test_export_soft_loader_rejects_out_of_range_prior(
    tmp_path, caplog
):
    from drivers import export_predictions as ep

    path = tmp_path / "out_of_range.json"
    payload = {
        "schema_version": 1,
        "dataset_version": "world",
        "dataset_max_date": "2026-12-20",
        "entries": [{"key": "a", "prior": 2000.5}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        result = ep.load_cold_start_priors_soft(
            path,
            version="world",
            dataset_max_date="2026-12-20",
            is_model_form=True,
        )
    assert result is None
    assert any(r.levelname == "WARNING" for r in caplog.records)
