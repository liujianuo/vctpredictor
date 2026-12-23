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
