"""Tests for head-to-head and match-context features (M17).

Covers the shrunk H2H estimator (zero-history full shrinkage, a
hand-computed 3-2 record, the a/b symmetry invariant, the per-map
filter), the fail-loud event-stage parser, days-since-last-match
(including the empty-history ``None`` and the strict-``<`` same-day
exclusion), roster change (identical / 1-swap / 3-swap / insufficient
history, plus the decay at ``days_since_change == 0`` and ``== half_life``),
the leakage-safety proof across all as-of features, the ``features/`` ->
no-``drivers/`` layering rule, and a skip-guarded real-``data/v1`` sanity
pass.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import h2h_context

QUERY = "2026-01-05T10:00:00"

_MATCHES_COLS = [
    "match_id",
    "date",
    "team1_id",
    "team2_id",
    "team1_name",
    "team2_name",
    "event_name",
    "status",
]
_MAPS_COLS = [
    "match_id",
    "map_index",
    "map_name",
    "team1_score",
    "team2_score",
    "winner",
]
_PMS_COLS = ["match_id", "map_index", "player_name", "team_name", "rating", "acs"]

_ROSTER_A = ["p1", "p2", "p3", "p4", "p5"]


def _matches_df(rows):
    """Build a matches table with the fixed M8 + names + event_name columns.

    Wraps ``pd.DataFrame`` so every fixture produces the same column
    order/dtypes regardless of which subset of columns a given fixture
    actually needs.

    Args:
        rows: A list of dicts, one per match; each must carry the keys in
            :data:`_MATCHES_COLS`.

    Returns:
        A ``pandas.DataFrame`` with exactly :data:`_MATCHES_COLS`
        columns.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is
        if a fixture row is malformed).
    """
    return pd.DataFrame(rows, columns=_MATCHES_COLS)


def _maps_df(rows):
    """Build a maps table with the fixed M8 column set.

    Mirrors :func:`_matches_df` for the maps side so every fixture
    shares one column order/dtype.

    Args:
        rows: A list of dicts, one per map; each must carry the keys in
            :data:`_MAPS_COLS`.

    Returns:
        A ``pandas.DataFrame`` with exactly :data:`_MAPS_COLS` columns.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is
        if a fixture row is malformed).
    """
    return pd.DataFrame(rows, columns=_MAPS_COLS)


def _pms_df(rows):
    """Build a player_map_stats table with the column set this module reads.

    Mirrors :func:`_matches_df` for the player-map stats side.

    Args:
        rows: A list of dicts, one per player-map row; each must carry
            the keys in :data:`_PMS_COLS`.

    Returns:
        A ``pandas.DataFrame`` with exactly :data:`_PMS_COLS` columns.

    Raises:
        Nothing (pandas ``ValueError`` on a missing key surfaces as-is
        if a fixture row is malformed).
    """
    return pd.DataFrame(rows, columns=_PMS_COLS)


def _five_match_pair():
    """Build the shared A-vs-B H2H fixture: A is 3-2 across 5 maps.

    Team ``A`` ("Alpha") plays team ``B`` ("Beta") five times, one map per
    match: A wins ``m1`` (Haven), ``m3`` (Haven) and ``m5`` (Bind), loses
    ``m2`` (Haven) and ``m4`` (Bind) — an overall 3-2 record, with 2 wins
    / 1 loss on Haven and 1 win / 1 loss on Bind. Orientations alternate
    so both ``team_is_team1`` values are exercised (A is team1 in m1/m3/m4,
    team2 in m2/m5).

    Returns:
        A ``(matches_df, maps_df)`` tuple built by :func:`_matches_df` /
        :func:`_maps_df`.

    Raises:
        Nothing.
    """
    matches_rows = [
        {"match_id": "m1", "date": "2026-01-01T10:00:00", "team1_id": "A",
         "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m2", "date": "2026-01-02T10:00:00", "team1_id": "B",
         "team2_id": "A", "team1_name": "Beta", "team2_name": "Alpha",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m3", "date": "2026-01-03T10:00:00", "team1_id": "A",
         "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m4", "date": "2026-01-04T10:00:00", "team1_id": "A",
         "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m5", "date": "2026-01-04T12:00:00", "team1_id": "B",
         "team2_id": "A", "team1_name": "Beta", "team2_name": "Alpha",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
    ]
    maps_rows = [
        {"match_id": "m1", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "A"},
        {"match_id": "m2", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 9, "winner": "B"},
        {"match_id": "m3", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 7, "winner": "A"},
        {"match_id": "m4", "map_index": 0, "map_name": "Bind",
         "team1_score": 8, "team2_score": 13, "winner": "B"},
        {"match_id": "m5", "map_index": 0, "map_name": "Bind",
         "team1_score": 11, "team2_score": 13, "winner": "A"},
    ]
    return _matches_df(matches_rows), _maps_df(maps_rows)


def _roster_fixture(events):
    """Build matches/maps/pms frames for A-vs-B roster-change fixtures.

    Each event is one completed match with one finished map (team A =
    ``"Alpha"`` as team1, team B = ``"Beta"`` as team2, A wins 13-8) and
    exactly the given 5-player Alpha roster plus a fixed 5-player Beta
    roster. The Alpha roster is what changes between events.

    Args:
        events: A list of dicts, each with ``match_id``, ``date`` and
            ``roster`` (an iterable of 5 Alpha player names).

    Returns:
        A ``(matches_df, maps_df, player_map_stats_df)`` tuple built by
        :func:`_matches_df` / :func:`_maps_df` / :func:`_pms_df`.

    Raises:
        Nothing (pandas ``ValueError`` on a malformed event surfaces
        as-is).
    """
    matches_rows = []
    maps_rows = []
    pms_rows = []
    for e in events:
        mid = e["match_id"]
        matches_rows.append(
            {
                "match_id": mid,
                "date": e["date"],
                "team1_id": "A",
                "team2_id": "B",
                "team1_name": "Alpha",
                "team2_name": "Beta",
                "event_name": "VCT 2026: EMEA Stage 1",
                "status": "completed",
            }
        )
        maps_rows.append(
            {
                "match_id": mid,
                "map_index": 0,
                "map_name": "Haven",
                "team1_score": 13,
                "team2_score": 8,
                "winner": "A",
            }
        )
        for p in e["roster"]:
            pms_rows.append(
                {
                    "match_id": mid,
                    "map_index": 0,
                    "player_name": p,
                    "team_name": "Alpha",
                    "rating": 1.0,
                    "acs": 200.0,
                }
            )
        for i in range(5):
            pms_rows.append(
                {
                    "match_id": mid,
                    "map_index": 0,
                    "player_name": f"q{i}",
                    "team_name": "Beta",
                    "rating": 0.5,
                    "acs": 50.0,
                }
            )
    return _matches_df(matches_rows), _maps_df(maps_rows), _pms_df(pms_rows)


# --------------------------------------------------------------------------
# H2H shrinkage
# --------------------------------------------------------------------------


def test_h2h_zero_history_full_shrinkage():
    # The pair has never played: games == 0 collapses the posterior fully
    # to the flat 0.5 prior, and raw_rate == prior exactly.
    empty_m = _matches_df([])
    empty_p = _maps_df([])
    res = h2h_context.team_pair_h2h("A", "B", QUERY, empty_m, empty_p)
    assert res.wins == 0
    assert res.games == 0
    assert res.prior == pytest.approx(0.5)
    assert res.raw_rate == pytest.approx(0.5)
    assert res.mean == pytest.approx(0.5)
    assert res.alpha == pytest.approx(0.0 + 20.0 * 0.5)
    assert res.beta == pytest.approx(0.0 + 20.0 * 0.5)


def test_h2h_three_two_record_hand_computed():
    # A is 3-2 against B. With k=20 and prior 0.5 the hand-computed
    # posterior is (3 + 10) / (5 + 20) = 13/25 = 0.52.
    m, p = _five_match_pair()
    res = h2h_context.team_pair_h2h("A", "B", QUERY, m, p, k=20.0)
    assert res.wins == 3
    assert res.games == 5
    assert res.raw_rate == pytest.approx(3 / 5)
    assert res.alpha == pytest.approx(3 + 20.0 * 0.5)
    assert res.beta == pytest.approx(2 + 20.0 * 0.5)
    assert res.mean == pytest.approx((3 + 20.0 * 0.5) / (5 + 20.0))
    assert res.variance == pytest.approx(
        (res.alpha * res.beta) / ((res.alpha + res.beta) ** 2 * (res.alpha + res.beta + 1.0))
    )


def test_h2h_symmetry_complementary_counts_and_means():
    # h2h(b, a) must be the exact mirror of h2h(a, b): same games,
    # complementary wins, and — because the prior is the flat 0.5 — the
    # two shrunk means sum to exactly 1.0 in floating point.
    m, p = _five_match_pair()
    ab = h2h_context.team_pair_h2h("A", "B", QUERY, m, p, k=20.0)
    ba = h2h_context.team_pair_h2h("B", "A", QUERY, m, p, k=20.0)
    assert ba.games == ab.games == 5
    assert ab.wins + ba.wins == 5
    assert ab.mean + ba.mean == pytest.approx(1.0)


def test_h2h_per_map_filter_excludes_other_maps():
    # Overall A is 3-2; on Haven it is 2-1, on Bind 1-1. The per-map
    # filter (with case/whitespace normalisation) must restrict the
    # history to only the named map.
    m, p = _five_match_pair()
    overall = h2h_context.team_pair_h2h("A", "B", QUERY, m, p, k=20.0)
    haven = h2h_context.team_pair_h2h("A", "B", QUERY, m, p, map_name=" haven ", k=20.0)
    bind = h2h_context.team_pair_h2h("A", "B", QUERY, m, p, map_name="Bind", k=20.0)
    assert overall.games == 5 and overall.wins == 3
    assert haven.games == 3 and haven.wins == 2
    assert bind.games == 2 and bind.wins == 1


# --------------------------------------------------------------------------
# event stage
# --------------------------------------------------------------------------


def test_event_stage_parses_expected_tokens():
    # The two real v1 event-name shapes parse to their integer stages.
    assert h2h_context.event_stage("VCT 2026: EMEA Stage 1") == 1
    assert h2h_context.event_stage("VCT 2026: EMEA Stage 2") == 2


@pytest.mark.parametrize(
    "bad",
    [
        "VCT 2026: EMEA Grand Final",
        "VCT 2026: EMEA Stage",  # token present but no number
        "VCT 2026: EMEA stage 1",  # wrong casing
        "VCT 2026: EMEA Stages 1",  # extra letter after "Stage"
    ],
)
def test_event_stage_unparseable_raises(bad):
    # Any string without a parseable "Stage N" token must fail loudly.
    with pytest.raises(ValueError):
        h2h_context.event_stage(bad)


def test_event_stage_non_string_raises():
    # A non-string event_name is rejected with TypeError, never coerced.
    with pytest.raises(TypeError):
        h2h_context.event_stage(None)


def test_event_stage_international_names_return_neutral():
    # The three world2026 Masters/Champions names and the two 2024
    # Champions Tour Masters names return 1.5.
    for name in (
        "Valorant Masters London 2026",
        "Valorant Masters Santiago 2026",
        "Valorant Champions 2026",
        "Valorant Champions 2024",
        "Valorant Masters Bangkok 2025",
        "Champions Tour 2024: Masters Madrid",
        "Champions Tour 2024: Masters Shanghai",
    ):
        assert h2h_context.event_stage(name) == 1.5
        assert h2h_context.INTERNATIONAL_EVENT_STAGE == 1.5


def test_event_stage_league_names_unchanged():
    # v1/v2 league names still parse to their integer stage numbers,
    # including the older "Champions Tour" prefix.
    assert h2h_context.event_stage("VCT 2026: EMEA Stage 1") == 1
    assert h2h_context.event_stage("VCT 2026: EMEA Stage 2") == 2
    assert (
        h2h_context.event_stage("Champions Tour 2024: EMEA Stage 1")
        == 1
    )
    assert (
        h2h_context.event_stage("Champions Tour 2024: EMEA Stage 2")
        == 2
    )
    assert h2h_context.event_stage("VCT 2025: EMEA Stage 1") == 1


def test_event_stage_kickoff_names_return_earliest_stage():
    # Kickoff names parse to the earliest league stage (1), not raising.
    assert (
        h2h_context.event_stage("VCT 2027: EMEA Kickoff")
        == h2h_context.KICKOFF_EVENT_STAGE
        == 1
    )
    assert h2h_context.event_stage("VCT 2027: China Kickoff") == 1


def test_event_stage_2023_lockin_returns_neutral():
    # The 2023 LOCK//IN name is an international event (stage 1.5).
    assert (
        h2h_context.event_stage(
            "Champions Tour 2023: LOCK//IN S\u00e3o Paulo"
        )
        == 1.5
    )


def test_event_stage_2023_league_names_return_stage_one():
    # Each 2023 regional League name is the first regional stage (1).
    for name in (
        "Champions Tour 2023: Americas League",
        "Champions Tour 2023: EMEA League",
        "Champions Tour 2023: Pacific League",
    ):
        assert (
            h2h_context.event_stage(name)
            == h2h_context.LEAGUE_2023_EVENT_STAGE
            == 1
        )


def test_event_stage_2023_qualifier_names_return_stage_two():
    # Each 2023 Last Chance Qualifier and the China qualifier are the
    # late-season regional stage (2).
    for name in (
        "Champions Tour 2023: Americas Last Chance Qualifier",
        "Champions Tour 2023: EMEA Last Chance Qualifier",
        "Champions Tour 2023: Pacific Last Chance Qualifier",
        "Champions Tour 2023: Champions China Qualifier",
    ):
        assert (
            h2h_context.event_stage(name)
            == h2h_context.QUALIFIER_2023_EVENT_STAGE
            == 2
        )


def test_event_stage_2023_international_names_return_neutral():
    # 2023 Masters Tokyo and Champions 2023 return the neutral 1.5.
    for name in (
        "Champions Tour 2023: Masters Tokyo",
        "Valorant Champions 2023",
    ):
        assert h2h_context.event_stage(name) == 1.5


@pytest.mark.parametrize(
    "bad",
    [
        "champions tour 2023: americas league",
        "Champions Tour 2023: China League",
        "Champions Tour 2023: Americas League Playoffs",
        "Challengers 2023: LOCK//IN",
        "Champions Tour 2023: Ascension Pacific",
    ],
)
def test_event_stage_2023_near_miss_names_raise(bad):
    # Lower-case, non-League and near-miss 2023 names still raise.
    with pytest.raises(ValueError):
        h2h_context.event_stage(bad)


def test_batched_event_stage_2023_names():
    # The batched path returns the same values for the 2023 names.
    names = [
        "Champions Tour 2023: LOCK//IN S\u00e3o Paulo",
        "Champions Tour 2023: Pacific League",
        "Champions Tour 2023: EMEA League",
        "Champions Tour 2023: Americas League",
        "Champions Tour 2023: Champions China Qualifier",
        "Champions Tour 2023: Masters Tokyo",
        "Champions Tour 2023: Americas Last Chance Qualifier",
        "Champions Tour 2023: Pacific Last Chance Qualifier",
        "Champions Tour 2023: EMEA Last Chance Qualifier",
        "Valorant Champions 2023",
    ]
    matches_df = _matches_df(
        [
            {"match_id": f"m{i}", "event_name": name}
            for i, name in enumerate(names)
        ]
    )
    rows_df = pd.DataFrame(
        {"match_id": [f"m{i}" for i in range(len(names))]}
    )
    got = h2h_context.batched_event_stage(rows_df, matches_df)
    assert got.tolist() == [
        1.5, 1.0, 1.0, 1.0, 2.0, 1.5, 2.0, 2.0, 2.0, 1.5
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "champions tour 2024: masters madrid",
        "Champions Tour 2024: Ascension",
        "Challengers 2024: Masters",
        "valorant champions 2026",
        "Stage",
        "VCT 2026: EMEA kickoff",
    ],
)
def test_event_stage_non_international_unparseable_raises(bad):
    # Non-Stage, non-international, lower-case and bare-Stage names raise.
    with pytest.raises(ValueError):
        h2h_context.event_stage(bad)


def test_batched_event_stage_2024_masters_names():
    # The batched path accepts the 2024 Champions Tour Masters names too.
    matches_df = _matches_df(
        [
            {"match_id": "m1",
             "event_name": "Champions Tour 2024: Masters Madrid"},
            {"match_id": "m2",
             "event_name": "Champions Tour 2024: Masters Shanghai"},
            {"match_id": "m3",
             "event_name": "Champions Tour 2024: EMEA Stage 2"},
            {"match_id": "m4",
             "event_name": "Champions Tour 2024: EMEA Kickoff"},
            {"match_id": "m5", "event_name": "VCT 2025: China Kickoff"},
        ]
    )
    rows_df = pd.DataFrame({"match_id": ["m1", "m2", "m3", "m4", "m5"]})
    got = h2h_context.batched_event_stage(rows_df, matches_df)
    assert got.tolist() == [1.5, 1.5, 2.0, 1.0, 1.0]


def test_batched_event_stage_mixed_international_table():
    # The batched path matches the single path on a mixed table of
    # international and league names.
    matches_df = _matches_df(
        [
            {
                "match_id": "m1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "B",
                "team1_name": "Alpha",
                "team2_name": "Beta",
                "event_name": "VCT 2026: EMEA Stage 1",
                "status": "completed",
            },
            {
                "match_id": "m2",
                "date": "2026-01-02T10:00:00",
                "team1_id": "A",
                "team2_id": "C",
                "team1_name": "Alpha",
                "team2_name": "Gamma",
                "event_name": "Valorant Champions 2026",
                "status": "completed",
            },
            {
                "match_id": "m3",
                "date": "2026-01-03T10:00:00",
                "team1_id": "B",
                "team2_id": "C",
                "team1_name": "Beta",
                "team2_name": "Gamma",
                "event_name": "VCT 2026: EMEA Stage 2",
                "status": "completed",
            },
        ]
    )
    rows_df = pd.DataFrame({"match_id": ["m1", "m2", "m3"]})
    expected = np.asarray(
        [
            float(h2h_context.match_event_stage(mid, matches_df))
            for mid in rows_df["match_id"]
        ]
    )
    got = h2h_context.batched_event_stage(rows_df, matches_df)
    assert np.array_equal(got, expected)
    assert list(got) == [1.0, 1.5, 2.0]


def test_batched_event_stage_kickoff_row():
    # The batched path maps a Kickoff row to stage 1.
    matches_df = _matches_df(
        [
            {
                "match_id": "m1",
                "date": "2027-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "B",
                "team1_name": "Alpha",
                "team2_name": "Beta",
                "event_name": "VCT 2027: EMEA Kickoff",
                "status": "completed",
            },
        ]
    )
    rows_df = pd.DataFrame({"match_id": ["m1"]})
    got = h2h_context.batched_event_stage(rows_df, matches_df)
    assert list(got) == [1.0]


def test_match_event_stage_lookup_and_missing_match():
    # match_event_stage composes the lookup with event_stage; a match id
    # absent from the table fails loudly rather than defaulting.
    m = _matches_df(
        [
            {
                "match_id": "m1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "B",
                "team1_name": "Alpha",
                "team2_name": "Beta",
                "event_name": "VCT 2026: EMEA Stage 2",
                "status": "completed",
            }
        ]
    )
    assert h2h_context.match_event_stage("m1", m) == 2
    with pytest.raises(ValueError, match="not present"):
        h2h_context.match_event_stage("nope", m)


# --------------------------------------------------------------------------
# days since last match
# --------------------------------------------------------------------------


def test_days_since_last_match_hand_computed():
    # Two prior matches (Jan 1 and Jan 3); queried Jan 5 10:00, so the
    # most recent prior match is exactly 2 days earlier.
    m = _matches_df(
        [
            {"match_id": "m1", "date": "2026-01-01T10:00:00", "team1_id": "A",
             "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
             "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
            {"match_id": "m2", "date": "2026-01-03T10:00:00", "team1_id": "A",
             "team2_id": "C", "team1_name": "Alpha", "team2_name": "Gamma",
             "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        ]
    )
    assert h2h_context.days_since_last_match("A", QUERY, m) == 2


def test_days_since_last_match_empty_history_none():
    # An unseen team has no prior match -> None (honest sentinel).
    m = _matches_df(
        [
            {"match_id": "m1", "date": "2026-01-01T10:00:00", "team1_id": "A",
             "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
             "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        ]
    )
    assert h2h_context.days_since_last_match("Z", QUERY, m) is None


def test_days_since_last_match_same_day_cutoff_excluded():
    # A match dated exactly at the query is excluded by the strict <
    # boundary, so the team has empty history and the result is None.
    m = _matches_df(
        [
            {"match_id": "m1", "date": QUERY, "team1_id": "A",
             "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
             "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        ]
    )
    assert h2h_context.days_since_last_match("A", QUERY, m) is None


# --------------------------------------------------------------------------
# roster change
# --------------------------------------------------------------------------


def test_roster_change_identical_rosters():
    # Two most-recent maps with the exact same 5-player roster: no change,
    # similarity exactly 1.0, and no decay (populated only on a change).
    m, p, s = _roster_fixture(
        [
            {"match_id": "m1", "date": "2026-01-01T10:00:00", "roster": _ROSTER_A},
            {"match_id": "m2", "date": "2026-01-02T10:00:00", "roster": _ROSTER_A},
        ]
    )
    res = h2h_context.team_roster_change("A", QUERY, m, p, s)
    assert res.changed is False
    assert res.similarity == pytest.approx(1.0)
    assert res.decay_multiplier is None
    assert res.changed_as_of_date is None


def test_roster_change_single_player_swap_not_a_change():
    # One of five players differs: Jaccard 4/6 ~= 0.67 >= 0.6, so this is
    # a stand-in sub, not a roster change.
    m, p, s = _roster_fixture(
        [
            {"match_id": "m1", "date": "2026-01-01T10:00:00", "roster": ["p1", "p2", "p3", "p4", "p5"]},
            {"match_id": "m2", "date": "2026-01-02T10:00:00", "roster": ["p1", "p2", "p3", "p4", "p6"]},
        ]
    )
    res = h2h_context.team_roster_change("A", QUERY, m, p, s)
    assert res.changed is False
    assert res.similarity == pytest.approx(4 / 6)


def test_roster_change_three_player_swap_is_change():
    # Three of five players differ: Jaccard 2/8 = 0.25 < 0.6 -> change.
    m, p, s = _roster_fixture(
        [
            {"match_id": "m1", "date": "2026-01-01T10:00:00", "roster": ["p1", "p2", "p3", "p4", "p5"]},
            {"match_id": "m2", "date": "2026-01-02T10:00:00", "roster": ["p1", "p2", "p6", "p7", "p8"]},
        ]
    )
    res = h2h_context.team_roster_change("A", QUERY, m, p, s)
    assert res.changed is True
    assert res.similarity == pytest.approx(2 / 8)
    assert res.changed_as_of_date == "2026-01-02T10:00:00"


def test_roster_change_insufficient_history_unknown():
    # Fewer than two evaluable maps -> changed is None (unknown), not False.
    m, p, s = _roster_fixture(
        [{"match_id": "m1", "date": "2026-01-01T10:00:00", "roster": _ROSTER_A}]
    )
    res = h2h_context.team_roster_change("A", QUERY, m, p, s)
    assert res.changed is None
    assert res.similarity is None
    assert res.decay_multiplier is None
    assert res.changed_as_of_date is None


def test_roster_change_decay_at_zero_and_half_life():
    # days_since_change == 0 (same calendar day, query 1h later) -> decay
    # 0.5**0 == 1.0; days_since_change == 14 (default half-life) -> 0.5.
    m0, p0, s0 = _roster_fixture(
        [
            {"match_id": "m1", "date": "2026-01-04T09:00:00", "roster": ["p1", "p2", "p3", "p4", "p5"]},
            {"match_id": "m2", "date": "2026-01-04T10:00:00", "roster": ["p1", "p2", "p6", "p7", "p8"]},
        ]
    )
    res0 = h2h_context.team_roster_change("A", "2026-01-04T11:00:00", m0, p0, s0)
    assert res0.changed is True
    assert res0.decay_multiplier == pytest.approx(1.0)

    m14, p14, s14 = _roster_fixture(
        [
            {"match_id": "m1", "date": "2025-12-31T10:00:00", "roster": ["p1", "p2", "p3", "p4", "p5"]},
            {"match_id": "m2", "date": "2026-01-01T10:00:00", "roster": ["p1", "p2", "p6", "p7", "p8"]},
        ]
    )
    res14 = h2h_context.team_roster_change("A", "2026-01-15T10:00:00", m14, p14, s14)
    assert res14.changed is True
    assert res14.decay_multiplier == pytest.approx(0.5)


# --------------------------------------------------------------------------
# leakage safety
# --------------------------------------------------------------------------


def test_leakage_future_rows_excluded_across_features():
    # Non-tautological leakage proof across the three as-of features
    # (H2H mean, days-since, roster-change): a poison A-vs-B map dated
    # exactly at the query must leave every value identical to the
    # poison-free fixture, while moving the cutoff past it changes all
    # three values (proving the features do respond to real history and
    # ignore only at/after-query rows). event_stage is not tested here:
    # it is a pure str -> int parse with no history surface.
    base_matches = [
        {"match_id": "m1", "date": "2026-01-01T00:00:00", "team1_id": "A",
         "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
        {"match_id": "m2", "date": "2026-01-02T00:00:00", "team1_id": "B",
         "team2_id": "A", "team1_name": "Beta", "team2_name": "Alpha",
         "event_name": "VCT 2026: EMEA Stage 1", "status": "completed"},
    ]
    base_maps = [
        {"match_id": "m1", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "A"},
        {"match_id": "m2", "map_index": 0, "map_name": "Bind",
         "team1_score": 8, "team2_score": 13, "winner": "A"},
    ]
    base_pms = []
    for mid in ("m1", "m2"):
        for p in _ROSTER_A:
            base_pms.append({"match_id": mid, "map_index": 0, "player_name": p,
                             "team_name": "Alpha", "rating": 1.0, "acs": 200.0})
        for i in range(5):
            base_pms.append({"match_id": mid, "map_index": 0, "player_name": f"q{i}",
                             "team_name": "Beta", "rating": 0.5, "acs": 50.0})

    base_m = _matches_df(base_matches)
    base_p = _maps_df(base_maps)
    base_s = _pms_df(base_pms)

    poison_matches = [
        {"match_id": "m3", "date": "2026-01-03T00:00:00", "team1_id": "A",
         "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 2", "status": "completed"},
    ]
    poison_maps = [
        {"match_id": "m3", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 0, "winner": "A"},
    ]
    poison_pms = []
    for p in ["x1", "x2", "x3", "x4", "x5"]:
        poison_pms.append({"match_id": "m3", "map_index": 0, "player_name": p,
                           "team_name": "Alpha", "rating": 1.0, "acs": 999.0})
    for i in range(5):
        poison_pms.append({"match_id": "m3", "map_index": 0, "player_name": f"q{i}",
                           "team_name": "Beta", "rating": 0.5, "acs": 50.0})

    grown_m = pd.concat([base_m, _matches_df(poison_matches)], ignore_index=True)
    grown_p = pd.concat([base_p, _maps_df(poison_maps)], ignore_index=True)
    grown_s = pd.concat([base_s, _pms_df(poison_pms)], ignore_index=True)

    query = "2026-01-03T00:00:00"
    base_h2h = h2h_context.team_pair_h2h("A", "B", query, base_m, base_p, k=20.0)
    grown_h2h = h2h_context.team_pair_h2h("A", "B", query, grown_m, grown_p, k=20.0)
    assert (grown_h2h.wins, grown_h2h.games, grown_h2h.mean) == (
        base_h2h.wins, base_h2h.games, base_h2h.mean
    )
    assert base_h2h.wins == 2 and base_h2h.games == 2

    assert h2h_context.days_since_last_match("A", query, base_m) == 1
    assert h2h_context.days_since_last_match("A", query, grown_m) == 1

    base_rc = h2h_context.team_roster_change("A", query, base_m, base_p, base_s)
    grown_rc = h2h_context.team_roster_change("A", query, grown_m, grown_p, grown_s)
    assert (grown_rc.changed, grown_rc.similarity) == (base_rc.changed, base_rc.similarity)
    assert base_rc.changed is False and base_rc.similarity == pytest.approx(1.0)

    # Moving the cutoff past the poison row changes all three values.
    later = "2026-01-05T00:00:00"
    later_h2h = h2h_context.team_pair_h2h("A", "B", later, grown_m, grown_p, k=20.0)
    assert (later_h2h.wins, later_h2h.games) == (3, 3)
    assert later_h2h.mean != pytest.approx(base_h2h.mean)

    assert h2h_context.days_since_last_match("A", later, grown_m) == 2
    later_rc = h2h_context.team_roster_change("A", later, grown_m, grown_p, grown_s)
    assert later_rc.changed is True
    assert later_rc.similarity == pytest.approx(0.0)


# --------------------------------------------------------------------------
# layering + real-data smoke
# --------------------------------------------------------------------------


def test_no_drivers_import_in_h2h_context():
    # The features/ layering rule: feature modules must not import from
    # drivers/. Assert the literal import is absent from the module source.
    source = Path(h2h_context.__file__).read_text(encoding="utf-8")
    assert "from drivers" not in source
    assert "import drivers" not in source


@pytest.mark.skipif(
    not (
        Path("data/v1/matches.parquet").exists()
        and Path("data/v1/maps.parquet").exists()
        and Path("data/v1/player_map_stats.parquet").exists()
    ),
    reason="materialised v1 dataset not present (run materialize.py first)",
)
def test_real_data_sanity_sane_numbers():
    # Sanity at real v1 scale: every real event_name parses to stage 1 or
    # 2; a real frequently-meeting pair yields a finite in-(0,1) shrunk
    # H2H mean with the a/b symmetry exact; days_since_last_match is None
    # at a team's own first match timestamp and non-negative later; and
    # roster change is well-typed with an in-[0,1] similarity when known.
    matches, maps, pms = h2h_context.load_h2h_context_tables("v1")

    for name in matches["event_name"].unique():
        assert h2h_context.event_stage(name) in (1, 2)

    joined = maps.merge(matches[["match_id", "team1_id", "team2_id", "date"]], on="match_id")
    pair = joined.apply(
        lambda r: tuple(sorted((r["team1_id"], r["team2_id"]))), axis=1
    )
    a, b = pair.value_counts().idxmax()
    latest = pd.to_datetime(matches["date"]).max()
    query = (latest + pd.Timedelta(hours=1)).isoformat()

    ab = h2h_context.team_pair_h2h(a, b, query, matches, maps)
    ba = h2h_context.team_pair_h2h(b, a, query, matches, maps)
    assert math.isfinite(ab.mean) and 0.0 < ab.mean < 1.0
    assert ab.games > 0
    assert ba.games == ab.games
    assert ab.wins + ba.wins == ab.games
    assert ab.mean + ba.mean == pytest.approx(1.0)

    appearances = pd.concat([matches["team1_id"], matches["team2_id"]]).dropna()
    team = appearances.value_counts().idxmax()
    team_matches = matches[
        (matches["team1_id"] == team) | (matches["team2_id"] == team)
    ]
    first = pd.to_datetime(team_matches["date"]).min().isoformat()
    assert h2h_context.days_since_last_match(team, first, matches) is None
    later = h2h_context.days_since_last_match(team, query, matches)
    assert later is not None and later >= 0

    rc = h2h_context.team_roster_change(team, query, matches, maps, pms)
    assert rc.changed in (True, False, None)
    if rc.changed is not None:
        assert rc.similarity is not None and 0.0 <= rc.similarity <= 1.0


# --------------------------------------------------------------------------
# batched h2h_context parity (task 052)
# --------------------------------------------------------------------------


def _h2h_parity_fixture():
    """Build a multi-feature A-vs-B fixture plus a row table.

    Teams ``A`` ("Alpha") and ``B`` ("Beta") play three single-map
    completed matches (m1 01-01, m2 01-03, m3 01-05), plus m2b on
    01-04 where ``A`` plays a new team ``C`` ("Gamma") so the two
    sides' rest gaps differ, with a roster change for A between m1 and
    m2 (players ``p1``/``p2`` swapped for ``p6``/``p7`` — Jaccard
    ``3/7 ~ 0.43 < 0.6``, a declared change) and a stable B roster
    throughout. Each match row carries ``event_name`` "VCT 2026: EMEA
    Stage 2" (stage 2).

    Returns:
        A ``(matches_df, maps_df, pms_df, rows_df)`` tuple; ``rows_df``
        has ``team1_id, team2_id, map_name, date, match_id`` columns.

    Raises:
        Nothing.
    """
    matches_rows = [
        {"match_id": "m1", "date": "2026-01-01T10:00:00", "team1_id": "A",
         "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 2", "status": "completed"},
        {"match_id": "m2", "date": "2026-01-03T10:00:00", "team1_id": "B",
         "team2_id": "A", "team1_name": "Beta", "team2_name": "Alpha",
         "event_name": "VCT 2026: EMEA Stage 2", "status": "completed"},
        {"match_id": "m3", "date": "2026-01-05T10:00:00", "team1_id": "A",
         "team2_id": "B", "team1_name": "Alpha", "team2_name": "Beta",
         "event_name": "VCT 2026: EMEA Stage 2", "status": "completed"},
        {"match_id": "m2b", "date": "2026-01-04T10:00:00", "team1_id": "A",
         "team2_id": "C", "team1_name": "Alpha", "team2_name": "Gamma",
         "event_name": "VCT 2026: EMEA Stage 2", "status": "completed"},
    ]
    maps_rows = [
        {"match_id": "m1", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "A"},
        {"match_id": "m2", "map_index": 0, "map_name": "Bind",
         "team1_score": 13, "team2_score": 10, "winner": "B"},
        {"match_id": "m3", "map_index": 0, "map_name": "Haven",
         "team1_score": 11, "team2_score": 13, "winner": "B"},
        {"match_id": "m2b", "map_index": 0, "map_name": "Bind",
         "team1_score": 13, "team2_score": 9, "winner": "A"},
    ]
    matches_df = _matches_df(matches_rows)
    maps_df = _maps_df(maps_rows)

    pms_rows = []
    roster_a1 = _ROSTER_A
    roster_a2 = ["p6", "p7", "p3", "p4", "p5"]
    roster_b = ["q1", "q2", "q3", "q4", "q5"]

    def add_roster(match, team_name, players, acs_start):
        """Append one side's 5 pms rows for a match.

        Args:
            match: The match id.
            team_name: The side's display name.
            players: The 5 player names.
            acs_start: Base acs value (varied per row).

        Returns:
            None (appends to ``pms_rows``).

        Raises:
            Nothing.
        """
        for idx, name in enumerate(players):
            pms_rows.append(
                {
                    "match_id": match,
                    "map_index": 0,
                    "player_name": name,
                    "team_name": team_name,
                    "rating": 1.0 + 0.1 * idx,
                    "acs": acs_start + idx,
                }
            )

    add_roster("m1", "Alpha", roster_a1, 200)
    add_roster("m1", "Beta", roster_b, 190)
    add_roster("m2", "Alpha", roster_a2, 210)
    add_roster("m2", "Beta", roster_b, 195)
    add_roster("m3", "Alpha", roster_a2, 205)
    add_roster("m3", "Beta", roster_b, 185)
    add_roster("m2b", "Alpha", roster_a2, 200)
    add_roster("m2b", "Gamma", ["c1", "c2", "c3", "c4", "c5"], 180)
    pms_df = _pms_df(pms_rows)

    rows_df = pd.DataFrame(
        [
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": "2026-01-01T10:00:00", "match_id": "m1"},
            {"team1_id": "A", "team2_id": "B", "map_name": "Bind",
             "date": "2026-01-03T10:00:00", "match_id": "m2"},
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": "2026-01-04T10:00:00", "match_id": "m2"},
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": "2026-01-05T10:00:00", "match_id": "m3"},
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": "2026-01-06T10:00:00", "match_id": "m3"},
            {"team1_id": "Z", "team2_id": "Y", "map_name": "Haven",
             "date": "2026-01-06T10:00:00", "match_id": "m3"},
        ]
    )
    return matches_df, maps_df, pms_df, rows_df


def test_batched_h2h_win_rate_centered_bit_exact_parity():
    # batched_h2h_win_rate_centered reproduces the looped single-row
    # team_pair_h2h centered means element-for-element, including the
    # never-played-pair row (full shrinkage -> exactly 0.0).
    matches_df, maps_df, _pms_df, rows_df = _h2h_parity_fixture()
    expected = np.zeros(len(rows_df))
    for i, row in enumerate(rows_df.itertuples(index=False)):
        mean = h2h_context.team_pair_h2h(
            row.team1_id, row.team2_id, row.date, matches_df, maps_df,
            k=h2h_context.DEFAULT_H2H_K,
        ).mean
        expected[i] = mean - h2h_context.H2H_PRIOR
    got = h2h_context.batched_h2h_win_rate_centered(
        rows_df, matches_df, maps_df
    )
    assert np.array_equal(got, expected)
    assert got[-1] == 0.0


def test_batched_event_stage_matches_single_row():
    # The batched stage map reproduces match_event_stage per row, and a
    # row whose match_id is absent raises the same ValueError class as
    # the single-row lookup.
    matches_df, _maps_df, _pms_df, rows_df = _h2h_parity_fixture()
    expected = np.asarray(
        [
            float(h2h_context.match_event_stage(r.match_id, matches_df))
            for r in rows_df.itertuples(index=False)
        ]
    )
    got = h2h_context.batched_event_stage(rows_df, matches_df)
    assert np.array_equal(got, expected)
    assert set(got) == {2.0}
    bad = pd.DataFrame(
        {"team1_id": ["A"], "team2_id": ["B"], "map_name": ["Haven"],
         "date": ["2026-01-06T10:00:00"], "match_id": ["nope"]}
    )
    with pytest.raises(ValueError, match="not present"):
        h2h_context.batched_event_stage(bad, matches_df)


def test_rest_gap_diff_rules():
    # Either None -> 0.0 (including both None); otherwise capped diff.
    assert h2h_context.rest_gap_diff(None, 5) == 0.0
    assert h2h_context.rest_gap_diff(5, None) == 0.0
    assert h2h_context.rest_gap_diff(None, None) == 0.0
    assert h2h_context.rest_gap_diff(3, 1) == 2.0
    assert h2h_context.rest_gap_diff(35, 5) == 25.0
    assert h2h_context.rest_gap_diff(120, 90) == 0.0
    assert h2h_context.rest_gap_diff(30, 29) == 1.0
    assert h2h_context.rest_gap_diff(31, 29) == 1.0
    assert h2h_context.rest_gap_diff(10, 3, cap=7) == 4.0


def test_rest_gap_diff_rejects_bad_cap():
    # cap must be a positive int and not a bool.
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            h2h_context.rest_gap_diff(1, 2, cap=bad)


def test_batched_days_since_diff_rejects_bad_cap():
    # batched_days_since_diff validates cap with the same rule.
    matches_df, _maps_df, _pms_df, rows_df = _h2h_parity_fixture()
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            h2h_context.batched_days_since_diff(
                rows_df, matches_df, cap=bad
            )


def test_batched_days_since_diff_bit_exact_parity():
    # batched_days_since_diff reproduces the looped single-row
    # days_since_last_match rule (either None -> 0.0, else cap 30).
    matches_df, _maps_df, _pms_df, rows_df = _h2h_parity_fixture()
    expected = np.zeros(len(rows_df))
    for i, row in enumerate(rows_df.itertuples(index=False)):
        da = h2h_context.days_since_last_match(
            row.team1_id, row.date, matches_df
        )
        db = h2h_context.days_since_last_match(
            row.team2_id, row.date, matches_df
        )
        if da is None or db is None:
            expected[i] = 0.0
        else:
            expected[i] = float(min(da, 30) - min(db, 30))
    got = h2h_context.batched_days_since_diff(rows_df, matches_df)
    assert np.array_equal(got, expected)


def test_batched_days_since_diff_unequal_gaps_parity():
    # batched_days_since_diff reproduces the looped single-row rule
    # when the two sides' rest gaps differ (the extra 01-04 match
    # gives A a shorter rest than B on 01-05), including at least one
    # nonzero differential.
    matches_df, _maps_df, _pms_df, rows_df = _h2h_parity_fixture()
    expected = np.zeros(len(rows_df))
    for i, row in enumerate(rows_df.itertuples(index=False)):
        da = h2h_context.days_since_last_match(
            row.team1_id, row.date, matches_df
        )
        db = h2h_context.days_since_last_match(
            row.team2_id, row.date, matches_df
        )
        if da is None or db is None:
            expected[i] = 0.0
        else:
            expected[i] = float(min(da, 30) - min(db, 30))
    got = h2h_context.batched_days_since_diff(rows_df, matches_df)
    assert np.array_equal(got, expected)
    assert np.any(got != 0)


def test_batched_days_since_diff_cap_one_none_both_over_30():
    # Fixture with a one-None row (0.0), a >30-vs-recent row (capped
    # nonzero), and a both-over-30 row (0.0), checking bit-exact
    # parity against the single-row loop.
    matches_rows = [
        {"match_id": "m1", "date": "2026-01-01T10:00:00",
         "team1_id": "A", "team2_id": "B", "team1_name": "Alpha",
         "team2_name": "Beta", "event_name": "VCT 2026: EMEA Stage 2",
         "status": "completed"},
        {"match_id": "m2", "date": "2026-01-05T10:00:00",
         "team1_id": "C", "team2_id": "D", "team1_name": "Gamma",
         "team2_name": "Delta", "event_name": "VCT 2026: EMEA Stage 2",
         "status": "completed"},
        {"match_id": "m3", "date": "2026-03-10T10:00:00",
         "team1_id": "B", "team2_id": "D", "team1_name": "Beta",
         "team2_name": "Delta", "event_name": "VCT 2026: EMEA Stage 2",
         "status": "completed"},
    ]
    matches_df = _matches_df(matches_rows)
    rows_df = pd.DataFrame(
        [
            # One-None: A played 01-01, Z never -> 0.0.
            {"team1_id": "A", "team2_id": "Z", "map_name": "Haven",
             "date": "2026-03-20T10:00:00", "match_id": "q1"},
            # A gap 78, B gap 10 -> capped 30 - 10 = 20.
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": "2026-03-20T10:00:00", "match_id": "q2"},
            # A gap 78, C gap 229 -> both capped 30 -> 0.0.
            {"team1_id": "A", "team2_id": "C", "map_name": "Haven",
             "date": "2026-03-20T10:00:00", "match_id": "q3"},
        ]
    )
    expected = np.zeros(len(rows_df))
    for i, row in enumerate(rows_df.itertuples(index=False)):
        da = h2h_context.days_since_last_match(
            row.team1_id, row.date, matches_df
        )
        db = h2h_context.days_since_last_match(
            row.team2_id, row.date, matches_df
        )
        if da is None or db is None:
            expected[i] = 0.0
        else:
            expected[i] = float(min(da, 30) - min(db, 30))
    got = h2h_context.batched_days_since_diff(rows_df, matches_df)
    assert np.array_equal(got, expected)
    assert got[0] == 0.0
    assert got[1] == 20.0
    assert got[2] == 0.0


def test_datetimes_to_ns_int64_unit_agnostic():
    # The same instants encoded in us, ns and s (numpy arrays and a
    # pandas Series) convert to identical int64 nanosecond epochs.
    values = [
        "2026-01-01T10:00:00",
        "2026-01-03T10:00:00",
        "2026-02-05T23:59:59",
    ]
    ns = np.array(values, dtype="datetime64[ns]")
    expected = ns.astype(np.int64)
    us = np.array(values, dtype="datetime64[us]")
    seconds = np.array(values, dtype="datetime64[s]")
    series_us = pd.Series(us)
    assert np.array_equal(h2h_context._datetimes_to_ns_int64(us), expected)
    assert np.array_equal(h2h_context._datetimes_to_ns_int64(ns), expected)
    assert np.array_equal(
        h2h_context._datetimes_to_ns_int64(seconds), expected
    )
    assert np.array_equal(
        h2h_context._datetimes_to_ns_int64(series_us), expected
    )


def test_batched_roster_decay_diff_bit_exact_parity():
    # batched_roster_decay_diff reproduces the looped single-row
    # team_roster_change decay multipliers per row (None -> 1.0
    # fallback included): rows before A's change declare no decay, the
    # row just after it carries the half-life decay, and the unseen
    # team row is 0.0.
    matches_df, maps_df, pms_df, rows_df = _h2h_parity_fixture()
    expected = np.zeros(len(rows_df))
    for i, row in enumerate(rows_df.itertuples(index=False)):
        ra = h2h_context.team_roster_change(
            row.team1_id, row.date, matches_df, maps_df, pms_df
        )
        rb = h2h_context.team_roster_change(
            row.team2_id, row.date, matches_df, maps_df, pms_df
        )
        dec_a = ra.decay_multiplier if ra.decay_multiplier is not None else 1.0
        dec_b = rb.decay_multiplier if rb.decay_multiplier is not None else 1.0
        expected[i] = dec_a - dec_b
    got = h2h_context.batched_roster_decay_diff(rows_df, matches_df, maps_df, pms_df)
    assert np.array_equal(got, expected)


def test_batched_prior_match_flags_match_single_row():
    # batched_prior_match_flags equals days_since_last_match(...) is
    # None inverted, per side and row; covers a never-seen team, a
    # same-day earlier match and a side's first match itself (the
    # strict-< boundary excludes a same-date match).
    matches_df = _matches_df(
        [
            {"match_id": "m1", "date": "2026-01-05T10:00:00",
             "team1_id": "A", "team2_id": "B", "team1_name": "Alpha",
             "team2_name": "Beta", "event_name": "Kickoff",
             "status": "completed"},
            {"match_id": "m2", "date": "2026-01-05T18:00:00",
             "team1_id": "A", "team2_id": "C", "team1_name": "Alpha",
             "team2_name": "Gamma", "event_name": "Kickoff",
             "status": "completed"},
            {"match_id": "m3", "date": "2026-01-04T10:00:00",
             "team1_id": "D", "team2_id": "Z", "team1_name": "Delta",
             "team2_name": "Zeta", "event_name": "Kickoff",
             "status": "scheduled"},
        ]
    )
    rows_df = pd.DataFrame(
        [
            # A's first match itself: neither side has history.
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": "2026-01-05T10:00:00", "match_id": "m1"},
            # C's first match itself: A has m1 (same day, earlier),
            # C has none strictly before.
            {"team1_id": "A", "team2_id": "C", "map_name": "Haven",
             "date": "2026-01-05T18:00:00", "match_id": "m2"},
            # Never-seen team Z and only-scheduled team D.
            {"team1_id": "D", "team2_id": "Z", "map_name": "Haven",
             "date": "2026-01-06T10:00:00", "match_id": "m3"},
            # Both sides have strictly-prior completed matches.
            {"team1_id": "B", "team2_id": "C", "map_name": "Haven",
             "date": "2026-01-06T10:00:00", "match_id": "m3"},
        ]
    )
    has_a, has_b = h2h_context.batched_prior_match_flags(
        rows_df, matches_df
    )
    expected_a = []
    expected_b = []
    for row in rows_df.itertuples(index=False):
        expected_a.append(
            h2h_context.days_since_last_match(
                row.team1_id, row.date, matches_df
            )
            is not None
        )
        expected_b.append(
            h2h_context.days_since_last_match(
                row.team2_id, row.date, matches_df
            )
            is not None
        )
    assert has_a.tolist() == expected_a
    assert has_b.tolist() == expected_b
    assert expected_a == [False, True, False, True]
    assert expected_b == [False, False, False, True]


def test_batched_prior_match_flags_agree_with_days_since_diff():
    # The days_since_diff zero rule (either side None -> 0.0) agrees
    # with the flags on a row with exactly one history side, and the
    # batched output is unchanged by the shared-helper refactor.
    matches_df = _matches_df(
        [
            {"match_id": "m1", "date": "2026-01-01T10:00:00",
             "team1_id": "A", "team2_id": "C", "team1_name": "Alpha",
             "team2_name": "Gamma", "event_name": "Kickoff",
             "status": "completed"},
            {"match_id": "m2", "date": "2025-12-28T10:00:00",
             "team1_id": "C", "team2_id": "B", "team1_name": "Gamma",
             "team2_name": "Beta", "event_name": "Kickoff",
             "status": "completed"},
        ]
    )
    rows_df = pd.DataFrame(
        [
            {"team1_id": "A", "team2_id": "Z", "map_name": "Haven",
             "date": "2026-01-05T10:00:00", "match_id": "m1"},
            {"team1_id": "A", "team2_id": "B", "map_name": "Haven",
             "date": "2026-01-05T10:00:00", "match_id": "m1"},
        ]
    )
    has_a, has_b = h2h_context.batched_prior_match_flags(
        rows_df, matches_df
    )
    days = h2h_context.batched_days_since_diff(rows_df, matches_df)
    both = has_a & has_b
    assert both.tolist() == [False, True]
    assert days[0] == 0.0
    assert days[1] != 0.0
