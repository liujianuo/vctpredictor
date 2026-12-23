"""Tests for sequential Elo ratings and team-parity differentials (M14).

Covers the update-rule primitives (``_expected_score`` / ``_update_pair``),
the league-wide as-of filter, the deterministic full replay
(``_replay_ratings_as_of``), the public ``elo_rating`` /
``elo_differential`` queries, the leakage-safety proof (a map dated
exactly at or after the cutoff never enters the replay; strict ``<``
boundary, order respected), and ordering/determinism guarantees
(``(date, match_id, map_index)`` tie-breaks applied, input row-order
independence). A skip-guarded smoke test repeats the strict-before
assertion at real ``data/v1`` scale.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import elo
from utils import asof

_MATCHES_COLS = ["match_id", "date", "team1_id", "team2_id", "status"]
_MAPS_COLS = [
    "match_id",
    "map_index",
    "map_name",
    "team1_score",
    "team2_score",
    "winner",
]

D1 = "2026-01-01T10:00:00"
D2 = "2026-01-03T10:00:00"

# Hand-computed reference ratings (K=32, initial=1500) for the core
# "A beats B then loses to B" timeline, verified independently against
# the Elo logistic formula rather than against the module under test.
WIN_THEN_LOSS_A = 1498.5304984710244
WIN_THEN_LOSS_B = 1501.4695015289756
THREE_WINS_A = 1543.747133633611
THREE_WINS_B = 1456.252866366389


def _matches_df(rows):
    """Build a matches table with the fixed M8 column set.

    Wraps ``pd.DataFrame`` so every fixture produces the same column
    order/dtypes regardless of which subset of columns a given fixture
    actually needs.

    Args:
        rows: A list of dicts, one per match; each must carry the keys in
            :data:`_MATCHES_COLS` (extra keys are ignored by the
            explicit ``columns=`` ordering).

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


def _core_timeline():
    """Build the A-beats-B-then-loses-to-B timeline.

    Two completed matches: ``m1`` on :data:`D1` where team ``A`` (team1)
    beats ``B`` 13-8, and ``m2`` on :data:`D2` where team ``B`` (team1)
    beats ``A`` 13-8 (so ``A`` loses as team2, exercising both
    orientation states). This is the shared fixture for the leakage and
    ordering tests.

    Returns:
        A ``(matches_df, maps_df)`` tuple built by :func:`_matches_df` /
        :func:`_maps_df`.

    Raises:
        Nothing.
    """
    matches_rows = [
        {"match_id": "m1", "date": D1, "team1_id": "A",
         "team2_id": "B", "status": "completed"},
        {"match_id": "m2", "date": D2, "team1_id": "B",
         "team2_id": "A", "status": "completed"},
    ]
    maps_rows = [
        {"match_id": "m1", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "A"},
        {"match_id": "m2", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "B"},
    ]
    return _matches_df(matches_rows), _maps_df(maps_rows)


# --------------------------------------------------------------------------
# expected score + update pair
# --------------------------------------------------------------------------


def test_expected_score_symmetry_sums_to_one():
    # E_a + E_b == 1 for any pair (E_b is E(a,b) with arguments swapped).
    for ra, rb in [(1500.0, 1500.0), (1600.0, 1400.0), (1200.0, 1800.0)]:
        assert elo._expected_score(ra, rb) + elo._expected_score(rb, ra) == pytest.approx(1.0)


def test_expected_score_spot_values():
    # Equal ratings -> 0.5; 400 points above -> 10/11 ~= 0.909 (the
    # well-known Elo reference point), symmetric below -> 1/11.
    assert elo._expected_score(1500.0, 1500.0) == pytest.approx(0.5)
    assert elo._expected_score(1900.0, 1500.0) == pytest.approx(10.0 / 11.0)
    assert elo._expected_score(1500.0, 1900.0) == pytest.approx(1.0 / 11.0)


def test_update_pair_winner_rises_loser_falls():
    # For any starting ratings, the winner strictly gains and the loser
    # strictly loses, including a huge underdog winning and a huge
    # favorite winning.
    assert elo._update_pair(1500.0, 1500.0, True, 32.0) == pytest.approx((1516.0, 1484.0))
    big_underdog = elo._update_pair(1200.0, 1800.0, True, 32.0)
    assert big_underdog[0] > 1200.0
    assert big_underdog[1] < 1800.0
    big_favorite = elo._update_pair(1800.0, 1200.0, True, 32.0)
    assert big_favorite[0] > 1800.0
    assert big_favorite[1] < 1200.0


def test_update_pair_zero_sum():
    # (R_a' - R_a) == -(R_b' - R_b) because S_a + S_b == 1 and
    # E_a + E_b == 1 in a two-player update.
    for ra, rb in [(1500.0, 1500.0), (1400.0, 1600.0), (1900.0, 1100.0)]:
        new_a, new_b = elo._update_pair(ra, rb, True, 32.0)
        assert (new_a - ra) == pytest.approx(-(new_b - rb))


def test_update_pair_bigger_upset_bigger_swing():
    # A lower-rated winner produces a bigger rating swing than a
    # higher-rated winner, holding K fixed.
    upset_swing = elo._update_pair(1400.0, 1500.0, True, 32.0)[0] - 1400.0
    favorite_swing = elo._update_pair(1600.0, 1500.0, True, 32.0)[0] - 1600.0
    assert upset_swing > favorite_swing


# --------------------------------------------------------------------------
# league-wide as-of filter
# --------------------------------------------------------------------------


def test_league_filter_excludes_exact_and_after():
    # The core leakage pattern: a map dated exactly at the cutoff and a
    # map dated after it must not appear; only strictly-earlier rows do.
    matches_df, maps_df = _core_timeline()

    at_d1 = elo._league_maps_as_of(D1, matches_df, maps_df)
    assert len(at_d1) == 0  # m1 is dated exactly D1 -> excluded

    at_d2 = elo._league_maps_as_of(D2, matches_df, maps_df)
    assert set(at_d2["match_id"]) == {"m1"}  # m2 dated exactly D2 -> excluded

    after = elo._league_maps_as_of("2026-01-04T00:00:00", matches_df, maps_df)
    assert set(after["match_id"]) == {"m1", "m2"}


def test_league_filter_includes_all_teams_not_one_team():
    # The league filter is all-teams: two unrelated matches (A-B and C-D)
    # both strictly before the cutoff must both contribute maps.
    matches_df = _matches_df(
        [
            {"match_id": "m1", "date": "2026-01-01T10:00:00", "team1_id": "A",
             "team2_id": "B", "status": "completed"},
            {"match_id": "m2", "date": "2026-01-01T11:00:00", "team1_id": "C",
             "team2_id": "D", "status": "completed"},
        ]
    )
    maps_df = _maps_df(
        [
            {"match_id": "m1", "map_index": 0, "map_name": "Haven",
             "team1_score": 13, "team2_score": 8, "winner": "A"},
            {"match_id": "m2", "map_index": 0, "map_name": "Bind",
             "team1_score": 13, "team2_score": 8, "winner": "C"},
        ]
    )
    rows = elo._league_maps_as_of("2026-01-02T00:00:00", matches_df, maps_df)
    assert set(rows["match_id"]) == {"m1", "m2"}
    assert set(rows["team1_id"]) == {"A", "C"}


# --------------------------------------------------------------------------
# replay
# --------------------------------------------------------------------------


def test_replay_deterministic():
    # The exact same input replayed twice yields bit-identical ratings
    # (guards float-accumulation nondeterminism from unordered iteration).
    matches_df, maps_df = _core_timeline()
    r1 = elo._replay_ratings_as_of("2026-01-04T00:00:00", matches_df, maps_df)
    r2 = elo._replay_ratings_as_of("2026-01-04T00:00:00", matches_df, maps_df)
    assert r1 == r2


def test_replay_unseen_team_absent_from_dict():
    # A team never referenced in any as-of map is simply absent from the
    # returned dict; callers (elo_rating) default it to initial_rating.
    matches_df, maps_df = _core_timeline()
    ratings = elo._replay_ratings_as_of("2026-01-04T00:00:00", matches_df, maps_df)
    assert "A" in ratings and "B" in ratings
    assert "Z" not in ratings


def test_same_date_match_id_tiebreak_order():
    # Two matches with the identical date but different match_ids:
    # "m_a" (A wins) and "m_b" (A loses). The (date, match_id) tie-break
    # must replay m_a first, so A ends at the win-then-loss value.
    matches_df = _matches_df(
        [
            {"match_id": "m_a", "date": D1, "team1_id": "A",
             "team2_id": "B", "status": "completed"},
            {"match_id": "m_b", "date": D1, "team1_id": "B",
             "team2_id": "A", "status": "completed"},
        ]
    )
    maps_df = _maps_df(
        [
            {"match_id": "m_a", "map_index": 0, "map_name": "Haven",
             "team1_score": 13, "team2_score": 8, "winner": "A"},
            {"match_id": "m_b", "map_index": 0, "map_name": "Haven",
             "team1_score": 13, "team2_score": 8, "winner": "B"},
        ]
    )
    ratings = elo._replay_ratings_as_of("2026-01-02T00:00:00", matches_df, maps_df)
    assert ratings["A"] == pytest.approx(WIN_THEN_LOSS_A)
    assert ratings["B"] == pytest.approx(WIN_THEN_LOSS_B)


def test_map_index_tiebreak_order_within_match():
    # One match with 3 maps at map_index 0/1/2, deliberately listed out
    # of order (2, 0, 1): the (date, match_id, map_index) sort must
    # replay them 0,1,2, matching the hand-computed three-wins value.
    matches_df = _matches_df(
        [{"match_id": "m1", "date": D1, "team1_id": "A",
          "team2_id": "B", "status": "completed"}]
    )
    maps_df = _maps_df(
        [
            {"match_id": "m1", "map_index": 2, "map_name": "Haven",
             "team1_score": 13, "team2_score": 8, "winner": "A"},
            {"match_id": "m1", "map_index": 0, "map_name": "Haven",
             "team1_score": 13, "team2_score": 8, "winner": "A"},
            {"match_id": "m1", "map_index": 1, "map_name": "Haven",
             "team1_score": 13, "team2_score": 8, "winner": "A"},
        ]
    )
    ratings = elo._replay_ratings_as_of("2026-01-02T00:00:00", matches_df, maps_df)
    assert ratings["A"] == pytest.approx(THREE_WINS_A)
    assert ratings["B"] == pytest.approx(THREE_WINS_B)


def test_input_row_order_independent():
    # Shuffling the row order of both input frames (but not the logical
    # event order) leaves the replay result unchanged, proving the sort
    # is independent of input row order.
    matches_df, maps_df = _core_timeline()
    expected = elo._replay_ratings_as_of("2026-01-04T00:00:00", matches_df, maps_df)
    shuffled_m = matches_df.sample(frac=1.0, random_state=0)
    shuffled_p = maps_df.sample(frac=1.0, random_state=0)
    got = elo._replay_ratings_as_of("2026-01-04T00:00:00", shuffled_m, shuffled_p)
    assert got == expected


def test_tied_map_raises():
    # A finished map with tied scores is impossible; the replay rejects
    # it loudly rather than silently defining a draw score.
    matches_df = _matches_df(
        [{"match_id": "m1", "date": D1, "team1_id": "A",
          "team2_id": "B", "status": "completed"}]
    )
    maps_df = _maps_df(
        [{"match_id": "m1", "map_index": 0, "map_name": "Haven",
          "team1_score": 12, "team2_score": 12, "winner": "A"}]
    )
    with pytest.raises(ValueError, match="tied scores"):
        elo.elo_rating("A", "2026-01-02T00:00:00", matches_df, maps_df)


def test_null_score_on_finished_map_raises_not_silently_misattributed():
    # A "finished" map (winner non-null) with a NaN team1_score must
    # raise ValueError before the tie comparison: IEEE-754 NaN compares
    # neither equal nor greater to anything, so the unguarded code path
    # would silently record team2 as the winner instead of failing.
    matches_df = _matches_df(
        [{"match_id": "m1", "date": D1, "team1_id": "A",
          "team2_id": "B", "status": "completed"}]
    )
    maps_df = _maps_df(
        [{"match_id": "m1", "map_index": 0, "map_name": "Haven",
          "team1_score": float("nan"), "team2_score": 8, "winner": "A"}]
    )
    with pytest.raises(ValueError, match="null/NaN"):
        elo.elo_rating("A", "2026-01-02T00:00:00", matches_df, maps_df)


def test_null_score_team2_raises():
    # The same guard fires when the *other* score column is NaN.
    matches_df = _matches_df(
        [{"match_id": "m1", "date": D1, "team1_id": "A",
          "team2_id": "B", "status": "completed"}]
    )
    maps_df = _maps_df(
        [{"match_id": "m1", "map_index": 0, "map_name": "Haven",
          "team1_score": 13, "team2_score": float("nan"), "winner": "A"}]
    )
    with pytest.raises(ValueError, match="null/NaN"):
        elo.elo_rating("A", "2026-01-02T00:00:00", matches_df, maps_df)


def test_tie_still_raises_tie_message_not_null_message():
    # Check ordering: a genuine tie (both scores non-null) hits the tie
    # branch, whose message mentions "tied scores", never the
    # null-score branch added before it (a null score is not a tie and
    # must not be reported as one).
    matches_df = _matches_df(
        [{"match_id": "m1", "date": D1, "team1_id": "A",
          "team2_id": "B", "status": "completed"}]
    )
    maps_df = _maps_df(
        [{"match_id": "m1", "map_index": 0, "map_name": "Haven",
          "team1_score": 12, "team2_score": 12, "winner": "A"}]
    )
    with pytest.raises(ValueError, match="tied scores") as excinfo:
        elo.elo_rating("A", "2026-01-02T00:00:00", matches_df, maps_df)
    assert "null" not in str(excinfo.value)


# --------------------------------------------------------------------------
# elo_rating
# --------------------------------------------------------------------------


def test_elo_rating_unseen_team_returns_initial():
    # A team with no as-of maps returns exactly initial_rating, and an
    # overridden initial_rating is returned verbatim for the unseen case.
    matches_df, maps_df = _core_timeline()
    assert elo.elo_rating("Z", "2026-01-04T00:00:00", matches_df, maps_df) == 1500.0
    assert elo.elo_rating("Z", "2026-01-04T00:00:00", matches_df, maps_df,
                          initial_rating=1600.0) == 1600.0


def test_elo_rating_one_win_above_one_loss_below_initial():
    # Between D1 and D2 only m1 has happened: the winner (A) is above
    # initial and the loser (B) is below initial.
    matches_df, maps_df = _core_timeline()
    assert elo.elo_rating("A", "2026-01-02T00:00:00", matches_df, maps_df) == pytest.approx(1516.0)
    assert elo.elo_rating("B", "2026-01-02T00:00:00", matches_df, maps_df) == pytest.approx(1484.0)
    assert elo.elo_rating("A", "2026-01-02T00:00:00", matches_df, maps_df) > 1500.0
    assert elo.elo_rating("B", "2026-01-02T00:00:00", matches_df, maps_df) < 1500.0


@pytest.mark.parametrize("bad_k", [0.0, -1.0, float("nan"), float("inf")])
def test_elo_rating_invalid_k_raises(bad_k):
    # k must be a positive finite real number.
    matches_df, maps_df = _core_timeline()
    with pytest.raises(ValueError, match="k must be"):
        elo.elo_rating("A", "2026-01-04T00:00:00", matches_df, maps_df, k=bad_k)


@pytest.mark.parametrize("bad_init", [float("nan"), float("inf")])
def test_elo_rating_invalid_initial_rating_raises(bad_init):
    # initial_rating must be a finite real number.
    matches_df, maps_df = _core_timeline()
    with pytest.raises(ValueError, match="initial_rating must be"):
        elo.elo_rating("A", "2026-01-04T00:00:00", matches_df, maps_df,
                       initial_rating=bad_init)


# --------------------------------------------------------------------------
# elo_differential
# --------------------------------------------------------------------------


def test_elo_differential_signed_and_abs():
    # differential == rating_a - rating_b exactly; abs_differential ==
    # abs(differential) exactly; and the after-D2 values match the
    # hand-computed win-then-loss replay.
    matches_df, maps_df = _core_timeline()
    d = elo.elo_differential("A", "B", "2026-01-04T00:00:00", matches_df, maps_df)
    assert d.rating_a == pytest.approx(WIN_THEN_LOSS_A)
    assert d.rating_b == pytest.approx(WIN_THEN_LOSS_B)
    assert d.differential == pytest.approx(d.rating_a - d.rating_b)
    assert d.abs_differential == pytest.approx(abs(d.differential))
    assert d.abs_differential > 0.0


def test_elo_differential_swap_negates_signed_keeps_abs():
    # Swapping the two team ids negates differential but leaves
    # abs_differential unchanged (the core signed+absolute parity
    # contract roadmap M14 asks for).
    matches_df, maps_df = _core_timeline()
    d_ab = elo.elo_differential("A", "B", "2026-01-04T00:00:00", matches_df, maps_df)
    d_ba = elo.elo_differential("B", "A", "2026-01-04T00:00:00", matches_df, maps_df)
    assert d_ba.differential == pytest.approx(-d_ab.differential)
    assert d_ba.abs_differential == pytest.approx(d_ab.abs_differential)


def test_elo_differential_two_unseen_zero():
    # Two unseen teams yield differential == 0.0 and abs_differential ==
    # 0.0 (both default to initial_rating).
    matches_df, maps_df = _core_timeline()
    d = elo.elo_differential("X", "Y", "2026-01-04T00:00:00", matches_df, maps_df)
    assert d.rating_a == 1500.0 and d.rating_b == 1500.0
    assert d.differential == 0.0
    assert d.abs_differential == 0.0


def test_elo_differential_uses_single_replay(monkeypatch):
    # elo_differential must compute both ratings from one shared replay,
    # not two independent elo_rating calls (which would replay twice).
    matches_df, maps_df = _core_timeline()
    calls = []
    original = elo._replay_ratings_as_of

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(elo, "_replay_ratings_as_of", counting)
    elo.elo_differential("A", "B", "2026-01-04T00:00:00", matches_df, maps_df)
    assert len(calls) == 1


# --------------------------------------------------------------------------
# leakage safety
# --------------------------------------------------------------------------


def test_leakage_strict_boundary_and_order():
    # The load-bearing leakage proof: (a) at D1 (== the first map's date)
    # the rating is still initial — the exactly-equal map is excluded;
    # (b) between D1 and D2 it reflects only the D1 win; (c) after D2 it
    # reflects both updates in chronological order (win then loss).
    matches_df, maps_df = _core_timeline()

    at_d1 = elo.elo_rating("A", D1, matches_df, maps_df)
    assert at_d1 == pytest.approx(1500.0)  # (a) strict < excludes m1

    between = elo.elo_rating("A", "2026-01-02T00:00:00", matches_df, maps_df)
    assert between == pytest.approx(1516.0)  # (b) only the D1 win

    after = elo.elo_rating("A", "2026-01-04T00:00:00", matches_df, maps_df)
    assert after == pytest.approx(WIN_THEN_LOSS_A)  # (c) both, in order


def test_leakage_order_matters_not_reversed():
    # Applying the two updates in reverse order (loss first, then win)
    # yields a different rating, proving the replay respects the true
    # chronological order rather than any other permutation.
    matches_df, maps_df = _core_timeline()
    actual = elo.elo_rating("A", "2026-01-04T00:00:00", matches_df, maps_df)
    reversed_rating = 1501.4695015289756  # loss-then-win result for A
    assert actual == pytest.approx(WIN_THEN_LOSS_A)
    assert actual != pytest.approx(reversed_rating)
    assert abs(actual - reversed_rating) > 1e-6


@pytest.mark.parametrize(
    "query",
    [D1, "2026-01-02T00:00:00", "2026-01-04T00:00:00"],
)
def test_map_dated_at_or_after_query_never_changes_rating(query):
    # A poison map (A wins) dated exactly at the query date must never
    # change the result of a query at that date, for several query dates
    # sprinkled through the timeline.
    matches_df, maps_df = _core_timeline()
    base = elo.elo_rating("A", query, matches_df, maps_df)

    poison_m = _matches_df(
        [{"match_id": "poison", "date": query, "team1_id": "A",
          "team2_id": "C", "status": "completed"}]
    )
    poison_p = _maps_df(
        [{"match_id": "poison", "map_index": 0, "map_name": "Haven",
          "team1_score": 13, "team2_score": 8, "winner": "A"}]
    )
    grown_m = pd.concat([matches_df, poison_m], ignore_index=True)
    grown_p = pd.concat([maps_df, poison_p], ignore_index=True)
    assert elo.elo_rating("A", query, grown_m, grown_p) == base


@pytest.mark.skipif(
    not (
        Path("data/v1/matches.parquet").exists()
        and Path("data/v1/maps.parquet").exists()
    ),
    reason="materialised v1 dataset not present (run materialize.py first)",
)
def test_real_scale_replay_strictly_before():
    # The strict-before assertion at real v1 scale: the league filter's
    # surviving maps are exactly the finished maps of completed matches
    # dated < a mid-dataset cutoff (cross-checked against a manual
    # matches_df[match.date < cutoff] count).
    matches_df, maps_df = asof.load_asof_tables("v1")

    dates = pd.to_datetime(matches_df["date"]).sort_values()
    cutoff = dates.iloc[len(dates) // 2]
    cutoff_str = cutoff.isoformat()

    rows = elo._league_maps_as_of(cutoff_str, matches_df, maps_df)

    expected_matches = matches_df[pd.to_datetime(matches_df["date"]) < cutoff]
    expected_maps = maps_df[
        maps_df["match_id"].isin(set(expected_matches["match_id"]))
        & maps_df["winner"].notna()
    ]
    assert len(rows) == len(expected_maps)
    assert set(rows["match_id"]) == set(expected_maps["match_id"])
    assert len(rows) > 0
    assert (pd.to_datetime(rows["date"]) < cutoff).all()


# --------------------------------------------------------------------------
# batched elo differential parity (task 052)
# --------------------------------------------------------------------------


def _parity_row_tables():
    """Build a multi-team, multi-map fixture plus a row table for parity.

    Three teams (``A``/``B``/``C``) across four completed matches over
    four dates, ``A`` playing ``B`` twice (a two-map Bo3 at ``d2``) and
    ``C`` playing each of them once, so the batched ledger must resolve
    ratings that depend on the whole league's replay, not just one
    pair's history. The row table queries each match's own date (the
    real assembler shape: a row's cutoff is its own match's date), plus
    one row for a wholly unseen team ``Z`` so the
    ``initial_rating``-default path is exercised in the same call.

    Returns:
        A ``(matches_df, maps_df, rows_df)`` tuple: the two tables plus
        a row table with ``team1_id, team2_id, date`` columns.

    Raises:
        Nothing.
    """
    d1, d2, d3, d4 = (
        "2026-01-01T10:00:00",
        "2026-01-03T10:00:00",
        "2026-01-05T10:00:00",
        "2026-01-07T10:00:00",
    )
    matches_rows = [
        {"match_id": "m1", "date": d1, "team1_id": "A", "team2_id": "B",
         "status": "completed"},
        {"match_id": "m2", "date": d2, "team1_id": "B", "team2_id": "A",
         "status": "completed"},
        {"match_id": "m3", "date": d3, "team1_id": "A", "team2_id": "C",
         "status": "completed"},
        {"match_id": "m4", "date": d4, "team1_id": "C", "team2_id": "B",
         "status": "completed"},
    ]
    maps_rows = [
        {"match_id": "m1", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "A"},
        {"match_id": "m2", "map_index": 0, "map_name": "Bind",
         "team1_score": 11, "team2_score": 13, "winner": "A"},
        {"match_id": "m2", "map_index": 1, "map_name": "Haven",
         "team1_score": 13, "team2_score": 10, "winner": "B"},
        {"match_id": "m3", "map_index": 0, "map_name": "Split",
         "team1_score": 13, "team2_score": 5, "winner": "A"},
        {"match_id": "m4", "map_index": 0, "map_name": "Lotus",
         "team1_score": 13, "team2_score": 11, "winner": "C"},
    ]
    matches_df = _matches_df(matches_rows)
    maps_df = _maps_df(maps_rows)
    rows_df = pd.DataFrame(
        [
            {"team1_id": "A", "team2_id": "B", "date": d1},
            {"team1_id": "A", "team2_id": "B", "date": d2},
            {"team1_id": "A", "team2_id": "C", "date": d3},
            {"team1_id": "C", "team2_id": "B", "date": d4},
            {"team1_id": "B", "team2_id": "A", "date": d4},
            {"team1_id": "Z", "team2_id": "A", "date": d4},
        ]
    )
    return matches_df, maps_df, rows_df


def test_batched_elo_differential_bit_exact_parity():
    # The batched path must reproduce, element-for-element, the looped
    # single-row elo_differential per row (no tolerance): the same
    # league replay folded once vs. once per row. Includes the unseen
    # team Z defaulting to initial_rating on both sides of the diff.
    matches_df, maps_df, rows_df = _parity_row_tables()
    expected = np.zeros(len(rows_df))
    for i, row in enumerate(rows_df.itertuples(index=False)):
        d = elo.elo_differential(
            row.team1_id,
            row.team2_id,
            row.date,
            matches_df,
            maps_df,
            k=elo.DEFAULT_K,
            initial_rating=elo.INITIAL_RATING,
        )
        expected[i] = d.differential
    got = elo.batched_elo_differential(
        rows_df, matches_df, maps_df,
        k=elo.DEFAULT_K,
        initial_rating=elo.INITIAL_RATING,
    )
    assert got.shape == (len(rows_df),)
    assert np.array_equal(got, expected)
    # The unseen-team row is exactly initial - (A's rating at d4).
    assert got[-1] == pytest.approx(
        1500.0 - elo.elo_rating("A", "2026-01-07T10:00:00", matches_df, maps_df)
    )


def test_batched_elo_differential_same_results_on_shuffled_maps_rows():
    # The ledger and the replay sort by (date, match_id, map_index), so
    # shuffling the maps table's row order must not change either path
    # — and both must stay bit-identical to each other.
    matches_df, maps_df, rows_df = _parity_row_tables()
    got = elo.batched_elo_differential(rows_df, matches_df, maps_df)
    shuffled = maps_df.sample(frac=1.0, random_state=7)
    got_shuffled = elo.batched_elo_differential(rows_df, matches_df, shuffled)
    assert np.array_equal(got, got_shuffled)


# --------------------------------------------------------------------------
# cold-start initial ratings (task 143 / M55c1)
# --------------------------------------------------------------------------


def _cross_region_tables():
    """Build a small two-region tables fixture for prior threading.

    Two EMEA teams (``A``, ``B``) and one Americas team (``C``) play
    same-region and cross-region completed matches so the region-strength
    estimator has cross-region maps to fit.

    Returns:
        A ``(matches_df, maps_df)`` tuple with a ``region`` column on
        the matches table.

    Raises:
        Nothing.
    """
    matches_rows = [
        {"match_id": "m1", "date": "2026-01-01T10:00:00", "team1_id": "A",
         "team2_id": "B", "status": "completed", "region": "emea"},
        {"match_id": "m2", "date": "2026-01-03T10:00:00", "team1_id": "C",
         "team2_id": "A", "status": "completed",
         "region": "international"},
        {"match_id": "m3", "date": "2026-01-05T10:00:00", "team1_id": "B",
         "team2_id": "C", "status": "completed",
         "region": "international"},
    ]
    maps_rows = [
        {"match_id": "m1", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "A"},
        {"match_id": "m2", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "C"},
        {"match_id": "m3", "map_index": 0, "map_name": "Haven",
         "team1_score": 13, "team2_score": 8, "winner": "B"},
    ]
    columns = _MATCHES_COLS + ["region"]
    return (
        pd.DataFrame(matches_rows, columns=columns),
        _maps_df(maps_rows),
    )


def test_initial_ratings_none_and_empty_are_identical():
    # None and {} must reproduce the default path exactly, for every
    # threaded public entry point (single, batched and region strength).
    matches_df, maps_df, rows_df = _parity_row_tables()
    cross_matches, cross_maps = _cross_region_tables()
    for mapping in (None, {}):
        assert elo.elo_rating(
            "A", "2026-01-04T00:00:00", matches_df, maps_df,
            initial_ratings=mapping,
        ) == elo.elo_rating("A", "2026-01-04T00:00:00", matches_df, maps_df)
        base_diff = elo.elo_differential(
            "A", "B", "2026-01-04T00:00:00", matches_df, maps_df
        )
        with_map = elo.elo_differential(
            "A", "B", "2026-01-04T00:00:00", matches_df, maps_df,
            initial_ratings=mapping,
        )
        assert with_map == base_diff
        base_batched = elo.batched_elo_differential(
            rows_df, matches_df, maps_df
        )
        assert np.array_equal(
            base_batched,
            elo.batched_elo_differential(
                rows_df, matches_df, maps_df, initial_ratings=mapping
            ),
        )
        region_df = pd.DataFrame(
            [
                {"team1_id": "C", "team2_id": "A",
                 "date": "2026-01-06T00:00:00"},
                {"team1_id": "A", "team2_id": "B",
                 "date": "2026-01-06T00:00:00"},
            ]
        )
        base_region = elo.batched_region_strength_diff(
            region_df, cross_matches, cross_maps
        )
        assert np.array_equal(
            base_region,
            elo.batched_region_strength_diff(
                region_df, cross_matches, cross_maps,
                initial_ratings=mapping,
            ),
        )


def test_prior_key_first_map_update_uses_prior():
    # A prior key's first map starts from its prior: A starts at 1600
    # against B's 1500 and beats B, so A's rating is 1600 + 32*(1 - E)
    # with E = 1 / (1 + 10 ** ((1500 - 1600) / 400)).
    matches_df, maps_df = _core_timeline()
    cutoff = "2026-01-02T00:00:00"
    expected_a = 1.0 / (1.0 + 10.0 ** ((1500.0 - 1600.0) / 400.0))
    expected_rating = 1600.0 + 32.0 * (1.0 - expected_a)
    got = elo.elo_rating(
        "A", cutoff, matches_df, maps_df,
        initial_ratings={"A": 1600.0},
    )
    assert got == pytest.approx(expected_rating)
    assert got != pytest.approx(1516.0)
    # B (not in the mapping) still starts at 1500 and loses accordingly.
    expected_b = 1500.0 + 32.0 * (0.0 - (1.0 - expected_a))
    assert elo.elo_rating(
        "B", cutoff, matches_df, maps_df,
        initial_ratings={"A": 1600.0},
    ) == pytest.approx(expected_b)


def test_unseen_prior_key_returns_prior_single_and_batched():
    # A key with a prior and no as-of history returns the prior from
    # both the single-row (elo_rating/elo_differential) and batched
    # entry points.
    matches_df, maps_df, rows_df = _parity_row_tables()
    mapping = {"Z": 1425.0}
    assert elo.elo_rating(
        "Z", "2026-01-07T10:00:00", matches_df, maps_df,
        initial_ratings=mapping,
    ) == 1425.0
    single = elo.elo_differential(
        "Z", "Y", "2026-01-07T10:00:00", matches_df, maps_df,
        initial_ratings=mapping,
    )
    assert single.rating_a == 1425.0
    assert single.rating_b == 1500.0
    assert single.differential == -75.0
    batched = elo.batched_elo_differential(
        rows_df, matches_df, maps_df, initial_ratings=mapping
    )
    # The last row is team1 Z vs team2 A at d4: 1425 - A's rating.
    assert batched[-1] == pytest.approx(
        1425.0 - elo.elo_rating(
            "A", "2026-01-07T10:00:00", matches_df, maps_df
        )
    )


def test_batched_matches_single_row_with_mapping():
    # Every row of the batched Elo differential and the batched region
    # strength difference must equal the single-row value bit-for-bit
    # when a mapping is supplied (including unseen prior keys).
    matches_df, maps_df, rows_df = _parity_row_tables()
    mapping = {"A": 1650.0, "Z": 1400.0}
    expected = np.zeros(len(rows_df))
    for i, row in enumerate(rows_df.itertuples(index=False)):
        d = elo.elo_differential(
            row.team1_id, row.team2_id, row.date, matches_df, maps_df,
            initial_ratings=mapping,
        )
        expected[i] = d.differential
    got = elo.batched_elo_differential(
        rows_df, matches_df, maps_df, initial_ratings=mapping
    )
    assert np.array_equal(got, expected)
    cross_matches, cross_maps = _cross_region_tables()
    region_df = pd.DataFrame(
        [
            {"team1_id": "C", "team2_id": "A",
             "date": "2026-01-06T00:00:00"},
            {"team1_id": "B", "team2_id": "C",
             "date": "2026-01-06T00:00:00"},
            {"team1_id": "A", "team2_id": "B",
             "date": "2026-01-06T00:00:00"},
        ]
    )
    region_mapping = {"A": 1620.0}
    regions = elo.team_league_regions(cross_matches)
    expected_region = np.zeros(len(region_df))
    for i, row in enumerate(region_df.itertuples(index=False)):
        r1 = regions.get(row.team1_id)
        r2 = regions.get(row.team2_id)
        if r1 is None or r2 is None or r1 == r2:
            continue
        offsets = elo.region_strength_as_of(
            row.date, cross_matches, cross_maps,
            initial_ratings=region_mapping,
        ).offsets
        expected_region[i] = offsets[r1] - offsets[r2]
    got_region = elo.batched_region_strength_diff(
        region_df, cross_matches, cross_maps,
        initial_ratings=region_mapping,
    )
    assert np.array_equal(got_region, expected_region)


def test_ratings_as_of_equals_replay_and_strict_before():
    # ratings_as_of is the validated public replay wrapper: it equals
    # the internal replay, excludes the map dated exactly at the cutoff
    # (strict <), and honours a prior mapping.
    matches_df, maps_df = _core_timeline()
    assert elo.ratings_as_of(D1, matches_df, maps_df) == {}
    assert elo.ratings_as_of("2026-01-02T00:00:00", matches_df, maps_df) == (
        elo._replay_ratings_as_of("2026-01-02T00:00:00", matches_df, maps_df)
    )
    assert elo.ratings_as_of(D1, matches_df, maps_df) == {}
    after = elo.ratings_as_of(
        "2026-01-04T00:00:00", matches_df, maps_df,
        initial_ratings={"A": 1600.0},
    )
    assert after == elo._replay_ratings_as_of(
        "2026-01-04T00:00:00", matches_df, maps_df,
        initial_ratings={"A": 1600.0},
    )
    assert after["A"] != pytest.approx(WIN_THEN_LOSS_A)


def test_validate_initial_ratings_accepts_none_and_empty():
    # None and empty mappings mean no override and normalise to {}.
    assert elo._validate_initial_ratings(None) == {}
    assert elo._validate_initial_ratings({}) == {}
    assert elo._validate_initial_ratings({"A": 1600}) == {"A": 1600.0}
    assert isinstance(elo._validate_initial_ratings({"A": 1600})["A"], float)


def test_validate_initial_ratings_type_and_value_errors():
    # Non-mapping and non-str keys raise TypeError; bool, non-real,
    # NaN and infinite values raise ValueError.
    matches_df, maps_df = _core_timeline()
    with pytest.raises(TypeError):
        elo._validate_initial_ratings([("A", 1600.0)])
    with pytest.raises(TypeError):
        elo._validate_initial_ratings({1: 1600.0})
    for bad in (True, False, "1600", None, float("nan"),
                float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            elo._validate_initial_ratings({"A": bad})
    with pytest.raises(TypeError):
        elo.elo_rating(
            "A", D1, matches_df, maps_df, initial_ratings=[("A", 1600.0)]
        )
    with pytest.raises(ValueError):
        elo.elo_differential(
            "A", "B", D1, matches_df, maps_df,
            initial_ratings={"A": float("nan")},
        )
    with pytest.raises(ValueError):
        elo.batched_elo_differential(
            pd.DataFrame({"team1_id": [], "team2_id": [], "date": []}),
            matches_df,
            maps_df,
            initial_ratings={"A": True},
        )
    with pytest.raises(TypeError):
        elo.ratings_as_of(D1, matches_df, maps_df, initial_ratings={1: 1.0})


# --------------------------------------------------------------------------
# M43.5c SeasonPolicy (task 147)
# --------------------------------------------------------------------------


def _season_matches(matches_df, maps_df):
    """Build a matches/maps pair for a compact list of one-map matches.

    Args:
        matches_df: A list of ``(match_id, date, team1_id, team2_id,
            team1_score, team2_score)`` tuples, already in chronological
            order.
        maps_df: Unused placeholder retained so callers can pass
            fixtures uniformly (must be ``None``).

    Returns:
        A ``(matches_df, maps_df)`` tuple built by :func:`_matches_df` /
        :func:`_maps_df` with one map per match.

    Raises:
        ValueError: If ``maps_df`` is not ``None``.
    """
    if maps_df is not None:
        raise ValueError("maps_df must be None")
    match_rows = []
    map_rows = []
    for match_id, date, team1, team2, score1, score2 in matches_df:
        match_rows.append(
            {
                "match_id": match_id,
                "date": date,
                "team1_id": team1,
                "team2_id": team2,
                "status": "completed",
            }
        )
        map_rows.append(
            {
                "match_id": match_id,
                "map_index": 0,
                "map_name": "Haven",
                "team1_score": score1,
                "team2_score": score2,
                "winner": team1 if score1 > score2 else team2,
            }
        )
    return _matches_df(match_rows), _maps_df(map_rows)


def _run_policy_fold(rows, k=32.0, initial=1500.0, policy=None,
                     initial_ratings=None):
    """Run the Elo fold over a one-map-per-match league fixture.

    Args:
        rows: A list of ``(match_id, date, team1_id, team2_id,
            team1_score, team2_score)`` tuples.
        k: The K-factor to use.
        initial: The starting rating.
        policy: Optional ``SeasonPolicy`` passed to the fold.
        initial_ratings: Optional per-team prior mapping.

    Returns:
        The ``(ratings, matches_df, maps_df)`` triple: post-fold
        ratings and the built tables.

    Raises:
        Nothing (the fold's own errors propagate).
    """
    matches_df, maps_df = _season_matches(rows, None)
    ratings, _ledger = elo._fold_map_sequence(
        elo._league_maps_subset(matches_df, maps_df),
        k,
        initial,
        record_ledger=False,
        initial_ratings=initial_ratings,
        season_policy=policy,
    )
    return ratings, matches_df, maps_df


def test_season_policy_default_is_identity():
    # The default instance carries the identity values and validates
    # to plain floats/ints.
    policy = elo.SeasonPolicy()
    assert policy.regress_fraction == 0.0
    assert policy.boost_k_multiplier == 1.0
    assert policy.boost_maps == 0
    assert elo._validate_season_policy(None) is None
    assert elo._validate_season_policy(policy) is policy


def test_season_policy_validation_errors():
    # Out-of-range, non-finite, bool and wrong-type fields all raise.
    for bad in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            elo.SeasonPolicy(regress_fraction=bad)
    for bad in (0.99, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            elo.SeasonPolicy(boost_k_multiplier=bad)
    for bad in (-1, True, False, 6.0, "6"):
        with pytest.raises(ValueError):
            elo.SeasonPolicy(boost_maps=bad)
    with pytest.raises(ValueError):
        elo._validate_season_policy({"regress_fraction": 0.1})


def test_season_regression_after_boundary_exact():
    # r = 0.5 regresses each team halfway to 1500 before the first map
    # of the new season, then applies the standard update.
    rows = [
        ("m1", "2023-03-01", "A", "B", 13, 5),
        ("m2", "2024-03-01", "A", "B", 13, 5),
    ]
    policy = elo.SeasonPolicy(regress_fraction=0.5)
    ratings, _matches_df, _maps_df = _run_policy_fold(
        rows, policy=policy
    )
    a_before = 1500.0 + 0.5 * (1516.0 - 1500.0)
    b_before = 1500.0 + 0.5 * (1484.0 - 1500.0)
    expected_a, expected_b = elo._update_pair(
        a_before, b_before, True, 32.0
    )
    assert ratings["A"] == expected_a
    assert ratings["B"] == expected_b


def test_season_double_regression_after_skipped_season():
    # A skipped season means two boundaries crossed, so (1 - r)^2.
    rows = [
        ("m1", "2023-03-01", "A", "B", 13, 5),
        ("m2", "2025-03-01", "A", "B", 13, 5),
    ]
    policy = elo.SeasonPolicy(regress_fraction=0.5)
    ratings, _matches_df, _maps_df = _run_policy_fold(
        rows, policy=policy
    )
    a_before = 1500.0 + 0.25 * (1516.0 - 1500.0)
    b_before = 1500.0 + 0.25 * (1484.0 - 1500.0)
    expected_a, expected_b = elo._update_pair(
        a_before, b_before, True, 32.0
    )
    assert ratings["A"] == expected_a
    assert ratings["B"] == expected_b


def test_season_boost_counts_maps_per_team_per_season():
    # N = 2: A's maps 1-2 are boosted, map 3 plain; C's debut map is
    # its own map 1 and is boosted even though A's same map is plain.
    rows = [
        ("m1", "2024-01-01", "A", "B", 13, 5),
        ("m2", "2024-01-02", "A", "B", 13, 5),
        ("m3", "2024-01-03", "A", "B", 13, 5),
        ("m4", "2024-01-04", "A", "C", 13, 5),
    ]
    policy = elo.SeasonPolicy(
        boost_k_multiplier=2.0, boost_maps=2
    )
    ratings, _matches_df, _maps_df = _run_policy_fold(
        rows, k=32.0, policy=policy
    )
    a, b = 1500.0, 1500.0
    for _ in range(2):
        a, b = elo._update_pair(a, b, True, 64.0)
    a, b = elo._update_pair(a, b, True, 32.0)
    a_before_m4 = a
    c_before_m4 = 1500.0
    a, c = elo._update_pair_with_ks(
        a_before_m4, c_before_m4, True, 32.0, 64.0
    )
    assert ratings["A"] == a
    assert ratings["B"] == b
    assert ratings["C"] == c


def test_season_boost_update_not_zero_sum():
    # When only one side is boosted (A on map 3 plain, C on debut map
    # boosted), the pair sum moves away from 3000.
    rows = [
        ("m1", "2024-01-01", "A", "B", 13, 5),
        ("m2", "2024-01-02", "A", "B", 13, 5),
        ("m3", "2024-01-03", "A", "B", 13, 5),
        ("m4", "2024-01-04", "A", "C", 13, 5),
    ]
    policy = elo.SeasonPolicy(
        boost_k_multiplier=2.0, boost_maps=2
    )
    matches_df, maps_df = _season_matches(rows, None)
    ratings, _ledger = elo._fold_map_sequence(
        elo._league_maps_subset(matches_df, maps_df),
        32.0,
        1500.0,
        record_ledger=False,
        season_policy=policy,
    )
    assert ratings["A"] + ratings["C"] != 3000.0


def test_season_policy_none_and_identity_bit_identical():
    # None and SeasonPolicy() give the same fold, single-row and
    # batched values on a multi-season league.
    rows = [
        ("m1", "2023-03-01", "A", "B", 13, 5),
        ("m2", "2024-03-01", "A", "B", 13, 8),
        ("m3", "2025-03-01", "A", "C", 13, 11),
        ("m4", "2025-04-01", "B", "C", 13, 7),
    ]
    matches_df, maps_df = _season_matches(rows, None)
    maps = elo._league_maps_subset(matches_df, maps_df)
    none_ratings, none_ledger = elo._fold_map_sequence(
        maps, 32.0, 1500.0, record_ledger=True
    )
    ident_ratings, ident_ledger = elo._fold_map_sequence(
        maps,
        32.0,
        1500.0,
        record_ledger=True,
        season_policy=elo.SeasonPolicy(),
    )
    assert none_ratings == ident_ratings
    assert none_ledger == ident_ledger
    query = "2025-05-01"
    none_single = elo.elo_differential(
        "A", "C", query, matches_df, maps_df
    )
    ident_single = elo.elo_differential(
        "A",
        "C",
        query,
        matches_df,
        maps_df,
        season_policy=elo.SeasonPolicy(),
    )
    assert none_single == ident_single
    query_rows = pd.DataFrame(
        {
            "team1_id": ["A", "B"],
            "team2_id": ["C", "A"],
            "date": [query, "2024-04-01"],
        }
    )
    none_batch = elo.batched_elo_differential(
        query_rows, matches_df, maps_df
    )
    ident_batch = elo.batched_elo_differential(
        query_rows,
        matches_df,
        maps_df,
        season_policy=elo.SeasonPolicy(),
    )
    assert np.array_equal(none_batch, ident_batch)


def test_season_policy_with_initial_ratings_debut_not_regressed():
    # A prior starts at 1700 in its debut season (no regression); the
    # next season it regresses halfway to the global 1500.
    rows = [
        ("m1", "2024-03-01", "A", "B", 13, 5),
        ("m2", "2025-03-01", "A", "B", 13, 5),
    ]
    policy = elo.SeasonPolicy(regress_fraction=0.5)
    priors = {"A": 1700.0}
    ratings, _matches, _maps = _run_policy_fold(
        rows, policy=policy, initial_ratings=priors
    )
    a_after_m1, b_after_m1 = elo._update_pair(
        1700.0, 1500.0, True, 32.0
    )
    a_before_m2 = 1500.0 + 0.5 * (a_after_m1 - 1500.0)
    b_before_m2 = 1500.0 + 0.5 * (b_after_m1 - 1500.0)
    expected_a, expected_b = elo._update_pair(
        a_before_m2, b_before_m2, True, 32.0
    )
    assert ratings["A"] == expected_a
    assert ratings["B"] == expected_b


def test_season_query_regression_before_first_new_season_map():
    # After a season boundary and before A's first new-season map, an
    # as-of query returns the regressed rating in both paths.
    rows = [
        ("m1", "2024-03-01", "A", "B", 13, 5),
        ("m2", "2025-03-01", "A", "B", 13, 5),
    ]
    matches_df, maps_df = _season_matches(rows, None)
    policy = elo.SeasonPolicy(regress_fraction=0.5)
    ratings = elo.ratings_as_of(
        "2025-02-01", matches_df, maps_df, season_policy=policy
    )
    a_reg = 1500.0 + 0.5 * (1516.0 - 1500.0)
    b_reg = 1500.0 + 0.5 * (1484.0 - 1500.0)
    assert ratings["A"] == a_reg
    assert ratings["B"] == b_reg
    single = elo.elo_differential(
        "A",
        "B",
        "2025-02-01",
        matches_df,
        maps_df,
        season_policy=policy,
    )
    assert single.rating_a == a_reg
    assert single.rating_b == b_reg
    query_rows = pd.DataFrame(
        {
            "team1_id": ["A"],
            "team2_id": ["B"],
            "date": ["2025-02-01"],
        }
    )
    batched = elo.batched_elo_differential(
        query_rows,
        matches_df,
        maps_df,
        season_policy=policy,
    )
    assert batched[0] == (a_reg - b_reg)


def test_season_batched_matches_single_row_bit_for_bit():
    # Every pre-registered grid policy gives bit-identical batched and
    # looped single-row differentials on a multi-season league.
    rows = [
        ("m1", "2023-03-01", "A", "B", 13, 5),
        ("m2", "2023-04-01", "A", "C", 13, 8),
        ("m3", "2024-03-01", "A", "B", 13, 11),
        ("m4", "2024-04-01", "B", "C", 13, 7),
        ("m5", "2025-03-01", "C", "A", 13, 4),
        ("m6", "2025-04-01", "A", "D", 13, 9),
        ("m7", "2025-05-01", "B", "D", 13, 9),
    ]
    matches_df, maps_df = _season_matches(rows, None)
    query_rows = pd.DataFrame(
        {
            "team1_id": ["A", "B", "C", "A", "D", "B", "A"],
            "team2_id": ["B", "C", "A", "D", "A", "C", "E"],
            "date": [
                "2023-03-15",
                "2024-03-15",
                "2024-04-15",
                "2025-03-15",
                "2025-04-15",
                "2025-05-02",
                "2025-06-01",
            ],
        }
    )
    policies = [
        elo.SeasonPolicy(),
        elo.SeasonPolicy(regress_fraction=0.10),
        elo.SeasonPolicy(regress_fraction=0.25),
        elo.SeasonPolicy(regress_fraction=0.50),
        elo.SeasonPolicy(boost_k_multiplier=1.5, boost_maps=6),
        elo.SeasonPolicy(boost_k_multiplier=2.0, boost_maps=6),
        elo.SeasonPolicy(boost_k_multiplier=1.5, boost_maps=12),
        elo.SeasonPolicy(boost_k_multiplier=2.0, boost_maps=12),
    ]
    for policy in policies:
        batched = elo.batched_elo_differential(
            query_rows,
            matches_df,
            maps_df,
            season_policy=policy,
        )
        looped = np.array(
            [
                elo.elo_differential(
                    team1,
                    team2,
                    date,
                    matches_df,
                    maps_df,
                    season_policy=policy,
                ).differential
                for team1, team2, date in zip(
                    query_rows["team1_id"],
                    query_rows["team2_id"],
                    query_rows["date"],
                )
            ]
        )
        assert np.array_equal(batched, looped)


def test_season_unseen_team_returns_initial_or_prior():
    # An unseen side gets its initial rating or mapped prior, never a
    # regressed value.
    rows = [("m1", "2024-03-01", "A", "B", 13, 5)]
    matches_df, maps_df = _season_matches(rows, None)
    policy = elo.SeasonPolicy(regress_fraction=0.5)
    ratings = elo.ratings_as_of(
        "2025-02-01", matches_df, maps_df, season_policy=policy
    )
    assert "Z" not in ratings
    single = elo.elo_differential(
        "A",
        "Z",
        "2025-02-01",
        matches_df,
        maps_df,
        season_policy=policy,
    )
    assert single.rating_b == 1500.0
    query_rows = pd.DataFrame(
        {
            "team1_id": ["A"],
            "team2_id": ["Z"],
            "date": ["2025-02-01"],
        }
    )
    batched = elo.batched_elo_differential(
        query_rows,
        matches_df,
        maps_df,
        season_policy=policy,
    )
    assert batched[0] == single.differential
    prior_single = elo.elo_differential(
        "A",
        "Z",
        "2025-02-01",
        matches_df,
        maps_df,
        season_policy=policy,
        initial_ratings={"Z": 1650.0},
    )
    assert prior_single.rating_b == 1650.0
    prior_batch = elo.batched_elo_differential(
        query_rows,
        matches_df,
        maps_df,
        season_policy=policy,
        initial_ratings={"Z": 1650.0},
    )
    assert prior_batch[0] == prior_single.differential
