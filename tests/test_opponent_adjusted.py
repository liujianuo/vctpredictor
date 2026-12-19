"""Fast synthetic and slow real-data tests for M48b residuals (task 113).

Covers the opponent-adjusted residual feature module
(``features/opponent_adjusted.py``), the M48b composition helpers in
``models/_shared.py``, the as-of truncation guarantees, hand-computed
shrinkage values, the E=0.5 identity against the audited M13 code, and
slow real-data checks against ``data/world2026`` and ``data/v1``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import elo, map_win_rate, opponent_adjusted
from models import _shared
from tests._shared import _real_v1_available
from utils import asof

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _tables(specs):
    """Build matches and maps tables from multi-map match specs.

    Args:
        specs: A list of spec dicts, each with ``match_id``, ``date``,
            ``team1_id``, ``team2_id``, ``region``, ``maps`` (a list of
            ``(map_name, team1_score, team2_score)`` tuples or dicts
            with those keys plus an optional ``winner``) and an
            optional ``status`` (default ``"completed"``).

    Returns:
        A ``(matches_df, maps_df)`` tuple.

    Raises:
        Nothing (a missing required key surfaces as ``KeyError``).
    """
    match_rows = []
    map_rows = []
    for spec in specs:
        match_rows.append(
            {
                "match_id": spec["match_id"],
                "date": spec["date"],
                "team1_id": spec["team1_id"],
                "team2_id": spec["team2_id"],
                "status": spec.get("status", "completed"),
                "region": spec["region"],
            }
        )
        for map_index, entry in enumerate(spec["maps"]):
            if isinstance(entry, dict):
                map_name = entry["map_name"]
                t1_score = entry["team1_score"]
                t2_score = entry["team2_score"]
                if "winner" in entry:
                    winner = entry["winner"]
                elif (
                    t1_score is None
                    or t2_score is None
                    or t1_score > t2_score
                ):
                    winner = "team1"
                else:
                    winner = "team2"
            else:
                map_name, t1_score, t2_score = entry
                winner = (
                    "team1" if t1_score > t2_score else "team2"
                )
            map_rows.append(
                {
                    "match_id": spec["match_id"],
                    "map_index": map_index,
                    "map_name": map_name,
                    "team1_score": t1_score,
                    "team2_score": t2_score,
                    "winner": winner,
                }
            )
    return pd.DataFrame(match_rows), pd.DataFrame(map_rows)


def _multi_region_dataset():
    """Build a multi-map, multi-region two-league plus cross dataset.

    Two league regions (``emea`` and ``americas``) each have three
    teams and two league dates with multi-map matches; four later
    international cross-region matches follow, the last two of which
    have earlier cross matches in their history so the expected
    probability has a nonzero region-strength term.

    Args:
        Nothing.

    Returns:
        A ``(matches_df, maps_df)`` tuple.

    Raises:
        Nothing.
    """
    specs = [
        {
            "match_id": "L1",
            "date": "2026-01-01T10:00:00",
            "team1_id": "E1",
            "team2_id": "E2",
            "region": "emea",
            "maps": [
                ("Haven", 13, 8),
                ("Bind", 13, 10),
            ],
        },
        {
            "match_id": "L2",
            "date": "2026-01-01T10:00:00",
            "team1_id": "E2",
            "team2_id": "E3",
            "region": "emea",
            "maps": [
                ("Haven", 10, 13),
                ("Lotus", 13, 11),
            ],
        },
        {
            "match_id": "L3",
            "date": "2026-01-01T10:00:00",
            "team1_id": "A1",
            "team2_id": "A2",
            "region": "americas",
            "maps": [
                ("Haven", 13, 9),
                ("Bind", 8, 13),
                ("Lotus", 13, 7),
            ],
        },
        {
            "match_id": "L4",
            "date": "2026-01-01T10:00:00",
            "team1_id": "A2",
            "team2_id": "A3",
            "region": "americas",
            "maps": [
                ("Haven", 13, 11),
                ("Bind", 13, 6),
            ],
        },
        {
            "match_id": "L5",
            "date": "2026-01-08T10:00:00",
            "team1_id": "E1",
            "team2_id": "E3",
            "region": "emea",
            "maps": [
                ("Haven", 13, 5),
                ("Bind", 13, 9),
                ("Lotus", 13, 10),
            ],
        },
        {
            "match_id": "L6",
            "date": "2026-01-08T10:00:00",
            "team1_id": "A1",
            "team2_id": "A3",
            "region": "americas",
            "maps": [
                ("Haven", 13, 12),
                ("Bind", 13, 4),
            ],
        },
        {
            "match_id": "X1",
            "date": "2026-01-15T10:00:00",
            "team1_id": "E1",
            "team2_id": "A1",
            "region": "international",
            "maps": [
                ("Haven", 13, 10),
                ("Bind", 9, 13),
                ("Lotus", 13, 11),
            ],
        },
        {
            "match_id": "X2",
            "date": "2026-01-22T10:00:00",
            "team1_id": "E2",
            "team2_id": "A2",
            "region": "international",
            "maps": [
                ("Haven", 8, 13),
                ("Bind", 13, 10),
            ],
        },
        {
            "match_id": "X3",
            "date": "2026-01-29T10:00:00",
            "team1_id": "E3",
            "team2_id": "A3",
            "region": "international",
            "maps": [
                ("Haven", 13, 7),
                ("Lotus", 13, 11),
            ],
        },
        {
            "match_id": "X4",
            "date": "2026-02-05T10:00:00",
            "team1_id": "E1",
            "team2_id": "A2",
            "region": "international",
            "maps": [
                ("Bind", 13, 9),
                ("Lotus", 8, 13),
            ],
        },
    ]
    return _tables(specs)


# past_map_table drops non-completed matches/unfinished maps and sorts.
def test_past_map_table_filters_sorts_normalizes():
    matches_df, maps_df = _tables(
        [
            {
                "match_id": "M1",
                "date": "2026-01-02T10:00:00",
                "team1_id": "A",
                "team2_id": "B",
                "region": "emea",
                "maps": [
                    (" bind ", 13, 8),
                    (" haven ", 10, 13),
                ],
            },
            {
                "match_id": "M2",
                "date": "2026-01-01T10:00:00",
                "team1_id": "C",
                "team2_id": "D",
                "region": "emea",
                "maps": [
                    ("Lotus", 13, 9),
                    {
                        "map_name": "Haven",
                        "team1_score": 13,
                        "team2_score": 8,
                        "winner": None,
                    },
                ],
            },
            {
                "match_id": "M3",
                "date": "2026-01-03T10:00:00",
                "team1_id": "E",
                "team2_id": "F",
                "region": "emea",
                "status": "live",
                "maps": [("Haven", 13, 8)],
            },
        ]
    )
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    assert list(past.columns) == [
        "match_id",
        "map_index",
        "date",
        "team1_id",
        "team2_id",
        "map_name",
        "team1_score",
        "team2_score",
    ]
    assert past["match_id"].tolist() == ["M2", "M1", "M1"]
    assert past["map_index"].tolist() == [0, 0, 1]
    assert past["map_name"].tolist() == ["Lotus", "Bind", "Haven"]
    assert past["team1_score"].dtype.kind == "f"
    assert past["team2_score"].dtype.kind == "f"


# past_map_table rejects tied scores, null scores and duplicate match ids.
@pytest.mark.parametrize(
    "case", ["tied_score", "null_score", "duplicate_match_id"]
)
def test_past_map_table_raises(case):
    if case == "tied_score":
        matches_df, maps_df = _tables(
            [
                {
                    "match_id": "M1",
                    "date": "2026-01-01T10:00:00",
                    "team1_id": "A",
                    "team2_id": "B",
                    "region": "emea",
                    "maps": [
                        {
                            "map_name": "Haven",
                            "team1_score": 13,
                            "team2_score": 13,
                            "winner": "team1",
                        }
                    ],
                }
            ]
        )
    elif case == "null_score":
        matches_df, maps_df = _tables(
            [
                {
                    "match_id": "M1",
                    "date": "2026-01-01T10:00:00",
                    "team1_id": "A",
                    "team2_id": "B",
                    "region": "emea",
                    "maps": [
                        {
                            "map_name": "Haven",
                            "team1_score": None,
                            "team2_score": 8,
                            "winner": "team1",
                        }
                    ],
                }
            ]
        )
    else:
        spec = {
            "date": "2026-01-01T10:00:00",
            "team1_id": "A",
            "team2_id": "B",
            "region": "emea",
            "maps": [("Haven", 13, 8)],
        }
        matches_df, maps_df = _tables(
            [dict(spec, match_id="D"), dict(spec, match_id="D")]
        )
    with pytest.raises(ValueError):
        opponent_adjusted.past_map_table(matches_df, maps_df)


# expected_margin_slopes matches the hand-computed as-of through-origin fit.
def test_expected_margin_slopes_hand_computed():
    matches_df, maps_df = _tables(
        [
            {
                "match_id": "M1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "B",
                "region": "emea",
                "maps": [("Haven", 13, 8)],
            },
            {
                "match_id": "M2",
                "date": "2026-01-02T10:00:00",
                "team1_id": "C",
                "team2_id": "D",
                "region": "emea",
                "maps": [
                    ("Haven", 10, 13),
                    ("Bind", 13, 11),
                ],
            },
            {
                "match_id": "M3",
                "date": "2026-01-03T10:00:00",
                "team1_id": "E",
                "team2_id": "F",
                "region": "emea",
                "maps": [("Lotus", 13, 9)],
            },
        ]
    )
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    expected = np.array([0.6, 0.4, 0.7, 0.55])
    x = np.log(expected) - np.log1p(-expected)
    margins = np.array([5.0, -3.0, 2.0, 4.0])
    gamma = opponent_adjusted.expected_margin_slopes(past, expected)
    assert gamma[0] == 0.0
    expected_t2 = (margins[0] * x[0]) / (x[0] ** 2)
    assert abs(gamma[1] - expected_t2) <= 1e-12
    assert abs(gamma[2] - expected_t2) <= 1e-12
    num = margins[:3] @ x[:3]
    den = float(np.sum(x[:3] ** 2))
    assert abs(gamma[3] - num / den) <= 1e-12
    matches2, maps2 = _tables(
        [
            {
                "match_id": "Z1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "B",
                "region": "emea",
                "maps": [("Haven", 13, 8)],
            },
            {
                "match_id": "Z2",
                "date": "2026-01-02T10:00:00",
                "team1_id": "C",
                "team2_id": "D",
                "region": "emea",
                "maps": [("Haven", 13, 8)],
            },
        ]
    )
    past2 = opponent_adjusted.past_map_table(matches2, maps2)
    gamma2 = opponent_adjusted.expected_margin_slopes(
        past2, np.array([0.5, 0.6])
    )
    assert np.allclose(gamma2, 0.0)


# residual_events is antisymmetric and uses won-E and m-gamma*x.
def test_residual_events_antisymmetric_and_values():
    matches_df, maps_df = _tables(
        [
            {
                "match_id": "M1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "B",
                "region": "emea",
                "maps": [("Haven", 13, 8)],
            },
            {
                "match_id": "M2",
                "date": "2026-01-02T10:00:00",
                "team1_id": "C",
                "team2_id": "D",
                "region": "emea",
                "maps": [("Bind", 10, 13)],
            },
        ]
    )
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    expected = np.array([0.6, 0.4])
    gamma = opponent_adjusted.expected_margin_slopes(past, expected)
    events = opponent_adjusted.residual_events(past, expected)
    assert list(events.columns) == [
        "team_id",
        "date",
        "match_id",
        "map_index",
        "map_name",
        "res_win",
        "res_margin",
    ]
    for index, row in past.iterrows():
        subset = events[
            (events["match_id"] == row["match_id"])
            & (events["map_index"] == row["map_index"])
        ]
        assert len(subset) == 2
        assert abs(float(subset["res_win"].sum())) <= 1e-15
        assert abs(float(subset["res_margin"].sum())) <= 1e-15
        side1 = subset[subset["team_id"] == row["team1_id"]].iloc[0]
        e = expected[index]
        x = math.log(e) - math.log(1.0 - e)
        won = float(row["team1_score"] > row["team2_score"])
        margin = float(row["team1_score"] - row["team2_score"])
        assert abs(side1["res_win"] - (won - e)) <= 1e-12
        assert abs(
            side1["res_margin"] - (margin - gamma[index] * x)
        ) <= 1e-12


# residual map win rate matches the hand-computed two-level shrinkage.
def test_residual_map_win_rate_hand_computed():
    matches_df, maps_df = _tables(
        [
            {
                "match_id": "M1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "X1",
                "region": "emea",
                "maps": [("Haven", 13, 8)],
            },
            {
                "match_id": "M2",
                "date": "2026-01-02T10:00:00",
                "team1_id": "A",
                "team2_id": "X2",
                "region": "emea",
                "maps": [("Haven", 10, 13)],
            },
            {
                "match_id": "M3",
                "date": "2026-01-03T10:00:00",
                "team1_id": "A",
                "team2_id": "X3",
                "region": "emea",
                "maps": [("Bind", 13, 9)],
            },
        ]
    )
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    expected = np.array([0.6, 0.5, 0.7])
    residuals = np.array([1.0 - 0.6, 0.0 - 0.5, 1.0 - 0.7])
    s_o = float(residuals.sum())
    n_o = 3
    s_m = float(residuals[0] + residuals[1])
    n_m = 2
    hand = (s_m + 10.0 * (s_o / n_o)) / (n_m + 10.0)
    rows = pd.DataFrame(
        [
            {
                "team1_id": "A",
                "team2_id": "B",
                "map_name": "Haven",
                "date": "2026-02-01T10:00:00",
            },
            {
                "team1_id": "B",
                "team2_id": "C",
                "map_name": "Haven",
                "date": "2026-02-01T10:00:00",
            },
        ]
    )
    out = opponent_adjusted.batched_residual_features(
        rows, past, expected
    )
    assert abs(out[opponent_adjusted.MAP_WIN_RATE_RESID][0] - hand) <= 1e-12
    assert out[opponent_adjusted.MAP_WIN_RATE_RESID][1] == 0.0


# residual signed margin matches the hand-computed two-level shrinkage.
def test_residual_signed_margin_hand_computed():
    matches_df, maps_df = _tables(
        [
            {
                "match_id": "M1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "X1",
                "region": "emea",
                "maps": [("Haven", 13, 8)],
            },
            {
                "match_id": "M2",
                "date": "2026-01-02T10:00:00",
                "team1_id": "A",
                "team2_id": "X2",
                "region": "emea",
                "maps": [("Haven", 10, 13)],
            },
            {
                "match_id": "M3",
                "date": "2026-01-03T10:00:00",
                "team1_id": "A",
                "team2_id": "X3",
                "region": "emea",
                "maps": [("Bind", 13, 9)],
            },
        ]
    )
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    expected = np.array([0.6, 0.5, 0.7])
    x = np.log(expected) - np.log1p(-expected)
    margins = np.array([5.0, -3.0, 4.0])
    gamma = np.zeros(3)
    gamma[1] = (margins[0] * x[0]) / (x[0] ** 2)
    gamma[2] = (margins[:2] @ x[:2]) / float(np.sum(x[:2] ** 2))
    rm = margins - gamma * x
    s_o = float(rm.sum())
    n_o = 3
    s_m = float(rm[0] + rm[1])
    n_m = 2
    prior = s_o / (n_o + 10.0)
    hand = (s_m + 5.0 * prior) / (n_m + 5.0)
    rows = pd.DataFrame(
        [
            {
                "team1_id": "A",
                "team2_id": "B",
                "map_name": "Haven",
                "date": "2026-02-01T10:00:00",
            }
        ]
    )
    out = opponent_adjusted.batched_residual_features(
        rows, past, expected
    )
    assert abs(out[opponent_adjusted.SIGNED_MARGIN_RESID][0] - hand) <= 1e-12


# resid_form uses the last 10 residuals with weights 0.9**rank and +1.
def test_resid_form_window_and_decay():
    specs = []
    expected_list = []
    residuals = []
    for i in range(12):
        won = 1 if i % 3 != 0 else 0
        t1 = 13 if won else 9
        t2 = 9 if won else 13
        specs.append(
            {
                "match_id": f"M{i:02d}",
                "date": f"2026-01-{i + 1:02d}T10:00:00",
                "team1_id": "A",
                "team2_id": f"O{i}",
                "region": "emea",
                "maps": [("Haven", t1, t2)],
            }
        )
        e = 0.3 + 0.04 * i
        expected_list.append(e)
        residuals.append(float(won) - e)
    matches_df, maps_df = _tables(specs)
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    expected = np.array(expected_list)
    window = np.array(residuals[2:])
    ranks = np.arange(len(window) - 1, -1, -1, dtype=float)
    weights = 0.9 ** ranks
    hand = float((weights * window).sum() / (weights.sum() + 1.0))
    rows = pd.DataFrame(
        [
            {
                "team1_id": "A",
                "team2_id": "B",
                "map_name": "Haven",
                "date": "2026-02-01T10:00:00",
            },
            {
                "team1_id": "C",
                "team2_id": "D",
                "map_name": "Haven",
                "date": "2026-02-01T10:00:00",
            },
        ]
    )
    out = opponent_adjusted.batched_residual_features(
        rows, past, expected
    )
    assert abs(out[opponent_adjusted.RESID_FORM][0] - hand) <= 1e-12
    assert out[opponent_adjusted.RESID_FORM][1] == 0.0


# With E=0.5 the residual win-rate diff equals the audited M13 diff.
def test_half_expectation_equals_m13_diff():
    matches_df, maps_df = _multi_region_dataset()
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    rows = past.copy()
    expected = np.full(len(past), 0.5)
    out = opponent_adjusted.batched_residual_features(
        rows, past, expected
    )
    raw = map_win_rate.batched_map_win_rate_diff(
        rows, matches_df, maps_df, k=10.0
    )
    assert np.max(
        np.abs(out[opponent_adjusted.MAP_WIN_RATE_RESID] - raw)
    ) <= 1e-12


# Strict < excludes same-timestamp maps; one second later includes them.
def test_strict_before_row_date():
    matches_df, maps_df = _tables(
        [
            {
                "match_id": "M1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "X",
                "region": "emea",
                "maps": [("Haven", 13, 8)],
            }
        ]
    )
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    expected = np.array([0.4])
    row_same = pd.DataFrame(
        [
            {
                "team1_id": "A",
                "team2_id": "B",
                "map_name": "Haven",
                "date": "2026-01-01T10:00:00",
            }
        ]
    )
    row_after = pd.DataFrame(
        [
            {
                "team1_id": "A",
                "team2_id": "B",
                "map_name": "Haven",
                "date": "2026-01-01T10:00:01",
            }
        ]
    )
    same = opponent_adjusted.batched_residual_features(
        row_same, past, expected
    )
    after = opponent_adjusted.batched_residual_features(
        row_after, past, expected
    )
    assert same[opponent_adjusted.MAP_WIN_RATE_RESID][0] == 0.0
    assert same[opponent_adjusted.RESID_FORM][0] == 0.0
    assert after[opponent_adjusted.MAP_WIN_RATE_RESID][0] > 0.0
    assert after[opponent_adjusted.RESID_FORM][0] > 0.0


# Opponent-adjusted columns are bit-exact under as-of table truncation.
def test_columns_asof_truncation_bit_exact():
    matches_df, maps_df = _multi_region_dataset()
    rows = opponent_adjusted.past_map_table(matches_df, maps_df)
    parsed_matches = asof.parse_date_column(matches_df["date"])
    saw_cross_history = False
    for timestamp in sorted(rows["date"].unique()):
        rows_t = rows[rows["date"] == timestamp].reset_index(drop=True)
        cutoff = asof.parse_query_date(timestamp)
        trunc_m = matches_df[parsed_matches < cutoff].reset_index(
            drop=True
        )
        keep = set(trunc_m["match_id"].tolist())
        trunc_mp = maps_df[
            maps_df["match_id"].isin(keep)
        ].reset_index(drop=True)
        full = _shared.opponent_adjusted_columns(
            rows_t,
            matches_df,
            maps_df,
            tau_all=160.0,
            tau_season=120.0,
        )
        trunc = _shared.opponent_adjusted_columns(
            rows_t,
            trunc_m,
            trunc_mp,
            tau_all=160.0,
            tau_season=120.0,
        )
        for key in (
            opponent_adjusted.MAP_WIN_RATE_RESID,
            opponent_adjusted.SIGNED_MARGIN_RESID,
            opponent_adjusted.RESID_FORM,
        ):
            assert np.array_equal(full[key], trunc[key]), (
                f"truncation mismatch at {timestamp} for {key}"
            )
        if timestamp >= "2026-01-29T10:00:00" and any(
            rows_t["match_id"].isin(["X3", "X4"])
        ):
            saw_cross_history = True
    assert saw_cross_history


# On a single region the expectation equals plain Elo sigma(s * elo).
def test_single_region_expectation_is_plain_elo():
    specs = []
    for i in range(6):
        specs.append(
            {
                "match_id": f"M{i}",
                "date": f"2026-01-{i + 1:02d}T10:00:00",
                "team1_id": f"T{i % 2}",
                "team2_id": f"T{(i + 1) % 3}",
                "region": "emea",
                "maps": [
                    ("Haven", 13, 8 + i % 4),
                    ("Bind", 9 + i % 3, 13),
                ],
            }
        )
    matches_df, maps_df = _tables(specs)
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    rows = past.copy()
    elo_diff = elo.batched_elo_differential(
        past, matches_df, maps_df
    )
    expected = elo._sigmoid_array(elo._ELO_SCALE * elo_diff)
    hand = opponent_adjusted.batched_residual_features(
        rows, past, expected
    )
    cols = _shared.opponent_adjusted_columns(
        rows,
        matches_df,
        maps_df,
        tau_all=160.0,
        tau_season=120.0,
    )
    for key in (
        opponent_adjusted.MAP_WIN_RATE_RESID,
        opponent_adjusted.SIGNED_MARGIN_RESID,
        opponent_adjusted.RESID_FORM,
    ):
        assert np.array_equal(cols[key], hand[key])


# Invalid parameters are rejected with ValueError.
@pytest.mark.parametrize(
    "case",
    [
        "expected_len",
        "expected_zero",
        "expected_one",
        "expected_nan",
        "map_k_zero",
        "map_overall_negative",
        "margin_overall_inf",
        "window_zero",
        "window_bool",
        "decay_zero",
        "decay_gt_one",
        "prior_weight_negative",
    ],
)
def test_invalid_parameters_raise(case):
    matches_df, maps_df = _tables(
        [
            {
                "match_id": "M1",
                "date": "2026-01-01T10:00:00",
                "team1_id": "A",
                "team2_id": "B",
                "region": "emea",
                "maps": [("Haven", 13, 8)],
            },
            {
                "match_id": "M2",
                "date": "2026-01-02T10:00:00",
                "team1_id": "A",
                "team2_id": "C",
                "region": "emea",
                "maps": [("Bind", 9, 13)],
            },
        ]
    )
    past = opponent_adjusted.past_map_table(matches_df, maps_df)
    rows = past.copy()
    expected = np.array([0.6, 0.4])
    kwargs = {}
    if case == "expected_len":
        expected = np.array([0.6])
    elif case == "expected_zero":
        expected = np.array([0.0, 0.4])
    elif case == "expected_one":
        expected = np.array([1.0, 0.4])
    elif case == "expected_nan":
        expected = np.array([np.nan, 0.4])
    elif case == "map_k_zero":
        kwargs["map_k"] = 0.0
    elif case == "map_overall_negative":
        kwargs["map_overall_k"] = -1.0
    elif case == "margin_overall_inf":
        kwargs["margin_overall_k"] = float("inf")
    elif case == "window_zero":
        kwargs["form_window"] = 0
    elif case == "window_bool":
        kwargs["form_window"] = True
    elif case == "decay_zero":
        kwargs["form_decay"] = 0.0
    elif case == "decay_gt_one":
        kwargs["form_decay"] = 1.5
    else:
        kwargs["form_prior_weight"] = -0.1
    with pytest.raises(ValueError):
        opponent_adjusted.batched_residual_features(
            rows, past, expected, **kwargs
        )


# The three M48b presets have widths 14/15/16 and the expected names.
def test_opponent_adjusted_feature_names():
    resid = _shared.opponent_adjusted_feature_names(
        _shared.M48B_FEATURE_SPECS["m48b_resid"]
    )
    form = _shared.opponent_adjusted_feature_names(
        _shared.M48B_FEATURE_SPECS["m48b_resid_form"]
    )
    both = _shared.opponent_adjusted_feature_names(
        _shared.M48B_FEATURE_SPECS["m48b_resid_both"]
    )
    assert len(resid) == 14
    assert len(form) == 15
    assert len(both) == 16
    assert resid[0] == opponent_adjusted.MAP_WIN_RATE_RESID
    assert resid[11] == opponent_adjusted.SIGNED_MARGIN_RESID
    assert "map_win_rate_diff" not in resid
    assert "signed_margin_diff" not in resid
    assert form[-1] == opponent_adjusted.RESID_FORM
    assert "map_win_rate_diff" in both
    assert "signed_margin_diff" in both
    assert both[-2:] == (
        opponent_adjusted.MAP_WIN_RATE_RESID,
        opponent_adjusted.SIGNED_MARGIN_RESID,
    )
    assert opponent_adjusted.RESID_FORM not in both
    bad = _shared.OpponentAdjustedSpec(
        _shared.M48_FEATURE_SPECS["m48_sep_wide"], "bogus"
    )
    with pytest.raises(ValueError):
        _shared.opponent_adjusted_feature_names(bad)


# The M48b matrix builder replaces/appends columns with the right taus.
def test_build_opponent_adjusted_matrix_columns(monkeypatch):
    n_rows = 3
    rows = pd.DataFrame(
        {
            "team1_id": ["A", "B", "C"],
            "team2_id": ["B", "C", "D"],
            "map_name": ["Haven", "Bind", "Lotus"],
            "date": [
                "2026-01-01",
                "2026-01-02",
                "2026-01-03",
            ],
        }
    )
    base = np.arange(n_rows * 14, dtype=float).reshape(n_rows, 14)
    cols = {
        opponent_adjusted.MAP_WIN_RATE_RESID: np.array(
            [10.0, 11.0, 12.0]
        ),
        opponent_adjusted.SIGNED_MARGIN_RESID: np.array(
            [20.0, 21.0, 22.0]
        ),
        opponent_adjusted.RESID_FORM: np.array([30.0, 31.0, 32.0]),
    }
    calls = {"region": [], "taus": []}

    def fake_region(rows_df, matches_df, maps_df, pms_df, spec):
        """Return the known base matrix and record the region spec.

        Args:
            rows_df: The row table (unused).
            matches_df: The matches table (unused).
            maps_df: The maps table (unused).
            pms_df: The player-map-stats table (unused).
            spec: The RegionFeatureSpec passed through.

        Returns:
            The known ``(n, 14)`` base matrix copy.

        Raises:
            Nothing.
        """
        calls["region"].append(spec)
        return base.copy()

    def fake_columns(
        rows_df, matches_df, maps_df, *, tau_all, tau_season
    ):
        """Return known residual columns and record the taus.

        Args:
            rows_df: The row table (unused).
            matches_df: The matches table (unused).
            maps_df: The maps table (unused).
            tau_all: The all-time tau passed by the builder.
            tau_season: The season tau passed by the builder.

        Returns:
            The known residual-column dict.

        Raises:
            Nothing.
        """
        calls["taus"].append((tau_all, tau_season))
        return cols

    monkeypatch.setattr(
        _shared, "build_region_feature_matrix", fake_region
    )
    monkeypatch.setattr(
        _shared, "opponent_adjusted_columns", fake_columns
    )
    for name, spec in _shared.M48B_FEATURE_SPECS.items():
        out = _shared.build_opponent_adjusted_matrix(
            rows, "M", "MP", "PMS", spec
        )
        names = _shared.opponent_adjusted_feature_names(spec)
        assert out.shape == (n_rows, len(names))
        assert calls["region"][-1] == _shared.M48_FEATURE_SPECS[
            "m48_sep_wide"
        ]
        assert calls["taus"][-1] == (160.0, 120.0)
        if spec.mode == "replace":
            assert np.array_equal(
                out[:, 0], cols[opponent_adjusted.MAP_WIN_RATE_RESID]
            )
            assert np.array_equal(
                out[:, 11],
                cols[opponent_adjusted.SIGNED_MARGIN_RESID],
            )
            keep = [j for j in range(14) if j not in (0, 11)]
            assert np.array_equal(out[:, keep], base[:, keep])
            if spec.include_resid_form:
                assert np.array_equal(
                    out[:, 14],
                    cols[opponent_adjusted.RESID_FORM],
                )
        else:
            assert np.array_equal(out[:, :14], base)
            assert np.array_equal(
                out[:, 14],
                cols[opponent_adjusted.MAP_WIN_RATE_RESID],
            )
            assert np.array_equal(
                out[:, 15],
                cols[opponent_adjusted.SIGNED_MARGIN_RESID],
            )
            if name == "m48b_resid_both":
                assert not spec.include_resid_form


def _world2026_available():
    """Report whether the real world2026 tables exist on disk.

    Args:
        Nothing.

    Returns:
        ``True`` when ``data/world2026/matches.parquet`` exists under
        the repository root, else ``False``.

    Raises:
        Nothing.
    """
    return (
        _REPO_ROOT / "data" / "world2026" / "matches.parquet"
    ).exists()


# S1: real-world2026 M48b columns are bit-exact under as-of truncation.
@pytest.mark.slow
def test_real_world2026_m48b_asof_truncation():
    if not _world2026_available():
        pytest.skip("world2026 tables not present")
    from drivers import evaluate_region_splits as driver

    (
        matches_df,
        maps_df,
        labels_df,
        _pms_df,
        veto_df,
    ) = driver.load_tables(_REPO_ROOT / "data", "world2026")
    feature_rows, _series, _excl = driver.build_feature_rows(
        matches_df, maps_df, labels_df, veto_df
    )
    played = feature_rows[feature_rows["is_played"]].reset_index(
        drop=True
    )
    played_dates = asof.parse_date_column(played["date"])
    cutoff = asof.parse_query_date("2026-04-13")
    eligible = played[played_dates >= cutoff]
    match_ids = ["753454"]
    for kind in ("cross", "same"):
        ids = sorted(
            eligible.loc[
                eligible["pair_kind"] == kind, "match_id"
            ]
            .unique()
            .tolist()
        )
        step = max(1, len(ids) // 5)
        chosen = ids[::step][:5]
        match_ids.extend(chosen)
    deduped = []
    for mid in match_ids:
        key = str(mid)
        if key not in {str(x) for x in deduped}:
            deduped.append(mid)
    parsed_matches = asof.parse_date_column(matches_df["date"])
    failures = []
    for mid in deduped:
        rows_m = feature_rows[
            feature_rows["match_id"] == mid
        ].reset_index(drop=True)
        if len(rows_m) == 0:
            failures.append((mid, "no feature rows"))
            continue
        date = matches_df.loc[
            matches_df["match_id"] == mid, "date"
        ].iloc[0]
        match_cutoff = asof.parse_query_date(date)
        trunc_m = matches_df[
            parsed_matches < match_cutoff
        ].reset_index(drop=True)
        keep = set(trunc_m["match_id"].tolist())
        trunc_mp = maps_df[
            maps_df["match_id"].isin(keep)
        ].reset_index(drop=True)
        full = _shared.opponent_adjusted_columns(
            rows_m,
            matches_df,
            maps_df,
            tau_all=160.0,
            tau_season=120.0,
        )
        trunc = _shared.opponent_adjusted_columns(
            rows_m,
            trunc_m,
            trunc_mp,
            tau_all=160.0,
            tau_season=120.0,
        )
        for key in (
            opponent_adjusted.MAP_WIN_RATE_RESID,
            opponent_adjusted.SIGNED_MARGIN_RESID,
            opponent_adjusted.RESID_FORM,
        ):
            if not np.array_equal(full[key], trunc[key]):
                failures.append((mid, key))
                print(f"truncation mismatch: match {mid} column {key}")
    assert not failures, f"S1 truncation mismatches: {failures}"


# S2: replace mode preserves the other 12 base columns exactly.
@pytest.mark.slow
def test_real_world2026_m48b_replace_preserves_other_columns():
    if not _world2026_available():
        pytest.skip("world2026 tables not present")
    from drivers import evaluate_region_splits as driver

    (
        matches_df,
        maps_df,
        labels_df,
        pms_df,
        veto_df,
    ) = driver.load_tables(_REPO_ROOT / "data", "world2026")
    feature_rows, _series, _excl = driver.build_feature_rows(
        matches_df, maps_df, labels_df, veto_df
    )
    base = _shared.build_region_feature_matrix(
        feature_rows,
        matches_df,
        maps_df,
        pms_df,
        _shared.M48_FEATURE_SPECS["m48_sep_wide"],
    )
    resid = _shared.build_opponent_adjusted_matrix(
        feature_rows,
        matches_df,
        maps_df,
        pms_df,
        _shared.M48B_FEATURE_SPECS["m48b_resid"],
    )
    cols = _shared.opponent_adjusted_columns(
        feature_rows,
        matches_df,
        maps_df,
        tau_all=160.0,
        tau_season=120.0,
    )
    idx_mwr = _shared.FEATURE_NAMES.index("map_win_rate_diff")
    idx_smr = _shared.FEATURE_NAMES.index("signed_margin_diff")
    for column in range(base.shape[1]):
        if column in (idx_mwr, idx_smr):
            continue
        assert np.array_equal(resid[:, column], base[:, column])
    assert np.array_equal(
        resid[:, idx_mwr],
        cols[opponent_adjusted.MAP_WIN_RATE_RESID],
    )
    assert np.array_equal(
        resid[:, idx_smr],
        cols[opponent_adjusted.SIGNED_MARGIN_RESID],
    )
    mask = (
        (feature_rows["match_id"].astype(str) == "753454")
        & (feature_rows["pair_kind"] == "cross")
    )
    for row_index in feature_rows.index[mask]:
        print(
            "753454",
            feature_rows.loc[row_index, "map_name"],
            "raw_mwr",
            float(base[row_index, idx_mwr]),
            "resid_mwr",
            float(resid[row_index, idx_mwr]),
            "raw_smr",
            float(base[row_index, idx_smr]),
            "resid_smr",
            float(resid[row_index, idx_smr]),
        )


# S3: real v1 train rows produce finite opponent-adjusted columns.
@pytest.mark.slow
def test_real_v1_opponent_adjusted_runs(
    real_v1_train_design_matrix,
):
    if not _real_v1_available():
        pytest.skip("materialised v1 dataset not present")
    (
        _X,
        _y,
        train_rows,
        matches_df,
        maps_df,
        _pms_df,
    ) = real_v1_train_design_matrix
    cols = _shared.opponent_adjusted_columns(
        train_rows,
        matches_df,
        maps_df,
        tau_all=160.0,
        tau_season=120.0,
    )
    for key in (
        opponent_adjusted.MAP_WIN_RATE_RESID,
        opponent_adjusted.SIGNED_MARGIN_RESID,
        opponent_adjusted.RESID_FORM,
    ):
        arr = cols[key]
        assert arr.shape == (len(train_rows),)
        assert np.isfinite(arr).all()
