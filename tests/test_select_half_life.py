"""Tests for the M43.5a half-life selection driver (walk-forward CV).

Covers the pure CV core (``run_walk_forward_cv``) and the SE rule
(``_apply_se_rule``) on small synthetic inputs: the ``inf`` candidate
must reproduce the unweighted fold loss, the fold weights must use the
fold's own max training date (no validation leakage), the SE rule must
pick ``inf`` within noise and the finite argmin when it clearly wins,
the returned dict must carry the documented JSON keys, and ``main`` must
return a nonzero exit code when the v2 ``labels.parquet``/``splits.parquet``
are missing.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from drivers import select_half_life
from evaluation import harness
from models import _shared, ordinal_logit
from utils import splits


def _synthetic_cv_input(n_train: int = 24):
    """Build synthetic X/y/metadata and a train matches table for CV tests.

    ``n_train`` one-map matches dated one day apart (so the default
    ``min_fold_block=8`` produces 2 walk-forward folds for ``n_train=24``:
    three blocks of 8, fold 1 trains on block 0 and validates block 1,
    fold 2 trains on blocks 0-1 and validates block 2). ``X`` is a fixed-
    seed ``(n_train, 13)`` random matrix, ``y`` cycles ``0..3``, and the
    per-row ``match_id``/``date`` arrays are aligned with ``X``/``y``.
    The values are chosen so every ordinal fit converges quickly.

    Args:
        n_train: The number of train matches (default 24).

    Returns:
        A ``(X, y, match_ids, dates, train_matches_df)`` tuple ready for
        :func:`drivers.select_half_life.run_walk_forward_cv`.

    Raises:
        Nothing (the fixture is static and well-formed).
    """
    rng = np.random.default_rng(31)
    match_id_list = []
    date_list = []
    X = np.empty((n_train, len(_shared.FEATURE_NAMES)))
    y = np.empty(n_train, dtype=int)
    base = pd.Timestamp("2026-01-01T10:00:00")
    for i in range(n_train):
        match_id_list.append(f"m{i:03d}")
        date_list.append(
            (base + pd.Timedelta(days=i)).strftime("%Y-%m-%dT%H:%M:%S")
        )
        X[i] = rng.normal(size=len(_shared.FEATURE_NAMES))
        y[i] = i % 4
    train_matches_df = pd.DataFrame(
        {"match_id": match_id_list, "date": date_list}
    )
    return (
        X,
        y,
        np.asarray(match_id_list),
        np.asarray(date_list),
        train_matches_df,
    )


def test_latest_date_string_returns_chronological_max():
    # The helper must return the original string of the chronologically
    # latest date, not the lexicographically largest string (they agree
    # here, but the parse is the contract).
    dates = np.asarray(
        ["2026-01-02T00:00:00", "2026-01-11T00:00:00", "2026-01-05T00:00:00"]
    )
    assert select_half_life._latest_date_string(dates) == "2026-01-11T00:00:00"


def test_inf_half_life_reproduces_unweighted_fold_loss():
    # The ``inf`` candidate (all-ones weights) must score each fold
    # exactly like an unweighted per-fold fit, so the CV curve's
    # baseline is the historical unweighted model.
    X, y, match_ids, dates, train_matches_df = _synthetic_cv_input()
    row_indices_by_match = {}
    for idx, mid in enumerate(match_ids):
        row_indices_by_match.setdefault(mid, []).append(idx)

    folds = list(splits.walk_forward_folds(train_matches_df))
    manual = []
    for _fold_id, train_ids, val_ids in folds:
        train_idx = select_half_life._indices_for_ids(
            row_indices_by_match, train_ids
        )
        val_idx = select_half_life._indices_for_ids(
            row_indices_by_match, val_ids
        )
        model = ordinal_logit.fit(X[train_idx], y[train_idx])
        manual.append(
            -ordinal_logit.total_log_likelihood(
                X[val_idx], y[val_idx], model
            )
            / len(val_idx)
        )

    selection = select_half_life.run_walk_forward_cv(
        X,
        y,
        match_ids,
        dates,
        train_matches_df,
        grid=(60, math.inf),
    )
    inf_entry = next(
        r for r in selection["results"] if r["half_life"] == "inf"
    )
    assert inf_entry["per_fold_loss"] == pytest.approx(manual)


def test_fold_weights_use_the_folds_own_max_train_date(monkeypatch):
    # No validation leakage into the weights: each fold's decay_weights
    # call must receive that fold's own latest *training* date as
    # ref_date (never a validation date or the global max).
    X, y, match_ids, dates, train_matches_df = _synthetic_cv_input()
    date_by_id = dict(
        zip(train_matches_df["match_id"], train_matches_df["date"])
    )
    folds = list(splits.walk_forward_folds(train_matches_df))
    expected_ref_dates = []
    for _fold_id, train_ids, _val_ids in folds:
        train_dates = np.asarray([date_by_id[mid] for mid in train_ids])
        expected_ref_dates.append(
            select_half_life._latest_date_string(train_dates)
        )

    calls = []

    def fake_decay_weights(dates_arg, ref_date, half_life):
        calls.append((ref_date, dates_arg))
        return np.ones(len(dates_arg))

    monkeypatch.setattr(_shared, "decay_weights", fake_decay_weights)
    select_half_life.run_walk_forward_cv(
        X,
        y,
        match_ids,
        dates,
        train_matches_df,
        grid=(60, math.inf),
    )
    # grid order: for each half-life, one call per fold in fold order.
    observed = [call[0] for call in calls[: len(folds)]]
    assert observed == expected_ref_dates


def test_se_rule_picks_inf_when_gain_is_within_noise():
    # If the best finite candidate's pooled gain over inf is no larger
    # than one standard error of the per-fold difference, the rule must
    # report inf (weighting not supported by CV).
    results = [
        {
            "half_life": 60.0,
            "per_fold_loss": [1.00, 1.00, 1.00, 1.00, 0.75],
            "pooled_loss": 0.95,
        },
        {
            "half_life": "inf",
            "per_fold_loss": [1.00, 1.00, 1.00, 1.00, 1.00],
            "pooled_loss": 1.00,
        },
    ]
    chosen, se_rule = select_half_life._apply_se_rule(results)
    assert chosen == "inf"
    assert se_rule["chosen_half_life"] == "inf"
    assert se_rule["mean_loss_diff_inf_minus_finite"] == pytest.approx(0.05)
    assert se_rule["se"] >= se_rule["mean_loss_diff_inf_minus_finite"]


def test_se_rule_picks_finite_when_it_clearly_wins():
    # A finite candidate that beats inf by a consistent margin (zero SE)
    # must be selected.
    results = [
        {
            "half_life": 60.0,
            "per_fold_loss": [0.80, 0.80, 0.80, 0.80, 0.80],
            "pooled_loss": 0.80,
        },
        {
            "half_life": "inf",
            "per_fold_loss": [1.00, 1.00, 1.00, 1.00, 1.00],
            "pooled_loss": 1.00,
        },
    ]
    chosen, se_rule = select_half_life._apply_se_rule(results)
    assert chosen == 60.0
    assert se_rule["chosen_half_life"] == 60.0
    assert se_rule["se"] == pytest.approx(0.0)


def test_selection_dict_has_documented_keys():
    # The driver's JSON artifact must carry the documented keys so the
    # report/frontend contract stays stable.
    X, y, match_ids, dates, train_matches_df = _synthetic_cv_input()
    selection = select_half_life.run_walk_forward_cv(
        X,
        y,
        match_ids,
        dates,
        train_matches_df,
        grid=(60, math.inf),
    )
    assert set(selection) == {
        "grid",
        "n_folds",
        "n_val_maps_per_fold",
        "results",
        "raw_argmin_half_life",
        "chosen_half_life",
        "se_rule",
    }
    assert selection["grid"] == [60.0, "inf"]
    assert selection["n_folds"] == 2
    assert sum(selection["n_val_maps_per_fold"]) == 16
    for entry in selection["results"]:
        assert set(entry) == {"half_life", "per_fold_loss", "pooled_loss"}
    assert set(selection["se_rule"]) == {
        "best_finite_half_life",
        "best_finite_pooled_loss",
        "inf_pooled_loss",
        "mean_loss_diff_inf_minus_finite",
        "se",
        "n_folds",
        "chosen_half_life",
    }


def test_main_returns_nonzero_on_missing_v2_tables(tmp_path):
    # D7: a missing labels.parquet/splits.parquet for the version must
    # exit nonzero with a clear message rather than raising or writing
    # a partial artifact.
    rc = select_half_life.main(
        ["--version", "v2", "--output-dir", str(tmp_path)]
    )
    assert rc == 2
    assert not (tmp_path / "v2" / "half_life_selection.json").exists()


def _null_first_blood_tables():
    """Build synthetic first-blood tables with exactly one null map.

    Match ``"m1"`` map 1 has null ``first_kills``/``first_deaths`` in
    both its player rows (the exclusion trigger); match ``"m1"`` map 0
    and match ``"m2"`` map 0 are clean. The tables carry the columns
    :func:`drivers.select_half_life._exclude_maps_with_null_first_blood`
    reads (``match_id``/``map_index`` on all three,
    ``first_kills``/``first_deaths`` on player_map_stats) plus
    ``map_name`` and ``outcome_ordinal`` so the same fixtures feed the
    held-out-rows and main tests below.

    Returns:
        A ``(maps_df, labels_df, player_map_stats_df)`` tuple of
        ``pandas.DataFrame`` objects.

    Raises:
        Nothing (the fixture is static and well-formed).
    """
    maps_df = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2"],
            "map_index": [0, 1, 0],
            "map_name": ["Ascent", "Bind", "Haven"],
        }
    )
    labels_df = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m2"],
            "map_index": [0, 1, 0],
            "outcome_ordinal": [1, 2, 3],
        }
    )
    pms_df = pd.DataFrame(
        {
            "match_id": ["m1", "m1", "m1", "m1", "m2", "m2"],
            "map_index": [0, 0, 1, 1, 0, 0],
            "first_kills": [2, 1, None, 1, 3, 1],
            "first_deaths": [1, 2, None, 1, 1, 2],
        }
    )
    return maps_df, labels_df, pms_df


def test_exclude_maps_with_null_first_blood_drops_only_the_bad_map():
    # The bad (match_id, map_index) pair must be removed from all three
    # tables and reported in excluded_maps; clean maps stay, and the
    # input tables are not mutated in place.
    maps_df, labels_df, pms_df = _null_first_blood_tables()
    maps, labels, pms, excluded = (
        select_half_life._exclude_maps_with_null_first_blood(
            maps_df, labels_df, pms_df
        )
    )
    assert excluded == [{"match_id": "m1", "map_index": 1}]
    assert list(zip(maps["match_id"], maps["map_index"])) == [
        ("m1", 0),
        ("m2", 0),
    ]
    assert list(zip(labels["match_id"], labels["map_index"])) == [
        ("m1", 0),
        ("m2", 0),
    ]
    assert list(zip(pms["match_id"], pms["map_index"])) == [
        ("m1", 0),
        ("m1", 0),
        ("m2", 0),
        ("m2", 0),
    ]
    assert len(maps_df) == 3
    assert len(labels_df) == 3
    assert len(pms_df) == 6


def test_exclude_maps_with_null_first_blood_noop_when_clean():
    # No null first-blood rows -> nothing dropped, excluded_maps is
    # empty, and the returned frames equal the inputs.
    maps_df, labels_df, pms_df = _null_first_blood_tables()
    pms_df["first_kills"] = pms_df["first_kills"].fillna(0)
    pms_df["first_deaths"] = pms_df["first_deaths"].fillna(0)
    maps, labels, pms, excluded = (
        select_half_life._exclude_maps_with_null_first_blood(
            maps_df, labels_df, pms_df
        )
    )
    assert excluded == []
    assert maps.equals(maps_df)
    assert labels.equals(labels_df)
    assert pms.equals(pms_df)


def test_excluded_map_absent_from_held_out_rows():
    # ``build_held_out_maps`` is the row source for X/y/metadata; after
    # exclusion the bad map must not appear in its output.
    maps_df, labels_df, pms_df = _null_first_blood_tables()
    maps, labels, _pms, _excluded = (
        select_half_life._exclude_maps_with_null_first_blood(
            maps_df, labels_df, pms_df
        )
    )
    matches_df = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "team1_id": ["a", "c"],
            "team2_id": ["b", "d"],
            "date": ["2026-01-01T00:00:00", "2026-01-02T00:00:00"],
        }
    )
    splits_df = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "date": ["2026-01-01T00:00:00", "2026-01-02T00:00:00"],
            "split": ["train", "train"],
        }
    )
    rows = harness.build_held_out_maps(
        matches_df, maps, labels, splits_df, split="train"
    )
    bad = rows[(rows["match_id"] == "m1") & (rows["map_index"] == 1)]
    assert len(bad) == 0
    assert set(zip(rows["match_id"], rows["map_index"])) == {
        ("m1", 0),
        ("m2", 0),
    }


def test_main_records_excluded_maps_in_json(tmp_path, monkeypatch):
    # The full success path must write the excluded (match_id,
    # map_index) pairs under the excluded_maps key in the JSON artifact.
    maps_df, labels_df, pms_df = _null_first_blood_tables()
    matches_df = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "team1_id": ["a", "c"],
            "team2_id": ["b", "d"],
            "date": ["2026-01-01T00:00:00", "2026-01-02T00:00:00"],
        }
    )
    splits_df = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "date": ["2026-01-01T00:00:00", "2026-01-02T00:00:00"],
            "split": ["train", "train"],
        }
    )

    monkeypatch.setattr(
        select_half_life.evaluate,
        "load_feature_matches_table",
        lambda *a, **k: matches_df,
    )
    monkeypatch.setattr(
        select_half_life.evaluate,
        "load_maps_table",
        lambda *a, **k: maps_df,
    )
    monkeypatch.setattr(
        select_half_life.evaluate,
        "load_labels_table",
        lambda *a, **k: labels_df,
    )
    monkeypatch.setattr(
        select_half_life.evaluate,
        "load_splits_table",
        lambda *a, **k: splits_df,
    )
    monkeypatch.setattr(
        select_half_life.evaluate,
        "load_player_map_stats_table",
        lambda *a, **k: pms_df,
    )
    monkeypatch.setattr(
        select_half_life.training_data,
        "assemble_design_matrix_with_metadata",
        lambda *a, **k: (
            np.zeros((2, len(_shared.FEATURE_NAMES))),
            np.array([1, 2]),
            np.array(["m1", "m2"]),
            np.array(["2026-01-01T00:00:00", "2026-01-02T00:00:00"]),
        ),
    )
    monkeypatch.setattr(
        select_half_life,
        "run_walk_forward_cv",
        lambda *a, **k: {
            "n_folds": 2,
            "n_val_maps_per_fold": [1, 1],
            "raw_argmin_half_life": "inf",
            "chosen_half_life": "inf",
            "se_rule": {"inf_pooled_loss": 1.0},
        },
    )

    # The D7 stop condition checks file existence before any loader, so
    # create empty labels/splits files (the loaders are mocked anyway).
    (tmp_path / "v2").mkdir(parents=True, exist_ok=True)
    (tmp_path / "v2" / "labels.parquet").write_text("", encoding="utf-8")
    (tmp_path / "v2" / "splits.parquet").write_text("", encoding="utf-8")

    rc = select_half_life.main(
        ["--version", "v2", "--output-dir", str(tmp_path)]
    )
    assert rc == 0
    artifact_path = tmp_path / "v2" / "half_life_selection.json"
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["excluded_maps"] == [{"match_id": "m1", "map_index": 1}]
