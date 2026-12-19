"""Tests for the --multi-region flag on the two veto trainers (M47.1c).

Covers parse_args defaults and flag overrides, and that main forwards
the flag's modes ("derived"/"observed" vs the v1 "closed"/"era") to
the veto evaluation builders.
"""

import pandas as pd
import pytest

from drivers import train_conditional_logit_ban as ban_mod
from drivers import train_conditional_logit_pick as pick_mod


class _Sentinel(Exception):
    """Sentinel exception used to stop main after kwargs are recorded."""


def _empty_frame(*args, **kwargs):
    """Return an empty DataFrame for mocked table loaders.

    Args:
        *args: Ignored positional loader arguments.
        **kwargs: Ignored keyword loader arguments.

    Returns:
        An empty ``pandas.DataFrame``.

    Raises:
        Nothing.
    """
    del args, kwargs
    return pd.DataFrame()


# plan105: --multi-region flag on both veto trainers


def test_train_ban_parse_args_multi_region_flag():
    # The ban trainer's flag defaults off and turns on with the flag.
    assert ban_mod.parse_args([]).multi_region is False
    assert ban_mod.parse_args(["--multi-region"]).multi_region is True


def test_train_pick_parse_args_multi_region_flag():
    # The pick trainer's flag defaults off and turns on with the flag.
    assert pick_mod.parse_args([]).multi_region is False
    assert pick_mod.parse_args(["--multi-region"]).multi_region is True


def test_train_ban_main_passes_multi_region_modes(monkeypatch):
    # main forwards derived/observed with the flag and closed/era
    # without it.
    for name in (
        "load_feature_matches_table",
        "load_maps_table",
        "load_splits_table",
        "load_veto_actions_table",
    ):
        monkeypatch.setattr(ban_mod.evaluate, name, _empty_frame)
    recorded = {}

    def fake_held_out(*args, **kwargs):
        """Record the held-out builder kwargs and return a stub frame."""
        recorded["held_out"] = kwargs
        return pd.DataFrame()

    def fake_examples(*args, **kwargs):
        """Record the example builder kwargs then stop main."""
        recorded["examples"] = kwargs
        raise _Sentinel

    monkeypatch.setattr(
        ban_mod.veto_evaluation,
        "build_held_out_veto_matches",
        fake_held_out,
    )
    monkeypatch.setattr(
        ban_mod.veto_evaluation,
        "build_ban_training_examples",
        fake_examples,
    )
    with pytest.raises(_Sentinel):
        ban_mod.main(["--output-dir", "/tmp/unused"])
    assert recorded["held_out"] == {
        "split": "train",
        "tag_resolution": "closed",
    }
    assert recorded["examples"] == {"pool_source": "era"}
    recorded.clear()
    with pytest.raises(_Sentinel):
        ban_mod.main(
            ["--output-dir", "/tmp/unused", "--multi-region"]
        )
    assert recorded["held_out"] == {
        "split": "train",
        "tag_resolution": "derived",
    }
    assert recorded["examples"] == {"pool_source": "observed"}


def test_train_pick_main_passes_multi_region_modes(monkeypatch):
    # The pick trainer behaves identically to the ban trainer.
    for name in (
        "load_feature_matches_table",
        "load_maps_table",
        "load_splits_table",
        "load_veto_actions_table",
    ):
        monkeypatch.setattr(pick_mod.evaluate, name, _empty_frame)
    recorded = {}

    def fake_held_out(*args, **kwargs):
        """Record the held-out builder kwargs and return a stub frame."""
        recorded["held_out"] = kwargs
        return pd.DataFrame()

    def fake_examples(*args, **kwargs):
        """Record the example builder kwargs then stop main."""
        recorded["examples"] = kwargs
        raise _Sentinel

    monkeypatch.setattr(
        pick_mod.veto_evaluation,
        "build_held_out_veto_matches",
        fake_held_out,
    )
    monkeypatch.setattr(
        pick_mod.veto_evaluation,
        "build_pick_training_examples",
        fake_examples,
    )
    with pytest.raises(_Sentinel):
        pick_mod.main(["--output-dir", "/tmp/unused"])
    assert recorded["held_out"] == {
        "split": "train",
        "tag_resolution": "closed",
    }
    assert recorded["examples"] == {"pool_source": "era"}
    recorded.clear()
    with pytest.raises(_Sentinel):
        pick_mod.main(
            ["--output-dir", "/tmp/unused", "--multi-region"]
        )
    assert recorded["held_out"] == {
        "split": "train",
        "tag_resolution": "derived",
    }
    assert recorded["examples"] == {"pool_source": "observed"}
