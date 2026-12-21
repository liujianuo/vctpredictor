"""Tests for the conditional-logit ban/pick evaluation CLIs (task 133).

Covers the ``--multi-region`` flag on both
``drivers/evaluate_conditional_logit_ban.py`` and
``drivers/evaluate_conditional_logit_pick.py``: argument parsing
(absent by default, present when passed), the exact call contract into
:mod:`evaluation.veto_evaluation` with and without the flag (closed
tag resolution / era pool default vs derived tag resolution / observed
pool), and the optional ``veto_label_mode`` report key. A slow
real-world test runs the ban driver end to end on a copy of
``data/world``.
"""

import json
import math
import shutil
from pathlib import Path

import pytest

from drivers import evaluate_conditional_logit_ban as ban_mod
from drivers import evaluate_conditional_logit_pick as pick_mod

REPO_ROOT = Path(__file__).resolve().parents[1]

_MODULES = [
    pytest.param(ban_mod, "ban", id="ban"),
    pytest.param(pick_mod, "pick", id="pick"),
]


def _real_world_available() -> bool:
    """Report whether the real ``data/world`` tables and models exist.

    Checks the four parquet tables the veto evaluation drivers read and
    the two conditional-logit model artifacts under the repository's
    ``data/world`` directory (resolved from ``__file__``, never the
    current working directory).

    Args:
        Nothing.

    Returns:
        ``True`` iff every required ``data/world`` file exists.

    Raises:
        Nothing.
    """
    world = REPO_ROOT / "data" / "world"
    names = (
        "matches.parquet",
        "maps.parquet",
        "splits.parquet",
        "veto_actions.parquet",
        "conditional_logit_ban_model.json",
        "conditional_logit_pick_model.json",
    )
    return all((world / name).exists() for name in names)


def _fake_report(side: str) -> dict:
    """Build a minimal multi-arm report dict for the stubbed main.

    Provides every key the driver's logger line reads (``n_steps`` and
    the three metric values for each arm, plus both delta blocks) so a
    monkeypatched ``build_veto_multi_arm_report`` can be swapped in
    without exercising the real report math.

    Args:
        side: ``"ban"`` or ``"pick"``; selects the trained-arm key
            ``conditional_logit_<side>``.

    Returns:
        A fresh nested dict shaped like the real multi-arm report,
        without the optional ``veto_label_mode`` key.

    Raises:
        Nothing.
    """

    def _arm() -> dict:
        """Build one synthetic arm metric block.

        Args:
            Nothing.

        Returns:
            A fresh dict with ``n_steps`` and the three headline
            metrics.

        Raises:
            Nothing.
        """
        return {
            "n_steps": 1,
            "mean_cross_entropy": 1.0,
            "top1_accuracy": 0.5,
            "top3_accuracy": 0.75,
        }

    def _delta() -> dict:
        """Build one synthetic delta-vs-baseline block.

        Args:
            Nothing.

        Returns:
            A fresh dict with the three delta keys set to ``0.0``.

        Raises:
            Nothing.
        """
        return {
            "mean_cross_entropy": 0.0,
            "top1_accuracy": 0.0,
            "top3_accuracy": 0.0,
        }

    trained = f"conditional_logit_{side}"
    return {
        trained: _arm(),
        "greedy": _arm(),
        "baseline": _arm(),
        "deltas_vs_baseline": {trained: _delta(), "greedy": _delta()},
    }


def _run_stubbed_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module,
    side: str,
    extra_argv: list[str],
) -> tuple[list[dict], list[dict], dict]:
    """Run a conditional-logit evaluation driver with stubbed IO/EV.

    Writes a tiny ``{}`` model artifact under ``tmp_path/v1`` (enough
    for the driver's ``json.load`` + stubbed ``from_dict``), stubs the
    table loaders, the model constructor/predictor factory, and the
    three :mod:`evaluation.veto_evaluation` functions the driver calls,
    then runs ``module.main`` with ``--version v1 --output-dir
    <tmp_path>`` plus ``extra_argv``. The stubbed report builder
    returns :func:`_fake_report` for ``side``.

    Args:
        monkeypatch: Pytest's monkeypatch fixture.
        tmp_path: Temporary root holding the ``v1`` version subdirectory
            and the written evaluation report.
        module: The imported driver module (ban or pick).
        side: ``"ban"`` or ``"pick"``, the action/driver side.
        extra_argv: Additional CLI flags to append to the driver argv.

    Returns:
        A ``(build_calls, score_calls, written_report)`` triple:
        ``build_calls`` is the list of keyword-argument dicts passed to
        ``build_held_out_veto_matches``, ``score_calls`` the list of
        keyword-argument dicts passed to ``score_veto_steps`` (three
        entries, one per arm), and ``written_report`` the parsed JSON
        artifact the driver wrote.

    Raises:
        Nothing (exceptions from the stubbed driver surface as-is).
    """
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True, exist_ok=True)
    (version_dir / f"conditional_logit_{side}_model.json").write_text(
        "{}", encoding="utf-8"
    )

    model_module = getattr(module, f"conditional_logit_{side}")

    def _fake_from_dict(payload: dict):
        """Return a sentinel model object for a stubbed artifact.

        Args:
            payload: The parsed model JSON (unused).

        Returns:
            The string ``"model"`` as the model sentinel.

        Raises:
            Nothing.
        """
        del payload
        return "model"

    def _fake_predictor_fn(model):
        """Build a sentinel predictor closure for a stubbed model.

        Args:
            model: The model sentinel returned by the stubbed loader.

        Returns:
            A sentinel string ``"predictor"``.

        Raises:
            Nothing.
        """
        del model
        return "predictor"

    def _fake_loader(*args, **kwargs):
        """Return a sentinel object for a stubbed input table loader.

        Args:
            *args: Any positional arguments (ignored).
            **kwargs: Any keyword arguments (ignored).

        Returns:
            A fresh ``object()`` sentinel.

        Raises:
            Nothing.
        """
        del args, kwargs
        return object()

    build_calls: list[dict] = []
    score_calls: list[dict] = []

    def _fake_build_held_out(veto_df, matches_df, splits_df, **kwargs):
        """Capture the held-out builder kwargs and return a sentinel.

        Args:
            veto_df: The stubbed veto actions table.
            matches_df: The stubbed matches table.
            splits_df: The stubbed splits table.
            **kwargs: The keyword arguments the driver passed.

        Returns:
            The string ``"held_out"`` as the held-out table sentinel.

        Raises:
            Nothing.
        """
        del veto_df, matches_df, splits_df
        build_calls.append(dict(kwargs))
        return "held_out"

    def _fake_score(predictor_fn, held_out, matches_df, maps_df, **kwargs):
        """Capture score_veto_steps kwargs and return a sentinel.

        Args:
            predictor_fn: The arm's predictor callable.
            held_out: The held-out table sentinel.
            matches_df: The stubbed matches table.
            maps_df: The stubbed maps table.
            **kwargs: The keyword arguments the driver passed.

        Returns:
            A fresh ``object()`` sentinel for the scored table.

        Raises:
            Nothing.
        """
        del predictor_fn, matches_df, maps_df
        assert held_out == "held_out"
        score_calls.append(dict(kwargs))
        return object()

    def _fake_report_builder(scored, baseline_arm):
        """Return a minimal report dict for the stubbed scored tables.

        Args:
            scored: The mapping of arm name to scored-table sentinel.
            baseline_arm: The baseline arm name passed by the driver.

        Returns:
            A fresh :func:`_fake_report` dict for ``side``.

        Raises:
            AssertionError: If ``baseline_arm`` is not ``"baseline"``.
        """
        commit_guard = baseline_arm == "baseline"
        assert commit_guard
        assert set(scored) == {
            f"conditional_logit_{side}",
            "greedy",
            "baseline",
        }
        return _fake_report(side)

    monkeypatch.setattr(model_module, "from_dict", _fake_from_dict)
    monkeypatch.setattr(model_module, "make_veto_step_predictor_fn",
                        _fake_predictor_fn)
    for name in (
        "load_feature_matches_table",
        "load_maps_table",
        "load_splits_table",
        "load_veto_actions_table",
    ):
        monkeypatch.setattr(module.evaluate, name, _fake_loader)
    monkeypatch.setattr(
        module.veto_evaluation,
        "build_held_out_veto_matches",
        _fake_build_held_out,
    )
    monkeypatch.setattr(
        module.veto_evaluation, "score_veto_steps", _fake_score
    )
    monkeypatch.setattr(
        module.veto_evaluation,
        "build_veto_multi_arm_report",
        _fake_report_builder,
    )

    rc = module.main(
        [
            "--version",
            "v1",
            "--output-dir",
            str(tmp_path),
            *extra_argv,
        ]
    )
    assert rc == 0
    report_path = (
        version_dir / f"conditional_logit_{side}_evaluation_report.json"
    )
    written = json.loads(report_path.read_text(encoding="utf-8"))
    return build_calls, score_calls, written


@pytest.mark.parametrize("module, side", _MODULES)
def test_parse_args_default_multi_region_false(module, side):
    # Args default to version v1, output-dir data, multi-region False.
    del side
    args = module.parse_args([])
    assert args.version == "v1"
    assert args.output_dir == "data"
    assert args.multi_region is False


@pytest.mark.parametrize("module, side", _MODULES)
def test_parse_args_multi_region_flag_sets_true(module, side):
    # --multi-region sets the multi_region flag to True.
    del side
    args = module.parse_args(["--multi-region"])
    assert args.multi_region is True


@pytest.mark.parametrize("module, side", _MODULES)
def test_stubbed_without_flag_contract(module, side, monkeypatch, tmp_path):
    # Without --multi-region the held-out builder gets only split="test",
    # each arm only actions_to_score, and no veto_label_mode key exists.
    build_calls, score_calls, written = _run_stubbed_main(
        monkeypatch, tmp_path, module, side, []
    )
    assert build_calls == [{"split": "test"}]
    assert score_calls == [{"actions_to_score": {side}}] * 3
    assert "veto_label_mode" not in written


@pytest.mark.parametrize("module, side", _MODULES)
def test_stubbed_with_flag_contract(module, side, monkeypatch, tmp_path):
    # With --multi-region the builder gets tag_resolution="derived",
    # each arm gets pool_source="observed", and the report carries the
    # veto_label_mode block.
    build_calls, score_calls, written = _run_stubbed_main(
        monkeypatch, tmp_path, module, side, ["--multi-region"]
    )
    assert build_calls == [{"split": "test", "tag_resolution": "derived"}]
    assert score_calls == [
        {"actions_to_score": {side}, "pool_source": "observed"}
    ] * 3
    assert written["veto_label_mode"] == {
        "pool_source": "observed",
        "tag_resolution": "derived",
    }


@pytest.mark.slow
@pytest.mark.skipif(
    not _real_world_available(),
    reason="real data/world tables/models not present",
)
def test_real_world_ban_multi_region_end_to_end(tmp_path):
    # On a copy of the real data/world dataset the ban driver with
    # --multi-region scores the held-out steps with finite metrics and
    # records the veto_label_mode block.
    shutil.copytree(REPO_ROOT / "data" / "world", tmp_path / "world")
    rc = ban_mod.main(
        [
            "--multi-region",
            "--version",
            "world",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    report_path = (
        tmp_path
        / "world"
        / "conditional_logit_ban_evaluation_report.json"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["veto_label_mode"] == {
        "pool_source": "observed",
        "tag_resolution": "derived",
    }
    assert report["conditional_logit_ban"]["n_steps"] > 0
    for arm in ("conditional_logit_ban", "greedy", "baseline"):
        for key in ("mean_cross_entropy", "top1_accuracy", "top3_accuracy"):
            assert math.isfinite(report[arm][key])
