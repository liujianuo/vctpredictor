"""Offline tests for the P32 retrospective forecast driver.

No real training and no network: ``run_step`` is replaced by a fake that
writes synthetic splits and four converged model JSONs, and
``predict.Predictor`` is replaced by the shared stub predictor.
"""

import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from drivers import retrospective_forecasts as rf
from presentation import forecast_log
from tests._presentation_fixture_builders import (
    _make_result,
    _make_series,
    _StubPredictor,
)

EVENT = "Valorant Champions 2026"

_MODEL_BY_MODULE = {
    "drivers.train_ordinal_logit": "ordinal_logit_model.json",
    "drivers.train_temperature_scaling":
        "temperature_scaling_model.json",
    "drivers.train_model_form": "ordinal_logit_model.json",
    "drivers.train_conditional_logit_ban":
        "conditional_logit_ban_model.json",
    "drivers.train_conditional_logit_pick":
        "conditional_logit_pick_model.json",
}


def _matches_rows():
    """Build synthetic source matches rows (historical + event).

    Returns:
        A list of match row dicts with every archive match column.

    Raises:
        Nothing.
    """
    rows = [
        {
            "match_id": "h1",
            "event_name": "Other Event",
            "date": "2026-01-01T12:00:00",
            "team1_id": "A",
            "team1_name": "Team A",
            "team2_id": "B",
            "team2_name": "Team B",
            "team1_score": 2,
            "team2_score": 0,
            "best_of": "Bo3",
            "status": "completed",
        },
        {
            "match_id": "h2",
            "event_name": "Other Event",
            "date": "2026-01-02T12:00:00",
            "team1_id": "C",
            "team1_name": "Team C",
            "team2_id": "D",
            "team2_name": "Team D",
            "team1_score": 1,
            "team2_score": 2,
            "best_of": "Bo3",
            "status": "completed",
        },
    ]
    rows.extend(_event_rows())
    return rows


def _event_rows():
    """Build the three synthetic Champions match rows over two days.

    Returns:
        A list of three event match row dicts.

    Raises:
        Nothing.
    """
    return [
        {
            "match_id": "m1",
            "event_name": EVENT,
            "date": "2026-09-24T05:00:00",
            "team1_id": "A",
            "team1_name": "Team A",
            "team2_id": "B",
            "team2_name": "Team B",
            "team1_score": 2,
            "team2_score": 0,
            "best_of": "Bo3",
            "status": "completed",
        },
        {
            "match_id": "m2",
            "event_name": EVENT,
            "date": "2026-09-24T08:00:00",
            "team1_id": "C",
            "team1_name": "Team C",
            "team2_id": "D",
            "team2_name": "Team D",
            "team1_score": 2,
            "team2_score": 1,
            "best_of": "Bo3",
            "status": "completed",
        },
        {
            "match_id": "m3",
            "event_name": EVENT,
            "date": "2026-09-25T05:00:00",
            "team1_id": "A",
            "team1_name": "Team A",
            "team2_id": "C",
            "team2_name": "Team C",
            "team1_score": 1,
            "team2_score": 2,
            "best_of": "Bo3",
            "status": "completed",
        },
    ]


def _maps_rows():
    """Build one synthetic map row per event match.

    Returns:
        A list of three maps row dicts.

    Raises:
        Nothing.
    """
    return [
        {
            "match_id": mid,
            "map_index": 0,
            "map_name": "Ascent",
            "team1_score": 13,
            "team2_score": 5,
        }
        for mid in ("m1", "m2", "m3")
    ]


def _veto_rows():
    """Return an empty veto-actions table with the right columns.

    Returns:
        An empty list (paired with explicit columns in the test
        writer).

    Raises:
        Nothing.
    """
    return []


def _write_source(tmp_path, matches_rows=None):
    """Write a tiny synthetic source version directory under tmp_path.

    Args:
        tmp_path: The pytest tmp dir.
        matches_rows: Optional override matches rows.

    Returns:
        The parent ``src`` directory containing ``world2026/``.

    Raises:
        OSError: If parquet files cannot be written.
    """
    source_parent = tmp_path / "src"
    version_dir = source_parent / "world2026"
    version_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        _matches_rows() if matches_rows is None else matches_rows
    ).to_parquet(version_dir / "matches.parquet", index=False)
    pd.DataFrame(_maps_rows()).to_parquet(
        version_dir / "maps.parquet", index=False
    )
    pd.DataFrame(
        _veto_rows(),
        columns=[
            "match_id",
            "step_index",
            "team",
            "action",
            "map_name",
        ],
    ).to_parquet(version_dir / "veto_actions.parquet", index=False)
    pd.DataFrame(columns=["match_id", "map_index"]).to_parquet(
        version_dir / "player_map_stats.parquet", index=False
    )
    return source_parent


class _FakeTrainer:
    """A fake ``run_step`` writing synthetic splits and model JSONs.

    Attributes:
        matches_df: The source matches DataFrame.
        calls: A list of the module names invoked.
        argvs: A list of the full argv lists invoked.
        leaky_day: Optional day whose train split includes a same-day
            match (to trigger the leakage guard).
        nonconverged_day: Optional day whose named model reports
            ``converged: False``.
        nonconverged_model: The model key to mark non-converged.
    """

    def __init__(
        self,
        matches_df,
        *,
        leaky_day=None,
        nonconverged_day=None,
        nonconverged_model=None,
    ):
        """Initialize the fake trainer.

        Args:
            matches_df: The source matches DataFrame.
            leaky_day: Optional day for the leakage-guard scenario.
            nonconverged_day: Optional day for the convergence scenario.
            nonconverged_model: Optional model key reporting false.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        self.matches_df = matches_df
        self.calls = []
        self.argvs = []
        self.leaky_day = leaky_day
        self.nonconverged_day = nonconverged_day
        self.nonconverged_model = nonconverged_model

    def _arg(self, argv, flag, default=None):
        """Return the value following a CLI flag in argv.

        Args:
            argv: The command list.
            flag: The flag name to find.
            default: Value returned when the flag is absent.

        Returns:
            The following argument string, or ``default``.

        Raises:
            IndexError: Never raised; guarded by the membership test.
        """
        if flag not in argv:
            return default
        return argv[argv.index(flag) + 1]

    def __call__(self, argv, log_file, cwd):
        """Emit synthetic splits/models for one pipeline step.

        Args:
            argv: The command list.
            log_file: The per-step log path.
            cwd: The working directory (ignored).

        Returns:
            A fixed small duration in seconds.

        Raises:
            Nothing.
        """
        module = str(argv[2])
        self.calls.append(module)
        self.argvs.append([str(part) for part in argv])
        output_dir = Path(self._arg(argv, "--output-dir"))
        version = self._arg(argv, "--version")
        version_dir = output_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)
        day = self._arg(argv, "--train-before", output_dir.name)
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        Path(log_file).write_text(f"{module}\n", encoding="utf-8")
        if module == "drivers.splits":
            historical = self.matches_df[
                self.matches_df["event_name"] != EVENT
            ]
            rows = [
                {
                    "match_id": str(row.match_id),
                    "date": str(row.date),
                    "split": "train",
                }
                for row in historical.itertuples(index=False)
            ]
            if self.leaky_day == day:
                same_day = self.matches_df[
                    self.matches_df["date"].astype(str).str.startswith(
                        day
                    )
                ]
                for row in same_day.itertuples(index=False):
                    rows.append(
                        {
                            "match_id": str(row.match_id),
                            "date": str(row.date),
                            "split": "train",
                        }
                    )
            pd.DataFrame(
                rows, columns=["match_id", "date", "split"]
            ).to_parquet(version_dir / "splits.parquet", index=False)
            return 0.01
        filename = _MODEL_BY_MODULE[module]
        model_key = filename.removesuffix("_model.json")
        converged = not (
            self.nonconverged_day == day
            and self.nonconverged_model == model_key
        )
        (version_dir / filename).write_text(
            json.dumps({"converged": converged, "model": model_key}),
            encoding="utf-8",
        )
        if module == "drivers.train_model_form":
            (
                version_dir / "temperature_scaling_model.json"
            ).write_text(
                json.dumps(
                    {"model": "temperature_scaling", "temperature": 0.5}
                ),
                encoding="utf-8",
            )
            (version_dir / "model_form.json").write_text(
                json.dumps({"artifact": "model_form"}),
                encoding="utf-8",
            )
        return 0.02


class _FailingTeamPredictor(_StubPredictor):
    """A stub predictor that raises for one team_a id.

    Attributes:
        failing_team: The team_a id that triggers a ValueError.
    """

    def __init__(self, results=(), failing_team=None):
        """Initialize the selective-failure stub.

        Args:
            results: Canned results for non-failing calls.
            failing_team: team_a id whose calls raise ValueError.

        Returns:
            Nothing.

        Raises:
            Nothing.
        """
        super().__init__(results=results)
        self.failing_team = failing_team

    def predict(self, team_a, team_b, best_of, map_pool, as_of_date, *,
                top_n, event_name=None, series_stage=None):
        """Record the call and fail selectively for one team.

        Args:
            team_a: The queried team A id.
            team_b: The queried team B id.
            best_of: The series format string.
            map_pool: The map pool (always None here).
            as_of_date: The as-of cutoff string.
            top_n: The ranking knob.
            event_name: The event name.
            series_stage: The optional series-stage label (M47.1d).

        Returns:
            The next canned result for non-failing calls.

        Raises:
            ValueError: If ``team_a`` equals ``self.failing_team``.
        """
        if team_a == self.failing_team:
            self.calls.append(
                (team_a, team_b, best_of, map_pool, as_of_date, top_n,
                 event_name, series_stage)
            )
            raise ValueError("simulated predict failure")
        return super().predict(
            team_a, team_b, best_of, map_pool, as_of_date,
            top_n=top_n, event_name=event_name,
            series_stage=series_stage,
        )


def _setup_run(tmp_path, monkeypatch, *, trainer_kwargs=None,
               stub=None, clean=True, dirty=False):
    """Wire one synthetic offline driver run and return its pieces.

    Args:
        tmp_path: The pytest tmp dir.
        monkeypatch: The pytest monkeypatch fixture.
        trainer_kwargs: Optional overrides for the fake trainer.
        stub: Optional predictor stub instance.
        clean: When True, monkeypatch ``git_state`` to return a clean
            tree; otherwise use ``dirty`` to set the dirty flag.
        dirty: The dirty flag when ``clean`` is False.

    Returns:
        A tuple ``(argv, trainer, stub, target_parent)``.

    Raises:
        Nothing.
    """
    source_parent = _write_source(tmp_path)
    matches_df = pd.read_parquet(
        source_parent / "world2026" / "matches.parquet"
    )
    trainer = _FakeTrainer(
        matches_df, **(trainer_kwargs or {})
    )
    if stub is None:
        stub = _StubPredictor(results=[_make_result()])
    monkeypatch.setattr(rf, "run_step", trainer)
    monkeypatch.setattr(rf.predict, "Predictor", stub)
    if clean:
        monkeypatch.setattr(
            rf,
            "git_state",
            lambda repo_root, ignore_paths: ("abc123", False),
        )
    else:
        monkeypatch.setattr(
            rf,
            "git_state",
            lambda repo_root, ignore_paths: ("abc123", dirty),
        )
    target_parent = tmp_path / "target"
    argv = [
        "--source-dir", str(source_parent),
        "--source-version", "world2026",
        "--target-dir", str(target_parent),
        "--target-version", "v1",
        "--work-dir", str(tmp_path / "work"),
    ]
    return argv, trainer, stub, target_parent


def test_match_days_groups_and_orders():
    # Three matches over two days group ascending; within a day matches
    # sort by (parsed date, match_id), even when a later-time match is
    # listed first in the frame.
    rows = _matches_rows()
    reordered = pd.DataFrame(
        [rows[3], rows[2], rows[4], rows[0], rows[1]]
    )
    days = rf.match_days(reordered, EVENT)
    assert [day for day, _ in days] == ["2026-09-24", "2026-09-25"]
    assert [m["match_id"] for m in days[0][1]] == ["m1", "m2"]
    assert [m["match_id"] for m in days[1][1]] == ["m3"]
    m1 = days[0][1][0]
    assert m1["scheduled_at"] == "2026-09-24T05:00:00"
    assert m1["event_name"] == EVENT
    assert m1["best_of"] == "Bo3"


# match_days includes series_stage when present and None otherwise.
def test_match_days_includes_series_stage():
    rows = _matches_rows()
    rows[2]["series_stage"] = "Playoffs: Grand Final"
    rows[3]["series_stage"] = None
    rows[4]["series_stage"] = "Playoffs: Lower Final"
    days = rf.match_days(pd.DataFrame(rows), EVENT)
    day_matches = [m for _, matches in days for m in matches]
    assert [m["series_stage"] for m in day_matches] == [
        "Playoffs: Grand Final",
        None,
        "Playoffs: Lower Final",
    ]
    days_absent = rf.match_days(pd.DataFrame(_matches_rows()), EVENT)
    for _, matches in days_absent:
        for match in matches:
            assert match["series_stage"] is None


def test_match_days_no_rows_raises():
    # An event with zero completed rows raises ValueError.
    df = pd.DataFrame(_matches_rows())
    with pytest.raises(ValueError, match="zero completed"):
        rf.match_days(df, "No Such Event")


def test_link_source_tables_excludes_models_and_splits(tmp_path):
    # Only source parquet/json data files are linked; generated artifacts
    # and splits are excluded, and the returned hashes cover links.
    source = tmp_path / "world2026"
    source.mkdir()
    for name in (
        "matches.parquet",
        "maps.parquet",
        "veto_actions.parquet",
        "player_map_stats.parquet",
        "labels.parquet",
        "team_identities.parquet",
        "config.json",
    ):
        (source / name).write_bytes(name.encode("utf-8"))
    for name in (
        "splits.parquet",
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "conditional_logit_ban_model.json",
        "conditional_logit_pick_model.json",
        "some_report.json",
        "ordinal_bootstrap_replicates.json",
        "model_provenance.json",
        "predictions.json",
        "training_set.json",
    ):
        (source / name).write_bytes(b"generated")
    dest = tmp_path / "day" / "world2026"
    hashes = rf.link_source_tables(source, dest)
    assert set(hashes) == {
        "matches.parquet",
        "maps.parquet",
        "veto_actions.parquet",
        "player_map_stats.parquet",
        "labels.parquet",
        "team_identities.parquet",
        "config.json",
    }
    for name in hashes:
        link = dest / name
        assert link.is_symlink()
        assert link.resolve() == (source / name).resolve()
    assert not (dest / "splits.parquet").exists()
    assert not (dest / "ordinal_logit_model.json").exists()
    # A stale non-symlink file of a linked name raises.
    dest2 = tmp_path / "day2" / "world2026"
    dest2.mkdir(parents=True)
    (dest2 / "matches.parquet").write_bytes(b"stale")
    with pytest.raises(ValueError, match="stale non-symlink"):
        rf.link_source_tables(source, dest2)


def test_link_source_tables_missing_required_raises(tmp_path):
    # A missing required table is a FileNotFoundError.
    source = tmp_path / "world2026"
    source.mkdir()
    (source / "matches.parquet").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="required source"):
        rf.link_source_tables(source, tmp_path / "dest")


def test_work_dir_inside_repo_rejected(tmp_path):
    # A work-dir inside the repository exits 64 before any training.
    inside = rf.REPO_ROOT / "tmp-t107-workdir"
    rc = rf.main([
        "--source-dir", str(tmp_path / "src"),
        "--target-dir", str(tmp_path / "target"),
        "--work-dir", str(inside),
    ])
    assert rc == 64
    assert not inside.exists()


def test_dirty_tree_rejected_without_allow_dirty(tmp_path, monkeypatch):
    # A dirty tree without --allow-dirty exits 64 and writes nothing.
    argv, _, _, target_parent = _setup_run(
        tmp_path, monkeypatch, clean=False, dirty=True
    )
    assert rf.main(argv) == 64
    assert not (target_parent / "v1" / "forecast_log.jsonl").exists()


def test_unknown_day_rejected(tmp_path, monkeypatch):
    # A --days value that is not an event match day exits 64.
    argv, trainer, stub, target_parent = _setup_run(tmp_path, monkeypatch)
    assert rf.main(argv + ["--days", "2026-01-01"]) == 64
    assert trainer.calls == []
    assert stub.calls == []
    assert not (target_parent / "v1").exists()


def test_run_logs_schema2_entries_with_provenance(
    tmp_path, monkeypatch, caplog
):
    # A clean run logs one schema-2 entry per match with the exact
    # provenance key set and the 00:00 cutoff/event_name predict calls.
    argv, _trainer, stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    caplog.set_level("INFO")
    assert rf.main(argv) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    entries = [json.loads(line) for line in lines]
    assert {e["match_id"] for e in entries} == {"m1", "m2", "m3"}
    expected_provenance_keys = {
        "generator",
        "train_before",
        "features_as_of",
        "source_version",
        "source_tables_sha256",
        "code_commit",
        "code_dirty",
        "model_sha256",
        "n_train_matches",
        "train_max_date",
        "bootstrap_intervals",
        "predict_knobs",
    }
    day_by_match = {
        "m1": "2026-09-24",
        "m2": "2026-09-24",
        "m3": "2026-09-25",
    }
    for entry in entries:
        assert entry["log_schema"] == 2
        assert entry["forecast_kind"] == "retrospective"
        day = day_by_match[entry["match_id"]]
        assert entry["cutoff"] == f"{day}T00:00:00"
        assert entry["model_version"].startswith("retro-world2026-")
        assert entry["dataset_version"] == "world2026"
        provenance = entry["provenance"]
        assert set(provenance) == expected_provenance_keys
        assert provenance["train_before"] == day
        assert provenance["features_as_of"] == f"{day}T00:00:00"
        assert provenance["source_version"] == "world2026"
        assert provenance["code_commit"] == "abc123"
        assert provenance["code_dirty"] is False
        assert provenance["bootstrap_intervals"] is False
        assert provenance["predict_knobs"]["top_n"] == 10
        assert "matches.parquet" in provenance["source_tables_sha256"]
    assert len(stub.calls) == 3
    for call in stub.calls:
        _, _, _, _, as_of_date, _, event_name, series_stage = call
        assert as_of_date.endswith("T00:00:00")
        assert event_name == EVENT
        assert series_stage is None
    assert (
        "retrospective forecasts: days=2 skipped=0 trained=2" in caplog.text
    )


# predict_day forwards each match's series_stage through FixtureSpec
# to Predictor.predict.
def test_predict_day_forwards_series_stage(tmp_path, monkeypatch):
    argv, _trainer, stub, _target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    original_match_days = rf.match_days
    stages = {
        "m1": "Playoffs: Grand Final",
        "m2": None,
        "m3": "Playoffs: Lower Final",
    }

    def with_stage(matches_df, event_name):
        """Add series_stage to each match dict from match_days.

        Args:
            matches_df: The source matches table.
            event_name: The event display name.

        Returns:
            The grouped day list with series_stage attached.

        Raises:
            Nothing.
        """
        return [
            (
                day,
                [
                    dict(match, series_stage=stages[match["match_id"]])
                    for match in day_matches
                ],
            )
            for day, day_matches in original_match_days(
                matches_df, event_name
            )
        ]

    monkeypatch.setattr(rf, "match_days", with_stage)
    assert rf.main(argv) == 0
    assert [call[7] for call in stub.calls] == [
        "Playoffs: Grand Final",
        None,
        "Playoffs: Lower Final",
    ]


def test_resume_skips_logged_days_and_is_byte_stable(
    tmp_path, monkeypatch
):
    # A second main skips every logged day: no training, and the log and
    # archive bytes are identical.
    argv, trainer, stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    archive_path = target_parent / "v1" / "results_archive.json"
    log_before = log_path.read_bytes()
    archive_before = archive_path.read_bytes()
    trainer.calls.clear()
    stub.calls.clear()
    assert rf.main(argv) == 0
    assert trainer.calls == []
    assert stub.calls == []
    assert log_path.read_bytes() == log_before
    assert archive_path.read_bytes() == archive_before


def test_train_done_marker_reused(tmp_path, monkeypatch):
    # Deleting only the log reuses the train_done marker: no retrain and
    # the same entries come back (hash/model/cutoff identical).
    argv, trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    first = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    log_path.unlink()
    trainer.calls.clear()
    assert rf.main(argv) == 0
    assert trainer.calls == []
    second = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [e["match_id"] for e in second] == [
        e["match_id"] for e in first
    ]
    assert [e["content_hash"] for e in second] == [
        e["content_hash"] for e in first
    ]
    assert [e["model_version"] for e in second] == [
        e["model_version"] for e in first
    ]
    assert [e["cutoff"] for e in second] == [
        e["cutoff"] for e in first
    ]


def test_leakage_guard_fails_day(tmp_path, monkeypatch):
    # A train row dated on the day fails that day's training; the other
    # day is still logged, the archive carries the failure note, exit 1.
    argv, _trainer, _stub, target_parent = _setup_run(
        tmp_path,
        monkeypatch,
        trainer_kwargs={"leaky_day": "2026-09-25"},
    )
    assert rf.main(argv) == 1
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    entries = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert {e["match_id"] for e in entries} == {"m1", "m2"}
    archive = json.loads(
        (target_parent / "v1" / "results_archive.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(archive["no_forecast_notes"]) == {"m3"}
    note = archive["no_forecast_notes"]["m3"]
    assert note.startswith("training failed for 2026-09-25:")
    assert "leakage guard" in note


def test_nonconverged_model_fails_day(tmp_path, monkeypatch):
    # A model reporting converged=False fails its day and names the
    # model in the no-forecast note.
    argv, _trainer, _stub, target_parent = _setup_run(
        tmp_path,
        monkeypatch,
        trainer_kwargs={
            "nonconverged_day": "2026-09-25",
            "nonconverged_model": "ordinal_logit",
        },
    )
    assert rf.main(argv) == 1
    archive = json.loads(
        (target_parent / "v1" / "results_archive.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(archive["no_forecast_notes"]) == {"m3"}
    note = archive["no_forecast_notes"]["m3"]
    assert "ordinal_logit" in note
    assert "did not converge" in note


def test_predict_failure_recorded_in_archive_notes(
    tmp_path, monkeypatch
):
    # A per-match predict failure is recorded in archive notes, the
    # other matches still log, and main exits 1.
    stub = _FailingTeamPredictor(
        results=[_make_result()], failing_team="C"
    )
    argv, _trainer, stub, target_parent = _setup_run(
        tmp_path, monkeypatch, stub=stub
    )
    assert rf.main(argv) == 1
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    entries = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert {e["match_id"] for e in entries} == {"m1", "m3"}
    archive = json.loads(
        (target_parent / "v1" / "results_archive.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(archive["no_forecast_notes"]) == {"m2"}
    note = archive["no_forecast_notes"]["m2"]
    assert note.startswith("predict failed: ValueError:")
    assert len(note) <= 300
    failures = json.loads(
        (tmp_path / "work" / "failures.json").read_text(
            encoding="utf-8"
        )
    )
    assert "m2" in failures


def test_archive_written_for_all_event_matches_with_days_subset(
    tmp_path, monkeypatch
):
    # A --days subset logs only that day but archives every event match
    # and notes the unrun match as "not yet run".
    argv, _trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv + ["--days", "2026-09-24"]) == 1
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    entries = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert {e["match_id"] for e in entries} == {"m1", "m2"}
    archive = json.loads(
        (target_parent / "v1" / "results_archive.json").read_text(
            encoding="utf-8"
        )
    )
    assert [row["match_id"] for row in archive["matches"]] == [
        "m1", "m2", "m3"
    ]
    assert len(archive["maps"]) == 3
    assert archive["no_forecast_notes"] == {"m3": "not yet run"}
    assert archive["abbreviation_to_id"] == {}
    assert archive["source"]["version"] == "world2026"
    assert set(archive["source"]["tables_sha256"]) == {
        "matches.parquet",
        "maps.parquet",
        "veto_actions.parquet",
    }


def test_dry_run_trains_nothing(tmp_path, monkeypatch, capsys):
    # --dry-run prints the day plan and performs no training or writes.
    argv, trainer, stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv + ["--dry-run"]) == 0
    assert trainer.calls == []
    assert stub.calls == []
    assert not (target_parent / "v1").exists()
    out = capsys.readouterr().out
    assert "2026-09-24\tpending\tm1,m2" in out
    assert "2026-09-25\tpending\tm3" in out


def test_reforecast_requires_days(tmp_path, monkeypatch):
    # --reforecast without --days is a usage error and trains nothing.
    argv, trainer, stub, target_parent = _setup_run(tmp_path, monkeypatch)
    assert rf.main(argv + ["--reforecast"]) == 64
    assert trainer.calls == []
    assert stub.calls == []
    assert not (target_parent / "v1").exists()


def test_reforecast_appends_new_entry_and_keeps_old_lines(
    tmp_path, monkeypatch
):
    # A reforecast with a changed stub result appends new lines while
    # keeping the old log bytes as a prefix and reusing the day models.
    argv, trainer, stub, target_parent = _setup_run(tmp_path, monkeypatch)
    assert rf.main(argv) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    old_bytes = log_path.read_bytes()
    old_lines = old_bytes.decode("utf-8").splitlines()
    assert len(old_lines) == 3
    stub.results = [
        _make_result(series=_make_series((0.1, 0.2, 0.3, 0.4), 3))
    ]
    trainer.calls.clear()
    assert rf.main(argv + ["--reforecast", "--days", "2026-09-24"]) == 0
    assert trainer.calls == []
    new_bytes = log_path.read_bytes()
    assert new_bytes.startswith(old_bytes)
    lines = new_bytes.decode("utf-8").splitlines()
    assert len(lines) == len(old_lines) + 2
    appended = [json.loads(line) for line in lines[len(old_lines):]]
    entries = forecast_log.read_log(log_path)
    for mid in ("m1", "m2"):
        chosen = forecast_log.result_forecast_for(entries, mid)[0]
        expected = next(e for e in appended if e["match_id"] == mid)
        assert chosen == expected


def test_reforecast_unchanged_is_noop(tmp_path, monkeypatch, caplog):
    # Re-running the same reforecast appends nothing and leaves the log
    # bytes identical.
    argv, trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    before = log_path.read_bytes()
    trainer.calls.clear()
    caplog.set_level("INFO")
    assert rf.main(argv + ["--reforecast", "--days", "2026-09-24"]) == 0
    assert trainer.calls == []
    assert log_path.read_bytes() == before
    assert "reforecast unchanged" in caplog.text


def test_dry_run_reforecast_status(tmp_path, monkeypatch, capsys):
    # --dry-run with --reforecast prints the reforecast status.
    argv, trainer, stub, target_parent = _setup_run(tmp_path, monkeypatch)
    assert (
        rf.main(
            argv + [
                "--reforecast",
                "--days",
                "2026-09-24",
                "--dry-run",
            ]
        )
        == 0
    )
    assert trainer.calls == []
    assert stub.calls == []
    assert not (target_parent / "v1").exists()
    out = capsys.readouterr().out
    assert "2026-09-24\treforecast\tm1,m2" in out


def test_driver_imports_no_network_modules():
    # The driver's own import statements never reference scraper or
    # requests.
    path = Path(rf.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(
        name == "scraper"
        or name.startswith("scraper.")
        for name in imported
    )
    assert not any(
        name == "requests" or name.startswith("requests.")
        for name in imported
    )


_DEFAULT_PROVENANCE_KEYS = {
    "generator",
    "train_before",
    "features_as_of",
    "source_version",
    "source_tables_sha256",
    "code_commit",
    "code_dirty",
    "model_sha256",
    "n_train_matches",
    "train_max_date",
    "bootstrap_intervals",
    "predict_knobs",
}


# model-form mode runs splits -> train_model_form --model-form <name> ->
# ban/pick --multi-region and never the historical two-step trainers.
def test_model_form_mode_trains_with_model_form_steps(tmp_path, monkeypatch):
    argv, trainer, _stub, _target = _setup_run(tmp_path, monkeypatch)
    assert rf.main(argv + ["--model-form", "adopted"]) == 0
    modules = [str(a[2]) for a in trainer.argvs]
    assert modules[:4] == [
        "drivers.splits",
        "drivers.train_model_form",
        "drivers.train_conditional_logit_ban",
        "drivers.train_conditional_logit_pick",
    ]
    assert "drivers.train_ordinal_logit" not in modules
    assert "drivers.train_temperature_scaling" not in modules
    for day_argv in trainer.argvs:
        module = day_argv[2]
        if module == "drivers.train_model_form":
            index = day_argv.index("--model-form")
            assert day_argv[index + 1] == "m48_sep_wide"
        if module in (
            "drivers.train_conditional_logit_ban",
            "drivers.train_conditional_logit_pick",
        ):
            assert "--multi-region" in day_argv


# form-mode entries carry the retro-<form>- prefix, the 13-key provenance
# with model_form, and a 5-key model_sha256.
def test_model_form_mode_entries_version_and_provenance(
    tmp_path, monkeypatch
):
    from models import _shared

    argv, _trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv + ["--model-form", "adopted"]) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    entries = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(entries) == 3
    for entry in entries:
        assert entry["model_version"].startswith(
            "retro-m48_sep_wide-world2026-"
        )
        provenance = entry["provenance"]
        assert set(provenance) == _DEFAULT_PROVENANCE_KEYS | {
            "model_form"
        }
        assert provenance["model_form"] == _shared.model_form_to_dict(
            "m48_sep_wide"
        )
        assert len(provenance["model_sha256"]) == 5


# the form run ignores the old default-mode entries and appends its own;
# the first N lines stay byte-identical and the form entry wins.
def test_model_form_mode_ignores_old_entries_and_appends(
    tmp_path, monkeypatch
):
    argv, _trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    old_lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(old_lines) == 3
    assert rf.main(argv + ["--model-form", "adopted"]) == 0
    new_lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(new_lines) == 6
    assert new_lines[:3] == old_lines
    latest = {}
    for line in new_lines:
        entry = json.loads(line)
        if entry["forecast_kind"] == "retrospective":
            latest[entry["match_id"]] = entry
    for entry in latest.values():
        assert entry["model_version"].startswith(
            "retro-m48_sep_wide-world2026-"
        )


# a second identical form-mode run trains nothing and leaves the log and
# archive bytes unchanged.
def test_model_form_mode_resume_is_byte_stable(tmp_path, monkeypatch):
    argv, trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv + ["--model-form", "adopted"]) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    archive_path = target_parent / "v1" / "results_archive.json"
    log_bytes = log_path.read_bytes()
    archive_bytes = archive_path.read_bytes()
    calls_before = len(trainer.calls)
    assert rf.main(argv + ["--model-form", "adopted"]) == 0
    assert len(trainer.calls) == calls_before
    assert log_path.read_bytes() == log_bytes
    assert archive_path.read_bytes() == archive_bytes


# a partial form-mode run (one day) keeps the archive byte-identical and
# exits 1 while matches lack form entries.
def test_model_form_mode_archive_unchanged_on_partial_run(
    tmp_path, monkeypatch
):
    argv, _trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv) == 0
    archive_path = target_parent / "v1" / "results_archive.json"
    archive_before = archive_path.read_bytes()
    assert (
        rf.main(argv + ["--model-form", "adopted", "--days", "2026-09-24"])
        == 1
    )
    assert archive_path.read_bytes() == archive_before


# a day marker written in default mode is not reused in form mode.
def test_model_form_marker_mismatch_retrains(tmp_path, monkeypatch):
    argv, trainer, _stub, _target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv + ["--days", "2026-09-24"]) == 1
    calls_after_default = len(trainer.calls)
    assert rf.main(
        argv + ["--model-form", "adopted", "--days", "2026-09-24"]
    ) == 1
    assert len(trainer.calls) > calls_after_default
    marker = json.loads(
        (tmp_path / "work" / "2026-09-24" / "train_done.json").read_text(
            encoding="utf-8"
        )
    )
    assert marker["model_form"] == "m48_sep_wide"


# an unknown --model-form name exits 64 before training anything.
def test_unknown_model_form_rejected(tmp_path, monkeypatch):
    argv, trainer, stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv + ["--model-form", "nope"]) == 64
    assert trainer.calls == []
    assert stub.calls == []
    assert not (target_parent / "v1").exists()


# --run-tag requires --model-form and a lowercase alphanumeric value.
def test_run_tag_requires_model_form_and_valid_value(
    tmp_path, monkeypatch
):
    argv, trainer, stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv + ["--run-tag", "r2"]) == 64
    assert (
        rf.main(
            argv
            + ["--model-form", "adopted", "--run-tag", "Bad-Tag"]
        )
        == 64
    )
    assert trainer.calls == []
    assert stub.calls == []
    assert not (target_parent / "v1").exists()


# a tagged form run appends after untagged form entries, keeping the
# earlier lines byte-identical and the archive bytes unchanged.
def test_run_tag_appends_after_untagged_form_entries(
    tmp_path, monkeypatch
):
    from models import _shared

    argv, _trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert rf.main(argv + ["--model-form", "adopted"]) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    archive_path = target_parent / "v1" / "results_archive.json"
    old_bytes = log_path.read_bytes()
    archive_before = archive_path.read_bytes()
    assert rf.main(
        argv + ["--model-form", "adopted", "--run-tag", "r2"]
    ) == 0
    new_bytes = log_path.read_bytes()
    assert new_bytes.startswith(old_bytes)
    old_lines = old_bytes.decode("utf-8").splitlines()
    new_lines = new_bytes.decode("utf-8").splitlines()
    assert len(new_lines) == len(old_lines) + 3
    added = [json.loads(line) for line in new_lines[len(old_lines):]]
    expected_keys = _DEFAULT_PROVENANCE_KEYS | {
        "model_form",
        "run_tag",
    }
    for entry in added:
        assert entry["model_version"].startswith(
            "retro-m48_sep_wide-r2-world2026-"
        )
        provenance = entry["provenance"]
        assert set(provenance) == expected_keys
        assert provenance["run_tag"] == "r2"
        assert provenance["model_form"] == _shared.model_form_to_dict(
            "m48_sep_wide"
        )
    latest = {}
    for line in new_lines:
        entry = json.loads(line)
        if entry["forecast_kind"] == "retrospective":
            latest[entry["match_id"]] = entry
    for entry in latest.values():
        assert entry["provenance"].get("run_tag") == "r2"
    assert archive_path.read_bytes() == archive_before


# a second identical tagged run trains nothing and leaves log/archive
# bytes unchanged.
def test_run_tag_resume_is_byte_stable(tmp_path, monkeypatch):
    argv, trainer, _stub, target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    tagged = argv + ["--model-form", "adopted", "--run-tag", "r2"]
    assert rf.main(tagged) == 0
    log_path = target_parent / "v1" / "forecast_log.jsonl"
    archive_path = target_parent / "v1" / "results_archive.json"
    log_bytes = log_path.read_bytes()
    archive_bytes = archive_path.read_bytes()
    calls_before = len(trainer.calls)
    assert rf.main(tagged) == 0
    assert len(trainer.calls) == calls_before
    assert log_path.read_bytes() == log_bytes
    assert archive_path.read_bytes() == archive_bytes


# an untagged form marker is not reused by a tagged run.
def test_run_tag_marker_mismatch_retrains(tmp_path, monkeypatch):
    argv, trainer, _stub, _target_parent = _setup_run(
        tmp_path, monkeypatch
    )
    assert (
        rf.main(
            argv + ["--model-form", "adopted", "--days", "2026-09-24"]
        )
        == 1
    )
    calls_after_untagged = len(trainer.calls)
    assert (
        rf.main(
            argv
            + [
                "--model-form",
                "adopted",
                "--run-tag",
                "r2",
                "--days",
                "2026-09-24",
            ]
        )
        == 1
    )
    assert len(trainer.calls) > calls_after_untagged
    marker = json.loads(
        (tmp_path / "work" / "2026-09-24" / "train_done.json").read_text(
            encoding="utf-8"
        )
    )
    assert marker["model_form"] == "m48_sep_wide"
    assert marker["run_tag"] == "r2"
