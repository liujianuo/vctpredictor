"""Tests for ``scripts/pipeline.sh`` (P22, task 080).

The script is a pure bash sequencer for the existing ``python -m
drivers.*`` CLIs, so it is exercised through a recording interpreter
shim rather than by running real drivers. Each test:

- writes a tiny bash shim that logs its full argv (one line per call)
  to ``$FAKE_LOG`` and exits ``$FAKE_FAIL_CODE`` when the invoked
  module equals ``$FAKE_FAIL_MODULE``;
- runs ``bash scripts/pipeline.sh`` with ``PYTHON=<shim>`` and
  ``cwd=tmp_path``, which also proves D2's ``cd`` to the repo root.

No network and no ``slow`` marker: no real driver ever runs.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "pipeline.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None,
    reason="bash is required to run scripts/pipeline.sh",
)


def _write_shim(tmp_path):
    """Write the recording interpreter shim and return its path.

    The shim appends its full argv, one line per call, to the file
    named by the ``FAKE_LOG`` environment variable. When the
    ``FAKE_FAIL_MODULE`` environment variable names a driver module
    (without the ``drivers.`` prefix) and the shim is invoked with that
    module, it exits ``FAKE_FAIL_CODE``; otherwise it exits 0. It never
    writes to stdout.

    Args:
        tmp_path: The pytest temporary directory to write the shim into.

    Returns:
        The :class:`pathlib.Path` of the executable shim.

    Raises:
        Nothing; the file is written with mode ``0o755``.
    """
    shim = tmp_path / "fake_python.sh"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$0 $*\" >> \"$FAKE_LOG\"\n"
        "if [[ \"${FAKE_FAIL_MODULE:-}\" != \"\" "
        "&& \"$2\" == \"drivers.$FAKE_FAIL_MODULE\" ]]; then\n"
        "  exit \"${FAKE_FAIL_CODE:-1}\"\n"
        "fi\n"
        "if [[ \"${FAKE_FAIL_MATCH:-}\" != \"\" "
        "&& \"$*\" == *\"${FAKE_FAIL_MATCH}\"* ]]; then\n"
        "  exit \"${FAKE_FAIL_CODE:-1}\"\n"
        "fi\n"
        "exit 0\n"
    )
    shim.chmod(0o755)
    return shim


def _run(args, tmp_path, **env):
    """Run the pipeline script under the recording shim.

    Args:
        args: The command-line arguments to pass after the script path.
        tmp_path: The pytest temporary directory used as the working
            directory (proving the script still finds ``drivers``).
        **env: Extra environment variables for the script process, e.g.
            ``FAKE_FAIL_MODULE`` and ``FAKE_FAIL_CODE``. An inherited
            ``PRE_DEBUT_SPLIT`` and ``SHADOW_ERA_D00`` are dropped
            from the parent environment first so a developer's shell
            cannot flip the pinned defaults; explicit values passed
            here still win.

    Returns:
        A ``(CompletedProcess, list_of_logged_argv)`` tuple where the
        list holds each shim log line as a raw string.

    Raises:
        Nothing; :func:`subprocess.run` captures output instead.
    """
    shim = _write_shim(tmp_path)
    log_path = tmp_path / "calls.log"
    full_env = dict(os.environ)
    full_env.pop("PRE_DEBUT_SPLIT", None)
    full_env.pop("SHADOW_ERA_D00", None)
    full_env.update(
        {
            "PYTHON": str(shim),
            "FAKE_LOG": str(log_path),
            **env,
        }
    )
    proc = subprocess.run(
        ["bash", str(_SCRIPT), *args],
        cwd=str(tmp_path),
        env=full_env,
        text=True,
        capture_output=True,
        check=False,
    )
    log_lines = log_path.read_text().splitlines() if log_path.exists() else []
    return proc, log_lines


def _driver_argv(line):
    """Split one shim log line into ``[module, ...args]``.

    Args:
        line: One raw shim log line, i.e. the shim path, ``-m``, the
            driver module and its arguments joined by single spaces.

    Returns:
        A list whose first element is the ``drivers.*`` module name and
        whose remaining elements are that step's arguments, in order.

    Raises:
        Nothing; it assumes the shim log format described above.
    """
    return line.split()[2:]


def test_refresh_argv_exact(tmp_path):
    # The 9 refresh steps run in D1 order with exact argv; discovery is
    # first and scrape/scrape_fixtures receive the registry flags.
    out = tmp_path / "out"
    proc, log = _run(
        ["refresh", "--version", "v9", "--output-dir", str(out)], tmp_path
    )
    assert proc.returncode == 0
    expected = [
        ["drivers.discover_events"],
        [
            "drivers.scrape",
            "--tracked-events",
            "tracked_events.json",
            "--tracked-version",
            "v9",
        ],
        ["drivers.reparse_cache"],
        ["drivers.materialize", "--version", "v9", "--output-dir", str(out)],
        [
            "drivers.resolve_identities",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        ["drivers.labels", "--version", "v9", "--output-dir", str(out)],
        [
            "drivers.scrape_fixtures",
            "--tracked-events",
            "tracked_events.json",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        [
            "drivers.export_predictions",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        [
            "drivers.append_forecast_log",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
    ]
    assert [_driver_argv(line) for line in log] == expected
    assert _driver_argv(log[0]) == ["drivers.discover_events"]
    assert "[9/9]" in proc.stderr
    assert "refresh ok (9 steps)" in proc.stderr


def test_retrain_argv_exact(tmp_path):
    # The 16 retrain steps run in item 2's order with exact argv.
    out = tmp_path / "out"
    proc, log = _run(
        ["retrain", "--version", "v9", "--output-dir", str(out)], tmp_path
    )
    assert proc.returncode == 0
    modules = [_driver_argv(line)[0] for line in log]
    assert modules == [
        "drivers.discover_events",
        "drivers.scrape",
        "drivers.reparse_cache",
        "drivers.materialize",
        "drivers.resolve_identities",
        "drivers.labels",
        "drivers.splits",
        "drivers.train_ordinal_logit",
        "drivers.train_temperature_scaling",
        "drivers.train_conditional_logit_ban",
        "drivers.train_conditional_logit_pick",
        "drivers.train_bootstrap_replicates",
        "drivers.model_provenance",
        "drivers.scrape_fixtures",
        "drivers.export_predictions",
        "drivers.append_forecast_log",
    ]
    scrape_argv = _driver_argv(log[1])
    assert scrape_argv == [
        "drivers.scrape",
        "--tracked-events",
        "tracked_events.json",
        "--tracked-version",
        "v9",
    ]
    # Ordering: the three dependent trainers precede the stamp, which
    # precedes the refresh tail (fixture scrape then export).
    assert (
        modules.index("drivers.train_ordinal_logit")
        < modules.index("drivers.train_temperature_scaling")
        < modules.index("drivers.train_bootstrap_replicates")
        < modules.index("drivers.model_provenance")
        < modules.index("drivers.scrape_fixtures")
        < modules.index("drivers.export_predictions")
        < modules.index("drivers.append_forecast_log")
    )
    # model_provenance uses its default --drivers (no flag passed) and
    # the export uses the P18 default --fixtures (no flag passed).
    mp_argv = _driver_argv(log[modules.index("drivers.model_provenance")])
    assert "--drivers" not in mp_argv
    ep_argv = _driver_argv(log[modules.index("drivers.export_predictions")])
    assert "--fixtures" not in ep_argv
    # append_forecast_log threads the same version/output-dir and adds
    # no extra flags.
    al_argv = _driver_argv(log[modules.index("drivers.append_forecast_log")])
    assert al_argv == [
        "drivers.append_forecast_log",
        "--version",
        "v9",
        "--output-dir",
        str(out),
    ]
    # scrape runs exactly once (D5 avoids the double scrape).
    assert modules.count("drivers.scrape") == 1
    assert "retrain ok (16 steps)" in proc.stderr


def test_refresh_defaults(tmp_path):
    # Plain refresh runs discovery first and threads the same defaults
    # every driver uses.
    proc, log = _run(["refresh"], tmp_path)
    assert proc.returncode == 0
    assert _driver_argv(log[0]) == ["drivers.discover_events"]
    assert _driver_argv(log[1]) == [
        "drivers.scrape",
        "--tracked-events",
        "tracked_events.json",
        "--tracked-version",
        "v1",
    ]
    assert _driver_argv(log[2]) == ["drivers.reparse_cache"]
    assert _driver_argv(log[3]) == [
        "drivers.materialize",
        "--version",
        "v1",
        "--output-dir",
        "data",
    ]


@pytest.mark.parametrize(
    "subcommand,fail_module,code",
    [
        ("refresh", "scrape", "3"),
        ("refresh", "scrape", "5"),
        ("refresh", "scrape_fixtures", "1"),
        ("refresh", "export_predictions", "1"),
        ("refresh", "append_forecast_log", "1"),
        ("retrain", "train_temperature_scaling", "1"),
        ("retrain", "model_provenance", "1"),
        ("report", "ablate_granularity", "7"),
        ("report", "summarize_metrics", "1"),
    ],
)
def test_stop_on_failure(tmp_path, subcommand, fail_module, code):
    # The first nonzero exit stops the chain and is the script's code.
    out = tmp_path / "out"
    proc, log = _run(
        [subcommand, "--version", "v9", "--output-dir", str(out)],
        tmp_path,
        FAKE_FAIL_MODULE=fail_module,
        FAKE_FAIL_CODE=code,
    )
    assert proc.returncode == int(code)
    modules = [_driver_argv(line)[0] for line in log]
    failing = "drivers." + fail_module
    assert failing in modules
    assert modules[modules.index(failing) + 1 :] == []
    total = {"refresh": 9, "retrain": 16, "report": 19}[subcommand]
    failing_idx = modules.index(failing) + 1
    if fail_module == "scrape":
        args_part = (
            " --tracked-events tracked_events.json "
            "--tracked-version v9"
        )
    elif fail_module == "scrape_fixtures":
        args_part = (
            " --tracked-events tracked_events.json "
            f"--version v9 --output-dir {out}"
        )
    else:
        args_part = f" --version v9 --output-dir {out}"
    expected_line = (
        f"pipeline: FAILED at [{failing_idx}/{total}] "
        f"{fail_module}{args_part} (exit {code})"
    )
    assert expected_line in proc.stderr.splitlines()


@pytest.mark.parametrize("subcommand", ["refresh", "daily"])
def test_scrape_exit_5_is_blocked_hard_stop_not_retried(
    tmp_path, subcommand
):
    # scrape exit 5 (vlr.gg blocked or rate-limited the scrape) fails
    # the chain visibly with a STOP do-not-retry line, runs no later
    # step, and never invokes the scrape again.
    out = tmp_path / "out"
    proc, log = _run(
        [subcommand, "--version", "v9", "--output-dir", str(out)],
        tmp_path,
        FAKE_FAIL_MODULE="scrape",
        FAKE_FAIL_CODE="5",
    )
    assert proc.returncode == 5
    assert "pipeline: STOP:" in proc.stderr
    assert "blocked or rate-limited" in proc.stderr
    assert "do not retry" in proc.stderr
    modules = [_driver_argv(line)[0] for line in log]
    assert modules == ["drivers.discover_events", "drivers.scrape"]


def test_scrape_fixtures_failure_stops_export(tmp_path):
    # The P22 note from task 079: a failed fixture scrape must prevent
    # the export from running on the previous upcoming_fixtures.json.
    out = tmp_path / "out"
    proc, log = _run(
        ["refresh", "--version", "v9", "--output-dir", str(out)],
        tmp_path,
        FAKE_FAIL_MODULE="scrape_fixtures",
        FAKE_FAIL_CODE="1",
    )
    assert proc.returncode == 1
    modules = [_driver_argv(line)[0] for line in log]
    assert "drivers.scrape_fixtures" in modules
    assert "drivers.export_predictions" not in modules
    assert "drivers.append_forecast_log" not in modules


def test_stale_stamp_removed_on_failed_retrain(tmp_path):
    # A half-finished retrain never keeps a stale completed stamp.
    out_dir = tmp_path / "out"
    version_dir = out_dir / "v9"
    version_dir.mkdir(parents=True)
    stamp = version_dir / "model_provenance.json"
    stamp.write_text("{}\n")
    proc, log = _run(
        ["retrain", "--version", "v9", "--output-dir", str(out_dir)],
        tmp_path,
        FAKE_FAIL_MODULE="train_temperature_scaling",
        FAKE_FAIL_CODE="1",
    )
    assert proc.returncode == 1
    assert not stamp.exists()
    modules = [_driver_argv(line)[0] for line in log]
    assert "drivers.model_provenance" not in modules


def test_stale_stamp_removed_before_training_on_success(tmp_path):
    # A successful retrain removes the old stamp before any trainer runs.
    out_dir = tmp_path / "out"
    version_dir = out_dir / "v9"
    version_dir.mkdir(parents=True)
    stamp = version_dir / "model_provenance.json"
    stamp.write_text("{}\n")
    proc, _ = _run(
        ["retrain", "--version", "v9", "--output-dir", str(out_dir)], tmp_path
    )
    assert proc.returncode == 0
    assert not stamp.exists()
    assert "removed stale model_provenance.json" in proc.stderr
    removed_idx = proc.stderr.index("removed stale model_provenance.json")
    train_idx = proc.stderr.index("train_ordinal_logit")
    assert removed_idx < train_idx


def test_refresh_never_removes_stamp(tmp_path):
    # refresh runs against fitted artifacts and must leave the stamp alone.
    out_dir = tmp_path / "out"
    version_dir = out_dir / "v9"
    version_dir.mkdir(parents=True)
    stamp = version_dir / "model_provenance.json"
    stamp.write_text("{}\n")
    proc, _ = _run(
        ["refresh", "--version", "v9", "--output-dir", str(out_dir)], tmp_path
    )
    assert proc.returncode == 0
    assert stamp.exists()
    assert "removed stale" not in proc.stderr


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["deploy"],
        ["refresh", "--bogus"],
        ["refresh", "--version"],
        ["refresh", "--version", "../x"],
        ["refresh", "--version", ".."],
        ["refresh", "--output-dir", ""],
        ["refresh", "--output-dir", "--version"],
        ["refresh", "--version", "--output-dir", "x"],
        ["refresh", "--version=-x"],
        ["refresh", "--output-dir=-x"],
        ["report", "--bogus"],
        ["report", "--version", "../x"],
        ["daily", "--bogus"],
        ["daily", "--version", "../x"],
    ],
)
def test_usage_errors(args, tmp_path):
    # Usage errors exit 64 and invoke no driver.
    proc, log = _run(args, tmp_path)
    assert proc.returncode == 64
    assert log == []


@pytest.mark.parametrize("args", [["--help"], ["refresh", "--help"]])
def test_help(args, tmp_path):
    # --help prints usage to stdout, exits 0 and invokes nothing.
    proc, log = _run(args, tmp_path)
    assert proc.returncode == 0
    assert "Usage:" in proc.stdout
    assert log == []


def test_help_lists_report(tmp_path):
    # The usage text names the report subcommand (D5).
    proc, log = _run(["--help"], tmp_path)
    assert proc.returncode == 0
    assert "report" in proc.stdout
    assert log == []


def test_flag_equals_form(tmp_path):
    # --flag=value threads identically to the space-separated form.
    out = tmp_path / "out"
    proc, log = _run(
        ["refresh", "--version=v9", "--output-dir=" + str(out)], tmp_path
    )
    assert proc.returncode == 0
    assert _driver_argv(log[0]) == ["drivers.discover_events"]
    assert _driver_argv(log[1]) == [
        "drivers.scrape",
        "--tracked-events",
        "tracked_events.json",
        "--tracked-version",
        "v9",
    ]
    assert _driver_argv(log[2]) == ["drivers.reparse_cache"]
    assert _driver_argv(log[3]) == [
        "drivers.materialize",
        "--version",
        "v9",
        "--output-dir",
        str(out),
    ]


def test_data_head_ordering_and_unversioned_reparse(tmp_path):
    # In both chains, scrape < reparse_cache < materialize <
    # resolve_identities < labels, and reparse_cache receives no args.
    for subcommand in ("refresh", "retrain"):
        out = tmp_path / "out"
        proc, log = _run(
            [subcommand, "--version", "v9", "--output-dir", str(out)],
            tmp_path,
        )
        assert proc.returncode == 0
        modules = [_driver_argv(line)[0] for line in log]
        for a, b in [
            ("drivers.scrape", "drivers.reparse_cache"),
            ("drivers.reparse_cache", "drivers.materialize"),
            ("drivers.materialize", "drivers.resolve_identities"),
            ("drivers.resolve_identities", "drivers.labels"),
        ]:
            assert modules.index(a) < modules.index(b)
        reparse_idx = modules.index("drivers.reparse_cache")
        assert _driver_argv(log[reparse_idx]) == ["drivers.reparse_cache"]


def test_resolve_identities_failure_stops_refresh(tmp_path):
    # A resolver exit 3 stops refresh at [4/7], before labels and export.
    out = tmp_path / "out"
    proc, log = _run(
        ["refresh", "--version", "v9", "--output-dir", str(out)],
        tmp_path,
        FAKE_FAIL_MODULE="resolve_identities",
        FAKE_FAIL_CODE="3",
    )
    assert proc.returncode == 3
    modules = [_driver_argv(line)[0] for line in log]
    assert modules.index("drivers.resolve_identities") == 4
    assert "drivers.labels" not in modules
    assert "drivers.export_predictions" not in modules
    assert "drivers.append_forecast_log" not in modules
    assert "FAILED at [5/9] resolve_identities" in proc.stderr


def _report_expected(version, output_dir):
    """Build the expected 19 report argv lists in D3 order.

    Args:
        version: The ``--version`` value.
        output_dir: The ``--output-dir`` value.

    Returns:
        A list of 19 lists, each ``[drivers.<module>, ...args,
        --version <version>, --output-dir <output_dir>]``.

    Raises:
        Nothing.
    """
    steps = [
        "train_binary_logit",
        "train_multinomial_logit",
        "evaluate --model four_way_baseline",
        "evaluate --model ordinal_logit",
        "evaluate --model ordinal_logit_temperature",
        "evaluate --model multinomial_logit",
        "diagnose_proportional_odds",
        "ablate_granularity",
        "evaluate_temperature_calibration",
        "evaluate_veto",
        "evaluate_conditional_logit_ban",
        "evaluate_conditional_logit_pick",
        "evaluate_series",
        "evaluate_stage_isolation",
        "evaluate_compounding_diagnostics",
        "evaluate_veto_conditional_variance",
        "evaluate_reliability_diagrams",
        "evaluate_bootstrap_intervals",
        "summarize_metrics",
    ]
    expected = []
    for entry in steps:
        parts = entry.split()
        expected.append(
            [
                "drivers." + parts[0],
                *parts[1:],
                "--version",
                version,
                "--output-dir",
                output_dir,
            ]
        )
    return expected


def test_report_argv_exact(tmp_path):
    # The 19 report steps, including the four evaluate --model lines. Uses
    # a tmp --output-dir so the script never touches the real repo data/.
    out = tmp_path / "out"
    proc, log = _run(
        ["report", "--version", "v9", "--output-dir", str(out)], tmp_path
    )
    assert proc.returncode == 0
    assert [_driver_argv(line) for line in log] == _report_expected(
        "v9", str(out)
    )
    assert "[19/19]" in proc.stderr
    assert "report ok (19 steps)" in proc.stderr


def test_report_custom_version(tmp_path):
    # report threads both flags to every step.
    out = tmp_path / "out"
    proc, log = _run(
        ["report", "--version", "v9", "--output-dir", str(out)], tmp_path
    )
    assert proc.returncode == 0
    assert [_driver_argv(line) for line in log] == _report_expected(
        "v9", str(out)
    )


def test_report_order_invariant(tmp_path):
    # The two trainers are first and summarize_metrics is last. Uses a
    # tmp --output-dir so the script never touches the real repo data/.
    out = tmp_path / "out"
    proc, log = _run(
        ["report", "--version", "v9", "--output-dir", str(out)], tmp_path
    )
    assert proc.returncode == 0
    modules = [_driver_argv(line)[0] for line in log]
    assert modules[0] == "drivers.train_binary_logit"
    assert modules[1] == "drivers.train_multinomial_logit"
    assert modules[-1] == "drivers.summarize_metrics"


def test_report_evaluate_model_failure_names_model(tmp_path):
    # A failure inside `evaluate --model ordinal_logit_temperature` must
    # name that model and stop step 6 onwards. Uses a tmp --output-dir.
    out = tmp_path / "out"
    proc, log = _run(
        ["report", "--version", "v9", "--output-dir", str(out)],
        tmp_path,
        FAKE_FAIL_MATCH="--model ordinal_logit_temperature",
        FAKE_FAIL_CODE="4",
    )
    assert proc.returncode == 4
    assert (
        "FAILED at [5/19] evaluate --model ordinal_logit_temperature"
        in proc.stderr
    )
    modules = [_driver_argv(line)[0] for line in log]
    assert len(modules) == 5
    assert modules.count("drivers.evaluate") == 3


def test_report_never_removes_stamp(tmp_path):
    # report never deletes model_provenance.json, success or failure.
    out_dir = tmp_path / "out"
    version_dir = out_dir / "v9"
    version_dir.mkdir(parents=True)
    stamp = version_dir / "model_provenance.json"
    stamp.write_text("{}\n")
    proc, _ = _run(
        ["report", "--version", "v9", "--output-dir", str(out_dir)], tmp_path
    )
    assert proc.returncode == 0
    assert stamp.exists()
    assert "removed stale" not in proc.stderr


def test_report_failure_never_removes_stamp(tmp_path):
    # A failing report still must not delete model_provenance.json.
    out_dir = tmp_path / "out"
    version_dir = out_dir / "v9"
    version_dir.mkdir(parents=True)
    stamp = version_dir / "model_provenance.json"
    stamp.write_text("{}\n")
    proc, _ = _run(
        ["report", "--version", "v9", "--output-dir", str(out_dir)],
        tmp_path,
        FAKE_FAIL_MODULE="ablate_granularity",
        FAKE_FAIL_CODE="7",
    )
    assert proc.returncode == 7
    assert stamp.exists()
    assert "removed stale" not in proc.stderr


def test_daily_check_exit_10_runs_tail_only(tmp_path):
    # check exit 10 = up to date: only the data head + tail run, with
    # no trainers or promotion, and the output says retrained=no.
    out = tmp_path / "out"
    proc, log = _run(
        ["daily", "--version", "v9", "--output-dir", str(out)],
        tmp_path,
        FAKE_FAIL_MODULE="check_training_set",
        FAKE_FAIL_CODE="10",
    )
    assert proc.returncode == 0
    modules = [_driver_argv(line)[0] for line in log]
    assert modules == [
        "drivers.discover_events",
        "drivers.scrape",
        "drivers.reparse_cache",
        "drivers.materialize",
        "drivers.resolve_identities",
        "drivers.labels",
        "drivers.check_training_set",
        "drivers.scrape_fixtures",
        "drivers.export_predictions",
        "drivers.append_forecast_log",
    ]
    assert "[1/19] discover_events" in proc.stderr
    assert "[10/19] append_forecast_log" in proc.stderr
    assert "retrained=no" in proc.stderr
    for module in (
        "drivers.splits",
        "drivers.train_ordinal_logit",
        "drivers.check_model_promotion",
        "drivers.model_provenance",
    ):
        assert module not in modules


def test_daily_check_exit_0_full_retrain(tmp_path):
    # check exit 0 = new matches: the full head -> check -> trainers ->
    # promotion -> stamp -> provenance -> tail order runs, with
    # retrained=yes, --baseline-dir on promotion, and --version threaded
    # through every non-scrape step.
    out = tmp_path / "out"
    proc, log = _run(
        ["daily", "--version", "v9", "--output-dir", str(out)], tmp_path
    )
    assert proc.returncode == 0
    modules = [_driver_argv(line)[0] for line in log]
    assert modules == [
        "drivers.discover_events",
        "drivers.scrape",
        "drivers.reparse_cache",
        "drivers.materialize",
        "drivers.resolve_identities",
        "drivers.labels",
        "drivers.check_training_set",
        "drivers.splits",
        "drivers.train_ordinal_logit",
        "drivers.train_temperature_scaling",
        "drivers.train_conditional_logit_ban",
        "drivers.train_conditional_logit_pick",
        "drivers.train_bootstrap_replicates",
        "drivers.check_model_promotion",
        "drivers.check_training_set",
        "drivers.model_provenance",
        "drivers.scrape_fixtures",
        "drivers.export_predictions",
        "drivers.append_forecast_log",
    ]
    assert "[1/19] discover_events" in proc.stderr
    assert "[19/19] append_forecast_log" in proc.stderr
    assert "retrained=yes" in proc.stderr
    assert _driver_argv(log[1]) == [
        "drivers.scrape",
        "--tracked-events",
        "tracked_events.json",
        "--tracked-version",
        "v9",
    ]
    promo_argv = _driver_argv(
        log[modules.index("drivers.check_model_promotion")]
    )
    assert "--baseline-dir" in promo_argv
    for line in log:
        argv = _driver_argv(line)
        if argv[0] in (
            "drivers.discover_events",
            "drivers.scrape",
            "drivers.reparse_cache",
        ):
            continue
        assert "--version" in argv
        assert "v9" in argv


def test_daily_promotion_reject_records_and_runs_tail(tmp_path):
    # Promotion exit 4 restores the snapshot, records the rejection, runs
    # the refresh tail with the old models, and exits 0 as
    # retrained=rejected.
    out = tmp_path / "out"
    version_dir = out / "v9"
    version_dir.mkdir(parents=True)
    model_file = version_dir / "ordinal_logit_model.json"
    model_file.write_text("old")

    shim = tmp_path / "custom_python.sh"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$0 $*\" >> \"$FAKE_LOG\"\n"
        "if [[ \"$2\" == \"drivers.train_ordinal_logit\" ]]; then\n"
        "  printf 'changed' > \"$FAKE_OUT_DIR/v9/ordinal_logit_model.json\"\n"
        "fi\n"
        "if [[ \"$2\" == \"drivers.check_model_promotion\" ]]; then\n"
        "  exit 4\n"
        "fi\n"
        "exit 0\n"
    )
    shim.chmod(0o755)
    log_path = tmp_path / "calls.log"
    full_env = dict(os.environ)
    full_env.pop("PRE_DEBUT_SPLIT", None)
    full_env.update(
        {
            "PYTHON": str(shim),
            "FAKE_LOG": str(log_path),
            "FAKE_OUT_DIR": str(out),
        }
    )
    proc = subprocess.run(
        ["bash", str(_SCRIPT), "daily", "--version", "v9",
         "--output-dir", str(out)],
        cwd=str(tmp_path),
        env=full_env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    assert model_file.read_text() == "old"
    assert "promotion rejected" in proc.stderr
    assert "retrained=rejected" in proc.stderr
    modules = [line.split()[2] for line in log_path.read_text().splitlines()]
    assert modules.count("drivers.check_training_set") == 2
    assert "drivers.scrape_fixtures" in modules
    assert "drivers.export_predictions" in modules
    assert "drivers.append_forecast_log" in modules
    assert "drivers.model_provenance" not in modules


def test_daily_force_promote_passes_flags(tmp_path):
    # --force-promote threads --ignore-rejected to the check step and
    # --force to the promotion step.
    out = tmp_path / "out"
    proc, log = _run(
        ["daily", "--force-promote", "--version", "v9",
         "--output-dir", str(out)],
        tmp_path,
    )
    assert proc.returncode == 0
    assert "retrained=yes" in proc.stderr
    first_check_idx = next(
        i
        for i, line in enumerate(log)
        if _driver_argv(line)[0] == "drivers.check_training_set"
    )
    check_argv = _driver_argv(log[first_check_idx])
    assert check_argv == [
        "drivers.check_training_set",
        "check",
        "--version",
        "v9",
        "--output-dir",
        str(out),
        "--ignore-rejected",
    ]
    promo_idx = next(
        i
        for i, line in enumerate(log)
        if _driver_argv(line)[0] == "drivers.check_model_promotion"
    )
    promo_argv = _driver_argv(log[promo_idx])
    assert "--baseline-dir" in promo_argv
    assert "--force" in promo_argv


def test_force_promote_with_refresh_exits_64(tmp_path):
    # --force-promote is only valid with daily.
    proc, log = _run(["refresh", "--force-promote"], tmp_path)
    assert proc.returncode == 64
    assert log == []


def test_daily_trainer_failure_restores_snapshot(tmp_path):
    # review finding 2: a trainer failing (exit 1) after the snapshot
    # restores the fitted files + model_provenance.json via the EXIT
    # trap, and the chain exits 1.
    out = tmp_path / "out"
    version_dir = out / "v9"
    version_dir.mkdir(parents=True)
    model_file = version_dir / "ordinal_logit_model.json"
    model_file.write_text("old")
    prov_file = version_dir / "model_provenance.json"
    prov_file.write_text("old_prov")

    shim = tmp_path / "custom_python.sh"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$0 $*\" >> \"$FAKE_LOG\"\n"
        "if [[ \"$2\" == \"drivers.train_ordinal_logit\" ]]; then\n"
        "  printf 'changed' > \"$FAKE_OUT_DIR/v9/ordinal_logit_model.json\"\n"
        "  exit 1\n"
        "fi\n"
        "exit 0\n"
    )
    shim.chmod(0o755)
    log_path = tmp_path / "calls.log"
    full_env = dict(os.environ)
    full_env.pop("PRE_DEBUT_SPLIT", None)
    full_env.update(
        {
            "PYTHON": str(shim),
            "FAKE_LOG": str(log_path),
            "FAKE_OUT_DIR": str(out),
        }
    )
    proc = subprocess.run(
        ["bash", str(_SCRIPT), "daily", "--version", "v9",
         "--output-dir", str(out)],
        cwd=str(tmp_path),
        env=full_env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 1
    assert model_file.read_text() == "old"
    assert prov_file.read_text() == "old_prov"


def test_script_executable_in_git():
    # The committed mode must be 100755.
    proc = subprocess.run(
        ["git", "ls-files", "-s", "scripts/pipeline.sh"],
        cwd=str(_REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        pytest.skip("not inside a git checkout")
    assert proc.stdout.split()[0] == "100755"


# --------------------------------------------------------------------------
# P36: --config-events legacy path and discovery hard stop
# --------------------------------------------------------------------------


def test_config_events_refresh_legacy_argv_exact(tmp_path):
    # --config-events restores the old 8-step refresh chain and argv,
    # with no discovery step and no registry flags.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh",
            "--config-events",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    expected = [
        ["drivers.scrape"],
        ["drivers.reparse_cache"],
        ["drivers.materialize", "--version", "v9", "--output-dir", str(out)],
        [
            "drivers.resolve_identities",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        ["drivers.labels", "--version", "v9", "--output-dir", str(out)],
        [
            "drivers.scrape_fixtures",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        [
            "drivers.export_predictions",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        [
            "drivers.append_forecast_log",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
    ]
    assert [_driver_argv(line) for line in log] == expected
    assert "refresh ok (8 steps)" in proc.stderr
    assert all("tracked-events" not in line for line in log)
    assert all("discover_events" not in line for line in log)


def test_config_events_retrain_legacy_counts(tmp_path):
    # --config-events restores the old 15-step retrain chain.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "retrain",
            "--config-events",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    modules = [_driver_argv(line)[0] for line in log]
    assert modules == [
        "drivers.scrape",
        "drivers.reparse_cache",
        "drivers.materialize",
        "drivers.resolve_identities",
        "drivers.labels",
        "drivers.splits",
        "drivers.train_ordinal_logit",
        "drivers.train_temperature_scaling",
        "drivers.train_conditional_logit_ban",
        "drivers.train_conditional_logit_pick",
        "drivers.train_bootstrap_replicates",
        "drivers.model_provenance",
        "drivers.scrape_fixtures",
        "drivers.export_predictions",
        "drivers.append_forecast_log",
    ]
    assert "retrain ok (15 steps)" in proc.stderr
    assert all("tracked-events" not in line for line in log)


def test_config_events_daily_legacy_counts(tmp_path):
    # --config-events restores the old 18-step daily chain (and the
    # 10/18 no-new tail denominator).
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily",
            "--config-events",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="check_training_set",
        FAKE_FAIL_CODE="10",
    )
    assert proc.returncode == 0
    modules = [_driver_argv(line)[0] for line in log]
    assert modules[0] == "drivers.scrape"
    assert "drivers.discover_events" not in modules
    assert "[1/18] scrape" in proc.stderr
    assert "[9/18] append_forecast_log" in proc.stderr
    assert "daily ok (9 steps, retrained=no)" in proc.stderr
    assert all("tracked-events" not in line for line in log)

    proc2, _log2 = _run(
        [
            "daily",
            "--config-events",
            "--version",
            "v9",
            "--output-dir",
            str(out),
        ],
        tmp_path,
    )
    assert proc2.returncode == 0
    assert "[18/18] append_forecast_log" in proc2.stderr
    assert "daily ok (18 steps, retrained=yes)" in proc2.stderr


def test_config_events_with_report_exits_64(tmp_path):
    # --config-events is not valid with the report subcommand.
    proc, log = _run(["report", "--config-events"], tmp_path)
    assert proc.returncode == 64
    assert log == []


def test_discover_events_exit_5_stops_chain_with_5(tmp_path):
    # A discovery block (exit 5) stops the chain immediately and
    # propagates 5 with the do-not-retry STOP line.
    out = tmp_path / "out"
    proc, log = _run(
        ["refresh", "--version", "v9", "--output-dir", str(out)],
        tmp_path,
        FAKE_FAIL_MODULE="discover_events",
        FAKE_FAIL_CODE="5",
    )
    assert proc.returncode == 5
    assert "pipeline: STOP:" in proc.stderr
    assert "do not retry" in proc.stderr
    modules = [_driver_argv(line)[0] for line in log]
    assert modules == ["drivers.discover_events"]


# --------------------------------------------------------------------------
# daily --all-region (P37)
# --------------------------------------------------------------------------


def test_all_region_check_exit_10_runs_head_only(tmp_path):
    # check exit 10 = unchanged training set: 8 head steps, no trainers,
    # and daily ok (8 steps, retrained=no).
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--version", "world",
            "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="check_training_set",
        FAKE_FAIL_CODE="10",
    )
    assert proc.returncode == 0
    expected = [
        ["drivers.discover_events"],
        [
            "drivers.scrape",
            "--scope", "world",
            "--tracked-events", "tracked_events.json",
            "--delay", "3",
        ],
        ["drivers.reparse_cache", "--scope", "world"],
        ["drivers.materialize", "--version", "world",
         "--output-dir", str(out)],
        [
            "drivers.resolve_identities",
            "--version", "world",
            "--output-dir", str(out),
            "--overrides", "team_identity_overrides.world.json",
        ],
        ["drivers.labels", "--version", "world",
         "--output-dir", str(out)],
        ["drivers.check_map_pool_drift", "--version", "world",
         "--output-dir", str(out)],
        ["drivers.check_training_set", "check", "--version", "world",
         "--output-dir", str(out)],
    ]
    assert [_driver_argv(line) for line in log] == expected
    assert "daily ok (8 steps, retrained=no)" in proc.stderr


def test_all_region_full_retrain_16_steps(tmp_path):
    # Full retrain runs 16 steps with model-form and multi-region
    # trainers, the optional replicate refresh, and no refresh tail.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--version", "world",
            "--output-dir", str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    modules = [_driver_argv(line)[0] for line in log]
    assert modules == [
        "drivers.discover_events",
        "drivers.scrape",
        "drivers.reparse_cache",
        "drivers.materialize",
        "drivers.resolve_identities",
        "drivers.labels",
        "drivers.check_map_pool_drift",
        "drivers.check_training_set",
        "drivers.splits",
        "drivers.train_model_form",
        "drivers.train_conditional_logit_ban",
        "drivers.train_conditional_logit_pick",
        "drivers.check_model_promotion",
        "drivers.check_training_set",
        "drivers.model_provenance",
        "drivers.train_bootstrap_replicates",
    ]
    assert "daily ok (16 steps, retrained=yes)" in proc.stderr
    by_module = {
        _driver_argv(line)[0]: _driver_argv(line) for line in log
    }
    assert by_module["drivers.train_model_form"] == [
        "drivers.train_model_form",
        "--model-form", "adopted",
        "--version", "world",
        "--output-dir", str(out),
    ]
    assert by_module["drivers.train_conditional_logit_ban"] == [
        "drivers.train_conditional_logit_ban",
        "--multi-region",
        "--version", "world",
        "--output-dir", str(out),
    ]
    assert by_module["drivers.train_conditional_logit_pick"] == [
        "drivers.train_conditional_logit_pick",
        "--multi-region",
        "--version", "world",
        "--output-dir", str(out),
    ]
    assert by_module["drivers.model_provenance"] == [
        "drivers.model_provenance",
        "--drivers",
        (
            "train_model_form.py,train_conditional_logit_ban.py,"
            "train_conditional_logit_pick.py"
        ),
        "--version", "world",
        "--output-dir", str(out),
    ]
    assert by_module["drivers.train_bootstrap_replicates"] == [
        "drivers.train_bootstrap_replicates",
        "--only-if-present",
        "--version", "world",
        "--output-dir", str(out),
    ]
    for forbidden in (
        "drivers.train_ordinal_logit",
        "drivers.train_temperature_scaling",
        "drivers.scrape_fixtures",
        "drivers.export_predictions",
        "drivers.append_forecast_log",
    ):
        assert forbidden not in modules


def test_all_region_promotion_reject_restores_model_form(tmp_path):
    # Promotion exit 4 restores the snapshot (including model_form.json),
    # records the rejection, stops at 14 steps with retrained=rejected.
    out = tmp_path / "out"
    version_dir = out / "world"
    version_dir.mkdir(parents=True)
    model_form = version_dir / "model_form.json"
    model_form.write_text("old_form")
    shim = tmp_path / "custom_python.sh"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$0 $*\" >> \"$FAKE_LOG\"\n"
        "if [[ \"$2\" == \"drivers.train_model_form\" ]]; then\n"
        "  printf 'changed' > \"$FAKE_OUT_DIR/world/model_form.json\"\n"
        "fi\n"
        "if [[ \"$2\" == \"drivers.check_model_promotion\" ]]; then\n"
        "  exit 4\n"
        "fi\n"
        "exit 0\n"
    )
    shim.chmod(0o755)
    log_path = tmp_path / "calls.log"
    full_env = dict(os.environ)
    full_env.pop("PRE_DEBUT_SPLIT", None)
    full_env.update(
        {
            "PYTHON": str(shim),
            "FAKE_LOG": str(log_path),
            "FAKE_OUT_DIR": str(out),
        }
    )
    proc = subprocess.run(
        [
            "bash", str(_SCRIPT), "daily", "--all-region",
            "--version", "world", "--output-dir", str(out),
        ],
        cwd=str(tmp_path),
        env=full_env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    assert model_form.read_text() == "old_form"
    assert "promotion rejected" in proc.stderr
    assert "daily ok (14 steps, retrained=rejected)" in proc.stderr
    modules = [line.split()[2] for line in log_path.read_text().splitlines()]
    assert modules.count("drivers.check_training_set") == 2
    assert "drivers.model_provenance" not in modules
    assert "drivers.export_predictions" not in modules


def test_all_region_force_promote_passes_flags(tmp_path):
    # --force-promote threads --ignore-rejected and --force.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--force-promote",
            "--version", "world", "--output-dir", str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    check_argv = next(
        argv for argv in argvs
        if argv[0] == "drivers.check_training_set"
        and "check" in argv
    )
    assert "--ignore-rejected" in check_argv
    promo_argv = next(
        argv for argv in argvs
        if argv[0] == "drivers.check_model_promotion"
    )
    assert "--force" in promo_argv


@pytest.mark.parametrize(
    "args",
    [
        ["refresh", "--all-region"],
        ["retrain", "--all-region"],
        ["report", "--all-region"],
        ["daily", "--all-region", "--config-events"],
    ],
)
def test_all_region_usage_errors_exit_64(args, tmp_path):
    # --all-region is daily-only and mutually exclusive with
    # --config-events.
    proc, log = _run(args, tmp_path)
    assert proc.returncode == 64
    assert log == []


def test_all_region_scrape_exit_5_stops_with_5(tmp_path):
    # scrape exit 5 stops the all-region chain with 5.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--version", "world",
            "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="scrape",
        FAKE_FAIL_CODE="5",
    )
    assert proc.returncode == 5
    assert "pipeline: STOP:" in proc.stderr
    modules = [_driver_argv(line)[0] for line in log]
    assert modules == ["drivers.discover_events", "drivers.scrape"]


# --------------------------------------------------------------------------
# refresh / daily --all-region --site-version (P38)
# --------------------------------------------------------------------------


def _live_tail_expected(
    version, site_version, out, *, incremental=False,
    pre_debut_split=False,
):
    """Build the expected live-tail argv rows.

    Args:
        version: The dataset version string.
        site_version: The site version string.
        out: The output directory path.
        incremental: Whether the expected scrape_fixtures call carries
            ``--incremental``.
        pre_debut_split: Whether the expected
            ``resolve_pre_debut_identities`` call omits ``--no-split``
            (i.e. ``PRE_DEBUT_SPLIT=1``); by default it appends
            ``--no-split`` because the live default is carry-over-only.

    Returns:
        A list of six ``[module, ...args]`` lists in tail order.

    Raises:
        Nothing.
    """
    fixture_args = [
        "drivers.scrape_fixtures",
        "--tracked-events", "tracked_events.json",
        "--scope", version,
        "--version", version,
        "--select-version", "site",
        "--output-dir", str(out),
        "--tbd-out", f"{out}/{site_version}/tbd_fixtures.json",
    ]
    if incremental:
        fixture_args.append("--incremental")
    pre_debut_args = [
        "drivers.resolve_pre_debut_identities",
        "--version", version,
        "--output-dir", str(out),
        "--scope", version,
    ]
    if not pre_debut_split:
        pre_debut_args.append("--no-split")
    return [
        fixture_args,
        [
            "drivers.fetch_team_branding",
            "--version", version,
            "--site-version", site_version,
            "--output-dir", str(out),
        ],
        pre_debut_args,
        [
            "drivers.build_cold_start_priors",
            "--version", version,
            "--output-dir", str(out),
        ],
        [
            "drivers.export_predictions",
            "--version", version,
            "--site-version", site_version,
            "--output-dir", str(out),
        ],
        [
            "drivers.append_forecast_log",
            "--version", site_version,
            "--output-dir", str(out),
        ],
    ]


def test_refresh_all_region_site_version_exact_13_steps(tmp_path):
    # refresh --all-region --site-version v1 runs the world head then the
    # six-step live tail: 13 steps with a constant total.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    expected = [
        ["drivers.discover_events"],
        [
            "drivers.scrape",
            "--scope", "world",
            "--tracked-events", "tracked_events.json",
            "--delay", "3",
        ],
        ["drivers.reparse_cache", "--scope", "world"],
        ["drivers.materialize", "--version", "world",
         "--output-dir", str(out)],
        [
            "drivers.resolve_identities",
            "--version", "world",
            "--output-dir", str(out),
            "--overrides", "team_identity_overrides.world.json",
        ],
        ["drivers.labels", "--version", "world",
         "--output-dir", str(out)],
        ["drivers.check_map_pool_drift", "--version", "world",
         "--output-dir", str(out)],
    ] + _live_tail_expected("world", "v1", out)
    assert [_driver_argv(line) for line in log] == expected
    assert "[13/13] append_forecast_log" in proc.stderr
    assert "refresh ok (13 steps)" in proc.stderr


def test_daily_all_region_site_version_up_to_date_14_steps(tmp_path):
    # check exit 10 with --site-version: 8 head steps + 6 tail = 14.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="check_training_set",
        FAKE_FAIL_CODE="10",
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 14
    assert argvs[7][0] == "drivers.check_training_set"
    assert argvs[8:] == _live_tail_expected("world", "v1", out)
    assert "daily ok (14 steps, retrained=no)" in proc.stderr
    assert "[14/22]" in proc.stderr


def test_daily_all_region_site_version_full_retrain_22_steps(tmp_path):
    # Full retrain with --site-version: 16 world steps + 6 tail = 22.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 22
    assert argvs[13][0] == "drivers.check_training_set"
    assert argvs[14][0] == "drivers.model_provenance"
    assert argvs[15] == [
        "drivers.train_bootstrap_replicates",
        "--only-if-present",
        "--version", "world",
        "--output-dir", str(out),
    ]
    assert argvs[16:] == _live_tail_expected("world", "v1", out)
    assert "daily ok (22 steps, retrained=yes)" in proc.stderr
    assert "[22/22]" in proc.stderr


def test_daily_all_region_site_version_rejected_20_steps(tmp_path):
    # Promotion reject with --site-version: 14 world steps + 6 tail = 20.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="check_model_promotion",
        FAKE_FAIL_CODE="4",
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 20
    assert argvs[12][0] == "drivers.check_model_promotion"
    assert argvs[13][0] == "drivers.check_training_set"
    assert argvs[14:] == _live_tail_expected("world", "v1", out)
    assert "daily ok (20 steps, retrained=rejected)" in proc.stderr
    assert "[20/22]" in proc.stderr
    assert not any(
        argv[0] == "drivers.train_bootstrap_replicates"
        for argv in argvs
    )


@pytest.mark.parametrize(
    "fail_code",
    [2, 5],
)
def test_fetch_team_branding_failure_is_non_fatal(
    tmp_path, fail_code
):
    # A failing optional branding step logs a WARNING (plus the do-not-
    # retry note for exit 5) and the chain still finishes all 13 steps.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="fetch_team_branding",
        FAKE_FAIL_CODE=str(fail_code),
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    modules = [argv[0] for argv in argvs]
    assert len(argvs) == 13
    assert modules[8] == "drivers.fetch_team_branding"
    assert modules[9] == "drivers.resolve_pre_debut_identities"
    assert modules[10] == "drivers.build_cold_start_priors"
    assert modules[11] == "drivers.export_predictions"
    assert modules[12] == "drivers.append_forecast_log"
    assert (
        "pipeline: WARNING: optional step [9/13] "
        f"fetch_team_branding failed (exit {fail_code}); continuing"
        in proc.stderr
    )
    if fail_code == 5:
        assert (
            "pipeline: WARNING: vlr.gg blocked the logo fetch; "
            "do not retry" in proc.stderr
        )
    assert "FAILED at" not in proc.stderr
    assert "refresh ok (13 steps)" in proc.stderr


@pytest.mark.parametrize(
    "fail_code",
    [2, 5],
)
def test_pre_debut_identities_failure_is_non_fatal(
    tmp_path, fail_code
):
    # A failing optional pre-debut identities step logs a WARNING (plus
    # its own do-not-retry note for exit 5) and the chain still finishes
    # all 13 steps.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="resolve_pre_debut_identities",
        FAKE_FAIL_CODE=str(fail_code),
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    modules = [argv[0] for argv in argvs]
    assert len(argvs) == 13
    assert modules[9] == "drivers.resolve_pre_debut_identities"
    assert modules[10] == "drivers.build_cold_start_priors"
    assert modules[11] == "drivers.export_predictions"
    assert modules[12] == "drivers.append_forecast_log"
    assert (
        "pipeline: WARNING: optional step [10/13] "
        "resolve_pre_debut_identities failed "
        f"(exit {fail_code}); continuing"
        in proc.stderr
    )
    if fail_code == 5:
        assert (
            "pipeline: WARNING: vlr.gg blocked the "
            "resolve_pre_debut_identities fetch; do not retry"
            in proc.stderr
        )
        assert "vlr.gg blocked the logo fetch" not in proc.stderr
    assert "FAILED at" not in proc.stderr
    assert "refresh ok (13 steps)" in proc.stderr


@pytest.mark.parametrize(
    "fail_code",
    [2, 5],
)
def test_build_cold_start_priors_failure_is_non_fatal(
    tmp_path, fail_code
):
    # A failing optional build_cold_start_priors step logs a WARNING and
    # the chain still finishes all 13 steps (the export sees no artifact
    # and runs flat).
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="build_cold_start_priors",
        FAKE_FAIL_CODE=str(fail_code),
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    modules = [argv[0] for argv in argvs]
    assert len(argvs) == 13
    assert modules[10] == "drivers.build_cold_start_priors"
    assert modules[11] == "drivers.export_predictions"
    assert modules[12] == "drivers.append_forecast_log"
    assert (
        "pipeline: WARNING: optional step [11/13] "
        "build_cold_start_priors failed "
        f"(exit {fail_code}); continuing"
        in proc.stderr
    )
    assert "FAILED at" not in proc.stderr
    assert "refresh ok (13 steps)" in proc.stderr


@pytest.mark.parametrize(
    "args",
    [
        ["refresh", "--all-region"],
        ["retrain", "--all-region", "--site-version", "v1"],
        ["report", "--all-region", "--site-version", "v1"],
        ["daily", "--site-version", "v1"],
        ["refresh", "--site-version", "v1"],
        ["retrain", "--site-version", "v1"],
        ["report", "--site-version", "v1"],
        ["daily", "--all-region", "--site-version", "v1",
         "--config-events"],
        ["daily", "--all-region", "--site-version", "../bad"],
        ["daily", "--all-region", "--site-version="],
    ],
)
def test_site_version_usage_errors_exit_64(args, tmp_path):
    # Every invalid --site-version / --all-region combination exits 64
    # without running any driver.
    proc, log = _run(args, tmp_path)
    assert proc.returncode == 64
    assert log == []


# --------------------------------------------------------------------------
# P42 --incremental (amendment 1)
# --------------------------------------------------------------------------


def test_refresh_all_region_incremental_argv(tmp_path):
    # --incremental with refresh --all-region passes the pre-discovery
    # tracked_events.json snapshot path to the head scrape's
    # --cached-completed-listings and --incremental to scrape_fixtures.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--incremental",
            "--version", "world", "--site-version", "v1",
            "--output-dir", str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    head_argv = argvs[1]
    assert len(head_argv) == 9
    assert head_argv[:8] == [
        "drivers.scrape",
        "--scope", "world",
        "--tracked-events", "tracked_events.json",
        "--delay", "3",
        "--cached-completed-listings",
    ]
    snapshot = Path(head_argv[8])
    assert snapshot.name.startswith("pipeline-events-baseline.")
    assert not snapshot.exists()
    assert argvs[7:] == _live_tail_expected(
        "world", "v1", out, incremental=True
    )
    assert "refresh ok (13 steps)" in proc.stderr


def test_refresh_all_region_without_incremental_unchanged(tmp_path):
    # Without the flag neither the head scrape nor scrape_fixtures gets
    # the incremental flags.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region",
            "--version", "world", "--site-version", "v1",
            "--output-dir", str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert "--cached-completed-listings" not in argvs[1]
    assert "--incremental" not in argvs[7]
    assert "--scope" in argvs[7]


@pytest.mark.parametrize(
    "args",
    [
        ["refresh", "--incremental"],
        ["daily", "--all-region", "--incremental"],
        ["retrain", "--incremental"],
        ["report", "--incremental"],
    ],
)
def test_incremental_usage_errors_exit_64(args, tmp_path):
    # --incremental is only valid with refresh --all-region; every other
    # combination exits 64 without invoking a driver.
    proc, log = _run(args, tmp_path)
    assert proc.returncode == 64
    assert log == []
    assert "--incremental is only valid with refresh --all-region" in (
        proc.stderr
    )


def test_daily_all_region_replicates_optional_failure_continues(tmp_path):
    # A failing promote-branch replicate refresh logs a WARNING and the
    # chain continues through the live tail.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="train_bootstrap_replicates",
        FAKE_FAIL_CODE="1",
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 22
    assert argvs[15] == [
        "drivers.train_bootstrap_replicates",
        "--only-if-present",
        "--version", "world",
        "--output-dir", str(out),
    ]
    assert argvs[16:] == _live_tail_expected("world", "v1", out)
    assert "optional step [16/22] train_bootstrap_replicates failed" in (
        proc.stderr
    )
    assert "daily ok (22 steps, retrained=yes)" in proc.stderr


def test_reject_up_to_date_and_refresh_never_invoke_replicates(tmp_path):
    # Up-to-date daily --all-region --site-version, rejected promotion
    # and refresh --all-region (with and without --incremental) never
    # invoke train_bootstrap_replicates.
    out = tmp_path / "out"
    cases = [
        (
            "up",
            [
                "daily", "--all-region", "--version", "world",
                "--site-version", "v1", "--output-dir", str(out),
            ],
            {"FAKE_FAIL_MODULE": "check_training_set",
             "FAKE_FAIL_CODE": "10"},
        ),
        (
            "rejected",
            [
                "daily", "--all-region", "--version", "world",
                "--site-version", "v1", "--output-dir", str(out),
            ],
            {"FAKE_FAIL_MODULE": "check_model_promotion",
             "FAKE_FAIL_CODE": "4"},
        ),
        (
            "refresh",
            [
                "refresh", "--all-region", "--version", "world",
                "--site-version", "v1", "--output-dir", str(out),
            ],
            {},
        ),
        (
            "refresh-incr",
            [
                "refresh", "--all-region", "--version", "world",
                "--site-version", "v1", "--output-dir", str(out),
                "--incremental",
            ],
            {},
        ),
    ]
    for name, args, env in cases:
        run_dir = tmp_path / name
        run_dir.mkdir()
        proc, log = _run(args, run_dir, **env)
        assert proc.returncode == 0
        assert not any(
            _driver_argv(line)[0] == "drivers.train_bootstrap_replicates"
            for line in log
        )


def test_v1_chains_invoke_replicates_without_only_if_present(tmp_path):
    # The v1 retrain and daily chains keep their required
    # train_bootstrap_replicates step without --only-if-present.
    for subcommand in ("retrain", "daily"):
        run_dir = tmp_path / subcommand
        run_dir.mkdir()
        out = run_dir / "out"
        proc, log = _run(
            [subcommand, "--version", "v1", "--output-dir", str(out)],
            run_dir,
        )
        assert proc.returncode == 0
        argvs = [_driver_argv(line) for line in log]
        tbr = [
            argv for argv in argvs
            if argv[0] == "drivers.train_bootstrap_replicates"
        ]
        assert tbr == [[
            "drivers.train_bootstrap_replicates",
            "--version", "v1",
            "--output-dir", str(out),
        ]]


# --------------------------------------------------------------------------
# M55 / task 141: PRE_DEBUT_SPLIT toggle (carry-over-only default)
# --------------------------------------------------------------------------


def _pre_debut_argv(log):
    """Return the resolve_pre_debut_identities argv from a shim log.

    Args:
        log: The list of raw shim log lines from one pipeline run.

    Returns:
        The ``[module, ...args]`` list of the single
        ``resolve_pre_debut_identities`` call.

    Raises:
        StopIteration: If the log holds no such call.
    """
    return next(
        _driver_argv(line) for line in log
        if _driver_argv(line)[0]
        == "drivers.resolve_pre_debut_identities"
    )


def test_pre_debut_split_unset_defaults_to_carry_over(tmp_path):
    # With PRE_DEBUT_SPLIT absent the live tail runs 13 steps and the
    # pre-debut step receives --no-split, shown in the progress line.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 13
    assert _pre_debut_argv(log)[-1] == "--no-split"
    assert argvs[7:] == _live_tail_expected("world", "v1", out)
    assert (
        "resolve_pre_debut_identities" in proc.stderr
        and "--no-split" in proc.stderr
    )
    assert "refresh ok (13 steps)" in proc.stderr


@pytest.mark.parametrize("value", ["0", ""])
def test_pre_debut_split_zero_or_empty_is_carry_over(tmp_path, value):
    # PRE_DEBUT_SPLIT=0 and an empty value both give the same carry-over
    # argv as an unset variable.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        PRE_DEBUT_SPLIT=value,
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 13
    assert argvs[7:] == _live_tail_expected("world", "v1", out)
    assert _pre_debut_argv(log)[-1] == "--no-split"


def test_pre_debut_split_one_enables_new_splits(tmp_path):
    # PRE_DEBUT_SPLIT=1 omits --no-split anywhere in the log and keeps
    # the 13-step count.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        PRE_DEBUT_SPLIT="1",
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 13
    assert argvs[7:] == _live_tail_expected(
        "world", "v1", out, pre_debut_split=True
    )
    assert "--no-split" not in proc.stderr
    assert all("--no-split" not in argv for argv in argvs)
    assert "refresh ok (13 steps)" in proc.stderr


def test_pre_debut_split_one_daily_up_to_date_no_no_split(tmp_path):
    # PRE_DEBUT_SPLIT=1 on the daily up-to-date path (exit 10) keeps 14
    # steps and omits --no-split from the live tail.
    out = tmp_path / "out"
    proc, log = _run(
        [
            "daily", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        FAKE_FAIL_MODULE="check_training_set",
        FAKE_FAIL_CODE="10",
        PRE_DEBUT_SPLIT="1",
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 14
    assert argvs[8:] == _live_tail_expected(
        "world", "v1", out, pre_debut_split=True
    )
    assert "--no-split" not in proc.stderr
    assert all("--no-split" not in argv for argv in argvs)
    assert "daily ok (14 steps, retrained=no)" in proc.stderr


@pytest.mark.parametrize("value", ["true", "yes", "2", "01"])
def test_pre_debut_split_invalid_value_exits_64(tmp_path, value):
    # Any value other than 0 or 1 is a loud global usage error that runs
    # no driver.
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1",
        ],
        tmp_path,
        PRE_DEBUT_SPLIT=value,
    )
    assert proc.returncode == 64
    assert log == []
    assert "PRE_DEBUT_SPLIT must be 0 or 1" in proc.stderr


def test_help_documents_pre_debut_split(tmp_path):
    # --help stdout documents the PRE_DEBUT_SPLIT environment variable.
    proc, log = _run(["--help"], tmp_path)
    assert proc.returncode == 0
    assert log == []
    assert "PRE_DEBUT_SPLIT" in proc.stdout


# --------------------------------------------------------------------------
# M45 / task 153: SHADOW_ERA_D00 toggle
# --------------------------------------------------------------------------


def _shadow_calls(log):
    """Return the shadow_era argv lists from a shim log.

    Args:
        log: The list of raw shim log lines from one pipeline run.

    Returns:
        A list of ``[module, sub, ...args]`` lists for every
        ``drivers.shadow_era`` invocation in order.

    Raises:
        Nothing.
    """
    return [
        _driver_argv(line) for line in log
        if _driver_argv(line)[0] == "drivers.shadow_era"
    ]


# SHADOW_ERA_D00=1 in refresh --all-region appends shadow_era forecast
# after append_forecast_log and reports 14 steps.
def test_shadow_one_refresh_runs_forecast_last(tmp_path):
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        SHADOW_ERA_D00="1",
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    assert len(argvs) == 14
    assert argvs[7:13] == _live_tail_expected("world", "v1", out)
    assert argvs[-1] == [
        "drivers.shadow_era",
        "forecast",
        "--version", "world",
        "--site-version", "v1",
        "--output-dir", str(out),
    ]
    assert "refresh ok (14 steps)" in proc.stderr
    assert "[14/14] shadow_era forecast" in proc.stderr


# SHADOW_ERA_D00=1 in daily --all-region --site-version gives 24/16/22
# steps with shadow train before forecast, both after the live tail.
def test_shadow_one_daily_all_paths_step_counts_and_order(tmp_path):
    out = tmp_path / "out"
    cases = [
        ("retrained", {}, 24),
        (
            "up-to-date",
            {
                "FAKE_FAIL_MODULE": "check_training_set",
                "FAKE_FAIL_CODE": "10",
            },
            16,
        ),
        (
            "rejected",
            {
                "FAKE_FAIL_MODULE": "check_model_promotion",
                "FAKE_FAIL_CODE": "4",
            },
            22,
        ),
    ]
    for name, env, expected_total in cases:
        run_dir = tmp_path / name
        run_dir.mkdir()
        proc, log = _run(
            [
                "daily", "--all-region", "--version", "world",
                "--site-version", "v1", "--output-dir", str(out),
            ],
            run_dir,
            SHADOW_ERA_D00="1",
            **env,
        )
        assert proc.returncode == 0, (name, proc.stderr)
        argvs = [_driver_argv(line) for line in log]
        assert len(argvs) == expected_total, name
        shadow = [
            (idx, argv) for idx, argv in enumerate(argvs)
            if argv[0] == "drivers.shadow_era"
        ]
        assert [argv[1] for _idx, argv in shadow] == [
            "train",
            "forecast",
        ], name
        append_idx = next(
            idx for idx, argv in enumerate(argvs)
            if argv[0] == "drivers.append_forecast_log"
        )
        assert append_idx < shadow[0][0], name
        assert shadow[0][0] < shadow[1][0], name
        assert shadow[0][1] == [
            "drivers.shadow_era", "train",
            "--version", "world", "--output-dir", str(out),
        ]
        assert shadow[1][1] == [
            "drivers.shadow_era", "forecast",
            "--version", "world", "--site-version", "v1",
            "--output-dir", str(out),
        ]
        assert f"daily ok ({expected_total} steps" in proc.stderr


# A shadow step failure (exit 1 or 124) still exits 0 with the WARNING
# and leaves every live step's argv unchanged.
@pytest.mark.parametrize("code", ["1", "124"])
def test_shadow_failure_is_warning_only(tmp_path, code):
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        SHADOW_ERA_D00="1",
        FAKE_FAIL_MODULE="shadow_era",
        FAKE_FAIL_CODE=code,
    )
    assert proc.returncode == 0
    argvs = [_driver_argv(line) for line in log]
    live = [argv for argv in argvs if argv[0] != "drivers.shadow_era"]
    assert live == [
        _driver_argv(line) for line in log
        if _driver_argv(line)[0] != "drivers.shadow_era"
    ]
    assert argvs[7:13] == _live_tail_expected("world", "v1", out)
    assert (
        f"pipeline: WARNING: shadow step [14/14] shadow_era forecast "
        f"failed (exit {code}); live outputs unaffected"
        in proc.stderr
    )
    assert "refresh ok (14 steps)" in proc.stderr


# SHADOW_ERA_D00=2 is a usage error; 0 and unset give today's exact
# step lists.
def test_shadow_toggle_validation_and_off_unchanged(tmp_path):
    out = tmp_path / "out"
    proc, log = _run(
        [
            "refresh", "--all-region", "--version", "world",
            "--site-version", "v1", "--output-dir", str(out),
        ],
        tmp_path,
        SHADOW_ERA_D00="2",
    )
    assert proc.returncode == 64
    assert log == []
    assert "SHADOW_ERA_D00 must be 0 or 1" in proc.stderr
    for value in (None, "0"):
        run_dir = tmp_path / f"run-{value}"
        run_dir.mkdir()
        kwargs = {} if value is None else {"SHADOW_ERA_D00": value}
        proc, log = _run(
            [
                "refresh", "--all-region", "--version", "world",
                "--site-version", "v1", "--output-dir", str(out),
            ],
            run_dir,
            **kwargs,
        )
        assert proc.returncode == 0
        argvs = [_driver_argv(line) for line in log]
        assert len(argvs) == 13
        assert argvs[7:] == _live_tail_expected("world", "v1", out)
        assert "refresh ok (13 steps)" in proc.stderr
        assert not _shadow_calls(log)


# The v1 chains (--config-events / non-all-region) and report never run
# shadow steps even with SHADOW_ERA_D00=1.
def test_shadow_never_runs_on_v1_or_report_chains(tmp_path):
    cases = [
        ["refresh", "--version", "v1", "--output-dir", "out"],
        ["retrain", "--version", "v1", "--output-dir", "out"],
        ["daily", "--version", "v1", "--output-dir", "out"],
        ["refresh", "--config-events", "--version", "v1",
         "--output-dir", "out"],
        ["report", "--version", "v1", "--output-dir", "out"],
        ["daily", "--all-region", "--version", "world",
         "--output-dir", "out"],
    ]
    for index, args in enumerate(cases):
        run_dir = tmp_path / f"case-{index}"
        run_dir.mkdir()
        proc, log = _run(
            args, run_dir, SHADOW_ERA_D00="1"
        )
        assert proc.returncode == 0, (args, proc.stderr)
        assert not _shadow_calls(log), args


# The script text wraps only the shadow path in timeout -k 30.
def test_shadow_timeout_wrapper_present():
    text = _SCRIPT.read_text(encoding="utf-8")
    assert text.count("timeout -k 30") == 1
    assert 'SHADOW_STEP_TIMEOUT=1200' in text
    assert 'timeout -k 30 "$SHADOW_STEP_TIMEOUT"' in text
