"""Tests for ``drivers/check_event_window.py`` (P25, task 083).

The driver is a pure decision gate, so every rule is exercised by calling
:func:`drivers.check_event_window.decide` (a pure function of config,
artifact and a fixed ``now``) or :func:`drivers.check_event_window.main`
with explicit argv and ``--now``. Every timestamp is hand-computed; no
test reads the wall clock.
"""

import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from drivers import check_event_window

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = REPO_ROOT / "automation.json"
DEV_ARTIFACT = (
    REPO_ROOT / "tests" / "fixtures" / "presentation" / "dev_artifact.json"
)


def _utc(*args):
    """Build an aware UTC datetime from ``(year, month, day, hour, minute)``.

    Args:
        *args: The datetime fields (year, month, day, hour, minute).

    Returns:
        An aware :class:`datetime.datetime` fixed to UTC.

    Raises:
        TypeError: If the field count does not match ``datetime``'s
            constructor (a genuine test bug).
    """
    return datetime(*args, tzinfo=timezone.utc)  # noqa: UP017


def _section(**overrides):
    """Build a valid ``event_window`` config section with overrides.

    Args:
        **overrides: Keys to replace in the shipped defaults
            (``enabled``, ``cron_interval_hours``, ``lead_hours``).

    Returns:
        A dict with the default values merged with ``overrides``.

    Raises:
        Nothing.
    """
    base = {"enabled": True, "cron_interval_hours": 6, "lead_hours": 6}
    base.update(overrides)
    return base


def _config(**overrides):
    """Wrap :func:`_section` in a root object for :func:`load_config`.

    Args:
        **overrides: Forwarded to :func:`_section`.

    Returns:
        A ``{"event_window": {...}}`` dict.

    Raises:
        Nothing.
    """
    return {"event_window": _section(**overrides)}


def _artifact(generated_at="2026-09-01T00:00:00", fixtures=None):
    """Build a minimal artifact dict for :func:`decide`.

    Args:
        generated_at: The ``generated_at`` wire value.
        fixtures: A list of fixture dicts (default: ``None`` → ``[]``).

    Returns:
        A dict with ``generated_at`` and a ``fixtures`` list.

    Raises:
        Nothing.
    """
    return {
        "generated_at": generated_at,
        "fixtures": [] if fixtures is None else fixtures,
    }


def _write_config(tmp_path, config):
    """Write an automation config dict to ``tmp_path``.

    Args:
        tmp_path: The pytest temporary directory.
        config: The config dict to serialize.

    Returns:
        The path written, as a :class:`pathlib.Path`.

    Raises:
        OSError: If the file cannot be created/written.
    """
    path = tmp_path / "automation.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def _write_artifact(tmp_path, artifact, name="predictions.json"):
    """Write an artifact dict (or raw text) to ``tmp_path``.

    Args:
        tmp_path: The pytest temporary directory.
        artifact: The artifact dict to serialize, or a raw string to
            write verbatim (for the invalid-JSON case).
        name: The filename (default ``"predictions.json"``).

    Returns:
        The path written, as a :class:`pathlib.Path`.

    Raises:
        OSError: If the file cannot be created/written.
    """
    path = tmp_path / name
    if isinstance(artifact, str):
        path.write_text(artifact, encoding="utf-8")
    else:
        path.write_text(
            json.dumps(artifact, indent=2) + "\n", encoding="utf-8"
        )
    return path


def _run_main(capsys, argv):
    """Run ``check_event_window.main(argv)`` and capture output.

    Args:
        capsys: The pytest stdout/stderr capture fixture.
        argv: The full argv list to pass to ``main``.

    Returns:
        A ``(return_code, stdout, stderr)`` tuple.
    """
    code = check_event_window.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- (a) window_start flooring -----------------------------------------


@pytest.mark.parametrize(
    "now,expected",
    [
        (_utc(2026, 9, 13, 5, 59), _utc(2026, 9, 13, 0, 0)),
        (_utc(2026, 9, 13, 6, 0), _utc(2026, 9, 13, 6, 0)),
        (_utc(2026, 9, 13, 6, 17), _utc(2026, 9, 13, 6, 0)),
        (_utc(2026, 9, 13, 23, 59), _utc(2026, 9, 13, 18, 0)),
    ],
)
def test_window_start_floors_to_six_hour_boundary(now, expected):
    # S floors to a multiple of 6 hours in UTC (00/06/12/18).
    assert check_event_window.window_start(now, 6) == expected


# --- (b) the four rules, in order --------------------------------------


def test_disabled_beats_everything():
    # Rule 1 precedes rule 4: even an in-window fixture is skipped.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    config["enabled"] = False
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(fixtures=[{"scheduled_at": "2026-09-13T13:00:00"}])
    run, reason = check_event_window.decide(config, artifact, now)
    assert run is False
    assert reason == "disabled"


def test_already_refreshed_beats_in_window_fixture():
    # Rule 3 precedes rule 4: generated_at >= S skips even with a match.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)  # S = 06:00
    artifact = _artifact(
        generated_at="2026-09-13T06:00:00",
        fixtures=[{"scheduled_at": "2026-09-13T13:00:00"}],
    )
    run, reason = check_event_window.decide(config, artifact, now)
    assert run is False
    assert reason == "already refreshed this window"


def test_in_window_fixture_runs():
    # Rule 4's positive case.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)  # S=06:00, window [12:00, 18:00)
    artifact = _artifact(fixtures=[{"scheduled_at": "2026-09-13T13:00:00"}])
    run, reason = check_event_window.decide(config, artifact, now)
    assert run is True
    assert reason == "fixture in window"


def test_no_fixture_in_window_skips():
    # Rule 4's negative case.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(fixtures=[{"scheduled_at": "2026-09-20T13:00:00"}])
    run, reason = check_event_window.decide(config, artifact, now)
    assert run is False
    assert reason == "no fixture in window"


# --- (c) window boundaries ---------------------------------------------


@pytest.mark.parametrize(
    "scheduled_at,expected_run",
    [
        ("2026-09-13T06:00:00", True),    # S+L (inclusive)
        ("2026-09-13T12:00:00", False),   # S+L+I (exclusive)
        ("2026-09-13T11:59:59", True),    # S+L+I - 1s
        ("2026-09-13T05:59:59", False),   # S+L - 1s
    ],
)
def test_window_boundaries(scheduled_at, expected_run):
    # With S=00:00, lead=6, interval=6 the window is [06:00, 12:00).
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 0, 0)
    artifact = _artifact(fixtures=[{"scheduled_at": scheduled_at}])
    run, _ = check_event_window.decide(config, artifact, now)
    assert run is expected_run


# --- (d) offset conversion ----------------------------------------------


def test_offset_scheduled_at_is_converted_to_utc():
    # 13:00+02:00 is 11:00 UTC — before the [12:00, 18:00) window, so it
    # skips. A naive reading (13:00) would wrongly run.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(
        fixtures=[{"scheduled_at": "2026-09-13T13:00:00+02:00"}]
    )
    run, reason = check_event_window.decide(config, artifact, now)
    assert run is False
    assert reason == "no fixture in window"


def test_z_suffix_is_converted_to_utc():
    # Z is accepted and equals +00:00 (Python 3.10 lacks fromisoformat's Z).
    parsed = check_event_window.parse_utc_naive("2026-09-13T13:00:00Z")
    assert parsed == _utc(2026, 9, 13, 13, 0)


# --- (e) unparseable scheduled_at ---------------------------------------


def test_unparseable_scheduled_at_ignored_and_counted():
    # One unparseable fixture: skipped, and the count is in the reason.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(fixtures=[{"scheduled_at": "not-a-time"}])
    run, reason = check_event_window.decide(config, artifact, now)
    assert run is False
    assert reason == "no fixture in window (1 unparseable scheduled_at)"


def test_unparseable_scheduled_at_does_not_block_in_window_fixture():
    # A parseable in-window fixture still runs despite an unparseable one.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(
        fixtures=[
            {"scheduled_at": "not-a-time"},
            {"scheduled_at": "2026-09-13T13:00:00"},
        ]
    )
    run, _ = check_event_window.decide(config, artifact, now)
    assert run is True


# --- (f) unparseable generated_at ---------------------------------------


def test_unparseable_generated_at_does_not_skip():
    # Rule 3 only skips on a parseable generated_at >= S; an unparseable
    # one falls through to rule 4 (a refresh repairs it).
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(
        generated_at="not-a-time",
        fixtures=[{"scheduled_at": "2026-09-13T13:00:00"}],
    )
    run, reason = check_event_window.decide(config, artifact, now)
    assert run is True
    assert reason == "fixture in window"


# --- (g) unreadable artifact skips with exit 0 --------------------------


def _artifact_skip_case(tmp_path, capsys, artifact_path, expected_reason):
    """Run ``main`` against one unreadable-artifact case and assert skip.

    Args:
        tmp_path: The pytest temporary directory.
        capsys: The pytest capture fixture.
        artifact_path: The ``--artifact`` value.
        expected_reason: A substring of the expected skip reason.

    Returns:
        Nothing.

    Raises:
        AssertionError: On an exit code or reason mismatch.
    """
    config = _write_config(tmp_path, _config())
    code, out, err = _run_main(
        capsys,
        [
            "--config",
            str(config),
            "--artifact",
            str(artifact_path),
            "--now",
            "2026-09-13T06:00:00Z",
        ],
    )
    assert code == 0
    assert "skip" in out
    assert expected_reason in out
    assert err == ""


def test_missing_artifact_skips(tmp_path, capsys):
    # Rule 2: a missing committed artifact is a skip, not a crash.
    _artifact_skip_case(
        tmp_path, capsys, tmp_path / "nope.json", "artifact missing"
    )


def test_invalid_json_artifact_skips(tmp_path, capsys):
    # Rule 2: invalid JSON is a skip.
    path = _write_artifact(tmp_path, "not json\n")
    _artifact_skip_case(
        tmp_path, capsys, path, "artifact not valid JSON"
    )


def test_no_fixtures_list_skips(tmp_path, capsys):
    # Rule 2: a JSON object without a fixtures list is a skip.
    path = _write_artifact(tmp_path, {"generated_at": "2026-09-01T00:00:00"})
    _artifact_skip_case(
        tmp_path, capsys, path, "artifact has no fixtures list"
    )


# --- (h) invalid config exits 1 -----------------------------------------


@pytest.mark.parametrize(
    "section",
    [
        _section(bogus=1),
        _section(cron_interval_hours=5),
        _section(cron_interval_hours=True),
        _section(lead_hours=49),
        _section(enabled=1),
    ],
)
def test_invalid_config_exits_1(tmp_path, capsys, section):
    # Every malformed event_window section fails loudly (exit 1).
    config = _write_config(tmp_path, {"event_window": section})
    code, out, err = _run_main(capsys, ["--config", str(config)])
    assert code == 1
    assert out == ""
    assert "invalid config" in err


# --- (i) invalid --now exits 2 ------------------------------------------


def test_invalid_now_exits_2(tmp_path, capsys):
    # A malformed --now is an argparse usage error (exit 2).
    config = _write_config(tmp_path, _config())
    with pytest.raises(SystemExit) as excinfo:
        check_event_window.main(
            ["--config", str(config), "--now", "not-a-time"]
        )
    assert excinfo.value.code == 2


# --- (j) GitHub output stays two clean lines ----------------------------


def test_github_output_two_lines_clean(tmp_path, capsys):
    # A fixture whose scheduled_at contains a newline is unparseable; the
    # reason must still sanitise to one line so --github-output has
    # exactly two `key=` lines.
    artifact = _artifact(
        generated_at="2026-09-01T00:00:00",
        fixtures=[{"scheduled_at": "2026-09-13\n10:00:00"}],
    )
    artifact_path = _write_artifact(tmp_path, artifact)
    config = _write_config(tmp_path, _config())
    out_path = tmp_path / "ghout.txt"
    code, _, _ = _run_main(
        capsys,
        [
            "--config",
            str(config),
            "--artifact",
            str(artifact_path),
            "--now",
            "2026-09-13T06:00:00Z",
            "--github-output",
            str(out_path),
        ],
    )
    assert code == 0
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(re.match(r"^\w+=", line) for line in lines)


def test_sanitize_reason_collapses_newlines():
    # The sanitise helper collapses every whitespace run to one space.
    assert check_event_window._sanitize_reason("a\nb\tc") == "a b c"


# --- (k) stdlib-only imports --------------------------------------------


def test_module_imports_only_stdlib():
    # The gate job runs with no pip install, so the driver must import
    # only the stdlib.
    allowed = {
        "json",
        "argparse",
        "datetime",
        "pathlib",
        "sys",
        "os",
        "re",
        "typing",
        "__future__",
    }
    source = Path(check_event_window.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in allowed:
                    offenders.append(top)
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top not in allowed:
                offenders.append(top)
    assert offenders == []


# --- (l) shipped config loads -------------------------------------------


def test_shipped_automation_config_loads():
    # The checked-in automation.json satisfies the driver's strict loader.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    assert config["enabled"] is True
    assert config["cron_interval_hours"] == 6
    assert config["lead_hours"] == 6


def test_shipped_artifact_decides():
    # A sanity dry run against the committed dev artifact fixture.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    data = json.loads(DEV_ARTIFACT.read_text(encoding="utf-8"))
    now = _utc(2026, 9, 13, 6, 0)
    run, reason = check_event_window.decide(config, data, now)
    assert run is True
    assert reason == "fixture in window"


def test_window_start_round_trips_a_full_day():
    # Every six-hour boundary of one UTC day maps to itself.
    for hour in (0, 6, 12, 18):
        now = _utc(2026, 9, 13, hour, 0)
        assert check_event_window.window_start(now, 6) == now


def test_map_pool_drift_top_level_key_accepted(tmp_path):
    # The event_window loader ignores the map_pool_drift section it does
    # not own and accepts the shipped automation.json.
    config_path = tmp_path / "automation.json"
    config_path.write_text(
        json.dumps(
            {
                "event_window": _section(),
                "map_pool_drift": {"ignore_through": "2026-08-23"},
            }
        ),
        encoding="utf-8",
    )
    loaded = check_event_window.load_config(str(config_path))
    assert loaded["enabled"] is True
    assert check_event_window.load_config(str(SHIPPED_CONFIG))[
        "enabled"
    ] is True
