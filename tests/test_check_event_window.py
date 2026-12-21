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
from datetime import datetime, timedelta, timezone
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
    run, reason, _ = check_event_window.decide(config, artifact, now)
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
    run, reason, _ = check_event_window.decide(config, artifact, now)
    assert run is False
    assert reason == "already refreshed this window"


def test_in_window_fixture_runs():
    # Rule 4's positive case.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)  # S=06:00, window [12:00, 18:00)
    artifact = _artifact(fixtures=[{"scheduled_at": "2026-09-13T13:00:00"}])
    run, reason, _ = check_event_window.decide(config, artifact, now)
    assert run is True
    assert reason == "fixture in window"


def test_no_fixture_in_window_skips():
    # Rule 4's negative case.
    config = check_event_window.load_config(str(SHIPPED_CONFIG))
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(fixtures=[{"scheduled_at": "2026-09-20T13:00:00"}])
    run, reason, _ = check_event_window.decide(config, artifact, now)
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
    run, _, _ = check_event_window.decide(config, artifact, now)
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
    run, reason, _ = check_event_window.decide(config, artifact, now)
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
    run, reason, _ = check_event_window.decide(config, artifact, now)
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
    run, _, _ = check_event_window.decide(config, artifact, now)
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
    run, reason, _ = check_event_window.decide(config, artifact, now)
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
    assert len(lines) == 3
    assert all(re.match(r"^\w+=", line) for line in lines)
    assert lines[2].startswith("mode=")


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
    run, reason, _ = check_event_window.decide(config, data, now)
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


# --- P42: new config keys ----------------------------------------------


_NEW_INT_RANGES = {
    "active_lead_hours": (0, 24),
    "active_tail_hours": (1, 24),
    "active_min_gap_minutes": (1, 180),
    "tbd_horizon_hours": (1, 24),
    "tbd_min_gap_minutes": (1, 60),
    "failure_backoff_minutes": (0, 720),
    "blocked_backoff_hours": (0, 48),
}


@pytest.mark.parametrize("key,bad", [
    (key, bad)
    for key in _NEW_INT_RANGES
    for bad in ("2", True, False, None, 1.5)
])
def test_new_config_keys_reject_non_int_and_bool(tmp_path, key, bad):
    # Every P42 key rejects strings, floats, None and bools.
    config_path = _write_config(tmp_path, _config(**{key: bad}))
    with pytest.raises(ValueError):
        check_event_window.load_config(str(config_path))


@pytest.mark.parametrize("key,value", [
    (key, value)
    for key, (low, high) in _NEW_INT_RANGES.items()
    for value in (low, high)
])
def test_new_config_keys_accept_range_ends(tmp_path, key, value):
    # Each key's inclusive range ends load successfully (with the
    # cross-check satisfied when the key participates in it).
    section = _section(**{key: value})
    if key == "active_min_gap_minutes" and value < 20:
        section["tbd_min_gap_minutes"] = value
    if key == "tbd_min_gap_minutes" and value > 45:
        section["active_min_gap_minutes"] = value
    config_path = _write_config(tmp_path, {"event_window": section})
    loaded = check_event_window.load_config(str(config_path))
    assert loaded[key] == value


@pytest.mark.parametrize("key,value", [
    (key, value)
    for key, (low, high) in _NEW_INT_RANGES.items()
    for value in (low - 1, high + 1)
])
def test_new_config_keys_reject_out_of_range(tmp_path, key, value):
    # One below the minimum and one above the maximum are rejected.
    section = _section(**{key: value})
    if key == "active_min_gap_minutes" and 1 <= value <= 180:
        section["tbd_min_gap_minutes"] = min(20, value)
    if key == "tbd_min_gap_minutes" and 1 <= value <= 60:
        section["active_min_gap_minutes"] = max(45, value)
    config_path = _write_config(tmp_path, {"event_window": section})
    with pytest.raises(ValueError):
        check_event_window.load_config(str(config_path))


def test_new_config_cross_check_rejects_tbd_gap_above_active(tmp_path):
    # tbd_min_gap_minutes must be <= active_min_gap_minutes.
    path = _write_config(
        tmp_path,
        _config(
            active_min_gap_minutes=10,
            tbd_min_gap_minutes=11,
        ),
    )
    with pytest.raises(ValueError):
        check_event_window.load_config(str(path))


def test_new_config_defaults_when_missing(tmp_path):
    # Missing P42 keys take the shipped defaults, and load_config
    # returns all ten keys.
    path = _write_config(tmp_path, _config())
    loaded = check_event_window.load_config(str(path))
    assert loaded == {
        "enabled": True,
        "cron_interval_hours": 6,
        "lead_hours": 6,
        "active_lead_hours": 2,
        "active_tail_hours": 8,
        "active_min_gap_minutes": 45,
        "tbd_horizon_hours": 12,
        "tbd_min_gap_minutes": 20,
        "failure_backoff_minutes": 60,
        "blocked_backoff_hours": 6,
    }


def test_shipped_automation_config_has_p42_defaults():
    # The checked-in automation.json names every P42 key explicitly with
    # the shipped defaults.
    section = json.loads(SHIPPED_CONFIG.read_text(encoding="utf-8"))[
        "event_window"
    ]
    assert section["active_lead_hours"] == 2
    assert section["active_tail_hours"] == 8
    assert section["active_min_gap_minutes"] == 45
    assert section["tbd_horizon_hours"] == 12
    assert section["tbd_min_gap_minutes"] == 20
    assert section["failure_backoff_minutes"] == 60
    assert section["blocked_backoff_hours"] == 6


# --- P42: tolerant loaders ---------------------------------------------


def test_load_tbd_missing_and_empty(tmp_path):
    # Missing sidecar is silent; empty is ignored with a note.
    missing = tmp_path / "nope.json"
    assert check_event_window.load_tbd_fixtures(str(missing)) == ([], None)
    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    entries, note = check_event_window.load_tbd_fixtures(str(empty))
    assert entries == []
    assert note and "tbd sidecar ignored" in note


def test_load_tbd_invalid_json_and_wrong_shape(tmp_path):
    # Invalid JSON, non-object roots, wrong schema or missing list all
    # return an empty list with a short note.
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    entries, note = check_event_window.load_tbd_fixtures(str(bad))
    assert entries == []
    assert note == "tbd sidecar ignored: not valid JSON"
    for payload in (
        [],
        {"schema_version": 2, "tbd_fixtures": []},
        {"schema_version": 1},
        {"schema_version": 1, "tbd_fixtures": {}},
    ):
        path = tmp_path / "shape.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        entries, note = check_event_window.load_tbd_fixtures(str(path))
        assert entries == []
        assert note is not None


def test_load_tbd_partial_bad_entries_skipped_and_sorted(tmp_path):
    # Good entries survive malformed neighbours; malformed entries are
    # counted in the note; output is de-duplicated and sorted.
    path = tmp_path / "tbd.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tbd_fixtures": [
                    {
                        "event": "E",
                        "match_id": "2",
                        "scheduled_at": "2027-01-13T05:00:00",
                    },
                    {
                        "event": "E",
                        "match_id": "1",
                        "scheduled_at": "2027-01-12T05:00:00",
                    },
                    {
                        "event": "E",
                        "match_id": "1",
                        "scheduled_at": "2027-01-14T05:00:00",
                    },
                    {"match_id": "bad", "scheduled_at": "nope"},
                    "not-a-dict",
                ],
            }
        ),
        encoding="utf-8",
    )
    entries, note = check_event_window.load_tbd_fixtures(str(path))
    assert [mid for mid, _ in entries] == ["1", "2"]
    assert entries[0][1] == _utc(2027, 1, 12, 5, 0)
    assert note == "tbd sidecar: 2 malformed entries skipped"


def test_load_forecast_missing_empty_and_malformed(tmp_path):
    # Missing/empty log is silent; malformed lines are skipped and
    # counted, and valid entries remain in file order.
    missing = tmp_path / "nope.jsonl"
    assert check_event_window.load_forecast_entries(str(missing)) == (
        [], None
    )
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    assert check_event_window.load_forecast_entries(str(empty)) == (
        [], None
    )
    log = tmp_path / "log.jsonl"
    log.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "match_id": "2",
                        "scheduled_at": "2027-01-11T05:00:00",
                    }
                ),
                "{not json",
                json.dumps(["not", "object"]),
                json.dumps({"match_id": 3, "scheduled_at": "bad"}),
                json.dumps(
                    {
                        "match_id": "1",
                        "scheduled_at": "2027-01-11T04:00:00",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    entries, note = check_event_window.load_forecast_entries(str(log))
    assert [mid for mid, _ in entries] == ["2", "1"]
    assert note == "forecast log: 3 malformed lines skipped"


def test_load_stamp_missing_invalid_and_unknown_outcome(tmp_path):
    # Missing/invalid stamp is None; unknown outcome is normalised to
    # None while started_at and pipeline_rc survive.
    assert check_event_window.load_stamp(str(tmp_path / "nope")) is None
    bad = tmp_path / "bad"
    bad.write_text("not json", encoding="utf-8")
    assert check_event_window.load_stamp(str(bad)) is None
    unknown = tmp_path / "unknown.json"
    unknown.write_text(
        json.dumps(
            {
                "started_at": "2027-01-11T03:00:00",
                "outcome": "weird",
                "pipeline_rc": 5,
            }
        ),
        encoding="utf-8",
    )
    loaded = check_event_window.load_stamp(str(unknown))
    assert loaded["started_at"] == _utc(2027, 1, 11, 3, 0)
    assert loaded["outcome"] is None
    assert loaded["pipeline_rc"] == "5"


# --- P42: decide() boundaries ------------------------------------------


def _shipped_config():
    """Load the shipped config for decide-boundary tests.

    Returns:
        The config dict from ``automation.json``.

    Raises:
        Propagates any loader error (a test bug if the file is bad).
    """
    return check_event_window.load_config(str(SHIPPED_CONFIG))


def _fixture(match_id, scheduled_at):
    """Build a minimal artifact fixture dict.

    Args:
        match_id: The fixture's match id string.
        scheduled_at: The fixture's scheduled_at wire string.

    Returns:
        A fixture dict.

    Raises:
        Nothing.
    """
    return {"match_id": match_id, "scheduled_at": scheduled_at}


def _stamp(outcome, started_at, rc=""):
    """Build a normalised stamp dict like ``load_stamp`` returns.

    Args:
        outcome: ``"success"`` or ``"failure"``.
        started_at: The aware-UTC start datetime.
        rc: The pipeline return code string (default empty).

    Returns:
        A stamp dict.

    Raises:
        Nothing.
    """
    return {
        "started_at": started_at,
        "outcome": outcome,
        "pipeline_rc": rc,
    }


def test_backoff_blocked_boundaries():
    # exit 5 backs off while age < 6 h (5h59m skips) and not at 6h00m.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 12, 0)
    artifact = _artifact()
    stamp = _stamp("failure", now - timedelta(hours=5, minutes=59), "5")
    run, reason, mode = check_event_window.decide(
        config, artifact, now, stamp=stamp
    )
    assert run is False
    assert mode == "backoff"
    assert "blocked by vlr.gg (exit 5)" in reason
    assert "h ago" in reason
    stamp = _stamp("failure", now - timedelta(hours=6), "5")
    _, _, mode = check_event_window.decide(
        config, artifact, now, stamp=stamp
    )
    assert mode != "backoff"


def test_backoff_failure_boundaries():
    # Any other failure backs off while age < 60 min (59 skips, 60 not).
    config = _shipped_config()
    now = _utc(2027, 1, 11, 12, 0)
    artifact = _artifact()
    stamp = _stamp("failure", now - timedelta(minutes=59), "1")
    run, reason, mode = check_event_window.decide(
        config, artifact, now, stamp=stamp
    )
    assert run is False
    assert mode == "backoff"
    assert reason == "backoff: last attempt failed 59 min ago"
    stamp = _stamp("failure", now - timedelta(minutes=60), "1")
    _, _, mode = check_event_window.decide(
        config, artifact, now, stamp=stamp
    )
    assert mode != "backoff"


def test_backoff_ignores_success_stamp():
    # A success stamp never triggers backoff.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 12, 0)
    artifact = _artifact()
    stamp = _stamp("success", now - timedelta(minutes=5))
    _, _, mode = check_event_window.decide(
        config, artifact, now, stamp=stamp
    )
    assert mode != "backoff"


def test_active_e1_lead_boundaries():
    # E1 lead bound is exclusive: now+2h does not qualify, now+1h59m does.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 3, 30)
    excl = _artifact(
        fixtures=[_fixture("m1", "2027-01-11T05:30:00")]
    )
    run, _, mode = check_event_window.decide(config, excl, now)
    assert mode != "active"
    incl = _artifact(
        fixtures=[_fixture("m1", "2027-01-11T05:29:00")]
    )
    run, _, mode = check_event_window.decide(config, incl, now)
    assert run is True
    assert mode == "active"


def test_active_e1_tail_boundaries():
    # E1 tail bound is inclusive at now-8h and excludes now-8h01m.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 12, 0)
    incl = _artifact(
        fixtures=[_fixture("m1", "2027-01-11T04:00:00")]
    )
    run, _, mode = check_event_window.decide(config, incl, now)
    assert run is True
    assert mode == "active"
    excl = _artifact(
        fixtures=[_fixture("m1", "2027-01-11T03:59:00")]
    )
    _, _, mode = check_event_window.decide(config, excl, now)
    assert mode != "active"


def test_active_e1_excluded_when_result_present():
    # A match id present in results is never active via E1.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 3, 30)
    artifact = _artifact(
        fixtures=[_fixture("m1", "2027-01-11T04:00:00")]
    )
    artifact["results"] = [{"match_id": "m1"}]
    _, _, mode = check_event_window.decide(config, artifact, now)
    assert mode != "active"


def test_active_e2_forecast_log_and_result_exclusion():
    # E2 marks a past forecast-logged match active until its result
    # lands; a future scheduled_at does not qualify.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 12, 0)
    artifact = _artifact()
    past = [("m2", _utc(2027, 1, 11, 11, 0))]
    run, _, mode = check_event_window.decide(
        config, artifact, now, forecast_entries=past
    )
    assert run is True
    assert mode == "active"
    artifact["results"] = [{"match_id": "m2"}]
    _, _, mode = check_event_window.decide(
        config, artifact, now, forecast_entries=past
    )
    assert mode != "active"
    future = [("m2", _utc(2027, 1, 11, 13, 0))]
    _, _, mode = check_event_window.decide(
        config, _artifact(), now, forecast_entries=future
    )
    assert mode != "active"


def test_tbd_horizon_boundaries():
    # TBD window is (now, now+12h]: now excluded, +12h included,
    # +12h01m excluded (falls back to active mode).
    config = _shipped_config()
    now = _utc(2027, 1, 11, 3, 30)
    artifact = _artifact(
        fixtures=[_fixture("m1", "2027-01-11T04:30:00")]
    )
    cases = [
        (_utc(2027, 1, 11, 3, 30), "active"),
        (_utc(2027, 1, 11, 15, 30), "tbd"),
        (_utc(2027, 1, 11, 15, 31), "active"),
    ]
    for scheduled, expected in cases:
        _, _, mode = check_event_window.decide(
            config,
            artifact,
            now,
            tbd_fixtures=[("t1", scheduled)],
        )
        assert mode == expected


def test_tbd_inactive_event_falls_through_to_lead():
    # A near TBD entry with no active event does not enter TBD mode; the
    # legacy lead window still applies.
    config = _shipped_config()
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(
        fixtures=[_fixture("m1", "2026-09-13T13:00:00")]
    )
    run, reason, mode = check_event_window.decide(
        config,
        artifact,
        now,
        tbd_fixtures=[("t1", _utc(2026, 9, 13, 11, 0))],
    )
    assert run is True
    assert reason == "fixture in window"
    assert mode == "lead"


@pytest.mark.parametrize("gap_minutes,expected", [
    (44, False),
    (45, True),
])
def test_active_gap_boundaries(gap_minutes, expected):
    # Active mode runs at >= 45 min since last_success.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 12, 0)
    generated = (now - timedelta(minutes=gap_minutes)).replace(
        tzinfo=None
    ).isoformat(timespec="seconds")
    artifact = _artifact(
        generated_at=generated,
        fixtures=[_fixture("m1", "2027-01-11T13:00:00")],
    )
    run, reason, mode = check_event_window.decide(
        config, artifact, now
    )
    assert run is expected
    assert mode == "active"
    if not expected:
        assert "active cadence: refreshed 44 min ago" in reason


@pytest.mark.parametrize("gap_minutes,expected", [
    (19, False),
    (20, True),
])
def test_tbd_gap_boundaries(gap_minutes, expected):
    # TBD mode runs at >= 20 min since last_success.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 12, 0)
    generated = (now - timedelta(minutes=gap_minutes)).replace(
        tzinfo=None
    ).isoformat(timespec="seconds")
    artifact = _artifact(
        generated_at=generated,
        fixtures=[_fixture("m1", "2027-01-11T13:00:00")],
    )
    run, reason, mode = check_event_window.decide(
        config,
        artifact,
        now,
        tbd_fixtures=[("t1", _utc(2027, 1, 11, 14, 0))],
    )
    assert run is expected
    assert mode == "tbd"
    if not expected:
        assert "tbd cadence: refreshed 19 min ago" in reason


def test_success_stamp_sets_last_success_failure_does_not():
    # A success stamp newer than generated_at sets last_success; a
    # failure stamp does not (with backoff disabled to isolate it).
    config = _shipped_config()
    now = _utc(2027, 1, 11, 12, 0)
    artifact = _artifact(
        generated_at="2027-01-11T10:00:00",
        fixtures=[_fixture("m1", "2027-01-11T13:00:00")],
    )
    success = _stamp("success", now - timedelta(minutes=10))
    run, _, mode = check_event_window.decide(
        config, artifact, now, stamp=success
    )
    assert run is False
    assert mode == "active"
    config["failure_backoff_minutes"] = 0
    failure = _stamp("failure", now - timedelta(minutes=10), "1")
    run, _, mode = check_event_window.decide(
        config, artifact, now, stamp=failure
    )
    assert run is True
    assert mode == "active"


def test_active_decision_final_no_lead_fallthrough():
    # Inside the active gap, a lead-window fixture must not cause a run.
    config = _shipped_config()
    now = _utc(2026, 9, 13, 6, 10)
    artifact = _artifact(
        generated_at="2026-09-13T05:30:00",
        fixtures=[
            _fixture("active", "2026-09-13T07:00:00"),
            _fixture("lead", "2026-09-13T13:00:00"),
        ],
    )
    run, reason, mode = check_event_window.decide(config, artifact, now)
    assert run is False
    assert mode == "active"
    assert "active cadence: refreshed 40 min ago" in reason


def test_success_stamp_skips_lead_window():
    # A success stamp >= S makes the lead window report already refreshed.
    config = _shipped_config()
    now = _utc(2026, 9, 13, 6, 0)
    artifact = _artifact(
        generated_at="2026-09-13T05:00:00",
        fixtures=[_fixture("m1", "2026-09-13T13:00:00")],
    )
    stamp = _stamp("success", _utc(2026, 9, 13, 6, 5))
    run, reason, mode = check_event_window.decide(
        config, artifact, now, stamp=stamp
    )
    assert run is False
    assert reason == "already refreshed this window"
    assert mode == "lead"


def test_unparseable_generated_at_with_no_stamp_active_runs():
    # An unparseable generated_at with no stamp leaves last_success None,
    # so an active event runs.
    config = _shipped_config()
    now = _utc(2027, 1, 11, 3, 30)
    artifact = _artifact(
        generated_at="not-a-time",
        fixtures=[_fixture("m1", "2027-01-11T04:00:00")],
    )
    run, _, mode = check_event_window.decide(config, artifact, now)
    assert run is True
    assert mode == "active"


# --- P42: main new args, mode= and notes -------------------------------


def test_main_writes_mode_and_notes(tmp_path, capsys):
    # main accepts --tbd-fixtures/--forecast-log/--stamp, writes mode=
    # to GitHub output, and appends loader notes to the reason.
    artifact = _artifact(
        generated_at="2027-01-11T02:00:00",
        fixtures=[_fixture("m1", "2027-01-11T04:30:00")],
    )
    artifact_path = _write_artifact(tmp_path, artifact)
    config = _write_config(tmp_path, _config())
    sidecar = tmp_path / "tbd.json"
    sidecar.write_text("{not json", encoding="utf-8")
    log = tmp_path / "forecast.jsonl"
    log.write_text("{not json\n", encoding="utf-8")
    out_path = tmp_path / "ghout.txt"
    summary = tmp_path / "summary.txt"
    code, out, err = _run_main(
        capsys,
        [
            "--config",
            str(config),
            "--artifact",
            str(artifact_path),
            "--now",
            "2027-01-11T03:30:00Z",
            "--tbd-fixtures",
            str(sidecar),
            "--forecast-log",
            str(log),
            "--summary",
            str(summary),
            "--github-output",
            str(out_path),
        ],
    )
    assert code == 0
    assert err == ""
    assert "[active]" in out
    assert "(tbd sidecar ignored: not valid JSON)" in out
    assert "(forecast log: 1 malformed lines skipped)" in out
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert [line.split("=", 1)[0] for line in lines] == [
        "run",
        "reason",
        "mode",
    ]
    assert lines[0] == "run=true"
    assert lines[2] == "mode=active"
    assert "[active]" in summary.read_text(encoding="utf-8")


def test_main_reads_stamp_and_can_skip_active(tmp_path, capsys):
    # --stamp pointing at a success stamp inside the active gap skips.
    artifact = _artifact(
        generated_at="2027-01-11T01:00:00",
        fixtures=[_fixture("m1", "2027-01-11T04:00:00")],
    )
    artifact_path = _write_artifact(tmp_path, artifact)
    config = _write_config(tmp_path, _config())
    stamp_path = tmp_path / "stamp.json"
    stamp_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "started_at": "2027-01-11T03:15:00",
                "outcome": "success",
                "pipeline_rc": "",
            }
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "ghout.txt"
    code, out, _ = _run_main(
        capsys,
        [
            "--config",
            str(config),
            "--artifact",
            str(artifact_path),
            "--now",
            "2027-01-11T03:30:00Z",
            "--tbd-fixtures",
            str(tmp_path / "missing-tbd.json"),
            "--forecast-log",
            str(tmp_path / "missing-log.jsonl"),
            "--stamp",
            str(stamp_path),
            "--github-output",
            str(out_path),
        ],
    )
    assert code == 0
    assert "skip" in out
    assert "active cadence: refreshed 15 min ago" in out
    assert "mode=active" in out_path.read_text(encoding="utf-8")
