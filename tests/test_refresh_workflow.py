"""Text-level structural tests for ``.github/workflows/refresh.yml`` (P23).

The workflow is YAML but PyYAML is not a dependency (and the repo does not
ship it), so these tests read the file as text and assert the structural
properties the plan's checklist pins: triggers, permissions, step order,
the injection guard, and the .gitignore negation that makes the commit step
work. No live GitHub run is performed.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "refresh.yml"


def _load():
    """Read the refresh workflow file and return its text.

    Returns:
        The workflow file's full text as a string.

    Raises:
        FileNotFoundError: If the workflow file does not exist.
    """
    return WORKFLOW.read_text(encoding="utf-8")


def _run_blocks(text):
    """Yield the content of each ``run:`` block, in file order.

    A ``run: |`` block is the line itself plus every following line that
    is indented more deeply than the ``run:`` line. Blank lines inside the
    block are kept. This is used to assert the Actions injection guard
    (script text must not embed ``${{ }}`` step/input interpolations).

    Args:
        text: The workflow file text.

    Returns:
        A list of run-block body strings (the indented content following
        each ``run:`` line, joined with newlines).
    """
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith("run:"):
            indent = len(line) - len(stripped)
            content = []
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.strip() == "":
                    content.append(nxt)
                    i += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip())
                if nxt_indent <= indent:
                    break
                content.append(nxt)
                i += 1
            blocks.append("\n".join(content))
        else:
            i += 1
    return blocks


def _step_blocks(text):
    """Yield each step's text block, in file order.

    A step block starts at a ``- name:`` list item and runs to the next
    ``- name:`` item (or the end of the file). This is used to associate
    a step's ``run:`` script with the ``env:`` keys declared on the same
    step (finding 1's GH_TOKEN guard).

    Args:
        text: The workflow file text.

    Returns:
        A list of step-block strings, one per ``- name:`` step.
    """
    lines = text.splitlines()
    starts = [
        i
        for i, line in enumerate(lines)
        if line.lstrip().startswith("- name:")
    ]
    blocks = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(lines)
        blocks.append("\n".join(lines[start:end]))
    return blocks


def _step_block_by_id(text, step_id):
    """Return the workflow step block (``- name:`` to the next) for an id.

    Args:
        text: The workflow file text.
        step_id: The step's ``id:`` value to locate.

    Returns:
        The step-block string for that id.

    Raises:
        StopIteration: If no step carries that id (surfaced by callers
            as a failed assertion rather than a custom error).
    """
    return next(b for b in _step_blocks(text) if f"id: {step_id}" in b)


def test_workflow_file_exists():
    # The scheduled refresh workflow is checked in.
    assert WORKFLOW.is_file()


def test_triggers():
    # One weekly cron, one six-hourly cron, one daily cron, and a
    # workflow_dispatch with baseline_reset and retrain bools.
    text = _load()
    assert "schedule:" in text
    cron_lines = [line for line in text.splitlines() if "cron:" in line]
    assert len(cron_lines) == 3
    assert "workflow_dispatch:" in text
    assert "baseline_reset" in text
    assert "retrain" in text
    assert "type: boolean" in text


def test_both_cron_strings_present():
    # The weekly cron, the 30-minute event-window cadence and the daily
    # cron are all there; the old six-hourly cron is gone.
    text = _load()
    assert 'cron: "0 6 * * 1"' in text
    assert 'cron: "13,43 * * * *"' in text
    assert 'cron: "41 7 * * *"' in text
    assert "17 */6" not in text


def test_retrain_dispatch_input_is_boolean():
    # The retrain dispatch input exists, defaults to false and is a
    # boolean.
    text = _load()
    lines = text.splitlines()
    idx = next(i for i, line in enumerate(lines) if line.strip() == "retrain:")
    following = "\n".join(lines[idx:idx + 5])
    assert "type: boolean" in following
    assert "default: false" in following


def test_force_promote_dispatch_input_is_boolean():
    # The force_promote dispatch input exists, defaults to false and is
    # a boolean.
    text = _load()
    lines = text.splitlines()
    idx = next(
        i for i, line in enumerate(lines) if line.strip() == "force_promote:"
    )
    following = "\n".join(lines[idx:idx + 5])
    assert "type: boolean" in following
    assert "default: false" in following


def test_cadence_gaps_tie_to_30_minute_ticks():
    # The 30-minute tick gives every tick in TBD mode and every other
    # tick in active mode: tbd gap < 30 <= active gap < 60.
    config = json.loads(
        (REPO_ROOT / "automation.json").read_text(encoding="utf-8")
    )
    event_window = config["event_window"]
    assert (
        event_window["tbd_min_gap_minutes"]
        < 30
        <= event_window["active_min_gap_minutes"]
        < 60
    )


def test_permissions_are_exactly_contents_issues_and_actions():
    # D11: contents: write (commit), issues: write (gh notify) and
    # actions: read (the gate job's in-progress check).
    text = _load()
    lines = text.splitlines()
    block = []
    in_block = False
    for line in lines:
        if line.rstrip() == "permissions:":
            in_block = True
            continue
        if in_block:
            if line.strip() == "":
                continue
            if not line.startswith(" "):
                break
            block.append(line.strip())
    assert block == ["contents: write", "issues: write", "actions: read"]


def test_fetch_depth_is_two():
    # D12 needs HEAD~1 to `git show` the previous committed artifact.
    assert "fetch-depth: 2" in _load()


def test_step_id_order():
    # The gate steps appear in D-order (item 6).
    ids = [
        "attempt",
        "previous",
        "pipeline",
        "cache-save",
        "tracked-guard",
        "delta",
        "build-gate",
        "artifact-noop",
        "commit",
        "refresh-stamp",
        "refresh-stamp-save",
        "deploy-hook",
        "notify-alert",
        "notify-rejected",
        "close-recovered",
        "notify-failure",
    ]
    lines = _load().splitlines()
    positions = {}
    for i, line in enumerate(lines):
        stripped = line.strip()
        for step_id in ids:
            if stripped == f"id: {step_id}":
                positions[step_id] = i
    assert set(positions) == set(ids)
    ordered = [positions[step_id] for step_id in ids]
    assert ordered == sorted(ordered)


def test_pipeline_step_invokes_refresh_chain():
    # The pipeline step must run the P22 refresh sequencer.
    assert "scripts/pipeline.sh refresh" in _load()


def test_rc_labels_name_resolver_and_reparse_sources():
    # M43d1: exit 2 can now be an invalid overrides or empty cache, and
    # exit 3 an unresolved team identity. Assert on the exact `case`
    # arms so a revert of either label fails, not on whole-file
    # substrings ("identities" also appears in the header comment).
    lines = _load().splitlines()
    rc2 = next(
        line for line in lines if line.strip().startswith("2) rc_label=")
    )
    rc3 = next(
        line for line in lines if line.strip().startswith("3) rc_label=")
    )
    assert "overrides" in rc2
    assert "empty cache" in rc2
    assert "invalid event registry/policy" in rc2
    assert "identities" in rc3


def test_job_gated_on_master_ref():
    # Finding 3: a workflow_dispatch on a feature branch must not
    # fast-forward master to that branch; gate the whole job on master.
    assert "github.ref == 'refs/heads/master'" in _load()


def test_pipeline_has_step_level_timeout():
    # Finding 5: a step-level timeout fails (so notify-failure runs),
    # unlike the job-level timeout which cancels and skips notify-failure.
    assert "timeout-minutes: 240" in _load()


def test_guard_allows_site_paths_and_world_files():
    # P38 D9: the tracked-guard allows the site predictions/log,
    # tracked_events.json and the eight world files only.
    text = _load()
    block = _step_block_by_id(text, "tracked-guard")
    assert "grep -vxF" in block
    assert '-e "$allowed"' in block
    assert '-e "$allowed_log"' in block
    assert '-e "tracked_events.json"' in block
    assert 'allowed="data/${SITE_VERSION}/predictions.json"' in block
    assert (
        'allowed_log="data/${SITE_VERSION}/forecast_log.jsonl"'
        in block
    )
    assert (
        'allowed_branding="data/${SITE_VERSION}/team_branding.json"'
        in block
    )
    assert '-e "$allowed_branding"' in block
    assert "grep -vE '^web/public/logos/[0-9]+\\.png$'" in block


def test_commit_step_adds_log_conditionally():
    # P38 D1: commit stages the site directory's predictions.json
    # always, forecast_log.jsonl and tracked_events.json only when the
    # file exists, keeping the cached-diff skip logic.
    text = _load()
    block = _step_block_by_id(text, "commit")
    assert 'git add "data/${SITE_VERSION}/predictions.json"' in block
    assert (
        'if [[ -f "data/${SITE_VERSION}/forecast_log.jsonl" ]]; then'
        in block
    )
    assert 'git add "data/${SITE_VERSION}/forecast_log.jsonl"' in block
    assert (
        'if [[ -f "data/${SITE_VERSION}/team_branding.json" ]]; then'
        in block
    )
    assert 'git add "data/${SITE_VERSION}/team_branding.json"' in block
    assert "if [[ -d web/public/logos ]]; then" in block
    assert "for f in web/public/logos/*.png; do" in block
    assert 'name="$(basename "$f")' in block
    assert (
        'if [[ -f "$f" && "$name" =~ ^[0-9]+\\.png$ ]]; then'
        in block
    )
    assert 'git add -- "$f"' in block
    assert "git add web/public/logos" not in block
    assert "if [[ -f tracked_events.json ]]; then" in block
    assert "git add tracked_events.json" in block
    assert "git diff --cached --quiet" in block


def test_gate_maps_daily_cron_to_daily_retrain():
    # The gate decide step maps the daily cron (and a retrain or
    # force_promote dispatch) to the daily-retrain trigger, which always
    # runs.
    text = _load()
    block = _step_block_by_id(text, "decide")
    assert 'trigger="daily-retrain"' in block
    assert '41 7 * * *' in block
    assert "RETRAIN_INPUT" in block
    assert "FORCE_PROMOTE_INPUT" in block


def test_pipeline_step_selects_daily_via_env():
    # The pipeline step picks the daily chain only for the daily-retrain
    # trigger, reading the trigger and force flag from env (never inline
    # ${{ }}).
    text = _load()
    block = _step_block_by_id(text, "pipeline")
    assert 'if [[ "$TRIGGER" == "daily-retrain" ]]; then' in block
    assert "scripts/pipeline.sh daily --all-region" in block
    assert "scripts/pipeline.sh refresh --all-region" in block
    assert '--site-version "$SITE_VERSION"' in block
    assert "TRIGGER: ${{ needs.gate.outputs.trigger }}" in block
    assert (
        "FORCE_PROMOTE: ${{ github.event_name == 'workflow_dispatch' "
        "&& inputs.force_promote }}" in block
    )
    assert '[[ "$FORCE_PROMOTE" == "true" ]]' in block
    assert "--force-promote" in block


def test_guard_allowlist_adds_world_files():
    # The tracked-guard allowlist always includes the 9 world files
    # (including the M52 replicate file); v1 model files are no longer
    # allowed.
    text = _load()
    block = _step_block_by_id(text, "tracked-guard")
    for name in (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
        "model_form_bootstrap_replicates.json",
        "conditional_logit_ban_model.json",
        "conditional_logit_pick_model.json",
        "model_provenance.json",
        "training_set.json",
        "promotion_rejected.json",
    ):
        assert f'"data/${{DATASET_VERSION}}/{name}"' in block
    assert "ordinal_bootstrap_replicates.json" not in block
    assert 'if [[ "$TRIGGER" == "daily-retrain" ]]; then' not in block


def test_commit_step_stages_world_files_and_message():
    # commit adds the 8 world files unconditionally (including the M52
    # replicate file), stages a deletion of promotion_rejected.json,
    # reads generated_at from the site artifact and branches the message
    # (retrain: / retrain-rejected: / refresh:).
    text = _load()
    block = _step_block_by_id(text, "commit")
    for name in (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
        "model_form_bootstrap_replicates.json",
        "conditional_logit_ban_model.json",
        "conditional_logit_pick_model.json",
        "model_provenance.json",
        "training_set.json",
    ):
        assert f'"data/${{DATASET_VERSION}}/{name}"' in block
    assert "ordinal_bootstrap_replicates.json" not in block
    assert 'if [[ "$TRIGGER" == "daily-retrain" ]]; then' not in block
    assert (
        'rejected_path="data/${DATASET_VERSION}/promotion_rejected.json"'
        in block
    )
    assert 'git add -A -- "$rejected_path"' in block
    assert 'data/${SITE_VERSION}/predictions.json' in block
    assert "retrain: models" in block
    assert "retrain-rejected: predictions" in block
    assert "refresh: predictions" in block
    assert "rejected=true" in block
    assert "git pull --rebase origin master" in block
    assert "git push origin HEAD:master" in block


def test_notify_rejected_step_exists():
    # The notify-rejected step runs on a green run only when the commit
    # staged an added/modified rejection record.
    text = _load()
    block = _step_block_by_id(text, "notify-rejected")
    assert "if: success() && steps.commit.outputs.rejected == 'true'" in block
    assert "promotion-rejected" in block
    assert "force_promote=true" in block


def test_notify_failure_has_exit_4_label():
    # notify-failure labels exit 4 as a convergence-only rejection.
    text = _load()
    block = _step_block_by_id(text, "notify-failure")
    assert (
        '4) rc_label="promotion gate rejected on convergence '
        '(previous models kept)" ;;' in block
    )


def test_notify_failure_has_exit_5_blocked_do_not_retry_label():
    # scrape exit 5 (vlr.gg blocked or rate-limited the scrape) must
    # fail the job and notify with an explicit do-not-retry label; the
    # pipeline step propagates the nonzero code and never retries it.
    text = _load()
    block = _step_block_by_id(text, "notify-failure")
    assert "5) rc_label=\"vlr.gg blocked or rate-limited the scrape" in block
    assert "do not retry" in block
    assert "echo \"$rc_line\"" in block


def test_build_gate_is_hard_and_uses_build_live():
    # D4/P24: the build gate is now unconditional and runs the same
    # `build:live` command Vercel runs — no skip branch, no warning.
    lines = _load().splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == "id: build-gate":
            start = i
            break
    assert start is not None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].lstrip().startswith("- name:"):
            end = j
            break
    block = "\n".join(lines[start:end])
    assert "npm ci" in block
    assert "npm run build:live" in block
    assert "SKIPPED" not in block
    assert "::warning::" not in block
    assert "grep -q" not in block


def test_conditional_steps_have_expected_if():
    # notify-failure fires on failure; cache-save always runs (when the
    # scrape cache file exists) so a partial scrape is still saved.
    text = _load()
    assert "if: failure()" in text
    assert "always()" in text


def test_no_input_or_reason_interpolation_into_run_blocks():
    # The Actions injection guard: script text must not embed ${{ }}
    # interpolations for dispatch inputs or the free-text delta reason.
    text = _load()
    for block in _run_blocks(text):
        assert "${{ github.event.inputs" not in block
        assert "${{ steps.delta.outputs.reason" not in block


def test_no_secret_interpolation_into_run_blocks():
    # The Vercel deploy-hook URL reaches the script only through env:, so
    # a secret can never be interpolated directly into a `run:` block.
    text = _load()
    assert "VERCEL_DEPLOY_HOOK_URL:" in text
    for block in _run_blocks(text):
        assert "${{ secrets." not in block


def test_concurrency_and_timeout_present():
    # One run at a time (no cancellation) and under GitHub's 6 h limit.
    text = _load()
    assert "concurrency:" in text
    assert "timeout-minutes: 300" in text


def test_gate_job_precedes_refresh():
    # The gate job is defined before the refresh job (D2).
    lines = _load().splitlines()
    gate_idx = next(i for i, l in enumerate(lines) if l.strip() == "gate:")
    refresh_idx = next(
        i for i, l in enumerate(lines) if l.strip() == "refresh:"
    )
    assert gate_idx < refresh_idx


def test_refresh_job_gated_on_gate_output():
    # refresh runs only when the gate job outputs run=true (D2).
    text = _load()
    assert "needs: gate" in text
    assert "needs.gate.outputs.run == 'true'" in text


def test_master_ref_if_is_on_gate_job():
    # The master-branch gate sits on the gate job, not refresh (D2).
    lines = _load().splitlines()
    gate_idx = next(i for i, l in enumerate(lines) if l.strip() == "gate:")
    refresh_idx = next(
        i for i, l in enumerate(lines) if l.strip() == "refresh:"
    )
    gate_block = "\n".join(lines[gate_idx:refresh_idx])
    refresh_block = "\n".join(lines[refresh_idx:])
    assert "github.ref == 'refs/heads/master'" in gate_block
    assert "github.ref == 'refs/heads/master'" not in refresh_block


def test_concurrency_is_inside_refresh_job():
    # concurrency sits on the refresh job so no-op gate runs never queue
    # behind a long refresh (D2). The P37 world-retrain job is gone.
    text = _load()
    assert text.count("concurrency:") == 1
    lines = text.splitlines()
    refresh_idx = next(
        i for i, line in enumerate(lines) if line.strip() == "refresh:"
    )
    concurrency_idx = next(
        i for i, line in enumerate(lines) if line.strip() == "concurrency:"
    )
    assert refresh_idx < concurrency_idx
    assert "cancel-in-progress: false" in text
    assert "group: refresh-predictions" in text
    assert "group: refresh-world" not in text


def test_close_recovered_has_expected_conditions():
    # P25 D5: close-recovered runs only on success and never fails the
    # job (continue-on-error).
    lines = _load().splitlines()
    start = next(
        i for i, l in enumerate(lines) if l.strip() == "id: close-recovered"
    )
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].lstrip().startswith("- name:"):
            end = j
            break
    block = "\n".join(lines[start:end])
    assert "if: success()" in block
    assert "continue-on-error: true" in block


def test_no_event_schedule_interpolation_into_run_blocks():
    # github.event.schedule and needs.gate.outputs reach the script only
    # through env:, never as ${{ }} inside a run: block (D2).
    text = _load()
    for block in _run_blocks(text):
        assert "${{ github.event.schedule" not in block
        assert "${{ needs.gate.outputs" not in block


def test_every_gh_step_declares_gh_token():
    # Finding 1: the gh CLI refuses to run without GH_TOKEN (or
    # GITHUB_TOKEN) in the environment, so every step whose run: block
    # invokes gh must declare GH_TOKEN in its env:. Deleting GH_TOKEN
    # from any gh step must fail this test.
    text = _load()
    gh_steps = 0
    for block in _step_blocks(text):
        run_blocks = _run_blocks(block)
        invokes_gh = any("gh " in rb for rb in run_blocks)
        if invokes_gh:
            gh_steps += 1
            assert "GH_TOKEN:" in block
    # The gate decide step plus the refresh notify/close/drift steps.
    assert gh_steps == 6


def test_no_python311_only_datetime_utc_imports():
    # The refresh workflow and ci.yml both pin Python 3.10, and
    # `datetime.UTC` is 3.11+. Any `from datetime import UTC` or
    # `datetime.UTC` use on the run path would ImportError on 3.10
    # (finding 1). Guard every module against reintroducing it.
    dirs = [
        "drivers",
        "scraper",
        "utils",
        "presentation",
        "features",
        "models",
        "evaluation",
    ]
    offenders = []
    for dirname in dirs:
        base = REPO_ROOT / dirname
        if not base.is_dir():
            continue
        for py in sorted(base.rglob("*.py")):
            text = py.read_text(encoding="utf-8")
            if "from datetime import UTC" in text or "datetime.UTC" in text:
                offenders.append(str(py.relative_to(REPO_ROOT)))
    assert offenders == []


def test_git_check_ignore_behaviour():
    # A3: predictions.json must be addable (not ignored) while the other
    # data artifacts stay ignored. Skips outside a git work tree.
    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if inside.returncode != 0:
        pytest.skip("not inside a git work tree")
    not_ignored = subprocess.run(
        ["git", "check-ignore", "data/v1/predictions.json"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert not_ignored.returncode == 1
    forecast_log_not_ignored = subprocess.run(
        ["git", "check-ignore", "data/v1/forecast_log.jsonl"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert forecast_log_not_ignored.returncode == 1
    branding_not_ignored = subprocess.run(
        ["git", "check-ignore", "data/v1/team_branding.json"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert branding_not_ignored.returncode == 1
    logo_not_ignored = subprocess.run(
        ["git", "check-ignore", "web/public/logos/2593.png"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert logo_not_ignored.returncode == 1
    ignored_fixtures = subprocess.run(
        ["git", "check-ignore", "data/v1/upcoming_fixtures.json"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert ignored_fixtures.returncode == 0
    ignored_parquet = subprocess.run(
        ["git", "check-ignore", "data/v1/matches.parquet"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert ignored_parquet.returncode == 0
    tbd_not_ignored = subprocess.run(
        ["git", "check-ignore", "data/v1/tbd_fixtures.json"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert tbd_not_ignored.returncode == 1
    stamp_ignored = subprocess.run(
        ["git", "check-ignore", ".refresh-stamp/last_attempt.json"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert stamp_ignored.returncode == 0


def test_results_archive_not_gitignored():
    # P32: the committed results archive must be trackable (the negation
    # next to forecast_log.jsonl), while sibling world tables stay ignored.
    archive = subprocess.run(
        ["git", "check-ignore", "data/v1/results_archive.json"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert archive.returncode == 1


# --------------------------------------------------------------------------
# live all-region refresh job (P38)
# --------------------------------------------------------------------------


def _job_block(text, job_name):
    """Return one top-level job's YAML text block.

    Args:
        text: The workflow file text.
        job_name: The job key under ``jobs:``.

    Returns:
        The job's lines joined with newlines, ending before the next
        two-space-indented job key or the end of the file.

    Raises:
        StopIteration: If the job does not exist.
    """
    lines = text.splitlines()
    start = next(
        i for i, line in enumerate(lines)
        if line == f"  {job_name}:"
    )
    end = len(lines)
    for j in range(start + 1, len(lines)):
        line = lines[j]
        if line.startswith("  ") and not line.startswith("    ") \
                and line.strip().endswith(":"):
            end = j
            break
    return "\n".join(lines[start:end])


def test_refresh_job_is_world_live_job():
    # The refresh job's env names world as dataset and v1 as site and
    # pins PRE_DEBUT_SPLIT at 1 (M55c live: split rebuilt rosters and
    # give them the player-based cold-start prior); no line sets it to
    # 0. The gate checks the site artifact; world_force_promote and
    # the world-retrain job are gone.
    text = _load()
    assert "DATASET_VERSION: world" in text
    assert "SITE_VERSION: v1" in text
    assert 'PRE_DEBUT_SPLIT: "1"' in text
    assert 'PRE_DEBUT_SPLIT: "0"' not in text
    decide = _step_block_by_id(text, "decide")
    assert (
        '--artifact "data/${SITE_VERSION}/predictions.json"' in decide
    )
    assert "world_force_promote" not in text
    assert "WORLD_FORCE_PROMOTE" not in text
    assert "\n  world-retrain:" not in text
    gate = _job_block(text, "gate")
    assert "WORLD_FORCE_PROMOTE_INPUT" not in gate
    assert "FORCE_PROMOTE_INPUT" in gate


def test_refresh_cache_and_fingerprint():
    # The refresh job restores the world cache, seeds from v1 on a true
    # miss, fingerprints before and after the pipeline, and saves only
    # when the cache sha256 changed.
    text = _load()
    refresh = _job_block(text, "refresh")
    assert "path: cache/vlr_cache_world.sqlite3" in refresh
    assert "key: vlr-world-cache-${{ github.run_id }}" in refresh
    assert "restore-keys: vlr-world-cache-" in refresh
    assert "actions/cache/restore@v5" in refresh
    assert "key: vlr-cache-seed-${{ github.run_id }}" in refresh
    assert "restore-keys: vlr-cache-" in refresh
    assert (
        "cp -- cache/vlr_cache.sqlite3 cache/vlr_cache_world.sqlite3"
        in refresh
    )
    assert "rm -f -- cache/vlr_cache.sqlite3" in refresh
    before = _step_block_by_id(text, "world-cache-before")
    after = _step_block_by_id(text, "world-cache-after")
    assert "sha256sum" in before and "sha=" in before
    assert "id: world-cache-after" in after
    assert "if: always()" in after
    save = _step_block_by_id(text, "cache-save")
    assert "if: always()" in save
    assert "hashFiles('cache/vlr_cache_world.sqlite3')" in save
    assert (
        "steps.world-cache-after.outputs.sha != "
        "steps.world-cache-before.outputs.sha"
    ) in save
    assert "path: cache/vlr_cache_world.sqlite3" in save


def test_world_seed_is_gated_on_true_cache_miss():
    # actions/cache cache-hit is true only for an exact key match; with
    # per-run_id keys it is never true, so both seed steps must check
    # cache-matched-key for a true miss (retargeted to the refresh job).
    text = _load()
    block = _job_block(text, "refresh")
    assert "outputs.cache-hit" not in block
    assert (
        block.count(
            "if: steps.world-cache-restore.outputs."
            "cache-matched-key == ''"
        )
        == 2
    )


def test_refresh_pipeline_invocation():
    # The daily-retrain trigger runs daily --all-region with version and
    # site-version (plus --force-promote); other triggers run refresh
    # --all-region with the same version flags.
    text = _load()
    block = _step_block_by_id(text, "pipeline")
    assert (
        'scripts/pipeline.sh daily --all-region --version '
        '"$DATASET_VERSION" --site-version "$SITE_VERSION"'
        in block
    )
    assert (
        'scripts/pipeline.sh refresh --all-region --version '
        '"$DATASET_VERSION" --site-version "$SITE_VERSION"'
        in block
    )
    assert "FORCE_PROMOTE" in block
    assert "--force-promote" in block
    assert "world_force_promote" not in block


def test_refresh_delta_uses_site_and_provenance_versions():
    # The delta gate compares the site artifact and reads world provenance
    # with the common-event comparison and site registry selection.
    text = _load()
    block = _step_block_by_id(text, "delta")
    assert '--version "$SITE_VERSION"' in block
    assert '--provenance-version "$DATASET_VERSION"' in block
    assert "--tracked-events tracked_events.json" in block
    assert "--registry-version site" in block
    assert '--previous "$RUNNER_TEMP/previous.json"' in block


def test_previous_artifact_is_site_predictions():
    # The previous committed artifact captured before the pipeline is the
    # site predictions.json, not data/world/predictions.json.
    text = _load()
    block = _step_block_by_id(text, "previous")
    assert (
        'git show "HEAD:data/${SITE_VERSION}/predictions.json"'
        in block
    )
    assert "DATASET_VERSION}/predictions.json" not in block


def test_notify_drift_and_issue_labels():
    # A nonzero drift_count opens or comments on a map-pool-drift issue;
    # close-recovered never auto-closes map-pool-drift.
    text = _load()
    block = _step_block_by_id(text, "notify-drift")
    assert (
        "success() && steps.pipeline.outputs.drift_count != '' && "
        "steps.pipeline.outputs.drift_count != '0'" in block
    )
    assert "map-pool-drift" in block
    assert "completed match(es) after ${ignore_through} used a map pool " \
        "that differs from config.json's era; add or adjust the era in " \
        "config.json" in block
    assert "GH_TOKEN:" in block
    close = _step_block_by_id(text, "close-recovered")
    assert "for label in refresh-failure refresh-alert; do" in close
    assert "map-pool-drift" not in close
    failure = _step_block_by_id(text, "notify-failure")
    assert "3) rc_label=" in failure
    assert "unresolved team identities" in failure
    assert "4) rc_label=" in failure
    assert "promotion gate rejected on convergence" in failure


def test_notify_rejected_uses_world_path():
    # The rejected notification reads the world rejection record and
    # points at force_promote.
    text = _load()
    block = _step_block_by_id(text, "notify-rejected")
    assert "data/${DATASET_VERSION}/promotion_rejected.json" in block
    assert "promotion-rejected" in block
    assert "force_promote=true" in block


def test_model_form_sidecar_not_gitignored():
    # P37 D9: data/*/model_form.json is committed with the model JSONs,
    # so the negation makes it addable.
    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if inside.returncode != 0:
        pytest.skip("not inside a git work tree")
    result = subprocess.run(
        ["git", "check-ignore", "-q", "data/world/model_form.json"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1


# --------------------------------------------------------------------------
# P42 event refresh cadence
# --------------------------------------------------------------------------


def test_cadence_dispatch_input_is_boolean():
    # The cadence dispatch input exists, defaults to false and is a
    # boolean.
    text = _load()
    lines = text.splitlines()
    idx = next(
        i for i, line in enumerate(lines) if line.strip() == "cadence:"
    )
    following = "\n".join(lines[idx:idx + 5])
    assert "type: boolean" in following
    assert "default: false" in following


def test_gate_maps_cadence_input_and_schedule():
    # cadence=true dispatches through event-window; retrain/force_promote
    # still win; the 30-minute schedule maps to event-window.
    text = _load()
    block = _step_block_by_id(text, "decide")
    assert "CADENCE_INPUT:" in block
    assert 'elif [[ "$CADENCE_INPUT" == "true" ]]; then' in block
    assert 'trigger="event-window"' in block
    assert '"$EVENT_SCHEDULE" == "13,43 * * * *"' in block


def test_gate_restores_stamp_and_passes_new_driver_args():
    # The gate has a fail-open stamp restore step with the refresh-stamp-
    # restore-keys prefix, and the decide step passes the sidecar, log
    # and stamp paths to the driver.
    text = _load()
    stamp = _step_block_by_id(text, "stamp")
    assert "actions/cache/restore@v5" in stamp
    assert "path: .refresh-stamp" in stamp
    assert "key: refresh-stamp-gate-${{ github.run_id }}" in stamp
    assert "restore-keys: refresh-stamp-" in stamp
    assert "continue-on-error: true" in stamp
    decide = _step_block_by_id(text, "decide")
    assert (
        '--tbd-fixtures "data/${SITE_VERSION}/tbd_fixtures.json"'
        in decide
    )
    assert (
        '--forecast-log "data/${SITE_VERSION}/forecast_log.jsonl"'
        in decide
    )
    assert "--stamp .refresh-stamp/last_attempt.json" in decide


def test_guard_and_commit_include_tbd_sidecar():
    # The tracked-guard allowlist and commit staging both include the
    # TBD sidecar.
    text = _load()
    guard = _step_block_by_id(text, "tracked-guard")
    assert 'allowed_tbd="data/${SITE_VERSION}/tbd_fixtures.json"' in guard
    assert '-e "$allowed_tbd"' in guard
    commit = _step_block_by_id(text, "commit")
    assert (
        'if [[ -f "data/${SITE_VERSION}/tbd_fixtures.json" ]]; then'
        in commit
    )
    assert 'git add "data/${SITE_VERSION}/tbd_fixtures.json"' in commit


def test_commit_noop_skip_and_committed_output():
    # The commit step writes committed= on every path, skips a
    # volatile-only predictions commit, and retries push 3 times.
    text = _load()
    block = _step_block_by_id(text, "commit")
    assert "ARTIFACT_COMMIT:" in block
    assert block.count("committed=false") == 3
    assert "committed=true" in block
    assert 'if [[ "$ARTIFACT_COMMIT" == "false" ]]' in block
    assert "git reset -q --" in block
    assert "for attempt in 1 2 3; do" in block
    assert "git rebase --abort" in block
    assert "::error::push failed after 3 attempts" in block


def test_artifact_noop_step_between_build_gate_and_commit():
    # The no-op decision runs after build-gate and before commit, and
    # passes previous/current to the driver.
    text = _load()
    block = _step_block_by_id(text, "artifact-noop")
    assert "python -m drivers.check_artifact_noop" in block
    assert '--previous "$RUNNER_TEMP/previous.json"' in block
    assert '--current "data/${SITE_VERSION}/predictions.json"' in block


def test_deploy_hook_requires_committed_true():
    # The deploy hook only runs when a commit actually landed.
    text = _load()
    block = _step_block_by_id(text, "deploy-hook")
    assert (
        "if: success() && steps.commit.outputs.committed == 'true'"
        in block
    )


def test_refresh_stamp_steps():
    # The stamp is written with env vars (never inline ${{ }} in run:)
    # and saved with a run_id/run_attempt key, both fail-open.
    text = _load()
    write = _step_block_by_id(text, "refresh-stamp")
    assert "continue-on-error: true" in write
    assert "STARTED_AT: ${{ steps.attempt.outputs.started_at }}" in write
    assert "JOB_STATUS: ${{ job.status }}" in write
    assert "PIPELINE_RC: ${{ steps.pipeline.outputs.rc }}" in write
    assert "${{" not in _run_blocks(write)[0]
    save = _step_block_by_id(text, "refresh-stamp-save")
    assert "actions/cache/save@v5" in save
    assert "continue-on-error: true" in save
    assert "path: .refresh-stamp" in save
    assert (
        "key: refresh-stamp-${{ github.run_id }}-"
        "${{ github.run_attempt }}" in save
    )


def test_attempt_step_is_first_refresh_step():
    # The attempt step records started_at before checkout (first step).
    text = _load()
    refresh = _job_block(text, "refresh")
    steps = refresh.split("    steps:\n", 1)[1].splitlines()
    first_name = next(
        line.strip() for line in steps if line.strip().startswith("- name:")
    )
    assert first_name == "- name: Record refresh attempt start"


def test_pipeline_uses_incremental_only_in_event_window_branch():
    # The refresh pipeline call carries --incremental only in the
    # event-window branch; daily and manual/weekly stay full mode.
    text = _load()
    block = _step_block_by_id(text, "pipeline")
    assert block.count("--incremental") == 1
    assert (
        'elif [[ "$TRIGGER" == "event-window" ]]; then\n'
        "            scripts/pipeline.sh refresh --all-region --version "
        '"$DATASET_VERSION" --site-version "$SITE_VERSION" --incremental'
        in block
    )
    assert "${{" not in _run_blocks(block)[0]


def test_model_form_replicates_not_gitignored():
    # M52: data/*/model_form_bootstrap_replicates.json is committed with
    # the model JSONs, so the negation makes it addable.
    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if inside.returncode != 0:
        pytest.skip("not inside a git work tree")
    result = subprocess.run(
        [
            "git", "check-ignore", "-q",
            "data/world/model_form_bootstrap_replicates.json",
        ],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1


# --------------------------------------------------------------------------
# P45 external trigger
# --------------------------------------------------------------------------


def test_decide_tie_break_counts_only_earlier_runs():
    # P45 A-D2: only runs with a smaller databaseId block a cadence gate,
    # so simultaneous ticks never both skip.
    text = _load()
    decide = _step_block_by_id(text, "decide")
    assert (
        'select(.status != \\"completed\\" and '
        ".databaseId < $GITHUB_RUN_ID)" in decide
    )
    assert "select(.databaseId != $GITHUB_RUN_ID)" not in decide
    assert "queued,in_progress" not in decide
    assert (
        "- **Decision:** skip (an earlier refresh run is active)"
        in decide
    )


def test_refresh_job_checks_out_master_tip():
    # P45 A-D3: the refresh job checks out the current master tip so a
    # queued run never rebases over bot-owned files; the gate does not.
    text = _load()
    refresh = _job_block(text, "refresh")
    assert refresh.count("ref: master") == 1
    gate = _job_block(text, "gate")
    assert "ref: master" not in gate


def test_run_name_covers_all_triggers():
    # P45 A-D4: a workflow-level run-name sits before `on:` and names all
    # six trigger sources.
    text = _load()
    lines = text.splitlines()
    run_name_idx = next(
        i for i, line in enumerate(lines) if line.startswith("run-name:")
    )
    on_idx = next(
        i for i, line in enumerate(lines) if line.rstrip() == "on:"
    )
    assert run_name_idx < on_idx
    for name in (
        "Refresh: daily-retrain dispatch",
        "Refresh: cadence dispatch",
        "Refresh: manual dispatch",
        "Refresh: cadence schedule",
        "Refresh: daily-retrain schedule",
        "Refresh: weekly schedule",
    ):
        assert name in text


def test_retrain_input_description_names_conditional_daily():
    # P45 A-D6: the retrain input description says it retrains only when
    # new completed matches exist, matching the 07:41 schedule.
    text = _load()
    lines = text.splitlines()
    idx = next(i for i, line in enumerate(lines) if line.strip() == "retrain:")
    following = "\n".join(lines[idx:idx + 5])
    assert "retrains only when new completed matches exist" in following
    assert "07:41 schedule" in following


def _extract_script_body(step_id):
    """Extract and dedent the first ``run:`` body of a workflow step.

    Args:
        step_id: The step's ``id:`` value in the refresh workflow.

    Returns:
        The dedented shell script text of that step's first ``run:`` block.

    Raises:
        StopIteration: If no step in the workflow carries that id.
        IndexError: If the step has no ``run:`` block.
    """
    step = _step_block_by_id(_load(), step_id)
    return textwrap.dedent(_run_blocks(step)[0])


def _read_argv_log(path):
    """Parse a stub argv log into one argument list per invocation.

    Args:
        path: Path to the log file written by a stub executable.

    Returns:
        A list of argument lists, one per invocation; empty when the log
        file does not exist.

    Raises:
        OSError: If the log file exists but cannot be read.
    """
    if not path.exists():
        return []
    invocations = []
    current = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "---":
            invocations.append(current)
            current = []
        else:
            current.append(line)
    if current:
        invocations.append(current)
    return invocations


def _write_executable(path, body):
    """Write an executable bash stub script.

    Args:
        path: Destination path of the stub.
        body: Script body (without shebang).

    Returns:
        Nothing.

    Raises:
        OSError: If the file cannot be written or chmodded.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(0o755)


def _run_decide(tmp_path, event_name, schedule="", retrain="false",
                force_promote="false", cadence="false",
                fake_gh_count="0", run_id="1000"):
    """Run the extracted gate decide script with stub gh and python.

    Args:
        tmp_path: Pytest temporary directory for stubs and outputs.
        event_name: Value for ``GITHUB_EVENT_NAME``.
        schedule: Value for ``EVENT_SCHEDULE``.
        retrain: Value for ``RETRAIN_INPUT``.
        force_promote: Value for ``FORCE_PROMOTE_INPUT``.
        cadence: Value for ``CADENCE_INPUT``.
        fake_gh_count: Value the stub ``gh`` prints as active-run count.
        run_id: Value for ``GITHUB_RUN_ID``.

    Returns:
        A dict with ``output`` (GITHUB_OUTPUT text), ``summary`` (step
        summary text), ``gh_argv`` (list of gh argv lists) and
        ``python_argv`` (list of python argv lists).

    Raises:
        subprocess.CalledProcessError: If the decide script exits nonzero.
    """
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    case_dir = Path(tempfile.mkdtemp(dir=str(tmp_path)))
    bin_dir = case_dir / "bin"
    logs = case_dir / "logs"
    logs.mkdir()
    _write_executable(
        bin_dir / "gh",
        (
            "check_status() {\n"
            '  case "$1" in\n'
            "    queued|completed|in_progress|requested|waiting"
            "|action_required|cancelled|failure|neutral|skipped"
            "|stale|startup_failure|success|timed_out) ;;\n"
            '    *) printf \'invalid argument "%s" for "-s,'
            ' --status" flag\\n\' "$1" >&2; exit 1 ;;\n'
            "  esac\n"
            "}\n"
            'prev=""\n'
            'for a in "$@"; do\n'
            '  if [[ "$prev" == "--status" || '
            '"$prev" == "-s" ]]; then\n'
            '    check_status "$a"\n'
            "  fi\n"
            '  case "$a" in\n'
            '    --status=*) check_status "${a#--status=}" ;;\n'
            "  esac\n"
            '  prev="$a"\n'
            "done\n"
            'for a in "$@"; do printf \'%s\\n\' "$a" '
            '>> "$STUB_LOG_DIR/gh.log"; done\n'
            "printf -- '---\\n' >> \"$STUB_LOG_DIR/gh.log\"\n"
            'printf \'%s\\n\' "${FAKE_GH_COUNT:-0}"\n'
        ),
    )
    _write_executable(
        bin_dir / "python",
        (
            'for a in "$@"; do printf \'%s\\n\' "$a" '
            '>> "$STUB_LOG_DIR/python.log"; done\n'
            "printf -- '---\\n' >> \"$STUB_LOG_DIR/python.log\"\n"
            'prev=""\n'
            'for a in "$@"; do\n'
            '  if [[ "$prev" == "--github-output" ]]; then\n'
            '    printf \'run=stub\\n\' >> "$a"\n'
            "  fi\n"
            '  prev="$a"\n'
            "done\n"
            "exit 0\n"
        ),
    )
    script = case_dir / "decide.sh"
    script.write_text(_extract_script_body("decide"), encoding="utf-8")
    output = case_dir / "github_output.txt"
    summary = case_dir / "summary.md"
    output.write_text("", encoding="utf-8")
    summary.write_text("", encoding="utf-8")
    runner_temp = case_dir / "runner_temp"
    runner_temp.mkdir()
    env = dict(os.environ)
    env.update(
        {
            "PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
            "GITHUB_EVENT_NAME": event_name,
            "EVENT_SCHEDULE": schedule,
            "RETRAIN_INPUT": retrain,
            "FORCE_PROMOTE_INPUT": force_promote,
            "CADENCE_INPUT": cadence,
            "GITHUB_RUN_ID": run_id,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary),
            "RUNNER_TEMP": str(runner_temp),
            "SITE_VERSION": "v1",
            "STUB_LOG_DIR": str(logs),
            "FAKE_GH_COUNT": fake_gh_count,
        }
    )
    subprocess.run(
        [bash, str(script)],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    return {
        "output": output.read_text(encoding="utf-8"),
        "summary": summary.read_text(encoding="utf-8"),
        "gh_argv": _read_argv_log(logs / "gh.log"),
        "python_argv": _read_argv_log(logs / "python.log"),
        "case_dir": case_dir,
    }


def _normalize_paths(argv, case_dir):
    """Replace a case directory prefix in argv with a placeholder.

    Args:
        argv: One argument list from a stub invocation.
        case_dir: The case directory whose path is replaced.

    Returns:
        A new list with occurrences of ``case_dir`` replaced by ``<CASE>``.

    Raises:
        Nothing.
    """
    return [arg.replace(str(case_dir), "<CASE>") for arg in argv]


def _parse_gate_filter(expr):
    """Parse the gate's ``gh --jq`` filter into comparison clauses.

    Args:
        expr: The jq filter text, e.g.
            ``[.[] | select(.status != "completed" and
            .databaseId < 1000)] | length``.

    Returns:
        A list of ``(field, op, value)`` tuples, one per ``and``-joined
        clause in the ``select(...)`` predicate. String values are
        returned as ``str`` and integer values as ``int``.

    Raises:
        AssertionError: If the filter does not have the expected shape
            or a clause uses an unsupported operator or literal.
    """
    match = re.fullmatch(
        r"\[\.\[\] \| select\((.+)\)\] \| length", expr
    )
    assert match is not None, f"unexpected jq filter: {expr!r}"
    clauses = []
    for raw in match.group(1).split(" and "):
        clause = re.fullmatch(
            r'\.(\w+) (==|!=|<=|>=|<|>) (?:"([^"]*)"|(-?\d+))',
            raw.strip(),
        )
        assert clause is not None, f"unexpected clause: {raw!r}"
        field, op, string, number = clause.groups()
        value = int(number) if number is not None else string
        clauses.append((field, op, value))
    assert clauses, "jq filter has no clauses"
    return clauses


def _evaluate_jq_count(expr, runs):
    """Evaluate the gate jq filter over sample run records.

    Uses the ``jq`` binary when it is on ``PATH``; otherwise evaluates
    the parsed comparator clauses in Python.

    Args:
        expr: The jq filter text passed to ``gh --jq``.
        runs: List of run dicts with ``databaseId`` and ``status``.

    Returns:
        The integer length the filter produces.

    Raises:
        subprocess.CalledProcessError: If ``jq`` exits nonzero.
        ValueError: If ``jq`` does not print an integer.
        AssertionError: If a Python fallback clause is unsupported.
    """
    jq = shutil.which("jq")
    if jq is not None:
        proc = subprocess.run(
            [jq, "-c", expr],
            input=json.dumps(runs),
            text=True,
            capture_output=True,
            check=True,
        )
        return int(proc.stdout.strip())
    count = 0
    for run in runs:
        matched = True
        for field, op, value in _parse_gate_filter(expr):
            actual = run.get(field)
            if op == "<":
                matched = actual < value
            elif op == "<=":
                matched = actual <= value
            elif op == ">":
                matched = actual > value
            elif op == ">=":
                matched = actual >= value
            elif op == "==":
                matched = actual == value
            elif op == "!=":
                matched = actual != value
            else:
                raise AssertionError(f"unsupported operator: {op}")
            if not matched:
                break
        if matched:
            count += 1
    return count


def test_gh_stub_rejects_invalid_status_values(tmp_path):
    # Finding 1: the gh stub rejects a comma list or any value outside
    # gh's single-value --status enum, as the real gh CLI does.
    result = _run_decide(
        tmp_path, "workflow_dispatch", cadence="true"
    )
    gh = result["case_dir"] / "bin" / "gh"
    env = dict(os.environ)
    env["STUB_LOG_DIR"] = str(result["case_dir"] / "logs")
    for argv in (
        ["run", "list", "--status", "queued,in_progress"],
        ["run", "list", "--status", "pending"],
        ["run", "list", "--status=queued,in_progress"],
    ):
        proc = subprocess.run(
            [str(gh)] + argv,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 1
        assert "invalid argument" in proc.stderr


def test_gate_jq_filter_counts_only_earlier_active_runs(tmp_path):
    # Finding 1: the gate passes no --status flag (gh accepts only one
    # enum value) and its jq filter counts only earlier non-completed
    # runs: an earlier active run blocks; the run's own ID, later IDs
    # and completed runs do not.
    result = _run_decide(
        tmp_path, "workflow_dispatch", cadence="true", run_id="1000"
    )
    assert len(result["gh_argv"]) == 1
    argv = result["gh_argv"][0]
    assert "--status" not in argv
    assert not any(arg.startswith("--status=") for arg in argv)
    json_idx = argv.index("--json")
    assert argv[json_idx + 1] == "databaseId,status"
    jq_idx = argv.index("--jq")
    expr = argv[jq_idx + 1]
    assert expr == (
        '[.[] | select(.status != "completed" and'
        " .databaseId < 1000)] | length"
    )
    assert _evaluate_jq_count(
        expr,
        [
            {"databaseId": 999, "status": "in_progress"},
            {"databaseId": 1000, "status": "queued"},
            {"databaseId": 1001, "status": "in_progress"},
            {"databaseId": 998, "status": "completed"},
        ],
    ) == 1
    assert _evaluate_jq_count(
        expr, [{"databaseId": 999, "status": "queued"}]
    ) == 1
    assert _evaluate_jq_count(
        expr, [{"databaseId": 1000, "status": "in_progress"}]
    ) == 0
    assert _evaluate_jq_count(
        expr, [{"databaseId": 1001, "status": "in_progress"}]
    ) == 0
    assert _evaluate_jq_count(
        expr, [{"databaseId": 999, "status": "completed"}]
    ) == 0


def test_decide_treats_cadence_dispatch_like_schedule(tmp_path):
    # P45 A-D1: dispatch cadence=true and the 13,43 schedule produce the
    # same gate outputs, gh argv and driver argv, and both skip when an
    # earlier run is active without invoking the driver.
    dispatch = _run_decide(
        tmp_path, "workflow_dispatch", cadence="true"
    )
    schedule = _run_decide(
        tmp_path, "schedule", schedule="13,43 * * * *"
    )
    assert dispatch["output"] == "run=stub\ntrigger=event-window\n"
    assert dispatch["output"] == schedule["output"]
    assert dispatch["gh_argv"] == schedule["gh_argv"]
    assert len(dispatch["gh_argv"]) == 1
    assert "--jq" in dispatch["gh_argv"][0]
    assert (
        '[.[] | select(.status != "completed" and'
        " .databaseId < 1000)] | length"
        in dispatch["gh_argv"][0]
    )
    dispatch_py = _normalize_paths(
        dispatch["python_argv"][0], dispatch["case_dir"]
    )
    schedule_py = _normalize_paths(
        schedule["python_argv"][0], schedule["case_dir"]
    )
    assert dispatch_py == schedule_py
    assert dispatch_py[:2] == ["-m", "drivers.check_event_window"]
    for flag, value in (
        ("--artifact", "data/v1/predictions.json"),
        ("--tbd-fixtures", "data/v1/tbd_fixtures.json"),
        ("--forecast-log", "data/v1/forecast_log.jsonl"),
        ("--stamp", ".refresh-stamp/last_attempt.json"),
    ):
        idx = dispatch_py.index(flag)
        assert dispatch_py[idx + 1] == value

    disp_busy = _run_decide(
        tmp_path,
        "workflow_dispatch",
        cadence="true",
        fake_gh_count="1",
    )
    sched_busy = _run_decide(
        tmp_path,
        "schedule",
        schedule="13,43 * * * *",
        fake_gh_count="1",
    )
    for busy in (disp_busy, sched_busy):
        assert busy["output"] == "run=false\ntrigger=event-window\n"
        assert busy["python_argv"] == []


def test_decide_daily_retrain_dispatch_equals_schedule(tmp_path):
    # P45 A-D1/D4: schedule 41 7 and retrain=true both run the daily
    # chain unconditionally without gh or python; retrain wins over
    # cadence, an input-free dispatch is manual, and the weekly schedule
    # stays weekly.
    schedule = _run_decide(
        tmp_path, "schedule", schedule="41 7 * * *"
    )
    dispatch = _run_decide(
        tmp_path, "workflow_dispatch", retrain="true"
    )
    for result in (schedule, dispatch):
        assert result["output"] == "run=true\ntrigger=daily-retrain\n"
        assert result["gh_argv"] == []
        assert result["python_argv"] == []

    both = _run_decide(
        tmp_path,
        "workflow_dispatch",
        retrain="true",
        cadence="true",
    )
    assert both["output"] == "run=true\ntrigger=daily-retrain\n"

    manual = _run_decide(tmp_path, "workflow_dispatch")
    assert manual["output"] == "run=true\ntrigger=manual\n"
    assert manual["gh_argv"] == []
    assert manual["python_argv"] == []

    weekly = _run_decide(
        tmp_path, "schedule", schedule="0 6 * * 1"
    )
    assert weekly["output"] == "run=true\ntrigger=weekly\n"


def _run_pipeline_script(tmp_path, trigger, force_promote):
    """Run the extracted pipeline step against a stub pipeline script.

    Args:
        tmp_path: Pytest temporary directory for the fake repo and output.
        trigger: Value for ``TRIGGER``.
        force_promote: Value for ``FORCE_PROMOTE``.

    Returns:
        A dict with ``argv`` (list of pipeline.sh arguments) and
        ``output`` (GITHUB_OUTPUT text).

    Raises:
        subprocess.CalledProcessError: If the pipeline step exits nonzero.
    """
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    case_dir = Path(tempfile.mkdtemp(dir=str(tmp_path)))
    pipeline_log = case_dir / "pipeline_argv.log"
    _write_executable(
        case_dir / "scripts" / "pipeline.sh",
        (
            'for a in "$@"; do printf \'%s\\n\' "$a" '
            '>> "$PIPELINE_LOG"; done\n'
            "exit 0\n"
        ),
    )
    script = case_dir / "pipeline_step.sh"
    script.write_text(_extract_script_body("pipeline"), encoding="utf-8")
    output = case_dir / "github_output.txt"
    output.write_text("", encoding="utf-8")
    env = dict(os.environ)
    env.update(
        {
            "DATASET_VERSION": "world",
            "SITE_VERSION": "v1",
            "GITHUB_OUTPUT": str(output),
            "TRIGGER": trigger,
            "FORCE_PROMOTE": force_promote,
            "PIPELINE_LOG": str(pipeline_log),
        }
    )
    subprocess.run(
        [bash, str(script)],
        cwd=str(case_dir),
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    argv = []
    if pipeline_log.exists():
        argv = pipeline_log.read_text(encoding="utf-8").splitlines()
    return {"argv": argv, "output": output.read_text(encoding="utf-8")}


def test_pipeline_command_matches_each_trigger(tmp_path):
    # P45 A-D1: the pipeline step maps all four triggers to the expected
    # pipeline.sh command, and writes rc=0 to GITHUB_OUTPUT every time.
    daily = _run_pipeline_script(tmp_path, "daily-retrain", "false")
    assert daily["argv"] == [
        "daily",
        "--all-region",
        "--version",
        "world",
        "--site-version",
        "v1",
    ]
    assert daily["output"] == "rc=0\n"

    promoted = _run_pipeline_script(tmp_path, "daily-retrain", "true")
    assert promoted["argv"] == [
        "daily",
        "--all-region",
        "--version",
        "world",
        "--site-version",
        "v1",
        "--force-promote",
    ]
    assert promoted["output"] == "rc=0\n"

    event_window = _run_pipeline_script(tmp_path, "event-window", "false")
    assert event_window["argv"] == [
        "refresh",
        "--all-region",
        "--version",
        "world",
        "--site-version",
        "v1",
        "--incremental",
    ]
    assert event_window["output"] == "rc=0\n"

    manual = _run_pipeline_script(tmp_path, "manual", "false")
    assert manual["argv"] == [
        "refresh",
        "--all-region",
        "--version",
        "world",
        "--site-version",
        "v1",
    ]
    assert manual["output"] == "rc=0\n"


# --------------------------------------------------------------------------
# M45 / task 153: era_d00 shadow env, guard allowlist and commit staging
# --------------------------------------------------------------------------

_SHADOW_FILES = (
    "data/shadow_era_d00/shadow_log.jsonl",
    "data/shadow_era_d00/shadow_provenance.json",
    "data/shadow_era_d00/ordinal_logit_model.json",
    "data/shadow_era_d00/temperature_scaling_model.json",
    "data/shadow_era_d00/model_form.json",
)


# The workflow env sets SHADOW_ERA_D00 to "1".
def test_env_sets_shadow_era_d00():
    text = _load()
    assert 'SHADOW_ERA_D00: "1"' in text
    assert "PRE_DEBUT_SPLIT: \"1\"" in text


# The tracked-guard allowlist and commit step include exactly the five
# shadow paths, with every other allowlist entry unchanged.
def test_guard_and_commit_include_exactly_five_shadow_paths():
    text = _load()
    guard = _step_block_by_id(text, "tracked-guard")
    assert guard.count("data/shadow_era_d00/") == 5
    for path in _SHADOW_FILES:
        assert f'-e "{path}"' in guard
    for old in (
        '-e "tracked_events.json"',
        '-e "data/${DATASET_VERSION}/ordinal_logit_model.json"',
        '-e "data/${DATASET_VERSION}/temperature_scaling_model.json"',
        '-e "data/${DATASET_VERSION}/model_form.json"',
        '-e "data/${DATASET_VERSION}/model_form_bootstrap_replicates.json"',
        '-e "data/${DATASET_VERSION}/conditional_logit_ban_model.json"',
        '-e "data/${DATASET_VERSION}/conditional_logit_pick_model.json"',
        '-e "data/${DATASET_VERSION}/model_provenance.json"',
        '-e "data/${DATASET_VERSION}/training_set.json"',
        '-e "data/${DATASET_VERSION}/promotion_rejected.json"',
        '-e "$allowed"',
        '-e "$allowed_log"',
        '-e "$allowed_tbd"',
        '-e "$allowed_branding"',
    ):
        assert old in guard
    commit = _step_block_by_id(text, "commit")
    assert commit.count("data/shadow_era_d00/") == 5
    for path in _SHADOW_FILES:
        assert f'"{path}"' in commit
    assert "if [[ -f \"$f\" ]]; then" in commit
    assert 'git add "$f"' in commit


# The five shadow paths are not gitignored.
def test_shadow_paths_not_gitignored():
    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    if inside.returncode != 0:
        pytest.skip("not inside a git work tree")
    for path in _SHADOW_FILES:
        proc = subprocess.run(
            ["git", "check-ignore", path],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 1, path
