"""Text-level structural tests for ``.github/workflows/refresh.yml`` (P23).

The workflow is YAML but PyYAML is not a dependency (and the repo does not
ship it), so these tests read the file as text and assert the structural
properties the plan's checklist pins: triggers, permissions, step order,
the injection guard, and the .gitignore negation that makes the commit step
work. No live GitHub run is performed.
"""

import json
import re
import shutil
import subprocess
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
    # The weekly cron, the six-hourly event-window cron and the daily
    # cron are all there.
    text = _load()
    assert 'cron: "0 6 * * 1"' in text
    assert 'cron: "17 */6 * * *"' in text
    assert 'cron: "41 7 * * *"' in text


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


def test_cron_interval_matches_config():
    # The */N minute field equals automation.json's cron_interval_hours.
    config = json.loads(
        (REPO_ROOT / "automation.json").read_text(encoding="utf-8")
    )
    interval = config["event_window"]["cron_interval_hours"]
    text = _load()
    match = re.search(r'cron: "17 \*/(\d+) \* \* \*"', text)
    assert match is not None
    assert int(match.group(1)) == interval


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
        "previous",
        "pipeline",
        "cache-save",
        "tracked-guard",
        "delta",
        "build-gate",
        "commit",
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


def test_guard_allows_exactly_two_paths():
    # D10: the tracked-guard step allows only predictions.json,
    # forecast_log.jsonl and tracked_events.json (via -e patterns),
    # nothing else.
    text = _load()
    block = _step_block_by_id(text, "tracked-guard")
    assert "grep -vxF" in block
    assert '-e "$allowed"' in block
    assert '-e "$allowed_log"' in block
    assert '-e "tracked_events.json"' in block
    assert 'allowed_log="data/${DATASET_VERSION}/forecast_log.jsonl"' in block


def test_commit_step_adds_log_conditionally():
    # D10/P36: commit stages predictions.json always,
    # forecast_log.jsonl and tracked_events.json only when the file
    # exists, keeping the cached-diff skip logic.
    text = _load()
    block = _step_block_by_id(text, "commit")
    assert 'git add "data/${DATASET_VERSION}/predictions.json"' in block
    assert (
        'if [[ -f "data/${DATASET_VERSION}/forecast_log.jsonl" ]]; then'
        in block
    )
    assert 'git add "data/${DATASET_VERSION}/forecast_log.jsonl"' in block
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
    assert "scripts/pipeline.sh daily" in block
    assert "scripts/pipeline.sh refresh" in block
    assert "TRIGGER: ${{ needs.gate.outputs.trigger }}" in block
    assert (
        "FORCE_PROMOTE: ${{ github.event_name == 'workflow_dispatch' "
        "&& inputs.force_promote }}" in block
    )
    assert '[[ "$FORCE_PROMOTE" == "true" ]]' in block
    assert "--force-promote" in block


def test_guard_allowlist_adds_daily_retrain_files():
    # The tracked-guard allowlist adds the 8 extra files only under the
    # daily-retrain trigger.
    text = _load()
    block = _step_block_by_id(text, "tracked-guard")
    assert 'if [[ "$TRIGGER" == "daily-retrain" ]]; then' in block
    for name in (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "conditional_logit_ban_model.json",
        "conditional_logit_pick_model.json",
        "ordinal_bootstrap_replicates.json",
        "model_provenance.json",
        "training_set.json",
        "promotion_rejected.json",
    ):
        assert f'"data/${{DATASET_VERSION}}/{name}"' in block


def test_commit_step_adds_daily_retrain_files_and_message():
    # commit adds the 7 daily-retrain files conditionally, stages a
    # deletion of promotion_rejected.json, and branches the message
    # (retrain: / retrain-rejected: / refresh:).
    text = _load()
    block = _step_block_by_id(text, "commit")
    assert 'if [[ "$TRIGGER" == "daily-retrain" ]]; then' in block
    for name in (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "conditional_logit_ban_model.json",
        "conditional_logit_pick_model.json",
        "ordinal_bootstrap_replicates.json",
        "model_provenance.json",
        "training_set.json",
    ):
        assert f'"data/${{DATASET_VERSION}}/{name}"' in block
    assert (
        'rejected_path="data/${DATASET_VERSION}/promotion_rejected.json"'
        in block
    )
    assert 'git add -A -- "$rejected_path"' in block
    assert "retrain: models" in block
    assert "retrain-rejected: predictions" in block
    assert "refresh: predictions" in block
    assert "rejected=true" in block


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
    # concurrency moved to the refresh job so no-op gate runs never queue
    # behind a long refresh (D2); the world-retrain job has its own
    # refresh-world group.
    text = _load()
    assert text.count("concurrency:") == 2
    lines = text.splitlines()
    refresh_idx = next(
        i for i, l in enumerate(lines) if l.strip() == "refresh:"
    )
    concurrency_idx = next(
        i for i, l in enumerate(lines) if l.strip() == "concurrency:"
    )
    assert refresh_idx < concurrency_idx
    assert "cancel-in-progress: false" in text
    assert "group: refresh-predictions" in text
    assert "group: refresh-world" in text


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
    # The gate decide step plus the four v1 notify/close steps and the
    # three world notify/close steps.
    assert gh_steps == 8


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
# world-retrain shadow job (P37)
# --------------------------------------------------------------------------


def _job_block(text, job_name):
    """Return one top-level job's YAML text block.

    Args:
        text: The workflow file text.
        job_name: The job key under ``jobs:`` (e.g. ``world-retrain``).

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


def test_world_retrain_job_structure():
    # The world-retrain job is serialised after gate+refresh, only on
    # daily-retrain, with its own timeout and concurrency group.
    text = _load()
    block = _job_block(text, "world-retrain")
    assert "needs: [gate, refresh]" in block
    assert "!cancelled()" in block
    assert "needs.gate.outputs.trigger == 'daily-retrain'" in block
    assert "timeout-minutes: 300" in block
    assert "group: refresh-world" in block
    assert "cancel-in-progress: false" in block
    assert "ref: master" in block
    assert "WORLD_VERSION: world" in block


def test_world_retrain_cache_seeding():
    # The world cache uses vlr-world-cache- and seeds from the v1 cache
    # read-only on a miss.
    text = _load()
    block = _job_block(text, "world-retrain")
    assert "cache/vlr_cache_world.sqlite3" in block
    assert "key: vlr-world-cache-${{ github.run_id }}" in block
    assert "restore-keys: vlr-world-cache-" in block
    assert "actions/cache/restore@v5" in block
    assert "key: vlr-cache-seed-${{ github.run_id }}" in block
    assert "restore-keys: vlr-cache-" in block
    assert (
        "cp -- cache/vlr_cache.sqlite3 cache/vlr_cache_world.sqlite3"
        in block
    )
    assert "rm -f -- cache/vlr_cache.sqlite3" in block
    assert (
        "if: always() && hashFiles('cache/vlr_cache_world.sqlite3')"
        in block
    )


def test_world_seed_is_gated_on_true_cache_miss():
    # actions/cache cache-hit is true only for an exact key match; with
    # per-run_id keys it is never true, so both seed steps must instead
    # check cache-matched-key for a true miss.
    text = _load()
    block = _job_block(text, "world-retrain")
    assert "outputs.cache-hit" not in block
    assert (
        block.count(
            "if: steps.world-cache-restore.outputs."
            "cache-matched-key == ''"
        )
        == 2
    )


def test_world_retrain_survives_refresh_failure_but_not_exit_5():
    # The refresh job exposes its pipeline rc as a job output, and the
    # world-retrain job still runs after other refresh failures but not
    # after pipeline exit 5 (vlr.gg block/rate-limit is never retried).
    text = _load()
    refresh = _job_block(text, "refresh")
    assert "outputs:" in refresh
    assert "rc: ${{ steps.pipeline.outputs.rc }}" in refresh
    world = _job_block(text, "world-retrain")
    assert "needs.refresh.outputs.rc != '5'" in world
    assert "!cancelled()" in world
    assert "needs.gate.outputs.trigger == 'daily-retrain'" in world


def test_world_retrain_pipeline_invocation():
    # The world pipeline runs daily --all-region with WORLD_VERSION.
    text = _load()
    block = _job_block(text, "world-retrain")
    assert (
        'scripts/pipeline.sh daily --all-region --version "$WORLD_VERSION"'
        in block
    )
    assert "world_force_promote" in block
    assert "--force-promote" in block


def test_world_guard_allowlist_and_commit_messages():
    # The guard allows exactly the 8 shadow model files plus the
    # registry; the commit checks out tracked_events.json and never
    # stages it, and uses the world-retrain commit messages.
    text = _load()
    block = _step_block_by_id(text, "world-tracked-guard")
    for name in (
        "ordinal_logit_model.json",
        "temperature_scaling_model.json",
        "model_form.json",
        "conditional_logit_ban_model.json",
        "conditional_logit_pick_model.json",
        "model_provenance.json",
        "training_set.json",
        "promotion_rejected.json",
    ):
        assert f'data/${{WORLD_VERSION}}/{name}' in block
    assert "tracked_events.json" in block
    commit = _step_block_by_id(text, "world-commit")
    assert "git checkout -- tracked_events.json" in commit
    assert "git add tracked_events.json" not in commit
    assert "git add -A -- \"$rejected_path\"" in commit
    assert "world-retrain: models ${trained_at}" in commit
    assert "world-retrain-rejected: ${iso_now}" in commit
    assert "git pull --rebase origin master" in commit
    assert "git push origin HEAD:master" in commit


def test_world_notify_labels_and_force_promote_input():
    # World notifications use their own labels and close recovered
    # issues; gate handles world_force_promote.
    text = _load()
    failure = _step_block_by_id(text, "world-notify-failure")
    assert "world-retrain-failure" in failure
    assert "GH_TOKEN:" in failure
    rejected = _step_block_by_id(text, "world-notify-rejected")
    assert "world-promotion-rejected" in rejected
    assert "world_force_promote=true" in rejected
    closed = _step_block_by_id(text, "world-close-recovered")
    assert "continue-on-error: true" in closed
    assert "world-retrain-failure" in closed
    assert "world_force_promote" in text
    lines = text.splitlines()
    idx = next(
        i for i, line in enumerate(lines)
        if line.strip() == "world_force_promote:"
    )
    following = "\n".join(lines[idx:idx + 5])
    assert "type: boolean" in following
    assert "default: false" in following
    decide = _step_block_by_id(text, "decide")
    assert "WORLD_FORCE_PROMOTE_INPUT" in decide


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
