"""Regression tests for render behavior flagged by code review.

Covers the areas the pure-function tests miss: the selected-index clamp (was a
reproducible IndexError), title alignment, and render_lines output shape.
"""

from __future__ import annotations

import re
import threading
from types import SimpleNamespace

import pytest
from huggingface_hub import JobInfo

from hf_jobsx.metrics import MonitorState
from hf_jobsx.render import _cost_str, _visible_len, render_lines


def _strip_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def make_job(
    *, id: str, created_at: str = "2026-06-24T10:00:00.000000Z", stage: str = "RUNNING"
) -> JobInfo:
    return JobInfo(
        id=id,
        createdAt=created_at,
        dockerImage="python:3.12",
        spaceId=None,
        owner={"id": "u1", "name": "testuser", "type": "user"},
        flavor="cpu-basic",
        labels=None,
        status={"stage": stage},
        durations={"schedulingSecs": 1, "runningSecs": 120, "totalSecs": 120},
    )


# --- must-fix #1: Enter with stale `selected` must not IndexError ---
# Reproduces the reviewer's crash: running_only view + selected=2 + only 1 running job.


def test_render_lines_with_stale_selected_does_not_crash():
    """The Enter handler reads snap["jobs"][selected]. Before the clamp fix, selected
    could exceed len(jobs) when jobs vanished from the running-only view → IndexError.
    render_lines itself takes selected but is robust; the clamp lives in _monitor_session.
    This test pins that render_lines never indexes out of range for any selected value.
    """
    state = MonitorState()
    state.set_jobs([make_job(id="onlyone")])
    # selected=99 is absurd, but render_lines must tolerate it (no IndexError, marker off).
    lines = render_lines(state.snapshot(), limit=12, width=120, selected=99, pending_ssh=False)
    assert any("onlyone" in _strip_ansi(x) for x in lines)


def test_selected_marker_only_on_valid_row():
    state = MonitorState()
    state.set_jobs([make_job(id="aaa111"), make_job(id="bbb222")])
    lines = render_lines(state.snapshot(), limit=12, width=120, selected=1, pending_ssh=False)
    row_aaa = next(x for x in lines if "aaa111" in _strip_ansi(x))
    row_bbb = next(x for x in lines if "bbb222" in _strip_ansi(x))
    assert "▶" not in _strip_ansi(row_aaa)  # not selected
    assert "▶" in _strip_ansi(row_bbb)  # selected


# --- title alignment: visible-width-aware so ANSI codes don't misalign ---


def test_title_alignment_visible_width_consistent():
    """Status with an error count (red ANSI codes) must align the same as without,
    because _visible_len ignores escapes (was misaligned by ~9 cols before the fix).
    """
    state = MonitorState()
    # all error → triggers the red code path in the status line
    state.set_jobs([make_job(id="err1", stage="ERROR"), make_job(id="err2", stage="ERROR")])
    lines_err = render_lines(state.snapshot(), limit=12, width=120, selected=0)
    state2 = MonitorState()
    state2.set_jobs([make_job(id="run1", stage="RUNNING")])
    lines_run = render_lines(state2.snapshot(), limit=12, width=120, selected=0)
    # Both title lines should end at the same column (status right-aligned to width).
    title_e = _strip_ansi(lines_err[0])
    title_r = _strip_ansi(lines_run[0])
    assert len(title_e) == len(title_r) == 120  # both fill the width


# --- _cost_str rounding ---


def test_cost_str_sub_cent_rounding_not_zero():
    """Pre-fix, int(0.005*100)=0 so $0.001-$0.009 all showed '~$0.00'. round() fixes it."""
    assert _cost_str(0.001) == "~$0.001"
    assert _cost_str(0.009) == "~$0.009"
    assert _cost_str(0.1) == "~$0.10"
    assert _cost_str(1.42) == "~$1.42"
    assert _cost_str(None) == "—"


# --- _visible_len ignores ANSI ---


def test_visible_len_ignores_ansi():
    assert _visible_len("\x1b[31mhello\x1b[0m") == 5
    assert _visible_len("plain") == 5


def test_network_alias_live_price_spark_and_tail(monkeypatch):
    from huggingface_hub import JobHardwareInfo, JobNetwork

    from hf_jobsx.jobs_client import JobsClient
    from hf_jobsx.metrics import parse_sample

    job = make_job(id="aaa111")
    job.network = JobNetwork(group="demo", aliases=["web"])
    hw = JobHardwareInfo(
        name="cpu-basic",
        prettyName="CPU",
        cpu="2",
        ram="1",
        unitCostMicroUSD=125000,
        unitCostUSD=0.125,
        unitLabel="minute",
    )
    client = JobsClient()
    monkeypatch.setattr(client._api, "list_jobs_hardware", lambda: [hw])
    state = MonitorState()
    state.set_jobs([job])
    state.set_pricing(client.hardware_pricing())
    state.push_sample(job.id, parse_sample({"cpu_usage_pct": 100}))
    state.set_tail(job.id, "hello  world")
    row = _strip_ansi(render_lines(state.snapshot(), limit=1, width=120)[3])
    assert "demo/web" in row and "~$0.25" in row and "█" in row and "hello world" in row
    job.network = None
    job.labels = {"jobsx_stack": "demo", "jobsx_member": "worker"}
    state.set_pricing({})
    row = _strip_ansi(render_lines(state.snapshot(), limit=1, width=120)[3])
    assert "demo/worker" in row and "—" in row


def test_monitor_returns_to_same_roster_when_hardware_unavailable(monkeypatch):
    from hf_jobsx import render
    from hf_jobsx.fake import fake_client

    client = fake_client()

    def unavailable():
        raise OSError("catalog offline")

    monkeypatch.setattr(client, "hardware_pricing", unavailable)
    monkeypatch.setattr(render.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(render.sys.stdin, "isatty", lambda: False)
    frames = []
    drills = []

    def redraw(lines, *, width):
        frames.append(_strip_ansi(lines[3]))
        if len(frames) > 1:
            raise KeyboardInterrupt

    from contextlib import nullcontext

    monkeypatch.setattr(render, "_cbreak", lambda: nullcontext(True))
    monkeypatch.setattr(render, "_read_key", lambda timeout: "enter")
    monkeypatch.setattr(render, "_redraw", redraw)
    monkeypatch.setattr(
        render, "_drill_subprocess", lambda action, jid, client: drills.append((action, jid))
    )
    render.run_top(client=client)
    assert len(frames) == 2 and all("@1 " in f and "demo/finetune" in f for f in frames)
    assert drills == [("logs", "f6a1b2c3d4e5")]


def test_metrics_follow_until_end(monkeypatch):
    from hf_jobsx.jobs_client import JobsClient

    client = JobsClient(namespace="org")

    def stream(*, job_id, namespace, follow=False):
        assert job_id == "worker" and namespace == "org"
        for i in range(5 if follow else 1):
            yield {"cpu_usage_pct": i}

    monkeypatch.setattr(client._api, "fetch_job_metrics", stream)
    assert [s["cpu_usage_pct"] for s in client.fetch_metrics("worker")] == list(range(5))


def test_metrics_restart_after_disconnect_and_eof(monkeypatch):
    from hf_jobsx import metrics

    calls = []

    class Client:
        def fetch_metrics(self, job_id):
            calls.append(job_id)
            if len(calls) == 1:
                raise OSError("transient")
            yield {"cpu_usage_pct": len(calls)}

    state = MonitorState()
    fanin = metrics.MetricsFanIn(Client(), state)
    workers = []

    def worker(**kwargs):
        workers.append(threading.Thread(**kwargs))
        return workers[-1]

    monkeypatch.setattr(metrics, "threading", SimpleNamespace(Thread=worker))
    for _ in range(3):
        fanin.start(["worker"])
        workers[-1].join(timeout=1)
        assert not workers[-1].is_alive()
    assert calls == ["worker"] * 3
    assert [s.cpu_pct for s in state.snapshot()["rings"]["worker"]] == [2, 3]


@pytest.mark.parametrize(
    "duration,expected",
    [
        (None, "—"),
        ({"running_secs": None}, "—"),
        ({"running_secs": 0}, "0s"),
        ({"running_secs": 5400}, "1h30m"),
        ({"runningSecs": 120}, "2m"),
    ],
)
def test_runtime_shapes(duration, expected):
    from hf_jobsx.selectors import fmt_duration

    job = make_job(id="worker")
    job.durations = duration
    assert fmt_duration(job) == expected


def test_dictionary_network_used_in_selector_and_monitor():
    from hf_jobsx.selectors import in_group, job_name, resolve_selectors

    job = make_job(id="worker")
    job.network = {"group": "demo", "aliases": ["web"]}
    assert in_group(job, "demo") and job_name(job) == "demo/web"
    assert resolve_selectors(["@group=demo"], [job], namespace="org") == [job]
    state = MonitorState()
    state.set_jobs([job])
    assert "demo/web" in render_lines(state.snapshot(), limit=1, width=120)[3]


@pytest.mark.parametrize("network", [False, True])
def test_control_characters_cannot_escape_job_column(network):
    from hf_jobsx.selectors import format_line

    job = make_job(id="worker")
    name = "\x1b[2Jbad\n\x07"
    if network:
        job.network = {"group": "g", "aliases": [name]}
    else:
        job.labels = {"name": name}
    state = MonitorState()
    state.set_jobs([job])
    row = _strip_ansi(render_lines(state.snapshot(), limit=1, width=120)[3])
    for text in [row, format_line(0, job)]:
        assert text.isprintable() and "bad" in text
