"""Offline checks through Typer and the installed console entry point."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import JobInfo
from typer.testing import CliRunner

from hf_jobsx import __version__, cli
from hf_jobsx.fake import fake_client
from hf_jobsx.selectors import resolve_selectors

EXAMPLE = Path(__file__).parents[1] / "examples" / "het-vllm-stack.toml"
runner = CliRunner()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("HF_JOBSX_FAKE", raising=False)


def test_entry_point():
    assert __version__ == "0.2.0"
    result = subprocess.run(
        ["hf-jobsx", "--help"],
        timeout=10,
        capture_output=True,
        text=True,
        env={**os.environ, "COLUMNS": "120"},
    )
    assert result.returncode == 0, result.stderr
    for cmd in "plan up down resolve logs ssh cancel inspect wait rerun top".split():
        assert cmd in result.stdout
    assert "pick" not in result.stdout
    for cmd in ["pick", "run"]:
        assert runner.invoke(cli.app, [cmd, "--help"]).exit_code != 0


@pytest.mark.parametrize("args", [["plan"], ["up", "--dry-run"]])
def test_offline_plan(args, monkeypatch):
    monkeypatch.setenv("HF_JOBSX_FAKE", "1")
    result = runner.invoke(cli.app, [*args, str(EXAMPLE)])
    assert result.exit_code == 0, result.output
    assert "1. verifier (service) a10g-large" in result.output
    assert "skipped low: l4x1 | fallbacks: l4x1" in result.output
    assert "2. generator (service) h200" in result.output
    assert "3. feeder (task) cpu-basic" in result.output
    assert "Peak" in result.output and "/hr" in result.output
    plan = cli.stack.load_stack(EXAMPLE)
    compile(plan.jobs["feeder"].kwargs["command"][-1], "feeder", "exec")


def test_plan_and_dry_run_only_query_hardware(monkeypatch):
    class HardwareOnly:
        calls = 0

        def list_jobs_hardware(self):
            self.calls += 1
            return fake_client().list_jobs_hardware()

    api = HardwareOnly()
    monkeypatch.setattr(cli, "HfApi", lambda: api)
    for args in [["plan"], ["up", "--dry-run", "--detach"]]:
        assert runner.invoke(cli.app, [*args, str(EXAMPLE)]).exit_code == 0
    assert api.calls == 2


def test_cli_up_overrides(monkeypatch):
    monkeypatch.setattr(cli, "HfApi", fake_client)
    calls = []
    monkeypatch.setattr(
        cli.stack, "up", lambda api, cfg, ordered, detach: calls.append((cfg, detach))
    )
    result = runner.invoke(
        cli.app,
        ["up", str(EXAMPLE), "--detach", "--ready-timeout", "20m", "--scheduling-timeout", "2m"],
    )
    assert result.exit_code == 0, result.output
    ((cfg, detach),) = calls
    assert detach
    assert all(m.ready_timeout == 1200 and m.scheduling_timeout == "2m" for m in cfg.jobs.values())


def test_resolve(monkeypatch):
    monkeypatch.setenv("HF_JOBSX_FAKE", "1")
    result = runner.invoke(cli.app, ["resolve", "@group=demo"])
    assert result.exit_code == 0
    assert "demo/finetune" in result.output and "SCHEDULING" not in result.output
    bad = runner.invoke(cli.app, ["resolve", "@status=pending"])
    assert bad.exit_code == 1 and "unknown status" in bad.output


@pytest.mark.parametrize(
    "args,extra",
    [
        (["logs", "-f", "--tail", "10"], ["-f", "--tail", "10"]),
        (["ssh"], []),
        (["cancel", "--yes"], []),
        (["inspect"], []),
        (["wait", "--timeout", "3m"], ["--timeout", "3m"]),
        (["rerun", "-d"], ["--detach"]),
    ],
)
def test_delegate(monkeypatch, args, extra):
    calls = []
    monkeypatch.setattr(cli, "get_client", fake_client)
    monkeypatch.setattr(os, "execvp", lambda name, argv: calls.append((name, argv)))
    result = runner.invoke(cli.app, [*args, "@latest", "--namespace", "org"])
    assert result.exit_code == 0, result.output
    assert calls == [("hf", ["hf", "jobs", args[0], "c3d4e5f6a1b2", "--namespace", "org", *extra])]


def test_ambiguous_cancel_does_not_exec(monkeypatch):
    monkeypatch.setattr(cli, "get_client", fake_client)
    monkeypatch.setattr(os, "execvp", lambda *args: pytest.fail("unexpected exec"))
    result = runner.invoke(cli.app, ["cancel", "--yes", "@group=demo"])
    assert result.exit_code == 1 and "matched 3" in result.output


def roster():
    def job(jid, stage, group=None, label=None):
        return JobInfo(
            id=jid,
            owner=dict(id="u", type="user", name="org"),
            status={"stage": stage},
            network={"group": group} if group else None,
            labels={"jobsx_stack": label} if label else None,
        )

    return [
        job("one", "RUNNING", "demo"),
        job("two", "SCHEDULING", label="demo"),
        job("three", "COMPLETED", "demo"),
        job("four", "ERROR", label="demo"),
        job("five", "RUNNING", "other"),
        job("six", "RUNNING", "other", "demo"),
    ]


def test_group_matches_network_or_label():
    jobs = resolve_selectors(["@group=demo"], roster(), namespace="org")
    assert [j.id for j in jobs] == ["one", "two", "three", "four", "six"]


@pytest.mark.parametrize(
    "args,answer,cancel", [([], "n\n", False), ([], "y\n", True), (["--yes"], "", True)]
)
def test_down(monkeypatch, args, answer, cancel):
    class API:
        calls = []

        def list_jobs(self, namespace):
            assert namespace == "org"
            return iter(roster())

        def cancel_job(self, job_id, namespace):
            self.calls.append((namespace, job_id))

    api = API()
    monkeypatch.setattr(cli, "HfApi", lambda: api)
    result = runner.invoke(cli.app, ["down", "demo", "-n", "org", *args], input=answer)
    assert result.exit_code == 0, result.output
    assert api.calls == ([("org", jid) for jid in ["one", "two", "six"]] if cancel else [])


def test_down_filters_on_server_and_checks_group():
    calls = []

    class API:
        def list_jobs(self, *, namespace, status):
            calls.append((namespace, status))
            return iter(roster())

    jobs = cli.stack.group_jobs(API(), "demo", "org")
    assert calls == [("org", ["RUNNING", "SCHEDULING"])]
    assert [job.id for job in jobs] == ["one", "two", "six"]


def test_top_initial_listing_failure_is_nonzero(monkeypatch):
    from hf_jobsx import render

    class Broken:
        def list_jobs(self):
            raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(cli, "get_client", lambda **kwargs: Broken())
    monkeypatch.setattr(render, "sys", SimpleNamespace(stdout=SimpleNamespace(isatty=lambda: True)))
    result = runner.invoke(cli.app, ["top"])
    assert result.exit_code == 1
    assert "jobsx: 401 unauthorized" in result.output


def test_cpu_gpu_example_offline(monkeypatch):
    path = EXAMPLE.with_name("cpu-gpu-stack.toml")
    monkeypatch.setenv("HF_JOBSX_FAKE", "1")
    result = runner.invoke(cli.app, ["plan", str(path)])
    assert result.exit_code == 0, result.output
    assert "1. model (service)" in result.output and "2. client (task) cpu-basic" in result.output
    cfg = cli.stack.load_stack(path)
    assert cfg.jobs["client"].depends_on == ["model"]
    assert cfg.jobs["model"].ready_log is not None
    compile(cfg.jobs["client"].kwargs["command"][-1], "client", "exec")
