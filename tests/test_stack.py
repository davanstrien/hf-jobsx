"""Offline stack contracts using real Hub response objects and a scripted transport."""

import builtins
import inspect
import signal
import threading
import time
from types import SimpleNamespace

import pytest
from huggingface_hub import HfApi, JobHardwareInfo, JobInfo

from hf_jobsx import stack


def hardware(name, cpu, minute, vram=0, availability="available"):
    return JobHardwareInfo(
        name=name,
        prettyName=name,
        cpu=f"{cpu} vCPU",
        ram="32 GB",
        unitCostMicroUSD=round(minute * 1e6),
        unitCostUSD=minute,
        unitLabel="minute",
        availability=availability,
        accelerator=dict(
            type="gpu", model=name, quantity="1", vram=f"{vram} GB", manufacturer="Nvidia"
        )
        if vram
        else None,
    )


CATALOG = [
    hardware("cpu-basic", 2, 0.001),
    hardware("big", 8, 0.001),
    hardware("l4", 8, 0.01, 24, "low"),
    hardware("t4", 4, 0.012, 16),
    hardware("a10g", 12, 0.02, 24),
    hardware("h200", 24, 0.1, 141),
]
IMAGE = 'image="python"\ncommand=["run"]\n'
TASK = '[jobs.task]\nflavor="cpu-basic"\n' + IMAGE
SERVICE = '[jobs.web]\nrole="service"\nflavor="a10g"\n' + IMAGE


@pytest.fixture
def load(tmp_path, monkeypatch):
    monkeypatch.setattr(stack, "_POLL", 0.002)

    def parse(body, root="", **kwargs):
        path = tmp_path / "stack.toml"
        path.write_text(f'group="test"\nnamespace="org"\n{root}\n{body}')
        return stack.load_stack(path, **kwargs)

    return parse


@pytest.mark.parametrize(
    "body,root,error",
    [
        ("", "", "jobs"),
        (TASK, 'network="a"', "unknown keys"),
        (TASK, 'auto_order="false"', "auto_order"),
        (TASK, 'scheduling_timeout="4s"', "scheduling_timeout"),
        (TASK, 'ready_timeout="0"', "ready_timeout"),
        (TASK + "typo=1", "", "unknown keys"),
        (TASK + 'role="daemon"', "", "role"),
        (TASK + 'alias="UPPER"', "", "alias"),
        (TASK + 'alias="-dash"', "", "alias"),
        (TASK + f'alias="{"a" * 41}"', "", "alias"),
        (TASK + SERVICE + 'alias="task"', "", "duplicate alias"),
        (TASK + 'depends_on="web"', "", "depends_on"),
        (TASK + 'depends_on=["other"]', "", "unknown dependency"),
        (TASK + 'ready_log="["', "", "jobs.task"),
        (TASK + 'timeout="5 hours"', "", "timeout"),
        (TASK + 'script="x.py"', "", "script"),
        (TASK + "script_args=[]", "", "command"),
        (TASK + "env={NUM=1}", "", "env"),
        (TASK + 'secrets="SECRET"', "", "secrets"),
        (TASK + 'volumes=[{type="bucket",source="x",mount_path="relative"}]', "", "mount_path"),
        (TASK + 'flavors=["a"]', "", "conflicts"),
        (TASK + "gpu=true", "", "constraints"),
        (TASK + "allow_low_first=1", "", "allow_low_first"),
        ("[jobs.x]\n" + IMAGE + "constraints={cpu=1}", "", "unknown keys"),
        ("[jobs.x]\n" + IMAGE + "min_vcpu=-2", "", "min_vcpu"),
        ("[jobs.x]\n" + IMAGE + "max_cost_hr=nan", "", "max_cost_hr"),
        ("[jobs.x]\n" + IMAGE + "min_vram_gb=1\ngpu=false", "", "conflicts"),
        ("[jobs.x]\n" + IMAGE + "flavors=[]", "", "flavors"),
        ("[jobs.x]\n" + IMAGE, "", "constraints"),
        ('[jobs.x]\nflavor="big"\nimage="ubuntu"', "", "command"),
    ],
)
def test_invalid(load, body, root, error):
    with pytest.raises(ValueError, match=error):
        load(body, root)


@pytest.mark.parametrize("group", ["", "x" * 47, "we_ird", "Bad", "two words", "a-"])
def test_invalid_group(tmp_path, group):
    path = tmp_path / "bad.toml"
    path.write_text(f'group="{group}"\n' + TASK)
    with pytest.raises(ValueError, match="group"):
        stack.load_stack(path)


def test_defaults_and_overrides(load):
    m = load(TASK).jobs["task"]
    assert not m.service and m.alias == "task" and not m.allow_low_first
    assert (m.scheduling_timeout, m.ready_timeout) == ("60s", 600)
    body = TASK + 'scheduling_timeout="12s"\nready_timeout="1h"'
    cfg = load(body, 'scheduling_timeout="30s"\nready_timeout="4m"')
    assert cfg.jobs["task"].ready_timeout == 3600
    assert cfg.jobs["task"].scheduling_timeout == "12s"
    m = load(body, scheduling_timeout="10s", ready_timeout="1.5m").jobs["task"]
    assert (m.scheduling_timeout, m.ready_timeout) == ("10s", 90)


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("min_vram_gb=24\nmin_vcpu=8\nmax_cost_hr=1.2", ["a10g", "l4"]),
        ("constraints={gpu=true,min_vcpu=9}", ["a10g", "h200"]),
        ("gpu=false\nmin_vcpu=4", ["big"]),
        ('flavors=["l4","a10g","t4"]', ["a10g", "t4", "l4"]),
        ('flavor="l4"\nfallback_flavors=["t4"]', ["t4", "l4"]),
        ('fallback_flavors=["l4"]', ["l4"]),
        ('flavors=["l4","t4"]\nallow_low_first=true', ["l4", "t4"]),
        ("gpu=true\nallow_low_first=true", ["l4", "t4", "a10g", "h200"]),
    ],
)
def test_choices(load, spec, expected):
    cfg = load("[jobs.worker]\n" + IMAGE + spec)
    (p,) = stack.plan(cfg, CATALOG)
    assert [h.name for h in p.choices] == expected
    assert p.skipped == (["l4"] if len(expected) > 1 and expected[-1] == "l4" else [])


@pytest.mark.parametrize("spec", ["gpu=true\nmax_cost_hr=0.01", 'flavor="missing"'])
def test_unavailable_spec(load, spec):
    with pytest.raises(ValueError, match="worker"):
        stack.plan(load("[jobs.worker]\n" + IMAGE + spec), CATALOG)


def test_priority_and_dag(load):
    body = TASK + "".join(
        f'[jobs.{name}]\nrole="service"\nflavor="{f}"\n' + IMAGE
        for name, f in [("fast", "h200"), ("wide", "big"), ("tiny", "cpu-basic"), ("rare", "l4")]
    )
    body += 'depends_on=["tiny"]'

    def order(auto):
        return [p.member.name for p in stack.plan(load(body, f"auto_order={auto}"), CATALOG)]

    assert order("true") == ["tiny", "rare", "wide", "fast", "task"]
    assert order("false") == ["task", "fast", "wide", "tiny", "rare"]


def test_cycle(load):
    with pytest.raises(ValueError, match="cycle"):
        stack.plan(load(TASK + 'depends_on=["web"]\n' + SERVICE + 'depends_on=["task"]'), CATALOG)


def info(jid, stage, message="", secs=None, **kwargs):
    return JobInfo(
        id=jid,
        owner=dict(name="org", id="1", type="org"),
        status=dict(stage=stage, message=message),
        durations=dict(runningSecs=secs),
        **kwargs,
    )


class Hub:
    """Each submission consumes a sequence of inspect responses, repeating its last one."""

    def __init__(self, *sequences):
        self.sequences = list(sequences)
        self.states = {}
        self.calls = []
        self.cancelled = []
        self.events = []

    def launch(self, method, kwargs):
        inspect.signature(method).bind(None, **kwargs)
        self.calls.append(kwargs)
        jid = str(len(self.calls))
        self.events.append(f"launch {jid}")
        self.states[jid] = list(self.sequences.pop(0))
        return info(jid, "SCHEDULING")

    def run_job(self, **kwargs):
        return self.launch(HfApi.run_job, kwargs)

    def run_uv_job(self, **kwargs):
        return self.launch(HfApi.run_uv_job, kwargs)

    def inspect_job(self, *, job_id, namespace):
        assert namespace == "org"
        seq = self.states[job_id]
        result = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(result, BaseException):
            raise result
        self.events.append(f"{job_id} {result.status.stage}")
        return result

    def cancel_job(self, *, job_id, namespace):
        assert namespace == "org"
        self.cancelled.append(job_id)
        self.states[job_id] = [info(job_id, "CANCELED", secs=60)]

    def fetch_job_logs(self, *, job_id, namespace, follow):
        assert follow and namespace == "org" and threading.current_thread().daemon
        yield "booting"
        self.events.append(f"{job_id} match")
        yield "READY 42"


def run(api, cfg, **kwargs):
    stack.up(api, cfg, stack.plan(cfg, CATALOG), **kwargs)


def test_staging_native_swap_and_receipt(load, capsys):
    cfg = load(
        SERVICE
        + 'fallback_flavors=["t4"]\nready_log="READY [0-9]+"\nalias="server"\n'
        + TASK
        + 'depends_on=["web"]'
    )
    api = Hub(
        [info("1", "SCHEDULING"), info("1", "ERROR", "Scheduling timed out")],
        [info("2", "RUNNING")],
        [info("3", "COMPLETED", secs=120)],
    )
    run(api, cfg)
    first, second, last = api.calls
    assert first["scheduling_timeout"] == "60s"
    assert "scheduling_timeout" not in second and "scheduling_timeout" not in last
    assert second["network_aliases"] == ["server"]
    assert second["network_group"] == "test" and second["namespace"] == "org"
    assert second["labels"] == {"jobsx_stack": "test", "jobsx_member": "web"}
    assert second["env"] == {"JOB_FLAVOR": "t4", "JOB_ALIAS": "server"}
    assert api.events.index("2 match") < api.events.index("launch 3")
    assert api.cancelled == ["2"]
    out = capsys.readouterr().out
    assert "Total ~$0.0140" in out and "a10g ERROR" in out


def test_uv_task_native_swap(load, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("KEY", "hidden")
    (tmp_path / "work.py").write_text("print(1)")
    cfg = load(
        """[jobs.worker]
script="work.py"
script_args=["--count","3"]
dependencies=["requests"]
flavors=["a10g","t4"]
timeout="3m"
secrets=["KEY"]
env={VERBOSE="1"}
volumes=[{type="bucket",source="org/test",mount_path="/data",read_only=true}]
""",
        scheduling_timeout="15s",
    )
    api = Hub([info("1", "CANCELED", "scheduling_timeout")], [info("2", "COMPLETED", secs=10)])
    run(api, cfg)
    first, second = api.calls
    assert first["script"] == str(tmp_path / "work.py") and first["script_args"] == ["--count", "3"]
    assert first["dependencies"] == ["requests"] and first["timeout"] == "3m"
    assert first["env"]["VERBOSE"] == "1" and first["secrets"] == {"KEY": "hidden"}
    assert first["volumes"][0].to_dict()["mountPath"] == "/data"
    assert first["scheduling_timeout"] == "15s" and "scheduling_timeout" not in second
    assert "hidden" not in capsys.readouterr().out


def test_missing_secret_preflight(load, monkeypatch):
    monkeypatch.delenv("MISSING", raising=False)
    api = Hub()
    with pytest.raises(ValueError, match="MISSING"):
        run(api, load(SERVICE + TASK + 'secrets=["MISSING"]'))
    assert not api.calls


@pytest.mark.parametrize("stage", ["ERROR", "DELETED", "CANCELED", "COMPLETED", None])
def test_silent_log_stream_bounded(load, stage):
    cfg = load(SERVICE + 'ready_log="never"\nready_timeout="0.08s"')
    seq = [info("1", "RUNNING")]
    if stage:
        seq.append(info("1", stage))
    api = Hub(seq)
    release = threading.Event()

    def silent(**kwargs):
        release.wait(3)
        return []

    api.fetch_job_logs = silent
    start = time.monotonic()
    try:
        with pytest.raises(RuntimeError if stage else TimeoutError, match=stage or "ready_log"):
            run(api, cfg)
        assert time.monotonic() - start < 1
        assert api.cancelled == ([] if stage else ["1"])
    finally:
        release.set()


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(stack, "time", clock)
    return clock


def test_scheduling_deadline(load, clock):
    class Stuck(Hub):
        def inspect_job(self, **kwargs):
            clock.now += 5
            return super().inspect_job(**kwargs)

    api = Stuck([info("1", "SCHEDULING")])
    with pytest.raises(TimeoutError, match="scheduling_timeout waiting for RUNNING"):
        run(api, load(SERVICE, scheduling_timeout="5s", ready_timeout="0.02s"))
    assert api.cancelled == ["1"]
    assert api.events.count("1 SCHEDULING") == 3  # 5s native timeout + 10s grace


def test_scheduling_grace_then_full_readiness_window(load, clock):
    class Delayed(Hub):
        def inspect_job(self, **kwargs):
            clock.now += 3
            return super().inspect_job(**kwargs)

    api = Delayed(
        [info("1", "SCHEDULING"), info("1", "ERROR", "Scheduling timed out")],
        [info("2", "SCHEDULING"), info("2", "RUNNING")],
    )
    cfg = load(SERVICE + 'fallback_flavors=["big"]', scheduling_timeout="5s", ready_timeout="1s")
    run(api, cfg)
    assert [c["flavor"] for c in api.calls] == ["a10g", "big"]
    assert api.cancelled == ["2"]


@pytest.mark.parametrize("msg", ["inference timeout", "scheduling permission denied", "OOM"])
def test_no_swap_on_workload_failure(load, msg):
    api = Hub([info("1", "ERROR", msg)])
    with pytest.raises(RuntimeError, match=msg):
        run(api, load(SERVICE + 'fallback_flavors=["t4"]'))
    assert len(api.calls) == 1


def test_peer_failure_stops_unfinished_tasks(load):
    api = Hub([info("1", "RUNNING")], [info("2", "RUNNING")], [info("3", "ERROR")])
    with pytest.raises(RuntimeError, match="ERROR"):
        run(api, load(SERVICE + TASK + TASK.replace("task", "other")))
    assert api.cancelled == ["2", "1"]


def test_dead_service_aborts_tasks(load):
    api = Hub([info("1", "RUNNING"), info("1", "ERROR")], [info("2", "RUNNING")])
    with pytest.raises(RuntimeError, match="ERROR"):
        run(api, load(SERVICE + TASK))
    assert api.cancelled == ["2"]


@pytest.mark.parametrize("error", [KeyboardInterrupt(), OSError("missing")])
def test_inspection_error_still_cancels(load, error):
    api = Hub([info("1", "RUNNING")], [error])
    with pytest.raises(type(error)):
        run(api, load(SERVICE + TASK))
    assert api.cancelled == ["2", "1"]


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_interrupt_during_submission_and_again_in_cleanup(load, sig):
    old = signal.getsignal(sig)

    class Interrupted(Hub):
        def run_job(self, **kwargs):
            result = super().run_job(**kwargs)
            if result.id == "2":
                signal.raise_signal(sig)
                signal.raise_signal(signal.SIGINT)
            return result

        interrupted_cancel = False

        def cancel_job(self, **kwargs):
            if not self.interrupted_cancel:
                self.interrupted_cancel = True
                signal.raise_signal(signal.SIGINT)
            super().cancel_job(**kwargs)

    api = Interrupted([info("1", "RUNNING")], [info("2", "RUNNING")])
    with pytest.raises(KeyboardInterrupt):
        run(api, load(SERVICE + TASK), detach=True)
    assert api.cancelled == ["2", "1"] and signal.getsignal(sig) == old


def test_detached_after_readiness(load, capsys):
    api = Hub([info("1", "RUNNING")], [info("2", "SCHEDULING")])
    run(api, load(SERVICE + 'ready_log="READY"\n' + TASK), detach=True)
    assert api.events.index("1 match") < api.events.index("launch 2")
    assert not api.cancelled and "2 SCHEDULING" not in api.events
    output = capsys.readouterr().out
    assert "hf jobsx down test --namespace org" in output and "receipt" not in output


def test_detach_failure_cleans_up(load):
    api = Hub([info("1", "RUNNING")])

    def fail(**kwargs):
        raise OSError("submission error")

    api.run_uv_job = fail
    with pytest.raises(OSError):
        run(
            api,
            load(SERVICE + '[jobs.work]\nscript="https://example.org/a.py"\nflavor="big"'),
            detach=True,
        )
    assert api.cancelled == ["1"]


def test_cancel_failure_does_not_skip_rest():
    api = Hub()

    def cancel(*, job_id, namespace):
        api.cancelled.append(job_id)
        if job_id == "bad":
            raise OSError("connection lost")

    api.cancel_job = cancel
    with pytest.raises(RuntimeError, match="bad"):
        stack.cancel_jobs(api, "org", ["bad", "good"])
    assert api.cancelled == ["bad", "bad", "good"]


def test_log_reader_error_without_waiting_for_deadline(load):
    class FailedStream(Hub):
        def fetch_job_logs(self, **kwargs):
            raise OSError("disconnected")

    api = FailedStream([info("1", "RUNNING")])
    with pytest.raises(RuntimeError, match="disconnected"):
        run(api, load(SERVICE + 'ready_log="READY"\nready_timeout="1s"'))
    assert api.cancelled == ["1"]


def test_task_dependency_waits_for_running(load):
    api = Hub(
        [info("1", "SCHEDULING"), info("1", "RUNNING"), info("1", "COMPLETED")],
        [info("2", "COMPLETED")],
    )
    cfg = load(TASK + TASK.replace("task", "child") + 'depends_on=["task"]')
    run(api, cfg)
    assert api.events.index("1 RUNNING") < api.events.index("launch 2")
    assert not api.cancelled


def test_detach_swaps_before_handoff(load):
    api = Hub([info("1", "ERROR", "Timed out waiting for hardware")], [info("2", "SCHEDULING")])
    run(api, load(TASK + 'fallback_flavors=["big"]'), detach=True)
    assert [k["flavor"] for k in api.calls] == ["cpu-basic", "big"]
    assert not api.cancelled


def test_missing_local_script_rejected_before_services(load):
    api = Hub()
    with pytest.raises(ValueError, match="script not found"):
        run(api, load(SERVICE + '[jobs.work]\nscript="missing.py"\nflavor="big"'))
    assert not api.calls


def test_cancel_race_and_transient_failure():
    api = Hub()
    api.states = {"done": [info("done", "COMPLETED")], "busy": [info("busy", "RUNNING")]}
    attempts = []

    def flaky(job_id, namespace):
        attempts.append(job_id)
        if attempts.count(job_id) == 1:
            raise OSError

    api.cancel_job = flaky
    stack.cancel_jobs(api, "org", ["done", "busy"])
    assert attempts == ["done", "busy", "busy"]


def test_peak_rate_and_no_double_counting(load, capsys):
    cfg = load(SERVICE + 'fallback_flavors=["h200"]\n' + TASK)
    stack.show_plan(cfg, stack.plan(cfg, CATALOG))
    assert "~$1.260/hr" in capsys.readouterr().out


@pytest.mark.parametrize("absolute", [False, True])
def test_uv_image_and_local_script_outside_stack_dir(tmp_path, absolute):
    script = tmp_path / "work.py"
    script.write_text("print(1)")
    directory = tmp_path / "stacks"
    directory.mkdir()
    path = directory / "stack.toml"
    location = str(script) if absolute else "../work.py"
    path.write_text(
        'group="test"\nnamespace="org"\n[jobs.worker]\nflavor="cpu-basic"\n'
        f'script="{location}"\nimage="custom:uv"\nscript_args=["hello"]'
    )

    class UVHub(Hub):
        def run_job(self, **kwargs):
            pytest.fail("image must not select run_job when script is present")

    api = UVHub([info("1", "COMPLETED")])
    run(api, stack.load_stack(path))
    (call,) = api.calls
    assert call["image"] == "custom:uv" and call["script_args"] == ["hello"]
    assert stack.Path(call["script"]).resolve() == script


@pytest.mark.parametrize("key", [r"\u001b[2JFAKE", r"x\nnext", r"x\u007f", "two words"])
def test_reject_unsafe_job_name_even_with_alias(load, key):
    with pytest.raises(ValueError, match="invalid job name") as exc:
        load(f'[jobs."{key}"]\nalias="safe"\nflavor="big"\n' + IMAGE)
    assert str(exc.value).isprintable()


@pytest.mark.parametrize(
    "body",
    [
        "[jobs.limit]\n" + IMAGE + "max_cost_hr=" + "9" * 400,
        TASK + 'ready_log="' + "(" * 5000 + "a" + ")" * 5000 + '"',
    ],
)
def test_validation_wraps_numeric_and_regex_errors(load, body):
    with pytest.raises(ValueError, match=r"jobs\.(limit|task):"):
        load(body)


def test_cancel_recovery_interrupt_still_retries_and_reaches_peers():
    class Interrupted(Hub):
        def cancel_job(self, *, job_id, namespace):
            self.cancelled.append(job_id)
            if job_id == "bad":
                raise OSError("offline")

        def inspect_job(self, **kwargs):
            raise KeyboardInterrupt

    api = Interrupted()
    with pytest.raises(RuntimeError, match="bad"):
        stack.cancel_jobs(api, "org", ["bad", "good"])
    assert api.cancelled == ["bad", "bad", "good"]


def test_handlers_restored_before_teardown(load):
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    seen = []

    class Checked(Hub):
        def cancel_job(self, **kwargs):
            seen.append({sig: signal.getsignal(sig) for sig in saved})
            super().cancel_job(**kwargs)

    run(Checked([info("1", "RUNNING")]), load(SERVICE))
    assert seen == [saved]


@pytest.mark.parametrize("lagging", [False, True])
def test_completed_task_checks_history_once(load, lagging):
    release = threading.Event()
    history = []

    class Logs(Hub):
        def fetch_job_logs(self, *, job_id, namespace, follow):
            if follow:
                release.wait(2)
                return []
            assert threading.current_thread() is threading.main_thread()
            history.append((job_id, namespace))
            return iter(["starting", "READY 42"])

    seq = [info("1", "COMPLETED")]
    if lagging:
        seq.insert(0, info("1", "RUNNING"))
    api = Logs(seq)
    try:
        run(api, load(TASK + 'ready_log="READY [0-9]+"'))
    finally:
        release.set()
    assert history == [("1", "org")]
    assert not api.cancelled


def test_completed_task_without_ready_log_fails_closed(load):
    api = Hub([info("1", "RUNNING")], [info("2", "COMPLETED")])
    api.fetch_job_logs = lambda **kwargs: iter(["no match"])
    with pytest.raises(RuntimeError, match="COMPLETED without ready_log"):
        run(api, load(SERVICE + TASK + 'ready_log="READY"'))
    assert api.cancelled == ["1"]


@pytest.mark.parametrize("stage", ["ERROR", "CANCELED", "DELETED"])
def test_detach_checks_immediate_terminal_swap(load, stage, capsys):
    class Rejected(Hub):
        def run_job(self, **kwargs):
            result = super().run_job(**kwargs)
            if kwargs["flavor"] == "big":
                return info(result.id, stage, "rejected")
            return result

    api = Rejected([info("1", "RUNNING")], [info("2", "ERROR", "Scheduling timed out")], [])
    with pytest.raises(RuntimeError, match=stage):
        run(api, load(SERVICE + TASK + 'fallback_flavors=["big"]'), detach=True)
    assert api.cancelled == ["1"]
    assert "Detached." not in capsys.readouterr().out


def test_detach_output_failure_preserves_handoff(load, monkeypatch):
    original = builtins.print

    def announce(message, *args, **kwargs):
        if message.startswith("Detached."):
            raise BrokenPipeError
        original(message, *args, **kwargs)

    monkeypatch.setattr(builtins, "print", announce)
    api = Hub([info("1", "RUNNING")], [info("2", "SCHEDULING")])
    with pytest.raises(BrokenPipeError):
        run(api, load(SERVICE + TASK), detach=True)
    assert not api.cancelled


def test_elapsed_receipt_uses_running_until_cancel_and_launch_for_fast_task(load, clock, capsys):
    class Timed(Hub):
        def inspect_job(self, **kwargs):
            clock.now += 30
            return super().inspect_job(**kwargs)

        def cancel_job(self, *, job_id, namespace):
            self.states[job_id] = [info(job_id, "CANCELED")]

    # Service starts at 30s, task launches then too. Both end at 90s.
    # The final receipt inspection at 120s must not inflate either duration.
    api = Timed([info("1", "RUNNING")], [info("2", "COMPLETED")])
    run(api, load(SERVICE + TASK))
    out = capsys.readouterr().out
    assert "CANCELED 60s ~$0.0200" in out
    assert "COMPLETED 60s ~$0.0010" in out
    assert "Total ~$0.0210" in out
