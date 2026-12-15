"""Validate a stack, choose hardware once, then supervise the submitted jobs."""

from __future__ import annotations

import math
import os
import re
import signal
import threading
import time
import tomllib
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import HfApi, JobInfo, get_token

from hf_jobsx.selectors import in_group, running_secs, stage_str

if TYPE_CHECKING:
    from huggingface_hub import JobHardwareInfo

_ROOT = set("group auto_order namespace scheduling_timeout ready_timeout jobs".split())
_LIMITS = {"min_vram_gb", "min_vcpu", "max_cost_hr", "gpu"}
_FIELDS = _LIMITS | set(
    "role alias depends_on flavor flavors fallback_flavors constraints allow_low_first "
    "image command script script_args dependencies env secrets volumes timeout "
    "scheduling_timeout ready_log ready_timeout".split()
)
_FAILED = {"ERROR", "CANCELED", "DELETED"}
_TERMINAL = _FAILED | {"COMPLETED"}
_SCHEDULING_GRACE = 10.0  # Allow the Hub to publish a native timeout before giving up.
_POLL = 1.0


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _table(value, keys, where):
    _check(isinstance(value, dict), f"{where} must be a table")
    unknown = value.keys() - keys
    _check(not unknown, f"{where}: unknown keys {', '.join(sorted(unknown))}")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _strings(value, key):
    _check(isinstance(value, list) and all(map(_text, value)), f"{key} must be a list of strings")
    return value


def _dns(value, key, limit):
    _check(
        _text(value)
        and len(value) <= limit
        and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", value),
        f"invalid {key} (use lowercase letters, digits and internal hyphens, max {limit})",
    )


def seconds(value, key):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", str(value))
    _check(match, f"invalid {key}: use seconds, m, h or d")
    n = float(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
    _check(math.isfinite(n) and n > 0, f"{key} must be positive")
    if key == "scheduling_timeout":
        _check(5 <= n <= 86400, "scheduling_timeout must be 5s to 1d")
    if key == "timeout":
        _check(n >= 1, "timeout must be at least 1s")
    return n


def _volume(data):
    from huggingface_hub import Volume

    _table(data, {"type", "source", "mount_path", "revision", "path", "read_only"}, "volume")
    _check(data.get("type") in ("bucket", "dataset", "space", "model"), "invalid volume type")
    _check(
        _text(data.get("source"))
        and _text(data.get("mount_path"))
        and data["mount_path"].startswith("/"),
        "volume needs source and absolute mount_path",
    )
    for key in ("revision", "path"):
        _check(key not in data or _text(data[key]), f"invalid volume {key}")
    _check(isinstance(data.get("read_only", False), bool), "invalid volume read_only")
    return Volume(**data)


@dataclass
class Member:
    name: str
    alias: str
    service: bool
    depends_on: list[str]
    flavors: list[str]
    constraints: dict
    allow_low_first: bool
    scheduling_timeout: str | int | float
    ready_timeout: float
    ready_log: re.Pattern | None
    kwargs: dict
    secrets: list[str] | dict[str, str]


def _member(name, job, root, directory):
    _table(job, _FIELDS, name)
    alias = job.get("alias", name)
    _dns(alias, "alias", 40)
    role = job.get("role", "task")
    _check(role in ("service", "task"), "role must be service or task")
    deps = _strings(job.get("depends_on", []), "depends_on")
    allow = job.get("allow_low_first", False)
    _check(isinstance(allow, bool), "allow_low_first must be boolean")

    limits = {k: job[k] for k in _LIMITS & job.keys()}
    if "constraints" in job:
        _check(not limits, "use flat or nested constraints")
        limits = job["constraints"]
        _table(limits, _LIMITS, "constraints")
        _check(limits, "empty constraints")
    for k, v in limits.items():
        if k == "gpu":
            _check(isinstance(v, bool), "gpu must be boolean")
        else:
            _check(type(v) in (float, int) and math.isfinite(v) and v >= 0, f"invalid {k}")
    _check(
        limits.get("gpu", True) or not limits.get("min_vram_gb"), "gpu=false conflicts with VRAM"
    )
    _check(
        not ("flavors" in job and ("flavor" in job or "fallback_flavors" in job)),
        "flavors conflicts with flavor/fallback_flavors",
    )
    flavors = _strings(job.get("flavors", job.get("fallback_flavors", [])), "flavors")
    if "flavor" in job:
        _check(_text(job["flavor"]), "invalid flavor")
        flavors = [job["flavor"], *flavors]
    _check(
        bool(flavors) != bool(limits)
        and not (limits and {"flavor", "flavors", "fallback_flavors"} & job.keys()),
        "specify either flavors or constraints",
    )
    _check(len(set(flavors)) == len(flavors), "repeated flavor")

    kwargs = {}
    if "script" in job:
        _check(
            _text(job["script"]) and "command" not in job,
            "script conflicts with command or is empty",
        )
        script = job["script"]
        if "://" not in script:
            script = str(directory / script)
        kwargs["script"] = script
        if "image" in job:
            _check(_text(job["image"]), "image must be a non-empty string")
            kwargs["image"] = job["image"]
        for key in ("script_args", "dependencies"):
            if key in job:
                kwargs[key] = _strings(job[key], key)
    else:
        _check(
            _text(job.get("image"))
            and job.get("command")
            and not {"script_args", "dependencies"} & job.keys(),
            "expected image + command or script",
        )
        kwargs.update(image=job["image"], command=_strings(job["command"], "command"))
    env, secrets = job.get("env", {}), job.get("secrets", [])
    if isinstance(secrets, list):
        _strings(secrets, "secrets")
    else:
        _check(
            isinstance(secrets, dict) and all(isinstance(v, str) for v in secrets.values()),
            "secrets must be names or a string table",
        )
    _check(
        isinstance(env, dict) and all(isinstance(v, str) for v in env.values()),
        "env must be a string table",
    )
    _check(
        all(re.fullmatch(r"[A-Za-z_]\w*", k) for k in [*env, *secrets]), "invalid env/secret name"
    )
    _check(not set(env).intersection(secrets), "duplicate env and secret name")
    _check(
        not ({"JOB_ALIAS", "JOB_FLAVOR"} & (set(env) | set(secrets))),
        "JOB_ALIAS and JOB_FLAVOR are reserved",
    )
    kwargs["env"] = env
    if "volumes" in job:
        _check(isinstance(job["volumes"], list), "volumes must be a list")
        kwargs["volumes"] = [_volume(v) for v in job["volumes"]]
    if "timeout" in job:
        seconds(job["timeout"], "timeout")
        kwargs["timeout"] = job["timeout"]
    sched = job.get("scheduling_timeout", root["scheduling_timeout"])
    seconds(sched, "scheduling_timeout")
    ready = seconds(job.get("ready_timeout", root["ready_timeout"]), "ready_timeout")
    pattern = None
    if "ready_log" in job:
        _check(_text(job["ready_log"]), "invalid ready_log")
        pattern = re.compile(job["ready_log"])
    return Member(
        name,
        alias,
        role == "service",
        deps,
        flavors,
        limits,
        allow,
        sched,
        ready,
        pattern,
        kwargs,
        secrets,
    )


@dataclass
class Stack:
    group: str
    namespace: str | None
    auto_order: bool
    jobs: dict[str, Member]


def load_stack(path: Path, *, scheduling_timeout=None, ready_timeout=None) -> Stack:
    with path.open("rb") as f:
        try:
            cfg = tomllib.load(f)
        except (OverflowError, RecursionError) as e:
            raise ValueError(f"invalid stack TOML: {e}") from e
    _table(cfg, _ROOT, "stack")
    _dns(cfg.get("group"), "group", 46)
    if "namespace" in cfg:
        _check(
            _text(cfg["namespace"]) and re.fullmatch(r"[\w.-]+", cfg["namespace"]),
            "invalid namespace",
        )
    _check(isinstance(cfg.get("auto_order", True), bool), "auto_order must be boolean")
    _check(isinstance(cfg.get("jobs"), dict) and cfg["jobs"], "expected [jobs.<name>] tables")
    for key, default in (("scheduling_timeout", "60s"), ("ready_timeout", "10m")):
        seconds(cfg.setdefault(key, default), key)
    jobs = {}
    aliases = set()
    for name in cfg["jobs"]:
        _check(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name), f"invalid job name {name!r}")
    for name, data in cfg["jobs"].items():
        try:
            member = _member(name, data, cfg, path.parent)
            _check(member.alias not in aliases, f"duplicate alias {member.alias}")
            aliases.add(member.alias)
            for dep in member.depends_on:
                _check(dep in cfg["jobs"], f"unknown dependency {dep}")
            if scheduling_timeout is not None:
                seconds(scheduling_timeout, "scheduling_timeout")
                member.scheduling_timeout = scheduling_timeout
            if ready_timeout is not None:
                member.ready_timeout = seconds(ready_timeout, "ready_timeout")
            jobs[name] = member
        except (ValueError, OverflowError, RecursionError, re.error) as e:
            raise ValueError(f"jobs.{name}: {e}") from e
    try:
        TopologicalSorter({n: m.depends_on for n, m in jobs.items()}).prepare()
    except CycleError as e:
        raise ValueError(f"dependency cycle: {' -> '.join(e.args[1])}") from e
    return Stack(cfg["group"], cfg.get("namespace"), cfg.get("auto_order", True), jobs)


def _number(value):
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    return float(match[0]) if match else 0


def _low(hw):
    return getattr(hw, "availability", None) != "available"


def _matches(hw, limits):
    gpu = getattr(hw, "accelerator", None)
    vram = limits.get("min_vram_gb", 0)
    return (
        bool(gpu) == limits.get("gpu", vram > 0)
        and _number(getattr(gpu, "vram", 0)) >= vram
        and _number(hw.cpu) >= limits.get("min_vcpu", 0)
        and hw.unit_cost_usd is not None
        and hw.unit_cost_usd * 60 <= limits.get("max_cost_hr", math.inf)
    )


@dataclass
class Planned:
    member: Member
    choices: list[JobHardwareInfo]
    skipped: list[str]


def choose(member: Member, hardware: dict[str, JobHardwareInfo]) -> Planned:
    if member.flavors:
        for name in member.flavors:
            _check(name in hardware, f"{member.name}: unknown flavor {name}")
        choices = [hardware[name] for name in member.flavors]
    else:
        choices = sorted(
            (h for h in hardware.values() if _matches(h, member.constraints)),
            key=lambda h: (h.unit_cost_usd, -_number(h.cpu), h.name),
        )
        _check(choices, f"{member.name}: no hardware matches constraints")
    _check(
        all(h.unit_cost_usd is not None for h in choices), f"{member.name}: missing hardware price"
    )
    skipped = []
    if not member.allow_low_first and any(not _low(h) for h in choices):
        skipped = [h.name for h in choices if _low(h)]
        choices.sort(key=_low)
    return Planned(member, choices, skipped)


def plan(stack: Stack, hardware: list[JobHardwareInfo]) -> list[Planned]:
    catalog = {h.name: h for h in hardware}
    pending = {n: choose(m, catalog) for n, m in stack.jobs.items()}

    def priority(item):
        if not stack.auto_order:
            return ()
        hw = item.choices[0]
        return (not item.member.service, not _low(hw), hw.unit_cost_usd, _number(hw.cpu))

    result = []
    while pending:
        ready = [p for p in pending.values() if not pending.keys() & p.member.depends_on]
        item = min(ready, key=priority)
        result.append(pending.pop(item.member.name))
    return result


def show_plan(stack, ordered):
    print(f"Launch order for {stack.group}")
    peak = 0
    for i, p in enumerate(ordered, 1):
        first, *rest = p.choices
        rate = first.unit_cost_usd * 60
        peak += rate
        role = "service" if p.member.service else "task"
        fallback = ", ".join(h.name for h in rest) or "-"
        skipped = ", ".join(p.skipped) or "-"
        print(
            f"{i}. {p.member.name} ({role}) {first.name} ${rate:.3f}/hr"
            f" | skipped low: {skipped} | fallbacks: {fallback}"
        )
    print(f"Peak at selected rates ~${peak:.3f}/hr")


def _secrets(member):
    if isinstance(member.secrets, dict):
        return member.secrets
    values = {}
    for key in member.secrets:
        value = os.getenv(key) or (get_token() if key == "HF_TOKEN" else None)
        _check(value is not None, f"{member.name}: missing secret {key}")
        values[key] = value
    return values


@dataclass
class Attempt:
    planned: Planned
    index: int
    info: JobInfo
    started_at: float
    scheduling_deadline: float
    ready_deadline: float | None = None
    ended_at: float | None = None
    ready: bool = False
    watching: bool = False
    matched: threading.Event = field(default_factory=threading.Event)
    log_error: Exception | None = None

    @property
    def deadline(self):
        return self.ready_deadline if self.ready_deadline is not None else self.scheduling_deadline

    def observe(self, stage: str):
        if stage == "RUNNING" and self.ready_deadline is None:
            self.started_at = time.monotonic()
            self.ready_deadline = self.started_at + self.planned.member.ready_timeout
        elif stage in _TERMINAL:
            self.ended_at = time.monotonic()

    @property
    def hw(self):
        return self.planned.choices[self.index]


def _scheduling_failure(info):
    message = (getattr(info.status, "message", None) or "").lower()
    return (
        ("schedul" in message or "waiting for hardware" in message)
        and re.search(r"time[ _-]?out|timed out|time limit exceeded|expir", message)
        and not getattr(info, "started_at", None)
        and not running_secs(info)
    )


def cancel_jobs(api, namespace, ids):
    """Attempt every cancellation even when a peer fails or finishes concurrently."""
    failed = []
    for jid in ids:
        try:
            api.cancel_job(job_id=jid, namespace=namespace)
        except (Exception, KeyboardInterrupt):
            try:
                if stage_str(api.inspect_job(job_id=jid, namespace=namespace)) in _TERMINAL:
                    continue
            except (Exception, KeyboardInterrupt):
                pass
            try:
                api.cancel_job(job_id=jid, namespace=namespace)
            except (Exception, KeyboardInterrupt) as e:
                failed.append(f"{jid}: {e}")
    if failed:
        raise RuntimeError("could not cancel " + ", ".join(failed))


def group_jobs(api, group, namespace):
    _dns(group, "group", 46)
    try:
        jobs = api.list_jobs(namespace=namespace, status=["RUNNING", "SCHEDULING"])
    except TypeError:  # Older clients do not have the status keyword.
        jobs = api.list_jobs(namespace=namespace)
    return [j for j in jobs if stage_str(j) in {"RUNNING", "SCHEDULING"} and in_group(j, group)]


class _Supervisor:
    def __init__(self, api: HfApi, stack: Stack):
        self.api = api
        self.stack = stack
        self.namespace = stack.namespace
        self.secrets = {name: _secrets(m) for name, m in stack.jobs.items()}
        for m in stack.jobs.values():
            script = m.kwargs.get("script")
            if script and "://" not in script and not Path(script).is_file():
                raise ValueError(f"{m.name}: script not found: {script}")
        self.current: dict[str, Attempt] = {}
        self.attempts: list[Attempt] = []
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.submitting = False
        self.interrupted = False

    def interrupt(self, *_):
        if self.interrupted:
            return
        self.interrupted = True
        if not self.submitting:
            raise KeyboardInterrupt

    def submit(self, planned: Planned, index: int = 0):
        member = planned.member
        hw = planned.choices[index]
        launch = self.api.run_uv_job if "script" in member.kwargs else self.api.run_job
        kwargs = dict(member.kwargs)
        kwargs["env"] = {**kwargs["env"], "JOB_ALIAS": member.alias, "JOB_FLAVOR": hw.name}
        if index + 1 < len(planned.choices):
            kwargs["scheduling_timeout"] = member.scheduling_timeout
        scheduling_seconds = seconds(member.scheduling_timeout, "scheduling_timeout")
        # Defer signals across submission and registration. Losing the returned ID leaks jobs.
        self.submitting = True
        try:
            info = launch(
                **kwargs,
                namespace=self.namespace,
                flavor=hw.name,
                network_group=self.stack.group,
                network_aliases=[member.alias],
                labels={"jobsx_stack": self.stack.group, "jobsx_member": member.name},
                secrets=self.secrets[member.name],
            )
            now = time.monotonic()
            attempt = Attempt(
                planned, index, info, now, now + scheduling_seconds + _SCHEDULING_GRACE
            )
            self.attempts.append(attempt)
            self.current[member.name] = attempt
        finally:
            self.submitting = False
        if self.interrupted:
            raise KeyboardInterrupt
        print(f"{member.name} {hw.name} {info.id}", flush=True)
        # Initial launches and fallback launches can both return a terminal result.
        stage = stage_str(info)
        if stage in _TERMINAL:
            self.poll(attempt)
        else:
            attempt.observe(stage)

    def watch(self, a: Attempt):
        # The SSE reader can block indefinitely. The supervisor owns the deadline.
        try:
            for line in self.api.fetch_job_logs(
                job_id=a.info.id, namespace=self.namespace, follow=True
            ):
                if self.stop.is_set():
                    return
                if a.planned.member.ready_log.search(line):
                    a.matched.set()
                    return
        except Exception as exc:
            a.log_error = exc
        finally:
            self.wake.set()

    def poll(self, a: Attempt):
        member = a.planned.member
        if stage_str(a.info) not in _TERMINAL:
            a.info = self.api.inspect_job(job_id=a.info.id, namespace=self.namespace)
        stage = stage_str(a.info)
        a.observe(stage)
        if stage in _TERMINAL:
            if stage == "COMPLETED" and not member.service:
                if member.ready_log and not a.matched.is_set():
                    # A short task can finish before the live reader even connects.
                    logs = self.api.fetch_job_logs(
                        job_id=a.info.id, namespace=self.namespace, follow=False
                    )
                    if any(member.ready_log.search(line) for line in logs):
                        a.matched.set()
                    if not a.matched.is_set():
                        raise RuntimeError(
                            f"{member.name} {a.info.id}: COMPLETED without ready_log"
                        )
                a.ready = True
                return
            if (
                stage in ("ERROR", "CANCELED")
                and a.ready_deadline is None
                and a.index + 1 < len(a.planned.choices)
                and _scheduling_failure(a.info)
            ):
                print(f"{member.name}: scheduling timeout on {a.hw.name}, trying next flavor")
                self.submit(a.planned, a.index + 1)
                return
            detail = getattr(a.info.status, "message", None) or ""
            raise RuntimeError(f"{member.name} {a.info.id}: {stage} {detail}")
        if a.ready:
            return
        if a.log_error:
            raise RuntimeError(f"{member.name}: ready_log stream failed: {a.log_error}")
        if time.monotonic() >= a.deadline:
            if a.ready_deadline is None:
                raise TimeoutError(f"{member.name}: scheduling_timeout waiting for RUNNING")
            raise TimeoutError(f"{member.name}: ready_timeout waiting for ready_log")
        if stage != "RUNNING":
            return
        if member.ready_log and not a.watching:
            a.watching = True
            threading.Thread(target=self.watch, args=(a,), daemon=True).start()
        if member.ready_log is None or a.matched.is_set():
            a.ready = True
            print(f"{member.name} ready", flush=True)

    def wait(self, done):
        while not done():
            for a in list(self.current.values()):
                if stage_str(a.info) != "COMPLETED" or not a.ready:
                    self.poll(a)
            if done():
                return
            pending = [a for a in self.current.values() if not a.ready]
            interval = min([_POLL, *(a.deadline - time.monotonic() for a in pending)])
            self.wake.wait(max(0, interval))
            self.wake.clear()

    def run(self, ordered, detach):
        for p in ordered:
            m = p.member
            self.wait(lambda: all(self.current[n].ready for n in m.depends_on))
            self.submit(p)
            if m.service:
                self.wait(lambda: self.current[m.name].ready)
        if detach:
            # Remain present to handle any native scheduling swaps before handoff.
            self.wait(
                lambda: all(
                    stage_str(a.info) not in _FAILED
                    and (
                        a.ready
                        or (
                            not a.planned.member.service
                            and not a.planned.member.ready_log
                            and a.index + 1 == len(a.planned.choices)
                        )
                    )
                    for a in self.current.values()
                )
            )
        else:
            self.wait(
                lambda: all(
                    a.planned.member.service or stage_str(a.info) == "COMPLETED" and a.ready
                    for a in self.current.values()
                )
            )

    def unfinished_ids(self):
        for a in reversed(self.attempts):
            if stage_str(a.info) not in _TERMINAL:
                a.ended_at = time.monotonic()
                yield a.info.id

    def receipt(self):
        print("Stack receipt (estimated)")
        total = 0.0
        for a in self.attempts:
            if stage_str(a.info) not in _TERMINAL:
                try:
                    a.info = self.api.inspect_job(job_id=a.info.id, namespace=self.namespace)
                except Exception:
                    pass
            secs = running_secs(a.info)
            if secs is None:
                end = a.ended_at if a.ended_at is not None else time.monotonic()
                secs = 0 if _scheduling_failure(a.info) else max(0, end - a.started_at)
            cost = secs * a.hw.unit_cost_usd / 60
            total += cost
            amount = f"{secs:g}s ~${cost:.4f}"
            print(f"{a.planned.member.name} {a.info.id} {a.hw.name} {stage_str(a.info)} {amount}")
        print(f"Total ~${total:.4f}")


def up(api: HfApi, stack: Stack, ordered: list[Planned], *, detach=False):
    supervisor = _Supervisor(api, stack)
    previous = {}
    handed_off = False
    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, supervisor.interrupt)
        supervisor.run(ordered, detach)
        if detach:
            handed_off = True
            ns = f" --namespace {stack.namespace}" if stack.namespace else ""
            print(f"Detached. Stop with hf jobsx down {stack.group}{ns}", flush=True)
    finally:
        # Restore the caller's interrupt behavior before potentially blocking Hub I/O.
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        supervisor.stop.set()
        if not handed_off:
            try:
                cancel_jobs(api, stack.namespace, supervisor.unfinished_ids())
            finally:
                supervisor.receipt()
