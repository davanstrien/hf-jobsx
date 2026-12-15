"""Resolve selectors against a single newest-first jobs snapshot."""

from __future__ import annotations

import re

from huggingface_hub import JobInfo, JobStage

_STAGES = {s.value for s in JobStage}
_NAME_KEYS = ("name", "job", "job_name", "jobname", "run", "run_name", "exp", "experiment")


class SelectorError(ValueError):
    """Invalid, ambiguous or out-of-range selector."""


def index_jobs(jobs: list[JobInfo]) -> dict[int, JobInfo]:
    def created(job):
        return job.created_at.timestamp() if job.created_at else float("-inf")

    return dict(enumerate(sorted(jobs, key=created, reverse=True)))


def stage_str(job: JobInfo) -> str:
    stage = getattr(job.status, "stage", None)
    return str(getattr(stage, "value", stage) or "UNKNOWN").upper()


def flavor_str(job: JobInfo) -> str:
    return str(getattr(job.flavor, "value", job.flavor) or "-")


def display_name(job: JobInfo) -> str:
    return job.docker_image or job.space_id or job.id


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def running_secs(job: JobInfo) -> int | None:
    durations = getattr(job, "durations", None)
    secs = _field(durations, "running_secs")
    return _field(durations, "runningSecs") if secs is None else secs


def in_group(job: JobInfo, group: str) -> bool:
    network = getattr(job, "network", None)
    return group in (
        _field(network, "group"),
        (getattr(job, "labels", None) or {}).get("jobsx_stack"),
    )


def job_name(job: JobInfo) -> str:
    labels = {k.lower(): v for k, v in (getattr(job, "labels", None) or {}).items()}
    network = getattr(job, "network", None)
    group = _field(network, "group") or labels.get("jobsx_stack")
    if group:
        aliases = _field(network, "aliases")
        alias = aliases[0] if aliases else labels.get("jobsx_member") or labels.get("name")
        name = f"{group}/{alias or job.id[:8]}"
    else:
        name = next((labels[k] for k in _NAME_KEYS if labels.get(k)), display_name(job))
    # Both the monitor and resolve display names supplied by other users.
    return "".join(c for c in name if c.isprintable())


def fmt_duration(job: JobInfo) -> str:
    secs = running_secs(job)
    if secs is None:
        return "—"
    if secs < 60:
        return f"{secs}s"
    hours, minutes = divmod(secs // 60, 60)
    return f"{hours}h{minutes}m" if hours else f"{minutes}m"


def _matches(token: str, indexed: dict[int, JobInfo], namespace: str):
    pairs = indexed.items()
    if not token.startswith("@"):
        ns, _, jid = token.rpartition("/")
        if ns and ns != namespace:
            raise SelectorError(f"namespace mismatch: use --namespace {ns}")
        if not re.fullmatch("[0-9a-fA-F]{6,}", jid):
            raise SelectorError(f"unrecognized '{token}'. Use a job ID or an @selector")
        return [(i, j) for i, j in pairs if j.id == jid]

    body = token[1:].lower()
    if body == "latest" or body.isdecimal():
        n = 0 if body == "latest" else int(body)
        if n not in indexed:
            raise SelectorError(f"@{n} out of range (have {len(indexed)} jobs)")
        return [(n, indexed[n])]
    if body == "me":
        return pairs
    key, _, value = token[1:].partition("=")
    value = value.strip()
    if body == "running" or body.startswith("status="):
        stage = "RUNNING" if body == "running" else value.upper()
        if stage not in _STAGES:
            raise SelectorError(f"unknown status '{stage}'. Valid: {', '.join(sorted(_STAGES))}")
        return [(i, j) for i, j in pairs if stage_str(j) == stage]
    if key.lower() == "group" and value:
        return [(i, j) for i, j in pairs if in_group(j, value)]
    if key.lower() == "label" and value:
        label, equals, expected = value.partition("=")
        return [
            (i, j)
            for i, j in pairs
            if label.strip() in (getattr(j, "labels", None) or {})
            and (not equals or j.labels[label.strip()] == expected.strip())
        ]
    raise SelectorError(f"unrecognized selector '{token}'. See 'hf jobsx resolve --help'")


def resolve_indexed(
    specs: list[str], jobs: list[JobInfo], *, namespace: str
) -> list[tuple[int, JobInfo]]:
    """Preserve input order and resolve duplicates only once."""
    indexed = index_jobs(jobs)
    result = {}
    for spec in specs:
        for token in spec.split(","):
            for i, job in _matches(token.strip(), indexed, namespace):
                result.setdefault(job.id, (i, job))
    return list(result.values())


def resolve_selectors(specs: list[str], jobs: list[JobInfo], *, namespace: str) -> list[JobInfo]:
    return [job for _, job in resolve_indexed(specs, jobs, namespace=namespace)]


def require_single(specs: list[str], jobs: list[JobInfo], *, namespace: str) -> JobInfo:
    pairs = resolve_indexed(specs, jobs, namespace=namespace)
    if not pairs:
        raise SelectorError("no jobs match the selector")
    if len(pairs) > 1:
        lines = "\n".join(format_line(i, job) for i, job in pairs)
        raise SelectorError(f"selector matched {len(pairs)} jobs — narrow it with @N:\n{lines}")
    return pairs[0][1]


def format_line(index: int, job: JobInfo) -> str:
    return (
        f"@{index:<3} {job.id}  {stage_str(job):<10} {flavor_str(job):<14} "
        f"{fmt_duration(job):<6} {job_name(job)}"
    )
