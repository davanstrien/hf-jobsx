"""Select targets here and let the native CLI handle job interaction."""

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from huggingface_hub import HfApi

from hf_jobsx import stack
from hf_jobsx.fake import fake_client, is_fake_enabled
from hf_jobsx.jobs_client import get_client
from hf_jobsx.selectors import format_line, require_single, resolve_indexed

app = typer.Typer(
    name="jobsx",
    help="Network stacks, selectors and monitoring for HF Jobs.",
    no_args_is_help=True,
    add_completion=False,
)
Namespace = Annotated[str | None, typer.Option("--namespace", "-n")]
Token = Annotated[str | None, typer.Option("--token", "-t")]
Selector = Annotated[str, typer.Argument(help="One job ID or selector, e.g. @latest.")]
Yes = Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation.")]


@contextmanager
def _errors():
    try:
        yield
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except Exception as e:
        typer.echo(f"jobsx: {e}", err=True)
        raise typer.Exit(1) from None


def _plan(path, scheduling_timeout=None, ready_timeout=None):
    cfg = stack.load_stack(path, scheduling_timeout=scheduling_timeout, ready_timeout=ready_timeout)
    if is_fake_enabled():
        typer.echo("Offline preview with synthetic hardware and prices")
        api = fake_client()
    else:
        api = HfApi()
    if not hasattr(api, "list_jobs_hardware"):
        raise ValueError("upgrade huggingface-hub for Jobs hardware and networking support")
    ordered = stack.plan(cfg, api.list_jobs_hardware())
    stack.show_plan(cfg, ordered)
    return api, cfg, ordered


@app.command()
def plan(file: Path):
    """Validate a TOML stack and show hardware choices and peak cost without launching."""
    with _errors():
        _plan(file)


@app.command()
def up(
    file: Path,
    detach: bool = False,
    dry_run: bool = False,
    scheduling_timeout: str | None = None,
    ready_timeout: str | None = None,
):
    """Start a stack. Wait for tasks and clean up unless detached."""
    with _errors():
        api, cfg, ordered = _plan(file, scheduling_timeout, ready_timeout)
        if dry_run:
            return
        if is_fake_enabled():
            raise ValueError("fake mode supports plan and up --dry-run only for stacks")
        stack.up(api, cfg, ordered, detach=detach)


@app.command()
def down(group: str, yes: Yes = False, namespace: Namespace = None):
    """Cancel active jobs in a network group or carrying its jobsx_stack label."""
    with _errors():
        if is_fake_enabled():
            raise ValueError("cannot cancel jobs in fake mode")
        api = HfApi()
        jobs = stack.group_jobs(api, group, namespace)
        if not jobs:
            typer.echo(f"No active jobs in {group}")
            return
        ids = [j.id for j in jobs]
        typer.echo(f"{group}: {' '.join(ids)}")
        if yes or typer.confirm(f"Cancel {len(ids)} jobs?", default=False):
            stack.cancel_jobs(api, namespace, ids)
            typer.echo(f"Cancelled {len(ids)} jobs")


@app.command()
def resolve(
    selector: Annotated[
        list[str],
        typer.Argument(
            help="@N, @latest, @status=…, @running, @label=…, @group=…, @me or job IDs."
        ),
    ],
    namespace: Namespace = None,
    token: Token = None,
):
    """Print matching jobs with their newest-first indexes."""
    with _errors():
        client = get_client(namespace=namespace, token=token)
        pairs = resolve_indexed(selector, client.list_jobs(), namespace=client.namespace)
        if not pairs:
            typer.echo("no jobs match.")
        for i, job in pairs:
            typer.echo(format_line(i, job))


def _native(command, selector, namespace, token, *extra, confirm=False):
    with _errors():
        client = get_client(namespace=namespace, token=token)
        job = require_single([selector], client.list_jobs(), namespace=client.namespace)
        if is_fake_enabled():
            raise ValueError("native commands are disabled in fake mode")
        if confirm and not typer.confirm(f"Cancel {job.id}?", default=False):
            return
        if token:
            os.environ["HF_TOKEN"] = token
        os.execvp("hf", ["hf", "jobs", command, job.id, "--namespace", client.namespace, *extra])


@app.command()
def logs(
    selector: Selector,
    follow: Annotated[bool, typer.Option("--follow", "-f")] = False,
    tail: int | None = None,
    namespace: Namespace = None,
    token: Token = None,
):
    """Read or follow logs."""
    args = ["-f"] if follow else []
    if tail is not None:
        args.extend(["--tail", str(tail)])
    _native("logs", selector, namespace, token, *args)


@app.command()
def ssh(selector: Selector, namespace: Namespace = None, token: Token = None):
    """SSH into a job."""
    _native("ssh", selector, namespace, token)


@app.command()
def cancel(selector: Selector, yes: Yes = False, namespace: Namespace = None, token: Token = None):
    """Cancel one job."""
    _native("cancel", selector, namespace, token, confirm=not yes)


@app.command()
def inspect(selector: Selector, namespace: Namespace = None, token: Token = None):
    """Show job details."""
    _native("inspect", selector, namespace, token)


@app.command()
def wait(
    selector: Selector, timeout: str | None = None, namespace: Namespace = None, token: Token = None
):
    """Wait for a job to finish."""
    _native("wait", selector, namespace, token, *(["--timeout", timeout] if timeout else []))


@app.command()
def rerun(
    selector: Selector,
    detach: Annotated[bool, typer.Option("--detach", "-d")] = False,
    namespace: Namespace = None,
    token: Token = None,
):
    """Launch a new job from an existing spec."""
    _native("rerun", selector, namespace, token, *(["--detach"] if detach else []))


@app.command()
def top(
    namespace: Namespace = None,
    refresh: Annotated[float, typer.Option(min=0.05)] = 0.75,
    limit: Annotated[int, typer.Option(min=1)] = 12,
    all_jobs: Annotated[bool, typer.Option("--all")] = False,
    token: Token = None,
):
    """Monitor running jobs. Enter opens logs, s then Enter opens SSH, q quits."""
    from hf_jobsx.render import run_top

    with _errors():
        run_top(
            client=get_client(namespace=namespace, token=token),
            refresh=refresh,
            limit=limit,
            running_only=not all_jobs,
        )
