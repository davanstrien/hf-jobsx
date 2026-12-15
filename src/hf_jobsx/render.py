"""Alternate-screen jobs monitor with inline logs, sparklines and drill-back."""

from __future__ import annotations

import os
import re
import select
import shutil
import signal
import sys
import termios
import threading
import time
import tty
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from hf_jobsx.fake import is_fake_enabled
from hf_jobsx.metrics import MetricsFanIn, MonitorState, accrued_cost, to_sparkline
from hf_jobsx.selectors import fmt_duration, job_name, stage_str

if TYPE_CHECKING:
    from hf_jobsx.jobs_client import JobsClient

CLEAR_SCREEN = "\x1b[2J"
HOME = "\x1b[H"  # cursor to top-left (row 1, col 1)
ALT_SCREEN_ON = "\x1b[?1049h"
ALT_SCREEN_OFF = "\x1b[?1049l"
RULE = "─"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _visible_len(s: str) -> int:
    """Display width of a string, ignoring ANSI color escapes."""
    return len(_ANSI_RE.sub("", s))


def _fit(s: str, width: int) -> str:
    """Hard-trim a line to exactly `width` display columns (ANSI-aware).

    Guarantees no line can ever exceed terminal width → no autowrap → each logical
    line is always exactly one physical row. This makes the full-screen redraw safe.
    """
    # Walk the string accumulating visible columns; stop at width.
    out: list[str] = []
    visible = 0
    i = 0
    while i < len(s):
        m = _ANSI_RE.match(s, i)
        if m:
            out.append(m.group(0))  # keep escape, costs no display columns
            i = m.end()
            continue
        if visible >= width:
            break
        out.append(s[i])
        visible += 1
        i += 1
    return "".join(out)


@contextmanager
def _cbreak():
    """Put stdin in cbreak mode (read single keystrokes, no echo, no line buffering).

    Restores original termios on exit. Used for clickthrough key handling in top.
    No-op (yields False) when stdin isn't a TTY (e.g. piped) so top still renders.
    """
    if not sys.stdin.isatty():
        yield False
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield True
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _read_key(timeout: float = 0.0) -> str | None:
    """Read one keystroke if available within `timeout` seconds. None if nothing.

    Lowercases letters; maps all four arrows to vim-style nav, Enter, Esc. Must be in _cbreak().
    Bare Esc (no sequence following) quits; unknown escape sequences are IGNORED (not quit).
    """
    rlist, _, _ = select.select([sys.stdin], [], [], timeout)
    if not rlist:
        return None
    ch = os.read(sys.stdin.fileno(), 1).decode(errors="replace")
    if ch == "\x1b":
        # Bare Esc (nothing following) = quit. Otherwise it's an escape sequence.
        seq = ch
        for _ in range(2):
            if not select.select([sys.stdin], [], [], 0.04)[0]:
                return "esc" if seq == ch else "ignore"
            seq += os.read(sys.stdin.fileno(), 1).decode(errors="replace")
        # All four arrows → nav. Unknown sequences (PgUp, Home, etc.) → ignored, not quit.
        return {"\x1b[A": "k", "\x1b[B": "j", "\x1b[C": "j", "\x1b[D": "k"}.get(seq, "ignore")
    if ch in ("\r", "\n"):
        return "enter"  # cbreak keeps ICRNL on, so Enter arrives as \n, not \r
    return ch.lower()


def _redraw(lines: list[str], *, width: int) -> None:
    """Repaint from the top left, hard-fitting each row to avoid autowrap."""
    body = "\r\n".join(_fit(line, width) + RESET for line in lines)
    sys.stdout.write(CLEAR_SCREEN + HOME + body)
    sys.stdout.flush()


# ANSI colors (basic 8 — portable, no truecolor needed)
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"

STAGE_GLYPH = {
    "RUNNING": f"{GREEN}●{RESET}",
    "SCHEDULING": f"{YELLOW}○{RESET}",
    "ERROR": f"{RED}✕{RESET}",
    "CANCELED": f"{DIM}■{RESET}",
    "COMPLETED": f"{DIM}✓{RESET}",
    "DELETED": f"{DIM}🗑{RESET}",
}


def _sparkline_color(latest: float | None, stage: str) -> str:
    """Color a sparkline: red if 0% while RUNNING (stall), yellow if >85%, else green."""
    if stage == "RUNNING" and (latest is None or latest <= 0.5):
        return RED
    if latest is not None and latest > 85:
        return YELLOW
    return GREEN


def _sparks(ring, stage):
    for attr in ("cpu_pct", "gpu_pct", "net_bps"):
        value = getattr(ring[-1], attr) if ring else None
        color = GREEN if attr == "net_bps" else _sparkline_color(value, stage)
        yield f"{color}{to_sparkline(ring, attr)}{RESET}"


def _truncate(s: str, width: int) -> str:
    """Ellipsize a string to width (handles ANSI-stripped display width)."""
    if len(s) <= width:
        return s
    if width <= 1:
        return s[:width]
    return s[: width - 1] + "…"


# --------------------------------------------------------------------------- #
# Rendering (pure-ish: state snapshot → list[str] lines)
# --------------------------------------------------------------------------- #


def _cost_str(cost: float | None) -> str:
    # ~ prefix signals this is an ESTIMATE (running_secs × unit price), not billing.
    if cost is None:
        return "—"
    if cost < 0.01:
        return f"~${cost:.3f}"
    return f"~${cost:.2f}"


def _clean_log_line(line: str) -> str:
    """Strip ANSI + collapse whitespace from a log line for inline display."""
    line = " ".join(_ANSI_RE.sub("", line).split())
    return "".join(c for c in line if c.isprintable())


def render_lines(
    snap: dict[str, Any],
    *,
    limit: int,
    width: int,
    selected: int | None = None,
    pending_ssh: bool = False,
) -> list[str]:
    """Render the full table as a list of display lines. Caller prints + clears.

    selected: if set, the row at that index is marked with ▶ (the clickthrough cursor).
    pending_ssh: True after pressing 's' (next Enter drills into ssh instead of logs).
    """
    jobs = snap["jobs"][:limit]
    rings = snap["rings"]
    tails = snap["tail_logs"]
    pricing = snap["pricing"]
    action_hint = "ssh" if pending_ssh else "logs"  # defined before loop (footer uses it)

    n_running = sum(1 for j in snap["jobs"] if stage_str(j) == "RUNNING")
    n_error = sum(1 for j in snap["jobs"] if stage_str(j) == "ERROR")

    lines: list[str] = []
    title = f"{BOLD} HF Jobs{RESET}"
    status = f"{n_running} running" + (f" / {RED}{n_error} error{RESET}" if n_error else "")
    # Right-align status using VISIBLE width (ANSI escapes consume 0 columns) so the
    # error count's red codes don't misalign the text.
    pad = max(0, width - len(" HF Jobs") - _visible_len(status))
    lines.append(title + " " * pad + status)
    lines.append(RULE * width)

    show_cost = width >= 96
    show_log = width >= 82
    header = f"     {DIM}{'cpu':^8} {'gpu':^8} {'net':^8}  {'id':<10} {'job':<16} st {'run':>5}"
    if show_cost:
        header += f" {'~cost':>6}"
    if show_log:
        header += "  last log"
    header += RESET
    lines.append(header)

    for i, job in enumerate(jobs):
        jid = job.id[:8]
        name = job_name(job)
        if (
            len(name) > 16
            and "/" in name
            and (
                getattr(job, "network", None)
                or (getattr(job, "labels", None) or {}).get("jobsx_stack")
            )
        ):
            group, alias = name.split("/", 1)
            name = f"{_truncate(group, 7)}/{_truncate(alias, 8)}"
        name = _truncate(name, 16)
        stage = stage_str(job)
        glyph = STAGE_GLYPH.get(stage, DIM + "·" + RESET)
        run = fmt_duration(job)
        ring = rings.get(job.id, [])
        cpu, gpu, net = _sparks(ring, stage)
        cost = _cost_str(accrued_cost(job, pricing))
        cost_col = f" {cost:>6}" if show_cost else ""
        index = snap.get("indices", {}).get(job.id, i)
        marker = f"{BOLD}▶{RESET}" if i == selected else " "
        row = (
            f"{marker}{DIM}@{index:<2}{RESET} {cpu} {gpu} {net}  {jid:<10} "
            f"{name:<16} {glyph} {run:>5}{cost_col}"
        )
        if show_log:
            log = _clean_log_line(tails.get(job.id, "")) or "(no logs yet)"
            row += "  " + _truncate(log, max(0, width - _visible_len(row) - 2))
        lines.append(row)

    if not jobs:
        lines.append(f" {DIM}no jobs found{RESET}")

    lines.append(RULE * width)
    hint = (
        f" {DIM}enter {action_hint}  ·  s ssh  ·  ↑/↓ or j/k move  ·  q quit   "
        f"·   hf jobsx logs -f @N to follow a job's stream{RESET}"
    )
    lines.append(hint)
    return lines


def _refresh_jobs_loop(
    client: JobsClient, state: MonitorState, stop: threading.Event, interval: float
) -> None:
    """Periodically refresh the jobs list + pricing."""
    while not stop.wait(interval):
        try:
            state.set_pricing(client.hardware_pricing())
        except Exception:
            pass
        try:
            jobs = client.list_jobs()
            state.set_jobs(jobs)
        except Exception:
            pass


def _poll_logs_loop(
    client: JobsClient, state: MonitorState, stop: threading.Event, interval: float
) -> None:
    """Periodically fetch tail logs. RUNNING every interval; ERROR once (frozen logs)."""
    fetched_terminal: set[str] = set()
    while not stop.wait(interval):
        snap_jobs = state.job_list()
        active = [j for j in snap_jobs if stage_str(j) in {"RUNNING", "ERROR"}]
        for job in active:
            if stop.is_set():
                return
            # ERROR jobs: fetch once (logs are frozen), then never again.
            if stage_str(job) == "ERROR":
                if job.id in fetched_terminal:
                    continue
                fetched_terminal.add(job.id)
            try:
                lines = list(client.fetch_logs(job.id, follow=False, tail=3))
                if lines:
                    state.set_tail(job.id, lines[-1])
            except Exception:
                pass


def run_top(
    *, client: JobsClient, refresh: float = 0.75, limit: int = 12, running_only: bool = True
) -> None:
    """Frame loop: stream metrics into ring buffers + poll tail logs + render.

    running_only: hide non-running jobs (a monitor is for active work). --all shows all.
    Keys (when stdin is a TTY): j/k or arrows move, Enter → logs, s → ssh, q/Esc quit.
    After a drill, the native view runs as a SUBPROCESS; on exit control returns here.
    Refuses to start if stdout isn't a TTY (would otherwise emit infinite escapes).
    """
    if not sys.stdout.isatty():
        print(f"{RED}jobsx: top requires a terminal (stdout is not a tty).{RESET}", file=sys.stderr)
        return
    state = MonitorState()
    stop = threading.Event()

    jobs = client.list_jobs()
    state.set_jobs(jobs)
    try:
        state.set_pricing(client.hardware_pricing())
    except Exception:
        pass

    # Start metrics fan-in for RUNNING jobs
    running_ids = [j.id for j in jobs if stage_str(j) == "RUNNING"]
    fanin = MetricsFanIn(client, state)
    if running_ids:
        fanin.start(running_ids)

    # Background refreshers
    refresher = threading.Thread(
        target=_refresh_jobs_loop,
        args=(client, state, stop, 10.0),
        daemon=True,
        name="jobs-refresher",
    )
    refresher.start()
    log_poller = threading.Thread(
        target=_poll_logs_loop, args=(client, state, stop, 2.0), daemon=True, name="log-poller"
    )
    log_poller.start()

    _prev_sigterm = signal.signal(signal.SIGTERM, lambda *_: raise_kbint())
    try:
        # Outer loop: each iteration is one monitor session. A drill returns here, so
        # the user navigates BACK to the monitor after viewing logs/ssh (back-nav).
        while True:
            drill = _monitor_session(
                state=state,
                fanin=fanin,
                refresh=refresh,
                limit=limit,
                running_only=running_only,
            )
            if drill is None:
                break  # user quit (q/Esc/Ctrl-C)
            # Terminal already restored by _monitor_session's finally. Run native as a
            # subprocess so when it exits we regain control and re-enter the monitor.
            _drill_subprocess(drill[0], drill[1], client=client)
    finally:
        stop.set()
        fanin.stop()
        signal.signal(signal.SIGTERM, _prev_sigterm)  # restore default handler
    print(f"{DIM}jobsx: stopped{RESET}")


def raise_kbint() -> None:
    """SIGTERM → KeyboardInterrupt, so terminal-restoration finally blocks run."""
    raise KeyboardInterrupt


def _monitor_session(
    *,
    state: MonitorState,
    fanin: MetricsFanIn,
    refresh: float,
    limit: int,
    running_only: bool,
) -> list[str] | None:
    """One alt-screen monitor session. Returns ['logs'|'ssh', job_id] on drill, None on quit."""
    selected = 0
    pending_ssh = False

    sys.stdout.write(f"{ALT_SCREEN_ON}\x1b[?25l")
    sys.stdout.flush()
    try:
        with _cbreak() as interactive:
            while True:
                width = shutil.get_terminal_size().columns
                snap = state.snapshot()
                if running_only:
                    snap["indices"] = {j.id: i for i, j in enumerate(snap["jobs"])}
                    snap["jobs"] = [j for j in snap["jobs"] if stage_str(j) == "RUNNING"]
                n_displayed = min(len(snap["jobs"]), limit)
                # Clamp selected each frame: jobs vanish from the running-only view as they
                # complete, so `selected` can point past the end → IndexError on Enter.
                if n_displayed:
                    selected = min(selected, n_displayed - 1)
                lines = render_lines(
                    snap, limit=limit, width=width, selected=selected, pending_ssh=pending_ssh
                )
                _redraw(lines, width=width)

                if interactive:
                    key = _read_key(timeout=refresh)
                    if key in ("q", "esc"):
                        return None
                    elif key == "j" and n_displayed:
                        selected = min(selected + 1, n_displayed - 1)
                    elif key == "k" and n_displayed:
                        selected = max(selected - 1, 0)
                    elif key == "s":
                        pending_ssh = True
                    elif key == "enter" and n_displayed:
                        job = snap["jobs"][selected]
                        return ["ssh" if pending_ssh else "logs", job.id]
                else:
                    time.sleep(refresh)

                fanin.start([j.id for j in snap["jobs"] if stage_str(j) == "RUNNING"])
    except KeyboardInterrupt:
        return None  # Ctrl-C quits the monitor
    finally:
        # GUARANTEED terminal restoration before a drill subprocess takes over the tty.
        sys.stdout.write(f"\x1b[?25h{ALT_SCREEN_OFF}")
        sys.stdout.flush()


def _drill_subprocess(action: str, job_id: str, *, client: JobsClient) -> None:
    """Run native `hf jobs <action> <id>` as a subprocess.

    Returns when the child exits (Ctrl-C on the logs, or the stream ends), so the
    monitor resumes. Swallows the parent's SIGINT that Ctrl-C also delivers to us —
    that ended the child, not a request to quit jobsx.
    """
    import subprocess

    if is_fake_enabled():
        return
    ns = getattr(client, "namespace", None)
    tok = getattr(client, "token", None)
    argv = ["jobs", action, job_id]
    if ns:
        argv += ["--namespace", ns]
    if action == "logs":
        argv.append("-f")
    hf = shutil.which("hf")
    cmd = [hf] if hf else [sys.executable, "-m", "huggingface_hub.cli.hf"]
    try:
        subprocess.run([*cmd, *argv], env={**os.environ, "HF_TOKEN": tok} if tok else None)
    except KeyboardInterrupt:
        pass  # child got Ctrl-C; we resume the monitor, not quit
