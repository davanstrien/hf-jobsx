# AGENTS.md

Guidance for AI agents (and humans) working on `hf-jobsx`.

## What this is

A community [`hf` CLI extension](https://huggingface.co/docs/huggingface_hub/en/guides/cli-extensions) for [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs). Adds ergonomic layers over the native `hf jobs` surface (`huggingface-hub >= 1.0`, tested with `hf 2.7.0`):

- **Stacks (`plan`, `up`, `down`)** — run heterogeneous Jobs network groups (e.g. one GPU service + one CPU feeder) from a single TOML file, with live hardware availability filtering, cost/scarcity boot ordering, fallback flavors, bounded `ready_log` checks, signal-safe service teardown, and live-priced cost receipts.
- **Selectors** (`@N`, `@latest`, `@status=running`, `@label=exp`, `@group=<name>`, …) — address jobs without copying IDs, delegating `logs`/`ssh`/`cancel`/`inspect`/`wait`/`rerun` directly to native `hf jobs`.
- **`top`** — dense, Tufte-style live monitor (sparklines + inline tail-log + live hardware cost estimates + network-group display), with clickthrough into logs/ssh and back-navigation.

Installed as `hf extensions install davanstrien/hf-jobsx`; runs as `hf jobsx <cmd>` (extensions are top-level, not subcommands of `hf jobs`).

For single UV scripts with a `[tool.hf-jobs]` header, use native `hf jobs uv run` (graduated upstream; `runspec.py` removed in v0.2.0).

Full design notes: **[SPEC.md](SPEC.md)**.

## Commands

```bash
uv sync                                                                # install deps (Python 3.11+)
uv run pytest -q                                                       # tests (176, ~1s)
uv run ruff check . && uv run ruff format --check .                    # lint & format
uv run hf-jobsx --help                                                 # run locally

HF_JOBSX_FAKE=1 uv run hf-jobsx plan examples/cpu-gpu-stack.toml       # offline stack plan
HF_JOBSX_FAKE=1 uv run hf-jobsx top                                    # monitor with deterministic fake data
uv run hf-jobsx resolve @me                                            # against real jobs
```

Lint clean + tests green is the bar before committing.

## Architecture

```
src/hf_jobsx/
  cli.py         # typer app: plan/up/down, top, resolve, and native delegation (logs/ssh/cancel/inspect/wait/rerun)
  stack.py       # TOML stack loader/validator, live hardware resolution, DAG auto-ordering, supervisor, teardown, receipt
  selectors.py   # PURE: grammar + resolution (@N, @group=, predicates, literals) + safe display formatting
  jobs_client.py # thin wrapper around HfApi (lazy namespace, live hardware catalog, follow=True metrics SSE)
  metrics.py     # PURE core (parse_sample, sparkline, accrued_cost) + MetricsFanIn/MonitorState
  render.py      # top: render_lines + _redraw + _monitor_session + _drill_subprocess
  fake.py        # HF_JOBSX_FAKE=1 client (deterministic jobs, hardware catalog, and metrics sim)
```

**Design stance — dumb pipe, smart edges:** jobsx owns *stack orchestration, selection, and the monitor*. It **delegates depth to native** (`logs`/`ssh`/`cancel`/`inspect`/`wait`/`rerun` resolve a selector, then `os.execvp` into native `hf jobs`). Do not reimplement listing/running/SSH/log-rendering.

**Streaming done right:** `top` consumes `fetch_job_metrics(follow=True)` as an SSE stream into per-job ring buffers, restarting cleanly if a stream drops.

### Gotchas (learned the hard way)

- **`JobInfo`/`JobHardwareInfo` take camelCase kwargs** (`createdAt`, `dockerImage`, `prettyName`, `unitCostMicroUSD` — note exact `MicroUSD` casing). `parse_datetime` wants the `...Z` suffix, not isoformat's `+00:00`.
- **`flavor` / `status.stage` arrive as raw strings** from the real API, not enums. `selectors.stage_str()`/`flavor_str()` handle both.
- **Real `JobStage` members:** `COMPLETED, CANCELED, ERROR, DELETED, SCHEDULING, RUNNING`. There is **no `PENDING`**.
- **Server-side status filtering:** `group_jobs()` passes `status=["RUNNING", "SCHEDULING"]` to `api.list_jobs()` (with fallback for stubs) so `hf jobsx down` completes in `<1s` instead of paginating full job history.
- **Signal safety in `up`:** defer `SIGINT`/`SIGTERM` across `submit()` so returned job IDs are never lost before registration, then allow escalation on repeated signals during teardown so hung cancellations stay abortable.
- **Don't import from `huggingface_hub._jobs_api`** (private). Use top-level `huggingface_hub` exports only.

## Testing philosophy

Test the **pure core and supervisor state machine hard** (`stack`, `selectors`, `metrics`, `render`) using real `JobInfo`/`JobHardwareInfo` constructors and a deterministic fake API — never loose `MagicMock` strings.

## Open issues

- [ ] **Arrow-key navigation in `top` unreliable** in some terminals (`j`/`k` always work); `_read_key` reads 2 bytes after ESC.
- [ ] **Lockless reads of `state.jobs`** in `_poll_logs_loop` / `_maybe_start_new_streams` (document or route through lock for free-threading safety).
- [ ] **`_drill_subprocess` in fake mode** shells out to real `hf jobs logs <fake-id>` which 404s.

## Conventions

- Commit style: `feat(stack): …`, `fix(review): …`, `docs: …`.
- `~cost` is an estimate (runtime × live `unit_cost_usd`), NOT Hub billing. Keep the `~` prefix.
- Keep `uv.lock` pinned to public `https://pypi.org/simple` (`UV_NO_CONFIG=1 UV_DEFAULT_INDEX=https://pypi.org/simple uv lock`).
