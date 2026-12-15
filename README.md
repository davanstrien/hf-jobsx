# hf-jobsx

Run [one GPU service and one CPU client](examples/cpu-gpu-stack.toml) from a single
TOML file. The GPU serves a model with vLLM. Once the API is ready, the CPU job
sends a prompt to `http://model:8000` and prints the reply. When the client exits,
jobsx stops the service and prints a cost estimate.

Use Python 3.11+ and a current `hf` CLI. The checkout pins `huggingface-hub`
2.7.0 for network groups, hardware availability and scheduling timeouts. For
single scripts with a `[tool.hf-jobs]` header, use native `hf jobs uv run`.

## Preview a stack

From a checkout, preview the CPU and GPU jobs
with synthetic hardware and prices. This works without credentials.

```sh
HF_JOBSX_FAKE=1 uv run hf-jobsx plan examples/cpu-gpu-stack.toml
HF_JOBSX_FAKE=1 uv run hf-jobsx top
```

For an installed extension, use `hf jobsx` in place of `uv run hf-jobsx`.
Install the published version with `hf extensions install davanstrien/hf-jobsx`.
Use the checkout to try unreleased changes.

Both commands below query the live hardware catalog and submit zero jobs.

```sh
hf jobsx plan examples/cpu-gpu-stack.toml
hf jobsx up examples/cpu-gpu-stack.toml --dry-run
```

The plan lists each primary flavor, low-availability choices moved to the end,
and the remaining fallbacks in order. Peak hourly cost assumes all primaries run
together. A fallback can change the rate. Estimates use the Hub's per-minute
`unit_cost_usd` and reported running time. When a duration is missing, the
receipt estimates elapsed time from the first observed `RUNNING` state, or
from launch if the job finished between polls. Check Hub billing for actual charges.

## Run and stop

**Running `up` without `--dry-run` starts paid compute.** Choose a unique
group for each run. The example uses one L4 or A10G at a time.

```sh
hf jobsx up examples/cpu-gpu-stack.toml --scheduling-timeout 90s --ready-timeout 10m
```

The default foreground run monitors the tasks together. A failed job, Ctrl-C
or SIGTERM triggers cleanup of all unfinished submissions. The receipt includes
failed attempts. A stack of only services
is torn down after readiness unless detached.

For a background run, use this sequence instead.

```sh
hf jobsx up examples/cpu-gpu-stack.toml --detach
hf jobsx resolve @group=cpu-gpu-demo
hf jobsx down cpu-gpu-demo
```

Detach waits for services and any required fallback decisions, prints job IDs,
then hands cleanup to you. `down` asks before cancelling **every** running or
scheduling job with that network group or `jobsx_stack` label in the namespace.
Pass `--namespace ORG` for an organization and `--yes` to skip the prompt.
Use `down` to recover after a lost connection or a killed client.

For a larger workload, the [Iconclass stack](examples/het-vllm-stack.toml)
starts an L4 or A10G verifier before an H200 generator. A CPU task sends the
same painting to both models to propose and check subject classifications.

## Stack format

```toml
group = "example"
auto_order = true
scheduling_timeout = "60s"
ready_timeout = "10m"

[jobs.api]
role = "service"
alias = "web"
flavor = "cpu-basic"
fallback_flavors = ["cpu-upgrade"]
image = "python:3.12-slim"
command = ["python", "-u", "-m", "http.server", "8000"]
ready_log = "Serving HTTP"
timeout = "15m"

[jobs.client]
depends_on = ["api"]
constraints = { gpu = false, min_vcpu = 2, max_cost_hr = 1.00 }
script = "client.py"
script_args = ["http://web:8000"]
dependencies = ["httpx"]
timeout = "5m"
```

- `group` is required. Use lowercase letters, digits and internal hyphens,
  up to 46 characters. Optional `namespace` defaults to your account.
  Job names start with a letter, digit or underscore and may also contain
  periods and hyphens. Each job gets a unique DNS alias of up to 40 characters, defaulting to its name.
- `role` defaults to `task`. `depends_on` lists job names. A dependency is
  ready at `RUNNING`, or after its `ready_log` regex matches. If a task finishes
  before the live reader sees the match, jobsx checks its saved logs once.
- Among eligible jobs, services start first, then scarce hardware, then lower
  prices and fewer vCPUs. Services start one at a time. With `auto_order = false`,
  eligible jobs follow file order. Cycles and unknown keys are errors.
- Choose `flavor` with optional `fallback_flavors`, an ordered `flavors` list,
  or constraints. Constraints can also go directly in the job table. Use
  `gpu`, `min_vram_gb`, `min_vcpu` and `max_cost_hr`. Positive VRAM implies GPU,
  otherwise the default is CPU. Matches start with the cheapest. Set
  `allow_low_first = true` to keep the original order regardless of availability.
- Each attempt with a fallback gets a native `scheduling_timeout` (5s to 1d).
  A scheduling timeout before execution advances to the next flavor.
  While scheduling, jobsx allows an extra 10 seconds for the Hub to report
  the outcome. Each attempt gets its full `ready_timeout` from `RUNNING`. Set
  `timeout` to limit runtime on the Hub. Job settings override stack defaults,
  and CLI timeout options override both.
- Use `image` with a `command` array, or `script` with optional `image`,
  `script_args` and `dependencies`. Scripts run through `run_uv_job`. Use a
  URL, an absolute local path or a path relative to the TOML file, including
  `../`. Review stacks before running them. The Hub client can upload local
  scripts and files named in `script_args`.
- Both modes accept `env` as a string table. Jobs receive `JOB_ALIAS` and `JOB_FLAVOR`.
- Prefer `secrets = ["HF_TOKEN"]` to read names from the environment. The stored
  Hub login also works for `HF_TOKEN`. Keep secret values out of version control.
  Mount Hub volumes with e.g.
  `volumes = [{type="bucket", source="org/data", mount_path="/input", read_only=true}]`.

## Select and monitor

```sh
hf jobsx resolve @me
hf jobsx resolve @running @status=error
hf jobsx resolve @label=exp=baseline
hf jobsx logs -f @latest
hf jobsx wait @0 --timeout 5m
hf jobsx top --all
```

`@0` and `@latest` mean the newest job. `@N` indexes the entire namespace
even when `top` hides completed jobs. Positions can change as new jobs arrive.
Use a literal job ID to pin a target. `@label=key` tests label presence.
`logs`, `ssh`, `cancel`, `inspect`, `wait` and `rerun` require one match and
hand control to native `hf jobs`.

In `top`, use arrows or **j/k** to move, **Enter** for logs, **s** then
**Enter** for SSH, **Ctrl-C** to return and **q** to quit. Widen the terminal
to see the last log line and estimated cost. A dash means pricing or runtime
is unavailable.

## Development

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
