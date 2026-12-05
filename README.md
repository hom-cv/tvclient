## Online snapshot strategy

Use `TvcacheToolExecutor(..., snapshot_strategy="reuse")` with a backend that implements `estimate_snapshot_size_bytes()` and reports the actual accounted snapshot size. The Rust server checks observed continuation reuse, creation and restore costs, then reserves budget before creation. Restores are used only if cheaper than rebuilding. All clients sharing a cache must use the updated server (protocol operation 11).

For terminal workloads, `tvclient.layered_podman_sandbox.LayeredPodmanSandbox` saves shared image layers and restores directly from the saved image. Configure the same task images and snapshot directory as `PodmanSandbox`. The archive backend and library's `adaptive` default remain available for compatibility. Layer accounting is logical bytes beyond the shared task base plus metadata, not physical storage or RAM. See [setup and exact snapshot rules](https://github.com/hom-cv/tvcache-rust/blob/cache-policy-baselines/analysis/pilot/SIMULATION.md).

# tvclient

`TvcacheToolExecutor(..., snapshots_enabled=False)` runs a result-only cache. `executor.test(history, cache_result=False)` runs an independent verifier and rebuilds any missing sandbox state first. Workloads can override `ToolCall.is_cacheable()` to exclude unsafe results. These options are shared with the corrected CPU replay.

Async Python client for the **TVCache** server. It caches and forks *stateful*
tool-call execution across agentic rollouts, so identical rollout prefixes run
once instead of once per rollout.

The cache key for a step is the **stateful chain** (the calls so far whose
`will_mutate_state()` is `True`) plus the current call. On a hit the executor
returns the stored result without touching a sandbox; on a miss it resumes from
the deepest cached sandbox (forking it) and executes only the missing suffix.

## Requirements

- Python `>= 3.10`
- A running TVCache server. Defaults to `127.0.0.1:7878` (start it with
  `cargo run` in the cache repo).

## Install

From the repo root:

```bash
pip install -e .        # or: uv pip install -e .
```

## Core model

- You implement two abstractions for your workload: a **`ToolCall`** (the unit
  of the cache key) and a **`Sandbox`** (where calls execute).
- You create **one `TvcacheToolExecutor` per rollout**. It owns one cache
  connection and at most one live sandbox.
- Each step you pass the **cumulative list** of calls to
  `lookup_or_execute(...)`. The executor filters stateless calls itself, don't
  pre-filter.
- Sandbox lifecycle: `fork()` snapshots the live sandbox into a **cold handle**;
  `start()` either boots a fresh sandbox or **restores a handle** into a new
  live one.

## 1. Implement a `ToolCall`

Override `to_dict()` (used to build the cache key). Override
`will_mutate_state()` to return `False` for read-only calls — they are looked up
against the stateful prefix but never extend the key.

```python
from tvclient import ToolCall


class CommandToolCall(ToolCall):
    def __init__(self, command: str, mutates: bool = True):
        self.command = command
        self.mutates = mutates

    def to_dict(self) -> dict:
        return {"command": self.command}

    def will_mutate_state(self) -> bool:
        return self.mutates
```

## 2. Implement a `Sandbox`

Construction conventions the executor relies on:

- `Env(task_name=...)` → a fresh sandbox; `start()` boots it.
- `Env(task_name=..., env_id=handle)` → attach to a snapshot handle;
  `start()` restores it into a live sandbox.

The cache only ever stores **cold snapshot handles** (`(await env.fork()).get_id()`).
`fork()` is non-destructive: the live sandbox keeps running.
To charge snapshot storage to the cache budget, record the stored byte size
in `fork()` and return it from `get_snapshot_size_bytes()` on the cold handle.
Backends with unknown sizes return `None` and incur the handle charge only.
The server must support sized inserts to accept a reported byte size.

```python
from tvclient import Sandbox, ToolCall


class MySandbox(Sandbox):
    async def start(self) -> None:
        """Boot a fresh sandbox (no env_id) or restore the attached snapshot."""
        if self.env_id is None:
            self.env_id = boot_new_sandbox()
        else:
            self.env_id = restore_snapshot(self.env_id)

    async def fork(self) -> "MySandbox":
        """Snapshot this live sandbox; return a cold handle (not running)."""
        handle = MySandbox(task_name=self.task_name)
        handle.env_id = snapshot(self.env_id)   # durable snapshot id
        return handle

    async def execute(self, tool_call: ToolCall) -> str:
        return run_in_sandbox(self.env_id, tool_call)

    async def stop(self) -> None:
        """Stop and delete this sandbox or snapshot."""
        delete_sandbox(self.env_id)
```

A sandbox-reported failure should be returned as a string starting with
`"Failed to execute"` — the executor keeps the rollout going but never caches
that result. Raising from `execute()` instead discards the sandbox.

## 3. Drive a rollout

Use the executor as an async context manager. Accumulate calls and call
`lookup_or_execute` each step with the full history so far; finish with `test()`,
which returns the (possibly cached) test result and stops the sandbox.

```python
import asyncio
from tvclient import TvcacheToolExecutor


async def run_rollout(task_id: str):
    history = []
    async with TvcacheToolExecutor(MySandbox, CommandToolCall, task_id) as ex:
        for command in ["ls", "edit file.py", "pytest"]:
            history.append(CommandToolCall(command))
            result = await ex.lookup_or_execute(history)
            print(result)

        return await ex.test(history)   # terminal: caches + stops the sandbox


asyncio.run(run_rollout("my-task"))
```

Useful options / methods:

- `TvcacheToolExecutor(env_class, tool_call_class, task_id, host=..., port=...)`
- `adaptive=True` (default) sizes the snapshot threshold from the server's
  fork-cost estimate; pass `adaptive=False, fixed_threshold_seconds=...` for a
  fixed threshold.
- `set_rollout_id(rollout_id)` — names the per-rollout debug log
  (`./rollouts/<id>.log`).
- `set_fork_bank(bank)` — see below.

## Optional: warm forks and eviction

**`ForkBank`** pre-forks warm roots and copies of the hottest cached sandboxes so
rollouts skip the synchronous fork. Refill it at iteration boundaries:

```python
from tvclient import ForkBank

bank = ForkBank(MySandbox, tasks=["my-task"])
await bank.warm_up()          # call before each training iteration
executor.set_fork_bank(bank)  # executor draws from the bank on a miss
```

**`SandboxManager`** is the single deletion loop and eviction entry point — run
**exactly one per server**:

```python
from tvclient import SandboxManager

manager = SandboxManager(MySandbox)
await manager.evict(limit=10)                          # mark least-useful sandboxes
await manager.run_drain_loop(interval_seconds=5, stop_event=stop)  # delete drained victims
```

## Public API

| Symbol | What it is |
| --- | --- |
| `TvcacheToolExecutor` | Per-rollout executor: `lookup_or_execute`, `test`. |
| `ToolCall` | Base class for a tool invocation (the cache-key unit). |
| `TestToolCall` | Terminal sentinel call whose cached value is the test result. |
| `Sandbox` | Base class for a sandbox: `start`/`fork`/`execute`/`stop`. |
| `ForkBank` / `AbstractForkGenerator` | Pre-forked warm sandboxes; `ROOT_ENV_ID` is the warm-root key. |
| `SandboxManager` | Single per-server eviction + deletion loop. |
| `TVCacheClient` / `FindResult` | Low-level typed async client for direct server access. |
| `FindResponse`, `InsertResult`, `SandboxCandidate`, `ReclaimableSandbox`, `SandboxEvictionRecord`, `TVCacheServerError` | Protocol/response types. |

## Podman filesystem snapshots

The included Podman backend runs shell calls in rootless Podman. Use a pinned
local image and a versioned task ID that identifies the initial state and
verifier. Configure the same mappings and snapshot directory for all workers
sharing that cache server. Run one `SandboxManager` for eviction cleanup.

```python
from pathlib import Path

from tvclient import TvcacheToolExecutor
from tvclient.podman_sandbox import PodmanSandbox, ShellToolCall


class ShellSandbox(PodmanSandbox):
    task_images = {"task-v1": ("localhost/task:version-1", "/app")}
    task_verifiers = {"task-v1": "/app/verify.sh"}
    snapshot_directory = Path("/path/to/tvcache-snapshots")


async def run():
    async with TvcacheToolExecutor(ShellSandbox, ShellToolCall, "task-v1") as executor:
        calls = [ShellToolCall("printf hello > output.txt")]
        await executor.lookup_or_execute(calls)
        return await executor.test(calls)
```

The backend exports each retained snapshot as a tar archive and reports its
byte length to TVCache. To resume, it imports the archive into a fresh
container. A small JSON sidecar preserves root-directory timestamps that the
container engine changes at startup; its bytes count toward the snapshot
size, and cleanup removes both files. `initial_root_mtime` optionally fixes
fresh-container root timestamps as part of a versioned task setup. Restores
use the saved timestamp, including changes made by tools.
The archive restores filesystem changes. Processes, sockets,
mounts, and interactive shell state stay outside this model. Containers
start with networking disabled by default. The workload owns image
preparation and controls which commands are safe to reuse.

The Podman smoke test creates a snapshot, restores it in a second rollout,
checks the continued state, and verifies archive deletion after eviction.
Run it against a dedicated, empty TVCache server with a local image that
contains `/bin/sh`, `cat`, `sleep`, and a writable `/tmp`.

```sh
python ../tvcache-rust/tests/test_podman_sandbox.py localhost/task:version-1
```

Add `--adaptive` to test the normal snapshot threshold with a 2.1 second CPU
wait. The default forces a snapshot for a short diagnostic. Neither test is
a policy benchmark.

`TvcacheToolExecutor(..., cache_enabled=False)` runs through the same sandbox
execution path without connecting to TVCache, inserting values, or creating
snapshots. Replay uses it for the cache-off baseline. An optional `client=`
accepts a normal `TVCacheClient` subclass for measurement. Configure
`PodmanSandbox.tool_timeout_seconds` and `verifier_timeout_seconds` when the
workload needs time limits; the timeout runs inside the container so stopping
the host CLI does not leave a timed-out shell executing in the sandbox.

`SandboxManager.pending_deletions` retains failed deletions for retry on the
next drain. Check that it is empty before declaring final cleanup complete.
