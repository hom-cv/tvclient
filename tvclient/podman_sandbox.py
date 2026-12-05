"""Podman sandbox for filesystem state in single-host shell workloads."""

import asyncio
from contextlib import suppress
import json
from pathlib import Path
import re
from typing import ClassVar, Mapping
from uuid import uuid4

from tvclient.sandbox import Sandbox
from tvclient.tool_call import TestToolCall, ToolCall

_LIVE_ID = re.compile(r"tvcache-(live|restored)-[0-9a-f]{32}")
_SNAPSHOT_ID = re.compile(r"tvcache-snapshot-[0-9a-f]{32}")


class ShellToolCall(ToolCall):
    def __init__(self, command: str) -> None:
        self.command = command

    def to_dict(self) -> dict:
        return {"command": self.command}


class PodmanSandbox(Sandbox):
    """Save an immutable root filesystem archive and import it for each restore.

    Configure task_images with pinned local images and in-container working
    directories. Use the same task IDs and settings on all workers on the host.
    """

    task_images: ClassVar[Mapping[str, tuple[str, str]]]
    snapshot_directory: ClassVar[Path]
    task_verifiers: ClassVar[Mapping[str, str]] = {}
    network: ClassVar[str] = "none"
    podman_command: ClassVar[tuple[str, ...]] = ("podman",)
    shell_command: ClassVar[tuple[str, ...]] = ("/bin/bash", "-o", "pipefail", "-c")
    tool_timeout_seconds: ClassVar[float | None] = None
    verifier_timeout_seconds: ClassVar[Mapping[str, float]] = {}
    # Optional task setup: engine-created root timestamps otherwise vary on
    # every boot, despite using the same immutable task image.
    initial_root_mtime: ClassVar[str | None] = None

    def __init__(self, task_name: str, env_id: str | None = None) -> None:
        super().__init__(task_name, env_id)
        if env_id is not None and not (_LIVE_ID.fullmatch(env_id) or _SNAPSHOT_ID.fullmatch(env_id)):
            raise ValueError("Invalid Podman sandbox handle")

    async def _podman(self, *arguments: str, check: bool = True) -> tuple[int, str, str]:
        process = await asyncio.create_subprocess_exec(
            *self.podman_command, "--log-level=error", *arguments,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.communicate()
            raise
        output = stdout.decode(errors="replace")
        error = stderr.decode(errors="replace")
        if check and process.returncode != 0:
            raise RuntimeError(f"Podman {arguments[0]} failed ({process.returncode})\n{error.strip()}")
        return process.returncode, output, error

    def _archive(self) -> Path:
        if self.env_id is None or _SNAPSHOT_ID.fullmatch(self.env_id) is None:
            raise ValueError("Expected a cold snapshot handle")
        return self.snapshot_directory / f"{self.env_id}.tar"

    async def start(self) -> None:
        if self.env_id is not None and _LIVE_ID.fullmatch(self.env_id):
            return

        image, workdir = self.task_images[self.task_name]
        restored = self.env_id is not None
        root_mtime = self.initial_root_mtime
        kind = "restored" if restored else "live"
        name = f"tvcache-{kind}-{uuid4().hex}"
        runtime = []
        imported_image = None
        try:
            if restored:
                archive = self._archive()
                if not archive.is_file():
                    raise FileNotFoundError(archive)
                metadata = archive.with_suffix(".json")
                if metadata.exists():
                    root_mtime = json.loads(metadata.read_text())["root_mtime"]
                _, inspection, _ = await self._podman("image", "inspect", image)
                config = json.loads(inspection)[0]["Config"]
                for variable in config.get("Env") or ():
                    runtime.extend(("--env", variable))
                if config.get("User"):
                    runtime.extend(("--user", config["User"]))
                imported_image = f"localhost/{name}:snapshot"
                await self._podman("import", "--quiet", str(archive), imported_image)
                image = imported_image

            await self._podman(
                "run", "--detach", "--pull=never", f"--network={self.network}",
                "--image-volume=ignore", "--stop-timeout=0",
                "--name", name, "--workdir", workdir, "--entrypoint", "/bin/sh",
                *runtime, image, "-c", "exec sleep 2147483647",
            )
            if root_mtime is not None:
                # Container creation mutates /. Restore this metadata after
                # the engine has finished adding its runtime files.
                await self._podman("exec", "--user", "0", name, "touch", "-m", "--date", root_mtime, "/")
        except (Exception, asyncio.CancelledError):
            await self._podman("rm", "--force", "--ignore", name, check=False)
            if imported_image is not None:
                await self._podman("rmi", imported_image, check=False)
            raise
        self.env_id = name

    async def estimate_snapshot_size_bytes(self) -> int:
        _, raw, _ = await self._podman("container", "inspect", "--size", self.env_id)
        info = json.loads(raw)[0]
        # Export adds tar headers; reserve headroom and recheck actual bytes on commit.
        return int(info["SizeRootFs"] * 1.1) + 2**20

    async def fork(self) -> "PodmanSandbox":
        if self.env_id is None or _LIVE_ID.fullmatch(self.env_id) is None:
            raise ValueError("Expected a running sandbox")
        handle = type(self)(self.task_name, f"tvcache-snapshot-{uuid4().hex}")
        archive = handle._archive()
        archive.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        partial = archive.with_suffix(".partial")
        partial.touch(mode=0o600, exist_ok=False)
        metadata = archive.with_suffix(".json")
        try:
            _, root_mtime, _ = await self._podman("exec", self.env_id, "stat", "--format=%y", "/")
            await self._podman("export", "--output", str(partial), self.env_id)
            metadata.write_text(json.dumps({"root_mtime": root_mtime.strip()}) + "\n")
            metadata.chmod(0o600)
            partial.replace(archive)
        except BaseException:
            metadata.unlink(missing_ok=True)
            raise
        finally:
            partial.unlink(missing_ok=True)
        return handle

    def get_snapshot_size_bytes(self) -> int | None:
        if self.env_id is None or _SNAPSHOT_ID.fullmatch(self.env_id) is None:
            return None
        archive = self._archive()
        metadata = archive.with_suffix(".json")
        return archive.stat().st_size + (metadata.stat().st_size if metadata.exists() else 0)

    async def execute_result(self, tool_call: ToolCall) -> tuple[int, str, str]:
        if self.env_id is None or _LIVE_ID.fullmatch(self.env_id) is None:
            raise ValueError("Expected a running sandbox")
        if isinstance(tool_call, TestToolCall):
            command = self.task_verifiers[self.task_name]
        elif isinstance(tool_call, ShellToolCall):
            command = tool_call.command
        else:
            raise TypeError("Expected a ShellToolCall or TestToolCall")
        timeout = (self.verifier_timeout_seconds.get(self.task_name)
                   if isinstance(tool_call, TestToolCall) else self.tool_timeout_seconds)
        runner = (("timeout", "--kill-after=1s", f"{timeout}s") if timeout is not None else ())
        return await self._podman(
            "exec", self.env_id, *runner, *self.shell_command, command, check=False,
        )

    async def execute(self, tool_call: ToolCall) -> str:
        status, stdout, stderr = await self.execute_result(tool_call)
        if status:
            return f"Failed to execute (exit {status})\n{stdout}{stderr}"
        return stdout + stderr

    async def stop(self) -> None:
        if self.env_id is None:
            return
        if _SNAPSHOT_ID.fullmatch(self.env_id):
            archive = self._archive()
            archive.unlink(missing_ok=True)
            archive.with_suffix(".json").unlink(missing_ok=True)
        else:
            await self._podman("rm", "--force", "--ignore", self.env_id)
            if self.env_id.startswith("tvcache-restored-"):
                await self._podman("rmi", "--ignore", f"localhost/{self.env_id}:snapshot")
        self.env_id = None
