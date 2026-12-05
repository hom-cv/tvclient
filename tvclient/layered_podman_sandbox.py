"""Local filesystem checkpoints using Podman's shared image layers.

Base-image layers are task setup. Per-checkpoint accounting charges every layer
beyond that base plus the saved inspect/config and handle metadata. Shared
non-base layers can be charged more than once: this is conservative logical
cache space, not measured physical disk usage or RAM. Running restores keep
engine references; retired images are reclaimed after their last container exits.
"""
import json
from uuid import uuid4

from tvclient.podman_sandbox import PodmanSandbox, _LIVE_ID, _SNAPSHOT_ID


class LayeredPodmanSandbox(PodmanSandbox):
    def _metadata(self, env_id=None):
        return self.snapshot_directory / f"{env_id or self.env_id}.layer.json"

    async def _inspect(self, image):
        _, raw, _ = await self._podman("image", "inspect", image)
        return json.loads(raw)[0]

    def _save(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        partial = path.with_name(path.name + f".{uuid4().hex}.partial")
        try:
            partial.write_text(json.dumps(data, sort_keys=True) + "\n")
            partial.chmod(0o600)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)

    async def estimate_snapshot_size_bytes(self):
        _, raw, _ = await self._podman("container", "inspect", "--size", self.env_id)
        current = json.loads(raw)[0]
        image = await self._inspect(current["Image"])
        base = await self._inspect(self.task_images[self.task_name][0])
        inherited = max(0, image["Size"] - base["Size"])
        # Writable-layer bytes plus tar/config overhead; actual size is checked
        # atomically at commit. SizeRw is an estimate, not an exact reservation.
        return inherited + 2 * max(0, current["SizeRw"]) + 2**20

    async def fork(self):
        if self.env_id is None or not _LIVE_ID.fullmatch(self.env_id):
            raise ValueError("Expected a live sandbox")
        handle = type(self)(self.task_name, f"tvcache-snapshot-{uuid4().hex}")
        tag = f"localhost/{handle.env_id}:checkpoint"
        base = await self._inspect(self.task_images[self.task_name][0])
        _, root_mtime, _ = await self._podman("exec", self.env_id, "stat", "--format=%y", "/")
        try:
            _, image_id, _ = await self._podman("commit", "--pause=true", "--format=oci", "--quiet", self.env_id, tag)
            image = await self._inspect(image_id.strip())
            base_layers = base["RootFS"]["Layers"]
            if image["RootFS"]["Layers"][:len(base_layers)] != base_layers:
                raise ValueError("Checkpoint does not share the pinned task base layers")
            self._save(handle._metadata(), {"backend": "podman_layers_v1", "task": self.task_name,
                "image_id": image["Id"], "tag": tag, "base_image_id": base["Id"],
                "root_mtime": root_mtime.strip(),
                "layer_bytes": max(0, image["Size"] - base["Size"]),
                "image_metadata": image})
        except BaseException:
            await self._podman("rmi", "--ignore", tag, check=False)
            handle._metadata().unlink(missing_ok=True)
            raise
        return handle

    def get_snapshot_size_bytes(self):
        if self.env_id is None or not _SNAPSHOT_ID.fullmatch(self.env_id):
            return None
        path = self._metadata()
        data = json.loads(path.read_text())
        return data["layer_bytes"] + path.stat().st_size

    async def start(self):
        if self.env_id is None:
            await super().start()
            return
        if _LIVE_ID.fullmatch(self.env_id):
            return
        data = json.loads(self._metadata().read_text())
        base = await self._inspect(self.task_images[self.task_name][0])
        if data["task"] != self.task_name or data["base_image_id"] != base["Id"]:
            raise ValueError("Checkpoint task/base image mismatch")
        name = f"tvcache-restored-{uuid4().hex}"
        try:
            # No archive import: the engine already owns the immutable layers.
            await self._podman("run", "--detach", "--pull=never", f"--network={self.network}",
                "--image-volume=ignore", "--stop-timeout=0", "--name", name,
                "--workdir", self.task_images[self.task_name][1], "--entrypoint", "/bin/sh",
                data["image_id"], "-c", "exec sleep 2147483647")
            await self._podman("exec", "--user", "0", name, "touch", "-m", "--date", data["root_mtime"], "/")
            self._save(self._metadata(name), {"image_id": data["image_id"]})
        except BaseException:
            await self._podman("rm", "--force", "--ignore", name, check=False)
            raise
        self.env_id = name

    async def reclaim_retired(self):
        # Never force-delete an image: that could remove another rollout's container.
        while True:
            reclaimed = False
            for path in list(self.snapshot_directory.glob("tvcache-snapshot-*.reclaim.json")):
                try:
                    data = json.loads(path.read_text())
                except FileNotFoundError:
                    continue
                code, _, _ = await self._podman("rmi", "--ignore", data["tag"], check=False)
                if code == 0:
                    path.unlink(missing_ok=True)
                    reclaimed = True
            if not reclaimed:
                break

    async def stop(self):
        if self.env_id is None:
            return
        if _SNAPSHOT_ID.fullmatch(self.env_id):
            path = self._metadata()
            retired = path.with_name(path.name.replace(".layer.json", ".reclaim.json"))
            if path.exists():
                path.replace(retired)
        else:
            await self._podman("rm", "--force", "--ignore", self.env_id)
            self._metadata().unlink(missing_ok=True)
        self.env_id = None
        await self.reclaim_retired()
