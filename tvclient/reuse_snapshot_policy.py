"""Thin adapter to the Rust planner shared by live execution and CPU replay."""
import math

class ReuseSnapshotPolicy:
    def __init__(self, client, task, create_seconds=1., restore_seconds=5., startup_seconds=1.):
        values = (create_seconds, restore_seconds, startup_seconds)
        if any(not math.isfinite(n) or n < 0 for n in values):
            raise ValueError("snapshot cost seeds must be finite and nonnegative")
        self.client, self.task = client, task
        self.seeds = dict(zip(("initial_create_us", "initial_restore_us", "initial_startup_us"),
                              (round(n*1e6) for n in values)))

    async def observe(self, rollout, path):
        return await self.client.snapshot_control("observe", task=self.task, rollout=rollout, path=path)

    async def report(self, kind, seconds, path=None):
        return await self.client.snapshot_control("report", task=self.task, kind=kind,
                                                  duration_us=max(0, round(seconds*1e6)), path=path or [])

    async def reserve(self, rollout, path, estimated_bytes):
        return await self.client.snapshot_control("reserve", task=self.task, rollout=rollout,
                                                  path=path, estimated_bytes=estimated_bytes, **self.seeds)

    async def choose_restore(self, path, live_depth, live_usable, snapshot_depth):
        seeds = {k:v for k,v in self.seeds.items() if k != "initial_create_us"}
        return await self.client.snapshot_control("restore", task=self.task, path=path,
            live_depth=live_depth, live_usable=live_usable, snapshot_depth=snapshot_depth, **seeds)
