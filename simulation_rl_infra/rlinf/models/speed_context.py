"""Track native Actor offsets on executed simulation time, including bootstrap calls.

Context rows are [stream, env, episode, elapsed_control_steps]. Repeated inference
for the same observation never advances time. Environment resets start at zero.
"""
from __future__ import annotations

import torch


class OffsetHistory:
    def __init__(self, chunk):
        self.chunk = chunk
        self.history = {}

    def _rows(self, context):
        rows = torch.as_tensor(context).cpu()
        if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype != torch.int64:
            raise ValueError("speed_context must be int64 (B,4)")
        return rows.tolist()

    def before(self, context, mode):
        offsets = []
        for stream, env, episode, tick in self._rows(context):
            records = self.history.get((mode, stream, env, episode), {})
            if tick == 0:
                off = torch.zeros(12)
            elif tick in records:
                off = records[tick][0]
            else:
                candidates = [t for t in records if 0 < tick - t <= self.chunk]
                if not candidates:
                    raise RuntimeError("missing executed offset history; reset environment before resuming Speed rollout")
                start = max(candidates)
                off = records[start][1][tick - start - 1]
            offsets.append(off)
        return torch.stack(offsets)

    def record(self, context, mode, initial, profile):
        for row, off, offsets in zip(self._rows(context), initial, profile):
            stream, env, episode, tick = row
            key = (mode, stream, env, episode)
            records = self.history.setdefault(key, {})
            records[tick] = (off.detach().float().cpu().clone(), offsets.detach().float().cpu().clone())
            # Keep prior decisions for delayed value/bootstrap inference.
            for old_tick in sorted(records)[:-4]:
                del records[old_tick]
            for old_key in list(self.history):
                if old_key[:3] == key[:3] and old_key[3] < episode - 1:
                    del self.history[old_key]


def install_speed_context_transport():
    """Preserve project metadata through RLinf's fixed observation-key filter."""
    from rlinf.data.schema.embodied_types import EnvOutput

    original = EnvOutput.prepare_observations
    if getattr(original, "_simrl_speed_context", False):
        return

    def prepare(self, obs):
        result = original(self, obs)
        if "speed_context" in obs:
            result["speed_context"] = obs["speed_context"]
        return result

    prepare._simrl_speed_context = True
    EnvOutput.prepare_observations = prepare
