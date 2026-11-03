#!/usr/bin/env python3
"""从 Robomimic BC ckpt 和/或 HDF5 导出 RSL actor 热启动包。

优先尝试映射 Robomimic actor MLP；失败则在同维 [256,128,64] 上对 HDF5 做监督克隆。
产出可供 launch_rsl_rl 经 SIMRL_BC_INIT 注入的 model_bc_init.pt。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn


def _mlp(obs_dim: int, act_dim: int, hidden: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    din = obs_dim
    for h in hidden:
        layers += [nn.Linear(din, h), nn.ELU()]
        din = h
    layers.append(nn.Linear(din, act_dim))
    return nn.Sequential(*layers)


def _load_hdf5(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    with h5py.File(path, "r") as f:
        for key in sorted(f["data"].keys()):
            if not key.startswith("demo_"):
                continue
            g = f["data"][key]
            xs.append(np.asarray(g["obs"]["policy"], dtype=np.float32))
            ys.append(np.asarray(g["actions"], dtype=np.float32))
    if not xs:
        raise ValueError(f"no demos in {path}")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _try_robomimic_mlp(ckpt: Path, obs_dim: int, act_dim: int, hidden: list[int]) -> nn.Sequential | None:
    try:
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.torch_utils as TorchUtils
    except Exception as exc:
        print(f"[export] robomimic unavailable: {exc}")
        return None
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=str(ckpt), device=device)
    # RolloutPolicy -> policy.policy (BC algo) -> nets
    algo = getattr(policy, "policy", policy)
    nets = getattr(algo, "nets", None)
    if nets is None:
        print("[export] robomimic policy has no nets; fall back to HDF5 clone")
        return None
    # 收集全部 Linear 权重，按顺序灌进我们的 MLP
    linears = [m for m in nets.modules() if isinstance(m, nn.Linear)]
    model = _mlp(obs_dim, act_dim, hidden)
    ours = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if len(linears) < len(ours):
        print(f"[export] robomimic Linear count {len(linears)} < {len(ours)}; HDF5 clone")
        return None
    # 取末尾 len(ours) 个 Linear（通常靠近 action head）
    src = linears[-len(ours) :]
    ok = True
    with torch.no_grad():
        for a, b in zip(ours, src):
            if a.weight.shape != b.weight.shape:
                ok = False
                break
            a.weight.copy_(b.weight.detach().cpu())
            if a.bias is not None and b.bias is not None:
                a.bias.copy_(b.bias.detach().cpu())
    if not ok:
        print("[export] robomimic Linear shapes mismatch; HDF5 clone")
        return None
    print("[export] mapped robomimic Linear weights into RSL-shaped MLP")
    return model


def _clone_hdf5(x: np.ndarray, y: np.ndarray, hidden: list[int], epochs: int, lr: float, device: str) -> nn.Sequential:
    obs_dim = int(x.shape[-1])
    act_dim = int(y.shape[-1])
    model = _mlp(obs_dim, act_dim, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt = torch.as_tensor(x, device=device)
    yt = torch.as_tensor(y, device=device)
    bs = min(256, max(1, xt.shape[0]))
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(xt.shape[0], device=device)
        total = 0.0
        n = 0
        for i in range(0, xt.shape[0], bs):
            idx = perm[i : i + bs]
            pred = model(xt[idx])
            loss = torch.mean((pred - yt[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * idx.numel()
            n += int(idx.numel())
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == 0:
            print(f"[export] hdf5 clone epoch={ep+1}/{epochs} mse={total / max(n,1):.6f}")
    model.cpu()
    return model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--bc_checkpoint", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--hidden", type=str, default="256,128,64")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--robot", type=str, default="")
    args = parser.parse_args()

    hidden = [int(x) for x in args.hidden.split(",") if x.strip()]
    x, y = _load_hdf5(Path(args.dataset))
    obs_dim, act_dim = int(x.shape[-1]), int(y.shape[-1])
    print(f"[export] dataset N={x.shape[0]} obs_dim={obs_dim} act_dim={act_dim}")

    # 默认用 HDF5 监督克隆（关节动作尺度与 env 一致）；robomimic 映射仅作可选加速
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    source = "hdf5_bc_clone"
    prefer_map = bool(int(__import__("os").environ.get("SIMRL_BC_PREFER_ROBOMIMIC_MAP", "0")))
    if prefer_map and args.bc_checkpoint:
        model = _try_robomimic_mlp(Path(args.bc_checkpoint), obs_dim, act_dim, hidden)
        if model is not None:
            source = "robomimic_mapped"
    if model is None:
        model = _clone_hdf5(x, y, hidden, args.epochs, args.lr, device)
        source = "hdf5_bc_clone"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "simrl_bc_init": True,
        "source": source,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hidden_dims": hidden,
        "mlp_state_dict": model.state_dict(),
        "task": args.task,
        "robot": args.robot,
        "iter": 0,
        "infos": {"note": "Inject into runner.alg.actor.mlp via SIMRL_BC_INIT"},
    }
    torch.save(payload, out)
    meta = {k: v for k, v in payload.items() if k != "mlp_state_dict"}
    print(f"[ok] wrote {out} meta={json.dumps(meta)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
