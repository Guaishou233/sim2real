#!/usr/bin/env python3
"""从 Robomimic BC ckpt 和/或 HDF5 导出 RSL actor 热启动包。

full 模式（SIMRL_BC_PREFER_ROBOMIMIC_MAP=1）优先映射 Robomimic actor MLP；
失败则 HDF5 监督克隆，并在 meta 标明 export_fallback_clone。
"""

from __future__ import annotations

import argparse
import json
import os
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
    algo = getattr(policy, "policy", policy)
    nets = getattr(algo, "nets", None)
    if nets is None:
        print("[export] robomimic policy has no nets; fall back to HDF5 clone")
        return None
    linears = [m for m in nets.modules() if isinstance(m, nn.Linear)]
    model = _mlp(obs_dim, act_dim, hidden)
    ours = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if len(linears) < len(ours):
        print(f"[export] robomimic Linear count {len(linears)} < {len(ours)}; HDF5 clone")
        return None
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


def _export_mse(model: nn.Sequential, x: np.ndarray, y: np.ndarray, device: str) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(x, device=device))
        mse = float(torch.mean((pred - torch.as_tensor(y, device=device)) ** 2).item())
    model.cpu()
    return mse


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
    parser.add_argument(
        "--prefer_robomimic_map",
        action="store_true",
        help="优先映射 BC ckpt（也可用 SIMRL_BC_PREFER_ROBOMIMIC_MAP=1）",
    )
    args = parser.parse_args()

    hidden = [int(x) for x in args.hidden.split(",") if x.strip()]
    x, y = _load_hdf5(Path(args.dataset))
    obs_dim, act_dim = int(x.shape[-1]), int(y.shape[-1])
    print(f"[export] dataset N={x.shape[0]} obs_dim={obs_dim} act_dim={act_dim}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    source = "hdf5_bc_clone"
    anomalies: list[str] = []
    prefer_map = args.prefer_robomimic_map or bool(int(os.environ.get("SIMRL_BC_PREFER_ROBOMIMIC_MAP", "0")))
    mse_gate = float(os.environ.get("SIMRL_BC_EXPORT_MSE_MAX", "0.05"))
    if prefer_map and args.bc_checkpoint:
        mapped = _try_robomimic_mlp(Path(args.bc_checkpoint), obs_dim, act_dim, hidden)
        if mapped is not None:
            mapped = mapped.to(device)
            map_mse = _export_mse(mapped, x, y, device)
            print(f"[export] robomimic_mapped probe mse={map_mse:.6f} gate={mse_gate}")
            if map_mse <= mse_gate:
                model = mapped
                source = "robomimic_mapped"
            else:
                anomalies.append("export_fallback_clone")
                anomalies.append("mapped_mse_above_gate")
                print("[export] mapped MSE above gate -> HDF5 clone")
                model = None
        else:
            anomalies.append("export_fallback_clone")
            print("[export] prefer map failed -> HDF5 clone (export_fallback_clone)")
    if model is None:
        model = _clone_hdf5(x, y, hidden, args.epochs, args.lr, device)
        source = "hdf5_bc_clone"

    model = model.to(device)
    export_mse = _export_mse(model, x, y, device)
    print(f"[export] source={source} export_mse={export_mse:.6f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "simrl_bc_init": True,
        "source": source,
        "export_mse": export_mse,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hidden_dims": hidden,
        "mlp_state_dict": model.state_dict(),
        "task": args.task,
        "robot": args.robot,
        "iter": 0,
        "anomalies": anomalies,
        "infos": {"note": "Inject into runner.alg.actor.mlp via SIMRL_BC_INIT"},
    }
    torch.save(payload, out)
    meta = {k: v for k, v in payload.items() if k != "mlp_state_dict"}
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[ok] wrote {out} meta={json.dumps(meta)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
