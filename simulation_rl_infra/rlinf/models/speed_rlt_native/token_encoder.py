"""TokenEncoder extracted unchanged from Speed-RLtoken/spool.py."""
from __future__ import annotations
import numpy as np

CAMS = ("head_cam", "left_cam", "right_cam")

class TokenEncoder:
    """Frozen DINOv2 tokens -> RL token encoder -> z_rl (standardized with the checkpoint's z stats when present)."""

    def __init__(self, ckpt: str, dinov2: str | None = None, device: str = "cuda", check_sha: bool = True) -> None:
        import torch

        from .dino_tokens import FrozenDinoTokens, weights_sha256
        from .token import RLTokenModel

        self.torch = torch
        self.dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        path = dinov2 or ck["dinov2"]
        if check_sha and weights_sha256(path) != ck["dinov2_sha256"]:
            raise SystemExit(f"{path}: DINOv2 weights differ from the ones the token was trained on (sha256)")
        self.dino = FrozenDinoTokens(path, int(ck["grid"])).to(self.dev).eval()
        self.model = RLTokenModel(**ck["config"]).to(self.dev).eval()
        self.model.load_state_dict(ck["model"])
        self.mean = ck["token_mean"].float().to(self.dev)
        self.std = ck["token_std"].float().to(self.dev)
        self.z_mean = None if ck.get("z_mean") is None else ck["z_mean"].float().to(self.dev)
        self.z_std = None if ck.get("z_std") is None else ck["z_std"].float().to(self.dev)
        self.size = int(ck.get("image_size") or 224)

    def __call__(self, cams: dict) -> np.ndarray:
        """{cam: (3, S, S) float in [0, 1] (torch or numpy)} -> (z_dim,) float32."""
        torch = self.torch
        with torch.no_grad():
            x = {c: torch.as_tensor(cams[c]).float().reshape(1, 3, *np.shape(cams[c])[-2:]).to(self.dev) for c in CAMS}
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                tok = self.dino(x)
                z = self.model.encode((tok.float() - self.mean) / self.std)
            z = z.float()
            if self.z_mean is not None:
                z = (z - self.z_mean) / self.z_std
        return z[0].cpu().numpy().astype(np.float32)
