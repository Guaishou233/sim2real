"""Weight-free full-size DIT_Yuqi + Speed-RLtoken inference and PPO gradient check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    from transformers import Dinov2Model
    from simulation_rl_infra.rlinf.models.duo_reference import TEST_CONFIG
    from simulation_rl_infra.rlinf.models.policy import exercise_ppo
    from simulation_rl_infra.rlinf.models.speed_ppo import SpeedRltPPOPolicy

    def no_load(*a, **kw):
        raise AssertionError("This test must not load/download any model weights")

    settings = json.loads(TEST_CONFIG.read_text())
    feature_config = {
        "factory": "simulation_rl_infra.rlinf.models.duo_reference:build_random_features",
        "allow_test_features": True, "random_test_config": str(TEST_CONFIG),
    }
    with patch("torch.load", no_load), patch("torch.jit.load", no_load), \
         patch.object(Dinov2Model, "from_pretrained", no_load), patch("torch.hub.load", no_load):
        torch.manual_seed(0)
        model = SpeedRltPPOPolicy({"features": feature_config}).to(args.device)
        size = settings["duo"]["img_size"]
        observations = {key: torch.randint(0, 256, (2, size, size, 3), dtype=torch.uint8)
                        for key in ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")}
        observations["states"] = torch.zeros(2, 14)
        observations["states"][:, [6, 13]] = 50
        observations["speed_context"] = torch.tensor([[7, 0, 0, 0], [7, 1, 0, 0]])
        actions, info = model.predict_action_batch(observations, mode="train")
        assert actions.shape == (2, 30, 14) and torch.isfinite(actions).all()
        provider = model._provider
        assert provider.reference.policy.chunk == 50
        assert info["forward_inputs"]["z_rl"].shape == (2, 256)
        torch.testing.assert_close(actions[..., [6, 13]], info["forward_inputs"]["ref_chunk"][..., [6, 13]])
        assert all(not p.requires_grad for p in provider.parameters())
        assert not any(k.startswith("_provider.") for k in model.state_dict())
        frozen_probe = provider.reference.policy.L.enc.proj.weight.detach().clone()
        actor_before = model.actor.net[-1].weight.detach().clone()
        value_before = model.value_head[-1].weight.detach().clone()
        loss = exercise_ppo(model, logprob_type="chunk_level", reward_type="chunk_level",
                            action_dim=14, observations=observations)
        torch.optim.Adam(model.parameters(), lr=3e-4).step()
        assert not torch.equal(actor_before, model.actor.net[-1].weight)
        assert not torch.equal(value_before, model.value_head[-1].weight)
        assert all(p.grad is None for p in provider.parameters())
        torch.testing.assert_close(frozen_probe, provider.reference.policy.L.enc.proj.weight, atol=0, rtol=0)
        report = {
            "result": "passed", "weights_loaded": False, "downloaded_weights": False,
            "initialization": "random", "normalization": "synthetic test statistics",
            "duo_class": type(provider.reference.policy).__name__,
            "duo_parameters": sum(p.numel() for p in provider.reference.policy.parameters()),
            "duo_layers_per_arm": len(provider.reference.policy.L.blocks),
            "duo_dim": provider.reference.policy.L.act_in.out_features,
            "dino_hidden": provider.dino.hidden, "dino_layers": settings["dino"]["num_hidden_layers"],
            "duo_action_shape": [2, 50, 14], "ppo_action_shape": list(actions.shape),
            "token_shape": list(info["forward_inputs"]["z_rl"].shape),
            "real_model_inference_calls": provider.calls, "ppo_loss": loss,
            "actor_updated": True, "value_updated": True, "frozen_models_unchanged": True,
        }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text, flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")


if __name__ == "__main__":
    main()
