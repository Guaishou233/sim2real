"""Load the original AZ1 inference stack in its own Python environment."""
import argparse
import hashlib
from multiprocessing.connection import Connection


def parameter_hash(module):
    import torch

    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def main():
    import numpy as np
    import torch
    from dit_yuqi.serve_lemo import BoardMirror, CAMERAS, LemoPolicy
    from speed_rltoken.simboard import chunk_degrees, packb

    class FinalMirror(BoardMirror):
        """Use the actual simulation queue for a value query between regular requests."""
        def __init__(self, hz, rows):
            super().__init__(hz)
            self.queue = [np.asarray(row, np.float32) for row in rows]
            self.q0 = len(self.queue)

        def at_request(self, t_obs):
            return (np.stack(self.queue) if self.queue else None), {"queue": self.q0, "why": "final"}

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fd", type=int)
    parser.add_argument("checkpoint")
    parser.add_argument("variant")
    parser.add_argument("device")
    parser.add_argument("--rl-token")
    parser.add_argument("--dinov2")
    args = parser.parse_args()
    with Connection(args.fd) as pipe, torch.no_grad():
        model = LemoPolicy(args.checkpoint, args.variant, device=args.device, client_hz=30,
                           gripper="continuous", speed=1., smooth=7, rtc_horizon=20)
        modules = {"sft": model.policy}
        encoder = None
        if args.rl_token:
            from speed_rltoken.spool import TokenEncoder
            encoder = TokenEncoder(args.rl_token, args.dinov2, args.device)
            modules.update(dinov2=encoder.dino, rl_token=encoder.model)
        for module in modules.values():
            module.eval().requires_grad_(False)
        before = {key: parameter_hash(module) for key, module in modules.items()}
        pipe.send({"parameter_sha256": before, "trainable_parameters": sum(
            p.numel() for module in modules.values() for p in module.parameters() if p.requires_grad)})
        while True:
            op, payload = pipe.recv()
            if op == "finish":
                after = {key: parameter_hash(module) for key, module in modules.items()}
                pipe.send(after)
                if before != after:
                    raise RuntimeError("frozen policy parameters changed")
                return
            if op == "reset":
                model.reset()
                model.lat_ms = None
                model.seed = int(payload)
                pipe.send(None)
                continue
            if op != "predict":
                raise ValueError(op)
            obs, latency_ms, final_queue = payload
            if final_queue is not None:
                # An episode can time out before the next scheduled request. Use the board's
                # observed queue here; BoardMirror's normal timing guard would discard it.
                previous_mirror = model.mirror
                model.mirror = FinalMirror(model.client_hz, final_queue)
            actions, info = model.act(obs, t_obs=obs["sim_time"])
            if final_queue is not None:
                model.mirror = previous_mirror
            reference = chunk_degrees({"reserved": {"action_chunk": actions}})
            if reference.shape != (model.steps, 14) or not np.isfinite(reference).all():
                raise ValueError("invalid reference chunk")
            model.note_latency(latency_ms)
            z = None
            if encoder is not None:
                cams = {cam: model.image(cam, obs["images"][key])[0, 0] for key, (cam, _) in CAMERAS.items()}
                z = encoder(cams)
                if not np.isfinite(z).all():
                    raise ValueError("non-finite RL token")
            pipe.send_bytes(packb((reference, info, z)))


if __name__ == "__main__":
    main()
