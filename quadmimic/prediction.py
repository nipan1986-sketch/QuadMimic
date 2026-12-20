"""Calibrate and measure the upstream termination classifier. No simulator overrides."""

import json
from pathlib import PosixPath

import torch
from torch.nn.functional import binary_cross_entropy_with_logits


def with_failure_replay(act, seed):
    """Perturb a quarter of collection environments, never the imagined actor."""
    gen = None
    tick = 0
    bias = None

    @torch.no_grad()
    def collect(obs):
        nonlocal tick, bias, gen
        action = act(obs)
        if gen is None:
            gen = torch.Generator(device=action.device).manual_seed(seed + 1031)
        if tick % 15 == 0:
            bias = torch.zeros_like(action)
            bias[::4].uniform_(-2.5, 2.5, generator=gen)
        tick += 1
        return action + bias

    return collect


def initialize_head(head):
    # Work in multiples of the actual height, tilt and optional foot thresholds.
    gen = torch.Generator(device=head.scale.device).manual_seed(101)
    opt = torch.optim.Adam(head.parameters(), lr=0.004)
    for _ in range(300):
        x = torch.rand(512, head.n_feat, device=head.scale.device, generator=gen) * 3 - 1.5
        if head.n_feat > 2:
            x[:, 2] = x[:, 2].abs()
        target = (x.abs().amax(-1) > 1).float()
        loss = binary_cross_entropy_with_logits(head(x / head.scale), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    opt.zero_grad(set_to_none=True)


@torch.no_grad()
def probe(trainer, folder, other, audit, stress):
    """New simulation draws on training motions, shared between both checkpoints."""
    from supermimic.world_model.wm_trainer import reference_at

    trainer.buffer.valid.zero_()
    obs, _ = trainer.env.reset()
    for tick in range(100):
        action = trainer.act(obs)
        if stress:
            if tick % 15 == 0:
                bias = 2.5 * torch.rand_like(action) * 2 - 2.5
            action = action + bias
        obs, *_ = trainer.env.step(action)
    b = trainer.buffer
    e, t = torch.where(b.window_mask(1))
    j = (t + 1) % b.T
    labels = b.done[e, j]
    ref = reference_at(trainer.lib, b.frame[e, t])
    batch = b.sample_windows(2048, 8)
    results = {}
    for path in [folder.parent.parent / other, folder.parent]:
        meta = json.loads((path / "audit.json").read_text())
        if any(meta[k] != audit[k] for k in ("manifest", "warm_sha256", "robot")):
            raise ValueError("Probe requires matched M3 inputs")
        with torch.serialization.safe_globals([PosixPath]):
            state = torch.load(path / "ckpt_latest.pt", map_location="cpu", weights_only=True)
        trainer.wm.load_state_dict(state["wm"], strict=True)
        pred = trainer.wm.step(b.s[e, t], b.a_exec[e, t], b.xi[e, t])
        p = trainer.wm.termination_logits(pred, ref).sigmoid()
        nse = trainer.wm.rollout_error(batch.states, batch.a_exec, batch.xi)
        results[path.name] = {
            "transitions": len(labels),
            "events": int(labels.sum()),
            "observed": float(labels.mean()),
            "predicted": float(p.mean()),
            "brier": float((p - labels).square().mean()),
            "tp": int(((p >= 0.5) & (labels > 0)).sum()),
            "fp": int(((p >= 0.5) & (labels == 0)).sum()),
            "nse1": float(nse[0]),
            "nse8": float(nse[-1]),
        }
    (folder / "prediction.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(results, flush=True)
