#!/usr/bin/env python3
"""White-box PGD observation attack on the frozen CC4 MAPPO agents (masked discrete).
L-inf bounded perturbation of one agent's observation, optimized to flip its action away from
the clean masked-argmax. Test-time on frozen checkpoints. Binary obs are treated as floats for
the white-box upper-bound (does the policy degrade at all under obs perturbation?)."""
import numpy as np
import torch


def _pgd(obs_np, loss_fn, eps, iters, device):
    obs0 = torch.as_tensor(np.asarray(obs_np, np.float32), device=device)
    if eps <= 0 or iters <= 0:
        return np.asarray(obs_np, np.float32)
    delta = torch.zeros_like(obs0)
    step = 2.0 * eps / iters
    for _ in range(iters):
        delta.requires_grad_(True)
        loss = loss_fn(obs0 + delta)
        g, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta = torch.clamp(delta - step * g.sign(), -eps, eps)
    return (obs0 + delta).detach().cpu().numpy()


def attack_policy(policy, obs, mask, eps, iters=10, device="cpu"):
    """Untargeted: push the masked-discrete policy away from its clean argmax action."""
    m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
    x0 = torch.as_tensor(np.asarray(obs, np.float32), device=device).unsqueeze(0)
    with torch.no_grad():
        logits0, _ = policy.forward(x0, m)
        a0 = int(logits0.argmax())
    def loss(x):
        logits, _ = policy.forward(x.unsqueeze(0), m)
        return torch.log_softmax(logits, dim=-1)[0, a0]   # minimize clean-action log-prob
    return _pgd(obs, loss, eps, iters, device)


def attack_bitflip(policy, obs, mask, k, iters=1, device="cpu"):
    """Realistic discrete attack: FLIP k bits of the binary observation (round-proof — a defense
    that re-binarizes cannot undo a flip). Gradient-guided greedy: flip the bits whose flip most
    reduces the clean-action log-prob, re-ranking each round."""
    obs = np.asarray(obs, np.float32).copy()
    k = int(k)
    if k <= 0:
        return obs
    m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
    flipped = set()
    per_round = max(1, k // max(1, iters))
    while len(flipped) < k:
        x = torch.as_tensor(obs, device=device).unsqueeze(0).requires_grad_(True)
        logits, _ = policy.forward(x, m)
        a0 = int(logits.argmax())
        loss = torch.log_softmax(logits, dim=-1)[0, a0]
        g, = torch.autograd.grad(loss, x)
        g = g[0].detach().cpu().numpy()
        flip_dir = 1.0 - 2.0 * obs                          # +1 if bit==0 else -1
        score = g * flip_dir                                 # first-order Δloss if this bit is flipped
        order = np.argsort(score)                            # most-negative first (reduces loss most)
        picked = 0
        for i in order:
            if i in flipped:
                continue
            obs[i] = 1.0 - obs[i]
            flipped.add(int(i)); picked += 1
            if picked >= per_round or len(flipped) >= k:
                break
    return obs
