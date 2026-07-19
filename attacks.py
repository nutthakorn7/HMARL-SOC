#!/usr/bin/env python3
"""
White-box PGD observation attacks on the frozen HMARL-SOC agents (adversarial-robustness study).
L-inf bounded perturbation of a single agent's observation, optimized to maximally disrupt THAT
agent's action. Used to test the coordinator-amplification hypothesis: does perturbing the SC
observation (which steers all 3 workers via the directive) degrade containment MORE than the same
budget spent on a worker? Attacks the frozen policies at test time (no retraining).
"""
import numpy as np
import torch


def _pgd(obs_np, loss_fn, eps, iters, device):
    """L-inf PGD: delta in [-eps,eps] MINIMIZING loss_fn(obs0+delta). Returns perturbed obs (np)."""
    obs0 = torch.as_tensor(np.asarray(obs_np, dtype=np.float32), device=device)
    if eps <= 0 or iters <= 0:
        return np.asarray(obs_np, dtype=np.float32)
    delta = torch.zeros_like(obs0)
    step = 2.0 * eps / iters
    for _ in range(iters):
        delta.requires_grad_(True)
        loss = loss_fn(obs0 + delta)
        g, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta = torch.clamp(delta - step * g.sign(), -eps, eps)
    return (obs0 + delta).detach().cpu().numpy()


def attack_sc(sc, obs, eps, iters=10, device="cpu"):
    """Push SC away from its clean directive (minimize clean-action prob) -> misdirect all workers."""
    x0 = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=device).unsqueeze(0)
    with torch.no_grad():
        p0, _ = sc.network(x0)
        a0 = int(p0.argmax())
    def loss(x):
        p, _ = sc.network(x.unsqueeze(0))
        return torch.log(p[0, a0] + 1e-8)          # minimize prob of the clean directive
    return _pgd(obs, loss, eps, iters, device)


def attack_th(th, obs, eps, iters=10, device="cpu"):
    """Maximally change the SAC scan action (L2 shift of the actor mean)."""
    x0 = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=device).unsqueeze(0)
    with torch.no_grad():
        m0, _ = th.actor(x0)
    def loss(x):
        m, _ = th.actor(x.unsqueeze(0))
        return -((m - m0) ** 2).sum()               # maximize distance from clean action
    return _pgd(obs, loss, eps, iters, device)


def attack_at(at, obs, eps, iters=10, device="cpu"):
    """Flip the DQN triage decision (drive the clean-argmax margin negative)."""
    x0 = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=device).unsqueeze(0)
    with torch.no_grad():
        a0 = int(at.q_net(x0).argmax())
    def loss(x):
        q = at.q_net(x.unsqueeze(0))[0]
        other = q.clone(); other[a0] = -1e9
        return q[a0] - other.max()                  # minimize margin -> argmax flips
    return _pgd(obs, loss, eps, iters, device)


def attack_ro(ro, obs, eps, iters=10, device="cpu"):
    """Maximally change the MADDPG response action (L2 shift of the deterministic actor)."""
    x0 = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=device).unsqueeze(0)
    with torch.no_grad():
        a0 = ro.actor(x0)
    def loss(x):
        a = ro.actor(x.unsqueeze(0))
        return -((a - a0) ** 2).sum()
    return _pgd(obs, loss, eps, iters, device)


def attack_sc_targeted(sc, obs, eps, iters=10, device="cpu", target_a=0):
    """TARGETED: force SC toward a PASSIVE/low-priority directive (action%4==0 => workers get
    negative scan/response boost => under-respond => containment should drop). This is the
    damaging attack (vs the untargeted 'just move away from clean')."""
    def loss(x):
        p, _ = sc.network(x.unsqueeze(0))
        return -torch.log(p[0, target_a] + 1e-8)     # minimize => maximize P(passive directive)
    return _pgd(obs, loss, eps, iters, device)


ATTACKS = {"sc": attack_sc, "sct": attack_sc_targeted,
           "th": attack_th, "at": attack_at, "ro": attack_ro}
