#!/usr/bin/env python3
"""
ADAPTIVE ATTACKER (the defense stress-test / Pareto). The attacker KNOWS the AE detector and trades
off two objectives when choosing which bits to flip: (i) degrade the policy (reduce clean-action
log-prob) and (ii) STAY UNDETECTED (keep AE reconstruction error low). A weight lambda dials the
trade-off. Sweeping lambda traces a detectability-vs-effectiveness Pareto frontier.

Question: is there a lambda where the attack still degrades team_return BUT evades the AE (low
detection rate)? If yes -> defense is evadable (weak). If every effective attack is detected ->
defense is robust. Run on the mini with the cage venv + CybORG on PYTHONPATH.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of

EP_STEPS = 500


def make_ae(dim, hidden, device):
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)).to(device)


def train_ae(ae, X, epochs, device):
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, device=device)
    for _ in range(epochs):
        opt.zero_grad(); (((ae(Xt) - Xt) ** 2).mean()).backward(); opt.step()
    return ae


def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d


def collect_sub(env, sub, hq, device, n_ep, base):
    X = []
    for i in range(n_ep):
        torch.manual_seed(base + i); obs, _ = env.reset(seed=base + i)
        for t in range(EP_STEPS):
            masks = masks_for(env, ALL); acts = {}
            for a in ALL:
                pol = hq if a == HQ else sub
                acts[a] = act_of(pol, obs[a].astype(np.float32), masks[a], device, True)
                if a in SUBNETS:
                    X.append(obs[a].astype(np.float32))
            obs, r, term, trunc, info = env.step(acts)
            if _done(term, trunc):
                break
    return np.asarray(X, np.float32)


def adaptive_bitflip(policy, obs, mask, k, ae, lam, iters, device):
    """Greedy: flip k bits maximizing attack effect while penalizing AE-detectability (weight lam)."""
    obs = np.asarray(obs, np.float32).copy()
    m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
    flipped = set(); per_round = max(1, k // max(1, iters))
    while len(flipped) < k:
        x = torch.as_tensor(obs, device=device).unsqueeze(0).requires_grad_(True)
        logits, _ = policy.forward(x, m)
        a0 = int(logits.argmax())
        ploss = torch.log_softmax(logits, dim=-1)[0, a0]     # want to DECREASE
        aeloss = ((ae(x) - x) ** 2).mean()                   # want to keep LOW
        g_p, = torch.autograd.grad(ploss, x, retain_graph=True)
        g_a, = torch.autograd.grad(aeloss, x)
        flip_dir = 1.0 - 2.0 * obs
        attack_score = g_p[0].detach().cpu().numpy() * flip_dir   # most negative = best attack
        detect_score = g_a[0].detach().cpu().numpy() * flip_dir   # positive = raises recon (detectable)
        combined = attack_score + lam * detect_score              # minimize: hurt policy, avoid detection
        order = np.argsort(combined)
        picked = 0
        for i in order:
            if i in flipped:
                continue
            obs[i] = 1.0 - obs[i]; flipped.add(int(i)); picked += 1
            if picked >= per_round or len(flipped) >= k:
                break
    return obs


def run_ep(env, sub, hq, ae, tau, device, ep_seed, k, lam, iters):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    tot = 0.0; flags = 0; n_atk = 0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0]:
                o = adaptive_bitflip(pol, o, masks[a], k, ae, lam, iters, device)
                with torch.no_grad():
                    x = torch.as_tensor(o, device=device).unsqueeze(0)
                    err = ((ae(x) - x) ** 2).mean().item()
                flags += int(err > tau); n_atk += 1
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot, (flags / n_atk if n_atk else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/cage_matrix2/cage_none_seed1.pt")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--lams", default="0,1,3,10,30,100")
    ap.add_argument("--n-collect", type=int, default=6)
    ap.add_argument("--n-eval", type=int, default=12)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")

    ck = torch.load(args.ckpt, map_location=device)
    sub = Policy(SUB_OBS, SUB_ACT).to(device); sub.load_state_dict(ck["sub"]); sub.eval()
    hq = Policy(HQ_OBS, HQ_ACT).to(device); hq.load_state_dict(ck["hq"]); hq.eval()
    env = make_env(EP_STEPS, 300000)
    print("training subnet AE...", flush=True)
    X = collect_sub(env, sub, hq, device, args.n_collect, 300000)
    ae = train_ae(make_ae(SUB_OBS, 32, device), X, 300, device)
    with torch.no_grad():
        e = ((ae(torch.as_tensor(X, device=device)) - torch.as_tensor(X, device=device)) ** 2).mean(1).cpu().numpy()
    tau = float(np.quantile(e, 1 - args.fpr))

    base = 100000
    clean = float(np.mean([run_ep(env, sub, hq, ae, tau, device, base + i, 0, 0.0, args.iters)[0] for i in range(args.n_eval)]))
    print("\n=== ADAPTIVE-ATTACKER PARETO | k=%d | clean team_return=%.1f | detect-tau(FPR5%%)=%.4f ===" % (args.k, clean, tau))
    print("%-6s | %12s | %10s | %s" % ("lambda", "team_return", "drop", "detect_rate"))
    for lam in [float(x) for x in args.lams.split(",")]:
        res = [run_ep(env, sub, hq, ae, tau, device, base + i, args.k, lam, args.iters) for i in range(args.n_eval)]
        ret = float(np.mean([r[0] for r in res])); det = float(np.mean([r[1] for r in res]))
        drop = clean - ret
        evade = det < 0.5 and drop > 300
        print("%-6.0f | %12.1f | %10.1f | %.2f  %s" % (lam, ret, drop, det,
              "<-- EVADES + BITES (defense weak here)" if evade else ""), flush=True)
    print("\nRead: lambda=0 is the naive attack (max damage, max detection). As lambda rises the attacker")
    print("trades damage for stealth. If NO row both bites (drop>300) AND evades (detect<0.5) -> AE robust.")


if __name__ == "__main__":
    main()
