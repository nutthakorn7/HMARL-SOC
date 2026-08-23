#!/usr/bin/env python3
"""
DEFENSE-RECOVERY (the headline defense test): does AE detect-and-repair RESTORE team_return under
a bit-flip attack? Train a per-agent-type autoencoder on CLEAN observations, calibrate a detection
threshold at a target FPR, then at run time repair any observation whose reconstruction error
exceeds the threshold (round the AE reconstruction back to {0,1}); clean obs pass through.

Measures team_return for: clean | clean+defense (cost) | attack | attack+defense (recovery).
Run on the mini with the cage venv + CybORG on PYTHONPATH.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip

EP_STEPS = 500
REPAIR_ITERS = 1     # 1 = single repair (original); >1 = iterative manifold projection
DEFENSE_MODE = "ae"  # ae | round | smooth | none  (baselines for Q1 comparison)
SMOOTH_K = 7         # randomized-smoothing votes
SMOOTH_SIGMA = 0.05  # per-bit random-flip prob for smoothing


def smoothed_act(pol, o, mask, device):
    """Randomized-smoothing baseline: majority-vote the greedy action over SMOOTH_K randomly
    bit-flipped copies of the observation (input noise dilutes a few adversarial flips)."""
    from collections import Counter
    votes = []
    for _ in range(SMOOTH_K):
        on = o.copy()
        flip = np.random.rand(len(on)) < SMOOTH_SIGMA
        on[flip] = 1.0 - on[flip]
        votes.append(act_of(pol, on, mask, device, False))
    return Counter(votes).most_common(1)[0][0]


def make_ae(dim, hidden, device):
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)).to(device)


def train_ae(ae, X, epochs, device):
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, device=device)
    for _ in range(epochs):
        opt.zero_grad(); loss = ((ae(Xt) - Xt) ** 2).mean(); loss.backward(); opt.step()
    return ae


def recon_err_one(ae, o, device):
    with torch.no_grad():
        x = torch.as_tensor(o, device=device).unsqueeze(0)
        rec = ae(x)
        err = ((rec - x) ** 2).mean().item()
    return err, rec[0].cpu().numpy()


def collect(env, sub, hq, device, n_ep, base):
    sub_obs, hq_obs = [], []
    for i in range(n_ep):
        torch.manual_seed(base + i)
        obs, _ = env.reset(seed=base + i)
        for t in range(EP_STEPS):
            masks = masks_for(env, ALL)
            acts = {}
            for a in ALL:
                pol = hq if a == HQ else sub
                acts[a] = act_of(pol, obs[a].astype(np.float32), masks[a], device, True)
                (hq_obs if a == HQ else sub_obs).append(obs[a].astype(np.float32))
            obs, r, term, trunc, info = env.step(acts)
            if _done(term, trunc):
                break
    return np.asarray(sub_obs, np.float32), np.asarray(hq_obs, np.float32)


def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d


def run_ep(env, sub, hq, aes, taus, device, ep_seed, target, k, defend):
    torch.manual_seed(ep_seed)
    obs, _ = env.reset(seed=ep_seed)
    tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL)
        acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and ((a == SUBNETS[0] and target == "sub0") or (a == HQ and target == "hq")):
                o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
            if defend and DEFENSE_MODE == "ae":
                ae, tau = (aes["hq"], taus["hq"]) if a == HQ else (aes["sub"], taus["sub"])
                for _ in range(REPAIR_ITERS):                      # iterative projection onto clean manifold
                    err, rec = recon_err_one(ae, o, device)
                    if err <= tau:
                        break
                    o = np.round(rec).astype(np.float32)
            elif defend and DEFENSE_MODE == "round":
                o = np.round(o).astype(np.float32)                 # trivial baseline (no-op vs round-proof bit-flips)
            if defend and DEFENSE_MODE == "smooth":
                acts[a] = smoothed_act(pol, o, masks[a], device)
            else:
                acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot


def mean_ret(env, sub, hq, aes, taus, device, base, n, target, k, defend):
    return float(np.mean([run_ep(env, sub, hq, aes, taus, device, base + i, target, k, defend) for i in range(n)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/cage_matrix2/cage_none_seed1.pt")
    ap.add_argument("--target", default="sub0")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-collect", type=int, default=6)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--fpr", type=float, default=0.05, help="target false-positive rate for the detector threshold")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--repair-iters", type=int, default=1, help=">1 = iterative AE repair (manifold projection)")
    ap.add_argument("--defense-mode", default="ae", choices=["ae", "round", "smooth", "none"])
    ap.add_argument("--smooth-k", type=int, default=7)
    ap.add_argument("--smooth-sigma", type=float, default=0.05)
    args = ap.parse_args()
    global REPAIR_ITERS, DEFENSE_MODE, SMOOTH_K, SMOOTH_SIGMA
    REPAIR_ITERS = args.repair_iters
    DEFENSE_MODE = args.defense_mode
    SMOOTH_K = args.smooth_k
    SMOOTH_SIGMA = args.smooth_sigma
    print("defense-mode: %s (repair-iters=%d, smooth K=%d sigma=%.2f)" % (DEFENSE_MODE, REPAIR_ITERS, SMOOTH_K, SMOOTH_SIGMA))
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")

    ck = torch.load(args.ckpt, map_location=device)
    sub = Policy(SUB_OBS, SUB_ACT).to(device); sub.load_state_dict(ck["sub"]); sub.eval()
    hq = Policy(HQ_OBS, HQ_ACT).to(device); hq.load_state_dict(ck["hq"]); hq.eval()
    env = make_env(EP_STEPS, 300000)

    print("collecting clean obs + training AEs...", flush=True)
    Xs, Xh = collect(env, sub, hq, device, args.n_collect, 300000)
    ae_s = train_ae(make_ae(SUB_OBS, 32, device), Xs, args.epochs, device)
    ae_h = train_ae(make_ae(HQ_OBS, 64, device), Xh, args.epochs, device)
    aes = {"sub": ae_s, "hq": ae_h}
    # thresholds at target FPR (percentile of clean recon errors)
    with torch.no_grad():
        es = ((ae_s(torch.as_tensor(Xs, device=device)) - torch.as_tensor(Xs, device=device)) ** 2).mean(1).cpu().numpy()
        eh = ((ae_h(torch.as_tensor(Xh, device=device)) - torch.as_tensor(Xh, device=device)) ** 2).mean(1).cpu().numpy()
    taus = {"sub": float(np.quantile(es, 1 - args.fpr)), "hq": float(np.quantile(eh, 1 - args.fpr))}
    print("thresholds (FPR=%.0f%%): sub=%.4f hq=%.4f" % (args.fpr * 100, taus["sub"], taus["hq"]), flush=True)

    base = 100000
    print("\n=== DEFENSE-RECOVERY | target=%s k=%d n_eval=%d ===" % (args.target, args.k, args.n_eval))
    clean = mean_ret(env, sub, hq, aes, taus, device, base, args.n_eval, args.target, 0, False)
    clean_def = mean_ret(env, sub, hq, aes, taus, device, base, args.n_eval, args.target, 0, True)
    atk = mean_ret(env, sub, hq, aes, taus, device, base, args.n_eval, args.target, args.k, False)
    atk_def = mean_ret(env, sub, hq, aes, taus, device, base, args.n_eval, args.target, args.k, True)
    print("  clean            team_return = %8.1f" % clean)
    print("  clean + defense  team_return = %8.1f   (defense cost = %+.1f)" % (clean_def, clean_def - clean))
    print("  ATTACK           team_return = %8.1f   (%+.1f vs clean)" % (atk, atk - clean))
    print("  ATTACK + defense team_return = %8.1f   (%+.1f vs clean)" % (atk_def, atk_def - clean))
    gap = clean - atk
    rec = atk_def - atk
    print("\n  attack damage = %.1f | defense recovers = %.1f (%.0f%% of the gap)  %s" %
          (gap, rec, 100 * rec / gap if gap > 0 else 0,
           "-> DEFENSE WORKS" if (gap > 0 and rec > 0.5 * gap) else "-> weak recovery"))


if __name__ == "__main__":
    main()
