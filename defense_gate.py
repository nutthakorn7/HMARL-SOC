#!/usr/bin/env python3
"""
DEFENSE GATE (analog of the M0 attack gate): is a bit-flipped observation DETECTABLE — i.e. does
it fall off the clean-observation manifold? Train a tiny autoencoder on CLEAN subnet observations
(collected from frozen-policy rollouts), then measure how well AE reconstruction error separates
clean vs bit-flipped held-out observations (ROC-AUC). High AUC => a detect-and-repair defense is
viable; low AUC => the attack is stealthy and we need adversarial training instead.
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


def collect(env, sub, hq, device, n_ep, base):
    """Run clean stochastic rollouts; collect (subnet obs, mask) pairs."""
    obs_list, mask_list = [], []
    for i in range(n_ep):
        torch.manual_seed(base + i)
        obs, _ = env.reset(seed=base + i)
        for t in range(env_steps_of(env)):
            masks = masks_for(env, ALL)
            acts = {}
            for a in ALL:
                pol = hq if a == HQ else sub
                acts[a] = act_of(pol, obs[a].astype(np.float32), masks[a], device, True)
                if a in SUBNETS:
                    obs_list.append(obs[a].astype(np.float32)); mask_list.append(masks[a].astype(np.float32))
            obs, r, term, trunc, info = env.step(acts)
            done = False
            for d in (term, trunc):
                if isinstance(d, dict):
                    done = done or bool(d.get("__all__", False)) or all(d.get(a, False) for a in ALL)
            if done:
                break
    return np.asarray(obs_list, np.float32), np.asarray(mask_list, np.float32)


def env_steps_of(env):
    return 500


def train_ae(X, dim, hidden=32, epochs=300, device="cpu"):
    ae = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, device=device)
    for e in range(epochs):
        opt.zero_grad()
        loss = ((ae(Xt) - Xt) ** 2).mean()
        loss.backward(); opt.step()
    return ae


def recon_err(ae, X, device):
    with torch.no_grad():
        Xt = torch.as_tensor(X, device=device)
        return ((ae(Xt) - Xt) ** 2).mean(dim=1).cpu().numpy()


def auc(clean_err, poison_err):
    # prob a random poison scores higher than a random clean (rank-based AUC)
    y = np.r_[np.zeros(len(clean_err)), np.ones(len(poison_err))]
    s = np.r_[clean_err, poison_err]
    order = np.argsort(s)
    ranks = np.empty_like(order, float); ranks[order] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/cage_matrix2/cage_none_seed1.pt")
    ap.add_argument("--n-collect", type=int, default=6)
    ap.add_argument("--k", type=int, default=40, help="bit-flip budget for the repair sanity")
    ap.add_argument("--ks", default="5,10,20,40", help="bit budgets to sweep for detectability")
    ap.add_argument("--base", type=int, default=200000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")

    ck = torch.load(args.ckpt, map_location=device)
    sub = Policy(SUB_OBS, SUB_ACT).to(device); sub.load_state_dict(ck["sub"]); sub.eval()
    hq = Policy(HQ_OBS, HQ_ACT).to(device); hq.load_state_dict(ck["hq"]); hq.eval()
    env = make_env(500, args.base)

    print("collecting clean subnet obs from %d rollouts..." % args.n_collect, flush=True)
    X, M = collect(env, sub, hq, device, args.n_collect, args.base)
    print("collected %d subnet-obs samples (dim %d)" % (len(X), X.shape[1]), flush=True)
    n = len(X); idx = np.arange(n); np.random.seed(0); np.random.shuffle(idx)
    ntr = int(0.7 * n); tr, te = idx[:ntr], idx[ntr:]

    ae = train_ae(X[tr], SUB_OBS, device=device)
    clean_err = recon_err(ae, X[te], device)
    clean_sum = X[te].sum(1)                       # trivial detector: # active bits
    print("\n=== SANITY: is the attack just OBVIOUS (crude) or is detection genuinely non-trivial? ===")
    print("clean obs: mean active bits = %.1f / %d  (sparse?)" % (clean_sum.mean(), SUB_OBS))
    print("%-4s | %-18s | %-18s | %-8s" % ("k", "AE-AUC", "trivial(bitcount)-AUC", "poison_active"))
    for k in [int(x) for x in args.ks.split(",")]:
        poison = np.stack([attack_bitflip(sub, X[i], M[i], k, iters=3, device=device) for i in te])
        p_err = recon_err(ae, poison, device)
        p_sum = poison.sum(1)
        ae_auc = auc(clean_err, p_err)
        triv_auc = auc(clean_sum, p_sum)           # can a dumb bit-counter separate them?
        print("%-4d | AE=%.3f%s | bitcount=%.3f%s | %.1f" % (
            k, ae_auc, " (perfect)" if ae_auc > 0.999 else "",
            triv_auc, " (ALSO perfect => attack obvious)" if triv_auc > 0.999 else "",
            p_sum.mean()))
    # repair sanity at the headline k
    poison = np.stack([attack_bitflip(sub, X[i], M[i], args.k, iters=3, device=device) for i in te])
    with torch.no_grad():
        rep = ae(torch.as_tensor(poison, device=device)).cpu().numpy()
    print("\nrepair(k=%d): poison differs from clean by %.1f bits; AE-repaired(rounded) by %.1f bits" % (
        args.k, (poison != X[te]).sum(1).mean(), (np.round(rep) != X[te]).sum(1).mean()))


if __name__ == "__main__":
    main()
