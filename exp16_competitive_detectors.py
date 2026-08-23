#!/usr/bin/env python3
"""EXP#16 -- COMPETITIVE NON-AE DETECTOR BASELINES (KBS area-chair must-fix (f)).

The paper's AE detect-and-repair layer was benchmarked only against detectors engineered to fail
(input re-binarization = 0 by construction; randomized smoothing = counter-productive; naive
bit-count). Reviewers of defense papers reflexively demand a COMPETITIVE non-AE detector before
crediting the AE. This script adds the obvious tools an operator reaches for on highly-structured
binary telemetry and compares them to the AE at the SAME operating point:

  - AE reconstruction error (our defense; captures the clean manifold / joint feature structure)
  - Marginal-Bernoulli NLL: fit per-feature clean Bernoulli p_i; score an obs by its negative
    log-likelihood under the INDEPENDENT-feature model. Catches per-feature-implausible flips;
    blind to joint structure. The natural per-feature baseline.
  - Mahalanobis distance (shrinkage covariance): captures pairwise feature correlations a marginal
    model misses -- the non-AE detector that DOES see joint structure.
  - Naive bit-count (already in the paper): number of active bits; the strawman, kept for anchoring.

Reported per detector: ROC-AUC (clean vs k-bit poisoned) and DETECTION RATE at a held-out clean
FPR of 5% (the operating point the paper uses for the AE). If the AE only marginally beats a cheap
Bernoulli/Mahalanobis detector, the paper must say so; if it clearly beats them, the AE is justified
as necessary, not just better-than-strawmen. Either outcome answers the reviewer honestly.
"""
import argparse, os
import numpy as np, torch, torch.nn as nn
from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip

def collect(env, sub, hq, device, n_ep, base):
    obs_list, mask_list = [], []
    for i in range(n_ep):
        torch.manual_seed(base + i); obs, _ = env.reset(seed=base + i)
        for t in range(500):
            masks = masks_for(env, ALL); acts = {}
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

def train_ae(X, dim, hidden=32, epochs=300, device="cpu"):
    ae = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3); Xt = torch.as_tensor(X, device=device)
    for e in range(epochs):
        opt.zero_grad(); loss = ((ae(Xt) - Xt) ** 2).mean(); loss.backward(); opt.step()
    return ae

def ae_err(ae, X, device):
    with torch.no_grad():
        Xt = torch.as_tensor(X, device=device)
        return ((ae(Xt) - Xt) ** 2).mean(dim=1).cpu().numpy()

def fit_bernoulli(Xtr):
    p = np.clip(Xtr.mean(0), 1e-3, 1 - 1e-3); return p
def bernoulli_nll(X, p):
    return -(X * np.log(p) + (1 - X) * np.log(1 - p)).sum(1)

def fit_mahal(Xtr, shrink=0.2):
    mu = Xtr.mean(0); Xc = Xtr - mu; cov = (Xc.T @ Xc) / max(1, len(Xtr))
    cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov)) + 1e-3 * np.eye(len(mu))
    return mu, np.linalg.pinv(cov)
def mahal_score(X, mu, inv):
    Xc = X - mu; return np.einsum('ij,jk,ik->i', Xc, inv, Xc)

def auc(clean_s, pois_s):
    y = np.r_[np.zeros(len(clean_s)), np.ones(len(pois_s))]; s = np.r_[clean_s, pois_s]
    order = np.argsort(s); ranks = np.empty_like(order, float); ranks[order] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)

def det_at_fpr(clean_s, pois_s, fpr=0.05):
    thr = np.quantile(clean_s, 1 - fpr)      # higher score = more anomalous
    return float((pois_s > thr).mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--n-collect", type=int, default=8)
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--base", type=int, default=200000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3"))); device = torch.device("cpu")
    env = make_env(500, args.base)
    ks = [int(x) for x in args.ks.split(",")]

    print("=== EXP#16 COMPETITIVE DETECTORS (sub obs, held-out clean FPR=%.0f%%) ===" % (args.fpr * 100), flush=True)
    print("%-6s %-4s | %-16s | %-16s | %-16s | %-12s" % ("seed", "k", "AE", "Bernoulli", "Mahalanobis", "bitcount"), flush=True)
    print("%-6s %-4s | %-16s | %-16s | %-16s | %-12s" % ("", "", "AUC / det@FPR", "AUC / det@FPR", "AUC / det@FPR", "AUC/det"), flush=True)
    agg = {k: {d: [] for d in ["ae", "bern", "mahal", "bc"]} for k in ks}
    for seed in args.seeds.split(","):
        ck = torch.load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % seed), map_location=device)
        sub = Policy(SUB_OBS, SUB_ACT).to(device); sub.load_state_dict(ck["sub"]); sub.eval()
        hq = Policy(HQ_OBS, HQ_ACT).to(device); hq.load_state_dict(ck["hq"]); hq.eval()
        X, M = collect(env, sub, hq, device, args.n_collect, args.base)
        n = len(X); idx = np.arange(n); np.random.seed(0); np.random.shuffle(idx)
        ntr = int(0.7 * n); tr, te = idx[:ntr], idx[ntr:]
        ae = train_ae(X[tr], SUB_OBS, device=device)
        p = fit_bernoulli(X[tr]); mu, inv = fit_mahal(X[tr])
        # clean held-out scores
        c_ae, c_bern, c_mahal, c_bc = ae_err(ae, X[te], device), bernoulli_nll(X[te], p), mahal_score(X[te], mu, inv), X[te].sum(1)
        for k in ks:
            poison = np.stack([attack_bitflip(sub, X[i], M[i], k, iters=3, device=device) for i in te])
            p_ae, p_bern, p_mahal, p_bc = ae_err(ae, poison, device), bernoulli_nll(poison, p), mahal_score(poison, mu, inv), poison.sum(1)
            r = {"ae": (auc(c_ae, p_ae), det_at_fpr(c_ae, p_ae, args.fpr)),
                 "bern": (auc(c_bern, p_bern), det_at_fpr(c_bern, p_bern, args.fpr)),
                 "mahal": (auc(c_mahal, p_mahal), det_at_fpr(c_mahal, p_mahal, args.fpr)),
                 "bc": (auc(c_bc, p_bc), det_at_fpr(c_bc, p_bc, args.fpr))}
            for d in r: agg[k][d].append(r[d])
            print("%-6s %-4d | %.3f / %.2f      | %.3f / %.2f      | %.3f / %.2f      | %.3f/%.2f" % (
                seed, k, r["ae"][0], r["ae"][1], r["bern"][0], r["bern"][1],
                r["mahal"][0], r["mahal"][1], r["bc"][0], r["bc"][1]), flush=True)
    print("\n=== MEAN over seeds (AUC / det@%.0f%%FPR) ===" % (args.fpr * 100), flush=True)
    for k in ks:
        m = {d: (np.mean([x[0] for x in agg[k][d]]), np.mean([x[1] for x in agg[k][d]])) for d in agg[k]}
        print("k=%-3d | AE %.3f/%.2f | Bernoulli %.3f/%.2f | Mahalanobis %.3f/%.2f | bitcount %.3f/%.2f" % (
            k, m["ae"][0], m["ae"][1], m["bern"][0], m["bern"][1], m["mahal"][0], m["mahal"][1], m["bc"][0], m["bc"][1]), flush=True)

if __name__ == "__main__":
    main()
