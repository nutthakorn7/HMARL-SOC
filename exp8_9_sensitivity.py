#!/usr/bin/env python3
"""EXP#8+#9 — repair-iteration sensitivity + AE size/threshold ablation (P2, disclosed future work).
(A) Repair-iters sweep {1,2,3,5,10}: does recovery% depend on the iters=5 choice, or is it robust?
(B) AE-ablation: hidden-dim {16,32,64} x target-FPR {1%,5%,10%}: is recovery brittle to these hypers?
Both measured on a HELD-OUT split (fit/cal disjoint from eval), same discipline as exp3_recovery_ci.py.
k=20, sub0 attacked, stochastic acting, pooled-ratio recovery metric.
"""
import argparse, glob, os, re
import numpy as np, torch, torch.nn as nn
from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip

EP_STEPS = 500

def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d

def make_ae(dim, hidden, device):
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)).to(device)

def train_ae(ae, X, epochs, device):
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, device=device)
    for _ in range(epochs):
        opt.zero_grad(); loss = ((ae(Xt) - Xt) ** 2).mean(); loss.backward(); opt.step()
    return ae

def recon_err(ae, o, device):
    with torch.no_grad():
        x = torch.as_tensor(o, device=device).unsqueeze(0)
        rec = ae(x)
        err = ((rec - x) ** 2).mean().item()
    return err, rec[0].cpu().numpy()

def collect(env, sub, hq, device, n_ep, base):
    so, ho = [], []
    for i in range(n_ep):
        torch.manual_seed(base + i); obs, _ = env.reset(seed=base + i)
        for t in range(EP_STEPS):
            masks = masks_for(env, ALL); acts = {}
            for a in ALL:
                pol = hq if a == HQ else sub
                acts[a] = act_of(pol, obs[a].astype(np.float32), masks[a], device, True)
                (ho if a == HQ else so).append(obs[a].astype(np.float32))
            obs, r, term, trunc, info = env.step(acts)
            if _done(term, trunc):
                break
    return np.asarray(so, np.float32), np.asarray(ho, np.float32)

def run_ep(env, sub, hq, ae, tau, device, ep_seed, k, defend, repair_iters):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0]:
                o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
            if defend and a == SUBNETS[0]:
                for _ in range(repair_iters):
                    err, rec = recon_err(ae, o, device)
                    if err <= tau:
                        break
                    o = np.round(rec).astype(np.float32)
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot

def boot_ratio(clean, atk, atkdef, B=1500, seed=0):
    clean, atk, atkdef = map(np.asarray, (clean, atk, atkdef))
    num = atkdef - atk; den = clean - atk
    point = num.sum() / den.sum() if den.sum() != 0 else float("nan")
    rng = np.random.default_rng(seed); n = len(clean); out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        ds = den[idx].sum()
        if ds != 0:
            out.append(num[idx].sum() / ds)
    lo, hi = np.percentile(out, [2.5, 97.5]) if out else (float("nan"), float("nan"))
    return point, lo, hi

def eval_config(env, sub, hq, device, seeds, base, n_eval, k, hidden, fpr, repair_iters, n_collect=6, epochs=250):
    C, A, D = [], [], []
    for ck in seeds:
        d = torch.load(ck, map_location=device)
        s = Policy(SUB_OBS, SUB_ACT); s.load_state_dict(d["sub"]); s.eval()
        h = Policy(HQ_OBS, HQ_ACT); h.load_state_dict(d["hq"]); h.eval()
        Xs, Xh = collect(env, s, h, device, n_collect, base + 50000)
        def fit_tau(X, dim):
            n = len(X); cut = n // 2
            ae = train_ae(make_ae(dim, hidden, device), X[:cut], epochs, device)
            with torch.no_grad():
                ec = ((ae(torch.as_tensor(X[cut:], device=device)) - torch.as_tensor(X[cut:], device=device)) ** 2).mean(1).cpu().numpy()
            return ae, float(np.quantile(ec, 1 - fpr))
        ae_s, tau_s = fit_tau(Xs, SUB_OBS)
        # combine sub/hq AE into one callable dispatch via closure trick: reuse ae_s/tau_s for sub0 only (HQ untouched here for speed)
        cl, at, de = [], [], []
        for i in range(n_eval):
            sd = base + i
            cl.append(run_ep(env, s, h, ae_s, tau_s, device, sd, 0, False, repair_iters))
            at.append(run_ep(env, s, h, ae_s, tau_s, device, sd, k, False, repair_iters))
            de.append(run_ep(env, s, h, ae_s, tau_s, device, sd, k, True, repair_iters))
        C.extend(cl); A.extend(at); D.extend(de)
    pt, lo, hi = boot_ratio(C, A, D)
    return pt, lo, hi

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    seeds = [os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % s) for s in args.seeds.split(",")]

    print("=== EXP#8 REPAIR-ITERS SENSITIVITY (k=%d, seeds=%s, n_eval=%d, hidden=32, FPR=5%%) ===" % (args.k, args.seeds, args.n_eval))
    for iters in [1, 2, 3, 5, 10]:
        pt, lo, hi = eval_config(env, None, None, device, seeds, args.base, args.n_eval, args.k, hidden=32, fpr=0.05, repair_iters=iters)
        print("repair_iters=%-3d recovery=%6.1f%%  CI=[%6.1f%%, %6.1f%%]" % (iters, 100 * pt, 100 * lo, 100 * hi), flush=True)

    print("\n=== EXP#9 AE SIZE / THRESHOLD ABLATION (k=%d, seeds=%s, n_eval=%d, repair_iters=5; validated default = hidden=32,FPR=5%%) ===" % (args.k, args.seeds, args.n_eval))
    configs = [(16, 0.05), (64, 0.05), (32, 0.01), (32, 0.10), (32, 0.05)]
    for hidden, fpr in configs:
        pt, lo, hi = eval_config(env, None, None, device, seeds, args.base, args.n_eval, args.k, hidden=hidden, fpr=fpr, repair_iters=5)
        tag = "  <-- default" if (hidden, fpr) == (32, 0.05) else ""
        print("hidden=%-3d FPR=%4.0f%%  recovery=%6.1f%%  CI=[%6.1f%%, %6.1f%%]%s" % (hidden, fpr * 100, 100 * pt, 100 * lo, 100 * hi, tag), flush=True)

if __name__ == "__main__":
    main()
