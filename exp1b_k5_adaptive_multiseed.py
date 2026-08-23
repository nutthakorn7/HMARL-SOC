#!/usr/bin/env python3
"""EXP#1 — MULTI-SEED ADAPTIVE-ATTACKER PARETO (reviewer P0).
Upgrades the n=1-seed adaptive result: run the lambda-sweep over MULTIPLE seeds and TWO attacked
agents (sub0 + HQ), report per-lambda detection as median[IQR] across seeds, and put a bootstrap
95% CI on the DETECTION FLOOR (min detection across lambda per seed) — the number the "cannot evade"
claim rests on. Adaptive attacker knows the per-agent AE and trades policy-damage vs AE-detectability.
Frozen matrix2 checkpoints, stochastic acting. Run on the mini (cage venv + CybORG).
"""
import argparse, glob, os, re
import numpy as np, torch, torch.nn as nn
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

def adaptive_bitflip(policy, obs, mask, k, ae, lam, iters, device):
    obs = np.asarray(obs, np.float32).copy()
    m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
    flipped = set(); per_round = max(1, k // max(1, iters))
    while len(flipped) < k:
        x = torch.as_tensor(obs, device=device).unsqueeze(0).requires_grad_(True)
        logits, _ = policy.forward(x, m)
        a0 = int(logits.argmax())
        ploss = torch.log_softmax(logits, dim=-1)[0, a0]
        aeloss = ((ae(x) - x) ** 2).mean()
        g_p, = torch.autograd.grad(ploss, x, retain_graph=True)
        g_a, = torch.autograd.grad(aeloss, x)
        flip_dir = 1.0 - 2.0 * obs
        combined = g_p[0].detach().cpu().numpy() * flip_dir + lam * g_a[0].detach().cpu().numpy() * flip_dir
        order = np.argsort(combined); picked = 0
        for i in order:
            if i in flipped:
                continue
            obs[i] = 1.0 - obs[i]; flipped.add(int(i)); picked += 1
            if picked >= per_round or len(flipped) >= k:
                break
    return obs

def run_ep(env, sub, hq, ae, tau, device, ep_seed, k, lam, iters, target):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    tot = 0.0; flags = 0; n_atk = 0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == target:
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

def boot_floor(floors, B=2000, seed=0):
    rng = np.random.default_rng(seed); floors = np.asarray(floors); n = len(floors); out = []
    for _ in range(B):
        out.append(np.median(floors[rng.integers(0, n, n)]))
    return float(np.median(floors)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--lams", default="0,3,10,30")
    ap.add_argument("--n-collect", type=int, default=6)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--targets", default="sub0,hq")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    device = torch.device("cpu")
    lams = [float(x) for x in args.lams.split(",")]
    seeds = args.seeds.split(",")
    tmap = {"sub0": SUBNETS[0], "hq": HQ}
    targets = [t for t in args.targets.split(",") if t in tmap]
    env = make_env(EP_STEPS, 300000)
    base = 100000

    for tname in targets:
        target = tmap[tname]
        print("\n########## EXP#1 ADAPTIVE PARETO | target=%s | k=%d | seeds=%s ##########" % (tname, args.k, args.seeds))
        print("%-8s %-8s" % ("seed", "clean") + "".join("  det@l=%-4g" % l for l in lams) + "   floor")
        floors = []
        det_by_lam = {l: [] for l in lams}
        for s in seeds:
            ck = os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % s)
            if not os.path.exists(ck):
                continue
            d = torch.load(ck, map_location=device)
            sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
            hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
            Xs, Xh = collect(env, sub, hq, device, args.n_collect, 300000)
            X = Xh if target == HQ else Xs
            dim, hid = (HQ_OBS, 64) if target == HQ else (SUB_OBS, 32)
            ae = train_ae(make_ae(dim, hid, device), X, 300, device)
            with torch.no_grad():
                e = ((ae(torch.as_tensor(X, device=device)) - torch.as_tensor(X, device=device)) ** 2).mean(1).cpu().numpy()
            tau = float(np.quantile(e, 1 - args.fpr))
            clean = float(np.mean([run_ep(env, sub, hq, ae, tau, device, base + i, 0, 0.0, args.iters, target)[0] for i in range(args.n_eval)]))
            dets = []
            for l in lams:
                res = [run_ep(env, sub, hq, ae, tau, device, base + i, args.k, l, args.iters, target) for i in range(args.n_eval)]
                det = float(np.mean([r[1] for r in res])); dets.append(det); det_by_lam[l].append(det)
            floor = min(dets); floors.append(floor)
            print("seed%-4s %-8.0f" % (s, clean) + "".join("  %8.2f" % dd for dd in dets) + "   %6.2f" % floor)
        print("MEDIAN det/lam: " + "  ".join("l=%g:%.2f" % (l, np.median(det_by_lam[l])) for l in lams))
        pt, lo, hi = boot_floor(floors)
        print("DETECTION FLOOR (min-over-lambda, per seed) median=%.2f  bootstrap 95%% CI [%.2f, %.2f]" % (pt, lo, hi))
        print("  -> if the CI lower bound stays well above 0.5, the AE is not evaded even by the adaptive attacker.")

if __name__ == "__main__":
    main()
