#!/usr/bin/env python3
"""QUALITY-SPECTRUM ATTACK: attack defenders across a range of training budgets (=> clean skill)
and show the attack's absolute/relative damage does NOT shrink as the defender gets stronger.
Directly rebuts "the attack only works because the defender is weak."

For each checkpoint cage_none_seed{S}_u{U}.pt: measure clean vs bit-flip-attacked (sub0, k) team_return
on a COMMON eval-episode set, stochastic acting. Output a (clean_return, damage, damage_pct) table.
"""
import argparse, glob, os, re
import numpy as np, torch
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

def run_ep(env, sub, hq, device, ep_seed, k, target="sub0"):
    torch.manual_seed(ep_seed)
    obs, _ = env.reset(seed=ep_seed)
    tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL)
        acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0] and target == "sub0":
                o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
            acts[a] = act_of(pol, o, masks[a], device, True)  # stochastic
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot

def mean_ret(env, sub, hq, device, base, n, k):
    return float(np.mean([run_ep(env, sub, hq, device, base + i, k) for i in range(n)]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_spectrum")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)

    cks = sorted(glob.glob(os.path.join(args.ckpt_dir, "cage_none_seed*_u*.pt")),
                 key=lambda p: (int(re.search(r"seed(\d+)", p).group(1)), int(re.search(r"_u(\d+)", p).group(1))))
    if not cks:
        print("no spectrum checkpoints yet in", args.ckpt_dir); return
    print("=== QUALITY-SPECTRUM ATTACK (bit-flip sub0 k=%d, n_eval=%d, common eps) ===" % (args.k, args.n_eval))
    print("%-28s %10s %10s %8s %8s" % ("checkpoint", "clean", "attacked", "damage", "dmg_%"))
    rows = []
    for ck in cks:
        d = torch.load(ck, map_location=device)
        sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
        hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
        clean = mean_ret(env, sub, hq, device, args.base, args.n_eval, 0)
        atk = mean_ret(env, sub, hq, device, args.base, args.n_eval, args.k)
        dmg = clean - atk
        pct = 100 * dmg / abs(clean) if clean != 0 else 0.0
        name = os.path.basename(ck).replace("cage_none_", "").replace(".pt", "")
        print("%-28s %10.1f %10.1f %8.1f %7.1f%%" % (name, clean, atk, dmg, pct))
        rows.append((name, clean, atk, dmg, pct))
    # correlation: does damage shrink as clean improves? (clean less negative = better)
    if len(rows) >= 3:
        cl = np.array([r[1] for r in rows]); dm = np.array([r[3] for r in rows])
        c = np.corrcoef(cl, dm)[0, 1]
        print("\ncorr(clean_return, damage) = %.3f" % c)
        print("  [clean_return higher(=better)] vs [attack damage]; if damage does NOT fall as skill rises,")
        print("  the vulnerability is intrinsic, not a weak-defender artifact.")

if __name__ == "__main__":
    main()
