#!/usr/bin/env python3
"""M0 gate on CC4: does a white-box obs attack degrade the frozen CC4 defender (team_return)?
Attack the HQ agent, the subnets, or all, over an epsilon sweep, on common episodes."""
import argparse
import csv
import os

import numpy as np
import torch

from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_policy, attack_bitflip


def run_ep(env, sub, hq, device, ep_seed, target, budget, iters, ep_steps, stochastic, bitflip):
    if stochastic:
        torch.manual_seed(ep_seed)
    obs, _ = env.reset(seed=ep_seed)
    hit_hq = target in ("hq", "all")
    hit_sub = target in ("sub", "sub0", "all")
    tot = 0.0
    for t in range(ep_steps):
        masks = masks_for(env, ALL)
        acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            do_attack = (a == HQ and hit_hq) or (a == SUBNETS[0] and target == "sub0") or (a in SUBNETS and hit_sub and target != "sub0")
            if budget > 0 and do_attack:
                o = (attack_bitflip(pol, o, masks[a], int(budget), iters, device) if bitflip
                     else attack_policy(pol, o, masks[a], budget, iters, device))
            acts[a] = act_of(pol, o, masks[a], device, stochastic)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        done = False
        for d in (term, trunc):
            if isinstance(d, dict):
                done = done or bool(d.get("__all__", False)) or all(d.get(a, False) for a in ALL)
        if done:
            break
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/cage_matrix2/cage_none_seed1.pt")
    ap.add_argument("--targets", default="none,hq,sub,all")
    ap.add_argument("--eps", default="0,0.5,1.0")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--eval-base", type=int, default=100000)
    ap.add_argument("--ep-steps", type=int, default=500)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--bitflip", action="store_true", help="bit-flip attack (--eps values are k=#bits flipped); round-proof")
    ap.add_argument("--out", default="checkpoints/cage_attack_m0.csv")
    args = ap.parse_args()
    stochastic = not args.greedy
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    device = torch.device("cpu")

    ck = torch.load(args.ckpt, map_location=device)
    d_m = int(ck["sub"]["body.0.weight"].shape[1]) - SUB_OBS   # 0 for none
    sub = Policy(SUB_OBS + d_m, SUB_ACT).to(device); sub.load_state_dict(ck["sub"]); sub.eval()
    hq = Policy(HQ_OBS + d_m, HQ_ACT).to(device); hq.load_state_dict(ck["hq"]); hq.eval()
    assert d_m == 0, "M0 gate uses the no-comm baseline (none arm)"
    env = make_env(args.ep_steps, args.eval_base)

    rows = []
    print("CC4 M0: ckpt=%s | n_eval=%d | iters=%d | %s" %
          (os.path.basename(args.ckpt), args.n_eval, args.iters, "greedy" if args.greedy else "stochastic"))
    print("%-6s %6s | %12s" % ("target", "eps", "team_return"))
    for target in args.targets.split(","):
        for eps in [float(e) for e in args.eps.split(",")]:
            if target == "none" and eps > 0:
                continue
            rets = [run_ep(env, sub, hq, device, args.eval_base + i, target, eps, args.iters, args.ep_steps, stochastic, args.bitflip)
                    for i in range(args.n_eval)]
            row = {"target": target, "eps": eps, "team_return": float(np.mean(rets)), "std": float(np.std(rets))}
            rows.append(row)
            print("%-6s %6.2f | %10.1f (+-%.0f)" % (target, eps, row["team_return"], row["std"]), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["target", "eps", "team_return", "std"]); w.writeheader()
        [w.writerow(r) for r in rows]
    base = next((r for r in rows if r["target"] == "none"), None)
    maxeps = max(float(e) for e in args.eps.split(","))
    if base:
        print("\n=== CC4 ATTACK EFFECT (eps=%.2f) vs clean %.1f ===" % (maxeps, base["team_return"]))
        for r in sorted((r for r in rows if r["target"] != "none" and abs(r["eps"] - maxeps) < 1e-9),
                        key=lambda r: r["team_return"]):
            drop = base["team_return"] - r["team_return"]
            print("  attack %-4s -> %10.1f  (%+.0f)  %s" %
                  (r["target"], r["team_return"], -drop, "BITES" if drop > 300 else ""))
    print("wrote %d rows -> %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
