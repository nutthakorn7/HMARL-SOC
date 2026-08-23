#!/usr/bin/env python3
"""EXP#13 -- attention-architecture robustness check (closes the "Architecture scope" limitation
in Section 8). Exact same attack protocol as the MLP headline (Table 2 / RESULTS_LOG.md #2):
run_cage_attack_m0.py --targets none,sub --eps "0,40" --bitflip --n-eval 15, replayed here against
the AttnPolicy checkpoints instead of cage_mappo.Policy. Logic is a direct copy of
run_cage_attack_m0.py's run_ep()/main() with Policy swapped for AttnPolicy (cage_attack.py's
attack_bitflip only calls policy.forward(x, mask), which AttnPolicy implements with an identical
signature -- see attn_policy.py's docstring)."""
import argparse, os
import numpy as np, torch
from cage_mappo import make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip
from attn_policy import AttnPolicy

def run_ep(env, sub, hq, device, ep_seed, target, budget, iters, ep_steps, bitflip):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    hit_hq = target in ("hq", "all"); hit_sub = target in ("sub", "sub0", "all")
    tot = 0.0
    for t in range(ep_steps):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            do_attack = (a == HQ and hit_hq) or (a == SUBNETS[0] and target == "sub0") or (a in SUBNETS and hit_sub and target != "sub0")
            if budget > 0 and do_attack and bitflip:
                o = attack_bitflip(pol, o, masks[a], int(budget), iters, device)
            acts[a] = act_of(pol, o, masks[a], device, True)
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
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_attn")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--targets", default="none,sub")
    ap.add_argument("--eps", default="0,40")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--eval-base", type=int, default=100000)
    ap.add_argument("--ep-steps", type=int, default=500)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    device = torch.device("cpu")
    env = make_env(args.ep_steps, args.eval_base)

    print("=== EXP#13 ATTNPOLICY ATTACK (same protocol as MLP Table 2) ===")
    print("%-6s %-6s %6s | %12s" % ("seed", "target", "eps", "team_return"))
    for seed in args.seeds.split(","):
        ck = torch.load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % seed), map_location=device)
        sub = AttnPolicy(SUB_OBS, SUB_ACT).to(device); sub.load_state_dict(ck["sub"]); sub.eval()
        hq = AttnPolicy(HQ_OBS, HQ_ACT).to(device); hq.load_state_dict(ck["hq"]); hq.eval()
        rows = {}
        for target in args.targets.split(","):
            for eps in [float(e) for e in args.eps.split(",")]:
                if target == "none" and eps > 0:
                    continue
                rets = [run_ep(env, sub, hq, device, args.eval_base + i, target, eps, args.iters, args.ep_steps, True)
                        for i in range(args.n_eval)]
                rows[(target, eps)] = float(np.mean(rets))
                print("%-6s %-6s %6.2f | %10.1f" % (seed, target, eps, rows[(target, eps)]), flush=True)
        clean = rows.get(("none", 0.0))
        maxeps = max(float(e) for e in args.eps.split(","))
        attacked = rows.get(("sub", maxeps))
        if clean is not None and attacked is not None:
            print("  seed%s DAMAGE = %.1f (clean %.1f -> attacked %.1f)" % (seed, clean - attacked, clean, attacked), flush=True)

if __name__ == "__main__":
    main()
