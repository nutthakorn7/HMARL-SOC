#!/usr/bin/env python3
"""EXP#18b -- does the attention policy survive the stronger BEAM attack? (second gating test).
The §8 "attention takes ~8x less damage than the MLP" claim was validated against the first-order
attack. EXP#17 showed a beam search ~doubles MLP damage; this checks whether a beam attack closes the
attention gap. Runs first-order vs beam at the identical headline protocol (k=20, sub0) on the three
attention checkpoints. attack_beam calls only policy.forward(x,mask), which AttnPolicy implements with
the same signature, so it works unmodified."""
import argparse, os
import numpy as np, torch
from cage_mappo import make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip
from attn_policy import AttnPolicy
from exp17_stronger_attack import attack_beam

EP_STEPS = 500
def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d
def run_ep(env, sub, hq, device, ep_seed, k, mode, beam):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed); tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0]:
                if mode == "firstorder":
                    o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
                elif mode == "beam":
                    o = attack_beam(pol, o, masks[a], k, device, beam=beam)
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_attn")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3"))); device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    print("=== EXP#18b ATTENTION vs BEAM (k=%d/sub0, n=%d) ===" % (args.k, args.n_eval), flush=True)
    print("%-6s %9s %9s %9s | MLP beam ref ~1727" % ("seed", "clean", "d_1st", "d_beam"), flush=True)
    for seed in args.seeds.split(","):
        ck = torch.load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % seed), map_location=device)
        sub = AttnPolicy(SUB_OBS, SUB_ACT); sub.load_state_dict(ck["sub"]); sub.eval()
        hq = AttnPolicy(HQ_OBS, HQ_ACT); hq.load_state_dict(ck["hq"]); hq.eval()
        clean = np.mean([run_ep(env, sub, hq, device, args.base+i, 0, "none", args.beam) for i in range(args.n_eval)])
        d1 = clean - np.mean([run_ep(env, sub, hq, device, args.base+i, args.k, "firstorder", args.beam) for i in range(args.n_eval)])
        db = clean - np.mean([run_ep(env, sub, hq, device, args.base+i, args.k, "beam", args.beam) for i in range(args.n_eval)])
        print("%-6s %9.1f %9.1f %9.1f" % (seed, clean, d1, db), flush=True)
if __name__ == "__main__":
    main()
