#!/usr/bin/env python3
"""HIGH-POWER SHARDED quality-spectrum attack.
Same measurement as spectrum_attack.py but (a) n_eval configurable high (50+), (b) SHARDED across
parallel workers so it finishes in hours not half a day, (c) writes per-EPISODE rows to CSV so the
analysis can bootstrap properly and pair clean-vs-attacked by episode.

Each shard takes checkpoints [shard::nshards]. Merge the CSVs, then run spectrum_hp_analyze.py.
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

def run_ep(env, sub, hq, device, ep_seed, k):
    torch.manual_seed(ep_seed)
    obs, _ = env.reset(seed=ep_seed)
    tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL)
        acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0]:
                o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_spectrum")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--base", type=int, default=100000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="/tmp/spectrum_hp")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)

    cks = sorted(glob.glob(os.path.join(args.ckpt_dir, "cage_none_seed*_u*.pt")),
                 key=lambda p: (int(re.search(r"seed(\d+)", p).group(1)), int(re.search(r"_u(\d+)", p).group(1))))
    mine = cks[args.shard::args.nshards]
    path = "%s_k%d_shard%d.csv" % (args.out, args.k, args.shard)
    f = open(path, "w"); f.write("seed,upd,ep,clean,attacked\n"); f.flush()
    print("shard %d/%d: %d ckpts, n_eval=%d, k=%d -> %s" % (args.shard, args.nshards, len(mine), args.n_eval, args.k, path), flush=True)

    for ck in mine:
        sd = int(re.search(r"seed(\d+)", ck).group(1)); up = int(re.search(r"_u(\d+)", ck).group(1))
        d = torch.load(ck, map_location=device)
        sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
        hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
        for i in range(args.n_eval):
            s = args.base + i
            c = run_ep(env, sub, hq, device, s, 0)
            a = run_ep(env, sub, hq, device, s, args.k)
            f.write("%d,%d,%d,%.2f,%.2f\n" % (sd, up, i, c, a)); f.flush()
        print("  done seed%d_u%d" % (sd, up), flush=True)
    f.close()
    print("SHARD %d COMPLETE" % args.shard, flush=True)

if __name__ == "__main__":
    main()
