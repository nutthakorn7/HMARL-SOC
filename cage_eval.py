#!/usr/bin/env python3
"""
Fixed-eval for CAGE-4 trained checkpoints (the clean, low-variance comparison).

Loads cage_<arm>_seed<seed>.pt (sub + hq policies, + comm for comm arms), runs each on a COMMON
fixed set of eval episodes (env.reset(seed=EVAL_BASE+i)) and reports mean team_return. Greedy by
default (argmax masked); --stochastic samples (as-trained) — run both, since SOCEnv showed greedy
can misrepresent a stochastic policy. Parallelize with --shard I/N (CC4 is slow).

Run: PYTHONPATH=.../cyborg_cage4 ~/.venvs/cage/bin/python cage_eval.py --ckpt-dir checkpoints/cage_matrix2
"""
import argparse
import csv
import glob
import os
import re

import numpy as np
import torch

from cage_comm import CC4Comm, HQ_I, SUB_I
from cage_mappo import (Policy, make_env, masks_for, SUBNETS, HQ, ALL,
                        SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT)

CK_RE = re.compile(r"cage_(?P<arm>.+)_seed(?P<seed>\d+)\.pt$")


def act_of(policy, x_np, mask_np, device, stochastic):
    x = torch.as_tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
    mask = torch.as_tensor(mask_np, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, _ = policy.forward(x, mask)
        if stochastic:
            return int(torch.distributions.Categorical(logits=logits).sample().item())
        return int(torch.argmax(logits, dim=-1).item())


def eval_ckpt(path, arm, n_eval, eval_base, ep_steps, device, stochastic):
    ck = torch.load(path, map_location=device)
    use_comm = "comm" in ck
    d_m = int(ck["sub"]["body.0.weight"].shape[1]) - SUB_OBS   # infer comm_dim from policy input width
    sub = Policy(SUB_OBS + d_m, SUB_ACT).to(device); sub.load_state_dict(ck["sub"]); sub.eval()
    hq = Policy(HQ_OBS + d_m, HQ_ACT).to(device); hq.load_state_dict(ck["hq"]); hq.eval()
    comm = None
    if use_comm:
        comm = CC4Comm(d_m=d_m, comm_mode=arm, hq_obs=HQ_OBS, sub_obs=SUB_OBS).to(device)
        comm.load_state_dict(ck["comm"]); comm.eval()

    def msgs_now(obs):
        oh = obs[HQ].astype(np.float32)
        os_ = np.stack([obs[a].astype(np.float32) for a in SUBNETS])
        with torch.no_grad():
            m = comm.forward(torch.as_tensor(oh, device=device).unsqueeze(0),
                             torch.as_tensor(os_, device=device).unsqueeze(0))[0].cpu().numpy()
        return m[HQ_I], {SUBNETS[i]: m[SUB_I[i]] for i in range(4)}

    env = make_env(ep_steps, eval_base)
    if stochastic:
        torch.manual_seed(eval_base)
    returns = []
    for i in range(n_eval):
        obs, _ = env.reset(seed=eval_base + i)
        tot = 0.0
        for t in range(ep_steps):
            masks = masks_for(env, ALL)
            if use_comm:
                mh, ms = msgs_now(obs)
            acts = {}
            for a in ALL:
                o = obs[a].astype(np.float32)
                x = np.concatenate([o, (mh if a == HQ else ms[a])]) if use_comm else o
                acts[a] = act_of(hq if a == HQ else sub, x, masks[a], device, stochastic)
            obs, r, term, trunc, info = env.step(acts)
            tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
            done = False
            for d in (term, trunc):
                if isinstance(d, dict):
                    done = done or bool(d.get("__all__", False)) or all(d.get(a, False) for a in ALL)
            if done:
                break
        returns.append(tot)
    return float(np.mean(returns)), float(np.std(returns))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--eval-base", type=int, default=100000)
    ap.add_argument("--ep-steps", type=int, default=500)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
    device = torch.device("cpu")

    paths = sorted(glob.glob(os.path.join(args.ckpt_dir, "cage_*.pt")))
    si, sn = (int(x) for x in args.shard.split("/"))
    if sn > 1:
        paths = [p for k, p in enumerate(paths) if k % sn == si]
    mode = "stoch" if args.stochastic else "greedy"
    out = args.out or os.path.join(args.ckpt_dir, "eval_%s_shard%s.csv" % (mode, si if sn > 1 else "all"))
    print("cage_eval: %d ckpts | n_eval=%d | mode=%s | shard=%s" % (len(paths), args.n_eval, mode, args.shard))
    rows = []
    for p in paths:
        m = CK_RE.search(os.path.basename(p))
        if not m:
            continue
        arm, seed = m.group("arm"), m.group("seed")
        mean, sd = eval_ckpt(p, arm, args.n_eval, args.eval_base, args.ep_steps, device, args.stochastic)
        rows.append({"arm": arm, "seed": seed, "team_return": "%.1f" % mean, "std": "%.1f" % sd})
        print("  %-16s seed=%-3s | team_return=%9.1f (+-%.1f)" % (arm, seed, mean, sd), flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "seed", "team_return", "std"])
        w.writeheader()
        [w.writerow(r) for r in rows]
    print("wrote %d rows -> %s" % (len(rows), out))


if __name__ == "__main__":
    main()
