#!/usr/bin/env python3
"""EXP#15 -- SPECTRUM ATTACK ATTRIBUTION (the pivotal control the KBS reviewer panel flagged).

The paper's central claims (Result 1: clean score does not predict robustness; Result 2: damage
falls with training budget => defender becomes more ROBUST) both rest on the assumption that the
gradient-guided bit-flip's DAMAGE is a genuine adversarial signal at every point on the training
spectrum. The reviewer panel's single highest-leverage objection: this is only tested on the FINAL
checkpoints (exp4_attribution.py, cage_matrix2). If, at HIGH training budget, the gradient attack's
damage collapses toward the L0-matched RANDOM-flip baseline, then Result 2 is not "the defender
becomes robust" -- it is "the attack loses traction as the policy sharpens," and the SAME mechanism
mechanically produces Result 1's null. This script runs exactly exp4's gradient-vs-random control,
but across the full u20..u200 spectrum checkpoints (cage_spectrum, seeds 6/7/8/9) at the spectrum's
own protocol (k=20, n=50, common episode set), so gradient-damage and random-damage can be regressed
on training budget side by side.

Read-out:
  - gradient-damage stays >> random-damage across the whole spectrum  -> Result 2 = real robustness.
  - gradient/random gap collapses at high budget                      -> Result 2 = attack losing
    traction (attack-artifact), and the central claim must be rescoped.
Shardable by --seed so the four seeds run in parallel on a free machine.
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

def randomflip(obs, k, rng):
    obs = obs.copy()
    if k <= 0:
        return obs
    idx = rng.choice(len(obs), size=min(k, len(obs)), replace=False)
    obs[idx] = 1.0 - obs[idx]
    return obs

def run_ep(env, sub, hq, device, ep_seed, k, mode):   # mode: none|grad|rand
    torch.manual_seed(ep_seed)
    obs, _ = env.reset(seed=ep_seed)
    rng = np.random.default_rng(1234567 + ep_seed)
    tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0]:
                if mode == "grad":
                    o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
                elif mode == "rand":
                    o = randomflip(o, k, rng)
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot

def mean_ret(env, sub, hq, device, base, n, k, mode):
    return np.array([run_ep(env, sub, hq, device, base + i, k, mode) for i in range(n)])

def upd_of(name):
    m = re.search(r"_u(\d+)", name)
    return int(m.group(1)) if m else 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_spectrum")
    ap.add_argument("--seed", required=True, help="spectrum seed to shard on: 6/7/8/9")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    cks = sorted(glob.glob(os.path.join(args.ckpt_dir, "cage_none_seed%s_u*.pt" % args.seed)), key=lambda c: upd_of(os.path.basename(c)))
    print("=== EXP#15 SPECTRUM ATTRIBUTION seed%s (sub0, k=%d, n_eval=%d, common eps) ===" % (args.seed, args.k, args.n_eval), flush=True)
    print("%-22s %6s %9s %9s %9s %9s" % ("checkpoint", "upd", "clean", "d_grad", "d_rand", "grad/rand"), flush=True)
    for ck in cks:
        d = torch.load(ck, map_location=device)
        sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
        hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
        clean = mean_ret(env, sub, hq, device, args.base, args.n_eval, 0, "none")
        grad = mean_ret(env, sub, hq, device, args.base, args.n_eval, args.k, "grad")
        rand = mean_ret(env, sub, hq, device, args.base, args.n_eval, args.k, "rand")
        dg = clean.mean() - grad.mean()
        dr = clean.mean() - rand.mean()
        ratio = dg / dr if dr != 0 else float("inf")
        name = os.path.basename(ck).replace("cage_", "").replace(".pt", "")
        print("%-22s %6d %9.1f %9.1f %9.1f %9.2f" % (name, upd_of(name), clean.mean(), dg, dr, ratio), flush=True)

if __name__ == "__main__":
    main()
