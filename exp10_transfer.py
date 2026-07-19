#!/usr/bin/env python3
"""EXP#10 -- BLACK-BOX SURROGATE-TRANSFER ATTACK (P2, disclosed future work, closes a named §8 gap).
Standard adversarial-ML transferability protocol: the attacker does NOT have gradient access to the
deployed TARGET model. Instead they train/obtain a SURROGATE model of the same architecture (here:
simply a DIFFERENT independently-trained seed of our own MAPPO -- the attacker is assumed capable of
training their own copy of the same architecture/algorithm, but not of exfiltrating the exact deployed
weights) and compute the bit-flip attack using the SURROGATE's gradients on the live observation. That
poisoned observation is then fed to the TARGET policy, whose real decisions determine team_return.
Round-robin seed pairing: seed1<-surrogate(seed2), seed2<-surrogate(seed3), seed3<-surrogate(seed1).
Compared against each target's own known WHITE-BOX damage (same seed as both surrogate and target,
i.e. the headline Table 2 numbers) to measure how much of the attack "transfers".
"""
import argparse, os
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

def load(ck, device):
    d = torch.load(ck, map_location=device)
    sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
    hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
    return sub, hq

def run_ep(env, target_sub, target_hq, attack_sub, device, ep_seed, k):
    """attack_sub: the SURROGATE subnet policy used only to COMPUTE the flip (None = no attack,
    i.e. clean baseline, or use target_sub itself for the white-box self-attack reference)."""
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            target_pol = target_hq if a == HQ else target_sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0] and attack_sub is not None:
                o = attack_bitflip(attack_sub, o, masks[a], k, iters=3, device=device)  # computed on SURROGATE
            acts[a] = act_of(target_pol, o, masks[a], device, True)  # ACTED by TARGET
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--pairs", default="1:2,2:3,3:1", help="target:surrogate seed pairs")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)

    print("=== EXP#10 SURROGATE-TRANSFER ATTACK (k=%d, n_eval=%d) ===" % (args.k, args.n_eval))
    print("%-18s %10s %10s %10s %10s %8s" % ("target<-surrogate", "clean", "whitebox", "transfer", "damage_t", "%_of_wb"))
    for pair in args.pairs.split(","):
        t_seed, s_seed = pair.split(":")
        target_sub, target_hq = load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % t_seed), device)
        surrogate_sub, _ = load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % s_seed), device)

        clean = np.mean([run_ep(env, target_sub, target_hq, None, device, args.base + i, 0) for i in range(args.n_eval)])
        whitebox = np.mean([run_ep(env, target_sub, target_hq, target_sub, device, args.base + i, args.k) for i in range(args.n_eval)])
        transfer = np.mean([run_ep(env, target_sub, target_hq, surrogate_sub, device, args.base + i, args.k) for i in range(args.n_eval)])

        dmg_wb = clean - whitebox
        dmg_tr = clean - transfer
        pct = 100 * dmg_tr / dmg_wb if dmg_wb != 0 else float("nan")
        print("seed%s<-seed%-9s %10.1f %10.1f %10.1f %10.1f %7.0f%%" %
              (t_seed, s_seed, clean, whitebox, transfer, dmg_tr, pct), flush=True)

if __name__ == "__main__":
    main()
