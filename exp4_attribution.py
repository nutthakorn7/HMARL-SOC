#!/usr/bin/env python3
"""EXP#4 — ATTACK ATTRIBUTION (reviewer P1, cheap, dispositive).
Is the attack's damage due to gradient GUIDANCE, or would 'any k flips' hurt as much?
Compare, per frozen checkpoint on common eps: clean | gradient bit-flip (k) | L0-matched RANDOM flip (k).
If gradient-damage >> random-damage, the guidance is what matters (attack is not a generic-corruption artifact),
and it justifies calling the attack a targeted adversarial perturbation rather than noise.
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
        masks = masks_for(env, ALL)
        acts = {}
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    cks = sorted(glob.glob(os.path.join(args.ckpt_dir, "cage_none_seed*.pt")))
    cks = [c for c in cks if "_u" not in os.path.basename(c)]   # final checkpoints only
    print("=== EXP#4 ATTACK ATTRIBUTION (sub0, k=%d, n_eval=%d, common eps) ===" % (args.k, args.n_eval))
    print("%-22s %9s %9s %9s %9s %9s" % ("checkpoint", "clean", "d_grad", "d_rand", "grad/rand", "seed_verdict"))
    g_all, r_all = [], []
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
        g_all.append(dg); r_all.append(dr)
        name = os.path.basename(ck).replace("cage_", "").replace(".pt", "")
        verdict = "grad>>rand" if dg > 1.8 * dr else ("grad>rand" if dg > dr else "rand>=grad")
        print("%-22s %9.1f %9.1f %9.1f %9.2f  %s" % (name, clean.mean(), dg, dr, ratio, verdict))
    g_all, r_all = np.array(g_all), np.array(r_all)
    print("\nPOOLED: mean gradient-damage=%.1f | mean random-damage=%.1f | ratio=%.2f" %
          (g_all.mean(), r_all.mean(), g_all.mean() / r_all.mean() if r_all.mean() else float("inf")))
    print("Interpretation: ratio >> 1 => damage comes from gradient GUIDANCE, not generic k-bit corruption.")

if __name__ == "__main__":
    main()
