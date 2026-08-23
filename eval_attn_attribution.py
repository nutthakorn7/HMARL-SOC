#!/usr/bin/env python3
"""EXP#13b -- ATTACK ATTRIBUTION FOR ATTNPOLICY (discriminating check requested before writing up
exp12/EXP#13's "no damage" result as robustness).

exp12 found the k=40 gradient-guided bit-flip attack (same protocol as the MLP Table 2 headline)
inflicts ~0 (in fact slightly negative) damage on the attention-body policy, in all 3 seeds -- unlike
the MLP, where the identical attack causes 155.5-1,473.5 damage. Before calling that "architecture
robustness" in the paper, rule out the alternative explanation: GRADIENT MASKING / obfuscated
gradients. AttnPolicy's mean-pooling could produce diffuse gradients that make attack_bitflip's
greedy saliency ranking degenerate toward random selection -- in which case "no damage" reflects a
broken attack, not a robust policy. This is exp4_attribution.py's exact logic (gradient-guided vs
L0-matched random flip, same k, same checkpoint) replayed against AttnPolicy instead of Policy.

Verdict:
  gradient-damage ~= random-damage ~= 0  -> attribution collapsed -> GRADIENT MASKING, not robustness.
  gradient-damage >> random-damage (even if both near the noise floor in absolute team-return terms)
    -> guidance still finding real signal -> genuine insensitivity is the better explanation.
"""
import argparse, glob, os
import numpy as np, torch
from cage_mappo import make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip
from attn_policy import AttnPolicy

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
    n_flipped_total = 0
    n_action_changes = 0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            clean_a = None
            if k > 0 and a == SUBNETS[0]:
                clean_a = act_of(pol, o, masks[a], device, False)  # greedy clean action, for action-change tracking
                if mode == "grad":
                    o2 = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
                elif mode == "rand":
                    o2 = randomflip(o, k, rng)
                else:
                    o2 = o
                n_flipped_total += int(np.sum(o2 != o))
                o = o2
            acts[a] = act_of(pol, o, masks[a], device, True)
            if clean_a is not None:
                atk_a = act_of(pol, o, masks[a], device, False)
                if atk_a != clean_a:
                    n_action_changes += 1
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot, n_action_changes

def mean_ret(env, sub, hq, device, base, n, k, mode):
    rets, changes = [], []
    for i in range(n):
        r, c = run_ep(env, sub, hq, device, base + i, k, mode)
        rets.append(r); changes.append(c)
    return np.array(rets), np.array(changes)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_attn")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    print("=== EXP#13b ATTNPOLICY ATTRIBUTION (sub0, k=%d, n_eval=%d) ===" % (args.k, args.n_eval))
    print("%-8s %9s %9s %9s %9s %10s %10s %10s" %
          ("seed", "clean", "d_grad", "d_rand", "grad/rand", "actchg_grad", "actchg_rand", "verdict"))
    g_all, r_all = [], []
    for seed in args.seeds.split(","):
        ck = torch.load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % seed), map_location=device)
        sub = AttnPolicy(SUB_OBS, SUB_ACT); sub.load_state_dict(ck["sub"]); sub.eval()
        hq = AttnPolicy(HQ_OBS, HQ_ACT); hq.load_state_dict(ck["hq"]); hq.eval()
        clean, _ = mean_ret(env, sub, hq, device, args.base, args.n_eval, 0, "none")
        grad, chg_g = mean_ret(env, sub, hq, device, args.base, args.n_eval, args.k, "grad")
        rand, chg_r = mean_ret(env, sub, hq, device, args.base, args.n_eval, args.k, "rand")
        dg = clean.mean() - grad.mean()
        dr = clean.mean() - rand.mean()
        ratio = dg / dr if dr != 0 else float("inf")
        g_all.append(dg); r_all.append(dr)
        verdict = "GRAD>>RAND(real signal)" if dg > 1.8 * dr and dg > 20 else \
                  ("both~0(MASKING)" if abs(dg) < 20 and abs(dr) < 20 else "ambiguous")
        print("seed%-4s %9.1f %9.1f %9.1f %9.2f %10.1f %10.1f  %s" %
              (seed, clean.mean(), dg, dr, ratio, chg_g.mean(), chg_r.mean(), verdict), flush=True)
    g_all, r_all = np.array(g_all), np.array(r_all)
    print("\nPOOLED: mean gradient-damage=%.1f | mean random-damage=%.1f | ratio=%.2f" %
          (g_all.mean(), r_all.mean(), g_all.mean() / r_all.mean() if r_all.mean() else float("inf")))

if __name__ == "__main__":
    main()
