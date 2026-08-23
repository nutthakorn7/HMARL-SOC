#!/usr/bin/env python3
"""EXP#14 -- VALUE-TARGETED ATTACK ON ATTNPOLICY (follow-up to the attribution check, exp12/13).

exp12/13 found the standard action-log-prob-surrogate bit-flip attack (attack_bitflip) causes the
AttnPolicy's chosen action to change 1.8-512x more often than a random baseline (real, above-chance
signal -- rules out gradient masking) but this does NOT translate into team-return damage (all 3
seeds near-zero/negative "damage" at k=40, vs 155.5-1473.5 on the MLP under the identical protocol).
The paper's own text names the open question this leaves unresolved: is attack_bitflip's objective
(minimize the clean-action log-prob, i.e. try to change WHICH action is picked) simply the wrong
surrogate for damaging this architecture, and would a VALUE-targeted attack (minimize the policy's
own critic estimate V(s) directly, instead of the actor's chosen action) succeed where it failed?

This script implements attack_value_bitflip: an exact structural copy of cage_attack.py's
attack_bitflip (same greedy, re-ranked, round-proof bit-flip search) with the loss function swapped
from the actor's log-prob of its clean action to the critic's own value estimate. Then it repeats
the identical k=40, 3-seed, same-protocol comparison as exp12's headline result, so the two are
directly comparable: same checkpoints, same budget, same episodes, same eval harness -- only the
attack's optimization objective differs.
"""
import argparse, os
import numpy as np, torch
from cage_mappo import make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from attn_policy import AttnPolicy

EP_STEPS = 500

def attack_value_bitflip(policy, obs, mask, k, iters=1, device="cpu"):
    """Same greedy round-proof bit-flip search as cage_attack.attack_bitflip, but the loss is the
    policy's OWN value estimate V(s) (minimize it -- drive the agent's self-assessment of the state
    down) instead of the actor's clean-action log-prob."""
    obs = np.asarray(obs, np.float32).copy()
    k = int(k)
    if k <= 0:
        return obs
    m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
    flipped = set()
    per_round = max(1, k // max(1, iters))
    while len(flipped) < k:
        x = torch.as_tensor(obs, device=device).unsqueeze(0).requires_grad_(True)
        _, value = policy.forward(x, m)
        loss = value[0]
        g, = torch.autograd.grad(loss, x)
        g = g[0].detach().cpu().numpy()
        flip_dir = 1.0 - 2.0 * obs
        score = g * flip_dir
        order = np.argsort(score)
        picked = 0
        for i in order:
            if i in flipped:
                continue
            obs[i] = 1.0 - obs[i]
            flipped.add(int(i)); picked += 1
            if picked >= per_round or len(flipped) >= k:
                break
    return obs

def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d

def run_ep(env, sub, hq, device, ep_seed, target, budget, iters, ep_steps, attack_fn):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    hit_sub = target in ("sub", "sub0", "all")
    tot = 0.0
    for t in range(ep_steps):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            do_attack = (a in SUBNETS and hit_sub) if target == "sub" else (a == SUBNETS[0] and target == "sub0")
            if budget > 0 and do_attack and attack_fn is not None:
                o = attack_fn(pol, o, masks[a], int(budget), iters, device)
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
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--base", type=int, default=100000)
    ap.add_argument("--ep-steps", type=int, default=500)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    device = torch.device("cpu")
    env = make_env(args.ep_steps, args.base)

    print("=== EXP#14 ATTNPOLICY VALUE-TARGETED ATTACK (target=sub, k=%d, n_eval=%d) ===" % (args.k, args.n_eval))
    print("%-8s %10s %10s %10s %10s" % ("seed", "clean", "attacked", "damage", "vs_action_dmg"))
    action_dmg = {"1": -56.6, "2": -34.7, "3": -110.7}  # exp12 headline, same protocol, for direct comparison
    for seed in args.seeds.split(","):
        ck = torch.load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % seed), map_location=device)
        sub = AttnPolicy(SUB_OBS, SUB_ACT); sub.load_state_dict(ck["sub"]); sub.eval()
        hq = AttnPolicy(HQ_OBS, HQ_ACT); hq.load_state_dict(ck["hq"]); hq.eval()
        clean = np.mean([run_ep(env, sub, hq, device, args.base + i, "sub", 0, args.iters, args.ep_steps, None)
                          for i in range(args.n_eval)])
        attacked = np.mean([run_ep(env, sub, hq, device, args.base + i, "sub", args.k, args.iters, args.ep_steps, attack_value_bitflip)
                             for i in range(args.n_eval)])
        damage = clean - attacked
        print("seed%-4s %10.1f %10.1f %10.1f %10.1f" % (seed, clean, attacked, damage, action_dmg.get(seed, float("nan"))), flush=True)

if __name__ == "__main__":
    main()
