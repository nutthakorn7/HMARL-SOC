#!/usr/bin/env python3
"""EXP#5 — GENERALIZATION (reviewer P1, highest-value remaining).
Two questions the reviewers raised:
  (A) WHICH-AGENT: all headline attack results target sub0 (the most-attackable). Is that a selection
      artifact? Attack each of sub0..sub3 and HQ at fixed k and report the per-agent damage distribution.
  (B) MULTI-RED: all results use FiniteStateRedAgent. Does the attack (and the defender's clean skill)
      hold under DIFFERENT red behaviors (DiscoveryFSRed, RandomSelectRed)? Attack sub0 under each red.
Frozen matrix2 checkpoints, stochastic acting, common eps. team_return on official scale.
"""
import argparse, glob, os, re
import numpy as np, torch
from cage_mappo import Policy, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip

EP_STEPS = 500

def make_env_red(steps, seed, red_cls):
    from CybORG import CybORG
    from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
    from CybORG.Agents import SleepAgent, EnterpriseGreenAgent
    from CybORG.Agents.Wrappers import BlueEnterpriseWrapper
    sg = EnterpriseScenarioGenerator(blue_agent_class=SleepAgent, green_agent_class=EnterpriseGreenAgent,
                                     red_agent_class=red_cls, steps=steps)
    return BlueEnterpriseWrapper(env=CybORG(scenario_generator=sg, seed=seed))

def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d

def run_ep(env, sub, hq, device, ep_seed, k, target):   # target: None or an agent name
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == target:
                o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot

def mean_ret(env, sub, hq, device, base, n, k, target):
    return float(np.mean([run_ep(env, sub, hq, device, base + i, k, target) for i in range(n)]))

def load(ck, device):
    d = torch.load(ck, map_location=device)
    sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
    hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
    return sub, hq

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=12)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    device = torch.device("cpu")
    seeds = args.seeds.split(",")
    cks = [os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % s) for s in seeds]
    cks = [c for c in cks if os.path.exists(c)]
    from CybORG.Agents import FiniteStateRedAgent, DiscoveryFSRed, RandomSelectRedAgent

    # (A) WHICH-AGENT: FiniteStateRed, attack each agent
    print("=== EXP#5A WHICH-AGENT (k=%d, n=%d, FiniteStateRed, damage vs clean per attacked agent) ===" % (args.k, args.n_eval))
    print("%-12s %9s %9s %9s %9s %9s %9s" % ("ckpt", "clean", "d@sub0", "d@sub1", "d@sub2", "d@sub3", "d@HQ"))
    envA = make_env_red(EP_STEPS, args.base, FiniteStateRedAgent)
    tgts = [SUBNETS[0], SUBNETS[1], SUBNETS[2], SUBNETS[3], HQ]
    aggA = {t: [] for t in tgts}
    for ck in cks:
        sub, hq = load(ck, device)
        clean = mean_ret(envA, sub, hq, device, args.base, args.n_eval, 0, None)
        dmg = [clean - mean_ret(envA, sub, hq, device, args.base, args.n_eval, args.k, t) for t in tgts]
        for t, dd in zip(tgts, dmg):
            aggA[t].append(dd)
        nm = re.search(r"seed(\d+)", ck).group(0)
        print("%-12s %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f" % (nm, clean, *dmg))
    print("MEAN damage/agent: " + " ".join("%s=%.0f" % (t.replace("blue_agent_", "a"), np.mean(aggA[t])) for t in tgts))
    print("  -> is sub0 uniquely attackable, or do sub1-3 bite similarly? (selection-artifact check)\n")

    # (B) MULTI-RED: attack sub0 under different red behaviors
    print("=== EXP#5B MULTI-RED (k=%d, n=%d, attack sub0, clean & damage per red behavior) ===" % (args.k, args.n_eval))
    print("%-12s %-16s %9s %9s %9s" % ("ckpt", "red", "clean", "attacked", "damage"))
    reds = [("FiniteStateRed", FiniteStateRedAgent), ("DiscoveryFSRed", DiscoveryFSRed), ("RandomSelectRed", RandomSelectRedAgent)]
    aggB = {r[0]: [] for r in reds}
    for ck in cks:
        sub, hq = load(ck, device)
        for rn, rc in reds:
            envB = make_env_red(EP_STEPS, args.base, rc)
            clean = mean_ret(envB, sub, hq, device, args.base, args.n_eval, 0, None)
            atk = mean_ret(envB, sub, hq, device, args.base, args.n_eval, args.k, SUBNETS[0])
            aggB[rn].append(clean - atk)
            nm = re.search(r"seed(\d+)", ck).group(0)
            print("%-12s %-16s %9.1f %9.1f %9.1f" % (nm, rn, clean, atk, clean - atk))
    print("MEAN damage/red: " + " ".join("%s=%.0f" % (rn, np.mean(aggB[rn])) for rn, _ in reds))
    print("  -> does the attack bite across attacker behaviors (generalization)?")

if __name__ == "__main__":
    main()
