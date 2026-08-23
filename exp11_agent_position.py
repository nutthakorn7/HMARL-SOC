#!/usr/bin/env python3
"""EXP#11 -- AGENT-POSITION ASYMMETRY DIAGNOSTIC (P2, descriptive, closes an "unresolved" note in
Section 8). Section 7.5's which-agent ablation found sub0/sub2 genuinely attackable (positive
team-return damage) but sub1/sub3 not, under ONE SHARED subnet policy (identical weights for all
four agents -- see cage_mappo.py: `sub = Policy(...)` is a single object applied to all of
blue_agent_0..3). Since the weights are literally identical, an agent-specific "policy dynamics"
explanation does not apply; the only thing that can differ across agents is the LOCAL STATE
DISTRIBUTION each one sees. This script measures, per agent, on a clean rollout under the standard
FiniteStateRedAgent:
  (a) mean active-bit fraction of the observation (mean(obs)) -- how much "real signal" is normally
      present to suppress, motivated by Section 7.5's suppress-only finding that suppression (not
      fabrication) is what does the damage;
  (b) mean achievable log-prob drop from a k=20 gradient-guided bit-flip AT THAT STATE (the exact
      quantity attack_bitflip's greedy search minimizes) -- i.e. local attack "leverage" without
      running a full adversarial episode.
Both are reported purely DESCRIPTIVELY (n=5 agents is far too small for a correlation p-value) next
to the already-known Section 7.5 per-agent team-return damage, to see whether the qualitative
ranking lines up. If it doesn't cleanly separate sub0/sub2 from sub1/sub3, this is reported as
inconclusive -- not forced into a story.
"""
import argparse, os
import numpy as np, torch
from cage_mappo import Policy, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_attack import attack_bitflip

EP_STEPS = 500
KNOWN_DAMAGE = {SUBNETS[0]: 859, SUBNETS[1]: -217, SUBNETS[2]: 465, SUBNETS[3]: -390, HQ: 535}

def make_env_red(steps, seed):
    from CybORG import CybORG
    from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
    from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, FiniteStateRedAgent
    from CybORG.Agents.Wrappers import BlueEnterpriseWrapper
    sg = EnterpriseScenarioGenerator(blue_agent_class=SleepAgent, green_agent_class=EnterpriseGreenAgent,
                                     red_agent_class=FiniteStateRedAgent, steps=steps)
    return BlueEnterpriseWrapper(env=CybORG(scenario_generator=sg, seed=seed))

def load(ck, device):
    d = torch.load(ck, map_location=device)
    sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
    hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
    return sub, hq

def clean_action_logprob_drop(policy, obs, mask, k, device):
    """Achievable drop in the clean-argmax-action log-prob from a k-bit gradient-guided flip at
    this exact state -- the quantity attack_bitflip greedily minimizes. Positive = real leverage."""
    m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
    x0 = torch.as_tensor(np.asarray(obs, np.float32), device=device).unsqueeze(0)
    with torch.no_grad():
        logits0, _ = policy.forward(x0, m)
        a0 = int(logits0.argmax())
        lp0 = torch.log_softmax(logits0, dim=-1)[0, a0].item()
    flipped = attack_bitflip(policy, obs, mask, k, iters=3, device=device)
    xf = torch.as_tensor(flipped, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logitsf, _ = policy.forward(xf, m)
        lpf = torch.log_softmax(logitsf, dim=-1)[0, a0].item()
    return lp0 - lpf

def act_greedy_stochastic(policy, obs, mask, device):
    x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    m = torch.as_tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, _ = policy.forward(x, m)
        return int(torch.distributions.Categorical(logits=logits).sample().item())

def collect_diag(env, sub, hq, device, ep_seed, k, sample_every):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    active = {a: [] for a in ALL}
    leverage = {a: [] for a in ALL}
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            active[a].append(float(np.mean(o)))
            if t % sample_every == 0:
                leverage[a].append(clean_action_logprob_drop(pol, o, masks[a], k, device))
            acts[a] = act_greedy_stochastic(pol, o, masks[a], device)
        obs, r, term, trunc, info = env.step(acts)
        d = False
        for x in (term, trunc):
            if isinstance(x, dict):
                d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
        if d:
            break
    return active, leverage

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-ep", type=int, default=3)
    ap.add_argument("--sample-every", type=int, default=5, help="compute the (expensive) leverage metric every N steps")
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    device = torch.device("cpu")
    seeds = args.seeds.split(",")
    env = make_env_red(EP_STEPS, args.base)

    print("=== EXP#11 AGENT-POSITION ASYMMETRY DIAGNOSTIC (k=%d, %d seeds x %d episodes) ===" % (args.k, len(seeds), args.n_ep))
    print("Descriptive only -- n=5 agents is too small for a correlation test. Compare qualitative")
    print("ranking against Section 7.5's known per-agent team-return damage.\n")
    agg_active = {a: [] for a in ALL}
    agg_lev = {a: [] for a in ALL}
    for s in seeds:
        ck = os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % s)
        if not os.path.exists(ck):
            continue
        sub, hq = load(ck, device)
        for i in range(args.n_ep):
            active, leverage = collect_diag(env, sub, hq, device, args.base + int(s) * 1000 + i, args.k, args.sample_every)
            for a in ALL:
                agg_active[a].extend(active[a])
                agg_lev[a].extend(leverage[a])
        print("  seed%s done" % s, flush=True)

    print("\n%-14s %10s %10s %14s %12s" % ("agent", "mean_active", "mean_lev", "n_lev_samples", "known_damage"))
    for a in ALL:
        mact = float(np.mean(agg_active[a])) if agg_active[a] else float("nan")
        mlev = float(np.mean(agg_lev[a])) if agg_lev[a] else float("nan")
        label = "HQ" if a == HQ else a.replace("blue_agent_", "sub")
        print("%-14s %10.4f %10.4f %14d %12d" % (label, mact, mlev, len(agg_lev[a]), KNOWN_DAMAGE[a]))

    print("\nRead: does the ranking of mean_active / mean_lev line up with known_damage")
    print("(sub0=859, sub2=465, HQ=535 attackable  vs  sub1=-217, sub3=-390 not)?")
    print("If it does not cleanly separate the two groups, report as inconclusive/still open.")

if __name__ == "__main__":
    main()
