#!/usr/bin/env python3
"""Deep probe of CC4: obs structure, action masking, reward structure, done semantics."""
import numpy as np
from CybORG import CybORG
from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, FiniteStateRedAgent
from CybORG.Agents.Wrappers import BlueEnterpriseWrapper

sg = EnterpriseScenarioGenerator(blue_agent_class=SleepAgent,
                                 green_agent_class=EnterpriseGreenAgent,
                                 red_agent_class=FiniteStateRedAgent, steps=100)
env = BlueEnterpriseWrapper(env=CybORG(scenario_generator=sg, seed=42))
obs, info = env.reset()
agents = sorted(obs.keys())
print("agents:", agents)
print("reset info keys:", list(info.keys()) if isinstance(info, dict) else type(info))
if isinstance(info, dict):
    for a in agents[:1]:
        ia = info.get(a, {})
        print("  info[%s] keys:" % a, list(ia.keys()) if isinstance(ia, dict) else type(ia))

# ---- action masking? ----
print("\n=== action mask probe ===")
for meth in ["action_mask", "get_action_mask", "action_masks"]:
    print("  env has %s:" % meth, hasattr(env, meth))
# BlueEnterpriseWrapper often exposes masks via env.action_mask(agent) or in obs tail
for a in agents:
    m = None
    if hasattr(env, "action_mask"):
        try: m = env.action_mask(a)
        except Exception as e: m = "err:%s" % repr(e)[:50]
    print("  %s: action_mask -> %s" % (a, (np.asarray(m).shape if isinstance(m, (list, np.ndarray)) else m)))

# ---- reward structure over a few steps ----
print("\n=== reward over 5 random steps ===")
for t in range(5):
    acts = {a: env.action_space(a).sample() for a in agents}
    out = env.step(acts)
    obs2, r, term, trunc, info2 = (out + (None,)*5)[:5]
    print("  step %d: reward=%s term=%s trunc=%s" % (
        t,
        {a: round(float(r[a]), 2) for a in agents} if isinstance(r, dict) else r,
        (term if not isinstance(term, dict) else {k: term[k] for k in list(term)[:2]}),
        (trunc if not isinstance(trunc, dict) else {k: trunc[k] for k in list(trunc)[:2]})))

# ---- obs dtype/range ----
print("\n=== obs stats ===")
for a in [agents[0], agents[-1]]:
    o = np.asarray(obs[a])
    print("  %s: shape=%s dtype=%s min=%.2f max=%.2f nonzero=%d/%d" % (
        a, o.shape, o.dtype, o.min(), o.max(), int((o != 0).sum()), o.size))

# ---- does env expose action labels / mask in info during step? ----
print("\n=== info during step (agent_0) ===")
acts = {a: env.action_space(a).sample() for a in agents}
out = env.step(acts)
info3 = out[4] if len(out) > 4 else {}
if isinstance(info3, dict) and agents[0] in info3:
    ia = info3[agents[0]]
    print("  info[agent_0] keys:", list(ia.keys()) if isinstance(ia, dict) else type(ia))
    if isinstance(ia, dict):
        for k, v in ia.items():
            vv = np.asarray(v).shape if isinstance(v, (list, np.ndarray)) else (str(v)[:60])
            print("    %s: %s" % (k, vv))
print("PROBE_DONE")
