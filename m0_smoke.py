#!/usr/bin/env python3
"""M0: verify CyBORG CAGE-4 runs, probe the multi-agent interface, measure a random-blue baseline."""
import sys, statistics
import numpy as np

from CybORG import CybORG
from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, FiniteStateRedAgent
from CybORG.Agents.Wrappers import BlueEnterpriseWrapper


def make_env(steps=500, seed=42):
    sg = EnterpriseScenarioGenerator(
        blue_agent_class=SleepAgent,
        green_agent_class=EnterpriseGreenAgent,
        red_agent_class=FiniteStateRedAgent,
        steps=steps,
    )
    return BlueEnterpriseWrapper(env=CybORG(scenario_generator=sg, seed=seed))


def all_done(d):
    if isinstance(d, dict):
        vals = [v for k, v in d.items() if k != "__all__"]
        return bool(d.get("__all__", False)) or (len(vals) > 0 and all(vals))
    return bool(d)


def main():
    print("=== CC4 import + reset ===", flush=True)
    env = make_env()
    obs, info = env.reset()
    agents = sorted(obs.keys())
    print("reset OK | n_blue_agents=%d | %s" % (len(agents), agents), flush=True)
    for a in agents:
        try:
            aspace = env.action_space(a)
        except Exception as e:
            aspace = "space_err:%s" % repr(e)[:60]
        print("  %s: obs=%s act=%s" % (a, np.asarray(obs[a]).shape, aspace), flush=True)

    # one manual step
    acts = {a: env.action_space(a).sample() for a in agents}
    step_out = env.step(acts)
    print("step returns %d values" % len(step_out), flush=True)

    # ---- random-blue baseline ----
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    returns, lengths = [], []
    for ep in range(N):
        o, _ = env.reset(seed=1000 + ep)
        tot = 0.0
        steps = 0
        while True:
            acts = {a: env.action_space(a).sample() for a in agents}
            out = env.step(acts)
            r = out[1]
            term = out[2] if len(out) > 2 else False
            trunc = out[3] if len(out) > 3 else False
            if isinstance(r, dict):
                tot += sum(float(r[a]) for a in agents if a in r)
            else:
                tot += float(r)
            steps += 1
            if all_done(term) or all_done(trunc) or steps >= 500:
                break
        returns.append(tot)
        lengths.append(steps)
    print("=== RANDOM-BLUE baseline over %d eps ===" % N, flush=True)
    print("team_return: mean=%.1f  std=%.1f  min=%.1f  max=%.1f" %
          (statistics.mean(returns), statistics.pstdev(returns), min(returns), max(returns)), flush=True)
    print("ep_length: mean=%.1f" % statistics.mean(lengths), flush=True)
    print("M0_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
