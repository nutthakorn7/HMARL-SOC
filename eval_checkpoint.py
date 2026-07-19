#!/usr/bin/env python3
"""
Fixed-eval harness for HMARL-SOC (journal extension).

WHY: training (train_fast.py, async actor-learner) is nondeterministic and its
trailing-window metrics include exploration noise + nonstationarity. To compare the
FINAL policies fairly we freeze each checkpoint and run it GREEDILY (no exploration)
on a COMMON, fixed set of evaluation episodes. Because every agent is deterministic in
eval mode (SC argmax, TH mean, AT argmax, RO no-noise) and comm.rollout is no-grad,
the ONLY randomness left is the env RNG, which we fix per episode via
env.reset(seed=EVAL_BASE+i) — identical scenarios across all checkpoints. This yields a
low-variance, approximately-paired estimate suitable for the FPR comparison.

Mirrors train_fast.py's worker construction (lines ~50-156) exactly, except:
  - SC uses greedy argmax over actor probs (train samples the categorical).
  - TH/AT/RO called with evaluate=True (deterministic).

Run ON THE MINI (the package's env files are cloud-only locally). Python 3.9-safe.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import torch
import yaml

from hmarl_soc.env.soc_env import SOCEnv
from hmarl_soc.agents.strategic_coordinator import StrategicCoordinator
from hmarl_soc.agents.threat_hunter import ThreatHunter
from hmarl_soc.agents.alert_triage import AlertTriage
from hmarl_soc.agents.response_orchestrator import ResponseOrchestrator
from hmarl_soc.core.communication import CommunicationModule

CKPT_RE = re.compile(r"checkpoint_(?P<arm>.+)_seed(?P<seed>\d+)_(?P<sub>final|best|ep\d+)\.pt$")


def comm_mode_for(arm):
    """The comm_mode a given arm was trained with (only self.comm_mode gates forward)."""
    if "meanpool" in arm:
        return "meanpool"
    if "no_hier" in arm:
        return "no_hier"
    if "vertical" in arm:
        return "vertical_only"
    if "lateral" in arm:
        return "lateral_only"
    return "attn"          # A1, C1, C1b, and any plain attn arm


def build_agents(config, comm_dim, device):
    sc_cfg = config["agents"]["strategic_coordinator"]
    th_cfg = config["agents"]["threat_hunter"]
    at_cfg = config["agents"]["alert_triage"]
    ro_cfg = config["agents"]["response_orchestrator"]
    gamma = config["training"]["gamma"]
    K = sc_cfg.get("temporal_abstraction_K", 10)
    sc = StrategicCoordinator(
        obs_dim=sc_cfg["obs_dim"], action_dim=8, hidden_dim=sc_cfg["hidden_dim"],
        lr=sc_cfg["lr"], gamma=gamma, clip_eps=sc_cfg["clip_eps"],
        entropy_coeff=sc_cfg["entropy_coeff"], K=K, device=device,
    )
    th = ThreatHunter(
        obs_dim=th_cfg["obs_dim"], action_dim=th_cfg["action_dim"],
        hidden_dim=th_cfg["hidden_dim"], lr=th_cfg["lr"], gamma=gamma,
        alpha=th_cfg["alpha"], tau=th_cfg["tau"], comm_dim=comm_dim, device=device,
    )
    at = AlertTriage(
        obs_dim=at_cfg["obs_dim"], num_actions=at_cfg["num_actions"],
        hidden_dim=at_cfg["hidden_dim"], lr=at_cfg["lr"], gamma=gamma,
        eps_decay=at_cfg["eps_decay"], target_update=at_cfg["target_update"],
        comm_dim=comm_dim, device=device,
    )
    ro = ResponseOrchestrator(
        obs_dim=ro_cfg["obs_dim"], action_dim=ro_cfg["action_dim"],
        hidden_dim=ro_cfg["hidden_dim"], lr_actor=ro_cfg["lr_actor"],
        lr_critic=ro_cfg["lr_critic"], gamma=gamma, tau=ro_cfg["tau"],
        comm_dim=comm_dim, device=device,
    )
    return sc, th, at, ro, K


def sc_pick(sc, obs_sc, device, stochastic):
    """SC directive index. greedy=argmax; stochastic=sample the categorical (as trained)."""
    obs_t = torch.FloatTensor(obs_sc).unsqueeze(0).to(device)
    with torch.no_grad():
        if stochastic:
            a, _, _ = sc.network.get_action(obs_t)     # samples Categorical (PPO's true policy)
            return int(a.item())
        probs, _ = sc.network(obs_t)                   # ActorCritic.forward -> (probs, value)
    return int(torch.argmax(probs, dim=-1).item())


def run_episode(env, sc, th, at, ro, comm, K, device, ep_seed, stochastic=False):
    # Only SC (PPO) and TH (SAC) have genuinely stochastic policies. AT (DQN) and RO (MADDPG)
    # are deterministic policies whose training randomness is pure exploration -> always greedy.
    if stochastic:
        torch.manual_seed(ep_seed)                     # reproducible + common across checkpoints
    obs, _ = env.reset(seed=ep_seed)
    directive = None
    ep_reward = 0.0
    for t in range(env.max_steps):
        if t % K == 0:
            directive = sc.get_directive(sc_pick(sc, obs["sc"], device, stochastic))
        if comm is not None:
            msgs = comm.rollout(obs)
        else:
            msgs = {"th": None, "at": None, "ro": None}
        th_a = th.select_action(obs["th"], evaluate=(not stochastic), msg=msgs.get("th"))
        at_a = at.select_action(obs["at"], evaluate=True, msg=msgs.get("at"))
        ro_a = ro.select_action(obs["ro"], evaluate=True, msg=msgs.get("ro"))
        actions = {"sc": directive, "th": th_a, "at": np.array([at_a]), "ro": ro_a}
        obs, reward, terminated, truncated, _ = env.step(actions)
        ep_reward += reward
        if terminated or truncated:
            break
    return ep_reward, env.get_metrics()


def eval_one(ckpt_path, arm, config, n_eval, eval_base, device, stochastic=False):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Infer comm_dim from the TH actor's input width (robust vs trusting the 'comm' key):
    # GaussianActor.shared.net.0 is Linear(obs_dim + comm_dim, H).
    th_obs = int(config["agents"]["threat_hunter"]["obs_dim"])
    comm_dim = max(0, int(ckpt["th_actor"]["shared.net.0.weight"].shape[1]) - th_obs)
    has_comm = comm_dim > 0
    if has_comm and ckpt.get("comm") is None:
        raise RuntimeError("%s: TH actor trained with comm_dim=%d but checkpoint has no 'comm' weights"
                           % (os.path.basename(ckpt_path), comm_dim))
    sc, th, at, ro, K = build_agents(config, comm_dim, device)
    sc.network.load_state_dict(ckpt["sc_state"])
    th.actor.load_state_dict(ckpt["th_actor"])
    at.q_net.load_state_dict(ckpt["at_qnet"])
    ro.actor.load_state_dict(ckpt["ro_actor"])
    sc.network.eval(); th.actor.eval(); at.q_net.eval(); ro.actor.eval()
    comm = None
    if has_comm:
        comm = CommunicationModule(comm_mode=comm_mode_for(arm), d_m=comm_dim, use_lhc=True).to(device)
        comm.load_state_dict(ckpt["comm"])
        comm.eval()

    env = SOCEnv(config.get("environment", {}), seed=eval_base)
    rew, mttd, mttr, fpr, csr, comp = [], [], [], [], [], []
    for i in range(n_eval):
        r, m = run_episode(env, sc, th, at, ro, comm, K, device, eval_base + i, stochastic)
        rew.append(r); mttd.append(m["mttd"]); mttr.append(m["mttr"])
        fpr.append(m["fpr"]); csr.append(m["csr"]); comp.append(m["compromised"])

    def mean(a): return float(np.mean(a))
    return {
        "n": n_eval,
        "reward": mean(rew),
        "mttd": mean(mttd), "mttr": mean(mttr),
        "fpr": mean(fpr) * 100.0, "csr": mean(csr) * 100.0,
        "compromised": mean(comp),
    }


def main():
    ap = argparse.ArgumentParser(description="HMARL-SOC fixed-eval on saved checkpoints")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt-dir", default="checkpoints/matrix")
    ap.add_argument("--sub", default="final", help="checkpoint sub-tag to eval (final/best)")
    ap.add_argument("--n-eval", type=int, default=200, help="common eval episodes per checkpoint")
    ap.add_argument("--eval-base", type=int, default=100000, help="fixed base seed (shared across all ckpts)")
    ap.add_argument("--out", default="checkpoints/matrix/eval_results.csv")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="eval only first N checkpoints (0=all; for smoke)")
    ap.add_argument("--shard", default="0/1", help="I/N: process only checkpoints with index%%N==I (parallel eval)")
    ap.add_argument("--stochastic", action="store_true", help="sample SC+TH (as-trained policy) instead of greedy")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("EVAL_THREADS", "2")))
    with open(args.config) as fh:
        config = yaml.safe_load(fh)
    device = torch.device(args.device)

    paths = sorted(glob.glob(os.path.join(args.ckpt_dir, "checkpoint_*_%s.pt" % args.sub)))
    if not paths:
        print("no checkpoints match checkpoint_*_%s.pt in %s" % (args.sub, args.ckpt_dir))
        sys.exit(1)
    if args.limit:
        paths = paths[:args.limit]
    si, sn = (int(x) for x in args.shard.split("/"))
    if sn > 1:
        paths = [p for k, p in enumerate(paths) if k % sn == si]

    print("eval: %d checkpoints | n_eval=%d | eval_base=%d | sub=%s | shard=%s" %
          (len(paths), args.n_eval, args.eval_base, args.sub, args.shard))
    rows = []
    for p in paths:
        m = CKPT_RE.search(os.path.basename(p))
        if not m:
            print("  skip (unparsable): %s" % os.path.basename(p)); continue
        arm, seed = m.group("arm"), m.group("seed")
        res = eval_one(p, arm, config, args.n_eval, args.eval_base, device, args.stochastic)
        res["arm"], res["seed"] = arm, seed
        rows.append(res)
        print("  %-16s seed=%-3s | reward=%7.3f mttd=%6.2f mttr=%6.2f fpr=%.4f csr=%5.1f" %
              (arm, seed, res["reward"], res["mttd"], res["mttr"], res["fpr"], res["csr"]))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "seed", "n", "reward", "mttd", "mttr", "fpr", "csr", "compromised"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print("wrote %d rows -> %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
