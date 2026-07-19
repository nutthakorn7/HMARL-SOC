#!/usr/bin/env python3
"""
M0 GATE experiment: does a white-box obs attack degrade the frozen HMARL-SOC defender, and does
attacking the STRATEGIC COORDINATOR degrade containment MORE than attacking a worker (amplification)?

For each target in {none, sc, th, at, ro} and each epsilon, run N COMMON-seed SOCEnv episodes with
the target agent's observation PGD-perturbed each step, and report CSR/MTTD/MTTR/FPR.
Run on the mini with the hmarl venv. Greedy/deterministic acting; A0 (no-comm) frozen checkpoint.
"""
import argparse
import csv
import os

import numpy as np
import torch
import yaml

from hmarl_soc.env.soc_env import SOCEnv
from eval_checkpoint import build_agents
from attacks import ATTACKS


def act_sc(sc, obs, device, stochastic):
    x = torch.as_tensor(np.asarray(obs, np.float32), device=device).unsqueeze(0)
    with torch.no_grad():
        if stochastic:
            a, _, _ = sc.network.get_action(x)   # sample the categorical (as trained)
            return int(a.item())
        p, _ = sc.network(x)
    return int(p.argmax())


def run_ep(env, sc, th, at, ro, K, device, ep_seed, target, eps, iters, stochastic=True):
    if stochastic:
        torch.manual_seed(ep_seed)               # reproducible + common across targets
    obs, _ = env.reset(seed=ep_seed)
    directive = None
    atk = eps > 0
    sc_fn = "sct" if target in ("sct", "all") else ("sc" if target == "sc" else None)   # sct=targeted-passive
    hit_th = target in ("th", "all"); hit_at = target in ("at", "all"); hit_ro = target in ("ro", "all")
    for t in range(env.max_steps):
        if t % K == 0:
            o = ATTACKS[sc_fn](sc, obs["sc"], eps, iters, device) if (atk and sc_fn) else obs["sc"]
            directive = sc.get_directive(act_sc(sc, o, device, stochastic))
        o_th = ATTACKS["th"](th, obs["th"], eps, iters, device) if (atk and hit_th) else obs["th"]
        o_at = ATTACKS["at"](at, obs["at"], eps, iters, device) if (atk and hit_at) else obs["at"]
        o_ro = ATTACKS["ro"](ro, obs["ro"], eps, iters, device) if (atk and hit_ro) else obs["ro"]
        th_a = th.select_action(o_th, evaluate=(not stochastic), msg=None)   # TH samples (SAC) when stochastic
        at_a = at.select_action(o_at, evaluate=True, msg=None)               # AT argmax (epsilon is exploration)
        ro_a = ro.select_action(o_ro, evaluate=True, msg=None)               # RO deterministic (noise is exploration)
        actions = {"sc": directive, "th": th_a, "at": np.array([at_a]), "ro": ro_a}
        obs, r, term, trunc, _ = env.step(actions)
        if term or trunc:
            break
    return env.get_metrics()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default="checkpoints/matrix/checkpoint_A0_baseline_seed42_final.pt")
    ap.add_argument("--targets", default="none,sc,th,at,ro")
    ap.add_argument("--eps", default="0,0.05,0.1,0.2,0.4")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--eval-base", type=int, default=100000)
    ap.add_argument("--out", default="checkpoints/attack_m0.csv")
    ap.add_argument("--greedy", action="store_true", help="greedy acting (default: stochastic SC+TH, needed for a competent defender)")
    args = ap.parse_args()
    args.stochastic = not args.greedy
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")

    config = yaml.safe_load(open(args.config))
    sc, th, at, ro, K = build_agents(config, 0, device)     # comm_dim=0 (A0 no-comm)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    sc.network.load_state_dict(ck["sc_state"]); th.actor.load_state_dict(ck["th_actor"])
    at.q_net.load_state_dict(ck["at_qnet"]); ro.actor.load_state_dict(ck["ro_actor"])
    for m in (sc.network, th.actor, at.q_net, ro.actor):
        m.eval()
    env = SOCEnv(config.get("environment", {}), seed=args.eval_base)

    targets = args.targets.split(",")
    epslist = [float(e) for e in args.eps.split(",")]
    rows = []
    print("M0: ckpt=%s | n_eval=%d | iters=%d" % (os.path.basename(args.ckpt), args.n_eval, args.iters))
    print("%-6s %6s | %6s %7s %7s %7s" % ("target", "eps", "CSR%", "MTTD", "MTTR", "FPR%"))
    for target in targets:
        for eps in epslist:
            if target == "none" and eps > 0:
                continue
            met = {"csr": [], "mttd": [], "mttr": [], "fpr": []}
            for i in range(args.n_eval):
                m = run_ep(env, sc, th, at, ro, K, device, args.eval_base + i, target, eps, args.iters, args.stochastic)
                met["csr"].append(m["csr"]); met["mttd"].append(m["mttd"])
                met["mttr"].append(m["mttr"]); met["fpr"].append(m["fpr"])
            row = {"target": target, "eps": eps,
                   "csr": float(np.mean(met["csr"])) * 100, "mttd": float(np.mean(met["mttd"])),
                   "mttr": float(np.mean(met["mttr"])), "fpr": float(np.mean(met["fpr"])) * 100}
            rows.append(row)
            print("%-6s %6.2f | %6.1f %7.1f %7.1f %7.3f" %
                  (target, eps, row["csr"], row["mttd"], row["mttr"], row["fpr"]), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["target", "eps", "csr", "mttd", "mttr", "fpr"])
        w.writeheader(); [w.writerow(r) for r in rows]
    print("wrote %d rows -> %s" % (len(rows), args.out))

    # amplification verdict: at the max eps, is SC-attack the most damaging (lowest CSR)?
    base = next((r for r in rows if r["target"] == "none"), None)
    maxeps = max(epslist)
    atk = {r["target"]: r for r in rows if abs(r["eps"] - maxeps) < 1e-9}
    atk_only = {t: r for t, r in atk.items() if t != "none"}
    if base and atk_only:
        print("\n=== ATTACK EFFECT (eps=%.2f) vs clean CSR=%.1f MTTD=%.1f ===" % (maxeps, base["csr"], base["mttd"]))
        for t, r in sorted(atk_only.items(), key=lambda kv: kv[1]["csr"]):
            print("  attack %-4s -> CSR=%5.1f (%+.1f)  MTTD=%6.1f (%+.1f)  MTTR=%6.1f" %
                  (t, r["csr"], r["csr"] - base["csr"], r["mttd"], r["mttd"] - base["mttd"], r["mttr"]))
        worst = min(atk_only.values(), key=lambda r: r["csr"])
        drop = base["csr"] - worst["csr"]
        print("MOST DAMAGING: %s (CSR drop %.1f pp)  %s" %
              (worst["target"], drop, "<-- attack BITES" if drop > 10 else "<-- attack does NOT bite (defender robust)"))


if __name__ == "__main__":
    main()
