#!/usr/bin/env python3
"""Milestone-1 acceptance: gradient-audit test for Learned Hierarchical Communication.

Self-contained (no environment needed). Constructs the CommunicationModule + the
three off-policy workers (TH/AT/RO) with comm_dim=32, runs one update cycle on a
random joint batch, and asserts the routing discipline from LHC_design.md §4:

  1. the shared comm module receives FINITE, NON-ZERO gradient (workers train it);
  2. the DETACHED critic/Q path contributes ZERO gradient to comm (no leak);
  3. only the ATTACHED actor path trains comm;
  4. each worker optimizer's params are DISJOINT from comm.parameters();
  5. the comm target copy is never in the grad graph;
  6. P1 regression: RO's actor now receives non-zero gradient (the bug is fixed).

Run:  python test_lhc_gradients.py
"""
import numpy as np
import torch

from hmarl_soc.core.communication import CommunicationModule
from hmarl_soc.agents.threat_hunter import ThreatHunter
from hmarl_soc.agents.alert_triage import AlertTriage
from hmarl_soc.agents.response_orchestrator import ResponseOrchestrator

torch.manual_seed(0)
np.random.seed(0)
DEV = torch.device("cpu")
B, DM = 8, 32
OBS = {"sc": 64, "th": 128, "at": 64, "ro": 96}


def fake_batch():
    t = lambda *s: torch.randn(*s)
    b = {
        "obs_sc": t(B, 64), "obs_th": t(B, 128), "obs_at": t(B, 64), "obs_ro": t(B, 96),
        "next_obs_sc": t(B, 64), "next_obs_th": t(B, 128), "next_obs_at": t(B, 64), "next_obs_ro": t(B, 96),
        "act_sc": t(B, 8), "act_th": torch.tanh(t(B, 16)),
        "act_at": torch.randint(0, 4, (B, 1)).float(), "act_ro": torch.tanh(t(B, 12)),
        "reward": t(B), "done": torch.zeros(B),
    }
    return b


def comm_grad_norm(comm):
    return sum(p.grad.detach().norm().item() for p in comm.parameters() if p.grad is not None)


def joint(batch, keys):
    return torch.cat([batch[k] for k in keys], dim=-1)


def build_agents(comm_dim):
    th = ThreatHunter(obs_dim=128, action_dim=16, comm_dim=comm_dim, device=DEV)
    at = AlertTriage(obs_dim=64, num_actions=4, comm_dim=comm_dim, device=DEV)
    ro = ResponseOrchestrator(obs_dim=96, action_dim=12, total_obs_dim=352,
                              total_action_dim=37, comm_dim=comm_dim, device=DEV)
    return th, at, ro


def run_cycle(comm, comm_target, th, at, ro, opt_comm, batch):
    obs_keys = ["obs_sc", "obs_th", "obs_at", "obs_ro"]
    nxt_keys = ["next_obs_sc", "next_obs_th", "next_obs_at", "next_obs_ro"]
    act_keys = ["act_sc", "act_th", "act_at", "act_ro"]
    all_obs, all_next_obs = joint(batch, obs_keys), joint(batch, nxt_keys)
    all_actions = joint(batch, act_keys)
    opt_comm.zero_grad()
    th.update(batch, comm=comm, comm_target=comm_target)
    at.update(batch, comm=comm, comm_target=comm_target)
    ro.update(batch, all_obs, all_actions, all_next_obs, comm=comm, comm_target=comm_target)


PASS, FAIL = "\033[92mPASS\033[0m", "\033[91mFAIL\033[0m"
oks = []
def check(name, cond, detail=""):
    oks.append(cond)
    print(f"  [{PASS if cond else FAIL}] {name}" + (f"  — {detail}" if detail else ""))


print("=" * 70)
print("LHC Milestone-1 gradient audit")
print("=" * 70)

# ---- Test 1: full cycle trains comm with finite, nonzero grad ----
print("\n[1] Full update cycle (LHC on) trains the shared comm module")
comm = CommunicationModule(comm_mode="attn", d_m=DM, use_lhc=True).to(DEV)
comm_target = comm.make_target()
opt_comm = torch.optim.Adam(comm.parameters(), lr=3e-4)
th, at, ro = build_agents(DM)
b = fake_batch()
run_cycle(comm, comm_target, th, at, ro, opt_comm, b)
gn = comm_grad_norm(comm)
check("comm grad is nonzero", gn > 0, f"‖grad‖={gn:.4f}")
check("comm grad is finite", np.isfinite(gn))
check("W_msg received grad", comm.W_msg.weight.grad is not None and comm.W_msg.weight.grad.norm().item() > 0)
check("per-agent encoders received grad (th/at/ro)",
      all(comm.enc[k].weight.grad is not None and comm.enc[k].weight.grad.norm().item() > 0 for k in ("th", "at", "ro")))

# ---- Test 2: DETACHED critic path leaks NO gradient; ATTACHED actor path DOES ----
print("\n[2] Routing discipline: critic=detached (no leak), actor=attached (trains)")
comm2 = CommunicationModule(comm_mode="attn", d_m=DM, use_lhc=True).to(DEV)
crit = th.critic  # reuse a TwinQ with in_dim 160
obs = b["obs_th"]
# detached (critic) path
comm2.zero_grad()
m = comm2(b["obs_sc"], b["obs_th"], b["obs_at"], b["obs_ro"])["th"]
q1, q2 = crit(torch.cat([obs, m.detach()], -1), b["act_th"])
(q1.sum() + q2.sum()).backward()
detached_gn = comm_grad_norm(comm2)
check("detached critic path -> comm grad == 0", detached_gn == 0.0, f"‖grad‖={detached_gn:.6f}")
# attached (actor) path
comm2.zero_grad()
m = comm2(b["obs_sc"], b["obs_th"], b["obs_at"], b["obs_ro"])["th"]
a, logp, _ = th.actor.sample(torch.cat([obs, m], -1))
logp.sum().backward()
attached_gn = comm_grad_norm(comm2)
check("attached actor path -> comm grad > 0", attached_gn > 0, f"‖grad‖={attached_gn:.4f}")

# ---- Test 3: worker optimizer params DISJOINT from comm params ----
print("\n[3] Optimizer separation")
comm_ids = {id(p) for p in comm.parameters()}
worker_ids = set()
for opt in (th.actor_optimizer, th.critic_optimizer, at.optimizer, ro.actor_optimizer, ro.critic_optimizer):
    for grp in opt.param_groups:
        worker_ids |= {id(p) for p in grp["params"]}
check("no comm param is inside any worker optimizer", comm_ids.isdisjoint(worker_ids),
      f"overlap={len(comm_ids & worker_ids)}")

# ---- Test 4: target copy is frozen / out of the grad graph ----
print("\n[4] Comm target copy is frozen")
check("all comm_target params requires_grad=False", all(not p.requires_grad for p in comm_target.parameters()))

# ---- Test 5: P1 regression — RO actor now trains (comm OFF baseline) ----
print("\n[5] P1 fix: RO actor receives non-zero gradient (baseline, LHC off)")
_, _, ro0 = build_agents(0)
b0 = fake_batch()
ao = joint(b0, ["obs_sc", "obs_th", "obs_at", "obs_ro"])
aa = joint(b0, ["act_sc", "act_th", "act_at", "act_ro"])
ano = joint(b0, ["next_obs_sc", "next_obs_th", "next_obs_at", "next_obs_ro"])
ro0.update(b0, ao, aa, ano)
ro_actor_gn = sum(p.grad.norm().item() for p in ro0.actor.parameters() if p.grad is not None)
check("RO actor grad > 0 (was 0 before P1)", ro_actor_gn > 0, f"‖grad‖={ro_actor_gn:.4f}")

# ---- Test 6: LHC-off returns zero messages (baseline reproducibility) ----
print("\n[6] use_lhc=False -> zero messages (dead channel)")
comm_off = CommunicationModule(comm_mode="attn", d_m=DM, use_lhc=False)
mo = comm_off(b["obs_sc"], b["obs_th"], b["obs_at"], b["obs_ro"])
check("off-channel messages are all zeros", all(float(v.abs().sum()) == 0.0 for v in mo.values()))

print("\n" + "=" * 70)
print(f"RESULT: {sum(oks)}/{len(oks)} checks passed")
print("=" * 70)
raise SystemExit(0 if all(oks) else 1)
