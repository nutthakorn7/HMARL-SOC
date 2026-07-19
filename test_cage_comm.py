#!/usr/bin/env python3
"""Gradient + adjacency correctness checks for cage_comm.CC4Comm. No CC4 env needed."""
import torch
from cage_comm import CC4Comm

torch.manual_seed(0)
PASS = True


def check(name, cond):
    global PASS
    print(("  PASS " if cond else "  FAIL ") + name)
    PASS = PASS and cond


def dep_of_sub0(comm):
    """abs-grad of sub0's message wrt each obs source -> (g_hq, g_sub[4])."""
    obs_hq = torch.randn(1, 210, requires_grad=True)
    obs_sub = torch.randn(1, 4, 92, requires_grad=True)
    m = comm.forward(obs_hq, obs_sub)          # (1,5,d_m); node 1 == sub0
    m[0, 1].sum().backward()
    g_hq = obs_hq.grad.abs().sum().item()
    g_sub = obs_sub.grad.abs().sum(dim=(0, 2))  # (4,)
    return g_hq, g_sub


print("=== 1. shapes + param gradients (all modes) ===")
for mode in ["attn", "no_hier", "vertical_only", "lateral_only", "meanpool"]:
    comm = CC4Comm(d_m=16, comm_mode=mode)
    oh = torch.randn(8, 210); os_ = torch.randn(8, 4, 92)
    m = comm.forward(oh, os_)
    shape_ok = tuple(m.shape) == (8, 5, 16)
    comm.zero_grad()
    m.sum().backward()
    # params that must always get grad
    core = [comm.enc_hq, comm.enc_sub, comm.W_msg]
    grad_ok = all(p.grad is not None and p.grad.abs().sum() > 0
                  for mod in core for p in mod.parameters())
    # attention params only exercised in attention modes
    if mode != "meanpool":
        attn_ok = all(comm.__getattr__(w).weight.grad.abs().sum() > 0 for w in ["Wq", "Wk", "Wv", "Wo"])
        grad_ok = grad_ok and attn_ok
    check("%-14s shape %s + core grads nonzero" % (mode, tuple(m.shape)), shape_ok and grad_ok)
    check("%-14s messages tanh-bounded [-1,1]" % mode, bool((m.abs() <= 1.0 + 1e-5).all()))

print("\n=== 2. adjacency isolation (sub0's message dependencies) ===")
# attn (full): sub0 sees HQ (vertical) + other subnets (lateral) + self
g_hq, g_sub = dep_of_sub0(CC4Comm(comm_mode="attn"))
check("attn: sub0 depends on HQ (vertical)", g_hq > 1e-6)
check("attn: sub0 depends on other subnets (lateral)", g_sub[1] > 1e-6 and g_sub[2] > 1e-6)

# vertical_only: sub0 sees HQ + self, NOT other subnets
g_hq, g_sub = dep_of_sub0(CC4Comm(comm_mode="vertical_only"))
check("vertical_only: sub0 depends on HQ", g_hq > 1e-6)
check("vertical_only: sub0 self-dep > 0", g_sub[0] > 1e-6)
check("vertical_only: sub0 does NOT depend on other subnets", g_sub[1] < 1e-6 and g_sub[2] < 1e-6 and g_sub[3] < 1e-6)

# lateral_only: sub0 sees other subnets + self, NOT HQ
g_hq, g_sub = dep_of_sub0(CC4Comm(comm_mode="lateral_only"))
check("lateral_only: sub0 does NOT depend on HQ", g_hq < 1e-6)
check("lateral_only: sub0 depends on other subnets", g_sub[1] > 1e-6)

print("\n=== 3. message actually varies with input (not collapsed to constant) ===")
comm = CC4Comm(comm_mode="attn")
m1 = comm.forward(torch.randn(1, 210), torch.randn(1, 4, 92))
m2 = comm.forward(torch.randn(1, 210), torch.randn(1, 4, 92))
check("different obs -> different messages", (m1 - m2).abs().max().item() > 1e-4)

print("\n" + ("ALL CHECKS PASSED" if PASS else "SOME CHECKS FAILED"))
