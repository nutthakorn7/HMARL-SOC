#!/usr/bin/env python3
"""Gradient check for the LHC joint PPO update: confirm comm + both policies actually train
(guards against a P1-style routing bug where comm gets no gradient). Synthetic data, no env."""
import numpy as np
import torch
from cage_comm import CC4Comm
from cage_mappo import Policy, ppo_update_joint, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT

torch.manual_seed(0); np.random.seed(0)
device = torch.device("cpu")
T, d_m = 128, 16
PASS = True
def ck(name, c):
    global PASS; PASS = PASS and c; print(("  PASS " if c else "  FAIL ") + name)

sub = Policy(SUB_OBS + d_m, SUB_ACT)
hq = Policy(HQ_OBS + d_m, HQ_ACT)
comm = CC4Comm(d_m=d_m, comm_mode="attn")
opt = torch.optim.Adam(list(sub.parameters()) + list(hq.parameters()) + list(comm.parameters()), lr=1e-3)

batch = {
    "obs_hq": np.random.randn(T, HQ_OBS).astype(np.float32),
    "obs_sub": np.random.randn(T, 4, SUB_OBS).astype(np.float32),
    "mask_hq": np.ones((T, HQ_ACT), np.float32),
    "mask_sub": np.ones((T, 4, SUB_ACT), np.float32),
    "act_hq": np.random.randint(0, HQ_ACT, T),
    "act_sub": np.random.randint(0, SUB_ACT, (T, 4)),
    "olp_hq": (-np.random.rand(T)).astype(np.float32),
    "olp_sub": (-np.random.rand(T, 4)).astype(np.float32),
    "adv_hq": np.random.randn(T).astype(np.float32),
    "ret_hq": np.random.randn(T).astype(np.float32),
    "adv_sub": np.random.randn(T, 4).astype(np.float32),
    "ret_sub": np.random.randn(T, 4).astype(np.float32),
}

def snap(mod):
    return {k: v.detach().clone() for k, v in mod.state_dict().items()}

before = {"comm": snap(comm), "sub": snap(sub), "hq": snap(hq)}
st = ppo_update_joint(sub, hq, comm, opt, batch, device, epochs=3, mb=64)
after = {"comm": snap(comm), "sub": snap(sub), "hq": snap(hq)}

def max_delta(name):
    b, a = before[name], after[name]
    return max(float((a[k] - b[k]).abs().max()) for k in b if b[k].dtype.is_floating_point)

print("=== joint update trains all three modules? (param change > 0) ===")
dc, ds, dh = max_delta("comm"), max_delta("sub"), max_delta("hq")
ck("comm parameters changed  (delta=%.2e)  <-- the key check" % dc, dc > 1e-8)
ck("subnet policy changed    (delta=%.2e)" % ds, ds > 1e-8)
ck("HQ policy changed        (delta=%.2e)" % dh, dh > 1e-8)
ck("losses finite (ploss=%.3f vloss=%.3f)" % (st[0], st[1]), np.isfinite(st[0]) and np.isfinite(st[1]))

print("\n=== specific comm submodules get gradient (not just a subset) ===")
comm.zero_grad()
msgs = comm.forward(torch.as_tensor(batch["obs_hq"][:16]), torch.as_tensor(batch["obs_sub"][:16]))
msgs.sum().backward()
for name, mod in [("enc_hq", comm.enc_hq), ("enc_sub", comm.enc_sub), ("W_msg", comm.W_msg),
                  ("Wq", comm.Wq), ("edge_bias", None)]:
    if name == "edge_bias":
        g = comm.edge_bias.grad
    else:
        g = mod.weight.grad
    ck("%s receives gradient" % name, g is not None and float(g.abs().sum()) > 0)

print("\n" + ("ALL CHECKS PASSED" if PASS else "SOME CHECKS FAILED"))
