#!/usr/bin/env python3
"""
Native CAGE-4 multi-agent trainer for the HMARL-SOC journal extension (M1 baseline + M2 LHC).

MAPPO with action masking, 5 cooperative blue agents (shared team reward):
  - blue_agent_0..3 : subnet defenders (obs 92, Discrete(82)) -> SHARED policy
  - blue_agent_4    : HQ coordinator  (obs 210, Discrete(242)) -> separate policy

--comm-mode none            -> no-comm baseline (per-policy PPO update)  [M1, validated]
--comm-mode attn|no_hier|vertical_only|lateral_only|meanpool
                            -> LHC: CC4Comm messages condition each policy; JOINT PPO update
                               recomputes messages per timestep so grads flow comm->policy (M2).

On-policy end-to-end: the message is part of the policy forward, PPO backprops through it
(no off-policy attach/detach routing needed). Run with the cage venv + CybORG on PYTHONPATH.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from cage_comm import CC4Comm, HQ_I, SUB_I

SUBNETS = ["blue_agent_0", "blue_agent_1", "blue_agent_2", "blue_agent_3"]
HQ = "blue_agent_4"
ALL = SUBNETS + [HQ]
NEG = -1e8
SUB_OBS, SUB_ACT = 92, 82
HQ_OBS, HQ_ACT = 210, 242


AUG_FLIPS = 0   # >0: adversarial/robust TRAINING baseline — flip this many random obs bits each step


def _flip_bits(o, k):
    if k <= 0:
        return o
    o = np.asarray(o, np.float32).copy()
    idx = np.random.choice(len(o), size=min(k, len(o)), replace=False)
    o[idx] = 1.0 - o[idx]
    return o


def make_env(steps, seed):
    from CybORG import CybORG
    from CybORG.Simulator.Scenarios import EnterpriseScenarioGenerator
    from CybORG.Agents import SleepAgent, EnterpriseGreenAgent, FiniteStateRedAgent
    from CybORG.Agents.Wrappers import BlueEnterpriseWrapper
    sg = EnterpriseScenarioGenerator(
        blue_agent_class=SleepAgent, green_agent_class=EnterpriseGreenAgent,
        red_agent_class=FiniteStateRedAgent, steps=steps)
    return BlueEnterpriseWrapper(env=CybORG(scenario_generator=sg, seed=seed))


def masks_for(env, agents):
    return {a: np.asarray(env.action_mask(a), dtype=np.float32) for a in agents}


class Policy(nn.Module):
    """MLP actor-critic over [obs; msg]. input_dim already includes comm_dim."""
    def __init__(self, input_dim, act_dim, hidden=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, 1.0); nn.init.zeros_(m.bias)

    def forward(self, x, mask):
        h = self.body(x)
        logits = self.actor(h).masked_fill(mask == 0, NEG)
        return logits, self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act(self, x_np, mask_np, device):
        x = torch.as_tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
        mask = torch.as_tensor(mask_np, dtype=torch.float32, device=device).unsqueeze(0)
        logits, value = self.forward(x, mask)
        dist = Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(value.item())

    def evaluate(self, x, act, mask):
        logits, value = self.forward(x, mask)
        dist = Categorical(logits=logits)
        return dist.log_prob(act), dist.entropy(), value


def gae(rewards, values, dones, last_v, gamma=0.99, lam=0.95):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32); g = 0.0
    for t in reversed(range(T)):
        nonterm = 1.0 - dones[t]
        nextv = last_v if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * nextv * nonterm - values[t]
        g = delta + gamma * lam * nonterm * g
        adv[t] = g
    return adv, adv + np.asarray(values, dtype=np.float32)


def _ppo_terms(policy, x, act, mask, old_lp, adv, ret, clip, vcoef, ecoef):
    lp, ent, v = policy.evaluate(x, act, mask)
    ratio = torch.exp(lp - old_lp)
    s1 = ratio * adv
    s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv
    ploss = -torch.min(s1, s2).mean()
    vloss = ((v - ret) ** 2).mean()
    eloss = -ent.mean()
    return ploss + vcoef * vloss + ecoef * eloss, ploss.item(), vloss.item(), ent.mean().item()


# ---------------- baseline (no comm) per-policy update ----------------
def ppo_update(policy, opt, batch, device, epochs, clip=0.2, vcoef=0.5, ecoef=0.01, mb=4096):
    def T(k, dt): return torch.as_tensor(np.asarray(batch[k]), dtype=dt, device=device)
    obs, mask = T("obs", torch.float32), T("mask", torch.float32)
    act, old_lp = T("act", torch.long), T("logp", torch.float32)
    adv, ret = T("adv", torch.float32), T("ret", torch.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = obs.shape[0]; idx = np.arange(n); st = [0.0, 0.0, 0.0]
    for _ in range(epochs):
        np.random.shuffle(idx)
        for s in range(0, n, mb):
            b = idx[s:s + mb]
            loss, pl, vl, en = _ppo_terms(policy, obs[b], act[b], mask[b], old_lp[b], adv[b], ret[b], clip, vcoef, ecoef)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5); opt.step()
            st[0] += pl; st[1] += vl; st[2] += en
    return st


# ---------------- LHC (comm) JOINT update ----------------
def ppo_update_joint(sub, hq, comm, opt, batch, device, epochs, clip=0.2, vcoef=0.5, ecoef=0.01, mb=1024):
    """Joint per-timestep PPO update over (sub, hq[, comm]). comm=None => no-comm baseline on the
    SAME code path (identical mb + clip scope) so none-vs-comm is a clean, controlled comparison."""
    use_comm = comm is not None
    d_m = comm.d_m if use_comm else 0
    def T(k, dt): return torch.as_tensor(np.asarray(batch[k]), dtype=dt, device=device)
    obs_hq = T("obs_hq", torch.float32)      # (N,210)
    obs_sub = T("obs_sub", torch.float32)    # (N,4,92)
    mask_hq = T("mask_hq", torch.float32); mask_sub = T("mask_sub", torch.float32)   # (N,242),(N,4,82)
    act_hq = T("act_hq", torch.long); act_sub = T("act_sub", torch.long)             # (N,),(N,4)
    olp_hq = T("olp_hq", torch.float32); olp_sub = T("olp_sub", torch.float32)
    adv_hq = T("adv_hq", torch.float32); ret_hq = T("ret_hq", torch.float32)
    adv_sub = T("adv_sub", torch.float32); ret_sub = T("ret_sub", torch.float32)     # (N,4)
    adv_hq = (adv_hq - adv_hq.mean()) / (adv_hq.std() + 1e-8)
    adv_sub = (adv_sub - adv_sub.mean()) / (adv_sub.std() + 1e-8)
    N = obs_hq.shape[0]; idx = np.arange(N); st = [0.0, 0.0, 0.0]
    for _ in range(epochs):
        np.random.shuffle(idx)
        for s in range(0, N, mb):
            b = idx[s:s + mb]; B = len(b)
            if use_comm:
                msgs = comm.forward(obs_hq[b], obs_sub[b])       # (B,5,d_m) — grad flows
                in_hq = torch.cat([obs_hq[b], msgs[:, HQ_I]], dim=-1)
                in_sub = torch.cat([obs_sub[b].reshape(B * 4, SUB_OBS), msgs[:, SUB_I].reshape(B * 4, d_m)], dim=-1)
            else:
                in_hq = obs_hq[b]
                in_sub = obs_sub[b].reshape(B * 4, SUB_OBS)
            lh, plh, vlh, enh = _ppo_terms(hq, in_hq, act_hq[b], mask_hq[b], olp_hq[b], adv_hq[b], ret_hq[b], clip, vcoef, ecoef)
            ls, pls, vls, ens = _ppo_terms(sub, in_sub, act_sub[b].reshape(B * 4),
                                           mask_sub[b].reshape(B * 4, SUB_ACT), olp_sub[b].reshape(B * 4),
                                           adv_sub[b].reshape(B * 4), ret_sub[b].reshape(B * 4), clip, vcoef, ecoef)
            loss = lh + ls
            opt.zero_grad(); loss.backward()
            cp = list(sub.parameters()) + list(hq.parameters()) + (list(comm.parameters()) if use_comm else [])
            nn.utils.clip_grad_norm_(cp, 0.5)
            opt.step()
            st[0] += 0.5 * (plh + pls); st[1] += 0.5 * (vlh + vls); st[2] += 0.5 * (enh + ens)
    return st


def train(args):
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))  # 1 = best for tiny ops + parallel matrix
    device = torch.device("cpu")
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    use_comm = args.comm_mode != "none"
    d_m = args.comm_dim if use_comm else 0

    env = make_env(args.ep_steps, args.seed)
    sub = Policy(SUB_OBS + d_m, SUB_ACT).to(device)
    hq = Policy(HQ_OBS + d_m, HQ_ACT).to(device)
    comm = CC4Comm(d_m=d_m, comm_mode=args.comm_mode, hq_obs=HQ_OBS, sub_obs=SUB_OBS).to(device) if use_comm else None
    params = list(sub.parameters()) + list(hq.parameters()) + (list(comm.parameters()) if use_comm else [])
    opt = torch.optim.Adam(params, lr=args.lr)   # single opt; baseline & comm share the update path

    os.makedirs(args.save_dir, exist_ok=True)
    tag = "%s%s_seed%d" % (args.comm_mode, ("_aug%d" % AUG_FLIPS) if AUG_FLIPS > 0 else "", args.seed)
    log = open(os.path.join(args.save_dir, "cage_%s.csv" % tag), "w")
    log.write("update,env_steps,team_return,ep_len,ploss,vloss,entropy\n")

    obs, info = env.reset(seed=args.seed)
    raw_ret, ep_len = 0.0, 0
    recent, recent_len = [], []
    env_steps = 0; t0 = time.time()

    def msgs_now(obs):
        oh = obs[HQ].astype(np.float32)
        os_ = np.stack([obs[a].astype(np.float32) for a in SUBNETS])   # (4,92)
        with torch.no_grad():
            m = comm.forward(torch.as_tensor(oh, device=device).unsqueeze(0),
                             torch.as_tensor(os_, device=device).unsqueeze(0))[0].cpu().numpy()  # (5,d_m)
        return m[HQ_I], {SUBNETS[i]: m[SUB_I[i]] for i in range(4)}

    for update in range(1, args.updates + 1):
        rec = []
        for t in range(args.rollout):
            masks = masks_for(env, ALL)
            # robust-training baseline: act on + store adversarially-augmented (bit-flipped) obs
            obs_act = {a: _flip_bits(obs[a], AUG_FLIPS) for a in ALL} if AUG_FLIPS > 0 else obs
            if use_comm:
                mh, ms = msgs_now(obs_act)
            acts, lps, vals = {}, {}, {}
            for a in ALL:
                o = obs_act[a].astype(np.float32)
                x = np.concatenate([o, (mh if a == HQ else ms[a])]) if use_comm else o
                ai, lp, v = (hq if a == HQ else sub).act(x, masks[a], device)
                acts[a], lps[a], vals[a] = ai, lp, v
            nobs, r, term, trunc, ninfo = env.step(acts)
            team_r = float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
            done = False
            for d in (term, trunc):
                if isinstance(d, dict):
                    done = done or bool(d.get("__all__", False)) or all(d.get(a, False) for a in ALL)
            rec.append((obs_act, masks, acts, lps, vals, team_r * args.rew_scale, 1.0 if done else 0.0))
            raw_ret += team_r; ep_len += 1; env_steps += 1
            obs = nobs
            if done:
                recent.append(raw_ret); recent_len.append(ep_len)
                raw_ret, ep_len = 0.0, 0
                obs, info = env.reset()

        masks = masks_for(env, ALL)
        if use_comm:
            mh, ms = msgs_now(obs)
        last_v = {}
        for a in ALL:
            o = obs[a].astype(np.float32)
            x = np.concatenate([o, (mh if a == HQ else ms[a])]) if use_comm else o
            _, _, last_v[a] = (hq if a == HQ else sub).act(x, masks[a], device)

        rew = np.array([r[5] for r in rec], dtype=np.float32)
        done = np.array([r[6] for r in rec], dtype=np.float32)
        vals = {a: np.array([r[4][a] for r in rec], dtype=np.float32) for a in ALL}
        adv = {}; ret = {}
        for a in ALL:
            adv[a], ret[a] = gae(rew, vals[a], done, last_v[a], args.gamma, args.lam)

        # ALWAYS the joint per-timestep batch (baseline uses comm=None on the same path)
        batch = {
            "obs_hq": [r[0][HQ].astype(np.float32) for r in rec],
            "obs_sub": [np.stack([r[0][s].astype(np.float32) for s in SUBNETS]) for r in rec],
            "mask_hq": [r[1][HQ] for r in rec],
            "mask_sub": [np.stack([r[1][s] for s in SUBNETS]) for r in rec],
            "act_hq": [r[2][HQ] for r in rec],
            "act_sub": [[r[2][s] for s in SUBNETS] for r in rec],
            "olp_hq": [r[3][HQ] for r in rec],
            "olp_sub": [[r[3][s] for s in SUBNETS] for r in rec],
            "adv_hq": adv[HQ], "ret_hq": ret[HQ],
            "adv_sub": np.stack([adv[s] for s in SUBNETS], axis=1),   # (T,4)
            "ret_sub": np.stack([ret[s] for s in SUBNETS], axis=1),
        }
        stt = ppo_update_joint(sub, hq, comm, opt, batch, device, args.epochs)

        mret = float(np.mean(recent[-10:])) if recent else raw_ret
        mlen = float(np.mean(recent_len[-10:])) if recent_len else ep_len
        log.write("%d,%d,%.1f,%.1f,%.3f,%.3f,%.3f\n" % (update, env_steps, mret, mlen, stt[0], stt[1], stt[2])); log.flush()
        if update % args.log_every == 0:
            print("[%s] upd %4d | steps %7d | team_return %9.1f | ep_len %.0f | %.0f st/s" % (
                args.comm_mode, update, env_steps, mret, mlen, env_steps / (time.time() - t0)), flush=True)

    sd = {"sub": sub.state_dict(), "hq": hq.state_dict()}
    if use_comm:
        sd["comm"] = comm.state_dict()
    torch.save(sd, os.path.join(args.save_dir, "cage_%s.pt" % tag))
    log.close()
    print("DONE %s | final team_return ~ %.1f" % (tag, mret), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comm-mode", default="none",
                    choices=["none", "attn", "no_hier", "vertical_only", "lateral_only", "meanpool"])
    ap.add_argument("--comm-dim", type=int, default=16)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--rollout", type=int, default=2000)
    ap.add_argument("--ep-steps", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--rew-scale", type=float, default=0.01, help="scale reward for value/adv (log raw return)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-dir", default="checkpoints/cage")
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--aug-flips", type=int, default=0, help="robust-training baseline: flip N random obs bits each training step")
    args = ap.parse_args()
    global AUG_FLIPS
    AUG_FLIPS = args.aug_flips
    train(args)


if __name__ == "__main__":
    main()
