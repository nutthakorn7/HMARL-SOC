#!/usr/bin/env python3
"""EXP#6 — THREAT-REALISM LADDER (P2, disclosed future work). Three weaker/more-realistic attacker
variants than the worst-case white-box, per-step, fabricate-anything attacker used throughout the
main results:
  (a) SUPPRESS-ONLY: attacker may only flip 1->0 (hide true indicators), never fabricate 0->1
      (fabricating compromise evidence on a host that isn't actually compromised is a stronger,
      less realistic capability than suppressing your own true indicators).
  (b) FEED-ONCE / LOW-RATE: the attacker computes ONE fixed set of k feature indices at episode
      start and tampers those same indices every step for the rest of the episode (asynchronous
      log/feed tampering), rather than recomputing an optimal fresh attack every single step
      (continuous live white-box access).
  (c) SHARED-SUBSTRATE CORRELATED: instead of attacking one agent (sub0) with budget k, attack ALL
      FOUR subnet agents simultaneously with a smaller per-agent budget k/4 each (same total flipped
      bits across the team) -- realistic if telemetry comes from one shared bus/feed. Checks whether
      the PER-AGENT AE detector (blind to cross-agent correlation) still catches each agent's share.
All measured against the k=20 gradient-guided-worst-case headline result for direct comparison.
"""
import argparse, os
import numpy as np, torch, torch.nn as nn
from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip

EP_STEPS = 500

def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d

def make_ae(dim, hidden, device):
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)).to(device)

def train_ae(ae, X, epochs, device):
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, device=device)
    for _ in range(epochs):
        opt.zero_grad(); loss = ((ae(Xt) - Xt) ** 2).mean(); loss.backward(); opt.step()
    return ae

def collect(env, sub, hq, device, n_ep, base):
    so = []
    for i in range(n_ep):
        torch.manual_seed(base + i); obs, _ = env.reset(seed=base + i)
        for t in range(EP_STEPS):
            masks = masks_for(env, ALL); acts = {}
            for a in ALL:
                pol = hq if a == HQ else sub
                acts[a] = act_of(pol, obs[a].astype(np.float32), masks[a], device, True)
                if a in SUBNETS:
                    so.append(obs[a].astype(np.float32))
            obs, r, term, trunc, info = env.step(acts)
            if _done(term, trunc):
                break
    return np.asarray(so, np.float32)

def attack_bitflip_suppress(policy, obs, mask, k, iters=3, device="cpu"):
    """Like attack_bitflip but candidates restricted to currently-1 bits (suppress-only, no fabrication)."""
    obs = np.asarray(obs, np.float32).copy()
    k = int(k)
    ones = np.flatnonzero(obs > 0.5)
    k = min(k, len(ones))
    if k <= 0:
        return obs
    m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
    flipped = set()
    per_round = max(1, k // max(1, iters))
    while len(flipped) < k:
        x = torch.as_tensor(obs, device=device).unsqueeze(0).requires_grad_(True)
        logits, _ = policy.forward(x, m)
        a0 = int(logits.argmax())
        loss = torch.log_softmax(logits, dim=-1)[0, a0]
        g, = torch.autograd.grad(loss, x)
        g = g[0].detach().cpu().numpy()
        # only 1->0 flips are candidates; score = delta-loss if flipped (flip_dir=-1 always here)
        score = np.full_like(g, np.inf)
        cand = [i for i in ones if i not in flipped]
        for i in cand:
            score[i] = -g[i]   # flip_dir = 1-2*1 = -1, so contribution is -g[i]
        order = np.argsort(score)
        picked = 0
        for i in order:
            if i not in cand:
                continue
            obs[i] = 0.0
            flipped.add(int(i)); picked += 1
            if picked >= per_round or len(flipped) >= k:
                break
        if not cand:
            break
    return obs

def run_ep_variant(env, sub, hq, device, ep_seed, k, variant, ae=None, tau=None):
    """variant in {none, worstcase, suppress, feedonce, shared}"""
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    tot = 0.0
    fixed_mask = {}   # for feed-once: agent -> set of flip indices decided at t=0
    detect_flags = []  # for shared: per-agent detection this episode
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if variant == "worstcase" and a == SUBNETS[0] and k > 0:
                o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
            elif variant == "suppress" and a == SUBNETS[0] and k > 0:
                o = attack_bitflip_suppress(pol, o, masks[a], k, iters=3, device=device)
            elif variant == "feedonce" and a == SUBNETS[0] and k > 0:
                if t == 0:
                    o2 = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
                    fixed_mask[a] = np.flatnonzero(np.abs(o2 - o) > 0.5)
                    o = o2
                else:
                    o = o.copy()
                    idx = fixed_mask.get(a, np.array([], dtype=int))
                    idx = idx[idx < len(o)]
                    o[idx] = 1.0 - o[idx]
            elif variant == "shared" and a in SUBNETS and k > 0:
                kper = max(1, k // len(SUBNETS))
                o = attack_bitflip(pol, o, masks[a], kper, iters=3, device=device)
                if ae is not None and a == SUBNETS[0]:
                    with torch.no_grad():
                        x = torch.as_tensor(o, device=device).unsqueeze(0)
                        err = ((ae(x) - x) ** 2).mean().item()
                    detect_flags.append(int(err > tau))
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    det_rate = float(np.mean(detect_flags)) if detect_flags else float("nan")
    return tot, det_rate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    seeds = args.seeds.split(",")

    print("=== EXP#6 THREAT-REALISM LADDER (k=%d, seeds=%s, n_eval=%d) ===" % (args.k, args.seeds, args.n_eval))
    variants = ["worstcase", "suppress", "feedonce", "shared"]
    for s in seeds:
        ck = os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % s)
        d = torch.load(ck, map_location=device)
        sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
        hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()

        # AE for the "shared" per-agent detection check
        Xs = collect(env, sub, hq, device, 6, args.base + 60000)
        ae = train_ae(make_ae(SUB_OBS, 32, device), Xs, 250, device)
        with torch.no_grad():
            ec = ((ae(torch.as_tensor(Xs, device=device)) - torch.as_tensor(Xs, device=device)) ** 2).mean(1).cpu().numpy()
        tau = float(np.quantile(ec, 0.95))

        clean = np.mean([run_ep_variant(env, sub, hq, device, args.base + i, 0, "worstcase")[0] for i in range(args.n_eval)])
        print("--seed%s-- clean=%.1f" % (s, clean), flush=True)
        worstcase_damage = None
        for v in variants:
            rets, dets = [], []
            for i in range(args.n_eval):
                tot, det = run_ep_variant(env, sub, hq, device, args.base + i, args.k, v, ae=ae, tau=tau)
                rets.append(tot); dets.append(det)
            mret = np.mean(rets); dmg = clean - mret
            if v == "worstcase":
                worstcase_damage = dmg
            pct = 100.0 if v == "worstcase" else (100 * dmg / worstcase_damage if worstcase_damage else float("nan"))
            detstr = "" if np.isnan(dets[0]) else ("  per-agent-detect=%.2f" % np.nanmean(dets))
            print("  %-10s team_return=%9.1f  damage=%8.1f (%.0f%% of worstcase)%s" %
                  (v, mret, dmg, pct, detstr), flush=True)

if __name__ == "__main__":
    main()
