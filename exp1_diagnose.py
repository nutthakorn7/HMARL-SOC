#!/usr/bin/env python3
"""DIAGNOSTIC: is the adaptive attacker's lambda term actually doing anything at k=20?
Checks (single seed, single agent, few episodes, fast):
 1. Does team_return (damage) actually fall as lambda rises? (if adaptive optimization works,
    it should sacrifice some damage to try to reduce detection, even if detection floors at 1.0)
 2. Do the FLIPPED BIT SETS differ between lambda=0 and lambda=30? (direct proof lambda changes
    the optimization, independent of whether detection changes)
 3. Magnitude check: |g_p| vs lam*|g_a| at the first flip of the first attacked step, across lambda,
    to see whether the AE gradient term is even large enough to matter relative to the policy term.
"""
import numpy as np, torch
from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of

EP_STEPS = 500

def make_ae(dim, hidden, device):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim)).to(device)

def train_ae(ae, X, epochs, device):
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    Xt = torch.as_tensor(X, device=device)
    for _ in range(epochs):
        opt.zero_grad(); (((ae(Xt) - Xt) ** 2).mean()).backward(); opt.step()
    return ae

def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d

def collect(env, sub, hq, device, n_ep, base):
    so, ho = [], []
    for i in range(n_ep):
        torch.manual_seed(base + i); obs, _ = env.reset(seed=base + i)
        for t in range(EP_STEPS):
            masks = masks_for(env, ALL); acts = {}
            for a in ALL:
                pol = hq if a == HQ else sub
                acts[a] = act_of(pol, obs[a].astype(np.float32), masks[a], device, True)
                (ho if a == HQ else so).append(obs[a].astype(np.float32))
            obs, r, term, trunc, info = env.step(acts)
            if _done(term, trunc):
                break
    return np.asarray(so, np.float32), np.asarray(ho, np.float32)

def adaptive_bitflip_diag(policy, obs, mask, k, ae, lam, iters, device, want_grad_report=False):
    obs = np.asarray(obs, np.float32).copy()
    m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
    flipped = set(); per_round = max(1, k // max(1, iters))
    grad_report = None
    while len(flipped) < k:
        x = torch.as_tensor(obs, device=device).unsqueeze(0).requires_grad_(True)
        logits, _ = policy.forward(x, m)
        a0 = int(logits.argmax())
        ploss = torch.log_softmax(logits, dim=-1)[0, a0]
        aeloss = ((ae(x) - x) ** 2).mean()
        g_p, = torch.autograd.grad(ploss, x, retain_graph=True)
        g_a, = torch.autograd.grad(aeloss, x)
        if want_grad_report and grad_report is None:
            gp = g_p[0].detach().cpu().numpy(); ga = g_a[0].detach().cpu().numpy()
            grad_report = (float(np.abs(gp).mean()), float(np.abs(ga).mean()), float(np.abs(lam * ga).mean()))
        flip_dir = 1.0 - 2.0 * obs
        combined = g_p[0].detach().cpu().numpy() * flip_dir + lam * g_a[0].detach().cpu().numpy() * flip_dir
        order = np.argsort(combined); picked = 0
        for i in order:
            if i in flipped:
                continue
            obs[i] = 1.0 - obs[i]; flipped.add(int(i)); picked += 1
            if picked >= per_round or len(flipped) >= k:
                break
    return obs, sorted(flipped), grad_report

def run_ep_diag(env, sub, hq, ae, tau, device, ep_seed, k, lam, iters, target):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    tot = 0.0; flags = 0; n_atk = 0
    first_flips = None; grad_report = None
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == target:
                want = (t == 0)
                o, flips, gr = adaptive_bitflip_diag(pol, o, masks[a], k, ae, lam, iters, device, want_grad_report=want)
                if t == 0:
                    first_flips = flips; grad_report = gr
                with torch.no_grad():
                    x = torch.as_tensor(o, device=device).unsqueeze(0)
                    err = ((ae(x) - x) ** 2).mean().item()
                flags += int(err > tau); n_atk += 1
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot, (flags / n_atk if n_atk else 0.0), first_flips, grad_report

def main():
    device = torch.device("cpu"); torch.set_num_threads(2)
    ck = "checkpoints/cage_matrix2/cage_none_seed1.pt"
    d = torch.load(ck, map_location=device)
    sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
    hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
    env = make_env(EP_STEPS, 300000)
    target = SUBNETS[0]

    Xs, Xh = collect(env, sub, hq, device, 6, 300000)
    ae = train_ae(make_ae(SUB_OBS, 32, device), Xs, 300, device)
    with torch.no_grad():
        e = ((ae(torch.as_tensor(Xs, device=device)) - torch.as_tensor(Xs, device=device)) ** 2).mean(1).cpu().numpy()
    tau = float(np.quantile(e, 0.95))
    print("tau (5%% FPR) = %.5f" % tau)

    base = 100000
    lams = [0, 3, 10, 30, 100, 1000]
    print("\n=== DIAGNOSTIC: damage + flip-set + gradient-magnitude vs lambda (seed1, sub0, k=20, n=10 eps) ===")
    print("%-6s %10s %10s %8s %20s" % ("lambda", "team_ret", "detect", "n_diff_bits(vs l=0)", "|g_p| |g_a| |lam*g_a|"))
    base_flips = None
    for lam in lams:
        rets, dets, ff = [], [], None
        for i in range(10):
            tot, det, flips, gr = run_ep_diag(env, sub, hq, ae, tau, device, base + i, 20, float(lam), 3, target)
            rets.append(tot); dets.append(det)
            if i == 0:
                ff = flips; grr = gr
        if lam == 0:
            base_flips = set(ff)
        diff = len(set(ff).symmetric_difference(base_flips))
        print("%-6g %10.1f %10.3f %8d %20s" % (lam, np.mean(rets), np.mean(dets), diff,
              "%.5f %.5f %.5f" % grr))

if __name__ == "__main__":
    main()
