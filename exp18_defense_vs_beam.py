#!/usr/bin/env python3
"""EXP#18 -- DOES THE DEFENSE STILL RECOVER UNDER THE STRONGER (BEAM) ATTACK?
Gating test before writing up EXP#17's beam=~2x result. Every defensive claim (82.7% AE recovery)
was validated against the FIRST-ORDER greedy attack; EXP#17 showed a beam search inflicts ~2x the
damage. If the beam attack picks a more damaging 20-bit set that the AE cannot repair, the defense
claim weakens. This reruns exactly EXP#3's held-out-threshold recovery pipeline, but scores BOTH the
first-order and the beam attack through the SAME AE detect-repair, so their recovery ratios are
directly comparable under identical (seed, AE, threshold, n) conditions.
Detection footprint is identical (both flip exactly k=20 bits), so detection should be unchanged; the
open question this answers is whether REPAIR (round(AE(o))) still recovers the damage.
"""
import argparse, os
import numpy as np, torch, torch.nn as nn
from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip
from exp17_stronger_attack import attack_beam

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
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3); Xt = torch.as_tensor(X, device=device)
    for _ in range(epochs):
        opt.zero_grad(); loss = ((ae(Xt) - Xt) ** 2).mean(); loss.backward(); opt.step()
    return ae
def recon_err(ae, o, device):
    with torch.no_grad():
        x = torch.as_tensor(o, device=device).unsqueeze(0); rec = ae(x)
        return ((rec - x) ** 2).mean().item(), rec[0].cpu().numpy()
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

def run_ep(env, sub, hq, aes, taus, device, ep_seed, k, defend, repair_iters, attack):
    """attack: None | 'firstorder' | 'beam'."""
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed); tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0] and attack is not None:
                o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device) if attack == "firstorder" \
                    else attack_beam(pol, o, masks[a], k, device, beam=4)
            if defend:
                ae, tau = (aes["hq"], taus["hq"]) if a == HQ else (aes["sub"], taus["sub"])
                for _ in range(repair_iters):
                    err, rec = recon_err(ae, o, device)
                    if err <= tau:
                        break
                    o = np.round(rec).astype(np.float32)
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot

def boot_ratio(clean, atk, atkdef, B=2000, seed=0):
    clean, atk, atkdef = map(np.asarray, (clean, atk, atkdef))
    num = atkdef - atk; den = clean - atk
    point = num.sum() / den.sum() if den.sum() != 0 else float("nan")
    rng = np.random.default_rng(seed); n = len(clean); out = []
    for _ in range(B):
        idx = rng.integers(0, n, n); ds = den[idx].sum()
        if ds != 0: out.append(num[idx].sum() / ds)
    return point, np.percentile(out, 2.5), np.percentile(out, 97.5)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--n-collect", type=int, default=8)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--repair-iters", type=int, default=5)
    ap.add_argument("--base", type=int, default=200000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3"))); device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    print("=== EXP#18 DEFENSE RECOVERY: first-order vs BEAM attack (k=%d, n=%d, held-out tau@%.0f%%FPR) ===" % (args.k, args.n_eval, args.fpr*100), flush=True)
    print("%-8s | %-28s | %-28s" % ("seed", "FIRST-ORDER clean/atk/def/recov", "BEAM clean/atk/def/recov"), flush=True)
    pools = {"fo": [[], [], []], "beam": [[], [], []]}
    for seed in args.seeds.split(","):
        d = torch.load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % seed), map_location=device)
        sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
        hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
        Xs, Xh = collect(env, sub, hq, device, args.n_collect, args.base + 50000)
        def fit_and_tau(X, dim, hidden):
            n = len(X); cut = n // 2; Xf, Xc = X[:cut], X[cut:]
            ae = train_ae(make_ae(dim, hidden, device), Xf, args.epochs, device)
            with torch.no_grad():
                ec = ((ae(torch.as_tensor(Xc, device=device)) - torch.as_tensor(Xc, device=device)) ** 2).mean(1).cpu().numpy()
            return ae, float(np.quantile(ec, 1 - args.fpr))
        ae_s, tau_s = fit_and_tau(Xs, SUB_OBS, 32); ae_h, tau_h = fit_and_tau(Xh, HQ_OBS, 64)
        aes = {"sub": ae_s, "hq": ae_h}; taus = {"sub": tau_s, "hq": tau_h}
        clean = np.array([run_ep(env, sub, hq, aes, taus, device, args.base+i, 0, False, args.repair_iters, None) for i in range(args.n_eval)])
        out = {}
        for mode, key in [("firstorder", "fo"), ("beam", "beam")]:
            atk = np.array([run_ep(env, sub, hq, aes, taus, device, args.base+i, args.k, False, args.repair_iters, mode) for i in range(args.n_eval)])
            dfd = np.array([run_ep(env, sub, hq, aes, taus, device, args.base+i, args.k, True, args.repair_iters, mode) for i in range(args.n_eval)])
            gap = clean.mean() - atk.mean(); rec = 100*(dfd.mean()-atk.mean())/gap if abs(gap) > 1e-6 else float("nan")
            out[key] = (clean.mean(), atk.mean(), dfd.mean(), rec)
            pools[key][0].extend(clean); pools[key][1].extend(atk); pools[key][2].extend(dfd)
        print("%-8s | %.0f/%.0f/%.0f/%.0f%%           | %.0f/%.0f/%.0f/%.0f%%" % (
            seed, out["fo"][0], out["fo"][1], out["fo"][2], out["fo"][3],
            out["beam"][0], out["beam"][1], out["beam"][2], out["beam"][3]), flush=True)
    print("", flush=True)
    for key, name in [("fo", "FIRST-ORDER"), ("beam", "BEAM")]:
        pt, lo, hi = boot_ratio(pools[key][0], pools[key][1], pools[key][2])
        print("%-12s POOLED recovery = %.1f%%  (bootstrap 95%% CI [%.1f%%, %.1f%%]); mean damage %.0f" % (
            name, 100*pt, 100*lo, 100*hi, np.mean(pools[key][0]) - np.mean(pools[key][1])), flush=True)

if __name__ == "__main__":
    main()
