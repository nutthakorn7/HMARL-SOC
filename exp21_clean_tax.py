#!/usr/bin/env python3
"""EXP#21 (variant of exp3): surface the CLEAN-PERFORMANCE TAX of running the AE
detect-and-repair layer. exp3 already computed both clean-with-defense (cl) and clean-without-defense
(clean_nodef) but only ever printed the latter, so the paper's "no clean-performance tax" claim had
no reported number. This prints both and the delta.
EXP#3 — DEFENSE-RECOVERY with proper statistics (reviewer P0, the headline defense number).
Fixes the stat-rigor objections to the old defense_recovery.py:
  - all 6 matrix2 seeds (incl. seed42), n_eval configurable (default 60, up from 15-25)
  - HELD-OUT threshold: AE fit on one clean split, tau calibrated on a disjoint clean split (not in-sample)
  - report per-episode returns; headline = POOLED recovery  Sigma(atk_def - atk) / Sigma(clean - atk)
    across all (seed, episode) units  (not a mean of per-seed ratios, which produced 21%..115% noise)
  - bootstrap 95% CI on the pooled recovery (resample (seed,ep) units)
  - realized clean FPR on eval episodes (per-step), to expose the per-episode false-alarm load
  - iterative AE repair (repair-iters), round-proof-attack aware
Run on the mini (cage venv + CybORG on PYTHONPATH).
"""
import argparse, glob, os, re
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

def recon_err(ae, o, device):
    with torch.no_grad():
        x = torch.as_tensor(o, device=device).unsqueeze(0)
        rec = ae(x)
        err = ((rec - x) ** 2).mean().item()
    return err, rec[0].cpu().numpy()

def collect(env, sub, hq, device, n_ep, base):
    so, ho = [], []
    for i in range(n_ep):
        torch.manual_seed(base + i); obs, _ = env.reset(seed=base + i)
        for t in range(EP_STEPS):
            masks = masks_for(env, ALL)
            acts = {}
            for a in ALL:
                pol = hq if a == HQ else sub
                acts[a] = act_of(pol, obs[a].astype(np.float32), masks[a], device, True)
                (ho if a == HQ else so).append(obs[a].astype(np.float32))
            obs, r, term, trunc, info = env.step(acts)
            if _done(term, trunc):
                break
    return np.asarray(so, np.float32), np.asarray(ho, np.float32)

def run_ep(env, sub, hq, aes, taus, device, ep_seed, k, defend, repair_iters, fpr_counter=None):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed)
    tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0]:
                o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
            if defend:
                ae, tau = (aes["hq"], taus["hq"]) if a == HQ else (aes["sub"], taus["sub"])
                for _ in range(repair_iters):
                    err, rec = recon_err(ae, o, device)
                    if fpr_counter is not None and k == 0:   # count clean false alarms
                        fpr_counter[0] += 1; fpr_counter[1] += int(err > tau)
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
    """pooled recovery = sum(atkdef-atk)/sum(clean-atk); bootstrap CI over units."""
    clean, atk, atkdef = map(np.asarray, (clean, atk, atkdef))
    num = atkdef - atk; den = clean - atk
    point = num.sum() / den.sum() if den.sum() != 0 else float("nan")
    rng = np.random.default_rng(seed); n = len(clean); out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        ds = den[idx].sum()
        if ds != 0:
            out.append(num[idx].sum() / ds)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return point, lo, hi

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=60)
    ap.add_argument("--n-collect", type=int, default=8)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--repair-iters", type=int, default=5)
    ap.add_argument("--tax-only", action="store_true", help="only run the two clean arms (2x faster) for the clean-performance-tax measurement")
    ap.add_argument("--base", type=int, default=200000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3")))
    device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    cks = sorted(glob.glob(os.path.join(args.ckpt_dir, "cage_none_seed*.pt")))
    cks = [c for c in cks if "_u" not in os.path.basename(c)]
    print("=== EXP#3 DEFENSE-RECOVERY + CIs (k=%d, n_eval=%d, held-out tau@FPR=%.0f%%, repair-iters=%d) ===" %
          (args.k, args.n_eval, args.fpr * 100, args.repair_iters))
    print("%-10s %9s %9s %8s %8s %8s %7s" % ("seed", "clean_nodef", "clean_DEF", "tax", "attack", "atk_def", "recov%"))
    C, A, D = [], [], []
    TAX = []   # pooled per-episode across seeds
    fpr_counter = [0, 0]
    for ck in cks:
        d = torch.load(ck, map_location=device)
        sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(d["sub"]); sub.eval()
        hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(d["hq"]); hq.eval()
        # collect clean obs, split fit/cal for HELD-OUT threshold
        Xs, Xh = collect(env, sub, hq, device, args.n_collect, args.base + 50000)
        def fit_and_tau(X, dim, hidden):
            n = len(X); cut = n // 2
            Xf, Xc = X[:cut], X[cut:]
            ae = train_ae(make_ae(dim, hidden, device), Xf, args.epochs, device)
            with torch.no_grad():
                ec = ((ae(torch.as_tensor(Xc, device=device)) - torch.as_tensor(Xc, device=device)) ** 2).mean(1).cpu().numpy()
            return ae, float(np.quantile(ec, 1 - args.fpr))
        ae_s, tau_s = fit_and_tau(Xs, SUB_OBS, 32)
        ae_h, tau_h = fit_and_tau(Xh, HQ_OBS, 64)
        aes = {"sub": ae_s, "hq": ae_h}; taus = {"sub": tau_s, "hq": tau_h}
        cl, at, de = [], [], []
        for i in range(args.n_eval):
            s = args.base + i
            cl.append(run_ep(env, sub, hq, aes, taus, device, s, 0, True, args.repair_iters, fpr_counter))  # clean+def -> FPR
            if not args.tax_only:
                at.append(run_ep(env, sub, hq, aes, taus, device, s, args.k, False, args.repair_iters))
                de.append(run_ep(env, sub, hq, aes, taus, device, s, args.k, True, args.repair_iters))
            else:
                at.append(float('nan')); de.append(float('nan'))
        cl, at, de = np.array(cl), np.array(at), np.array(de)
        # NOTE clean here is clean+def (recovery denominator uses undefended clean; recompute a few undefended-clean)
        clean_nodef = np.array([run_ep(env, sub, hq, aes, taus, device, args.base + i, 0, False, args.repair_iters) for i in range(args.n_eval)])
        gap = float("nan") if args.tax_only else clean_nodef.mean() - at.mean()
        rec = float("nan") if args.tax_only else (100 * (de.mean() - at.mean()) / gap if abs(gap) > 1e-6 else float("nan"))
        name = re.search(r"seed(\d+)", ck).group(0)
        flag = "" if (args.tax_only or abs(gap) > 150) else "  (gap within noise -> % unreliable)"
        tax = clean_nodef.mean() - cl.mean()   # >0 means the defense COSTS clean return
        print("%-10s %9.1f %9.1f %8.1f %8.1f %8.1f %6.1f%%%s" % (name, clean_nodef.mean(), cl.mean(), tax, at.mean(), de.mean(), rec, flag))
        TAX.append((clean_nodef.mean(), cl.mean()))
        C.extend(clean_nodef); A.extend(at); D.extend(de)
    if TAX:
        import numpy as _np
        nd=_np.array([a for a,b in TAX]); wd=_np.array([b for a,b in TAX])
        taxes = nd - wd
        rng=_np.random.default_rng(11); bs=[rng.choice(taxes,len(taxes),replace=True).mean() for _ in range(20000)]
        print("\nCLEAN-PERFORMANCE TAX (clean_nodef - clean_with_defense), per seed: %s" % _np.round(taxes,1).tolist())
        print("MEAN TAX = %.1f return  (bootstrap 95%% CI [%.1f, %.1f])  |  mean clean_nodef=%.1f, mean clean_DEF=%.1f  => %.2f%% of clean" %
              (taxes.mean(), _np.percentile(bs,2.5), _np.percentile(bs,97.5), nd.mean(), wd.mean(), 100*taxes.mean()/abs(nd.mean())))
    if args.tax_only:
        return
    pt, lo, hi = boot_ratio(C, A, D)
    realized_fpr = 100 * fpr_counter[1] / max(1, fpr_counter[0])
    print("\nPOOLED recovery = Sigma(atk_def-atk)/Sigma(clean-atk) = %.1f%%  (bootstrap 95%% CI [%.1f%%, %.1f%%])" %
          (100 * pt, 100 * lo, 100 * hi))
    print("realized clean per-step FPR (held-out tau) = %.2f%%  -> ~%.1f false alarms/agent/500-step episode" %
          (realized_fpr, realized_fpr / 100 * 500))
    print("pooled over %d seeds x %d eps = %d episode-units" % (len(cks), args.n_eval, len(C)))

if __name__ == "__main__":
    main()
