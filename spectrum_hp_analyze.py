#!/usr/bin/env python3
"""Analyze the high-power sharded spectrum: is the attack's damage related to defender skill?
Decisive stats (what the reviewer demanded):
  - per-checkpoint clean/attacked/damage with bootstrap CI (per-episode paired)
  - per-SEED slope of damage-vs-clean with bootstrap 95% CI (does the CI exclude a negative slope?)
  - POOLED slope with CI
  - damage-vs-training-budget slope per seed
  - does the attack bite at EVERY checkpoint (paired Wilcoxon per checkpoint)?
"""
import argparse, glob, math
import numpy as np

def wilcoxon_signed_rank_p(d):
    """Two-sided Wilcoxon signed-rank via normal approx (no scipy). d = paired differences."""
    d = d[d != 0]
    n = len(d)
    if n < 6:
        return float("nan")
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    W = min(r[d > 0].sum(), r[d < 0].sum())
    mu = n * (n + 1) / 4.0
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (W - mu) / sd
    # two-sided normal tail
    p = 1.0 - math.erf(abs(z) / math.sqrt(2.0))
    return p

def boot_slope(x, y, B=5000, seed=0):
    rng = np.random.default_rng(seed); n = len(x); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) == 0:
            continue
        out.append(np.polyfit(x[i], y[i], 1)[0])
    if not out:
        return float("nan"), float("nan"), float("nan")
    return float(np.polyfit(x, y, 1)[0]), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

def boot_mean(v, B=5000, seed=0):
    rng = np.random.default_rng(seed); n = len(v)
    out = [v[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="/tmp/spectrum_hp_k20_shard*.csv")
    args = ap.parse_args()
    rows = []
    for p in glob.glob(args.glob):
        for ln in open(p).read().splitlines()[1:]:
            if not ln.strip():
                continue
            a = ln.split(",")
            rows.append((int(a[0]), int(a[1]), int(a[2]), float(a[3]), float(a[4])))
    if not rows:
        print("no data for", args.glob); return
    arr = np.array(rows)
    seeds = sorted(set(arr[:, 0].astype(int)))
    print("=== HIGH-POWER SPECTRUM (%d episode-rows) ===" % len(arr))
    print("%-14s %9s %9s %9s %8s %10s" % ("ckpt", "clean", "attacked", "damage", "dmg%", "bites? p"))
    per_ck = {}
    for sd in seeds:
        for up in sorted(set(arr[arr[:, 0] == sd][:, 1].astype(int))):
            m = arr[(arr[:, 0] == sd) & (arr[:, 1] == up)]
            c, a = m[:, 3], m[:, 4]
            dmg = c - a                       # paired per-episode damage
            dm, lo, hi = boot_mean(dmg)
            p = wilcoxon_signed_rank_p(dmg)
            pct = 100 * dm / abs(c.mean()) if c.mean() != 0 else 0
            per_ck[(sd, up)] = (c.mean(), a.mean(), dm, lo, hi, p, len(m))
            print("seed%d_u%-8d %9.1f %9.1f %9.1f %7.1f%% %10.4f" % (sd, up, c.mean(), a.mean(), dm, pct, p))

    print("\n=== DECISIVE: slope of damage vs clean-return (higher clean = better defender) ===")
    print("    negative slope => damage FALLS as the defender improves")
    for sd in seeds:
        ks = [(u, v) for (s, u), v in per_ck.items() if s == sd]
        x = np.array([v[0] for _, v in ks]); y = np.array([v[2] for _, v in ks])
        r = np.corrcoef(x, y)[0, 1]; sl, lo, hi = boot_slope(x, y)
        verdict = "CI EXCLUDES 0 -> real" if (lo < 0 and hi < 0) or (lo > 0 and hi > 0) else "CI spans 0 -> NOT significant"
        print("seed%d: corr=%+.3f slope=%+.4f CI=[%+.4f,%+.4f]  %s" % (sd, r, sl, lo, hi, verdict))
    x = np.array([v[0] for v in per_ck.values()]); y = np.array([v[2] for v in per_ck.values()])
    r = np.corrcoef(x, y)[0, 1]; sl, lo, hi = boot_slope(x, y)
    verdict = "CI EXCLUDES 0 -> real" if (lo < 0 and hi < 0) or (lo > 0 and hi > 0) else "CI spans 0 -> NOT significant"
    print("POOLED: corr=%+.3f slope=%+.4f CI=[%+.4f,%+.4f]  %s" % (r, sl, lo, hi, verdict))

    print("\n=== damage vs TRAINING BUDGET (per seed) ===")
    for sd in seeds:
        ks = sorted([(u, v) for (s, u), v in per_ck.items() if s == sd])
        x = np.array([float(u) for u, _ in ks]); y = np.array([v[2] for _, v in ks])
        r = np.corrcoef(x, y)[0, 1]; sl, lo, hi = boot_slope(x, y)
        verdict = "CI EXCLUDES 0 -> real" if (lo < 0 and hi < 0) or (lo > 0 and hi > 0) else "CI spans 0 -> NOT sig"
        print("seed%d: corr(upd,damage)=%+.3f slope=%+.3f/upd CI=[%+.3f,%+.3f]  %s" % (sd, r, sl, lo, hi, verdict))

    bites = sum(1 for v in per_ck.values() if v[3] > 0)      # bootstrap CI lower bound > 0
    sig = sum(1 for v in per_ck.values() if v[5] < 0.05)
    print("\n=== does the attack bite at EVERY skill level? ===")
    print("  checkpoints where damage CI excludes 0: %d/%d | Wilcoxon p<0.05: %d/%d" % (bites, len(per_ck), sig, len(per_ck)))
    d = np.array([v[2] for v in per_ck.values()])
    print("  damage: min=%.1f median=%.1f max=%.1f" % (d.min(), np.median(d), d.max()))

if __name__ == "__main__":
    main()
