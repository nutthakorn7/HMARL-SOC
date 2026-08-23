#!/usr/bin/env python3
"""EXP#19b -- DECOUPLED joint model, ruling out the mathematical-coupling artifact (advisor catch).

EXP#19 found partial r(damage, score | budget) = +0.49 (CI excludes 0), suggesting 'at fixed budget,
higher clean score -> MORE damage'. But damage = clean - attacked and score = clean share the clean
term, so shared sampling noise in clean mechanically inflates that correlation (Oldham's fallacy;
regressing a difference on its own baseline). The dispositive fix: estimate `score` from a DISJOINT
set of episodes than the `clean` used in `damage`, so their noise cannot overlap.

Per-episode paired data (seed, upd, ep, clean, attacked), 50 ep/checkpoint, in the shard CSVs.
Split each checkpoint's episodes into A (even) and B (odd):
    score  = mean(clean over A)
    damage = mean(clean over B) - mean(attacked over B)     # paired within B; disjoint from A
=> score and damage use non-overlapping clean episodes -> coupling removed.
Report coupled (all-50, EXP#19 reproduction) vs decoupled (split), averaged over the two
symmetric splits, with a cluster bootstrap over the 4 seeds. Also the attacked~score+budget
cross-check (attacked is not clean-derived).
"""
import csv, glob, re, numpy as np
from collections import defaultdict

CSVS = glob.glob("/Users/pop7/Library/CloudStorage/OneDrive-MonsterConnectCo.,Ltd/Research/Submited_CF3 HMARL-SOC/journal_adversarial/experiment_archive/spectrum_hp*_k20_shard*.csv")
data = defaultdict(list)  # (seed,upd) -> list of (ep, clean, attacked)
for fn in CSVS:
    for r in csv.DictReader(open(fn)):
        data[(int(r["seed"]), int(r["upd"]))].append((int(r["ep"]), float(r["clean"]), float(r["attacked"])))
keys = sorted(data)
print("Loaded %d checkpoints from %d shard files; episodes/ckpt: %s" %
      (len(keys), len(CSVS), sorted(set(len(v) for v in data.values()))))

def partial_corr(d, s, b):
    X = np.column_stack([np.ones_like(b), b])
    rd = d - X @ np.linalg.lstsq(X, d, rcond=None)[0]
    rs = s - X @ np.linalg.lstsq(X, s, rcond=None)[0]
    return np.corrcoef(rd, rs)[0, 1] if rd.std() > 1e-9 and rs.std() > 1e-9 else np.nan

def build(split):
    """split=None -> coupled (all 50); 'even'/'odd' -> score from that half, damage from the other."""
    seeds, budget, score, damage, attacked_m = [], [], [], [], []
    for (sd, u) in keys:
        eps = data[(sd, u)]
        clean = np.array([c for _, c, _ in eps]); atk = np.array([a for _, _, a in eps])
        idx_even = np.array([i for i, (e, _, _) in enumerate(eps) if e % 2 == 0])
        idx_odd = np.array([i for i, (e, _, _) in enumerate(eps) if e % 2 == 1])
        if split is None:
            sc = clean.mean(); dm = clean.mean() - atk.mean()
        elif split == "even":
            sc = clean[idx_even].mean(); dm = clean[idx_odd].mean() - atk[idx_odd].mean()
        else:
            sc = clean[idx_odd].mean(); dm = clean[idx_even].mean() - atk[idx_even].mean()
        seeds.append(sd); budget.append(u); score.append(sc); damage.append(dm); attacked_m.append(atk.mean())
    return (np.array(seeds), np.array(budget, float), np.array(score), np.array(damage), np.array(attacked_m))

def cluster_boot(seeds, budget, y, x, B=20000):
    uniq = sorted(set(seeds)); by = {s: np.where(seeds == s)[0] for s in uniq}
    rng = np.random.default_rng(777); out = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[s] for s in pick])
        if len(set(budget[idx])) < 2:
            continue
        pc = partial_corr(y[idx], x[idx], budget[idx])
        if np.isfinite(pc):
            out.append(pc)
    return np.percentile(out, 2.5), np.percentile(out, 97.5)

# --- coupled reproduction (should match EXP#19 ~+0.49) ---
sd, bu, sc, dm, am = build(None)
pc_coupled = partial_corr(dm, sc, bu)
print("\n[COUPLED  all-50]  partial r(damage, score|budget) = %+.3f  (reproduces EXP#19; contains the artifact)" % pc_coupled)

# --- decoupled: average of the two symmetric splits ---
pcs = []
for split in ("even", "odd"):
    sd, bu, sc, dm, am = build(split)
    pcs.append(partial_corr(dm, sc, bu))
pc_dec = np.mean(pcs)
# CI from one split (even) via cluster bootstrap
sd, bu, sc, dm, am = build("even")
lo, hi = cluster_boot(sd, bu, dm, sc)
print("[DECOUPLED split] partial r(damage, score|budget) = %+.3f  (mean of even/odd splits: %+.3f, %+.3f)" % (pc_dec, pcs[0], pcs[1]))
print("                  cluster-bootstrap 95%% CI (even split) = [%+.3f, %+.3f]" % (lo, hi))

# --- cross-check: attacked_return ~ score + budget (attacked is NOT clean-derived) ---
sd, bu, sc, dm, am = build(None)
pc_atk = partial_corr(am, sc, bu)
print("\n[CROSS-CHECK] partial r(attacked_return, score|budget) = %+.3f  (coupling-free view)" % pc_atk)

print("\n=== VERDICT ===")
if abs(pc_dec) < 0.15 or (lo <= 0 <= hi):
    print("Decoupled partial-r collapses toward zero / CI spans zero -> the +0.49 was largely the")
    print("clean-baseline COUPLING ARTIFACT. The honest claim stands: no reliable score<->robustness")
    print("link after decoupling; budget is the robustness axis. Reviewer #1 answered by the joint")
    print("model WITHOUT a 'higher skill = more fragile' claim.")
else:
    print("Decoupled partial-r remains clearly positive -> a REAL conditional-fragility effect")
    print("(higher clean score -> more damage at fixed budget) survives the coupling check.")
