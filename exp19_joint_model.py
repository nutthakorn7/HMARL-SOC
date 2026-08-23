#!/usr/bin/env python3
"""EXP#19 -- JOINT MODEL damage ~ clean_score + training_budget (KBS reviewer objection #1).
Pure reanalysis of the existing 40-checkpoint spectrum data (spectrum4_result.out); no new compute.

The panel's #1 objection: the paper claims robustness is on 'an axis orthogonal to clean score', but
that is a CONDITIONAL-INDEPENDENCE statement (does score add info about damage once budget is
controlled?) and cannot be established by two SEPARATE simple regressions (damage~score and
damage~budget). The required test is the JOINT model. This script fits it and reports the partial
correlation of damage with clean score CONTROLLING for training budget, with:
  (1) pooled OLS partial correlation,
  (2) within-seed (seed-fixed-effects) partial correlation -- the cleanest 'within a training run'
      framing, since budget range u20..u200 is identical across seeds,
  (3) a CLUSTER bootstrap over the 4 seeds (resample whole training runs) for CIs that respect the
      serial dependence of 10 checkpoints from one run -- exactly the dependence the reviewer flagged.
Reports budget's partial coefficient too (Result 2 should survive: damage falls with budget).
"""
import re, numpy as np

SPEC = "/Users/pop7/Library/CloudStorage/OneDrive-MonsterConnectCo.,Ltd/Research/Submited_CF3 HMARL-SOC/journal_adversarial/experiment_archive/spectrum4_result.out"

rows = []
for line in open(SPEC):
    m = re.match(r"\s*seed(\d)_u(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", line)
    if m:
        seed, upd, clean, attacked, damage = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
        rows.append((seed, upd, clean, damage))
assert len(rows) == 40, "expected 40 checkpoints, got %d" % len(rows)
seeds = np.array([r[0] for r in rows]); budget = np.array([r[1] for r in rows], float)
score = np.array([r[2] for r in rows]); damage = np.array([r[3] for r in rows])
print("Parsed %d checkpoints, %d seeds (%s), budgets %d..%d" %
      (len(rows), len(set(seeds)), sorted(set(seeds)), budget.min(), budget.max()))

def partial_corr(d, s, b):
    """partial correlation of d & s controlling for b (residualize both on [1,b], correlate residuals)."""
    X = np.column_stack([np.ones_like(b), b])
    beta_d, *_ = np.linalg.lstsq(X, d, rcond=None); rd = d - X @ beta_d
    beta_s, *_ = np.linalg.lstsq(X, s, rcond=None); rs = s - X @ beta_s
    if rd.std() < 1e-9 or rs.std() < 1e-9:
        return np.nan
    return np.corrcoef(rd, rs)[0, 1]

def joint_ols(d, s, b):
    """damage ~ 1 + score + budget; return standardized partial coefs (score, budget)."""
    Sz = (s - s.mean()) / s.std(); Bz = (b - b.mean()) / b.std(); Dz = (d - d.mean()) / d.std()
    X = np.column_stack([np.ones_like(Sz), Sz, Bz]); beta, *_ = np.linalg.lstsq(X, Dz, rcond=None)
    return beta[1], beta[2]  # std partial coef of score, of budget

def demean_within_seed(x, seeds):
    y = x.copy().astype(float)
    for s in set(seeds):
        m = seeds == s; y[m] = y[m] - y[m].mean()
    return y

# --- reference: simple correlations ---
r_ds = np.corrcoef(damage, score)[0, 1]
r_db = np.corrcoef(damage, budget)[0, 1]
print("\n[Reference] simple r(damage, score)=%+.3f | simple r(damage, budget)=%+.3f" % (r_ds, r_db))

# --- (1) pooled joint model ---
pc_pool = partial_corr(damage, score, budget)
b_score, b_budget = joint_ols(damage, score, budget)
print("\n[1 POOLED joint model] damage ~ score + budget")
print("    partial r(damage, score | budget) = %+.3f" % pc_pool)
print("    standardized partial coef: score=%+.3f, budget=%+.3f" % (b_score, b_budget))

# --- (2) within-seed (seed fixed effects) ---
d_w, s_w, b_w = demean_within_seed(damage, seeds), demean_within_seed(score, seeds), demean_within_seed(budget, seeds)
pc_within = partial_corr(d_w, s_w, b_w)
bws, bwb = joint_ols(d_w, s_w, b_w)
print("\n[2 WITHIN-SEED joint model] (seed-demeaned; asks 'within one training run')")
print("    partial r(damage, score | budget) = %+.3f" % pc_within)
print("    standardized partial coef: score=%+.3f, budget=%+.3f" % (bws, bwb))

# --- (3) cluster bootstrap over the 4 seeds ---
uniq = sorted(set(seeds)); by_seed = {s: np.where(seeds == s)[0] for s in uniq}
rng = np.random.default_rng(12345)
B = 20000
pc_boot, bs_boot, bb_boot = [], [], []
for _ in range(B):
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    idx = np.concatenate([by_seed[s] for s in pick])
    d, s, b = damage[idx], score[idx], budget[idx]
    if len(set(b)) < 2:
        continue
    pc_boot.append(partial_corr(d, s, b))
    bsc, bbd = joint_ols(d, s, b)
    bs_boot.append(bsc); bb_boot.append(bbd)
pc_boot = np.array([x for x in pc_boot if np.isfinite(x)])
bb_boot = np.array([x for x in bb_boot if np.isfinite(x)])
ci = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
print("\n[3 CLUSTER BOOTSTRAP over 4 seeds, B=%d]" % B)
print("    partial r(damage, score | budget): %+.3f  95%% CI [%+.3f, %+.3f]" % (pc_pool, *ci(pc_boot)))
print("    budget std partial coef:           %+.3f  95%% CI [%+.3f, %+.3f]" % (b_budget, *ci(bb_boot)))

print("\n=== READ-OUT ===")
zero_in = ci(pc_boot)[0] <= 0 <= ci(pc_boot)[1]
budget_neg = ci(bb_boot)[1] < 0
print("score|budget partial-corr CI %s zero  ->  %s" %
      ("CONTAINS" if zero_in else "EXCLUDES",
       "score adds no info about damage once budget is controlled (supports orthogonality claim)" if zero_in
       else "score retains a partial association (claim would need softening)"))
print("budget partial coef CI %s  ->  %s" %
      ("< 0 (excludes zero)" if budget_neg else "includes zero",
       "Result 2 survives the joint model: damage falls with budget controlling for score" if budget_neg
       else "budget effect not robust in joint model"))
