#!/usr/bin/env python3
"""
Statistics for the HMARL-SOC LHC ablation matrix.

Training is NONDETERMINISTIC (async actor-learner) -> runs are UNPAIRED samples.
So we report, per arm: median [IQR], n, collapse-count; and pairwise UNPAIRED
Mann-Whitney U tests for the key contrasts, with rank-biserial effect size.

Two input modes:
  --mode eval  --in checkpoints/matrix/eval_results.csv   (one row per arm,seed: the CLEAN fixed-eval)
  --mode train --dir checkpoints/matrix                    (raw train_*.csv; trailing-window per run)

Python 3.9-safe, no scipy.
"""
import argparse, csv, glob, math, os, re, sys
from collections import defaultdict

METRICS = ["reward", "fpr", "csr", "mttd", "mttr"]
# (better direction): +1 = higher better, -1 = lower better
BETTER = {"reward": +1, "csr": +1, "fpr": -1, "mttd": -1, "mttr": -1}
TRAIN_RE = re.compile(r"train_(?P<arm>.+)_seed(?P<seed>\d+)\.csv$")


def phi(x):  # standard normal CDF
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def median(xs):
    s = sorted(xs); n = len(s)
    if n == 0: return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def quartiles(xs):
    s = sorted(xs); n = len(s)
    if n == 0: return float("nan"), float("nan")
    def q(p):
        idx = p * (n - 1); lo = int(math.floor(idx)); hi = int(math.ceil(idx))
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)
    return q(0.25), q(0.75)


def mann_whitney_u(a, b):
    """Two-sided Mann-Whitney U with tie-corrected normal approximation.
    Returns (U, z, p, rank_biserial). rank_biserial in [-1,1]; >0 => group a stochastically larger."""
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0: return float("nan"), float("nan"), float("nan"), float("nan")
    combined = [(v, 0) for v in a] + [(v, 1) for v in b]
    combined.sort(key=lambda t: t[0])
    # average ranks with tie handling
    ranks = [0.0] * len(combined); i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1): ranks[k] = avg
        i = j + 1
    R1 = sum(ranks[k] for k in range(len(combined)) if combined[k][1] == 0)
    U1 = R1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    n = n1 + n2
    # tie correction
    tie_term = 0.0; i = 0
    while i < len(combined):
        j = i
        while j + 1 < len(combined) and combined[j + 1][0] == combined[i][0]:
            j += 1
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    sigma = math.sqrt((n1 * n2 / 12.0) * ((n + 1) - tie_term / (n * (n - 1)))) if n > 1 else 0.0
    if sigma == 0:
        return U1, float("nan"), float("nan"), float("nan")
    z = (U1 - mu) / sigma
    p = 2.0 * (1.0 - phi(abs(z)))
    rank_biserial = 2.0 * U1 / (n1 * n2) - 1.0     # >0 => a larger
    return U1, z, p, rank_biserial


def load_eval(path):
    arms = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for r in csv.DictReader(fh):
            for m in METRICS:
                if m in r and r[m] not in ("", None):
                    arms[r["arm"]][m].append(float(r[m]))
    return arms


def load_train(dirpath, window):
    arms = defaultdict(lambda: defaultdict(list))
    for p in sorted(glob.glob(os.path.join(dirpath, "train_*.csv"))):
        m = TRAIN_RE.search(os.path.basename(p))
        if not m: continue
        with open(p) as fh:
            rows = list(csv.DictReader(fh))
        if len(rows) < 100: continue
        win = rows[-window:]
        def col(name, scale=1.0):
            vs = []
            for rr in win:
                try: vs.append(float(rr[name]) * scale)
                except (KeyError, ValueError): pass
            return sum(vs) / len(vs) if vs else float("nan")
        arms[m.group("arm")]["reward"].append(col("reward"))
        arms[m.group("arm")]["fpr"].append(col("fpr", 100.0))
        arms[m.group("arm")]["csr"].append(col("csr", 100.0))
        arms[m.group("arm")]["mttd"].append(col("mttd"))
        arms[m.group("arm")]["mttr"].append(col("mttr"))
    return arms


def arm_rank(a):
    if a.startswith("A0"): return (0, a)
    if a.startswith("A1"): return (1, a)
    if a.startswith("C1"): return (2, a)
    return (3, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "train"], default="eval")
    ap.add_argument("--in", dest="infile", default="checkpoints/matrix/eval_results.csv")
    ap.add_argument("--dir", default="checkpoints/matrix")
    ap.add_argument("--window", type=int, default=2000)
    ap.add_argument("--collapse-csr", type=float, default=30.0, help="csr(%) below this = collapsed run")
    args = ap.parse_args()

    arms = load_eval(args.infile) if args.mode == "eval" else load_train(args.dir, args.window)
    if not arms:
        print("no data found"); sys.exit(1)
    order = sorted(arms.keys(), key=arm_rank)

    print("=== per-arm summary (median [IQR], n) | mode=%s ===" % args.mode)
    print("%-16s %3s | %-18s %-18s %-16s %-16s %-16s %s" %
          ("arm", "n", "reward", "FPR%", "CSR%", "MTTD", "MTTR", "collapsed"))
    for a in order:
        n = len(arms[a].get("csr", []))
        cells = []
        for m in METRICS:
            xs = [x for x in arms[a].get(m, []) if not math.isnan(x)]
            md = median(xs); q1, q3 = quartiles(xs)
            cells.append("%.3f[%.3f,%.3f]" % (md, q1, q3) if m in ("reward", "fpr")
                         else "%.1f[%.1f,%.1f]" % (md, q1, q3))
        ncol = sum(1 for x in arms[a].get("csr", []) if x < args.collapse_csr)
        print("%-16s %3d | %-18s %-18s %-16s %-16s %-16s %d/%d" %
              (a, n, cells[0], cells[1], cells[2], cells[3], cells[4], ncol, n))

    # key unpaired contrasts
    def contrast(g1, g2, title):
        if g1 not in arms or g2 not in arms: return
        print("\n--- %s :  %s  vs  %s ---" % (title, g1, g2))
        for m in METRICS:
            a = [x for x in arms[g1].get(m, []) if not math.isnan(x)]
            b = [x for x in arms[g2].get(m, []) if not math.isnan(x)]
            if len(a) < 2 or len(b) < 2: continue
            U, z, p, rb = mann_whitney_u(a, b)
            dmed = median(a) - median(b)
            better = ("%s better" % g1) if (dmed * BETTER[m] > 0) else ("%s better" % g2)
            sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else "ns"
            print("  %-7s dmedian=%+8.3f  U=%6.1f  p=%.3f %-3s  effect(rb)=%+.2f  -> %s"
                  % (m, dmed, U, p, sig, rb, better if p < 0.10 else "(no sig diff)"))

    print("\n=== EVERY ARM vs NO-COMM BASELINE (A0) — does communication help at all? ===")
    for a in order:
        if a != "A0_baseline":
            contrast(a, "A0_baseline", "vs-baseline")

    print("\n=== KEY CONTRASTS (Mann-Whitney U, two-sided; * p<.10 ** p<.05 *** p<.01) ===")
    contrast("A1_lhc_attn", "A0_baseline", "PRIMARY: LHC vs baseline")
    contrast("C1_detach_at", "A1_lhc_attn", "FPR-FIX: detached-AT vs full-LHC")
    contrast("C1b_at_lam02", "A1_lhc_attn", "FPR-FIX: lambda_at=0.2 vs full-LHC")
    contrast("A1_lhc_attn", "B1_meanpool", "MECHANISM: attention vs meanpool")
    contrast("A1_lhc_attn", "B2_no_hier", "MECHANISM: hierarchy vs no-hier")
    contrast("A1_lhc_attn", "B3a_vertical", "MECHANISM: full vs vertical-only")
    contrast("A1_lhc_attn", "B3b_lateral", "MECHANISM: full vs lateral-only")


if __name__ == "__main__":
    main()
