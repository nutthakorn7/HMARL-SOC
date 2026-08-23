#!/usr/bin/env python3
"""Analyze the CAGE-4 LHC ablation matrix. Per-arm final team_return (mean of last K updates),
median[IQR] across seeds, + unpaired Mann-Whitney U vs the no-comm baseline. Python 3.9-safe."""
import csv, glob, math, os, re, sys
from collections import defaultdict

# Two modes:
#   cage_analyze.py <dir>            -> training-return mode (cage_*.csv, mean of last-K updates)
#   cage_analyze.py --eval <csv>     -> fixed-eval mode (one row per arm,seed: team_return)
EVAL_CSV = None
if len(sys.argv) > 2 and sys.argv[1] == "--eval":
    EVAL_CSV = sys.argv[2]
DIR = sys.argv[1] if (len(sys.argv) > 1 and sys.argv[1] != "--eval") else "checkpoints/cage_matrix"
LASTK = int(os.environ.get("LASTK", "5"))
PAT = re.compile(r"cage_(?P<arm>.+)_seed(?P<seed>\d+)\.csv$")
BASE = "none"


def phi(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def median(xs):
    s = sorted(xs); n = len(s)
    return float("nan") if not n else (s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))
def quart(xs, p):
    s = sorted(xs); n = len(s)
    if not n: return float("nan")
    i = p * (n - 1); lo, hi = int(math.floor(i)), int(math.ceil(i))
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def mwu(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2: return float("nan"), float("nan")
    comb = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(comb); i = 0
    while i < len(comb):
        j = i
        while j + 1 < len(comb) and comb[j + 1][0] == comb[i][0]: j += 1
        for k in range(i, j + 1): ranks[k] = (i + j) / 2.0 + 1
        i = j + 1
    R1 = sum(ranks[k] for k in range(len(comb)) if comb[k][1] == 0)
    U1 = R1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    sd = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    if sd == 0: return U1, float("nan")
    z = (U1 - mu) / sd
    return U1, 2 * (1 - phi(abs(z)))


arms = defaultdict(list)   # arm -> [return per seed]
if EVAL_CSV:
    for r in csv.DictReader(open(EVAL_CSV)):
        arms[r["arm"]].append(float(r["team_return"]))
    HEADER = "=== CAGE-4 FIXED-EVAL team_return (common episodes) | higher=better | random=-27213 ==="
else:
    for p in sorted(glob.glob(os.path.join(DIR, "cage_*.csv"))):
        m = PAT.search(os.path.basename(p))
        if not m: continue
        rows = list(csv.DictReader(open(p)))
        if len(rows) < 2: continue
        vals = [float(r["team_return"]) for r in rows[-LASTK:]]
        arms[m.group("arm")].append(sum(vals) / len(vals))
    HEADER = "=== CAGE-4 final team_return (mean last %d updates) | higher=better | random=-27213 ===" % LASTK

if not arms:
    print("no data (EVAL_CSV=%s DIR=%s)" % (EVAL_CSV, DIR)); sys.exit(0)

def rank(a): return (0, a) if a == BASE else ((1, a) if a == "attn" else (2, a))
order = sorted(arms, key=rank)
print(HEADER)
print("%-16s %3s | %-24s" % ("arm", "n", "median [IQR]  (per-seed finals)"))
for a in order:
    xs = arms[a]
    print("%-16s %3d | %.0f [%.0f, %.0f]   %s" % (
        a, len(xs), median(xs), quart(xs, .25), quart(xs, .75),
        "[" + ", ".join("%.0f" % v for v in sorted(xs)) + "]"))

if BASE in arms:
    print("\n=== each comm arm vs no-comm baseline (Mann-Whitney U, two-sided) ===")
    for a in order:
        if a == BASE: continue
        U, p = mwu(arms[a], arms[BASE])
        dm = median(arms[a]) - median(arms[BASE])
        sig = "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else "ns"
        verdict = ("%s BETTER" % a) if dm > 0 else ("baseline better" if dm < 0 else "tie")
        print("  %-16s dmedian=%+8.0f  U=%5.1f  p=%.3f %-3s  -> %s" % (
            a, dm, U, p, sig, verdict if p < .10 else "(no sig diff)"))
