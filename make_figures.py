#!/usr/bin/env python3
"""Build Fig 1 (stealth sweet-spot: detector AUC vs k) and Fig 2 (adaptive-attacker Pareto:
detection-vs-damage frontier) from freshly-run, single-condition sweep data. Reads the raw
script output text and parses it -- no numbers are hand-typed or reconstructed from memory,
everything traces to a specific script run on a specific checkpoint.
"""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

# ---------- Fig 1: detector AUC vs k (defense_gate.py --ks 5,10,20,40) ----------
def parse_gate(path):
    txt = open(path).read()
    # real format: "5    | AE=0.995 | bitcount=0.205 | 5.6"  /  "10   | AE=1.000 (perfect) | bitcount=0.420 | 8.4"
    ks, ae_auc, triv_auc = [], [], []
    pat = re.compile(r"^\s*(\d+)\s*\|\s*AE=([\d.]+)(?:\s*\([^)]*\))?\s*\|\s*bitcount=([\d.]+)", re.M)
    for m in pat.finditer(txt):
        ks.append(int(m.group(1))); ae_auc.append(float(m.group(2))); triv_auc.append(float(m.group(3)))
    return ks, ae_auc, triv_auc

def make_fig1(gate_path, out_path):
    ks, ae_auc, triv_auc = parse_gate(gate_path)
    if not ks:
        print("FIG1: no parseable rows in", gate_path, "-- dumping raw file for manual parse:")
        print(open(gate_path).read())
        return False
    order = sorted(range(len(ks)), key=lambda i: ks[i])
    ks = [ks[i] for i in order]; ae_auc = [ae_auc[i] for i in order]; triv_auc = [triv_auc[i] for i in order]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.plot(ks, ae_auc, "o-", color="#c0392b", label="Structural AE detector", linewidth=2, markersize=7)
    ax.plot(ks, triv_auc, "s--", color="#2c3e50", label="Naive bit-count detector", linewidth=2, markersize=7)
    ax.axhline(0.5, color="gray", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Attack budget k (bits flipped)")
    ax.set_ylabel("Detector AUC (clean vs. attacked)")
    ax.set_title("Stealth sweet-spot: small k evades the naive\ndetector but not the structural AE (seed 1)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    print("FIG1 saved:", out_path, "| points:", list(zip(ks, ae_auc, triv_auc)))
    return True

# ---------- Fig 2: adaptive-attacker Pareto (adaptive_attack.py per k) ----------
def parse_adaptive(path):
    txt = open(path).read()
    clean = None
    m = re.search(r"clean team_return\s*=\s*(-?[\d.]+)", txt)
    if m: clean = float(m.group(1))
    rows = []  # (lambda, team_return, drop, detect)
    for line in txt.splitlines():
        m = re.match(r"\s*([\d.]+)\s*\|\s*(-?[\d.]+)\s*\|\s*(-?[\d.]+)\s*\|\s*([\d.]+)", line)
        if m:
            rows.append((float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return clean, rows

def make_fig2(paths_by_k, out_path):
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    colors = {5: "#2980b9", 10: "#27ae60", 20: "#c0392b"}
    any_ok = False
    for k, path in paths_by_k.items():
        clean, rows = parse_adaptive(path)
        if not rows:
            print("FIG2: no parseable rows for k=%d in %s -- raw dump:" % (k, path))
            print(open(path).read())
            continue
        rows.sort()
        drops = [r[2] for r in rows]; dets = [r[3] for r in rows]; lams = [r[0] for r in rows]
        ax.plot(drops, dets, "o-", color=colors.get(k, "gray"), label="k=%d" % k, linewidth=2, markersize=6)
        for lam, d, det in zip(lams, drops, dets):
            if lam in (0, 30, 100):
                ax.annotate("λ=%g" % lam, (d, det), textcoords="offset points", xytext=(4, 4), fontsize=7)
        any_ok = True
    if not any_ok:
        return False
    ax.axhline(0.5, color="gray", linewidth=0.8, linestyle=":", label="50% detection")
    ax.set_xlabel("Attack effectiveness (team-return drop)")
    ax.set_ylabel("AE detection rate")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Adaptive-attacker Pareto: detection vs. damage\nas the attacker trades strength for stealth (seed 1)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    print("FIG2 saved:", out_path)
    return True

if __name__ == "__main__":
    ok1 = make_fig1("/tmp/fig_data/gate_sweep.out", "/tmp/fig_data/fig1_stealth.png")
    ok2 = make_fig2({5: "/tmp/fig_data/adaptive_k5.out", 10: "/tmp/fig_data/adaptive_k10.out", 20: "/tmp/fig_data/adaptive_k20.out"},
                     "/tmp/fig_data/fig2_adaptive_pareto.png")
    print("DONE fig1=%s fig2=%s" % (ok1, ok2))
