import numpy as np, glob, os, re
np.random.seed(42)
ARCHIVE="/private/tmp/claude-501/-Users-pop7-Library-CloudStorage-OneDrive-MonsterConnectCo--Ltd-Research-Submited-CF3-HMARL-SOC-ITC-cscc2026/09b04c6b-05c4-4e54-bdd4-b2d082030065/scratchpad/experiment_archive/spectrum_attribution"
rows=[]
for f in sorted(glob.glob(os.path.join(ARCHIVE,"exp15_seed*.out"))):
    for ln in open(f):
        m=re.match(r"\s*none_seed(\d+)_u(\d+)\s+(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)",ln)
        if m:
            seed,u,upd,clean,dg,dr=m.groups()
            rows.append((int(seed),int(upd),float(clean),float(dg),float(dr)))
rows=np.array([(s,u,c,g,r) for s,u,c,g,r in rows])

def boot_ci(x,n=10000):
    x=np.asarray(x); bs=[np.mean(np.random.choice(x,len(x),replace=True)) for _ in range(n)]
    return np.percentile(bs,2.5),np.percentile(bs,97.5)

print("=== EXP#15 SPECTRUM ATTRIBUTION: gradient vs random damage across training budget ===")
print("(4 seeds x 10 checkpoints, k=20, sub0, n=50/cell)\n")

# by budget level, pooled over 4 seeds
print("%-6s %8s %8s %8s %8s %s"%("upd","grad","rand","adv=g-r","adv_CI","n"))
for u in sorted(set(rows[:,1].astype(int))):
    sub=rows[rows[:,1]==u]
    g,r=sub[:,3],sub[:,4]; adv=g-r
    lo,hi=boot_ci(adv)
    star="  <-- adv CI includes 0" if lo<=0<=hi else ""
    print("%-6d %8.1f %8.1f %8.1f  [%6.1f,%6.1f] %d%s"%(u,g.mean(),r.mean(),adv.mean(),lo,hi,len(sub),star))

# LOW vs HIGH budget split
low=rows[rows[:,1]<=100]; high=rows[rows[:,1]>=120]
print("\n=== LOW budget (u20-100) vs HIGH budget (u120-200), pooled ===")
for name,blk in [("LOW",low),("HIGH",high)]:
    g,r=blk[:,3],blk[:,4]; adv=g-r
    glo,ghi=boot_ci(g); alo,ahi=boot_ci(adv)
    print("%-5s: grad %.1f [%.1f,%.1f] | rand %.1f | grad_advantage %.1f [%.1f,%.1f] (n=%d)"%(
        name,g.mean(),glo,ghi,r.mean(),adv.mean(),alo,ahi,len(blk)))

# correlation of grad-advantage with budget
from numpy import corrcoef
adv_all=rows[:,3]-rows[:,4]
print("\n=== does the gradient ADVANTAGE fall with budget? ===")
print("corr(update, grad_advantage) = %.3f"%corrcoef(rows[:,1],adv_all)[0,1])
print("corr(update, grad_damage)    = %.3f"%corrcoef(rows[:,1],rows[:,3])[0,1])
print("corr(update, rand_damage)    = %.3f"%corrcoef(rows[:,1],rows[:,4])[0,1])

# how many high-budget cells have grad indistinguishable from rand (both small)?
print("\n=== per-cell: at HIGH budget, is grad still > rand? ===")
hb=rows[rows[:,1]>=120]
gwins=np.sum((hb[:,3]-hb[:,4])>50)  # grad advantage > 50 return
print("HIGH-budget cells where grad_damage - rand_damage > 50: %d / %d"%(gwins,len(hb)))
print("HIGH-budget cells where grad_advantage <= 0 (grad no better than random): %d / %d"%(np.sum((hb[:,3]-hb[:,4])<=0),len(hb)))
