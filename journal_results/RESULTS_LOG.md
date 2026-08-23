# Experimental Results Log — "When Is a Learned SOC Defender Vulnerable?"

This is the complete, raw-traceable record of every experiment behind the paper's numbers. Every
number quoted in `main.tex` / `draft.md` can be found in one of the files listed here. Kept as
supplementary evidence in case an editor/reviewer asks for raw data or wants to verify a specific
figure.

**Provenance note:** everything was computed on a Mac mini (M4) via SSH, using CybORG CAGE-4 v4.0,
checkpoints in `checkpoints/cage_matrix2/` (final, 6 seeds: 1,2,3,4,5,42) and `checkpoints/cage_spectrum/`
(skill-spectrum sweep, 4 seeds: 6,7,8,9, checkpointed every 20 training updates). All scripts are
plain Python + PyTorch, no notebooks. Raw script source lives alongside this log in `../` (scratchpad)
and was also staged on the mini under `~/hmarl-soc-code/*.py`.

---

## 1. Defender competence ladder (§7.0 / Table 1)
**File:** derived inline during the session (values in Table 1 of main.tex); ladder computation:
`/tmp/ladder_fix.py` on mini.
- Monitor-only: −6,760 ± 1,508
- Random (mask-respecting): −4,895 ± 1,037
- Our MAPPO (seed 1): −2,330 ± 818 (6-seed median −2,068)

## 2. CAGE-4 headline attack, 6 seeds (§7.1 / Table 2)
**File:** `fig_data/t2b_seed*.csv` (6 files — the corrected run including clean baseline at eps=0).
Script: `run_cage_attack_m0.py --targets none,sub --eps "0,40" --bitflip --n-eval 15`.
| seed | clean | attacked | damage |
|---|---|---|---|
| 1 | −2,424.8 | −2,929.3 | 504.5 |
| 2 | −2,036.5 | −2,816.1 | 779.7 |
| 3 | −2,251.7 | −3,725.3 | 1,473.5 |
| 4 | −2,657.0 | −2,812.5 | 155.5 |
| 5 | −2,289.9 | −3,603.9 | 1,314.1 |
| 42 | −2,151.3 | −2,679.4 | 528.1 |

## 3. Skill-spectrum sweep — clean score vs. training budget (§7.1a / Table 3)
**Files:** `spectrum_hp_k20_shard*.csv` (seeds 6,7; n=50/ckpt) + `spectrum_hp89_k20_shard*.csv`
(seeds 8,9; n=50/ckpt) → merged analysis `spectrum4_result.out`. 40 checkpoints total (u20…u200 ×
4 seeds), 2,000 paired episodes. This is the paper's central finding:
- Damage vs. clean return: pooled r=+0.02, slope +0.015, CI [−0.15,+0.25] — **null**.
- Damage vs. training budget: all 4 seeds' bootstrap CIs exclude zero (range −2.52 to −3.45/update) — **real**.
- 28/40 checkpoints significantly degraded (bootstrap CI); 29/40 by paired Wilcoxon p<0.05.
- Full 40-row table (checkpoint, clean, attacked, damage, p) is in `spectrum4_result.out`.

## 4. Stealth sweet-spot — detector AUC vs. attack budget (§7.2 / Fig. 1)
**File:** `fig_data/gate_sweep.out`. Script: `defense_gate.py --ks "5,10,20,40"`, seed 1.
| k | AE-AUC | naive bit-count AUC |
|---|---|---|
| 5 | 0.995 | 0.205 |
| 10 | 1.000 | 0.420 |
| 20 | 1.000 | 0.976 |
| 40 | 1.000 | 1.000 |

## 5. Defense recovery, 6 seeds (§7.3 / Table 4)
**File:** `exp3_result.out`. Script: `exp3_recovery_ci.py`, k=20, held-out AE threshold (5% FPR),
5 repair iterations, pooled-ratio recovery metric.
- Per-seed recovery: 74.5%, 79.3%, 81.9%, 83.4%, 84.8%, 92.4% (median 82.7%).
- Realized held-out clean FPR: 3.7–10.8% (not the nominal 5% — disclosed in the paper).

## 6. Adaptive-attacker Pareto (§7.4 / Fig. 2)
**Multi-seed headline:** `exp1_result.out`. Script: `exp1_adaptive_multiseed.py`, k=20, 5 seeds
(1–5) × 2 agents (sub0, HQ) × λ∈{0,3,10,30}. Result: detection rate = 1.00 in every single cell
(bootstrap CI [1.00,1.00]).
**Mechanism diagnostic** (why detection saturates): seed-1-only, λ swept to 1000, tracks damage +
flip-set-diff + gradient magnitudes — confirms λ is genuinely active (flip set changes, |λ·∇e|
dominates |∇ℓ| 10× at λ=1000, damage falls 3172→2401) but detection never moves off 1.00 (fixed L0
budget is structurally too large to hide). Raw numbers recorded in conversation; not a separate
saved file (ad hoc diagnostic script `exp1_diagnose.py`, output captured in session transcript).
**k-sweep Pareto data used for Fig. 2:** `fig_data/adaptive_k5.out`, `adaptive_k10.out`,
`adaptive_k20.out` (seed 1, λ∈{0,3,10,30,100}). Only k=5 shows a real trade-off (detect 97%→25%);
the evading point (λ=100) has damage −83 (attack stopped working).

## 7. Baselines & ablations (§7.5)
- **Rounding:** 0 recovery by construction (round-proof attack) — no separate file, stated by design.
- **Randomized smoothing:** counter-productive (negative recovery) — from earlier session work
  (`adaptive_attack.py`-era exploration; not re-run this pass).
- **Adversarial training:** `--aug-flips 20` trained checkpoints; robustness-eval numbers quoted
  in the paper (seed42, seed1) — from earlier session logs.
- **Attack attribution (gradient vs. random flip), 6 seeds:** `exp4_result.out`. Gradient damage
  +702 (pooled), random-flip damage −41 (noise). Script: `exp4_attribution.py`.
- **Generalization (which-agent + multi-red), 3 seeds:** `exp5_result.out`. Script:
  `exp5_generalization.py`. sub0 +859, sub1 −217, sub2 +465, sub3 −390, HQ +535 (mean damage);
  multi-red: FiniteStateRed 859, DiscoveryFSRed 828, RandomSelectRed 908.

## 8. P2 — repair-iteration sensitivity (§7.5, new)
**Files:** `p2_data/exp89_seed1.out`, `exp89_seed2.out`, `exp89_seed3.out`. Script:
`exp8_9_sensitivity.py`, k=20, n_eval=15/config, 3 seeds.
| repair_iters | median recovery (3 seeds) |
|---|---|
| 1 | 96.9% (range 87.2–103.8%) |
| 2 | 74.0% |
| 3 | 70.8% |
| 5 (our default) | 74.9% |
| 10 | 74.9% (identical to iters=5 — early-stop convergence) |

## 9. P2 — AE size / FPR-threshold ablation (§7.5, new)
**Same files as §8 above** (exp8_9_sensitivity.py's second half). 3 seeds, k=20, repair_iters=5.
| config | median recovery |
|---|---|
| hidden=16, FPR=5% | 66.9% |
| hidden=32, FPR=5% (our default) | 74.9% |
| hidden=64, FPR=5% | 80.5% |
| hidden=32, FPR=1% | 95.7% |
| hidden=32, FPR=10% | 90.7% |

## 10. P2 — threat-realism ladder (§7.5, new)
**Files:** `p2_data/exp6_seed1.out`, `exp6_seed2.out`, `exp6_seed3.out`. Script:
`exp6_realism_ladder.py`, k=20, n_eval=15, 3 seeds. Damage relative to worst-case attacker = 100%.
| variant | median (3 seeds) | range |
|---|---|---|
| suppress-only (1→0 only, no fabrication) | 101% | 52–129% |
| feed-once / low-rate (fixed flip-set per episode) | 62% | 56–70% |
| shared-substrate (4 agents, k/4 each) | 105% | 67–112% (per-agent detect median 96%) |

## 11. P2 — black-box surrogate-transfer attack (§7.5/§8, closes a named limitation) — COMPLETE
**File:** `p2_data/exp10_transfer.out` (complete — 6 directed pairs among seeds {1,2,3}, n_eval=20,
k=20, 120 transfer episodes total). Script: `exp10_transfer.py`. Tests whether an attack computed
on a *surrogate* model (a different, independently-trained seed) still damages a *different* target
model when the attacker has no gradient access to the real deployed weights.
| target←surrogate | clean | white-box | transfer | damage | % of white-box |
|---|---|---|---|---|---|
| seed1←seed2 | −2,391.5 | −3,116.2 | −3,396.2 | 1,004.8 | 139% |
| seed1←seed3 | −2,391.5 | −3,116.2 | −2,907.0 | 515.5 | 71% |
| seed2←seed1 | −2,139.6 | −2,848.3 | −2,205.5 | 65.9 | 9% |
| seed2←seed3 | −2,139.6 | −2,848.3 | −2,444.4 | 304.8 | 43% |
| seed3←seed1 | −2,204.8 | −3,174.4 | −2,405.6 | 200.8 | 21% |
| seed3←seed2 | −2,204.8 | −3,174.4 | −3,124.0 | 919.2 | 95% |
- All six pairs show positive transfer damage. Pooled ratio Σdamage_t/Σdamage_wb = 3,011.0/4,806.0
  = **62.6%** (median per-pair 57%, range 9–139%).
- **Per-pair spread is not treated as evidence of surrogate/target-specific structure.** Sanity
  check: seed1's white-box damage in this run (n_eval=20) is 724.7, vs. 504.5 for the identical
  checkpoint+attack in the Table 2 headline run (n_eval=15, §2 above) — a 44% swing from
  episode-sampling alone, i.e. a per-cell noise floor of roughly ±200 return. That is larger than
  the resolution needed to order six point estimates, so only the pooled 62.6% is reported in the
  paper as reliable; the 9–139% range is disclosed but not narratively interpreted.

## 12. P2 — agent-position asymmetry diagnostic (§7.5/§8, closes an "unresolved" note) — COMPLETE
**File:** `p2_data/exp11_agent_position.out`. Script: `scripts/exp11_agent_position.py`, k=20, 3
seeds (1,2,3) × 3 clean episodes each under `FiniteStateRedAgent`, 900 leverage samples/agent.
Follow-up to §7 item 7's "which agent" ablation, which found sub0/sub2/HQ genuinely attackable but
sub1/sub3 not, under one shared subnet policy (identical weights for all four subnet agents — see
`cage_mappo.py`). Since weights are identical, only local observation statistics can differ.
Measured per agent: (a) mean active-bit fraction (mean of obs), (b) achievable clean-action
log-prob drop from a k=20 gradient-guided flip at that state (the quantity `attack_bitflip`
minimizes) — purely descriptive, n=5 agents, no significance test.
| agent | mean active-bit fraction | mean leverage (log-prob drop) | known team-return damage |
|---|---|---|---|
| sub0 | 0.0661 | 1.6329 | +859 (attackable) |
| sub1 | 0.1181 | 1.3689 | −217 (not attackable) |
| sub2 | 0.0660 | 1.5780 | +465 (attackable) |
| sub3 | 0.1159 | 1.2774 | −390 (not attackable) |
| HQ | 0.0786 | 2.6613 | +535 (attackable) |
- Clean separation, **opposite of the initial hypothesis**: we expected more active telemetry to
  mean more signal to suppress (per §10's suppress-only finding), i.e. attackable agents having
  *higher* active-bit fraction. Instead attackable agents (sub0, sub2, HQ) have *lower* active-bit
  fraction (0.066–0.079) than non-attackable ones (sub1, sub3: 0.116–0.118), and correspondingly
  *higher* leverage. Interpretation: a sparser-telemetry agent's few active bits carry
  disproportionate decision weight, making them more fragile to a fixed k-bit budget.
- Within-group consistency is tight (sub0≈sub2 on both metrics; sub1≈sub3 on both metrics),
  computed independently across 3 separately-trained seeds — not attributed to noise, though we
  still report this as descriptive only given n=5 agents.

## 13. P2 — attention-architecture robustness check (§8 "Architecture scope" limitation) — COMPLETE
**Motivation:** §8 names "Architecture scope" as a limitation — all results are on MLP-based MAPPO;
graph/attention or belief-state architectures might be incidentally more input-robust, untested.
This experiment trains a self-attention-body policy (`scripts/attn_policy.py` — per-feature
embedding + multi-head self-attention pooling, same 92-dim subnet / 210-dim HQ observation
interface as `Policy` in `cage_mappo.py`, drop-in checkpoint-compatible action heads, verified
`forward(x,mask)->(logits,value)` byte-identical in signature so `cage_attack.py` works unmodified)
and repeats the exact same training budget (80 updates × 2,000-step rollout, `comm-mode none`) and
the exact same attack protocol as the MLP headline (Table 2 / §2 above: `--targets none,sub --eps
0,40 --bitflip --n-eval 15`, i.e. k=40 bits flipped across all four subnet agents simultaneously),
to see whether attention changes vulnerability.
**Training.** 3 seeds (1,2,3), 80 updates each, Mac mini, ~6.5h wall-clock (smoke-tested first: 5
updates/seed 999, checkpoint save/load round-trip verified byte-exact against `AttnPolicy`'s
`state_dict` before committing to the full run). Final clean competence:
| seed | final team_return |
|---|---|
| 1 | −2,905.4 |
| 2 | −1,611.9 |
| 3 | −2,801.2 |
Median ≈ −2,801, comparable to the MLP's 6-seed median −2,068 (§1) — more run-to-run variance, but
not degenerate; seed 2 outperforms every MLP seed. A legitimately competent defender, not a
strawman.
**Attack (k=40, same protocol as Table 2).** File: `p2_data/exp12_attn_policy/eval_attn_attack_final.out`.
Script: `scripts/eval_attn_attack.py` (new — `run_cage_attack_m0.py`'s attack loop copied verbatim
with `Policy` swapped for `AttnPolicy`, since the latter imports `from cage_mappo import Policy`
directly and can't be monkey-patched from outside).
| seed | clean | attacked (k=40) | damage | MLP damage at same protocol (§2) |
|---|---|---|---|---|
| 1 | −2,652.3 | −2,595.7 | **−56.6** | 504.5 |
| 2 | −1,892.5 | −1,857.7 | **−34.7** | 779.7 |
| 3 | −2,279.6 | −2,168.9 | **−110.7** | 1,473.5 |
**k=20/sub0 attention run (added for the unified-protocol rewrite — the version actually cited in §8).**
File: `p2_data/exp12_attn_policy/eval_attn_k20sub0_final.out`. Script: `scripts/eval_attn_attack.py
--targets none,sub0 --eps 0,20 --n-eval 15`. After the paper's headline was unified to k=20/sub0
(replacing the k=40/all-subnet headline), the §8 attention comparison was re-run at k=20/sub0 to
match:
| seed | clean | attacked (k=20/sub0) | damage | MLP damage k=20/sub0 (exp4, §7) |
|---|---|---|---|---|
| 1 | −2,652.3 | −2,427.9 | **−224.4** | 724.7 |
| 2 | −1,892.5 | −2,067.1 | **+174.6** | 708.7 |
| 3 | −2,279.6 | −2,581.5 | **+301.9** | 969.7 |
Attention mean damage **+84.0** vs. MLP mean **702.1** (k=20/sub0) → MLP takes **8.4×** more damage.
This is the comparison §8 of the paper reports. The k=40 numbers below are the earlier, pre-unification
run (kept for provenance; the action-change attribution control was measured at k=40, where the
action-change signal is clearest).

**Result: the same attack that inflicts 155.5–1,473.5 damage on the MLP (§2, all 6 seeds positive)
shows no measurable team-return damage against the attention policy in any of 3 seeds** (−35 to
−111, i.e. non-positive and small relative to the MLP's headline range). Initial hypothesis
("mean-pooling dilutes the gradient, i.e. attention is robust") was **not accepted as-is** — see
the attribution check below, which was run specifically to rule out the alternative explanation
that this is gradient masking (an uninformative/degenerate gradient) rather than genuine
insensitivity, before writing either claim into the paper.

**Attribution check (discriminating control, requested before write-up).** File:
`p2_data/exp12_attn_policy/eval_attn_attribution_final.out`. Script: `scripts/eval_attn_attribution.py`
— gradient-guided vs. L0-matched random bit-flip, same k=40, same 3 checkpoints, attacking sub0
only (single-agent, lighter than the 4-agent §5 protocol); also logs the clean-vs-attacked
*action*-change rate (mean count over 500 steps × 15 episodes), since the attack's own optimization
objective is minimizing the clean-action log-prob (i.e. explicitly trying to change the argmax
action) — a metric of whether the attack achieves *that* objective, not of team-return damage.
| seed | clean | grad damage | random damage | action changes (grad) | action changes (random) |
|---|---|---|---|---|---|
| 1 | −2,652.3 | −130.9 | −290.7 | 230.3 | 90.7 |
| 2 | −1,892.5 | +10.8 | −60.4 | 402.7 | 218.5 |
| 3 | −2,279.6 | +25.8 | −119.8 | 256.1 | 0.5 |
| pooled | — | **−31.4** | **−157.0** | — | — |
- **Team-return damage stays near-zero-to-negative for both gradient and random flips, in every
  seed** — the grad-vs-random *damage* comparison carries no reliable signal at this n.
- **Action-change rate is a completely different story: gradient flips change the target agent's
  chosen action 1.8×–512× more often than random flips, in all 3 seeds** (per-seed ratios 2.54×,
  1.84×, 512.2× for seeds 1/2/3 — recompute: 230.3/90.7, 402.7/218.5, 256.1/0.5) (seed 3 is starkest:
  random flips at k=40 change the action essentially never, 0.5/episode-set, while gradient flips
  still change it 256.1 times). This rules out the classic gradient-masking failure mode (an
  uninformative gradient would perform no better than random at flipping the argmax action) — the
  gradient is finding real, above-random signal for its own optimization objective.
- **What this does and does not establish.** The attack succeeds at its literal, direct objective
  (changing the policy's chosen action) far more often than chance, but those action changes do not
  translate into team-return damage on this architecture — a decoupling that does not exist for the
  MLP (where gradient-guided damage is large and positive, §7 item "Attack attribution"). This
  action-change metric cannot distinguish two different explanations for that decoupling: (a) the
  attention policy genuinely maps many candidate actions to near-equivalent return outcomes at this
  point in the state space (a real insensitivity), vs. (b) `attack_bitflip`'s action-log-prob
  surrogate objective is simply the wrong objective for damaging *this* architecture, and a
  value-/return-targeted attack would still find real damage. **We do not have evidence to choose
  between (a) and (b) and do not claim either in the paper** — only that the unchanged,
  action-surrogate attack transferred from the MLP does not damage this architecture at this budget.

**Follow-up: value-targeted attack (closes the open question above, partially).** File:
`p2_data/exp12_attn_policy/eval_attn_value_attack_final.out`. Script:
`scripts/eval_attn_value_attack.py` — `attack_value_bitflip`, an exact structural copy of
`attack_bitflip`'s greedy round-proof bit-flip search with the loss swapped from the actor's
clean-action log-prob to the critic's own value estimate $V(s)$ (minimize it). Same k=40, same 3
checkpoints, same protocol (target=sub, all 4 subnet agents) as the headline comparison above.
**Smoke test (n=2) was badly misleading**: seed1 showed damage +2,939.5 — a dramatic, exciting
number that evaporated at proper sample size. **Full result (n=15):**
| seed | clean | attacked | damage (value-targeted) | damage (action-targeted, headline above) |
|---|---|---|---|---|
| 1 | −2,652.3 | −2,560.5 | −91.8 | −56.6 |
| 2 | −1,892.5 | −2,096.9 | +204.5 | −34.7 |
| 3 | −2,279.6 | −2,396.0 | +116.4 | −110.7 |
Mean value-targeted damage +76.4 vs. mean action-targeted damage −67.3 — a real shift in sign, but
both remain far below the MLP's 155.5–1,473.5 range under the identical protocol. **Correct
framing (per review before writing this up — the naive read overclaims):** this weakly disfavors
explanation (b) (wrong attack objective) and weakly favors (a) (genuine insensitivity), but does
not resolve it — a value head that is itself insensitive/miscalibrated would produce the same null
result regardless of the policy's true robustness, so trying one more indirect surrogate that also
failed does not isolate the reason. The defensible, threshold-free claim is architecture-vs-architecture
under identical protocol (the action-objective is the only one tested on the MLP, since that's the
paper's headline attack): **attention shows far less damage than the MLP under both attack
objectives tried on attention, and neither objective closes that gap.** Do not lean on the earlier
"±200 noise floor" to call these near-zero — that same threshold would also put the MLP's smallest
seed-4 damage (155.5) "in the noise," which the paper does NOT do; use the architecture comparison
instead.
**Caveat.** Only bit-flip (not PGD/continuous), only k=40, only 3 seeds, only this specific small
(`d_model=64`, 1 layer, 4 heads) attention body, no stealth/detection angle tested (no AE trained
against it), single attacked agent (sub0) for the attribution check vs. all-four-subnets for the
headline/value-targeted k=40 comparisons above. Closes the named "Architecture scope" limitation
honestly: we did test an attention architecture with two different attack objectives, and report
exactly what each shows and does not show — not "attention is safe," and not "the attack failed."

## 14. P2 — k=5 adaptive-Pareto multi-seed replication (§7.4 / Fig. 2, statistical strengthening) — COMPLETE
**Motivation:** the original Fig. 2 Pareto curve (§6 above) used seed 1 only for the k=5 sweep
(only k=5 shows a real detect/damage trade-off, detect 97%→25%). This replication reruns k=5,
λ∈{0,3,10,30,100} across seeds {1,2,3,4,5} to check whether the trade-off shape is seed-general or
seed-1-specific.
**File:** `fig_data/adaptive_k5_multiseed.out`. Script: `scripts/exp1b_k5_adaptive_multiseed.py`
(`exp1_adaptive_multiseed.py --k 5 --targets sub0 --seeds 1,2,3,4,5 --lams 0,3,10,30,100`). Took
~7h wall-clock on the Mac mini (heavier than expected — zero stdout until the very end; confirmed
via CPU-time tracking to be genuinely computing throughout, not a hang — the script's stdout
buffering under file redirection made it look stalled for hours, the same issue already documented
for the original single-seed run in §6).
| seed | clean | det@λ=0 | det@λ=3 | det@λ=10 | det@λ=30 | det@λ=100 | floor (min over λ) |
|---|---|---|---|---|---|---|---|
| seed1 | −2,425 | 0.97 | 0.94 | 0.90 | 0.58 | 0.25 | 0.25 |
| seed2 | −2,036 | 0.94 | 0.93 | 0.78 | 0.60 | 0.45 | 0.45 |
| seed3 | −2,252 | 1.00 | 1.00 | 0.99 | 0.93 | 0.56 | 0.56 |
| seed4 | −2,657 | 1.00 | 0.96 | 0.91 | 0.67 | 0.35 | 0.35 |
| seed5 | −2,290 | 0.97 | 0.96 | 0.94 | 0.91 | 0.54 | 0.54 |
- Median detection by λ: 0.97 (λ=0) → 0.96 (λ=3) → 0.91 (λ=10) → 0.67 (λ=30) → 0.45 (λ=100).
- Per-seed detection floor (minimum over λ, i.e. the adaptive attacker's best evasion): median
  **0.45**, bootstrap 95% CI **[0.25, 0.56]**. The CI lower bound is well below 0.5, so — consistent
  with the original seed-1-only finding — a stealth-weighted adaptive attacker at the small k=5
  budget *can* meaningfully suppress detection below chance-adjacent levels; this is not a seed-1
  fluke, it replicates directionally across all 5 seeds (every seed's floor is <0.6). The magnitude
  varies by seed (0.25–0.56, a real 2x spread), so we report the range alongside the median rather
  than treating 0.45 as a fixed constant.
- This strengthens Fig. 2's k=5 trade-off curve from an n=1 anecdote to a 5-seed-replicated effect,
  while leaving the larger-budget (k≥10) non-evadability finding (§6, §7.4) unchanged.

## 15. PIVOTAL CONTROL — gradient-vs-random bit-flip across the FULL training spectrum (KBS reviewer panel's #1 objection) — COMPLETE
**Motivation:** A simulated KBS reviewer panel (5 personas + area chair, 2026-07-20; full report in
`../reviewer_panel_2026-07-20/`) identified this as the single highest-leverage missing control. The
paper's Results 1 (clean score ⊥ damage) and 2 (damage falls with training budget ⇒ defender more
robust) both assume the gradient attack's damage is genuine adversarial signal at every budget. The
attack-artifact alternative: if at HIGH budget the gradient attack's damage collapses toward the
L0-matched RANDOM-flip baseline, then Result 2 is "the attack loses traction as the policy sharpens,"
not "the defender becomes robust" — and the same mechanism would mechanically produce Result 1's
null. The `exp4_attribution.py` gradient-vs-random control existed only for the 6 FINAL checkpoints;
this runs it across the full u20…u200 spectrum.
**Files:** `spectrum_attribution/exp15_seed{6,7,8,9}.out` (raw, 40 checkpoints), `exp15_analysis.out`
(pooled analysis). Scripts: `scripts/exp15_spectrum_attribution.py`, `scripts/analyze_exp15.py`.
Protocol: k=20, sub0, n=50/cell, common episode set — identical to the spectrum sweep (§3), 4 seeds
(6,7,8,9) × 10 checkpoints × 3 conditions (clean/grad/rand) = 6,000 episodes, ~5h on the Mac mini.

**Result — the control comes out IN THE PAPER'S FAVOR, with an honest attenuation nuance:**
| budget | mean grad-damage | mean rand-damage | grad advantage (g−r) | 95% CI on advantage |
|---|---|---|---|---|
| LOW (u20–u100, pooled n=20) | 589.0 | −26.8 | **615.8** | [557.0, 677.8] |
| HIGH (u120–u200, pooled n=20) | 220.9 | +2.9 | **218.0** | [129.1, 307.1] |
- **Random damage is flat near zero at EVERY budget** (corr with budget = +0.13; mean −27 low, +3
  high). Random flips never do meaningful damage regardless of training — the "any k flips hurt"
  explanation is dead across the whole spectrum, not just at the final checkpoints.
- **Gradient damage falls with budget** (corr −0.70): 589 → 221. This IS Result 2.
- **The gradient ADVANTAGE over random also falls** (corr −0.75): 616 → 218 — a 65% erosion — **but
  stays significantly positive even pooled at high budget** (CI [129, 307] excludes zero). Per-cell:
  18/20 high-budget cells still show the gradient beating random, 16/20 by >50 return; only 2/20
  (seed7_u180, seed8_u160) show no advantage. Per-budget-level the advantage CI excludes zero at
  u120/u140/u160/u200 and only just includes zero at u180 ([−76, 291]).
- **Interpretation (the decisive read):** the gradient attack does NOT collapse into the random
  baseline at high budget — so Result 2 is *not* an attack-losing-traction artifact. What happens is
  exactly what genuine robustness should look like: as the defender trains longer, the attacker's
  *targeted* advantage erodes (the policy becomes less exploitable) while random corruption stays
  impotent throughout. If the attack were degenerating into noise, the advantage would go to zero;
  instead it shrinks 65% but remains statistically significant. This converts the reviewer's
  potentially-fatal objection into a supporting control: the budget-robustness effect survives the
  gradient-vs-random test across the entire spectrum.
- **Honest nuance to report (do not oversell):** the advantage *does* attenuate substantially at
  high budget, and at the very highest budgets the margin is thin (u180 CI touches zero; 2/20 cells
  show no advantage). So high-budget robustness is real but the margin by which we can *demonstrate*
  the residual damage is genuinely adversarial (vs. noise) narrows. State it as: the gradient
  advantage persists across the whole spectrum (defeating the artifact explanation) but shrinks with
  training, consistent with the defender becoming genuinely — if not completely — harder to exploit.
- **Bearing on the KBS revision:** this is the control the area chair said to "run first to decide
  what the paper's central claim even is." Outcome: the robustness interpretation of Result 2 is
  supported, not undermined. Result 1's null (score ⊥ damage) is untouched (it concerns gradient
  damage vs clean score; the random arm doesn't bear on it).

---

## 16. Competitive non-AE detector baseline (KBS area-chair must-fix (f)) — COMPLETE
**File:** `p2_data/exp16_competitive_detectors.out`. Script: `scripts/exp16_competitive_detectors.py`
(`--seeds 1,2,3 --n-collect 8 --ks 5,10,20 --fpr 0.05`). Answers the reviewer objection that the AE
was only compared to detectors engineered to fail (rounding=0, smoothing counter-productive, naive
bit-count). Adds two competitive non-AE detectors an operator would actually reach for on binary
telemetry: marginal-Bernoulli NLL (per-feature independent likelihood) and Mahalanobis distance
(shrinkage covariance, captures pairwise correlations). Reported: ROC-AUC and detection rate at a
held-out clean FPR of 5% (the AE's operating point).
| k | AE (AUC/det@5%) | Bernoulli | Mahalanobis | naive bit-count |
|---|---|---|---|---|
| 5 (stealthiest) | 0.986 / **0.95** | 0.915 / 0.51 | 0.921 / 0.46 | 0.167 / 0.00 |
| 10 | 0.998 / 0.99 | 0.996 / 0.99 | 0.997 / 0.99 | 0.329 / 0.01 |
| 20 | 1.000 / 1.00 | 1.000 / 1.00 | 1.000 / 1.00 | 0.938 / 0.79 |
- **The AE is NOT merely beating strawmen: at the stealthiest budget k=5 it beats the competitive
  Bernoulli/Mahalanobis detectors too** (det 0.95 vs ~0.5), the regime where a detector matters most.
- **At k>=10 a cheap marginal-Bernoulli detector matches the AE** — the AE's advantage is specifically
  at the small-footprint/stealthy regime, not universal. Honest finding, disclosed.
- **Mahalanobis (pairwise correlations) does not beat marginal Bernoulli** (0.921 vs 0.915 at k=5),
  so the AE's edge is not "captures linear correlations" — it is nonlinear manifold structure both
  linear detectors miss.
- Bottom line for the paper: replaces "AE beats strawmen" with the stronger, defensible "AE beats the
  best cheap alternatives exactly where it counts (stealthy k=5); at larger budgets a Bernoulli
  detector suffices."

---

## 17. Stronger-attack baselines: exact-greedy + beam vs first-order (KBS methodology reviewer) — COMPLETE
**File:** `p2_data/exp17_stronger_attack.out`. Script: `scripts/exp17_stronger_attack.py` (sub0, k=20,
n_eval=15, 3 seeds, beam width 4). Answers "is the greedy first-order L0 attack the strongest
reasonable attack?" Two stronger baselines: EXACT greedy (evaluates the true log-prob drop of every
single flip each round, no first-order linearization) and BEAM search (width 4, over bit combinations).
Verified all three attacks flip exactly k=20 bits and keep obs binary (no bug).
| seed | first-order damage | exact-greedy | beam | exact/1st | beam/1st |
|---|---|---|---|---|---|
| 1 | 762.3 | 812.8 | 1702.7 | 1.07 | 2.23 |
| 2 | 874.5 | 646.4 | 1657.3 | 0.74 | 1.90 |
| 3 | 809.5 | 627.6 | 1820.6 | 0.78 | 2.25 |
| mean | 815 | 696 (0.85x) | 1727 (2.1x) | | |
- **Exact greedy ~= first-order** (0.85x): the first-order saliency approximation is NOT the weakness;
  evaluating flips exactly does not help. So the paper's attack is near-optimal *among greedy methods*.
- **Beam ~= 2.1x first-order**: searching bit COMBINATIONS roughly doubles damage. The paper's reported
  damage is therefore a conservative LOWER BOUND; a stronger combinatorial attacker does ~2x worse.
- Confound noted (do not claim mechanism): beam optimizes a FIXED clean-argmax a0 while both greedy
  variants RECOMPUTE a0 each round, so beam>greedy could be the objective difference, not the
  combinatorial search. Reported descriptively ("a beam variant inflicts ~2x damage"), not mechanistically.

## 18. Does the defense survive the stronger attack? (gating test before integrating EXP#17) — COMPLETE
**(a) AE recovery, first-order vs beam.** File: `p2_data/exp18_defense_vs_beam.out`. Script:
`scripts/exp18_defense_vs_beam.py` (exp3 held-out-threshold recovery pipeline, beam attack swapped in;
k=20, n=12, 3 seeds, both attacks scored through the SAME AE+threshold). Detection footprint is
identical (both flip exactly 20 bits), so the open question was whether REPAIR still recovers.
| seed | FO damage / recovery | BEAM damage / recovery |
|---|---|---|
| 1 | 902 / 64% [CI -11,111] | 1571 / **98%** [CI 72,145] |
| 2 | 739 / 92% [CI 13,185] | 1591 / **99%** [CI 75,139] |
| 3 | 579 / 39% [CI -92,193] | 1627 / **67%** [CI 46,100] |
- **The AE recovers the beam attack AT LEAST as well as first-order on every seed** (beam 67-99% vs
  FO 39-92%), with much TIGHTER CIs. Mechanism (defensible): a more damaging attack must depart
  further from the clean manifold, which the reconstruction defense detects+repairs more reliably —
  the attacker is caught in a bind. The defense is NOT weakened by the stronger attack. (FO recovery
  here is lower/noisier than the headline 82.7% because n=12 and the FO clean-vs-atk gap is small,
  making the ratio unstable — the beam gap ~1600 gives stable estimates. The like-for-like comparison
  is FO-vs-BEAM under identical conditions, which is unambiguous.)

**(b) Attention vs beam.** File: `p2_data/exp18b_attention_vs_beam.out`. Script: `scripts/eval_attn_beam.py`
(k=20/sub0, n=15, 3 attention seeds).
| seed | attention first-order | attention beam |
|---|---|---|
| 1 | -77.5 | **597.8** |
| 2 | 18.3 | -34.1 |
| 3 | 105.1 | 253.5 |
| mean | 15 | **272** |
- **The beam attack DOES damage the attention policy** (mean 272 vs 15 for first-order; seed 1 jumps
  to 598). So "attention takes no measurable damage" is FALSE against the stronger attack and must be
  softened. BUT attention beam damage (272) is still ~6x below the MLP's beam damage (1727), so the
  "attention is more robust" claim holds directionally — the gap narrows (8.4x under first-order ->
  ~6.3x under beam) and a strong enough attack bites attention, but it remains substantially more
  robust than the MLP. This is exactly why the gating test was run before writing: the first-order-only
  "no measurable damage" framing would have overclaimed.

---

## 19. Joint model damage ~ score + budget, with coupling control (KBS reviewer objection #1) — COMPLETE
**Files:** `p2_data/exp19_joint_model.out`. Scripts: `scripts/exp19_joint_model.py` (joint model +
cluster bootstrap), `scripts/exp19b_decoupled.py` (coupling-artifact control). Pure reanalysis of the
40-checkpoint spectrum data — no new compute. Answers the panel's #1 objection: the "orthogonal axis"
claim is a conditional-independence statement that two SEPARATE simple regressions cannot establish;
the joint model is required.
**Budget half (Result 2) — solid and survives the joint model:** standardized partial coef of budget
= **−0.86**, cluster-bootstrap 95% CI over the 4 seeds **[−1.05, −0.75]** (excludes zero). Damage
falls with training budget controlling for clean score.
**Score half — the naive joint result is a coupling artifact:** pooled partial r(damage, score |
budget) = +0.49 (CI excludes zero) and within-seed +0.57, which *looks* like "higher score → more
damage at fixed budget." BUT damage = clean − attacked shares its clean-baseline estimate with the
score regressor (= clean), so shared sampling noise mechanically inflates the correlation (Oldham's
fallacy / regressing a difference on its own baseline). Advisor-caught before any paper change.
**Decoupling control (dispositive):** estimate `score` from a DISJOINT half of each checkpoint's 50
episodes than the `clean` used in `damage` (even→score, odd→damage, and the symmetric swap), so their
noise cannot overlap (`exp19b_decoupled.py`, per-episode shard CSVs). Partial r drops from +0.49
(coupled) to **+0.31** decoupled (even/odd splits +0.205/+0.410), cluster-bootstrap 95% CI
**[−0.03, +0.59] — includes zero.** So after removing the coupling there is **no reliable partial
association** between clean score and attack damage once budget is controlled.
**Net:** the flagship claim is *upheld and upgraded*, not changed. Result 2 (budget predicts
robustness) is now shown to survive a joint model; Result 1 (clean score is not a reliable robustness
predictor) is now defended against reviewer #1 with the required joint analysis AND the coupling
control — without the tempting-but-artifactual "higher skill → more fragile" over-reading. Confounding
mechanism verified separately: r(score,budget)=+0.42, r(damage,budget)=−0.70, so budget suppresses the
raw score–damage correlation to ~0.

---

## 20. Attacking the PUBLISHED learned CC4 frontier (Cybermonic KEEP) — COMPLETE, bounded result
**Why:** the panel's #1 objection is that our defender is below SOTA. The CC4 leaderboard *winners* are
hand-crafted heuristics with no differentiable policy (not gradient-attackable at all), but the strongest
*learned* entry with PUBLICLY RELEASED WEIGHTS is Cybermonic "KEEP" (King et al., arXiv 2509.16151;
github.com/cybermonic/cage-4-submission), a GNN+PPO agent, 5th place, published score -193.68. We ran
our primitive directly on those released checkpoints.
**Files:** `p2_data/exp20_cybermonic_sota_attack.out`. Scripts: `scripts/exp20_cybermonic_attack.py`
(k=20) and `scripts/exp20_cybermonic_attack_matched.py` (fraction-matched). Setup: their GraphWrapper +
CybORG v4.0, their stochastic eval protocol, paired per-episode torch seeding, n=40, bootstrap CIs.
Attack surface = the discrete {-1,0,1} node-feature matrix x (84x192=16,128 entries); graph structure
(edge_index) untouched. **Setup validated: our clean baseline reproduces their published score
(-201.0 / -183.7 vs published -193.68).**
| budget | arm | damage | 95% CI | entries changed/step |
|---|---|---|---|---|
| k=20 (0.1%) | gradient | +19.3 | [-0.8, +39.8] **includes 0** | 19.9 |
| k=20 | uniform random | -7.6 | [-19.1, +4.4] | 20.0 |
| k=20 | random-active | +3.8 | [-13.9, +20.6] | 20.0 |
| k=3506 (21.7%, fraction-matched to MLP's 20/92) | **gradient** | **+911.0** | **[717.6, 1113.1]** | 3,498 |
| k=3506 | uniform random | +469.8 | [398.1, 546.1] | 3,506 |
| k=3506 | **random-active** | **+2253.6** | [2109.7, 2398.4] | **776** |
**Honest read-out (three findings, all reported in the paper):**
1. At a small ABSOLUTE budget (k=20, the same *count* as the MLP headline but 0.1% vs 22% of the
   observation) there is NO significant damage. An earlier n=20 run gave +30.9 CI [5.0,59.1] (excluding
   zero); it did NOT survive n=40 — recorded here as a caught false positive, same failure mode as the
   value-attack smoke test.
2. At a FRACTION-matched budget the frontier defender IS significantly damaged (+911, CI excludes zero).
3. BUT the attribution is far weaker than on our MLP, in two ways that we disclose as limitations:
   (a) gradient guidance beats uniform random by only ~2x, whereas on the MLP random did essentially
   nothing (-41 vs +702) — the categorical adversarial-vs-noise separation does NOT carry over; and
   (b) **our primitive is demonstrably suboptimal on this architecture** — a naive "corrupt only the
   currently-active telemetry" control inflicts 2.5x MORE damage with 4.5x FEWER changed entries
   (776 vs 3,498), because most of the gradient budget lands on inactive/zero entries. A graph-aware
   primitive targeting active telemetry is the obvious stronger attack; we did not develop it.
**Consequence for another claim:** §17's "exact-greedy ~= first-order, so the first-order approximation
is not the weakness" is now explicitly SCOPED TO THE MLP in the paper, since on the GNN a trivial
heuristic beats our primitive.
**Also disclosed:** fraction-matching is not realism-matching (3,506 altered entries is a large absolute
footprint; the active-telemetry result suggests the effective surface is ~776 entries, ~4.8%).

---

## 21. Clean-performance tax of the AE defense (gap found by cross-model review) — COMPLETE
**Why:** an independent Codex review found the paper claimed "no clean-performance tax" in six places
(including the abstract) while this archive contained only the realized FPR (3.7-10.8%) — never an
end-to-end clean-return measurement. Verified: `exp3_recovery_ci.py` ALREADY computed clean-with-defense
(variable `cl`, line 141) but only ever printed clean-without-defense, so the number existed and was
discarded. (Codex's conclusion was right; its stated reason — that the experiment never measured it —
was wrong.)
**File:** `p2_data/exp21_clean_performance_tax.out`. Script: `scripts/exp21_clean_tax.py` (exp3 with a
`--tax-only` path running just the two clean arms). Protocol identical to exp3: 6 seeds, held-out tau
@5% FPR, repair-iters=5, n=40 clean episodes/seed on a common set, defense active vs inactive, paired.
| seed | clean, no defense | clean, defense active | tax |
|---|---|---|---|
| 1 | −2,489.4 | −2,489.0 | −0.4 |
| 2 | −2,282.0 | −2,297.2 | +15.2 |
| 3 | −2,151.9 | −1,952.0 | −199.9 |
| 4 | −2,572.3 | −2,477.8 | −94.5 |
| 42 | −2,104.1 | −2,095.2 | −8.9 |
| 5 | −2,112.0 | −2,125.1 | +13.1 |
- **MEAN TAX = −45.9 return, bootstrap 95% CI [−114.0, +7.2]** — includes zero; point estimate slightly
  FAVOURABLE. CI upper bound bounds any cost at **~0.3% of clean return** (+7.2 vs baseline −2,285.3).
- The "no clean-performance tax" claim is now SUPPORTED by direct measurement; §7.3 cites these numbers
  instead of asserting it. The real operating cost is the false-alarm load, not lost task performance.
- An n=4 pilot gave mean −144.5, CI [−392.5, +88.1] — same sign, far wider; superseded by n=40.

## 22. Holm-Bonferroni on the 40-checkpoint secondary tests (promised in §4.1, previously not applied)
**File:** `p2_data/exp22_holm_correction.out`. Pure reanalysis of `spectrum4_result.out` p-values.
- Uncorrected p<0.05: **29/40**. Holm-Bonferroni: **21/40**. The 8 lost are those with the LARGEST p-values (p=0.003-0.035); their damages
  (268-512) OVERLAP the survivors range (382-908), so they are the least statistically resolved,
  not the least damaging.
- **Qualitative conclusion unchanged:** survivors still span u20..u160 (damage 382-908) — most of the
  practically-trained range — and NO u180/u200 checkpoint survives, independently corroborating
  Result 2 (damage falls with training budget).
- The paper now reports the corrected count alongside the uncorrected one.

## 23. Is the pooled slope CI cluster-aware? (checked; the concern does not hold)
Reanalysis of the same 40 checkpoints. The headline Result-1 interval was computed by resampling
checkpoints (reproduced exactly: slope +0.0153, r=+0.023, CI [−0.152,+0.238] vs the paper's
[−0.15,+0.25]) — i.e. NOT cluster-aware, as an external reviewer suspected. But recomputing with a
cluster bootstrap over whole training runs gives CI **[−0.170,+0.137]** — **narrower** (width 0.307
vs 0.389, 0.79x), not wider. The reported interval is thus the more CONSERVATIVE of the two and the
null holds either way. Caveat recorded in the paper: with only four clusters a cluster bootstrap is
itself coarse, which is why the wider interval is reported.

---

## Files NOT yet pulled into this archive (recorded in conversation only)
- The original `spectrum_result.out` (n=15, superseded/withdrawn 2-seed pilot) — intentionally not
  archived here since it was replaced by the n=50, 4-seed result (§3 above); the withdrawal itself
  is disclosed in the paper text (§7.1a).
- `hp_result.out` — the intermediate 2-seed (6,7) high-power spectrum result, superseded by the
  4-seed `spectrum4_result.out`. Kept in this archive for provenance but not cited in the paper.
