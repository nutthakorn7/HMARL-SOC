#!/usr/bin/env python3
"""EXP#17 -- STRONGER ATTACK BASELINES (KBS methodology-reviewer concern: is the greedy first-order
L0 attack the strongest reasonable attack, or is it leaving damage on the table?).

The paper's attack (cage_attack.attack_bitflip) is FIRST-ORDER greedy: it ranks bits by the
first-order saliency s_j = grad(logprob) * (1-2o) and flips the top-k in R rounds. First-order
saliency LINEARIZES the effect of a full 0->1/1->0 bit flip, which is exactly where a first-order
estimate is least reliable. Two stronger, standard L0 baselines that UPPER-BOUND the greedy attack:

  - EXACT greedy: at each of k rounds, evaluate the TRUE log-prob drop of every admissible single
    flip exactly (one batched forward pass over all d candidates), commit the best. No linearization.
  - BEAM search (width B): keep B partial flip-sets; each round expand every beam by one exact
    single flip, keep the B best full flip-sets. Finds bit COMBINATIONS greedy cannot.

We compare team-return DAMAGE at the paper's headline budget (k=20, sub0) across the three attacks.
If exact/beam ~= first-order, the greedy attack is near-optimal and the robustness/defense claims
rest on a strong attack. If they inflict materially more damage, the paper's damage numbers are a
lower bound and must say so.
"""
import argparse, os
import numpy as np, torch
from cage_mappo import Policy, make_env, masks_for, SUBNETS, HQ, ALL, SUB_OBS, SUB_ACT, HQ_OBS, HQ_ACT
from cage_eval import act_of
from cage_attack import attack_bitflip

EP_STEPS = 500
NEG = -1e8

def _logprob_of(policy, X, mask, a0, device):
    """Batched: for each row of X (C,d), return log-softmax[a0] under policy (masked)."""
    with torch.no_grad():
        Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
        m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0).expand(Xt.shape[0], -1)
        logits, _ = policy.forward(Xt, m)
        return torch.log_softmax(logits, dim=-1)[:, a0].cpu().numpy()

def attack_exact_greedy(policy, obs, mask, k, device):
    """Exact greedy L0: each round, flip the single admissible bit whose flip most reduces the
    log-prob of the CURRENT argmax action, evaluated exactly (batched over all d candidates)."""
    obs = np.asarray(obs, np.float32).copy(); d = len(obs); flipped = set()
    for _ in range(int(k)):
        with torch.no_grad():
            x = torch.as_tensor(obs, device=device).unsqueeze(0)
            m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
            a0 = int(policy.forward(x, m)[0].argmax())
        cand_idx = [j for j in range(d) if j not in flipped]
        C = np.repeat(obs[None, :], len(cand_idx), axis=0)
        for r, j in enumerate(cand_idx):
            C[r, j] = 1.0 - C[r, j]
        lp = _logprob_of(policy, C, mask, a0, device)   # want to MINIMIZE
        best = cand_idx[int(np.argmin(lp))]
        obs[best] = 1.0 - obs[best]; flipped.add(best)
    return obs

def attack_beam(policy, obs, mask, k, device, beam=4):
    """Beam-search L0 (width `beam`): maintain `beam` best flip-sets; each round expand each by one
    exact single flip and keep the `beam` best by log-prob of the fixed clean argmax action a0."""
    obs0 = np.asarray(obs, np.float32).copy(); d = len(obs0)
    with torch.no_grad():
        x = torch.as_tensor(obs0, device=device).unsqueeze(0)
        m = torch.as_tensor(np.asarray(mask, np.float32), device=device).unsqueeze(0)
        a0 = int(policy.forward(x, m)[0].argmax())
    beams = [(frozenset(), obs0.copy(), 0.0)]  # (flipset, obs, score placeholder)
    for _ in range(int(k)):
        cands = {}
        for fs, o, _s in beams:
            idxs = [j for j in range(d) if j not in fs]
            C = np.repeat(o[None, :], len(idxs), axis=0)
            for r, j in enumerate(idxs):
                C[r, j] = 1.0 - C[r, j]
            lp = _logprob_of(policy, C, mask, a0, device)
            for r, j in enumerate(idxs):
                nf = fs | {j}
                if nf not in cands or lp[r] < cands[nf][2]:
                    oc = o.copy(); oc[j] = 1.0 - oc[j]
                    cands[nf] = (nf, oc, float(lp[r]))
        beams = sorted(cands.values(), key=lambda t: t[2])[:beam]
    return beams[0][1]

def _done(term, trunc):
    d = False
    for x in (term, trunc):
        if isinstance(x, dict):
            d = d or bool(x.get("__all__", False)) or all(x.get(a, False) for a in ALL)
    return d

def run_ep(env, sub, hq, device, ep_seed, k, mode, beam):
    torch.manual_seed(ep_seed); obs, _ = env.reset(seed=ep_seed); tot = 0.0
    for t in range(EP_STEPS):
        masks = masks_for(env, ALL); acts = {}
        for a in ALL:
            pol = hq if a == HQ else sub
            o = obs[a].astype(np.float32)
            if k > 0 and a == SUBNETS[0]:
                if mode == "firstorder":
                    o = attack_bitflip(pol, o, masks[a], k, iters=3, device=device)
                elif mode == "exact":
                    o = attack_exact_greedy(pol, o, masks[a], k, device)
                elif mode == "beam":
                    o = attack_beam(pol, o, masks[a], k, device, beam=beam)
            acts[a] = act_of(pol, o, masks[a], device, True)
        obs, r, term, trunc, info = env.step(acts)
        tot += float(r[SUBNETS[0]]) if isinstance(r, dict) else float(r)
        if _done(term, trunc):
            break
    return tot

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="checkpoints/cage_matrix2")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-eval", type=int, default=15)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--base", type=int, default=100000)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "3"))); device = torch.device("cpu")
    env = make_env(EP_STEPS, args.base)
    print("=== EXP#17 STRONGER ATTACK (sub0, k=%d, n_eval=%d, beam=%d) ===" % (args.k, args.n_eval, args.beam), flush=True)
    print("%-6s %9s %9s %9s %9s | %9s %9s" % ("seed", "clean", "d_1st", "d_exact", "d_beam", "exact/1st", "beam/1st"), flush=True)
    for seed in args.seeds.split(","):
        ck = torch.load(os.path.join(args.ckpt_dir, "cage_none_seed%s.pt" % seed), map_location=device)
        sub = Policy(SUB_OBS, SUB_ACT); sub.load_state_dict(ck["sub"]); sub.eval()
        hq = Policy(HQ_OBS, HQ_ACT); hq.load_state_dict(ck["hq"]); hq.eval()
        clean = np.mean([run_ep(env, sub, hq, device, args.base+i, 0, "none", args.beam) for i in range(args.n_eval)])
        d1 = clean - np.mean([run_ep(env, sub, hq, device, args.base+i, args.k, "firstorder", args.beam) for i in range(args.n_eval)])
        de = clean - np.mean([run_ep(env, sub, hq, device, args.base+i, args.k, "exact", args.beam) for i in range(args.n_eval)])
        db = clean - np.mean([run_ep(env, sub, hq, device, args.base+i, args.k, "beam", args.beam) for i in range(args.n_eval)])
        print("%-6s %9.1f %9.1f %9.1f %9.1f | %9.2f %9.2f" % (
            seed, clean, d1, de, db, de/d1 if d1 else float('nan'), db/d1 if d1 else float('nan')), flush=True)

if __name__ == "__main__":
    main()
