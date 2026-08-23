#!/usr/bin/env python3
"""Trains AttnPolicy (self-attention body, attn_policy.py) using cage_mappo.py's EXACT training
loop -- same PPO update, same env, same hyperparameters, same comm_mode=none baseline path -- by
monkey-patching cage_mappo.Policy before calling cage_mappo.main(). Architecture is the ONLY
variable that changes relative to the matrix2 MLP checkpoints. Always run with --comm-mode none
(the matrix2 headline arm) since AttnPolicy's token layout assumes d_m=0 (no comm features
concatenated); passing --comm-mode anything else will silently mis-tokenize the input.

Saved checkpoints go through cage_mappo.train()'s normal torch.save({"sub":..., "hq":...}, path)
path unchanged -- state_dict KEYS differ from the MLP (field_proj.* / attn.* / norm*.* vs
body.*/actor.*/critic.*), so loading these checkpoints later requires attn_policy.AttnPolicy,
not cage_mappo.Policy. A separate eval/attack script handles that (uses the same load-swap idiom).

Usage matches cage_mappo.py exactly, e.g.:
  python3 train_attn.py --comm-mode none --updates 80 --rollout 2000 --seed 1 \
      --save-dir checkpoints/cage_attn --save-every 0
"""
import cage_mappo
from attn_policy import AttnPolicy

cage_mappo.Policy = AttnPolicy

if __name__ == "__main__":
    cage_mappo.main()
