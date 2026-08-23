#!/usr/bin/env python3
"""AttnPolicy -- a self-attention actor-critic body, as a drop-in replacement for cage_mappo.Policy
(P2, closes the "Architecture scope" limitation in the paper's Section 8, which currently reads
"we attack MLP-based MAPPO... we do not test [graph/attention/belief-state architectures]").

Token layout is derived from CybORG's BlueFlatWrapper._get_init_obs_spaces /
observation_change (cyborg_cage4/CybORG/Agents/Wrappers/BlueFlatWrapper.py), which
BlueEnterpriseWrapper (used by cage_mappo.make_env) inherits unmodified:

  SHORT (subnet agent, input_dim=92): mission(1) + [subnet(9) + blocked(9) + comms(9) +
    malicious_processes(16) + network_connections(16)] (one subnet-block) + messages(32)
    = 1 + 59 + 32 = 92.  (NUM_SUBNETS=9, MAX_HOSTS=MAX_USER_HOSTS(10)+MAX_SERVER_HOSTS(6)=16,
    NUM_MESSAGES(4) x MESSAGE_LENGTH(8)=32 -- all read directly from
    EnterpriseScenarioGenerator / BlueFixedActionWrapper constants.)

  LONG (HQ agent, input_dim=210): mission(1) + 3x[subnet(9)+blocked(9)+comms(9)+malicious(16)+
    connections(16)] (NUM_HQ_SUBNETS=3 repeated subnet-blocks) + messages(32) = 1+177+32=210.

Both totals were verified to match SUB_OBS=92 / HQ_OBS=210 exactly before writing this file.

Each of the 5 recurring field types (subnet, blocked, comms, malicious, connections) gets ONE
shared nn.Linear projection into d_model, reused across however many subnet-blocks the agent has
(1 for a subnet agent, 3 for HQ) -- HQ is architecturally "attending over 3 subnet-summaries with
the same feature encoder". mission and messages get their own one-off projections. A learned
per-token positional embedding lets attention distinguish which of the (possibly repeated) blocks
a token came from. One self-attention layer + a small feed-forward block, mean-pooled, then the
SAME actor/critic linear heads as cage_mappo.Policy.

Keeps forward(x, mask) -> (logits, value) and the act()/evaluate() methods byte-identical in
signature to cage_mappo.Policy, so cage_attack.py, cage_eval.py, and every exp*.py script that
treats `policy` as a black box work completely unmodified.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

NEG = -1e8
NUM_SUBNETS = 9
MAX_HOSTS = 16       # MAX_USER_HOSTS(10) + MAX_SERVER_HOSTS(6)
MSG_DIM = 32          # NUM_MESSAGES(4) * MESSAGE_LENGTH(8)

# (field_name, width) for ONE subnet-block, in the exact order BlueFlatWrapper emits them.
_SUBNET_BLOCK = [("subnet", NUM_SUBNETS), ("blocked", NUM_SUBNETS), ("comms", NUM_SUBNETS),
                  ("malicious", MAX_HOSTS), ("connections", MAX_HOSTS)]
_SUBNET_BLOCK_WIDTH = sum(w for _, w in _SUBNET_BLOCK)  # 59


def _layout(input_dim):
    """Returns (n_subnet_blocks, ordered list of (field_name, start, width) tokens)."""
    if input_dim == 92:
        n_blocks = 1
    elif input_dim == 210:
        n_blocks = 3
    else:
        raise ValueError("AttnPolicy only knows the CAGE-4 short(92)/long(210) layouts, got %d" % input_dim)
    tokens = [("mission", 0, 1)]
    pos = 1
    for b in range(n_blocks):
        for name, w in _SUBNET_BLOCK:
            tokens.append((name, pos, w))
            pos += w
    tokens.append(("messages", pos, MSG_DIM))
    pos += MSG_DIM
    assert pos == input_dim, "token layout %d != input_dim %d" % (pos, input_dim)
    return n_blocks, tokens


class AttnPolicy(nn.Module):
    """Self-attention actor-critic over CAGE-4's structured binary observation. Same external
    interface as cage_mappo.Policy: forward(x, mask) -> (logits, value); act(); evaluate()."""

    def __init__(self, input_dim, act_dim, d_model=64, n_heads=4, ff_mult=2):
        super().__init__()
        self.input_dim = input_dim
        _, self.tokens = _layout(input_dim)
        self.n_tokens = len(self.tokens)
        field_names = sorted(set(name for name, _, _ in self.tokens))
        widths = {name: w for name, _, w in self.tokens}
        self.field_proj = nn.ModuleDict({name: nn.Linear(widths[name], d_model) for name in field_names})
        self.pos_emb = nn.Parameter(torch.zeros(self.n_tokens, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_model * ff_mult), nn.ReLU(), nn.Linear(d_model * ff_mult, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.actor = nn.Linear(d_model, act_dim)
        self.critic = nn.Linear(d_model, 1)
        for m in (self.actor, self.critic, self.ff[0], self.ff[2]):
            nn.init.orthogonal_(m.weight, 1.0)
            nn.init.zeros_(m.bias)
        for lin in self.field_proj.values():
            nn.init.orthogonal_(lin.weight, 1.0)
            nn.init.zeros_(lin.bias)

    def _tokenize(self, x):
        # x: (B, input_dim) -> (B, n_tokens, d_model)
        toks = [self.field_proj[name](x[:, start:start + w]) for name, start, w in self.tokens]
        return torch.stack(toks, dim=1)

    def forward(self, x, mask):
        h = self._tokenize(x) + self.pos_emb.unsqueeze(0)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ff(h))
        pooled = h.mean(dim=1)
        logits = self.actor(pooled).masked_fill(mask == 0, NEG)
        return logits, self.critic(pooled).squeeze(-1)

    @torch.no_grad()
    def act(self, x_np, mask_np, device):
        x = torch.as_tensor(x_np, dtype=torch.float32, device=device).unsqueeze(0)
        mask = torch.as_tensor(mask_np, dtype=torch.float32, device=device).unsqueeze(0)
        logits, value = self.forward(x, mask)
        dist = Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(value.item())

    def evaluate(self, x, act, mask):
        logits, value = self.forward(x, mask)
        dist = Categorical(logits=logits)
        return dist.log_prob(act), dist.entropy(), value
