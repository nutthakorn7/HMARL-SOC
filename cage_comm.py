#!/usr/bin/env python3
"""
LHC communication module for CAGE-4 (M2). Masked multi-head attention over the 5-node
command graph {HQ, subnet0..3}. Homogeneous subnets SHARE the subnet encoder; HQ has its own.

Unlike the SOCEnv version (off-policy, needed attach/detach routing), CC4 uses on-policy MAPPO
so the message is simply part of the policy forward and PPO backprops through it end-to-end.
The module returns one message vector per node; each agent's policy conditions on its own message.

comm_mode in {attn, no_hier, vertical_only, lateral_only, meanpool, none}.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N = 5                      # hq + 4 subnets
HQ_I = 0
SUB_I = [1, 2, 3, 4]
_SELF, _VERT, _LAT = 0, 1, 2


def _build_adj(comm_mode):
    A = torch.eye(N)
    et = torch.zeros(N, N, dtype=torch.long)   # default self/none
    for w in SUB_I:                            # vertical HQ<->subnets
        A[HQ_I, w] = 1; A[w, HQ_I] = 1
        et[HQ_I, w] = _VERT; et[w, HQ_I] = _VERT
    for a in SUB_I:                            # lateral subnet<->subnet (all pairs)
        for b in SUB_I:
            if a != b:
                A[a, b] = 1; et[a, b] = _LAT
    if comm_mode == "no_hier":
        A = torch.ones(N, N)
    elif comm_mode == "vertical_only":
        keep = torch.eye(N)
        for w in SUB_I:
            keep[HQ_I, w] = 1; keep[w, HQ_I] = 1
        A = keep
    elif comm_mode == "lateral_only":
        keep = torch.eye(N)
        for a in SUB_I:
            for b in SUB_I:
                if a != b:
                    keep[a, b] = 1
        A = keep
    return A, et


class CC4Comm(nn.Module):
    def __init__(self, d_m=16, H=128, heads=4, comm_mode="attn",
                 hq_obs=210, sub_obs=92):
        super().__init__()
        assert H % heads == 0
        self.d_m, self.H, self.heads, self.hd = d_m, H, heads, H // heads
        self.comm_mode = comm_mode
        self.enc_hq = nn.Linear(hq_obs, H)
        self.enc_sub = nn.Linear(sub_obs, H)     # shared across the 4 subnets
        self.ln = nn.LayerNorm(H)
        self.node_id = nn.Parameter(torch.zeros(N, H)); nn.init.normal_(self.node_id, std=0.02)
        self.Wq = nn.Linear(H, H, bias=False)
        self.Wk = nn.Linear(H, H, bias=False)
        self.Wv = nn.Linear(H, H, bias=False)
        self.Wo = nn.Linear(H, H, bias=False)
        self.edge_bias = nn.Parameter(torch.zeros(heads, 3))   # self/vertical/lateral
        self.W_msg = nn.Linear(H, d_m)
        A, et = _build_adj(comm_mode)
        self.register_buffer("A", A)
        self.register_buffer("et", et)

    def encode(self, obs_hq, obs_sub):
        # obs_hq: (B, hq_obs); obs_sub: (B, 4, sub_obs) -> nodes x: (B, N, H)
        h_hq = self.enc_hq(obs_hq).unsqueeze(1)          # (B,1,H)
        B, S, _ = obs_sub.shape
        h_sub = self.enc_sub(obs_sub.reshape(B * S, -1)).reshape(B, S, self.H)
        x = torch.cat([h_hq, h_sub], dim=1)              # (B,N,H)
        return self.ln(x) + self.node_id.unsqueeze(0)

    def forward(self, obs_hq, obs_sub):
        """Returns messages (B, N, d_m). Row 0 = HQ, rows 1..4 = subnets (in order)."""
        x = self.encode(obs_hq, obs_sub)                 # (B,N,H)
        B = x.shape[0]
        if self.comm_mode == "meanpool":
            # each node = mean of its adjacency neighbors (incl self), no attention
            A = self.A.unsqueeze(0)                       # (1,N,N)
            deg = A.sum(-1, keepdim=True).clamp(min=1)
            agg = torch.bmm(A.expand(B, N, N), x) / deg   # (B,N,H)
            return torch.tanh(self.W_msg(agg))
        # masked multi-head attention
        q = self.Wq(x).view(B, N, self.heads, self.hd).transpose(1, 2)   # (B,heads,N,hd)
        k = self.Wk(x).view(B, N, self.heads, self.hd).transpose(1, 2)
        v = self.Wv(x).view(B, N, self.heads, self.hd).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.hd ** 0.5)  # (B,heads,N,N)
        bias = self.edge_bias[:, self.et]                # (heads,N,N)
        scores = scores + bias.unsqueeze(0)
        mask = (self.A == 0).unsqueeze(0).unsqueeze(0)   # (1,1,N,N) True where forbidden
        scores = scores.masked_fill(mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, self.H)  # (B,N,H)
        ctx = self.Wo(ctx)
        return torch.tanh(self.W_msg(ctx))               # (B,N,d_m)

    def messages_for(self, obs_hq, obs_sub):
        """Convenience: returns (msg_hq (B,d_m), msg_sub (B,4,d_m))."""
        m = self.forward(obs_hq, obs_sub)
        return m[:, HQ_I], m[:, SUB_I]
