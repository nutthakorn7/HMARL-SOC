"""Learned Hierarchical Communication (LHC) module for HMARL-SOC.

A single differentiable message-passing module over the 4-node command graph
{SC, TH, AT, RO}. It is co-trained end-to-end by the heterogeneous operational
learners (SAC / DQN / MADDPG) through their native policy losses, so a
Threat-Hunter discovery differentiably conditions the Triage and Response
policies.

Design: see project-root ``LHC_design.md``.

Key facts that make this work with the existing code:
- The shared replay buffer stores *joint* observations, so per-agent messages
  are recomputed from the batch at update time; gradients from each worker's
  actor loss flow into this shared module.
- Routing discipline (§4 of the design): the message is *attached* into every
  actor input (trains the channel) but *detached* into every critic / Q input
  (lets the critic value a message-conditioned state without contaminating the
  channel). DQN is the single value-path exception (attached through the TD
  target, as value-predictive shaping).
"""

from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NODES = ("sc", "th", "at", "ro")  # fixed order -> indices 0,1,2,3
DEFAULT_OBS_DIMS = {"sc": 64, "th": 128, "at": 64, "ro": 96}

# edge types for the learned per-head bias
_SELF, _VERT, _LAT, _OTHER = 0, 1, 2, 3


class CommunicationModule(nn.Module):
    """Message-passing over {SC, TH, AT, RO}. Returns one message vector per node.

    Parameters
    ----------
    comm_mode : {"attn", "no_hier", "vertical_only", "lateral_only", "meanpool"}
        Ablation switch. ``attn`` = masked multi-head attention with the
        hierarchy prior (default / headline). ``meanpool`` ~ CommNet baseline.
    use_lhc : bool
        If False, returns fixed zero messages of dim ``d_m`` (capacity-matched
        dead channel) so that an LHC-off run reproduces the shared-replay
        baseline family.
    """

    def __init__(
        self,
        obs_dims: Optional[Dict[str, int]] = None,
        H: int = 128,
        d_m: int = 32,
        heads: int = 4,
        comm_mode: str = "attn",
        use_lhc: bool = True,
    ):
        super().__init__()
        obs_dims = dict(obs_dims or DEFAULT_OBS_DIMS)
        assert H % heads == 0, "H must be divisible by heads"
        self.H = H
        self.d_m = d_m
        self.heads = heads
        self.hd = H // heads
        self.comm_mode = comm_mode
        self.use_lhc = use_lhc

        # per-agent encoders (heterogeneous obs dims -> shared node dim H)
        self.enc = nn.ModuleDict({k: nn.Linear(obs_dims[k], H) for k in NODES})
        self.ln = nn.ModuleDict({k: nn.LayerNorm(H) for k in NODES})
        self.node_id = nn.Parameter(torch.zeros(len(NODES), H))
        nn.init.normal_(self.node_id, std=0.02)

        # SC directive conditioning (the "vertical-down" channel; used in Milestone 2)
        self.W_dir = nn.Linear(8, H, bias=False)

        # attention projections (shared across nodes)
        self.Wq = nn.Linear(H, H, bias=False)
        self.Wk = nn.Linear(H, H, bias=False)
        self.Wv = nn.Linear(H, H, bias=False)
        self.Wo = nn.Linear(H, H, bias=False)
        self.edge_bias = nn.Parameter(torch.zeros(heads, 4))  # per head, per edge type

        # message head (tanh-bounded to cap off-policy magnitude)
        self.W_msg = nn.Linear(H, d_m)

        # adjacency mask A[i, j] == 1 : node i (query) may attend to node j (key)
        A = torch.zeros(len(NODES), len(NODES))
        et = torch.full((len(NODES), len(NODES)), _OTHER, dtype=torch.long)
        for i in range(len(NODES)):
            A[i, i] = 1.0
            et[i, i] = _SELF
        # vertical bidirectional SC(0) <-> workers {TH1, AT2, RO3}
        for w in (1, 2, 3):
            A[0, w] = 1.0
            A[w, 0] = 1.0
            et[0, w] = _VERT
            et[w, 0] = _VERT
        # lateral forward kill-chain: AT<-TH, RO<-TH, RO<-AT  (i attends to j)
        for (i, j) in ((2, 1), (3, 1), (3, 2)):
            A[i, j] = 1.0
            et[i, j] = _LAT
        self.register_buffer("A_full", A)
        self.register_buffer("et", et)

        # per-mode adjacency
        self.register_buffer("A", self._mode_mask(A, comm_mode))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _mode_mask(A_full: torch.Tensor, comm_mode: str) -> torch.Tensor:
        A = A_full.clone()
        n = A.shape[0]
        if comm_mode == "no_hier":
            return torch.ones_like(A)  # full graph, no hierarchy prior
        if comm_mode == "vertical_only":
            keep = torch.zeros_like(A)
            for i in range(n):
                keep[i, i] = 1.0
            for w in (1, 2, 3):
                keep[0, w] = A_full[0, w]
                keep[w, 0] = A_full[w, 0]
            return keep
        if comm_mode == "lateral_only":
            keep = torch.zeros_like(A)
            for i in range(n):
                keep[i, i] = 1.0
            for (i, j) in ((2, 1), (3, 1), (3, 2)):
                keep[i, j] = A_full[i, j]
            return keep
        return A  # "attn" / "meanpool" use the full hierarchy mask

    def _encode(self, obs, d_sc: Optional[torch.Tensor]) -> torch.Tensor:
        h = []
        for idx, k in enumerate(NODES):
            e = self.ln[k](F.relu(self.enc[k](obs[k])))
            e = e + self.node_id[idx]
            if k == "sc" and d_sc is not None:
                e = e + self.W_dir(d_sc)
            h.append(e)
        return torch.stack(h, dim=1)  # [B, 4, H]

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        obs_sc: torch.Tensor,
        obs_th: torch.Tensor,
        obs_at: torch.Tensor,
        obs_ro: torch.Tensor,
        d_sc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = obs_sc.shape[0]
        if not self.use_lhc:
            z = obs_sc.new_zeros(B, self.d_m)
            return {k: z for k in NODES}

        obs = {"sc": obs_sc, "th": obs_th, "at": obs_at, "ro": obs_ro}
        Z = self._encode(obs, d_sc)  # [B, 4, H]

        if self.comm_mode == "meanpool":
            C = []
            for i in range(len(NODES)):
                neigh = [j for j in range(len(NODES)) if self.A[i, j] > 0 and j != i]
                C.append(Z[:, neigh, :].mean(1) if neigh else Z.new_zeros(B, self.H))
            C = torch.stack(C, dim=1)  # [B, 4, H]
        else:
            q = self.Wq(Z).view(B, 4, self.heads, self.hd).transpose(1, 2)  # [B,h,4,hd]
            k = self.Wk(Z).view(B, 4, self.heads, self.hd).transpose(1, 2)
            v = self.Wv(Z).view(B, 4, self.heads, self.hd).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.hd ** 0.5)  # [B,h,4,4]
            scores = scores + self.edge_bias[:, self.et].unsqueeze(0)         # per-head edge bias
            amask = (self.A > 0).unsqueeze(0).unsqueeze(0)                    # [1,1,4,4]
            scores = scores.masked_fill(~amask, torch.finfo(scores.dtype).min)
            w = F.softmax(scores, dim=-1)
            ctx = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, 4, self.H)
            C = self.Wo(ctx)

        m = torch.tanh(self.W_msg(C))  # [B, 4, d_m]
        return {NODES[i]: m[:, i, :] for i in range(len(NODES))}

    # --------------------------------------------------------------- utilities
    @torch.no_grad()
    def rollout(self, obs_dict: Dict[str, np.ndarray], d_sc: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """Detached per-node messages for a single live step (batch size 1)."""
        dev = self.node_id.device

        def _t(x):
            return torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev).unsqueeze(0)

        d = _t(d_sc) if (d_sc is not None) else None
        out = self.forward(_t(obs_dict["sc"]), _t(obs_dict["th"]), _t(obs_dict["at"]), _t(obs_dict["ro"]), d)
        return {k: v.squeeze(0).cpu().numpy() for k, v in out.items()}

    @torch.no_grad()
    def polyak_to(self, target: "CommunicationModule", tau: float = 5e-3) -> None:
        """Soft-update a target copy: target <- tau*self + (1-tau)*target."""
        for p, tp in zip(self.parameters(), target.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * p.data)

    def make_target(self) -> "CommunicationModule":
        tgt = copy.deepcopy(self)
        for p in tgt.parameters():
            p.requires_grad_(False)
        tgt.eval()
        return tgt
