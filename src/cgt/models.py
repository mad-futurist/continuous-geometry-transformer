"""Matched controls and a geometry bias, with an explicit symmetric pair head."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class AttentionBlock(nn.Module):
    """Explicit attention avoids backend-dependent additive-mask fast paths."""
    def __init__(self, d: int, heads: int = 4) -> None:
        super().__init__()
        self.heads, self.dh = heads, d//heads
        self.qkv = nn.Linear(d, 3*d)
        self.proj = nn.Linear(d,d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d,2*d), nn.GELU(), nn.Linear(2*d,d))

    def forward(self, h: torch.Tensor, valid: torch.Tensor,
                bias: torch.Tensor | None) -> torch.Tensor:
        b,n,d = h.shape
        q,k,v = self.qkv(self.norm1(h)).reshape(b,n,3,self.heads,self.dh).permute(2,0,3,1,4)
        score = q @ k.transpose(-2,-1) / math.sqrt(self.dh)
        if bias is not None:
            score = score+bias
        score = score.masked_fill(~valid[:,None,None,:], -1e4)
        update = (score.softmax(-1) @ v).transpose(1,2).reshape(b,n,d)
        h = h+self.proj(update)
        return (h+self.ff(self.norm2(h))) * valid[...,None]


class LinkNet(nn.Module):
    """B3 pair MLP, B4 local, B5 transformer, B6 GNN and CGT.

    B5 and CGT have identical parameter registration and shared initialization.
    The sole forward difference is adding bias(g) to attention scores.
    """
    def __init__(self, kind: str = "cgt", d: int = 32, heads: int = 4,
                 blocks: int = 2, random_bias: bool = False) -> None:
        super().__init__()
        self.kind = kind
        self.embed = nn.Sequential(nn.Linear(8,d), nn.GELU(), nn.Linear(d,d))
        self.layers = nn.ModuleList(AttentionBlock(d,heads) for _ in range(blocks))
        self.bias = nn.Sequential(nn.Linear(7,16), nn.GELU(), nn.Linear(16,heads))
        if not random_bias:
            nn.init.zeros_(self.bias[-1].weight)
            nn.init.zeros_(self.bias[-1].bias)
        self.message = nn.ModuleList(nn.Sequential(nn.Linear(2*d+7,d), nn.GELU(),
                                                   nn.Linear(d,d)) for _ in range(2))
        self.message_norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(2))
        self.pair = nn.Sequential(nn.Linear(2*d+7,2*d), nn.GELU(), nn.Linear(2*d,1))
        self.pair_only = nn.Sequential(nn.Linear(7,2*d), nn.GELU(), nn.Linear(2*d,d),
                                       nn.GELU(), nn.Linear(d,1))
        self.none = nn.Linear(d,1)
        self.pair_none = nn.Parameter(torch.tensor(0.))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x,g,valid,same = (batch[k] for k in ("x","g","valid","same"))
        h = self.embed(x)
        b,n,d = h.shape
        if self.kind in ("transformer","cgt","cgt_random"):
            bias = self.bias(g).permute(0,3,1,2) if self.kind != "transformer" else None
            for layer in self.layers:
                h = layer(h,valid,bias)
        elif self.kind == "gnn":
            # Full permitted graph keeps candidate availability identical.
            mask = valid[:,None,:] & valid[:,:,None] & ~same
            for msg,norm in zip(self.message,self.message_norm):
                hi = h[:,:,None,:].expand(b,n,n,d)
                hj = h[:,None,:,:].expand(b,n,n,d)
                messages = msg(torch.cat([hi,hj,g],-1))*mask[...,None]
                h = norm(h+messages.sum(2)/mask.sum(2).clamp(min=1)[...,None])
        if self.kind == "pair":
            s = self.pair_only(g).squeeze(-1)
            a = self.pair_none.expand(b,n,1)
        else:
            hi, hj = h[:,:,None,:], h[:,None,:,:]
            s = self.pair(torch.cat([hi+hj,abs(hi-hj),g],-1)).squeeze(-1)
            a = self.none(h)
        s = (s+s.transpose(1,2))/2
        allowed = valid[:,:,None] & valid[:,None,:] & ~same
        s = s.masked_fill(~allowed,-1e4)
        return torch.cat([s,a],-1)

    def active_parameters(self) -> int:
        """Count parameters actually used by this architecture, excluding controls."""
        if self.kind == "pair":
            return sum(p.numel() for p in self.pair_only.parameters())+1
        modules = [self.embed,self.pair,self.none]
        if self.kind in ("transformer","cgt","cgt_random"):
            modules += [self.layers]
        if self.kind in ("cgt","cgt_random"):
            modules += [self.bias]
        if self.kind == "gnn":
            modules += [self.message,self.message_norm]
        return sum(p.numel() for m in modules for p in m.parameters())


def objective(logits: torch.Tensor, batch: dict[str,torch.Tensor]) -> torch.Tensor:
    """Endpoint cross entropy, normalized by real endpoints rather than padding."""
    return F.cross_entropy(logits[batch["valid"]],batch["target"][batch["valid"]])

