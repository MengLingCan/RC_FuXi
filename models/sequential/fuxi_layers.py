"""Dense PyTorch adaptation of FuXi-alpha's AMS and MFFN.

Reference: FuXi-alpha-main/generative_recommenders/modeling/sequential/fuxi.py
Paper: FuXi-alpha, WWW Companion 2025, equations (1)-(7).
See THIRD_PARTY_NOTICES.md for provenance and license limitations.
No FBGEMM, jagged tensors, CUDA-specific code or inference cache is required.
"""

import torch
from torch import nn
from torch.nn import functional as F


def rms_norm(x, eps=1e-6):
    # Non-affine RMSNorm, as in the reference F.rms_norm; works on older torch.
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


class RelativeTimePositionChannels(nn.Module):
    """Independent scalar weights for position and bucketed time differences."""

    def __init__(self, max_len, num_buckets=128):
        super().__init__()
        self.max_len = max_len
        self.num_buckets = num_buckets
        self.position_weight = nn.Parameter(torch.empty(2 * max_len - 1))
        self.time_weight = nn.Parameter(torch.empty(num_buckets + 1))
        nn.init.normal_(self.position_weight, std=0.02)
        nn.init.normal_(self.time_weight, std=0.02)

    def forward(self, timestamps, lengths):
        n = timestamps.shape[1]
        positions = torch.arange(n, device=timestamps.device)
        # Matches the reference's padded/reshaped relative-position lookup:
        # row i, column j -> max_len - 1 + j - i.
        relative = positions[None, :] - positions[:, None] + self.max_len - 1
        positional = self.position_weight[relative].unsqueeze(0)

        # Reference uses t[i+1] - t[j]. At the last VALID history position
        # repeat t[i], so this adapter never needs the held-out target time.
        next_index = torch.minimum(
            positions[None, :] + 1, (lengths[:, None] - 1).clamp(min=0)
        )
        next_times = timestamps.gather(1, next_index)
        # Keep timestamps in float64 for subtraction: Unix seconds lose
        # precision in float32. Only the bucket indices enter the attention.
        delta = next_times.to(torch.float64).unsqueeze(2) - timestamps.to(
            torch.float64
        ).unsqueeze(1)
        buckets = (delta.abs().clamp(min=1).log() / 0.301).long()
        buckets = buckets.clamp(min=0, max=self.num_buckets)
        temporal = self.time_weight[buckets]
        return positional, temporal


class MultistageFeedForward(nn.Module):
    """Stage 1: channel fusion + residual; stage 2: RMSNorm + SwiGLU + residual."""

    def __init__(self, channel_dim, emb_size, multiplier, dropout):
        super().__init__()
        hidden_size = int(emb_size * multiplier)
        self.fusion = nn.Linear(channel_dim, emb_size)
        self.gate = nn.Linear(emb_size, hidden_size, bias=False)
        self.value = nn.Linear(emb_size, hidden_size, bias=False)
        self.output = nn.Linear(hidden_size, emb_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        for layer in (self.fusion, self.gate, self.value, self.output):
            nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(self.fusion.bias)

    def forward(self, channels, residual):
        fused = self.fusion(self.dropout(channels)) + residual
        hidden = self.dropout(rms_norm(fused))
        return fused + self.output(F.silu(self.gate(hidden)) * self.value(hidden))


class FuXiBlock(nn.Module):
    def __init__(self, emb_size, num_heads, attention_dim, linear_dim,
                 max_len, dropout, ffn_multiply):
        super().__init__()
        self.num_heads = num_heads
        self.attention_dim = attention_dim
        self.linear_dim = linear_dim
        self.max_len = max_len
        self.uvqk = nn.Parameter(torch.empty(
            emb_size, num_heads * (4 * linear_dim + 2 * attention_dim)
        ))
        nn.init.normal_(self.uvqk, std=0.02)
        self.relative_channels = RelativeTimePositionChannels(max_len)
        self.mffn = MultistageFeedForward(
            num_heads * linear_dim * 3, emb_size, ffn_multiply, dropout
        )

    def forward(self, x, timestamps, lengths, valid):
        b, n, _ = x.shape
        h, vdim, qdim = self.num_heads, self.linear_dim, self.attention_dim
        projected = F.silu(torch.matmul(rms_norm(x), self.uvqk))
        u, v, q, k = torch.split(
            projected, [3 * h * vdim, h * vdim, h * qdim, h * qdim], dim=-1
        )
        q = q.reshape(b, n, h, qdim)
        k = k.reshape(b, n, h, qdim)
        v = v.reshape(b, n, h, vdim)
        causal = torch.ones(n, n, device=x.device, dtype=torch.bool).tril()
        mask = causal[None, :, :] & valid[:, :, None] & valid[:, None, :]
        semantic = F.silu(torch.einsum('bihd,bjhd->bhij', q, k)) / self.max_len
        semantic = semantic * mask[:, None, :, :].to(x.dtype)
        positional, temporal = self.relative_channels(timestamps, lengths)
        positional = positional * mask.to(x.dtype)
        temporal = temporal * mask.to(x.dtype)
        pos_output = torch.einsum('bij,bjhd->bihd', positional, v)
        time_output = torch.einsum('bij,bjhd->bihd', temporal, v)
        semantic_output = torch.einsum('bhij,bjhd->bihd', semantic, v)
        # Match reference order: concatenate channels WITHIN each head,
        # then flatten [head, channel, value_dim] for the U gate.
        combined = torch.cat((pos_output, time_output, semantic_output), dim=-1)
        combined = combined.reshape(b, n, 3 * h * vdim)
        gated = u * rms_norm(combined)
        return self.mffn(gated, x) * valid.unsqueeze(-1).to(x.dtype)
