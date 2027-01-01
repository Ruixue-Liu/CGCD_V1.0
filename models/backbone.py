"""Temporal embeddings and self-attention for multichannel signals."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    """Precompute sinusoidal positions for up to max_len time steps."""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)

        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        return self.pe[:, : x.size(1)]


class SimpleAttention(nn.Module):
    """Multi-head self-attention with an optional mask."""

    def __init__(self, d_model, n_heads=8, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.size()

        # Split the projected features into attention heads.
        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        return self.W_o(context)


class Identity(nn.Module):
    def forward(self, x):
        return x


def LN1d(channels: int):
    """Normalize channels and time steps jointly for each sample."""
    return nn.GroupNorm(1, channels)


class MultiModalEmbedding(nn.Module):
    """Project all input channels into a shared temporal embedding."""

    def __init__(self, input_channels, d_model, dropout=0.1):
        super().__init__()
        self.input_align_norm = nn.InstanceNorm1d(input_channels, affine=True)
        self.channel_projection = nn.Conv1d(input_channels, d_model, kernel_size=3, padding=1)

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            LN1d(d_model),
            nn.LeakyReLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            LN1d(d_model),
            nn.LeakyReLU(),
        )
        self.dropout = nn.Dropout(dropout)
        self.pos_embedding = PositionalEmbedding(d_model)

    def forward(self, x, domain="source"):
        """Map [B, T, C] to [B, T, D] with the same weights for both domains."""
        x = self.channel_projection(x.transpose(1, 2))
        x = self.temporal_conv(x).transpose(1, 2)
        return x + self.pos_embedding(x)


class LightweightBackbone(nn.Module):
    """Extract [B, D, T] features with convolutions and self-attention."""

    def __init__(self, input_channels=5, d_model=256, n_layers=2, dropout=0.1):
        super().__init__()

        self.embedding = MultiModalEmbedding(input_channels, d_model, dropout)

        # Each block applies self-attention followed by a feed-forward network.
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attention": SimpleAttention(d_model, n_heads=8, dropout=dropout),
                        "norm1": nn.LayerNorm(d_model),
                        "ffn": nn.Sequential(
                            nn.Linear(d_model, d_model * 4),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(d_model * 4, d_model),
                        ),
                        "norm2": nn.LayerNorm(d_model),
                    }
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, x, domain="source"):
        # x: [batch, seq_len, channels]
        x = self.embedding(x, domain=domain)  # [batch, seq_len, d_model]
        for layer in self.layers:
            attn_out = layer["attention"](x)
            x = layer["norm1"](x + attn_out)
            ffn_out = layer["ffn"](x)
            x = layer["norm2"](x + ffn_out)
        return x.transpose(1, 2)
