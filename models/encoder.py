"""Current features and domain-specific posterior distributions."""

import torch
import torch.nn as nn


class ConditionFeatureExtract(nn.Module):
    """Encode the current trace as a sequence and a global condition vector."""

    def __init__(self, cond_input=1, d_model=256, condition_dim=64, hidden_dim=128):
        super().__init__()
        self.cond_align_norm = nn.InstanceNorm1d(cond_input, affine=True)
        self.trunk = nn.Sequential(
            nn.Conv1d(cond_input, d_model // 2, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
        )
        self.seq_ln = nn.LayerNorm(d_model)
        self.seq_ln_st = nn.ModuleDict(
            {"source": nn.LayerNorm(d_model), "target": nn.LayerNorm(d_model)}
        )
        # Pool the current trace into a fixed number of temporal bins.
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(cond_input, 32, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(),
            nn.AdaptiveAvgPool1d(7),  # Seven bins for each of the 64 channels.
        )

        self.stat_features = nn.Sequential(nn.Linear(7, condition_dim // 2), nn.LeakyReLU())
        # Combine the pooled trace with the summary statistics.
        self.fusion = nn.Sequential(
            nn.Linear(64 * 7 + condition_dim // 2, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, condition_dim),
        )
        self.cond_ln_st = nn.ModuleDict(
            {"source": nn.LayerNorm(condition_dim), "target": nn.LayerNorm(condition_dim)}
        )

    def extract_statistics(self, current):
        """Return seven current statistics in the original training order, shaped [B, 7]."""
        current = current.squeeze(-1)

        def masked_mean(mask):
            mask = mask.float()
            total = (current * mask).sum(dim=1, keepdim=True)
            return total / (mask.sum(dim=1, keepdim=True) + 1e-6)

        stats = [
            current.mean(dim=1, keepdim=True),
            masked_mean(current > 1e-5),
            masked_mean(current < -1e-5),
            current.max(dim=1)[0].unsqueeze(1),
            current.min(dim=1)[0].unsqueeze(1),
            (current > 0).float().mean(dim=1, keepdim=True),
            current.abs().mean(dim=1, keepdim=True),
        ]
        return torch.cat(stats, dim=1)

    def forward(self, current_seq, domain="source"):
        """Encode [B, T, 1] current for cross-attention and global conditioning."""
        condition = current_seq.transpose(1, 2)
        cond_seq = self.trunk(condition).transpose(1, 2)  # [B, ceil(T/2), D]
        cond_seq = self.seq_ln_st[domain](cond_seq)

        temporal_features = self.temporal_conv(condition).flatten(1)  # [B, 64 * 7]
        stat_features = self.stat_features(self.extract_statistics(current_seq))
        combined = torch.cat([temporal_features, stat_features], dim=1)
        return cond_seq, self.fusion(combined)


class ConditionalEncoder(nn.Module):
    """Condition backbone features on current and infer a domain-specific posterior."""

    def __init__(
        self,
        d_model,
        cond_input=1,
        condition_dim=128,
        n_heads=8,
        hidden_dim=256,
        enc_layers=1,
        latent_dim=64,
        dropout=0.2,
    ):
        super(ConditionalEncoder, self).__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.n_layers = enc_layers
        self.condition_dim = condition_dim
        self.pre_ln_x = nn.LayerNorm(d_model)
        self.pre_ln_c = nn.LayerNorm(d_model)

        self.condition_feature = ConditionFeatureExtract(
            cond_input=cond_input,
            d_model=d_model,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
        )
        # Attend to the current trace, then mix information across time steps.
        self.cross_attention_layers = nn.ModuleList(
            [
                nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
                for _ in range(enc_layers)
            ]
        )

        self.self_attention_layers = nn.ModuleList(
            [
                nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
                for _ in range(enc_layers)
            ]
        )
        self.self_attention_feat = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.layer_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(enc_layers * 2)])
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pool_gate = nn.Parameter(torch.tensor(0.2))
        self.query_generator = nn.Sequential(
            nn.Linear(d_model, d_model // 4), nn.LeakyReLU(), nn.Linear(d_model // 4, d_model)
        )
        # Each domain has a learned query for global pooling.
        self.global_query_source = nn.Parameter(torch.randn(1, 1, d_model))
        self.global_query_target = nn.Parameter(torch.randn(1, 1, d_model))
        self.global_attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        self.q_base_src = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.q_base_tgt = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.q_mix = nn.Parameter(torch.tensor(0.2))  # Weight of the dynamic query after sigmoid.

        # Both heads predict the posterior mean and log variance.
        self.encoder_head_source = nn.Sequential(
            nn.Linear(d_model + condition_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, latent_dim * 2),  # Mean and log variance
        )
        self.encoder_head_target = nn.Sequential(
            nn.Linear(d_model + condition_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        self.token_score = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1)
        )
        self.pool_temp = nn.Parameter(torch.tensor(1.0))
        self.pool_ln = nn.LayerNorm(d_model)

        self.mix_gate_src = nn.Parameter(torch.tensor(2.0))  # sigmoid≈0.88
        self.mix_gate_tgt = nn.Parameter(torch.tensor(0.3))  # sigmoid≈0.57
        self.global_ln_src = nn.LayerNorm(d_model)
        self.global_ln_tgt = nn.LayerNorm(d_model)

    def _pool_features(self, x_enc, domain):
        """Blend query attention with weighted temporal pooling for each domain."""
        base_q = self.global_query_source if domain == "source" else self.global_query_target
        dyn_q = self.query_generator(x_enc.mean(dim=1, keepdim=True))
        query = base_q.expand(x_enc.size(0), 1, -1) + torch.sigmoid(self.q_mix) * dyn_q
        attn_global, _ = self.global_attention(query, x_enc, x_enc)

        scores = self.token_score(x_enc).squeeze(-1)
        weights = torch.softmax(scores / self.pool_temp.clamp_min(0.1), dim=1)
        weighted = (weights.unsqueeze(-1) * x_enc).sum(dim=1)

        gate = torch.sigmoid(self.mix_gate_src if domain == "source" else self.mix_gate_tgt)
        pooled = gate * attn_global.squeeze(1) + (1.0 - gate) * weighted
        norm = self.global_ln_tgt if domain == "target" else self.global_ln_src
        return norm(pooled)

    def forward(self, feat, condition_seq, domain="source"):
        """Fuse [B, D, T] features and [B, T, 1] current, retaining intermediate features."""
        x_enc = feat.permute(0, 2, 1)
        cond_seq, cond_features = self.condition_feature(condition_seq, domain)

        for i in range(self.n_layers):
            x_cross, _ = self.cross_attention_layers[i](x_enc, cond_seq, cond_seq)
            x_enc = self.layer_norms[2 * i](x_enc + x_cross)
            x_self, _ = self.self_attention_layers[i](x_enc, x_enc, x_enc)
            x_enc = self.layer_norms[2 * i + 1](x_enc + x_self)

        global_feature = self._pool_features(x_enc, domain)
        combined = torch.cat([global_feature, cond_features], dim=1)
        head = self.encoder_head_source if domain == "source" else self.encoder_head_target
        mu, logvar = torch.chunk(head(combined), 2, dim=1)
        return mu, logvar, feat, x_enc, global_feature, cond_features, cond_seq
