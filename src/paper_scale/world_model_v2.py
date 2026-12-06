"""Paper-Scale Multi-Scale PointTransformer-Lite 3-Head Physical World Model (~2.2M Params).

Pure PyTorch (zero C++/CUDA extensions, native A100 bf16 fast):
- Input: 512-point appearance-agnostic partial 3D point cloud P0 (ZERO RGB!) + 10-dim action vector a.
- Multi-Scale Local-Global Geometry Encoder:
    * k-NN (k=16) local EdgeConv extracting surface taper, curvature, handle/spout protrusions
    * Strided 64 spatial tokens refined via 2-layer Multi-Head Self-Attention (Set Transformer)
    * Explicit metric geometry skip (width, depth, height, aspect ratio, base area, volume, top/bottom taper ratio!)
- Action-Geometry Cross-Attention Fusion: action query attends directly to the 64 3D surface tokens!
- Three Upgraded Heads (5-dim full physical core):
    1. Forward Motion Head:  (P0, a, phi_5d)           -> tau_16d (SmoothL1)
    2. Inverse Inference Head: (P0, a, tau_16d)        -> masked heteroscedastic (phi_5d, logvar_5d) (beta-NLL)
    3. Irreversible Risk Head: (P0, a, phi_bel, sig)   -> irreversible failure logit (Weighted BCE)
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalEdgeConvBlock(nn.Module):
    """Pure-PyTorch k-NN local geometric neighborhood convolution (DGCNN / PointMLP style)."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 16):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(in_ch * 2, out_ch),
            nn.LayerNorm(out_ch),
            nn.GELU(),
            nn.Linear(out_ch, out_ch),
            nn.LayerNorm(out_ch),
            nn.GELU(),
        )

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
        query_xyz: torch.Tensor | None = None,
        query_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # xyz: (B, N, 3), feat: (B, N, C); optional query_xyz: (B, M, 3), query_feat: (B, M, C)
        q_xyz = xyz if query_xyz is None else query_xyz
        q_feat = feat if query_feat is None else query_feat
        B = feat.shape[0]
        with torch.no_grad():
            dist = torch.cdist(q_xyz.float(), xyz.float())  # (B, M, N) exact FP32 k-NN distances
            knn_idx = dist.topk(self.k, dim=-1, largest=False).indices  # (B, M, k)
        batch_idx = torch.arange(B, device=feat.device)[:, None, None]
        nbr = feat[batch_idx, knn_idx]                 # (B, M, k, C)
        center = q_feat.unsqueeze(2).expand(-1, -1, self.k, -1)
        edge = torch.cat([center, nbr - center], dim=-1)
        out = self.mlp(edge).amax(dim=2)               # (B, M, out_ch)
        return out


class MultiScalePointTransformerEncoder(nn.Module):
    """Extracts 64 local-global geometric tokens + global metric summary (including taper ratio!)."""

    def __init__(self, d_model: int = 256, n_tokens: int = 64):
        super().__init__()
        self.n_tokens = n_tokens
        self.stem = nn.Sequential(nn.Linear(3, 64), nn.LayerNorm(64), nn.GELU())
        self.edge1 = LocalEdgeConvBlock(64, 128, k=16)
        self.edge2 = LocalEdgeConvBlock(128, d_model, k=12)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 2,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.geo_proj = nn.Sequential(
            nn.Linear(9, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def _metric_descriptors(self, pc: torch.Tensor) -> torch.Tensor:
        # pc: (B, N, 3) in meters, tabletop z=0; compute in FP32 to avoid FP16 underflow
        pc_f = pc.float()
        mins = pc_f.amin(dim=1)
        maxs = pc_f.amax(dim=1)
        ext = (maxs - mins).clamp(min=1e-4)
        w, d, h = ext[:, 0:1], ext[:, 1:2], ext[:, 2:3]
        aspect = h / (0.5 * (w + d) + 1e-4)
        area = w * d * 100.0
        vol = w * d * h * 1000.0
        # Top-vs-bottom radial taper descriptor (critical for unseen tapered cups & stepped containers!)
        z_norm = (pc_f[:, :, 2] - mins[:, 2:3]) / h
        r_xy = torch.sqrt(pc_f[:, :, 0] ** 2 + pc_f[:, :, 1] ** 2 + 1e-6)
        bot_mask = (z_norm < 0.25).float()
        top_mask = (z_norm > 0.75).float()
        r_bot = (r_xy * bot_mask).sum(dim=1, keepdim=True) / (bot_mask.sum(dim=1, keepdim=True) + 1e-4)
        r_top = (r_xy * top_mask).sum(dim=1, keepdim=True) / (top_mask.sum(dim=1, keepdim=True) + 1e-4)
        taper_ratio = r_top / (r_bot + 1e-4)
        cx_asym = pc_f[:, :, 0].mean(dim=1, keepdim=True).abs() * 10.0
        return torch.cat([w * 10.0, d * 10.0, h * 10.0, aspect, area, vol, r_bot * 10.0, taper_ratio, cx_asym], dim=-1).to(pc.dtype)

    def forward(self, pc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = pc.shape
        geo_vec = self.geo_proj(self._metric_descriptors(pc))  # (B, d_model)
        pc_s = pc * 10.0
        f0 = self.stem(pc_s)
        # Exact 64-anchor k-NN over ALL 512 points (mathematically identical to edge1(512)[::8], 8x faster!)
        stride = max(1, N // self.n_tokens)
        xyz_sub = pc_s[:, ::stride, :][:, : self.n_tokens, :]
        f0_sub = f0[:, ::stride, :][:, : self.n_tokens, :]
        f1_sub = self.edge1(pc_s, f0, query_xyz=xyz_sub, query_feat=f0_sub)  # (B, 64, 128)
        tok = self.edge2(xyz_sub, f1_sub)                      # (B, 64, d_model)
        tok = self.transformer(tok)                            # (B, 64, d_model)
        g_feat = tok.amax(dim=1) + 0.5 * tok.mean(dim=1) + geo_vec
        return tok, g_feat


class PaperScaleWorldModelV2(nn.Module):
    """~2.2M-param Appearance-Agnostic Multi-Scale 3-Head Physical World Model."""

    def __init__(self, act_dim: int = 10, phi_dim: int = 5, tau_dim: int = 16, d_model: int = 256):
        super().__init__()
        self.phi_dim = phi_dim
        self.tau_dim = tau_dim
        self.encoder = MultiScalePointTransformerEncoder(d_model=d_model, n_tokens=64)

        self.act_enc = nn.Sequential(
            nn.Linear(act_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Action query attends over the 64 3D geometric surface tokens!
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=8, dropout=0.05, batch_first=True)
        self.ag_norm = nn.LayerNorm(d_model)
        self.ag_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Head 1: Forward Motion Head (h_ag, phi_5d) -> tau_16d
        self.forward_head = nn.Sequential(
            nn.Linear(d_model + phi_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, tau_dim),
        )

        # Head 2: Heteroscedastic Inverse Head (h_ag, tau_16d) -> (phi_mean_5d, phi_logvar_5d)
        self.inverse_trunk = nn.Sequential(
            nn.Linear(d_model + tau_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.inverse_mean = nn.Linear(128, phi_dim)
        self.inverse_logvar = nn.Linear(128, phi_dim)

        # Head 3: Irreversible Risk Head (h_ag, phi_bel_5d, sig_bel_5d) -> logit
        self.risk_head = nn.Sequential(
            nn.Linear(d_model + 2 * phi_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def encode(self, pc: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        tok, g_feat = self.encoder(pc)              # (B, 64, D), (B, D)
        q = self.act_enc(action).unsqueeze(1)       # (B, 1, D)
        attn_out, _ = self.cross_attn(q, tok, tok, need_weights=False)
        h_attn = self.ag_norm(q + attn_out).squeeze(1)
        return self.ag_fuse(torch.cat([h_attn, g_feat], dim=-1))

    def forward_all(
        self,
        pc: torch.Tensor,
        action: torch.Tensor,
        phi_true: torch.Tensor,
        tau_obs: torch.Tensor,
        phi_bel: torch.Tensor,
        sig_bel: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h = self.encode(pc, action)
        tau_pred = self.forward_head(torch.cat([h, phi_true], dim=-1))
        z_inv = self.inverse_trunk(torch.cat([h, tau_obs], dim=-1))
        phi_mean = torch.sigmoid(self.inverse_mean(z_inv)) * 1.1 - 0.05
        phi_logvar = torch.clamp(self.inverse_logvar(z_inv), min=-7.0, max=0.5)
        risk_logit = self.risk_head(torch.cat([h, phi_bel, sig_bel], dim=-1)).squeeze(-1)
        return {
            "tau_pred": tau_pred,
            "phi_mean": phi_mean,
            "phi_logvar": phi_logvar,
            "risk_logit": risk_logit,
        }


def compute_s1_multitask_loss(
    out: Dict[str, torch.Tensor],
    phi_true: torch.Tensor,
    active_mask: torch.Tensor,
    tau_obs: torch.Tensor,
    risk_label: torch.Tensor,
    pos_weight: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Masked 5-dim beta-NLL + Forward SmoothL1 + Weighted Risk BCE (computed in FP32 for AMP stability)."""
    tau_pred = out["tau_pred"].float()
    phi_mean = out["phi_mean"].float()
    phi_logvar = out["phi_logvar"].float()
    risk_logit = out["risk_logit"].float()

    loss_fwd = F.smooth_l1_loss(tau_pred, tau_obs.float(), beta=0.04)

    inv_var = torch.exp(-phi_logvar)
    sq_err = (phi_true.float() - phi_mean) ** 2
    nll = 0.5 * (sq_err * inv_var + phi_logvar)
    beta_w = torch.exp(0.25 * phi_logvar).detach()
    am = active_mask.float()
    masked_nll = (beta_w * nll * am).sum() / (am.sum() + 1e-6)

    pw = torch.tensor(pos_weight, device=risk_label.device, dtype=torch.float32)
    loss_risk = F.binary_cross_entropy_with_logits(risk_logit, risk_label.float(), pos_weight=pw)

    total = 2.2 * loss_fwd + 1.0 * masked_nll + 1.2 * loss_risk
    return total, {
        "loss_total": float(total.item()),
        "loss_fwd": float(loss_fwd.item()),
        "loss_inv": float(masked_nll.item()),
        "loss_risk": float(loss_risk.item()),
    }
