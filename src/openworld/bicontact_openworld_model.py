"""BiContact Open-World Clutter-Aware Dual-Stream Zero-RGB Bidirectional 3D World Model.

Core Scientific Thesis:
  Decouple visual RGB appearance from 3D geometric contact dynamics via ONE bidirectional
  metric-preserving 3D world model (`forward contact trace` <-> `inverse heteroscedastic physics`
  + `multi-mode irreversible contact risk`).

Key Architectural Upgrades over the 12-Family 1.98M Baseline:
  1. Permutation-invariant pure-PyTorch batched Farthest Point Sampling (FPS):
       - Target stream:  512 -> 64 spatial anchors (zero scanline/part-order bias!)
       - Clutter stream: 192 -> 32 spatial anchors (handles 0..6 neighboring objects cleanly!)
  2. Dual-Stream Shared-Weight Metric EdgeConv + Target-to-Clutter Masked Cross-Attention:
       - Both streams stay strictly in target-centered tabletop metric coordinates (meters, ZERO RGB!).
       - Target tokens attend over valid clutter context tokens with learned residual gating
         (cleanly reduces to 0 when the tabletop has no neighbors, zero NaN risk).
  3. 16-D Pure-Geometry Metric & Directional Clutter-Clearance Skip:
       - Preserves absolute metric size, volume, taper, CoM asymmetry, and 4-quadrant/minimum
         radial clearance to surrounding clutter directly from partial 3D geometry.
  4. Unified Multi-Mode Risk & Bidirectional Heads:
       - Forward Head:  (h_ag, phi_5d)           -> tau_16d
       - Inverse Head:  (h_ag, tau_16d)          -> heteroscedastic (phi_mean_5d, phi_logvar_5d)
       - Risk Head:     (h_ag, phi_bel, sig_bel) -> 5 logits:
           [risk_any, fail_neighbor_disturb, fail_target_tip_drop, fail_wall_crush, fail_collision_stall]

Supports clean controlled ablations via constructor flags:
  - `d_model=256` (~2.5M) vs `d_model=384` (~5.8M)
  - `geometry_mode`: "dual_stream" (Ours) | "target_only" | "merged_cloud" | "unit_sphere"
  - `vis_rgb_dim`: 0 (BiContact Zero-RGB) vs 24 (Entangled RGB+Force / Color-DR ablations)
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def batched_fps(
    xyz: torch.Tensor,
    n_samples: int,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact permutation-invariant pure-PyTorch batched Farthest Point Sampling (FPS).

    Args:
        xyz: (B, N, 3) point coordinates
        n_samples: M anchor points to sample
        valid_mask: optional (B, N) float/bool mask (1=valid, 0=padding)
    Returns:
        indices: (B, M) long indices into N
        out_valid: (B, M) bool mask indicating which sampled anchors are valid
    """
    B, N, _ = xyz.shape
    device = xyz.device
    xyz_f = xyz.float()
    if valid_mask is None:
        vm = torch.ones((B, N), dtype=torch.bool, device=device)
    else:
        vm = valid_mask > 0.5

    # Permutation-invariant deterministic seed: valid point farthest from valid centroid
    vm_f = vm.float().unsqueeze(-1)
    denom = vm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    centroid = (xyz_f * vm_f).sum(dim=1, keepdim=True) / denom
    d_cent = ((xyz_f - centroid) ** 2).sum(dim=-1)
    d_cent = d_cent.masked_fill(~vm, -1.0)
    farthest = d_cent.argmax(dim=1)  # (B,)

    indices = torch.zeros((B, n_samples), dtype=torch.long, device=device)
    min_dist = torch.full((B, N), 1e10, dtype=torch.float32, device=device)
    min_dist = min_dist.masked_fill(~vm, -1.0)
    batch_idx = torch.arange(B, device=device)

    for i in range(n_samples):
        indices[:, i] = farthest
        cur = xyz_f[batch_idx, farthest].unsqueeze(1)  # (B, 1, 3)
        d2 = ((xyz_f - cur) ** 2).sum(dim=-1)          # (B, N)
        min_dist = torch.minimum(min_dist, d2)
        min_dist = min_dist.masked_fill(~vm, -1.0)
        farthest = min_dist.argmax(dim=1)

    has_any = vm.any(dim=1, keepdim=True)              # (B, 1)
    gathered_valid = vm.gather(1, indices) & has_any   # (B, M)
    return indices, gathered_valid


class LocalEdgeConvBlock(nn.Module):
    """Pure-PyTorch k-NN local geometric neighborhood convolution (DGCNN / PointMLP style)."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 16):
        super().__init__()
        self.k = k
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_ch * 2, out_ch),
            nn.LayerNorm(out_ch),
            nn.GELU(),
        )
        self.post_mlp = nn.Sequential(
            nn.Linear(out_ch, out_ch),
            nn.LayerNorm(out_ch),
            nn.GELU(),
        )

    def forward(
        self,
        xyz: torch.Tensor,
        feat: torch.Tensor,
        query_xyz: Optional[torch.Tensor] = None,
        query_feat: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_xyz = xyz if query_xyz is None else query_xyz
        q_feat = feat if query_feat is None else query_feat
        B, N, _ = xyz.shape
        k_eff = min(self.k, N)
        with torch.no_grad():
            dist = torch.cdist(q_xyz.float(), xyz.float())  # (B, M, N)
            if valid_mask is not None:
                invalid = ~(valid_mask > 0.5)               # (B, N)
                dist = dist.masked_fill(invalid.unsqueeze(1), 1e6)
            knn_idx = dist.topk(k_eff, dim=-1, largest=False).indices  # (B, M, k)
        batch_idx = torch.arange(B, device=feat.device)[:, None, None]
        nbr = feat[batch_idx, knn_idx]                      # (B, M, k, C)
        center = q_feat.unsqueeze(2).expand(-1, -1, k_eff, -1)
        edge = torch.cat([center, nbr - center], dim=-1)
        pooled = self.edge_mlp(edge).amax(dim=2)            # (B, M, out_ch)
        return self.post_mlp(pooled)


class OpenWorldGeometryEncoder(nn.Module):
    """Dual-Stream Clutter-Aware Metric 3D Geometry Encoder (strictly ZERO RGB).

    Supports:
      - `dual_stream`: Shared EdgeConv on target (512->64 FPS) & clutter (192->32 FPS)
        + Target Set-Transformer + Target-to-Clutter Masked Cross-Attention + 16-D metric/clearance skip
      - `target_only`: Same target encoder, ignores clutter stream (ablation)
      - `merged_cloud`: Concatenated 4-ch cloud (target + clutter + is_clutter tag) -> 96 FPS tokens (iso-param ablation)
      - `unit_sphere`: Destroys absolute metric scale via unit-sphere normalization (pretrained-encoder failure ablation)
    """

    def __init__(
        self,
        d_model: int = 384,
        n_target_tokens: int = 64,
        n_clutter_tokens: int = 32,
        geometry_mode: str = "dual_stream",
    ):
        super().__init__()
        assert geometry_mode in ("dual_stream", "target_only", "merged_cloud", "unit_sphere")
        self.d_model = d_model
        self.n_target_tokens = n_target_tokens
        self.n_clutter_tokens = n_clutter_tokens
        self.geometry_mode = geometry_mode

        in_dim = 4 if geometry_mode == "merged_cloud" else 3
        self.stem = nn.Sequential(nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.edge1 = LocalEdgeConvBlock(64, 128, k=16)
        self.edge2 = LocalEdgeConvBlock(128, d_model, k=12)

        nhead = 8 if (d_model % 8 == 0) else 4
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        enc_layers = 3 if geometry_mode == "merged_cloud" else 2
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)

        if geometry_mode in ("dual_stream", "unit_sphere"):
            self.clutter_cross_attn = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=nhead, dropout=0.05, batch_first=True
            )
            self.clutter_norm = nn.LayerNorm(d_model)
            self.clutter_ffn = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            self.clutter_ffn_norm = nn.LayerNorm(d_model)
            self.clutter_gate = nn.Parameter(torch.tensor(0.5))

        # 16-D metric & directional clutter-clearance skip (zeroed out for unit_sphere ablation!)
        self.geo_proj = nn.Sequential(
            nn.Linear(16, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def _metric_clutter_descriptors(
        self,
        target_pc: torch.Tensor,
        clutter_pc: torch.Tensor,
        clutter_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 16-D pure-geometry metric & directional clutter-clearance descriptors in FP32."""
        B = target_pc.shape[0]
        if self.geometry_mode == "unit_sphere":
            return torch.zeros((B, 16), dtype=target_pc.dtype, device=target_pc.device)

        tp = target_pc.float()
        mins = tp.amin(dim=1)
        maxs = tp.amax(dim=1)
        ext = (maxs - mins).clamp(min=1e-4)
        w, d, h = ext[:, 0:1], ext[:, 1:2], ext[:, 2:3]
        aspect = h / (0.5 * (w + d) + 1e-4)
        area = w * d * 100.0
        vol = w * d * h * 1000.0

        z_norm = (tp[:, :, 2] - mins[:, 2:3]) / h
        r_xy = torch.sqrt(tp[:, :, 0] ** 2 + tp[:, :, 1] ** 2 + 1e-6)
        bot_mask = (z_norm < 0.25).float()
        top_mask = (z_norm > 0.75).float()
        r_bot = (r_xy * bot_mask).sum(dim=1, keepdim=True) / (bot_mask.sum(dim=1, keepdim=True) + 1e-4)
        r_top = (r_xy * top_mask).sum(dim=1, keepdim=True) / (top_mask.sum(dim=1, keepdim=True) + 1e-4)
        taper_ratio = (r_top / (r_bot + 1e-4)).clamp(0.1, 4.0)
        cx_asym = tp[:, :, 0].mean(dim=1, keepdim=True).abs() * 10.0
        cy_asym = tp[:, :, 1].mean(dim=1, keepdim=True).abs() * 10.0

        # Pure-geometry clutter clearance metrics (zeroed/saturated to 0.30 m when target_only or clean tabletop)
        if self.geometry_mode == "target_only":
            clut_desc = torch.tensor(
                [0.0, 0.30, 0.30, 0.30, 0.30, 0.30], dtype=torch.float32, device=target_pc.device
            ).unsqueeze(0).expand(B, -1)
        else:
            cp = clutter_pc.float()
            cm = clutter_mask > 0.5  # (B, Nc)
            has_clut = cm.any(dim=1, keepdim=True).float()
            # Surface-to-surface horizontal distance estimate from target bounding radius
            t_rad = 0.5 * torch.sqrt(w * w + d * d)  # (B, 1)
            c_dist = torch.sqrt(cp[:, :, 0] ** 2 + cp[:, :, 1] ** 2 + 1e-6)  # (B, Nc)
            gap = (c_dist - t_rad).clamp(min=0.0, max=0.35)
            gap_masked = gap.masked_fill(~cm, 0.35)
            min_gap = gap_masked.amin(dim=1, keepdim=True)

            # 4 directional quadrants (+x, -x, +y, -y) clearance in meters
            q_px = gap.masked_fill(~(cm & (cp[:, :, 0] > 0.01)), 0.35).amin(dim=1, keepdim=True)
            q_nx = gap.masked_fill(~(cm & (cp[:, :, 0] < -0.01)), 0.35).amin(dim=1, keepdim=True)
            q_py = gap.masked_fill(~(cm & (cp[:, :, 1] > 0.01)), 0.35).amin(dim=1, keepdim=True)
            q_ny = gap.masked_fill(~(cm & (cp[:, :, 1] < -0.01)), 0.35).amin(dim=1, keepdim=True)
            clut_density = cm.float().mean(dim=1, keepdim=True) * has_clut
            clut_desc = torch.cat([clut_density, min_gap, q_px, q_nx, q_py, q_ny], dim=-1)

        desc = torch.cat([
            w * 10.0, d * 10.0, h * 10.0, aspect, area, vol,
            r_bot * 10.0, taper_ratio, cx_asym, cy_asym,
            clut_desc * torch.tensor([1.0, 4.0, 4.0, 4.0, 4.0, 4.0], device=target_pc.device),
        ], dim=-1)
        return desc.to(target_pc.dtype)

    def _encode_single_stream(
        self,
        xyz_in: torch.Tensor,
        feat_in: torch.Tensor,
        n_tokens: int,
        valid_mask: Optional[torch.Tensor] = None,
        pre_idx: Optional[torch.Tensor] = None,
        pre_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if pre_idx is not None:
            idx = pre_idx.long()
            tok_valid = pre_valid if pre_valid is not None else torch.ones((xyz_in.shape[0], n_tokens), dtype=torch.bool, device=xyz_in.device)
        else:
            idx, tok_valid = batched_fps(xyz_in, n_tokens, valid_mask=valid_mask)
        B = xyz_in.shape[0]
        b_idx = torch.arange(B, device=xyz_in.device)[:, None]
        xyz_sub = xyz_in[b_idx, idx]    # (B, M, 3)
        f0 = self.stem(feat_in)         # (B, N, 64)
        f0_sub = f0[b_idx, idx]         # (B, M, 64)
        f1_sub = self.edge1(xyz_in, f0, query_xyz=xyz_sub, query_feat=f0_sub, valid_mask=valid_mask)
        tok = self.edge2(xyz_sub, f1_sub, valid_mask=tok_valid)
        return tok, tok_valid

    def forward(
        self,
        target_pc: torch.Tensor,
        clutter_pc: torch.Tensor,
        clutter_mask: torch.Tensor,
        fps_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = target_pc.shape[0]
        geo_vec = self.geo_proj(self._metric_clutter_descriptors(target_pc, clutter_pc, clutter_mask))

        if self.geometry_mode == "unit_sphere":
            t_cent = target_pc.float().mean(dim=1, keepdim=True)
            t_rad = torch.norm(target_pc.float() - t_cent, dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp(min=1e-4)
            tp_s = ((target_pc.float() - t_cent) / t_rad).to(target_pc.dtype)
            cp_s = ((clutter_pc.float() - t_cent) / t_rad).to(clutter_pc.dtype)
        else:
            tp_s = target_pc * 10.0
            cp_s = clutter_pc * 10.0

        if self.geometry_mode == "merged_cloud":
            t_tag = torch.zeros((B, tp_s.shape[1], 1), dtype=tp_s.dtype, device=tp_s.device)
            c_tag = torch.ones((B, cp_s.shape[1], 1), dtype=cp_s.dtype, device=cp_s.device)
            all_xyz = torch.cat([tp_s, cp_s], dim=1)
            all_feat = torch.cat([torch.cat([tp_s, t_tag], dim=-1), torch.cat([cp_s, c_tag], dim=-1)], dim=1)
            all_mask = torch.cat([torch.ones((B, tp_s.shape[1]), device=tp_s.device, dtype=clutter_mask.dtype), clutter_mask], dim=1)
            m_idx = fps_cache.get("m_idx") if fps_cache is not None else None
            m_val = fps_cache.get("m_val") if fps_cache is not None else None
            tok, _ = self._encode_single_stream(all_xyz, all_feat, self.n_target_tokens + self.n_clutter_tokens, valid_mask=all_mask, pre_idx=m_idx, pre_valid=m_val)
            tok = self.transformer(tok)
            g_feat = tok.amax(dim=1) + 0.5 * tok.mean(dim=1) + geo_vec
            return tok, g_feat

        # Target stream (512 -> 64 FPS anchors)
        t_idx = fps_cache.get("t_idx") if fps_cache is not None else None
        t_tok, _ = self._encode_single_stream(tp_s, tp_s, self.n_target_tokens, valid_mask=None, pre_idx=t_idx)
        t_tok = self.transformer(t_tok)  # (B, 64, D)

        if self.geometry_mode in ("dual_stream", "unit_sphere"):
            has_clut = (clutter_mask > 0.5).any(dim=1)  # (B,)
            if has_clut.any():
                c_idx = fps_cache.get("c_idx") if fps_cache is not None else None
                c_val = fps_cache.get("c_val") if fps_cache is not None else None
                c_tok, c_valid = self._encode_single_stream(cp_s, cp_s, self.n_clutter_tokens, valid_mask=clutter_mask, pre_idx=c_idx, pre_valid=c_val)
                safe_kpm = ~c_valid
                empty_rows = ~has_clut
                if empty_rows.any():
                    safe_kpm = safe_kpm.clone()
                    safe_kpm[empty_rows, 0] = False
                attn_c, _ = self.clutter_cross_attn(t_tok, c_tok, c_tok, key_padding_mask=safe_kpm, need_weights=False)
                row_gate = has_clut.to(t_tok.dtype).view(B, 1, 1) * torch.sigmoid(self.clutter_gate)
                t_tok = self.clutter_norm(t_tok + row_gate * attn_c)
                t_tok = self.clutter_ffn_norm(t_tok + row_gate * self.clutter_ffn(t_tok))

        g_feat = t_tok.amax(dim=1) + 0.5 * t_tok.mean(dim=1) + geo_vec
        return t_tok, g_feat


class BiContactOpenWorldModel(nn.Module):
    """Unified Clutter-Aware Bidirectional 3D Physical World Model (BiContact-OpenWorld).

    Default (`vis_rgb_dim=0`): STRICTLY ZERO-RGB — visually invariant to arbitrary texture/color swaps!
    Ablations (`vis_rgb_dim=24`): Entangled RGB+Force / Color-DR models for rigorous decoupling validation.
    """

    def __init__(
        self,
        act_dim: int = 14,
        phi_dim: int = 5,
        tau_dim: int = 16,
        d_model: int = 384,
        geometry_mode: str = "dual_stream",
        vis_rgb_dim: int = 0,
        n_risk_heads: int = 5,
        vis_num_tokens: int = 65,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.phi_dim = phi_dim
        self.tau_dim = tau_dim
        self.d_model = d_model
        self.geometry_mode = geometry_mode
        self.vis_rgb_dim = vis_rgb_dim
        self.n_risk_heads = n_risk_heads
        self.vis_num_tokens = vis_num_tokens

        nhead = 8 if (d_model % 8 == 0) else 4
        if geometry_mode == "rgb_only_2d":
            assert vis_rgb_dim > 0, "geometry_mode='rgb_only_2d' requires vis_rgb_dim > 0"
            self.encoder = None
            # Capacity-matched (~5.6M total) Pure-2D visual token encoder (ZERO 3D depth / point clouds!)
            self.vis_2d_stem = nn.Sequential(
                nn.Linear(vis_rgb_dim, 640),
                nn.LayerNorm(640),
                nn.GELU(),
                nn.Linear(640, 640),
                nn.LayerNorm(640),
                nn.GELU(),
            )
            self.vis_2d_tok_proj = nn.Linear(640, 4 * d_model)
            self.vis_2d_pos = nn.Parameter(torch.zeros(1, 4, d_model))
            v2d_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
            )
            self.vis_2d_tr = nn.TransformerEncoder(v2d_layer, num_layers=1, enable_nested_tensor=False)
            self.vis_2d_global = nn.Sequential(
                nn.Linear(640, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.sp2d_proj = None
            self.sp2d_pos = None
            self.sp2d_tr = None
            self.sp2d_cls_proj = None
        elif geometry_mode == "spatial_2d_tokens":
            assert vis_rgb_dim > 0, "geometry_mode='spatial_2d_tokens' requires vis_rgb_dim > 0"
            self.encoder = None
            self.vis_2d_stem = None
            self.vis_2d_tok_proj = None
            self.vis_2d_pos = None
            self.vis_2d_tr = None
            self.vis_2d_global = None
            # Iso-parameter (4.86M) & iso-Transformer (2 Pre-LN layers, 64+1 spatial tokens) Spatial-2D encoder!
            # Preserves full 2D spatial patch layout via explicit 2D learnable positional embeddings (ZERO 3D depth!).
            self.sp2d_proj = nn.Sequential(
                nn.LayerNorm(vis_rgb_dim),
                nn.Linear(vis_rgb_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Linear(512, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.sp2d_pos = nn.Parameter(torch.randn(1, vis_num_tokens, d_model) * 0.02)
            sp_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
            )
            self.sp2d_tr = nn.TransformerEncoder(sp_layer, num_layers=2, enable_nested_tensor=False)
            self.sp2d_cls_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
        else:
            self.encoder = OpenWorldGeometryEncoder(
                d_model=d_model, n_target_tokens=64, n_clutter_tokens=32, geometry_mode=geometry_mode
            )
            self.vis_2d_stem = None
            self.vis_2d_tok_proj = None
            self.vis_2d_pos = None
            self.vis_2d_tr = None
            self.vis_2d_global = None
            self.sp2d_proj = None
            self.sp2d_pos = None
            self.sp2d_tr = None
            self.sp2d_cls_proj = None

        self.act_enc = nn.Sequential(
            nn.Linear(act_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=0.05, batch_first=True)
        self.ag_norm = nn.LayerNorm(d_model)
        self.ag_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Optional RGB visual encoder — STRICTLY DISABLED (None) for BiContact Zero-RGB and Pure-2D/Spatial-2D!
        if vis_rgb_dim > 0 and geometry_mode not in ("rgb_only_2d", "spatial_2d_tokens"):
            self.vis_enc = nn.Sequential(
                nn.Linear(vis_rgb_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.vis_fuse = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
        else:
            self.vis_enc = None
            self.vis_fuse = None

        # Head 1: Forward Contact Trace Head (h, phi_5d) -> tau_16d
        self.forward_head = nn.Sequential(
            nn.Linear(d_model + phi_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 160),
            nn.GELU(),
            nn.Linear(160, tau_dim),
        )

        # Head 2: Heteroscedastic Inverse Physics Head (h, tau_16d) -> (phi_mean_5d, phi_logvar_5d)
        self.inverse_trunk = nn.Sequential(
            nn.Linear(d_model + tau_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 160),
            nn.LayerNorm(160),
            nn.GELU(),
        )
        self.inverse_mean = nn.Linear(160, phi_dim)
        self.inverse_logvar = nn.Linear(160, phi_dim)

        # Head 3: Multi-Mode Irreversible Contact Risk Head (h, phi_bel_5d, sig_bel_5d) -> 5 logits
        #   idx 0: risk_any | idx 1: neighbor_disturb | idx 2: target_tip_drop | idx 3: wall_crush | idx 4: collision_stall
        self.risk_head = nn.Sequential(
            nn.Linear(d_model + 2 * phi_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 160),
            nn.GELU(),
            nn.Linear(160, n_risk_heads),
        )

    def _mask_ablation_action(self, action: torch.Tensor) -> torch.Tensor:
        """Close action-vector bypass channels for strict geometric ablations (Codex #2 audit)."""
        if self.geometry_mode == "target_only":
            a = action.clone()
            a[:, 11:13] = 1.0  # remove clutter clearance channels
            return a
        if self.geometry_mode in ("unit_sphere", "rgb_only_2d", "spatial_2d_tokens"):
            a = action.clone()
            a[:, 10:13] = 0.5  # remove absolute metric grasp-width & clutter-clearance channels
            return a
        return action

    def encode(
        self,
        target_pc: torch.Tensor,
        clutter_pc: torch.Tensor,
        clutter_mask: torch.Tensor,
        action: torch.Tensor,
        vis_rgb: Optional[torch.Tensor] = None,
        fps_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        if self.geometry_mode == "rgb_only_2d":
            assert vis_rgb is not None, "vis_rgb required when geometry_mode == 'rgb_only_2d'"
            assert self.vis_2d_stem is not None and self.vis_2d_tok_proj is not None
            assert self.vis_2d_pos is not None and self.vis_2d_tr is not None and self.vis_2d_global is not None
            v0 = self.vis_2d_stem(vis_rgb)
            tok = self.vis_2d_tok_proj(v0).view(v0.shape[0], 4, self.d_model) + self.vis_2d_pos
            tok = self.vis_2d_tr(tok)
            g_feat = tok.amax(dim=1) + 0.5 * tok.mean(dim=1) + self.vis_2d_global(v0)
            act_in = self._mask_ablation_action(action)
            q = self.act_enc(act_in).unsqueeze(1)
            attn_out, _ = self.cross_attn(q, tok, tok, need_weights=False)
            h_attn = self.ag_norm(q + attn_out).squeeze(1)
            return self.ag_fuse(torch.cat([h_attn, g_feat], dim=-1))

        if self.geometry_mode == "spatial_2d_tokens":
            assert vis_rgb is not None and vis_rgb.ndim == 3, "vis_rgb (B, T, C) required for spatial_2d_tokens"
            assert self.sp2d_proj is not None and self.sp2d_pos is not None and self.sp2d_tr is not None and self.sp2d_cls_proj is not None
            tok = self.sp2d_proj(vis_rgb) + self.sp2d_pos[:, : vis_rgb.shape[1], :]
            tok = self.sp2d_tr(tok)
            sp = tok[:, 1:, :]
            g_feat = sp.amax(dim=1) + 0.5 * sp.mean(dim=1) + self.sp2d_cls_proj(tok[:, 0, :])
            act_in = self._mask_ablation_action(action)
            q = self.act_enc(act_in).unsqueeze(1)
            attn_out, _ = self.cross_attn(q, tok, tok, need_weights=False)
            h_attn = self.ag_norm(q + attn_out).squeeze(1)
            return self.ag_fuse(torch.cat([h_attn, g_feat], dim=-1))

        assert self.encoder is not None
        tok, g_feat = self.encoder(target_pc, clutter_pc, clutter_mask, fps_cache=fps_cache)
        act_in = self._mask_ablation_action(action)
        q = self.act_enc(act_in).unsqueeze(1)  # (B, 1, D)
        attn_out, _ = self.cross_attn(q, tok, tok, need_weights=False)
        h_attn = self.ag_norm(q + attn_out).squeeze(1)
        h = self.ag_fuse(torch.cat([h_attn, g_feat], dim=-1))
        if self.vis_enc is not None:
            assert vis_rgb is not None, "vis_rgb required when vis_rgb_dim > 0"
            hv = self.vis_enc(vis_rgb)
            h = self.vis_fuse(torch.cat([h, hv], dim=-1))
        return h

    def forward_all(
        self,
        target_pc: torch.Tensor,
        clutter_pc: torch.Tensor,
        clutter_mask: torch.Tensor,
        action: torch.Tensor,
        phi_true: torch.Tensor,
        tau_obs: torch.Tensor,
        phi_bel: torch.Tensor,
        sig_bel: torch.Tensor,
        vis_rgb: Optional[torch.Tensor] = None,
        fps_cache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        h = self.encode(target_pc, clutter_pc, clutter_mask, action, vis_rgb=vis_rgb, fps_cache=fps_cache)
        tau_pred = self.forward_head(torch.cat([h, phi_true], dim=-1))
        z_inv = self.inverse_trunk(torch.cat([h, tau_obs], dim=-1))
        phi_mean = torch.sigmoid(self.inverse_mean(z_inv)) * 1.1 - 0.05
        phi_logvar = torch.clamp(self.inverse_logvar(z_inv), min=-6.2, max=0.5)
        risk_logits = self.risk_head(torch.cat([h, phi_bel, sig_bel], dim=-1))  # (B, 5)
        return {
            "tau_pred": tau_pred,
            "phi_mean": phi_mean,
            "phi_logvar": phi_logvar,
            "risk_logits": risk_logits,
            "risk_logit": risk_logits[:, 0],
        }

    def infer_inverse(
        self,
        target_pc: torch.Tensor,
        clutter_pc: torch.Tensor,
        clutter_mask: torch.Tensor,
        action: torch.Tensor,
        tau_obs: torch.Tensor,
        vis_rgb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Infer heteroscedastic physical posterior (phi_mean, phi_std) from a real observed contact trace."""
        h = self.encode(target_pc, clutter_pc, clutter_mask, action, vis_rgb=vis_rgb)
        z_inv = self.inverse_trunk(torch.cat([h, tau_obs], dim=-1))
        phi_mean = torch.sigmoid(self.inverse_mean(z_inv)) * 1.1 - 0.05
        phi_logvar = torch.clamp(self.inverse_logvar(z_inv), min=-6.2, max=0.5)
        return phi_mean, torch.exp(0.5 * phi_logvar)

    def predict_risk(
        self,
        target_pc: torch.Tensor,
        clutter_pc: torch.Tensor,
        clutter_mask: torch.Tensor,
        action: torch.Tensor,
        phi_bel: torch.Tensor,
        sig_bel: torch.Tensor,
        vis_rgb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict 5-D multi-mode contact risk logits [any, neighbor, tip_drop, crush, stall]."""
        h = self.encode(target_pc, clutter_pc, clutter_mask, action, vis_rgb=vis_rgb)
        return self.risk_head(torch.cat([h, phi_bel, sig_bel], dim=-1))

    def predict_forward(
        self,
        target_pc: torch.Tensor,
        clutter_pc: torch.Tensor,
        clutter_mask: torch.Tensor,
        action: torch.Tensor,
        phi: torch.Tensor,
        vis_rgb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict 16-D observable contact trace tau given belief sample phi."""
        h = self.encode(target_pc, clutter_pc, clutter_mask, action, vis_rgb=vis_rgb)
        return self.forward_head(torch.cat([h, phi], dim=-1))


def compute_openworld_multitask_loss(
    out: Dict[str, torch.Tensor],
    phi_true: torch.Tensor,
    active_mask: torch.Tensor,
    tau_obs: torch.Tensor,
    risk_targets_5d: torch.Tensor,
    pos_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-task FP32 loss: Forward SmoothL1 + Masked beta-NLL + 5-Mode Multi-Label Risk BCE."""
    tau_pred = out["tau_pred"].float()
    phi_mean = out["phi_mean"].float()
    phi_logvar = out["phi_logvar"].float()
    risk_logits = out["risk_logits"].float()

    loss_fwd = F.smooth_l1_loss(tau_pred, tau_obs.float(), beta=0.04)

    inv_var = torch.exp(-phi_logvar)
    # Outlier-safe Huber-bounded sq_err + clamped NLL prevents single-rollout Transformer gradient spikes!
    err = (phi_true.float() - phi_mean).abs()
    huber_sq = torch.where(err < 0.35, err * err, 0.70 * err - 0.1225)
    nll = (0.5 * (huber_sq * inv_var + phi_logvar)).clamp(min=-4.0, max=10.0)
    beta_w = torch.exp(0.25 * phi_logvar).detach()
    am = active_mask.float()
    masked_nll = (beta_w * nll * am).sum() / (am.sum() + 1e-6)

    if pos_weights is None:
        pos_weights = torch.tensor([1.8, 2.8, 2.4, 3.2, 3.2], device=risk_logits.device, dtype=torch.float32)
    else:
        pos_weights = pos_weights.to(device=risk_logits.device, dtype=torch.float32)

    # Weight union risk_any (idx 0) at 1.0 and each individual failure mode (idx 1..4) at 0.35
    per_elem = F.binary_cross_entropy_with_logits(
        risk_logits, risk_targets_5d.float(), pos_weight=pos_weights, reduction="none"
    )
    mode_w = torch.tensor([1.0, 0.35, 0.35, 0.35, 0.35], device=risk_logits.device, dtype=torch.float32)
    loss_risk = (per_elem * mode_w).mean()

    total = 2.2 * loss_fwd + 1.0 * masked_nll + 1.4 * loss_risk
    return total, {
        "loss_total": float(total.item()),
        "loss_fwd": float(loss_fwd.item()),
        "loss_inv": float(masked_nll.item()),
        "loss_risk": float(loss_risk.item()),
    }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
