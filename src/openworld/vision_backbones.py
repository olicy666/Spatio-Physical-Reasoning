"""Offline Pretrained Vision Backbones (DINOv2 ViT-L/14-reg4 & ResNet-50) + Pre-Encoder Pixel DR.

Strictly offline-loaded from local cache on hznu-server (zero internet calls):
  - DINOv2 ViT-L/14 with 4 registers (`dinov2_vitl14_reg4_pretrain.pth`, frozen):
      Outputs 2048-D feature = concat([CLS (1024), patch-token mean (1024)])
  - ResNet-50 (`resnet50-11ad3fa6.pth`, frozen):
      Outputs 2048-D global average-pooled feature
  - Pre-encoder Pixel Domain Randomization (`apply_pixel_dr_u8`):
      Applies realistic ColorJitter (brightness/contrast/saturation/hue) + random grayscale +
      mild sensor noise directly on raw 224x224 uint8 RGB BEFORE ImageNet normalization & encoding!
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_HUB_ROOT = Path("/home/xfy/.cache/torch/hub")
DEFAULT_DINOV2_REPO = DEFAULT_HUB_ROOT / "facebookresearch_dinov2_main"
DEFAULT_DINOV2_CKPT = DEFAULT_HUB_ROOT / "checkpoints" / "dinov2_vitl14_reg4_pretrain.pth"
DEFAULT_RESNET50_CKPT = DEFAULT_HUB_ROOT / "checkpoints" / "resnet50-11ad3fa6.pth"


def apply_pixel_dr_u8(rgb_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply pre-encoder photometric Domain Randomization directly on a 224x224 uint8 RGB image."""
    im = Image.fromarray(rgb_u8, mode="RGB")
    # Strong realistic ColorJitter (applied in random order)
    b_fac = float(rng.uniform(0.62, 1.38))
    c_fac = float(rng.uniform(0.62, 1.38))
    s_fac = float(rng.uniform(0.58, 1.42))
    h_fac = float(rng.uniform(-0.14, 0.14))
    ops = [
        lambda x: TF.adjust_brightness(x, b_fac),
        lambda x: TF.adjust_contrast(x, c_fac),
        lambda x: TF.adjust_saturation(x, s_fac),
        lambda x: TF.adjust_hue(x, h_fac),
    ]
    for idx in rng.permutation(len(ops)):
        im = ops[int(idx)](im)
    if rng.random() < 0.15:
        im = TF.rgb_to_grayscale(im, num_output_channels=3)
    arr = np.asarray(im, dtype=np.float32)
    # Mild realistic camera sensor noise
    sigma = float(rng.uniform(0.0, 4.5))
    if sigma > 0.2:
        arr = arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


class FrozenDINOv2ViTL14(nn.Module):
    """Frozen pretrained DINOv2 ViT-L/14-reg4 returning 2048-D [CLS || patch_mean] features."""

    def __init__(
        self,
        repo_dir: Path = DEFAULT_DINOV2_REPO,
        ckpt_path: Path = DEFAULT_DINOV2_CKPT,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__()
        self.device = device
        self.out_dim = 2048
        backbone = torch.hub.load(str(repo_dir), "dinov2_vitl14_reg", source="local", pretrained=False)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        backbone.load_state_dict(sd, strict=True)
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
        self.backbone = backbone.to(device)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def encode_u8_batch(self, imgs_u8: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Encode (N, H, W, 3) uint8 RGB array -> (N, 2048) float16 features."""
        N = len(imgs_u8)
        out = np.empty((N, self.out_dim), dtype=np.float16)
        use_amp = (self.device.type == "cuda")
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            x = torch.from_numpy(imgs_u8[s:e]).to(self.device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            if x.shape[-2:] != (224, 224):
                x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - self.mean) / self.std
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                res = self.backbone.forward_features(x)
                cls_tok = res["x_norm_clstoken"]             # (B, 1024)
                patch_mean = res["x_norm_patchtokens"].mean(dim=1)  # (B, 1024)
                feat = torch.cat([cls_tok, patch_mean], dim=-1)     # (B, 2048)
            out[s:e] = feat.float().cpu().numpy().astype(np.float16)
        return out

    @torch.no_grad()
    def encode_spatial_grid_u8_batch(self, imgs_u8: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Encode (N, H, W, 3) uint8 RGB -> (N, 65, 1024) fp16: [CLS (1) || 8x8 spatial patch grid (64)].

        Preserves full 2D spatial layout (16x16 patch grid pooled 2x2 -> 8x8 = 64 spatial tokens,
        matching BiContact's 64 target point tokens 1:1) without global average pooling!
        """
        N = len(imgs_u8)
        out = np.empty((N, 65, 1024), dtype=np.float16)
        use_amp = (self.device.type == "cuda")
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            x = torch.from_numpy(imgs_u8[s:e]).to(self.device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            if x.shape[-2:] != (224, 224):
                x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - self.mean) / self.std
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                res = self.backbone.forward_features(x)
                cls_tok = res["x_norm_clstoken"].unsqueeze(1)                    # (B, 1, 1024)
                pt = res["x_norm_patchtokens"]                                   # (B, 256, 1024)
                B_cur = pt.shape[0]
                grid = pt.transpose(1, 2).reshape(B_cur, 1024, 16, 16)           # (B, 1024, 16, 16)
                grid8 = torch.nn.functional.avg_pool2d(grid, kernel_size=2, stride=2)  # (B, 1024, 8, 8)
                tok64 = grid8.flatten(2).transpose(1, 2)                         # (B, 64, 1024)
                tok65 = torch.cat([cls_tok, tok64], dim=1)                       # (B, 65, 1024)
            out[s:e] = tok65.float().cpu().numpy().astype(np.float16)
        return out


def apply_gpu_pixel_dr(x_01: torch.Tensor) -> torch.Tensor:
    """Fast batched GPU pre-encoder Pixel-DR on (B, 3, H, W) float tensors in [0, 1]."""
    B = x_01.shape[0]
    dev = x_01.device
    dt = x_01.dtype
    x = x_01
    # Apply DR to 75% of images per batch (matching offline 25% clean / 75% Pixel-DR ratio!)
    do_dr = (torch.rand((B, 1, 1, 1), device=dev) < 0.75).to(dt)
    # Brightness & contrast jitter
    b_fac = 1.0 + do_dr * (torch.empty((B, 1, 1, 1), device=dev, dtype=dt).uniform_(-0.36, 0.36))
    c_fac = 1.0 + do_dr * (torch.empty((B, 1, 1, 1), device=dev, dtype=dt).uniform_(-0.36, 0.36))
    s_fac = 1.0 + do_dr * (torch.empty((B, 1, 1, 1), device=dev, dtype=dt).uniform_(-0.40, 0.40))
    # Per-channel color balance jitter (approximates hue/color cast shifts)
    rgb_scale = 1.0 + do_dr * torch.empty((B, 3, 1, 1), device=dev, dtype=dt).uniform_(-0.18, 0.18)
    x = x * b_fac
    mean_hw = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean_hw) * c_fac + mean_hw
    gray = x.mean(dim=1, keepdim=True)
    x = (x - gray) * s_fac + gray
    x = x * rgb_scale
    # Random grayscale (15% of DR samples)
    do_gray = (torch.rand((B, 1, 1, 1), device=dev) < 0.15).to(dt) * do_dr
    x = x * (1.0 - do_gray) + x.mean(dim=1, keepdim=True) * do_gray
    # Mild sensor noise
    sigma = do_dr * torch.empty((B, 1, 1, 1), device=dev, dtype=dt).uniform_(0.0, 4.5 / 255.0)
    x = x + torch.randn_like(x) * sigma
    return x.clamp(0.0, 1.0)


class TrainableDINOv2Last2Spatial(nn.Module):
    """DINOv2 ViT-L/14-reg4 with blocks[0..21] frozen and last 2 Transformer blocks + norm UNFROZEN!

    Outputs (B, 65, 1024) = [CLS || 8x8 spatial patch grid] for end-to-end Spatial-2D training.
    """

    def __init__(
        self,
        repo_dir: Path = DEFAULT_DINOV2_REPO,
        ckpt_path: Path = DEFAULT_DINOV2_CKPT,
        unfreeze_last_k: int = 2,
    ):
        super().__init__()
        backbone = torch.hub.load(str(repo_dir), "dinov2_vitl14_reg", source="local", pretrained=False)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        backbone.load_state_dict(sd, strict=True)
        for p in backbone.parameters():
            p.requires_grad_(False)
        n_blocks = len(backbone.blocks)
        self.freeze_until = n_blocks - unfreeze_last_k
        for blk in backbone.blocks[self.freeze_until :]:
            for p in blk.parameters():
                p.requires_grad_(True)
        for p in backbone.norm.parameters():
            p.requires_grad_(True)
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen prefix in eval mode (no dropout noise in frozen layers)
        self.backbone.patch_embed.eval()
        for blk in self.backbone.blocks[: self.freeze_until]:
            blk.eval()
        return self

    def forward(self, x_u8_or_01: torch.Tensor, apply_dr: bool = False) -> torch.Tensor:
        x = x_u8_or_01
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()
        if apply_dr and self.training:
            x = apply_gpu_pixel_dr(x)
        x = (x - self.mean) / self.std

        with torch.no_grad():
            h = self.backbone.prepare_tokens_with_masks(x)
            for blk in self.backbone.blocks[: self.freeze_until]:
                h = blk(h)
        h = h.detach()
        for blk in self.backbone.blocks[self.freeze_until :]:
            h = blk(h)
        h = self.backbone.norm(h)
        n_reg = getattr(self.backbone, "num_register_tokens", 4)
        cls_tok = h[:, 0:1, :]                        # (B, 1, 1024)
        pt = h[:, 1 + n_reg :, :]                     # (B, 256, 1024)
        B_cur = pt.shape[0]
        grid = pt.transpose(1, 2).reshape(B_cur, 1024, 16, 16)
        grid8 = torch.nn.functional.avg_pool2d(grid, kernel_size=2, stride=2)
        tok64 = grid8.flatten(2).transpose(1, 2)      # (B, 64, 1024)
        return torch.cat([cls_tok, tok64], dim=1)     # (B, 65, 1024)


class TrainableResNet50Stage34Spatial(nn.Module):
    """ResNet-50 with stem+layer1+layer2 frozen and Stage 3 + Stage 4 UNFROZEN (no global avgpool!).

    Outputs (B, 50, 2048) = [global_avgpool (1) || 7x7 spatial feature grid (49)].
    """

    def __init__(self, ckpt_path: Path = DEFAULT_RESNET50_CKPT):
        super().__init__()
        net = torchvision.models.resnet50(weights=None)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        net.load_state_dict(sd, strict=True)
        net.fc = nn.Identity()
        for p in net.parameters():
            p.requires_grad_(False)
        for mod in (net.layer3, net.layer4):
            for p in mod.parameters():
                p.requires_grad_(True)
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen early BN layers in eval mode so running stats stay stable
        self.net.bn1.eval()
        self.net.layer1.eval()
        self.net.layer2.eval()
        return self

    def forward(self, x_u8_or_01: torch.Tensor, apply_dr: bool = False) -> torch.Tensor:
        x = x_u8_or_01
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        else:
            x = x.float()
        if apply_dr and self.training:
            x = apply_gpu_pixel_dr(x)
        x = (x - self.mean) / self.std

        with torch.no_grad():
            h = self.net.conv1(x)
            h = self.net.bn1(h)
            h = self.net.relu(h)
            h = self.net.maxpool(h)
            h = self.net.layer1(h)
            h = self.net.layer2(h)
        h = h.detach()
        h = self.net.layer3(h)
        h = self.net.layer4(h)                       # (B, 2048, 7, 7)
        g_tok = h.mean(dim=(2, 3)).unsqueeze(1)      # (B, 1, 2048)
        sp_tok = h.flatten(2).transpose(1, 2)        # (B, 49, 2048)
        return torch.cat([g_tok, sp_tok], dim=1)     # (B, 50, 2048)


class FrozenResNet50(nn.Module):
    """Frozen pretrained ResNet-50 returning 2048-D avgpool features."""

    def __init__(
        self,
        ckpt_path: Path = DEFAULT_RESNET50_CKPT,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__()
        self.device = device
        self.out_dim = 2048
        net = torchvision.models.resnet50(weights=None)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        net.load_state_dict(sd, strict=True)
        net.fc = nn.Identity()
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        self.backbone = net.to(device)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def encode_u8_batch(self, imgs_u8: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Encode (N, H, W, 3) uint8 RGB array -> (N, 2048) float16 features."""
        N = len(imgs_u8)
        out = np.empty((N, self.out_dim), dtype=np.float16)
        use_amp = (self.device.type == "cuda")
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            x = torch.from_numpy(imgs_u8[s:e]).to(self.device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            if x.shape[-2:] != (224, 224):
                x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - self.mean) / self.std
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                feat = self.backbone(x)  # (B, 2048)
            out[s:e] = feat.float().cpu().numpy().astype(np.float16)
        return out
