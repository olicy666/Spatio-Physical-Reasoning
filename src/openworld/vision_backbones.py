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
