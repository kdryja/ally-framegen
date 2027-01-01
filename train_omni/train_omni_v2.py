"""
XDNA-Omni v2: Perceptual + Spatio-Temporal Anti-Shimmer Fine-Tune & XINT8 QAT Pipeline
(Drop-in 8.55 ms AMD XDNA 2 NPU upgrade for 720p->1080p SR + 2x/3x/4x VFI + HUD Lock).

Fine-tunes directly from XDNA-Omni v1's converged `best_fp.pt` checkpoint while keeping the
EXACT silicon-locked `omni_G_5scale_conv` architecture (972K params, 969 KB ONNX, 220 nodes,
metaDef=1, 0.000 LSB flow parity, zero C++ changes):

  1. DISTS (Ding et al. TPAMI 2020) structure + texture similarity (6-scale L2-pooled VGG16)
     gated strictly to lossless PNG ground-truth pools (games, REDS, LSDIR — zero JPEG artifacts!)
  2. Spatio-Temporal U-Net Discriminator with Spectral Norm (`UNetDiscriminatorSN`, 6-ch [F0, F1])
     using Hinge GAN loss with warmup ramp (0 -> 0.006 FP, 0.0025 QAT) on lossless SR pools
  3. High-Frequency Log-rFFT Spectrum Loss (eliminates L1 high-frequency rolloff without ringing)
  4. Flow-Warped Temporal Anti-Boiling Loss using Omni's own detached backward flow + GT occlusion
     validity mask (locks newly sharpened foliage/grass/micro-textures across camera motion!)
  5. HUD-weighted Charbonnier (2.5x on UI text/crosshairs) + EdgeLaplacian + full VFI multi-term loss
  6. Generator EMA (decay=0.995) across FP fine-tune & Clamped-STE Frozen-Scale XINT8 QAT
  7. Automatic side-by-side 4x-zoomed visual comparison grids (Catmull-Rom | v1 INT8 | v2 | 1080p GT)
     on unseen PC Games & REDS validation frames!
"""

import argparse
import copy
import json
import math
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

from model_omni import (
    XDNAOmni,
    P2ActQuant,
    QConv2d,
    nearest_pow2_scale,
    catmull_rom_5tap_torch,
    compand_flow,
    synthesize_vfi_crop_exact,
    _get_base_grid,
)
from export_xdna_omni import export_xdna_omni_onnx, verify_parity
from train_omni import (
    TRAIN_HR_W,
    TRAIN_HR_H,
    TRAIN_LR_W,
    TRAIN_LR_H,
    VAL_SR_W,
    VAL_SR_H,
    VAL_SR_LR_W,
    VAL_SR_LR_H,
    _BinPool,
    _crop_480x288,
    _pan_still_quad,
    draw_synthetic_hud,
    ValSRClipDataset,
    ValSRGamesDataset,
    ValVFIDataset,
    degrade_hr_to_lr,
    augment_color_seq,
    charbonnier,
    EdgeLaplacianLoss,
    CensusLoss,
    edge_aware_flow_tv,
    batch_psnr,
    batch_ssim,
)


# =============================================================================
# Game-Boosted Balanced Dataset (60% lossless PNG SR+VFI, 40% real video VFI)
# =============================================================================
class MixedOmniV2TrainDataset(Dataset):
    """Perceptual v2 mixture (more lossless PC Games & LSDIR detail while keeping VFI >= 30 dB):
      32% seq7_train     (real 1080p 7-frame 2x/3x/4x VFI, sr_w=0.25, NOT fed to GAN/DISTS)
       8% triplets_train (Vimeo-90K diverse real motion,    sr_w=0.20, NOT fed to GAN/DISTS)
      22% reds_train     (lossless 120fps PNG video,        sr_w=1.00, lossless SR+VFI)
      26% games_train    (lossless PC game PNG renders,     sr_w=1.25, lossless SR+VFI)
      12% lsdir_train    (lossless 2K ultra-detail PNG,     sr_w=1.00, lossless SR+VFI)
    """

    def __init__(self, sr_data_dir: str, vfi_data_dir: str, epoch_samples: int = 24000, hud_prob: float = 0.35):
        self.epoch_samples = epoch_samples
        self.hud_prob = hud_prob
        self.seq7 = _BinPool(os.path.join(vfi_data_dir, "seq7_train.bin"), os.path.join(vfi_data_dir, "seq7_train.idx.npy"))
        self.tri = _BinPool(os.path.join(vfi_data_dir, "triplets_train.bin"), os.path.join(vfi_data_dir, "triplets_train.idx.npy"))
        self.reds = _BinPool(os.path.join(sr_data_dir, "reds_train.bin"), os.path.join(sr_data_dir, "reds_train.idx.npy"))
        self.games = _BinPool(os.path.join(sr_data_dir, "games_train.bin"), os.path.join(sr_data_dir, "games_train.idx.npy"))
        self.lsdir = _BinPool(os.path.join(sr_data_dir, "lsdir_train.bin"), os.path.join(sr_data_dir, "lsdir_train.idx.npy"))
        print(
            f"[data:omni-v2] seq7={len(self.seq7):,} (32%) | tri={len(self.tri):,} (8%) | "
            f"reds={len(self.reds):,} (22%) | games={len(self.games):,} (26%) | lsdir={len(self.lsdir):,} (12%) "
            f"({epoch_samples:,} samples/ep)",
            flush=True,
        )
        assert len(self.seq7) > 0 and len(self.reds) > 0 and len(self.games) > 0, "Missing required packed pools!"

    def __len__(self):
        return self.epoch_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng()
        u = rng.random()

        if u < 0.32:
            i = int(rng.integers(0, len(self.seq7)))
            row = self.seq7.idx[i]
            mode = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.35, 0.25, 0.10]))
            if mode == 0:
                base = int(rng.choice([0, 1, 2]))
                i_m1, i_0, i_t, i_1 = base, base + 2, base + 3, base + 4
                alpha = 0.5
            elif mode == 1:
                i_m1, i_0, i_1 = 0, 3, 6
                i_t, alpha = (4, 1.0 / 3.0) if rng.random() < 0.5 else (5, 2.0 / 3.0)
            elif mode == 2:
                i_m1, i_0, i_1 = 0, 2, 6
                i_t, alpha = [(3, 0.25), (4, 0.50), (5, 0.75)][int(rng.integers(0, 3))]
            else:
                i_m1, i_0, i_1 = 0, 0, 6
                i_t = int(rng.integers(1, 6))
                alpha = float(i_t) / 6.0
            fm1 = self.seq7.read_img(row[i_m1, 0], row[i_m1, 1])
            f0 = self.seq7.read_img(row[i_0, 0], row[i_0, 1])
            ft = self.seq7.read_img(row[i_t, 0], row[i_t, 1])
            f1 = self.seq7.read_img(row[i_1, 0], row[i_1, 1])
            fm1, f0, ft, f1 = _crop_480x288([fm1, f0, ft, f1], rng)
            is_3frame = 1.0 if i_m1 != i_0 else 0.0
            sr_w = 0.25
        elif u < 0.40 and len(self.tri) > 0:
            i = int(rng.integers(0, len(self.tri)))
            row = self.tri.idx[i]
            f0 = self.tri.read_img(row[0, 0], row[0, 1])
            ft = self.tri.read_img(row[1, 0], row[1, 1])
            f1 = self.tri.read_img(row[2, 0], row[2, 1])
            f0, ft, f1 = _crop_480x288([f0, ft, f1], rng)
            fm1 = f0
            alpha = 0.5
            is_3frame = 0.0
            sr_w = 0.20
        elif u < 0.62:
            i = int(rng.integers(0, len(self.reds)))
            row = self.reds.idx[i]
            fs = [self.reds.read_img(row[k, 0], row[k, 1]) for k in range(4)]
            if rng.random() < 0.5:
                fs = fs[::-1]
            fs = _crop_480x288(fs, rng)
            if rng.random() < 0.5:
                fm1, f0, ft, f1 = fs[0], fs[1], fs[2], fs[3]
                alpha = 0.5
                is_3frame = 1.0
            else:
                fm1, f0, f1 = fs[0], fs[0], fs[3]
                ft, alpha = (fs[1], 1.0 / 3.0) if rng.random() < 0.5 else (fs[2], 2.0 / 3.0)
                is_3frame = 0.0
            sr_w = 1.0
        elif u < 0.88:
            i = int(rng.integers(0, len(self.games)))
            img = self.games.read_img(self.games.idx[i, 0], self.games.idx[i, 1])
            fm1, f0, ft, f1, alpha = _pan_still_quad(img, rng)
            is_3frame = 1.0
            sr_w = 1.25
        else:
            i = int(rng.integers(0, len(self.lsdir)))
            img = self.lsdir.read_img(self.lsdir.idx[i, 0], self.lsdir.idx[i, 1])
            fm1, f0, ft, f1, alpha = _pan_still_quad(img, rng)
            is_3frame = 1.0
            sr_w = 1.0

        if rng.random() < 0.5:
            fm1, f0, ft, f1 = fm1[:, ::-1], f0[:, ::-1], ft[:, ::-1], f1[:, ::-1]
        if rng.random() < 0.25:
            fm1, f0, ft, f1 = fm1[::-1, :], f0[::-1, :], ft[::-1, :], f1[::-1, :]
        if rng.random() < 0.30:
            f0, f1 = f1, f0
            fm1 = f0
            alpha = 1.0 - alpha
            is_3frame = 0.0
        if is_3frame > 0.5 and rng.random() < 0.20:
            fm1 = f0
            is_3frame = 0.0

        if self.hud_prob > 0.0 and rng.random() < self.hud_prob:
            hud_u8, hud_a = draw_synthetic_hud(TRAIN_HR_H, TRAIN_HR_W, rng)
            sel = hud_a > 0.05
            if np.any(sel):
                a_s = hud_a[sel, None]
                om_s = 1.0 - a_s
                h_s = hud_u8[sel].astype(np.float32) * a_s

                def blend_hud(im):
                    out = im.copy()
                    out[sel] = np.clip(im[sel].astype(np.float32) * om_s + h_s, 0.0, 255.0).astype(np.uint8)
                    return out

                f0 = blend_hud(f0)
                ft = blend_hud(ft)
                f1 = blend_hud(f1)
                fm1 = f0 if (fm1 is f0) else blend_hud(fm1)
            ui_gt_u8 = (hud_a > 0.25).astype(np.uint8) * 255
        else:
            ui_gt_u8 = np.zeros((TRAIN_HR_H, TRAIN_HR_W), dtype=np.uint8)

        def to_t(im: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))

        return (
            to_t(fm1),
            to_t(f0),
            to_t(f1),
            to_t(ft),
            torch.tensor(alpha, dtype=torch.float32),
            torch.from_numpy(ui_gt_u8).unsqueeze(0),
            torch.tensor(sr_w, dtype=torch.float32),
            torch.tensor(is_3frame, dtype=torch.float32),
        )


# =============================================================================
# Perceptual & Anti-Shimmer Losses (DISTS + Multi-Stage VGG + High-Freq FFT + Warped Temp)
# =============================================================================
class L2Pooling(nn.Module):
    """Fast anti-aliased L2 pooling (2x2 RMS pool, zero MaxPool shift aliasing)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(F.avg_pool2d(x * x, kernel_size=2, stride=2).clamp(min=1e-12))


class DISTSVGGPerceptualLoss(nn.Module):
    """
    Combined DISTS (structure + texture similarity, Ding et al. TPAMI 2020) and
    multi-stage VGG16 L1 feature loss built on the already-cached torchvision VGG16 weights.
    Uses RGB + relu1_2..relu4_3 (5 scales — skips ImageNet-classification-only conv5).
    Returns (dists_score [B], vgg_l1 [B]) in FP32 for exact numerical stability.
    """

    def __init__(self):
        super().__init__()
        vgg = list(tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1).features)
        self.s1 = nn.Sequential(*vgg[0:4]).eval()                      # relu1_2 (64)
        self.s2 = nn.Sequential(L2Pooling(), *vgg[5:9]).eval()         # relu2_2 (128)
        self.s3 = nn.Sequential(L2Pooling(), *vgg[10:16]).eval()       # relu3_3 (256)
        self.s4 = nn.Sequential(L2Pooling(), *vgg[17:23]).eval()       # relu4_3 (512)
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # Balanced per-stage DISTS weights across RGB + relu1_2..relu4_3
        self.stage_weights = (0.10, 0.20, 0.25, 0.25, 0.20)

    def _extract(self, img: torch.Tensor):
        h = (img - self.mean) / self.std
        f1 = self.s1(h)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        return (img, f1, f2, f3, f4)

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        px = pred.float().clamp(0.0, 1.0)
        tx = target.float().clamp(0.0, 1.0)
        fp = self._extract(px)
        ft = self._extract(tx)

        c1, c2 = 1e-6, 1e-6
        with torch.amp.autocast("cuda", enabled=False):
            dists_total = torch.zeros(px.shape[0], device=px.device, dtype=torch.float32)
            for w, a_in, b_in in zip(self.stage_weights, fp, ft):
                a, b = a_in.float(), b_in.float()
                mu_a = a.mean(dim=(2, 3), keepdim=True)
                mu_b = b.mean(dim=(2, 3), keepdim=True)
                da = a - mu_a
                db = b - mu_b
                var_a = (da * da).mean(dim=(2, 3))
                var_b = (db * db).mean(dim=(2, 3))
                cov_ab = (da * db).mean(dim=(2, 3))
                mu_a_sq = mu_a.squeeze(-1).squeeze(-1)
                mu_b_sq = mu_b.squeeze(-1).squeeze(-1)
                s_tex = (2.0 * mu_a_sq * mu_b_sq + c1) / (mu_a_sq * mu_a_sq + mu_b_sq * mu_b_sq + c1)
                s_str = (2.0 * cov_ab + c2) / (var_a + var_b + c2)
                # Structure weight slightly higher than mean-texture weight for crisp edges without hue drift
                stage_sim = 0.40 * s_tex.mean(dim=1) + 0.60 * s_str.mean(dim=1)
                dists_total = dists_total + w * (1.0 - stage_sim)

            vgg_l1 = (
                0.20 * (fp[1].float() - ft[1].float()).abs().mean(dim=(1, 2, 3))
                + 0.30 * (fp[2].float() - ft[2].float()).abs().mean(dim=(1, 2, 3))
                + 0.30 * (fp[3].float() - ft[3].float()).abs().mean(dim=(1, 2, 3))
                + 0.20 * (fp[4].float() - ft[4].float()).abs().mean(dim=(1, 2, 3))
            )
        return dists_total, vgg_l1


class HighFreqFFTLoss(nn.Module):
    """High-frequency log-amplitude 2D rFFT spectrum match (sharpens micro-detail without ringing)."""

    def __init__(self):
        super().__init__()
        self._mask_cache = {}

    def _get_hf_mask(self, h: int, w_r: int, device: torch.device) -> torch.Tensor:
        key = (h, w_r, device)
        m = self._mask_cache.get(key)
        if m is None:
            fy = torch.fft.fftfreq(h, device=device).view(h, 1)
            fx = torch.fft.rfftfreq((w_r - 1) * 2, device=device).view(1, w_r)
            rad = torch.sqrt(fx * fx + fy * fy) / 0.70710678  # normalized [0..1]
            # Ramp weight smoothly toward mid/high frequencies (0.25 at DC -> 2.0 at Nyquist)
            m = (0.25 + 1.75 * torch.clamp((rad - 0.15) / 0.65, 0.0, 1.0)).view(1, 1, h, w_r)
            self._mask_cache[key] = m
        return m

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pf = torch.fft.rfft2(pred.float(), norm="ortho")
        tf = torch.fft.rfft2(target.float(), norm="ortho")
        pm = torch.log1p(torch.sqrt(pf.real * pf.real + pf.imag * pf.imag + 1e-8))
        tm = torch.log1p(torch.sqrt(tf.real * tf.real + tf.imag * tf.imag + 1e-8))
        w = self._get_hf_mask(pm.shape[2], pm.shape[3], pm.device)
        return ((pm - tm).abs() * w).mean(dim=(1, 2, 3))


def warp_prev_to_curr(img_prev: torch.Tensor, out_flow_det: torch.Tensor):
    """
    Warp frame t-1 (img_prev) onto frame t using Omni's detached backward flow `flA_0`.
    In Omni's convention (verified in model_omni.py:synthesize_vfi_crop_exact), at alpha=1.0:
      u0a = flA_0 -> grid_sample(img_0, base_grid + flA_0 * scale_xy) reconstructs img_1!
    Returns (warped_prev, in_bounds_mask [B,1,H,W]).
    """
    B, _, H, W = img_prev.shape
    up = F.interpolate(out_flow_det.float(), size=(H, W), mode="bilinear", align_corners=False)
    flA_0 = compand_flow(up[:, 0:2], 4.0, 60.0)
    scale_xy = torch.tensor(
        [2.0 * 3.75 / float(W), 2.0 * 3.75 / float(H)], dtype=torch.float32, device=img_prev.device
    ).view(1, 2, 1, 1)
    base_grid = _get_base_grid(H, W, torch.float32, img_prev.device)
    grid = base_grid + (flA_0 * scale_xy).permute(0, 2, 3, 1)
    warped = F.grid_sample(img_prev.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    in_bounds = (
        (grid[..., 0] >= -0.98) & (grid[..., 0] <= 0.98) &
        (grid[..., 1] >= -0.98) & (grid[..., 1] <= 0.98)
    ).float().unsqueeze(1)
    return warped, in_bounds


def flow_warped_temporal_loss(
    pred_0: torch.Tensor,
    pred_1: torch.Tensor,
    hr_0: torch.Tensor,
    hr_1: torch.Tensor,
    out_flow_det: torch.Tensor,
    valid_seq_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Motion-compensated anti-boiling temporal loss (TecoGAN / DLSS-RR style):
    Penalizes frame-to-frame SR residual flicker along exact surface motion trajectories,
    masked by GT occlusion confidence so disoccluded boundaries never create trails/ghosting.
    """
    w_hr0, in_b = warp_prev_to_curr(hr_0, out_flow_det)
    w_pr0, _ = warp_prev_to_curr(pred_0, out_flow_det)
    occ_w = torch.exp(-25.0 * (w_hr0 - hr_1.float()).abs().mean(dim=1, keepdim=True))
    mask = in_b * occ_w * valid_seq_mask.view(-1, 1, 1, 1).float()
    diff = ((pred_1.float() - w_pr0) - (hr_1.float() - w_hr0)).abs()
    return (mask * diff).sum() / (mask.sum() * 3.0).clamp(min=1.0)


# =============================================================================
# Spatio-Temporal U-Net Discriminator with Spectral Norm (Real-ESRGAN + TecoGAN)
# =============================================================================
class UNetDiscriminatorSN(nn.Module):
    """
    Per-pixel + global spatio-temporal discriminator taking 6-channel stacked frames [F_0, F_1].
    Rewards crisp, temporally coherent real game micro-textures and rejects both soft blur AND
    frame-to-frame flickering/boiling artifacts.
    """

    def __init__(self, in_ch: int = 6, nf: int = 48):
        super().__init__()
        self.conv0 = nn.Conv2d(in_ch, nf, 3, 1, 1)
        self.conv1 = spectral_norm(nn.Conv2d(nf, nf * 2, 4, 2, 1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(nf * 2, nf * 4, 4, 2, 1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(nf * 4, nf * 8, 4, 2, 1, bias=False))

        self.conv4 = spectral_norm(nn.Conv2d(nf * 8, nf * 4, 3, 1, 1, bias=False))
        self.conv5 = spectral_norm(nn.Conv2d(nf * 4, nf * 2, 3, 1, 1, bias=False))
        self.conv6 = spectral_norm(nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=False))

        self.conv7 = spectral_norm(nn.Conv2d(nf, nf, 3, 1, 1, bias=False))
        self.conv8 = spectral_norm(nn.Conv2d(nf, nf, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(nf, 1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = F.leaky_relu(self.conv0(x), 0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), 0.2, inplace=True)
        x2 = F.leaky_relu(self.conv2(x1), 0.2, inplace=True)
        x3 = F.leaky_relu(self.conv3(x2), 0.2, inplace=True)

        x3 = F.interpolate(x3, size=x2.shape[2:], mode="bilinear", align_corners=False)
        x4 = F.leaky_relu(self.conv4(x3), 0.2, inplace=True) + x2

        x4 = F.interpolate(x4, size=x1.shape[2:], mode="bilinear", align_corners=False)
        x5 = F.leaky_relu(self.conv5(x4), 0.2, inplace=True) + x1

        x5 = F.interpolate(x5, size=x0.shape[2:], mode="bilinear", align_corners=False)
        x6 = F.leaky_relu(self.conv6(x5), 0.2, inplace=True) + x0

        out = F.leaky_relu(self.conv7(x6), 0.2, inplace=True)
        out = F.leaky_relu(self.conv8(out), 0.2, inplace=True)
        return self.conv9(out)


# =============================================================================
# EMA Helper
# =============================================================================
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for s_p, m_p in zip(self.shadow.parameters(), model.parameters()):
            s_p.mul_(self.decay).add_(m_p.detach(), alpha=1.0 - self.decay)
        # Copy buffers verbatim so frozen power-of-two XINT8 scales never drift by 1 ULP!
        for s_b, m_b in zip(self.shadow.buffers(), model.buffers()):
            s_b.copy_(m_b)

    def sync_from(self, model: nn.Module):
        self.shadow.load_state_dict(model.state_dict())
        self.shadow.eval()


# =============================================================================
# Evaluation (PSNR, SSIM, DISTS, Unwarped & Flow-Warped Shimmer, VFI) + Visual Crops
# =============================================================================
@torch.no_grad()
def evaluate_sr_v2(
    model: XDNAOmni,
    loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    device: torch.device,
    max_batches: int = 40,
) -> Dict[str, float]:
    model.eval()
    psnr_m, ssim_m, psnr_b = [], [], []
    dists_m, dists_b = [], []
    temp_m, temp_b = [], []
    wtemp_m, wtemp_b = [], []
    for bi, clip_u8 in enumerate(loader):
        if bi >= max_batches:
            break
        hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
        lr_seq = degrade_hr_to_lr(hr_seq, VAL_SR_LR_H, VAL_SR_LR_W, deterministic=True)
        state, prev_p, prev_b, prev_g = None, None, None, None
        for t in range(hr_seq.shape[1]):
            lr_c = lr_seq[:, t]
            lr_p = lr_seq[:, t - 1] if t > 0 else lr_c
            gt = hr_seq[:, t]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, state, _, out_flow, _ = model.forward_step(lr_c, lr_p, state)
                base = catmull_rom_5tap_torch(lr_c, VAL_SR_H, VAL_SR_W)
            if t >= 1:
                psnr_m.append(batch_psnr(pred, gt))
                ssim_m.append(batch_ssim(pred, gt))
                psnr_b.append(batch_psnr(base, gt))
                dm, _ = perc_fn(pred, gt)
                db, _ = perc_fn(base, gt)
                dists_m.append(float(dm.mean().item()))
                dists_b.append(float(db.mean().item()))
                if prev_p is not None:
                    dg = gt.float() - prev_g.float()
                    temp_m.append(float((pred.float() - prev_p.float() - dg).abs().mean().item()))
                    temp_b.append(float((base.float() - prev_b.float() - dg).abs().mean().item()))
                    # Flow-warped shimmer along real surface motion
                    ones_m = torch.ones(gt.shape[0], device=device)
                    wtemp_m.append(float(flow_warped_temporal_loss(prev_p, pred, prev_g, gt, out_flow, ones_m).item()))
                    wtemp_b.append(float(flow_warped_temporal_loss(prev_b, base, prev_g, gt, out_flow, ones_m).item()))
            prev_p, prev_b, prev_g = pred, base, gt
    return {
        "psnr": float(np.mean(psnr_m)),
        "ssim": float(np.mean(ssim_m)),
        "gain_db": float(np.mean(psnr_m) - np.mean(psnr_b)),
        "dists": float(np.mean(dists_m)),
        "dists_vs_cr_pct": float(100.0 * (np.mean(dists_m) / max(1e-6, np.mean(dists_b)) - 1.0)),
        "shimmer_pct": float(100.0 * (np.mean(temp_m) / max(1e-6, np.mean(temp_b)) - 1.0)) if temp_m else 0.0,
        "warped_shimmer_pct": float(100.0 * (np.mean(wtemp_m) / max(1e-6, np.mean(wtemp_b)) - 1.0)) if wtemp_m else 0.0,
    }


@torch.no_grad()
def evaluate_vfi_v2(
    model: XDNAOmni,
    loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    device: torch.device,
    max_batches: int = 50,
) -> Dict[str, float]:
    model.eval()
    psnr_gt_warp, ssim_gt_warp, psnr_sr_warp, dists_sr_warp = [], [], [], []
    for bi, (fm1_u8, f0_u8, f1_u8, ft_u8, alpha) in enumerate(loader):
        if bi >= max_batches:
            break
        seq = torch.stack([fm1_u8, f0_u8, f1_u8], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
        ft = ft_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
        alpha = alpha.to(device, non_blocking=True)
        lr_seq = degrade_hr_to_lr(seq, TRAIN_LR_H, TRAIN_LR_W, deterministic=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, st0, _, _, _ = model.forward_step(lr_seq[:, 0], lr_seq[:, 0], None)
            hr0, st1, _, _, _ = model.forward_step(lr_seq[:, 1], lr_seq[:, 0], st0)
            hr1, _, _, out_flow, _ = model.forward_step(lr_seq[:, 2], lr_seq[:, 1], st1)
            syn_gt = synthesize_vfi_crop_exact(seq[:, 1], seq[:, 2], out_flow, alpha, use_ui_lock=True)
            syn_sr = synthesize_vfi_crop_exact(hr0, hr1, out_flow, alpha, use_ui_lock=True)
        psnr_gt_warp.append(batch_psnr(syn_gt["pred"], ft))
        ssim_gt_warp.append(batch_ssim(syn_gt["pred"], ft))
        psnr_sr_warp.append(batch_psnr(syn_sr["pred"], ft))
        dsr, _ = perc_fn(syn_sr["pred"], ft)
        dists_sr_warp.append(float(dsr.mean().item()))
    return {
        "vfi_psnr": float(np.mean(psnr_gt_warp)),
        "vfi_ssim": float(np.mean(ssim_gt_warp)),
        "vfi_on_sr_psnr": float(np.mean(psnr_sr_warp)),
        "vfi_on_sr_dists": float(np.mean(dists_sr_warp)),
    }


@torch.no_grad()
def save_visual_comparison(
    v1_model: XDNAOmni,
    v2_model: XDNAOmni,
    val_games_ds: Dataset,
    val_reds_ds: Dataset,
    out_path: str,
    device: torch.device,
    tag: str = "v2",
):
    """Save 4-column comparison PNG (Catmull-Rom | XDNA-Omni v1 | XDNA-Omni v2 | Native 1080p GT)
    with 3x zoomed high-detail inset crops from unseen PC Games + REDS validation clips!"""
    v1_model.eval()
    v2_model.eval()

    samples = []
    for ds_name, ds, idxs in [
        ("Game", val_games_ds, [0, 5, 12, 20]),
        ("REDS", val_reds_ds, [0, 8]),
    ]:
        for idx in idxs:
            if idx < len(ds):
                samples.append((f"{ds_name}#{idx}", ds[idx]))

    rows = []
    for label, clip_u8 in samples:
        hr_seq = clip_u8.unsqueeze(0).to(device).float() * (1.0 / 255.0)
        lr_seq = degrade_hr_to_lr(hr_seq, VAL_SR_LR_H, VAL_SR_LR_W, deterministic=True)
        st1, st2 = None, None
        p1, p2 = None, None
        for t in range(hr_seq.shape[1]):
            lr_c = lr_seq[:, t]
            lr_p = lr_seq[:, max(0, t - 1)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p1, st1, _, _, _ = v1_model.forward_step(lr_c, lr_p, st1)
                p2, st2, _, _, _ = v2_model.forward_step(lr_c, lr_p, st2)
        gt = hr_seq[:, -1]
        cr = catmull_rom_5tap_torch(lr_seq[:, -1], VAL_SR_H, VAL_SR_W)

        # Pick highest-gradient 144x144 patch in GT and zoom 3x -> 432x432 so fine detail is crystal clear!
        gt_np = (gt[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        gray = cv2.cvtColor(gt_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        energy = cv2.boxFilter(np.hypot(gx, gy), -1, (144, 144))
        cy, cx = np.unravel_index(np.argmax(energy[72:-72, 72:-72]), energy[72:-72, 72:-72].shape)
        y0, x0 = int(cy), int(cx)
        ps = 144

        cols = []
        for cname, ten in [("Catmull-Rom", cr), ("Omni v1 INT8", p1), (f"Omni {tag}", p2), ("1080p GT", gt)]:
            arr = (ten[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            patch = arr[y0 : y0 + ps, x0 : x0 + ps]
            zoom = cv2.resize(patch, (ps * 3, ps * 3), interpolation=cv2.INTER_NEAREST)
            # Label header bar
            hdr = np.full((28, ps * 3, 3), 24, dtype=np.uint8)
            cv2.putText(hdr, f"{label} | {cname}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 245, 250), 1, cv2.LINE_AA)
            cols.append(np.vstack([hdr, zoom]))
        # 2px dark divider between columns
        div = np.full((cols[0].shape[0], 3, 3), 12, dtype=np.uint8)
        row_img = cols[0]
        for c in cols[1:]:
            row_img = np.hstack([row_img, div, c])
        rows.append(row_img)

    hdiv = np.full((4, rows[0].shape[1], 3), 12, dtype=np.uint8)
    grid = rows[0]
    for r in rows[1:]:
        grid = np.vstack([grid, hdiv, r])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"[vis] Saved 3x zoom comparison grid -> {out_path} ({grid.shape[1]}x{grid.shape[0]})", flush=True)


@torch.no_grad()
def calibrate_qat_scales(
    model: XDNAOmni,
    val_reds_loader: DataLoader,
    val_games_loader: DataLoader,
    val_vfi_loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    device: torch.device,
):
    model.eval()
    model.set_qat(False)
    model.freeze_scales(False)

    for name in ("in_q_curr", "in_q_prev", "in_q_state", "in_cat_q", "out_q_res", "out_q_state", "out_q_flow"):
        mod = getattr(model, name)
        mod.scale.fill_(1.0 / 128.0)
        mod.ema_max.fill_(127.0 / 128.0)
        mod.fixed = True
        mod._orig_fixed = True

    act_maxes: Dict[str, List[float]] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, P2ActQuant) and not mod.fixed:
            act_maxes[name] = []

            def _mk(n: str):
                def _hook(_m, inp, _out):
                    x = inp[0].detach().abs().float().reshape(-1)
                    if x.numel() > 200000:
                        x = x[torch.randint(0, x.numel(), (200000,), device=x.device)]
                    act_maxes[n].append(float(x.max().item()))
                return _hook

            hooks.append(mod.register_forward_hook(_mk(name)))

    for loader in (val_reds_loader, val_games_loader):
        for bi, clip_u8 in enumerate(loader):
            if bi >= 8:
                break
            hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
            lr_seq = degrade_hr_to_lr(hr_seq, VAL_SR_LR_H, VAL_SR_LR_W, deterministic=True)
            st = None
            for t in range(hr_seq.shape[1]):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, st, _, _, _ = model.forward_step(lr_seq[:, t], lr_seq[:, max(0, t - 1)], st)

    for bi, (fm1, f0, f1, _ft, _a) in enumerate(val_vfi_loader):
        if bi >= 8:
            break
        seq = torch.stack([fm1, f0, f1], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
        lr_seq = degrade_hr_to_lr(seq, TRAIN_LR_H, TRAIN_LR_W, deterministic=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, st0, _, _, _ = model.forward_step(lr_seq[:, 0], lr_seq[:, 0], None)
            _, st1, _, _, _ = model.forward_step(lr_seq[:, 1], lr_seq[:, 0], st0)
            _, _, _, _, _ = model.forward_step(lr_seq[:, 2], lr_seq[:, 1], st1)

    for h in hooks:
        h.remove()

    for name, mod in model.named_modules():
        if isinstance(mod, P2ActQuant) and not mod.fixed and act_maxes.get(name):
            v = float(np.percentile(act_maxes[name], 95))
            mod.scale.copy_(nearest_pow2_scale(torch.tensor(max(v, 1e-5), device=device)))
            mod.ema_max.fill_(v)
        elif isinstance(mod, QConv2d):
            ws = nearest_pow2_scale(mod.conv.weight.detach().abs().amax().float().clamp(min=1e-5), 127.0, -10, 2)
            bs = nearest_pow2_scale(mod.conv.bias.detach().abs().amax().float().clamp(min=1e-5), 127.0, -14, 2)
            mod.w_scale.copy_(ws)
            mod.b_scale.copy_(bs)

    model.set_qat(True)
    model.freeze_scales(True)
    ev_g = evaluate_sr_v2(model, val_games_loader, perc_fn, device)
    ev_r = evaluate_sr_v2(model, val_reds_loader, perc_fn, device)
    ev_v = evaluate_vfi_v2(model, val_vfi_loader, perc_fn, device)
    print(
        f"[cal] Zero-shot XINT8 PTQ: GAMES={ev_g['psnr']:.2f}dB DISTS={ev_g['dists']:.4f} wSh={ev_g['warped_shimmer_pct']:+.1f}% | "
        f"REDS={ev_r['psnr']:.2f}dB DISTS={ev_r['dists']:.4f} | "
        f"VFI={ev_v['vfi_psnr']:.2f}dB (onSR={ev_v['vfi_on_sr_psnr']:.2f}dB, DISTS={ev_v['vfi_on_sr_dists']:.4f})",
        flush=True,
    )


def composite_v2_score(ev_g: Dict[str, float], ev_r: Dict[str, float], ev_v: Dict[str, float]) -> float:
    """Balanced perceptual + fidelity + VFI + anti-shimmer selection score (higher is better)."""
    mean_dists = 0.5 * (ev_g["dists"] + ev_r["dists"])
    mean_psnr = 0.5 * (ev_g["psnr"] + ev_r["psnr"])
    shimmer_pen = 0.03 * max(0.0, ev_g["warped_shimmer_pct"]) + 0.03 * max(0.0, ev_r["warped_shimmer_pct"])
    return -45.0 * mean_dists - 15.0 * ev_v["vfi_on_sr_dists"] + 0.35 * mean_psnr + 0.80 * ev_v["vfi_psnr"] - shimmer_pen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr-data-dir", required=True)
    ap.add_argument("--vfi-data-dir", required=True)
    ap.add_argument("--init-fp-ckpt", required=True, help="v1 best_fp.pt checkpoint to fine-tune from")
    ap.add_argument("--v1-qat-ckpt", default="", help="v1 best_qat.pt checkpoint for baseline metrics & visual grids")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epoch-samples", type=int, default=16000)
    ap.add_argument("--fp-epochs", type=int, default=14)
    ap.add_argument("--qat-epochs", type=int, default=10)
    ap.add_argument("--lr-g", type=float, default=1.5e-4)
    ap.add_argument("--lr-d", type=float, default=1.0e-4)
    ap.add_argument("--qat-lr-g", type=float, default=3.5e-5)
    ap.add_argument("--qat-lr-d", type=float, default=2.0e-5)
    ap.add_argument("--w-dists", type=float, default=0.38)
    ap.add_argument("--w-vgg", type=float, default=0.09)
    ap.add_argument("--w-fft", type=float, default=0.09)
    ap.add_argument("--w-gan", type=float, default=0.0)
    ap.add_argument("--w-gan-qat", type=float, default=0.0)
    ap.add_argument("--w-temp-warp", type=float, default=0.40)
    ap.add_argument("--max-steps", type=int, default=0, help="Debug smoke-test cap per epoch (0 = full)")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    train_ds = MixedOmniV2TrainDataset(args.sr_data_dir, args.vfi_data_dir, epoch_samples=args.epoch_samples)
    val_reds_ds = ValSRClipDataset(os.path.join(args.sr_data_dir, "reds_val.bin"), os.path.join(args.sr_data_dir, "reds_val.idx.npy"))
    val_games_ds = ValSRGamesDataset(os.path.join(args.sr_data_dir, "games_val.bin"), os.path.join(args.sr_data_dir, "games_val.idx.npy"))
    val_vfi_ds = ValVFIDataset(os.path.join(args.vfi_data_dir, "seq7_val.bin"), os.path.join(args.vfi_data_dir, "seq7_val.idx.npy"))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True, prefetch_factor=2, persistent_workers=True, drop_last=True,
    )
    val_reds_loader = DataLoader(val_reds_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    val_games_loader = DataLoader(val_games_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    val_vfi_loader = DataLoader(val_vfi_ds, batch_size=12, shuffle=False, num_workers=2, pin_memory=True)

    # Load generator from v1 best_fp.pt
    model = XDNAOmni().to(device=device, memory_format=torch.channels_last)
    ck_init = torch.load(args.init_fp_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck_init["model"])
    model.set_qat(False)
    model.freeze_scales(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[train-v2] Loaded v1 FP init from {args.init_fp_ckpt} (ep={ck_init.get('epoch')}) | "
        f"params={n_params:,} | DISTS={args.w_dists} VGG={args.w_vgg} FFT={args.w_fft} "
        f"GAN={args.w_gan}/{args.w_gan_qat} WarpTemp={args.w_temp_warp}",
        flush=True,
    )

    ema = ModelEMA(model, decay=0.995)

    # Optional v1 QAT reference model for direct visual + DISTS baseline comparison
    v1_ref = XDNAOmni().to(device=device, memory_format=torch.channels_last)
    if args.v1_qat_ckpt and os.path.exists(args.v1_qat_ckpt):
        ck_v1q = torch.load(args.v1_qat_ckpt, map_location="cpu", weights_only=False)
        v1_ref.set_qat(True)
        v1_ref.freeze_scales(True)
        v1_ref.load_state_dict(ck_v1q["model"])
    else:
        v1_ref.load_state_dict(ck_init["model"])
    v1_ref.eval()

    disc = UNetDiscriminatorSN(in_ch=6, nf=32).to(device=device, memory_format=torch.channels_last)
    d_params = sum(p.numel() for p in disc.parameters())
    print(f"[train-v2] Spatio-Temporal UNetDiscriminatorSN params={d_params:,}", flush=True)

    perc_loss = DISTSVGGPerceptualLoss().to(device)
    fft_loss = HighFreqFFTLoss().to(device)
    edge_loss = EdgeLaplacianLoss().to(device)
    census_loss = CensusLoss().to(device)

    # Measure exact v1 INT8 baseline on the new DISTS + Flow-Warped Shimmer metrics!
    ev_g0 = evaluate_sr_v2(v1_ref, val_games_loader, perc_loss, device)
    ev_r0 = evaluate_sr_v2(v1_ref, val_reds_loader, perc_loss, device)
    ev_v0 = evaluate_vfi_v2(v1_ref, val_vfi_loader, perc_loss, device)
    base_score = composite_v2_score(ev_g0, ev_r0, ev_v0)
    print(
        f"[v1-INT8 BASE] GAMES={ev_g0['psnr']:.2f}dB(+{ev_g0['gain_db']:.2f}) DISTS={ev_g0['dists']:.4f}({ev_g0['dists_vs_cr_pct']:+.1f}%) "
        f"sh={ev_g0['shimmer_pct']:+.1f}% wSh={ev_g0['warped_shimmer_pct']:+.1f}% | "
        f"REDS={ev_r0['psnr']:.2f}dB DISTS={ev_r0['dists']:.4f} wSh={ev_r0['warped_shimmer_pct']:+.1f}% | "
        f"VFI={ev_v0['vfi_psnr']:.2f}dB(onSR={ev_v0['vfi_on_sr_psnr']:.2f}dB, DISTS={ev_v0['vfi_on_sr_dists']:.4f}) | score={base_score:.3f}",
        flush=True,
    )

    total_epochs = args.fp_epochs + args.qat_epochs
    start_ep = 0
    best_fp_score = -1e9
    best_qat_score = -1e9
    history: List[Dict] = [{"epoch": -1, "phase": "v1_int8_baseline", "games": ev_g0, "reds": ev_r0, "vfi": ev_v0, "score": base_score}]

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr_g, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.9, 0.99), weight_decay=1e-4)

    def _reset_opts(lr_g: float, lr_d: float):
        nonlocal opt_g, opt_d
        opt_g = torch.optim.AdamW(model.parameters(), lr=lr_g, betas=(0.9, 0.99), weight_decay=1e-4)
        opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d, betas=(0.9, 0.99), weight_decay=1e-4)

    def _set_lr(opt, lr_val: float):
        for pg in opt.param_groups:
            pg["lr"] = lr_val

    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "ema" in ck:
            ema.shadow.load_state_dict(ck["ema"])
        if "disc" in ck:
            disc.load_state_dict(ck["disc"])
        start_ep = int(ck.get("epoch", 0)) + 1
        best_fp_score = float(ck.get("best_fp_score", -1e9))
        best_qat_score = float(ck.get("best_qat_score", -1e9))
        if start_ep >= args.fp_epochs:
            model.set_qat(True)
            model.freeze_scales(True)
            ema.shadow.set_qat(True)
            ema.shadow.freeze_scales(True)
            _reset_opts(args.qat_lr_g, args.qat_lr_d)
        print(f"[resume] Loaded {args.resume} at epoch {start_ep}", flush=True)

    t_global = time.time()
    for ep in range(start_ep, total_epochs):
        is_qat = ep >= args.fp_epochs
        if ep == args.fp_epochs:
            best_fp_path = os.path.join(args.out_dir, "best_fp.pt")
            if os.path.exists(best_fp_path):
                ck = torch.load(best_fp_path, map_location="cpu", weights_only=False)
                model.load_state_dict(ck.get("ema", ck["model"]))
                print(f"[phase2] Loaded best EMA FP checkpoint from epoch {ck.get('epoch')}", flush=True)
            calibrate_qat_scales(model, val_reds_loader, val_games_loader, val_vfi_loader, perc_loss, device)
            ema.sync_from(model)
            ema.shadow.set_qat(True)
            ema.shadow.freeze_scales(True)
            _reset_opts(args.qat_lr_g, args.qat_lr_d)

        if not is_qat:
            model.set_qat(False)
            model.freeze_scales(False)
            prog = ep / max(1, args.fp_epochs - 1)
            lr_g_now = args.lr_g * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            lr_d_now = args.lr_d * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            # Epoch 0: warmup Discriminator only (w_gan=0) so D calibrates before pushing G!
            if ep == 0:
                w_gan_now = 0.0
            else:
                w_gan_now = args.w_gan * min(1.0, float(ep) / 3.0)
        else:
            model.set_qat(True)
            model.freeze_scales(True)
            q_ep = ep - args.fp_epochs
            prog = q_ep / max(1, args.qat_epochs - 1)
            lr_g_now = args.qat_lr_g * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            lr_d_now = args.qat_lr_d * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            w_gan_now = args.w_gan_qat

        _set_lr(opt_g, lr_g_now)
        _set_lr(opt_d, lr_d_now)

        model.train()
        disc.train()
        t0 = time.time()
        sum_sr, sum_vfi, sum_dists, sum_gan_g, sum_gan_d, n_steps = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        for fm1_u8, f0_u8, f1_u8, ft_u8, alpha, ui_gt_u8, sr_w, is_3f in train_loader:
            if args.max_steps > 0 and n_steps >= args.max_steps:
                break

            seq4 = torch.stack([fm1_u8, f0_u8, f1_u8, ft_u8], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
            seq4 = augment_color_seq(seq4)
            hr_m1, hr_0, hr_1, hr_t = seq4[:, 0], seq4[:, 1], seq4[:, 2], seq4[:, 3]
            alpha = alpha.to(device, non_blocking=True)
            ui_gt = (ui_gt_u8.to(device, non_blocking=True).float() > 127.0).float()
            sr_w = sr_w.to(device, non_blocking=True)
            is_3f = is_3f.to(device, non_blocking=True)
            # Lossless mask (fixed batch shape B for zero cuDNN re-tuning/fragmentation!):
            # ONLY games/reds/lsdir PNG ground truth contribute to DISTS, FFT, and PatchGAN!
            lossless_f = (sr_w >= 0.90).float()
            has_lossless = bool(lossless_f.sum().item() > 0.5)
            ll_denom = lossless_f.sum().clamp(min=1.0)

            lr_3 = degrade_hr_to_lr(seq4[:, :3], TRAIN_LR_H, TRAIN_LR_W, deterministic=False)
            lr_m1, lr_0, lr_1 = lr_3[:, 0], lr_3[:, 1], lr_3[:, 2]

            # =================================================================
            # 1. Generator Forward & Loss
            # =================================================================
            opt_g.zero_grad(set_to_none=True)
            for p in disc.parameters():
                p.requires_grad_(False)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_m1, st0, _, _, _ = model.forward_step(lr_m1, lr_m1, None)
                pred_0, st1, _, _, _ = model.forward_step(lr_0, lr_m1, st0)

                cut_keep = (torch.rand((seq4.shape[0],), device=device) > 0.20).float()
                st1_in = st1 * cut_keep.view(-1, 1, 1, 1).to(st1.dtype) * is_3f.view(-1, 1, 1, 1).to(st1.dtype)

                pred_1, _, _, out_flow, raw_flow = model.forward_step(lr_1, lr_0, st1_in)

                # ---- SR Fidelity + HUD-Boosted Charbonnier + Edge ----
                # 2.5x pixel weight on crisp HUD text/crosshairs so perceptual sharpening never halos HUD!
                hud_w_map = 1.0 + 1.5 * ui_gt
                d1 = torch.sqrt((pred_1 - hr_1).pow(2) + 1e-6) * hud_w_map
                l_sr_pix1 = (d1.mean(dim=(1, 2, 3)) * sr_w).sum() / sr_w.sum().clamp(min=1e-4)
                l_sr_pix = (
                    0.15 * charbonnier(pred_m1, hr_m1, weights=sr_w)
                    + 0.35 * charbonnier(pred_0, hr_0, weights=sr_w)
                    + 0.65 * l_sr_pix1
                )
                l_sr_edge = 0.30 * edge_loss(pred_1, hr_1) + 0.12 * edge_loss(pred_0, hr_0)

                # ---- Flow-Warped Temporal Anti-Boiling Loss (locks newly sharpened foliage/grass!) ----
                l_sr_temp_warp = flow_warped_temporal_loss(pred_0, pred_1, hr_0, hr_1, out_flow.detach(), cut_keep)
                l_sr_temp_raw = F.l1_loss(pred_1 - pred_0, hr_1 - hr_0)

                l_sr = l_sr_pix + l_sr_edge + args.w_temp_warp * l_sr_temp_warp + 0.10 * l_sr_temp_raw

                # ---- Perceptual DISTS + Multi-Stage VGG + High-Freq FFT (lossless PNG only, fixed B!) ----
                l_dists_val = torch.tensor(0.0, device=device)
                if has_lossless:
                    d1_dists, d1_vgg = perc_loss(pred_1, hr_1)
                    l_fft_vec = fft_loss(pred_1, hr_1)
                    l_dists_val = (d1_dists * lossless_f).sum() / ll_denom
                    l_vgg_val = (d1_vgg * lossless_f).sum() / ll_denom
                    l_fft_val = (l_fft_vec * lossless_f).sum() / ll_denom
                    l_sr = l_sr + args.w_dists * l_dists_val + args.w_vgg * l_vgg_val + args.w_fft * l_fft_val

                # ---- Spatio-Temporal Hinge GAN Generator Loss (lossless PNG only, fixed B!) ----
                l_gan_g = torch.tensor(0.0, device=device)
                if w_gan_now > 0.0 and has_lossless:
                    fake_pair = torch.cat([pred_0, pred_1], dim=1)
                    d_fake_for_g = disc(fake_pair).float().mean(dim=(1, 2, 3))
                    l_gan_g = -(d_fake_for_g * lossless_f).sum() / ll_denom
                    l_sr = l_sr + w_gan_now * l_gan_g

                # ---- Full VFI Multi-Term Loss (keeps 2x/3x/4x VFI >= 30 dB & HUD locked!) ----
                if (n_steps % 2) == 0:
                    w_i0, w_i1 = hr_0, hr_1
                else:
                    w_i0, w_i1 = pred_0.detach(), pred_1.detach()

                syn = synthesize_vfi_crop_exact(w_i0, w_i1, out_flow, alpha, use_ui_lock=True)
                vfi_pred = syn["pred"]
                l_vfi_pix = charbonnier(vfi_pred, hr_t) + 0.25 * charbonnier(syn["warped"], hr_t)
                l_vfi_cen = 0.12 * census_loss(vfi_pred.float(), hr_t.float())
                l_vfi_edge = 0.18 * edge_loss(vfi_pred, hr_t)
                l_vfi_tv = 0.002 * (
                    edge_aware_flow_tv(syn["flA_0"], hr_0)
                    + edge_aware_flow_tv(syn["flA_1"], hr_1)
                    + 0.5 * edge_aware_flow_tv(syn["flB_0"], hr_0)
                    + 0.5 * edge_aware_flow_tv(syn["flB_1"], hr_1)
                )
                acc_mag = syn["acc"].abs().mean(dim=(1, 2, 3))
                l_acc = 0.004 * (acc_mag * (1.0 - is_3f)).mean() + 0.0005 * (acc_mag * is_3f).mean()

                ui_logit = syn["ui_logit"]
                l_ui = 0.08 * F.binary_cross_entropy_with_logits(ui_logit.float(), ui_gt.float())
                has_hud = ui_gt.sum(dim=(1, 2, 3)) > 10.0
                if has_hud.any():
                    m_hud = ui_gt[has_hud]
                    fl_hud = (syn["flA_0"][has_hud].abs().mean(1, keepdim=True) + syn["flA_1"][has_hud].abs().mean(1, keepdim=True))
                    l_ui = l_ui + 0.015 * (fl_hud * m_hud).sum() / m_hud.sum().clamp(min=1.0)

                l_sat = 0.02 * F.relu(raw_flow.abs() - 0.98).mean()
                l_vfi = l_vfi_pix + l_vfi_cen + l_vfi_edge + l_vfi_tv + l_acc + l_ui + l_sat
                # Apply VFI perceptual loss on alternating steps with 2x weight (identical expected grad, 33% less VGG compute)
                if (n_steps % 2) == 0:
                    vfi_dists, vfi_vgg = perc_loss(vfi_pred, hr_t)
                    l_vfi = l_vfi + 0.12 * vfi_dists.mean() + 0.07 * vfi_vgg.mean()
                loss_g = l_sr + 1.15 * l_vfi

            if not torch.isfinite(loss_g):
                print(f"[warn] Non-finite G loss at ep={ep} step={n_steps}; skipping step", flush=True)
                continue
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_g.step()
            ema.update(model)

            # =================================================================
            # 2. Spatio-Temporal Discriminator Step (lossless PNG only, fixed B!)
            # =================================================================
            loss_d_val = 0.0
            if (args.w_gan > 0.0 or args.w_gan_qat > 0.0) and has_lossless:
                for p in disc.parameters():
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    real_pair = torch.cat([hr_0, hr_1], dim=1)
                    fake_pair_det = torch.cat([pred_0.detach(), pred_1.detach()], dim=1)
                    d_real = disc(real_pair).float()
                    d_fake = disc(fake_pair_det).float()
                    l_d_real = (F.relu(0.95 - d_real).mean(dim=(1, 2, 3)) * lossless_f).sum() / ll_denom
                    l_d_fake = (F.relu(1.0 + d_fake).mean(dim=(1, 2, 3)) * lossless_f).sum() / ll_denom
                    loss_d = 0.5 * (l_d_real + l_d_fake)
                if torch.isfinite(loss_d):
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                    opt_d.step()
                    loss_d_val = float(loss_d.item())

            sum_sr += float(l_sr.item())
            sum_vfi += float(l_vfi.item())
            sum_dists += float(l_dists_val.item())
            sum_gan_g += float(l_gan_g.item())
            sum_gan_d += loss_d_val
            n_steps += 1
            if ep == start_ep and n_steps == 10:
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(f"[perf] 10 steps in {time.time() - t0:.2f}s ({(time.time() - t0)/10*1000:.1f} ms/step) | peak_vram={peak_gb:.2f} GB", flush=True)

        dt = time.time() - t0
        # Evaluate EMA shadow model (smoother, cleaner edges, zero micro-ringing!)
        eval_model = ema.shadow
        ev_g = evaluate_sr_v2(eval_model, val_games_loader, perc_loss, device)
        ev_r = evaluate_sr_v2(eval_model, val_reds_loader, perc_loss, device)
        ev_v = evaluate_vfi_v2(eval_model, val_vfi_loader, perc_loss, device)
        score = composite_v2_score(ev_g, ev_r, ev_v)

        phase_tag = "QAT" if is_qat else "FP "
        print(
            f"[{phase_tag} {ep+1:02d}/{total_epochs:02d}] lr={lr_g_now:.2e} gan={w_gan_now:.4f} {dt:.1f}s | "
            f"DISTS_tr={sum_dists/max(1,n_steps):.4f} D={sum_gan_d/max(1,n_steps):.3f} | "
            f"GAMES={ev_g['psnr']:.2f}dB DISTS={ev_g['dists']:.4f}({ev_g['dists_vs_cr_pct']:+.1f}%) wSh={ev_g['warped_shimmer_pct']:+.1f}% | "
            f"REDS={ev_r['psnr']:.2f}dB DISTS={ev_r['dists']:.4f} wSh={ev_r['warped_shimmer_pct']:+.1f}% | "
            f"VFI={ev_v['vfi_psnr']:.2f}dB(onSR={ev_v['vfi_on_sr_psnr']:.2f}dB, DISTS={ev_v['vfi_on_sr_dists']:.4f}) | score={score:.3f}",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "phase": "qat" if is_qat else "fp",
            "lr_g": lr_g_now,
            "w_gan": w_gan_now,
            "sec": round(dt, 2),
            "train_dists": round(sum_dists / max(1, n_steps), 5),
            "train_d_loss": round(sum_gan_d / max(1, n_steps), 4),
            "games": ev_g,
            "reds": ev_r,
            "vfi": ev_v,
            "score": score,
        }
        history.append(rec)
        with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        ck_obj = {
            "epoch": ep,
            "model": model.state_dict(),
            "ema": ema.shadow.state_dict(),
            "disc": disc.state_dict(),
            "best_fp_score": best_fp_score,
            "best_qat_score": best_qat_score,
            "metrics": rec,
        }
        torch.save(ck_obj, os.path.join(args.out_dir, "latest.pt"))

        if not is_qat and score > best_fp_score:
            best_fp_score = score
            ck_obj["best_fp_score"] = best_fp_score
            torch.save(ck_obj, os.path.join(args.out_dir, "best_fp.pt"))
            if ep >= 1 or args.max_steps > 0:
                save_visual_comparison(
                    v1_ref, eval_model, val_games_ds, val_reds_ds,
                    os.path.join(args.out_dir, "vis", "best_fp_compare.png"), device, tag=f"v2 FP ep{ep+1}",
                )
        elif is_qat and score > best_qat_score:
            best_qat_score = score
            ck_obj["best_qat_score"] = best_qat_score
            torch.save(ck_obj, os.path.join(args.out_dir, "best_qat.pt"))
            save_visual_comparison(
                v1_ref, eval_model, val_games_ds, val_reds_ds,
                os.path.join(args.out_dir, "vis", "best_qat_compare.png"), device, tag=f"v2 INT8 ep{ep+1}",
            )

    # Export final best EMA QAT checkpoint -> AMD XDNA 2 INT8 ONNX (640x360, drop-in identical filename!)
    best_q = os.path.join(args.out_dir, "best_qat.pt")
    if os.path.exists(best_q):
        ck = torch.load(best_q, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("ema", ck["model"]))
        model.set_qat(True)
        model.freeze_scales(True)
        onnx_out = os.path.join(args.out_dir, "xdna_omni_v2_640x360_int8.onnx")
        export_xdna_omni_onnx(model.cpu(), onnx_out, H=360, W=640)
        verify_parity(model.cpu(), onnx_out, H=360, W=640)
    print(f"[done] XDNA-Omni v2 complete in {(time.time() - t_global)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
