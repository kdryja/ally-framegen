"""
XDNA-Omni-2x Training Pipeline: Single-Pass Fused 540p->1080p (2x) Temporal SR + 2x/3x/4x VFI
with Perceptual + Anti-Shimmer Loss + Synthetic Held-Viewmodel Occlusion Augmentation!

Combines every winning ingredient verified on RTX 5090 & X20 Z2E silicon:
  1. Silicon-locked `omni2x_J_480x272_c24_32_r0` architecture (1,001,024 params, 998 KB, 234 nodes,
     metaDef=1, 6.80 ms p50 / 144.8 FPS on X20 Z2E, 0.000 LSB parity at opt_level=3).
  2. Proven non-adversarial v2 perceptual + anti-shimmer recipe (w_gan=0.0):
     DISTS (0.38, 5-scale RMS L2Pooling) + VGG L1 (0.09) + High-Freq Log-rFFT (0.09)
     + EdgeLaplacian (0.30) + HUD-boosted Charbonnier (2.5x on UI) + Flow-Warped Anti-Boiling (0.40).
  3. Built-in Held-Viewmodel / Foreground Occlusion Augmentation (32% of sequences):
     Composites real game-textured sharp silhouettes (elongated weapon/tool bars & polygons)
     that sit near-static or gently sway over fast-moving backgrounds across (F_m1, F_0, F_t, F_1)
     with exact ground-truth visibility/disocclusion, sharpening both dual-layer flows and occlusion
     logits without confusing swaying 3D viewmodels with static 2D HUD!
  4. Warm-starts SR/VFI core features cleanly with cosine BF16 FP convergence (38 epochs) ->
     unseen-val 95th-pct power-of-two XINT8 scale calibration -> Clamped-STE Frozen-Scale QAT (14 epochs)
     with Generator EMA (0.995, verbatim buffer copy) -> automatic 480x272 ONNX export & parity check!
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model_omni import (
    P2ActQuant,
    QConv2d,
    nearest_pow2_scale,
    catmull_rom_5tap_torch,
    synthesize_vfi_crop_exact,
)
from model_omni_2x import XDNAOmni2x
from export_xdna_omni_2x import export_xdna_omni_2x_onnx, verify_parity_2x
from train_omni import (
    _BinPool,
    draw_synthetic_hud,
    degrade_hr_to_lr,
    augment_color_seq,
    charbonnier,
    EdgeLaplacianLoss,
    CensusLoss,
    edge_aware_flow_tv,
    batch_psnr,
    batch_ssim,
)
from train_omni_v2 import (
    DISTSVGGPerceptualLoss,
    HighFreqFFTLoss,
    flow_warped_temporal_loss,
    ModelEMA,
)

# Exact 2x training & validation geometry (HR % 64 == 0 -> LR % 32 == 0 -> S2D % 16 == 0!)
# 448x256 fits 1:1 inside ALL 5 datasets (even Vimeo-90K 448x256!) with zero upsampling blur!
TRAIN2X_HR_W, TRAIN2X_HR_H = 448, 256
TRAIN2X_LR_W, TRAIN2X_LR_H = 224, 128

# Validation SR crops (512x320 fits 1:1 inside REDS 576x324 & PC Games 648x372!)
VAL2X_SR_W, VAL2X_SR_H = 512, 320
VAL2X_LR_W, VAL2X_LR_H = 256, 160


# =============================================================================
# Synthetic Held-Viewmodel / Foreground Occlusion Augmentation (Track (3)!)
# =============================================================================
def composite_viewmodel_cutout(
    frames: List[np.ndarray],
    times: List[float],
    donor_img: np.ndarray,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """
    Paste a crisp, real-game-textured foreground weapon/tool/object cutout moving independently
    over a moving background sequence at exact physical timestamps `times` (e.g. [-1, 0, alpha, 1]).
    Creates exact ground-truth disocclusion & occlusion boundaries around thin foreground objects
    (like a held screwdriver/weapon in first-person games) WITHOUT marking them as static HUD!
    """
    H, W = frames[0].shape[:2]
    dh, dw = donor_img.shape[:2]
    if dh < H or dw < W:
        tex = cv2.resize(donor_img, (W, H), interpolation=cv2.INTER_CUBIC)
    else:
        ry = int(rng.integers(0, dh - H + 1))
        rx = int(rng.integers(0, dw - W + 1))
        tex = donor_img[ry : ry + H, rx : rx + W]

    # Build a realistic foreground silhouette mask (held angled tool/weapon OR foreground polygon/pillar)
    mask_u8 = np.zeros((H, W), dtype=np.uint8)
    kind = rng.random()
    if kind < 0.60:
        # Angled held first-person tool/weapon (handle + thinner shaft in lower-right or lower-left!)
        right_side = rng.random() < 0.70
        bx = int(rng.uniform(0.68, 0.92) * W) if right_side else int(rng.uniform(0.08, 0.32) * W)
        by = int(rng.uniform(0.75, 0.98) * H)
        ang = float(rng.uniform(-2.45, -1.75)) if right_side else float(rng.uniform(-1.35, -0.65))
        length = float(rng.uniform(0.32, 0.65) * min(H, W))
        mx = int(bx + math.cos(ang) * length * 0.42)
        my = int(by + math.sin(ang) * length * 0.42)
        tx = int(bx + math.cos(ang) * length)
        ty = int(by + math.sin(ang) * length)
        handle_w = int(rng.integers(14, 30))
        shaft_w = int(rng.integers(6, 15))
        cv2.line(mask_u8, (bx, by), (mx, my), 255, handle_w, cv2.LINE_AA)
        cv2.line(mask_u8, (mx, my), (tx, ty), 255, shaft_w, cv2.LINE_AA)
    elif kind < 0.85:
        # Random convex foreground polygon (shield, shoulder, doorway edge, passing prop)
        cx = float(rng.uniform(0.18, 0.82) * W)
        cy = float(rng.uniform(0.22, 0.82) * H)
        rad_x = float(rng.uniform(18.0, 56.0))
        rad_y = float(rng.uniform(18.0, 56.0))
        n_v = int(rng.integers(4, 7))
        angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=n_v))
        pts = np.stack([cx + np.cos(angles) * rad_x, cy + np.sin(angles) * rad_y], axis=1).astype(np.int32)
        cv2.fillPoly(mask_u8, [pts], 255, cv2.LINE_AA)
    else:
        # Thin vertical/angled foreground pole / railing / tree trunk
        x0 = int(rng.uniform(0.12, 0.88) * W)
        tilt = int(rng.integers(-35, 36))
        thick = int(rng.integers(8, 22))
        cv2.line(mask_u8, (x0, 0), (x0 + tilt, H - 1), 255, thick, cv2.LINE_AA)

    # Slight 1px dark bevel outline makes silhouette contrast realistic against bright & dark backgrounds
    edge_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    fg_rgb = tex.astype(np.float32)
    fg_rgb[edge_u8 > 40] *= 0.65
    alpha_base = mask_u8.astype(np.float32) * (1.0 / 255.0)

    # Foreground motion: 55% static/gentle held-tool sway (+-0..3.5px), 45% faster independent motion (+-5..16px)
    if rng.random() < 0.55:
        vx = float(rng.uniform(-3.5, 3.5))
        vy = float(rng.uniform(-3.5, 3.5))
    else:
        vx = float(rng.uniform(-16.0, 16.0))
        vy = float(rng.uniform(-10.0, 10.0))

    out = []
    for im, t in zip(frames, times):
        dx = vx * t
        dy = vy * t
        if abs(dx) < 1e-3 and abs(dy) < 1e-3:
            a_t = alpha_base
            rgb_t = fg_rgb
        else:
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            a_t = cv2.warpAffine(alpha_base, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)
            rgb_t = cv2.warpAffine(fg_rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sel = a_t > 0.01
        if np.any(sel):
            blended = im.copy()
            a_s = a_t[sel, None]
            blended[sel] = np.clip(
                im[sel].astype(np.float32) * (1.0 - a_s) + rgb_t[sel] * a_s,
                0.0,
                255.0,
            ).astype(np.uint8)
            out.append(blended)
        else:
            out.append(im)
    return out


# =============================================================================
# 2x Cropping & Multi-Task Dataset (60% lossless PNG SR+VFI, 40% video VFI + 32% Viewmodel Cutouts)
# =============================================================================
def _crop_2x(imgs: List[np.ndarray], rng: np.random.Generator, w: int = TRAIN2X_HR_W, h: int = TRAIN2X_HR_H, center: bool = False):
    H, W = imgs[0].shape[:2]
    if H == h and W == w:
        return imgs
    if H < h or W < w:
        return [cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC) for im in imgs]
    if center:
        y0 = (H - h) // 2
        x0 = (W - w) // 2
    else:
        y0 = int(rng.integers(0, H - h + 1))
        x0 = int(rng.integers(0, W - w + 1))
    return [im[y0 : y0 + h, x0 : x0 + w] for im in imgs]


def _pan_still_quad_2x(rgb_u8: np.ndarray, rng: np.random.Generator):
    H, W = rgb_u8.shape[:2]
    mode = rng.random()
    if mode < 0.25:
        vx, vy = float(rng.uniform(-2.5, 2.5)), float(rng.uniform(-2.0, 2.0))
        ax, ay = float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.4, 0.4))
        zoom_step = float(rng.uniform(-0.002, 0.002))
    elif mode < 0.85:
        vx, vy = float(rng.uniform(-32.0, 32.0)), float(rng.uniform(-18.0, 18.0))
        ax, ay = float(rng.uniform(-6.0, 6.0)), float(rng.uniform(-3.0, 3.0))
        zoom_step = float(rng.uniform(-0.008, 0.008))
    else:
        vx = vy = ax = ay = zoom_step = 0.0

    alpha = float(rng.choice([0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75]))
    ts = [-1.0, 0.0, alpha, 1.0]

    max_x = max(abs(vx * t + 0.5 * ax * t * t) for t in ts) + 6.0
    max_y = max(abs(vy * t + 0.5 * ay * t * t) for t in ts) + 6.0
    lim_x = max(1.0, (W - TRAIN2X_HR_W) * 0.5 - 4.0)
    lim_y = max(1.0, (H - TRAIN2X_HR_H) * 0.5 - 4.0)
    if max_x > lim_x:
        sc = lim_x / max_x
        vx *= sc
        ax *= sc
    if max_y > lim_y:
        sc = lim_y / max_y
        vy *= sc
        ay *= sc

    cx0 = (W - TRAIN2X_HR_W) * 0.5
    cy0 = (H - TRAIN2X_HR_H) * 0.5
    out = []
    for t in ts:
        s = 1.0 + zoom_step * t
        tx = cx0 + vx * t + 0.5 * ax * t * t
        ty = cy0 + vy * t + 0.5 * ay * t * t
        M = np.array([[1.0 / s, 0.0, -tx / s], [0.0, 1.0 / s, -ty / s]], dtype=np.float32)
        f = cv2.warpAffine(rgb_u8, M, (TRAIN2X_HR_W, TRAIN2X_HR_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        out.append(f)
    return out[0], out[1], out[2], out[3], alpha


class MixedOmni2xTrainDataset(Dataset):
    """Balanced joint 540p->1080p SR + 2x/3x/4x VFI dataset with viewmodel occlusion augmentation."""

    def __init__(
        self,
        sr_data_dir: str,
        vfi_data_dir: str,
        epoch_samples: int = 20000,
        hud_prob: float = 0.35,
        viewmodel_prob: float = 0.32,
    ):
        self.epoch_samples = epoch_samples
        self.hud_prob = hud_prob
        self.viewmodel_prob = viewmodel_prob
        self.seq7 = _BinPool(os.path.join(vfi_data_dir, "seq7_train.bin"), os.path.join(vfi_data_dir, "seq7_train.idx.npy"))
        self.tri = _BinPool(os.path.join(vfi_data_dir, "triplets_train.bin"), os.path.join(vfi_data_dir, "triplets_train.idx.npy"))
        self.reds = _BinPool(os.path.join(sr_data_dir, "reds_train.bin"), os.path.join(sr_data_dir, "reds_train.idx.npy"))
        self.games = _BinPool(os.path.join(sr_data_dir, "games_train.bin"), os.path.join(sr_data_dir, "games_train.idx.npy"))
        self.lsdir = _BinPool(os.path.join(sr_data_dir, "lsdir_train.bin"), os.path.join(sr_data_dir, "lsdir_train.idx.npy"))
        print(
            f"[data:omni-2x] seq7={len(self.seq7):,} (30%) | tri={len(self.tri):,} (8%) | "
            f"reds={len(self.reds):,} (22%) | games={len(self.games):,} (28%) | lsdir={len(self.lsdir):,} (12%) | "
            f"hud={hud_prob:.0%} viewmodel_occ={viewmodel_prob:.0%} ({epoch_samples:,}/ep)",
            flush=True,
        )
        assert len(self.seq7) > 0 and len(self.reds) > 0 and len(self.games) > 0

    def __len__(self):
        return self.epoch_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng()
        u = rng.random()

        if u < 0.30:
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
            fm1, f0, ft, f1 = _crop_2x([fm1, f0, ft, f1], rng)
            is_3frame = 1.0 if i_m1 != i_0 else 0.0
            sr_w = 0.25
        elif u < 0.38 and len(self.tri) > 0:
            i = int(rng.integers(0, len(self.tri)))
            row = self.tri.idx[i]
            f0 = self.tri.read_img(row[0, 0], row[0, 1])
            ft = self.tri.read_img(row[1, 0], row[1, 1])
            f1 = self.tri.read_img(row[2, 0], row[2, 1])
            f0, ft, f1 = _crop_2x([f0, ft, f1], rng)
            fm1 = f0.copy()
            alpha = 0.5
            is_3frame = 0.0
            sr_w = 0.20
        elif u < 0.60:
            i = int(rng.integers(0, len(self.reds)))
            row = self.reds.idx[i]
            fs = [self.reds.read_img(row[k, 0], row[k, 1]) for k in range(4)]
            if rng.random() < 0.5:
                fs = fs[::-1]
            fs = _crop_2x(fs, rng)
            if rng.random() < 0.5:
                fm1, f0, ft, f1 = fs[0], fs[1], fs[2], fs[3]
                alpha = 0.5
                is_3frame = 1.0
            else:
                fm1, f0, f1 = fs[0].copy(), fs[0], fs[3]
                ft, alpha = (fs[1], 1.0 / 3.0) if rng.random() < 0.5 else (fs[2], 2.0 / 3.0)
                is_3frame = 0.0
            sr_w = 1.0
        elif u < 0.88:
            i = int(rng.integers(0, len(self.games)))
            img = self.games.read_img(self.games.idx[i, 0], self.games.idx[i, 1])
            fm1, f0, ft, f1, alpha = _pan_still_quad_2x(img, rng)
            is_3frame = 1.0
            sr_w = 1.25
        else:
            i = int(rng.integers(0, len(self.lsdir)))
            img = self.lsdir.read_img(self.lsdir.idx[i, 0], self.lsdir.idx[i, 1])
            fm1, f0, ft, f1, alpha = _pan_still_quad_2x(img, rng)
            is_3frame = 1.0
            sr_w = 1.0

        if rng.random() < 0.5:
            fm1, f0, ft, f1 = fm1[:, ::-1], f0[:, ::-1], ft[:, ::-1], f1[:, ::-1]
        if rng.random() < 0.25:
            fm1, f0, ft, f1 = fm1[::-1, :], f0[::-1, :], ft[::-1, :], f1[::-1, :]
        if rng.random() < 0.30:
            f0, f1 = f1, f0
            fm1 = f0.copy()
            alpha = 1.0 - alpha
            is_3frame = 0.0
        if is_3frame > 0.5 and rng.random() < 0.20:
            fm1 = f0.copy()
            is_3frame = 0.0

        # 3D Foreground / Held-Viewmodel Occlusion Cutout Augmentation (BEFORE 2D HUD!)
        if self.viewmodel_prob > 0.0 and rng.random() < self.viewmodel_prob:
            di = int(rng.integers(0, len(self.games)))
            donor = self.games.read_img(self.games.idx[di, 0], self.games.idx[di, 1])
            t_m1 = -1.0 if is_3frame > 0.5 else 0.0
            fm1, f0, ft, f1 = composite_viewmodel_cutout([fm1, f0, ft, f1], [t_m1, 0.0, alpha, 1.0], donor, rng)

        # Crisp 2D Static HUD Overlay (ON TOP of 3D world + viewmodel!)
        if self.hud_prob > 0.0 and rng.random() < self.hud_prob:
            hud_u8, hud_a = draw_synthetic_hud(TRAIN2X_HR_H, TRAIN2X_HR_W, rng)
            sel = hud_a > 0.05
            if np.any(sel):
                a_s = hud_a[sel, None]
                om_s = 1.0 - a_s
                h_s = hud_u8[sel].astype(np.float32) * a_s

                def blend_hud(im):
                    out = im.copy()
                    out[sel] = np.clip(im[sel].astype(np.float32) * om_s + h_s, 0.0, 255.0).astype(np.uint8)
                    return out

                fm1 = blend_hud(fm1)
                f0 = blend_hud(f0)
                ft = blend_hud(ft)
                f1 = blend_hud(f1)
            ui_gt_u8 = (hud_a > 0.25).astype(np.uint8) * 255
        else:
            ui_gt_u8 = np.zeros((TRAIN2X_HR_H, TRAIN2X_HR_W), dtype=np.uint8)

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


class ValSR2xClipDataset(Dataset):
    """Unseen REDS 4-frame clips cropped cleanly to 512x320 (exact 2x -> 256x160 LR)."""

    def __init__(self, bin_path: str, idx_path: str):
        self.pool = _BinPool(bin_path, idx_path)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i: int):
        row = self.pool.idx[i]
        rng = np.random.default_rng(i)
        fs = [self.pool.read_img(row[k, 0], row[k, 1]) for k in range(4)]
        fs = _crop_2x(fs, rng, w=VAL2X_SR_W, h=VAL2X_SR_H, center=True)
        arr = np.stack(fs, axis=0)
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))


class ValSR2xGamesDataset(Dataset):
    """Unseen PC Games 4-frame smooth sub-pixel pan clips at 512x320."""

    def __init__(self, bin_path: str, idx_path: str):
        self.pool = _BinPool(bin_path, idx_path)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i: int):
        img = self.pool.read_img(self.pool.idx[i, 0], self.pool.idx[i, 1])
        H, W = img.shape[:2]
        rng = np.random.default_rng(20000 + i)
        vx = float(rng.uniform(-3.0, 3.0))
        vy = float(rng.uniform(-2.0, 2.0))
        cx0 = (W - VAL2X_SR_W) * 0.5
        cy0 = (H - VAL2X_SR_H) * 0.5
        fs = []
        for k in range(4):
            dt = k - 1.5
            M = np.array([[1.0, 0.0, -(cx0 + vx * dt)], [0.0, 1.0, -(cy0 + vy * dt)]], dtype=np.float32)
            fs.append(cv2.warpAffine(img, M, (VAL2X_SR_W, VAL2X_SR_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
        arr = np.stack(fs, axis=0)
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))


class ValVFI2xDataset(Dataset):
    """Unseen 7-frame VFI val clips cropped to 448x256, with optional deterministic viewmodel occlusion."""

    def __init__(self, bin_path: str, idx_path: str, games_val_bin: str = "", games_val_idx: str = "", with_viewmodel: bool = False):
        self.pool = _BinPool(bin_path, idx_path)
        self.with_viewmodel = with_viewmodel
        self.games = _BinPool(games_val_bin, games_val_idx) if (with_viewmodel and games_val_bin) else None

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i: int):
        row = self.pool.idx[i]
        rng = np.random.default_rng(30000 + i)
        mode = i % 3
        if mode == 0:
            i_m1, i_0, i_t, i_1, alpha = 1, 3, 4, 5, 0.5
        elif mode == 1:
            i_m1, i_0, i_t, i_1, alpha = 0, 3, 4, 6, 1.0 / 3.0
        else:
            i_m1, i_0, i_t, i_1, alpha = 0, 2, 3, 6, 0.25
        fs = [self.pool.read_img(row[k, 0], row[k, 1]) for k in (i_m1, i_0, i_t, i_1)]
        fm1, f0, ft, f1 = _crop_2x(fs, rng, w=TRAIN2X_HR_W, h=TRAIN2X_HR_H, center=True)
        if self.with_viewmodel and self.games is not None and len(self.games) > 0:
            donor = self.games.read_img(self.games.idx[i % len(self.games), 0], self.games.idx[i % len(self.games), 1])
            fm1, f0, ft, f1 = composite_viewmodel_cutout([fm1, f0, ft, f1], [-1.0, 0.0, alpha, 1.0], donor, rng)

        def to_t(im: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))

        return to_t(fm1), to_t(f0), to_t(f1), to_t(ft), torch.tensor(alpha, dtype=torch.float32)


# =============================================================================
# Evaluation & Visual Comparison
# =============================================================================
@torch.no_grad()
def evaluate_sr_2x(
    model: XDNAOmni2x,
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
        lr_seq = degrade_hr_to_lr(hr_seq, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
        state, prev_p, prev_b, prev_g = None, None, None, None
        for t in range(hr_seq.shape[1]):
            lr_c = lr_seq[:, t]
            lr_p = lr_seq[:, t - 1] if t > 0 else lr_c
            gt = hr_seq[:, t]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, state, _, out_flow, _ = model.forward_step(lr_c, lr_p, state)
                base = catmull_rom_5tap_torch(lr_c, VAL2X_SR_H, VAL2X_SR_W)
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
def evaluate_vfi_2x(
    model: XDNAOmni2x,
    loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    device: torch.device,
    max_batches: int = 45,
) -> Dict[str, float]:
    model.eval()
    psnr_gt_warp, ssim_gt_warp, psnr_sr_warp, dists_sr_warp = [], [], [], []
    for bi, (fm1_u8, f0_u8, f1_u8, ft_u8, alpha) in enumerate(loader):
        if bi >= max_batches:
            break
        seq = torch.stack([fm1_u8, f0_u8, f1_u8], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
        ft = ft_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
        alpha = alpha.to(device, non_blocking=True)
        lr_seq = degrade_hr_to_lr(seq, TRAIN2X_LR_H, TRAIN2X_LR_W, deterministic=True)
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
def save_visual_2x(
    model: XDNAOmni2x,
    val_games_ds: Dataset,
    val_reds_ds: Dataset,
    out_path: str,
    device: torch.device,
    tag: str = "2x",
):
    model.eval()
    samples = []
    for ds_name, ds, idxs in [("Game", val_games_ds, [0, 5, 12, 20]), ("REDS", val_reds_ds, [0, 8])]:
        for idx in idxs:
            if idx < len(ds):
                samples.append((f"{ds_name}#{idx}", ds[idx]))

    rows = []
    for label, clip_u8 in samples:
        hr_seq = clip_u8.unsqueeze(0).to(device).float() * (1.0 / 255.0)
        lr_seq = degrade_hr_to_lr(hr_seq, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
        st, pred = None, None
        for t in range(hr_seq.shape[1]):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, st, _, _, _ = model.forward_step(lr_seq[:, t], lr_seq[:, max(0, t - 1)], st)
        gt = hr_seq[:, -1]
        cr = catmull_rom_5tap_torch(lr_seq[:, -1], VAL2X_SR_H, VAL2X_SR_W)

        gt_np = (gt[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        gray = cv2.cvtColor(gt_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        energy = cv2.boxFilter(np.hypot(gx, gy), -1, (144, 144))
        cy, cx = np.unravel_index(np.argmax(energy[72:-72, 72:-72]), energy[72:-72, 72:-72].shape)
        y0, x0, ps = int(cy), int(cx), 144

        cols = []
        for cname, ten in [("540p Catmull-Rom", cr), (f"Omni-2x {tag}", pred), ("1080p GT", gt)]:
            arr = (ten[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            patch = arr[y0 : y0 + ps, x0 : x0 + ps]
            zoom = cv2.resize(patch, (ps * 3, ps * 3), interpolation=cv2.INTER_NEAREST)
            hdr = np.full((28, ps * 3, 3), 24, dtype=np.uint8)
            cv2.putText(hdr, f"{label} | {cname}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 245, 250), 1, cv2.LINE_AA)
            cols.append(np.vstack([hdr, zoom]))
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
    print(f"[vis-2x] Saved 3x zoom comparison grid -> {out_path}", flush=True)


@torch.no_grad()
def calibrate_qat_scales_2x(
    model: XDNAOmni2x,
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
            lr_seq = degrade_hr_to_lr(hr_seq, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
            st = None
            for t in range(hr_seq.shape[1]):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, st, _, _, _ = model.forward_step(lr_seq[:, t], lr_seq[:, max(0, t - 1)], st)

    for bi, (fm1, f0, f1, _ft, _a) in enumerate(val_vfi_loader):
        if bi >= 8:
            break
        seq = torch.stack([fm1, f0, f1], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
        lr_seq = degrade_hr_to_lr(seq, TRAIN2X_LR_H, TRAIN2X_LR_W, deterministic=True)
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
    ev_g = evaluate_sr_2x(model, val_games_loader, perc_fn, device)
    ev_r = evaluate_sr_2x(model, val_reds_loader, perc_fn, device)
    ev_v = evaluate_vfi_2x(model, val_vfi_loader, perc_fn, device)
    print(
        f"[cal-2x] Zero-shot XINT8 PTQ: GAMES={ev_g['psnr']:.2f}dB DISTS={ev_g['dists']:.4f} | "
        f"REDS={ev_r['psnr']:.2f}dB DISTS={ev_r['dists']:.4f} | "
        f"VFI={ev_v['vfi_psnr']:.2f}dB(onSR={ev_v['vfi_on_sr_psnr']:.2f}dB)",
        flush=True,
    )


def composite_2x_score(ev_g: Dict[str, float], ev_r: Dict[str, float], ev_v: Dict[str, float], ev_vm: Dict[str, float]) -> float:
    mean_dists = 0.5 * (ev_g["dists"] + ev_r["dists"])
    mean_psnr = 0.5 * (ev_g["psnr"] + ev_r["psnr"])
    shimmer_pen = 0.03 * max(0.0, ev_g["warped_shimmer_pct"]) + 0.03 * max(0.0, ev_r["warped_shimmer_pct"])
    return (
        -40.0 * mean_dists
        - 12.0 * ev_v["vfi_on_sr_dists"]
        + 0.40 * mean_psnr
        + 0.65 * ev_v["vfi_psnr"]
        + 0.25 * ev_vm["vfi_psnr"]
        - shimmer_pen
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr-data-dir", required=True)
    ap.add_argument("--vfi-data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epoch-samples", type=int, default=20000)
    ap.add_argument("--fp-epochs", type=int, default=38)
    ap.add_argument("--qat-epochs", type=int, default=14)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--qat-lr", type=float, default=6.0e-5)
    ap.add_argument("--w-dists", type=float, default=0.38)
    ap.add_argument("--w-vgg", type=float, default=0.09)
    ap.add_argument("--w-fft", type=float, default=0.09)
    ap.add_argument("--w-temp-warp", type=float, default=0.40)
    ap.add_argument("--viewmodel-prob", type=float, default=0.32)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    train_ds = MixedOmni2xTrainDataset(
        args.sr_data_dir, args.vfi_data_dir, epoch_samples=args.epoch_samples, viewmodel_prob=args.viewmodel_prob
    )
    val_reds_ds = ValSR2xClipDataset(os.path.join(args.sr_data_dir, "reds_val.bin"), os.path.join(args.sr_data_dir, "reds_val.idx.npy"))
    val_games_ds = ValSR2xGamesDataset(os.path.join(args.sr_data_dir, "games_val.bin"), os.path.join(args.sr_data_dir, "games_val.idx.npy"))
    val_vfi_ds = ValVFI2xDataset(os.path.join(args.vfi_data_dir, "seq7_val.bin"), os.path.join(args.vfi_data_dir, "seq7_val.idx.npy"))
    val_vm_ds = ValVFI2xDataset(
        os.path.join(args.vfi_data_dir, "seq7_val.bin"),
        os.path.join(args.vfi_data_dir, "seq7_val.idx.npy"),
        games_val_bin=os.path.join(args.sr_data_dir, "games_val.bin"),
        games_val_idx=os.path.join(args.sr_data_dir, "games_val.idx.npy"),
        with_viewmodel=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True, prefetch_factor=2, persistent_workers=True, drop_last=True,
    )
    val_reds_loader = DataLoader(val_reds_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    val_games_loader = DataLoader(val_games_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    val_vfi_loader = DataLoader(val_vfi_ds, batch_size=12, shuffle=False, num_workers=2, pin_memory=True)
    val_vm_loader = DataLoader(val_vm_ds, batch_size=12, shuffle=False, num_workers=2, pin_memory=True)

    model = XDNAOmni2x().to(device=device, memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 1_001_024, f"Unexpected param count {n_params}"
    print(
        f"[train-2x] XDNAOmni2x (omni2x_J_480x272_c24_32_r0) params={n_params:,} | "
        f"ep={args.fp_epochs}+{args.qat_epochs} bs={args.batch_size} | "
        f"DISTS={args.w_dists} VGG={args.w_vgg} FFT={args.w_fft} WarpTemp={args.w_temp_warp} VM_aug={args.viewmodel_prob:.0%}",
        flush=True,
    )

    ema = ModelEMA(model, decay=0.995)
    perc_loss = DISTSVGGPerceptualLoss().to(device)
    fft_loss = HighFreqFFTLoss().to(device)
    edge_loss = EdgeLaplacianLoss().to(device)
    census_loss = CensusLoss().to(device)

    total_epochs = args.fp_epochs + args.qat_epochs
    start_ep = 0
    best_fp_score = -1e9
    best_qat_score = -1e9
    history: List[Dict] = []

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)

    def _set_lr(lr_val: float):
        for pg in opt.param_groups:
            pg["lr"] = lr_val

    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if "ema" in ck:
            ema.shadow.load_state_dict(ck["ema"])
        start_ep = int(ck.get("epoch", 0)) + 1
        best_fp_score = float(ck.get("best_fp_score", -1e9))
        best_qat_score = float(ck.get("best_qat_score", -1e9))
        if start_ep >= args.fp_epochs:
            model.set_qat(True)
            model.freeze_scales(True)
            ema.shadow.set_qat(True)
            ema.shadow.freeze_scales(True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, betas=(0.9, 0.99), weight_decay=1e-4)
        print(f"[resume-2x] Resumed {args.resume} at epoch {start_ep}", flush=True)

    t_global = time.time()
    for ep in range(start_ep, total_epochs):
        is_qat = ep >= args.fp_epochs
        if ep == args.fp_epochs:
            best_fp_path = os.path.join(args.out_dir, "best_fp.pt")
            if os.path.exists(best_fp_path):
                ck = torch.load(best_fp_path, map_location="cpu", weights_only=False)
                model.load_state_dict(ck.get("ema", ck["model"]))
                print(f"[phase2-2x] Loaded best EMA FP checkpoint from epoch {ck.get('epoch')}", flush=True)
            calibrate_qat_scales_2x(model, val_reds_loader, val_games_loader, val_vfi_loader, perc_loss, device)
            ema.sync_from(model)
            ema.shadow.set_qat(True)
            ema.shadow.freeze_scales(True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, betas=(0.9, 0.99), weight_decay=1e-4)

        if not is_qat:
            model.set_qat(False)
            model.freeze_scales(False)
            if ep < 2:
                lr_now = args.lr * (0.25 + 0.75 * (ep + 1) / 2.0)
            else:
                prog = (ep - 2) / max(1, args.fp_epochs - 3)
                lr_now = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            # Ramp perceptual + warped-temporal weights smoothly over first 4 epochs so base flow/SR locks in first!
            perc_ramp = min(1.0, float(ep + 1) / 4.0)
            w_tw_now = args.w_temp_warp * min(1.0, float(ep) / 4.0)
        else:
            model.set_qat(True)
            model.freeze_scales(True)
            q_ep = ep - args.fp_epochs
            prog = q_ep / max(1, args.qat_epochs - 1)
            lr_now = args.qat_lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            perc_ramp = 1.0
            w_tw_now = args.w_temp_warp

        _set_lr(lr_now)
        model.train()
        t0 = time.time()
        sum_sr, sum_vfi, sum_dists, n_steps = 0.0, 0.0, 0.0, 0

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

            lossless_f = (sr_w >= 0.90).float()
            has_lossless = bool(lossless_f.sum().item() > 0.5)
            ll_denom = lossless_f.sum().clamp(min=1.0)

            lr_3 = degrade_hr_to_lr(seq4[:, :3], TRAIN2X_LR_H, TRAIN2X_LR_W, deterministic=False)
            lr_m1, lr_0, lr_1 = lr_3[:, 0], lr_3[:, 1], lr_3[:, 2]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_m1, st0, _, _, _ = model.forward_step(lr_m1, lr_m1, None)
                pred_0, st1, _, _, _ = model.forward_step(lr_0, lr_m1, st0)

                cut_keep = (torch.rand((seq4.shape[0],), device=device) > 0.20).float()
                st1_in = st1 * cut_keep.view(-1, 1, 1, 1).to(st1.dtype) * is_3f.view(-1, 1, 1, 1).to(st1.dtype)

                pred_1, _, _, out_flow, raw_flow = model.forward_step(lr_1, lr_0, st1_in)

                # ---- 2x SR Loss (HUD-boosted Charbonnier + Edge + Anti-Boiling + DISTS/VGG/FFT) ----
                hud_w_map = 1.0 + 1.5 * ui_gt
                d1 = torch.sqrt((pred_1 - hr_1).pow(2) + 1e-6) * hud_w_map
                l_sr_pix1 = (d1.mean(dim=(1, 2, 3)) * sr_w).sum() / sr_w.sum().clamp(min=1e-4)
                l_sr_pix = (
                    0.15 * charbonnier(pred_m1, hr_m1, weights=sr_w)
                    + 0.35 * charbonnier(pred_0, hr_0, weights=sr_w)
                    + 0.65 * l_sr_pix1
                )
                l_sr_edge = 0.30 * edge_loss(pred_1, hr_1) + 0.12 * edge_loss(pred_0, hr_0)
                l_sr_temp_raw = F.l1_loss(pred_1 - pred_0, hr_1 - hr_0)
                l_sr = l_sr_pix + l_sr_edge + 0.10 * l_sr_temp_raw

                if w_tw_now > 0.0:
                    l_sr_tw = flow_warped_temporal_loss(pred_0, pred_1, hr_0, hr_1, out_flow.detach(), cut_keep)
                    l_sr = l_sr + w_tw_now * l_sr_tw

                l_dists_val = torch.tensor(0.0, device=device)
                if has_lossless:
                    d1_dists, d1_vgg = perc_loss(pred_1, hr_1)
                    l_fft_vec = fft_loss(pred_1, hr_1)
                    l_dists_val = (d1_dists * lossless_f).sum() / ll_denom
                    l_vgg_val = (d1_vgg * lossless_f).sum() / ll_denom
                    l_fft_val = (l_fft_vec * lossless_f).sum() / ll_denom
                    l_sr = l_sr + perc_ramp * (args.w_dists * l_dists_val + args.w_vgg * l_vgg_val + args.w_fft * l_fft_val)

                # ---- Full VFI Multi-Term Loss (with Viewmodel Occlusion Supervision!) ----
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
                if (n_steps % 2) == 0:
                    vfi_dists, vfi_vgg = perc_loss(vfi_pred, hr_t)
                    l_vfi = l_vfi + perc_ramp * (0.12 * vfi_dists.mean() + 0.07 * vfi_vgg.mean())
                loss = l_sr + 1.15 * l_vfi

            if not torch.isfinite(loss):
                print(f"[warn-2x] Non-finite loss at ep={ep} step={n_steps}; skipping", flush=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            # Keep EMA fresh early (first 2 epochs sync fast, then 0.995)
            if not is_qat and ep < 2:
                ema.sync_from(model)
            else:
                ema.update(model)

            sum_sr += float(l_sr.item())
            sum_vfi += float(l_vfi.item())
            sum_dists += float(l_dists_val.item())
            n_steps += 1
            if ep == start_ep and n_steps == 10:
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"[perf-2x] 10 steps in {time.time() - t0:.2f}s ({(time.time() - t0)/10*1000:.1f} ms/step) | peak_vram={peak_gb:.2f} GB",
                    flush=True,
                )

        dt = time.time() - t0
        eval_model = ema.shadow
        ev_g = evaluate_sr_2x(eval_model, val_games_loader, perc_loss, device)
        ev_r = evaluate_sr_2x(eval_model, val_reds_loader, perc_loss, device)
        ev_v = evaluate_vfi_2x(eval_model, val_vfi_loader, perc_loss, device)
        ev_vm = evaluate_vfi_2x(eval_model, val_vm_loader, perc_loss, device, max_batches=25)
        score = composite_2x_score(ev_g, ev_r, ev_v, ev_vm)

        phase_tag = "QAT" if is_qat else "FP "
        print(
            f"[{phase_tag} {ep+1:02d}/{total_epochs:02d}] lr={lr_now:.2e} {dt:.1f}s | "
            f"GAMES={ev_g['psnr']:.2f}dB(+{ev_g['gain_db']:.2f}) DISTS={ev_g['dists']:.4f}({ev_g['dists_vs_cr_pct']:+.1f}%) wSh={ev_g['warped_shimmer_pct']:+.1f}% | "
            f"REDS={ev_r['psnr']:.2f}dB(+{ev_r['gain_db']:.2f}) DISTS={ev_r['dists']:.4f} | "
            f"VFI={ev_v['vfi_psnr']:.2f}dB(onSR={ev_v['vfi_on_sr_psnr']:.2f}) VM_VFI={ev_vm['vfi_psnr']:.2f}dB | score={score:.3f}",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "phase": "qat" if is_qat else "fp",
            "lr": lr_now,
            "sec": round(dt, 2),
            "train_dists": round(sum_dists / max(1, n_steps), 5),
            "games": ev_g,
            "reds": ev_r,
            "vfi": ev_v,
            "vfi_viewmodel": ev_vm,
            "score": score,
        }
        history.append(rec)
        with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        ck_obj = {
            "epoch": ep,
            "model": model.state_dict(),
            "ema": ema.shadow.state_dict(),
            "best_fp_score": best_fp_score,
            "best_qat_score": best_qat_score,
            "metrics": rec,
        }
        torch.save(ck_obj, os.path.join(args.out_dir, "latest.pt"))

        if not is_qat and score > best_fp_score:
            best_fp_score = score
            ck_obj["best_fp_score"] = best_fp_score
            torch.save(ck_obj, os.path.join(args.out_dir, "best_fp.pt"))
            if ep >= 3 or args.max_steps > 0:
                save_visual_2x(eval_model, val_games_ds, val_reds_ds, os.path.join(args.out_dir, "vis", "best_fp_compare.png"), device, tag=f"FP ep{ep+1}")
        elif is_qat and score > best_qat_score:
            best_qat_score = score
            ck_obj["best_qat_score"] = best_qat_score
            torch.save(ck_obj, os.path.join(args.out_dir, "best_qat.pt"))
            save_visual_2x(eval_model, val_games_ds, val_reds_ds, os.path.join(args.out_dir, "vis", "best_qat_compare.png"), device, tag=f"INT8 ep{ep+1}")

    best_q = os.path.join(args.out_dir, "best_qat.pt")
    if os.path.exists(best_q):
        ck = torch.load(best_q, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("ema", ck["model"]))
        model.set_qat(True)
        model.freeze_scales(True)
        onnx_out = os.path.join(args.out_dir, "xdna_omni_2x_480x272_int8.onnx")
        export_xdna_omni_2x_onnx(model.cpu(), onnx_out, H=272, W=480)
        verify_parity_2x(model.cpu(), onnx_out, H=272, W=480)
    print(f"[done-2x] XDNA-Omni-2x complete in {(time.time() - t_global)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
