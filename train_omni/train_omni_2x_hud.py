"""
XDNA-Omni Performance v2 (HUD/Text + 576p-Matched Perceptual Fine-Tune & XINT8 QAT).

Fine-tunes directly from converged `xdna_omni_2x_v1/best_fp.pt` while keeping the EXACT
silicon-locked `omni2x_J_480x272_c24_32_r0` architecture (1,001,024 params, 998.2 KB ONNX,
234 nodes, metaDef=1, 6.19 ms on X20 Z2E, 0.000 LSB parity, zero C++ changes):

  1. Rich TrueType Game HUD & Small-Text Augmentation (`hud_text_aug.py`):
     32 authentic PC/UI TrueType fonts (9-22 px sans, bold, mono, serif) rendering translucent
     inventory/crafting tooltip cards, floating world-space `[E]` prompts over 3D scenes,
     multi-line subtitles, hotbars with stack counts, compass ticks, HP/ammo widgets, and
     crisp 1px outlines/shadows on 55% of training sequences.
  2. Exact Steam `1024x576 -> 1920x1080` Path Parity (50/50 split inside EVERY batch!):
     - Half of each batch runs exact `540p -> 1080p` (`224x128 -> 448x256`, `res_scale=1.0`).
     - Half runs the EXACT `ally_fg_vk.cpp` + `sr_upscale.comp` Steam `576p` path:
       `HR (448x256) -> lr_576 (239x137) -> bilinear(lr_540, 224x128) -> NPU`
       reconstructed with `CatmullRom(lr_576) + (504/540) * delta`!
  3. Targeted Text-Stroke Loss Supervision:
     - Separate `text_mask` (dilated 1px around glyph strokes, outlines, 1px borders/ticks)
       gets `5.7x` Charbonnier weight + dedicated text-masked Sobel+Laplacian sharpness loss,
       making 9-16 px HUD text dramatically crisper WITHOUT oversharpening 3D foliage/scenes!
  4. Retains full `DISTS (0.38) + VGG (0.09) + HighFreqFFT (0.09) + Flow-Warped Anti-Boiling (0.45)`
     + 32% Held-Viewmodel Occlusion Cutouts + EMA (0.995) + HUD-inclusive XINT8 QAT calibration.
  5. Dedicated quantitative & visual HUD/Text validation (`HUD_576` & `HUD_540` text-region PSNR &
     edge error) compared directly against Catmull-Rom AND `xdna_omni_2x_v1` INT8!
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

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
    decode_sr_residual,
    s2d_2x,
    synthesize_vfi_crop_exact,
)
from model_omni_2x import XDNAOmni2x, unpack_4x4_residual
from export_xdna_omni_2x import export_xdna_omni_2x_onnx, verify_parity_2x
from hud_text_aug import discover_fonts, draw_rich_game_hud
from train_omni import (
    _BinPool,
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
from train_omni_2x import (
    TRAIN2X_HR_W,
    TRAIN2X_HR_H,
    TRAIN2X_LR_W,
    TRAIN2X_LR_H,
    VAL2X_SR_W,
    VAL2X_SR_H,
    VAL2X_LR_W,
    VAL2X_LR_H,
    composite_viewmodel_cutout,
    _crop_2x,
    _pan_still_quad_2x,
    ValSR2xClipDataset,
    ValSR2xGamesDataset,
    ValVFI2xDataset,
    evaluate_vfi_2x,
)

# Exact 1024/1920 = 576/1080 = 8/15 = 0.53333 intermediate Steam resolution geometry
TRAIN_576_W, TRAIN_576_H = 239, 137  # 239/448=0.5335, 137/256=0.5352
VAL_576_W, VAL_576_H = 273, 171      # 273/512=0.5332, 171/320=0.5344
RES_SCALE_576 = 504.0 / 540.0        # exact (1080 - 576) / (1080 - 540) from sr_upscale.comp


class MaskedEdgeLaplacianLoss(nn.Module):
    """Per-pixel Sobel + Laplacian edge error with optional spatial mask (for text strokes!)."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = kx.transpose(2, 3).contiguous()
        lap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("kx", kx.expand(3, 1, 3, 3).contiguous())
        self.register_buffer("ky", ky.expand(3, 1, 3, 3).contiguous())
        self.register_buffer("lap", lap.expand(3, 1, 3, 3).contiguous())

    def error_map(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        ex = (F.conv2d(p, self.kx, padding=1, groups=3) - F.conv2d(t, self.kx, padding=1, groups=3)).abs()
        ey = (F.conv2d(p, self.ky, padding=1, groups=3) - F.conv2d(t, self.ky, padding=1, groups=3)).abs()
        el = (F.conv2d(p, self.lap, padding=1, groups=3) - F.conv2d(t, self.lap, padding=1, groups=3)).abs()
        return (0.35 * (ex + ey) + 0.50 * el).mean(dim=1, keepdim=True)  # [B, 1, H, W]

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emap = self.error_map(pred, target)
        m = mask.float()
        return (emap * m).sum() / m.sum().clamp(min=1.0)


def blend_hud_onto_seq(frames: List[np.ndarray], hud_u8: np.ndarray, hud_a: np.ndarray) -> List[np.ndarray]:
    sel = hud_a > 0.02
    if not np.any(sel):
        return frames
    a_s = hud_a[sel, None]
    om_s = 1.0 - a_s
    h_s = hud_u8[sel].astype(np.float32) * a_s
    out = []
    for im in frames:
        c = im.copy()
        c[sel] = np.clip(im[sel].astype(np.float32) * om_s + h_s, 0.0, 255.0).astype(np.uint8)
        out.append(c)
    return out


class MixedOmni2xHudTrainDataset(Dataset):
    """Joint 540p/576p->1080p SR + 2x/3x/4x VFI dataset with Rich TrueType HUD/Text + Viewmodel Cutouts."""

    def __init__(
        self,
        sr_data_dir: str,
        vfi_data_dir: str,
        epoch_samples: int = 14400,
        hud_prob: float = 0.55,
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
        fg = discover_fonts()
        print(
            f"[data:omni-2x-hud] seq7={len(self.seq7):,} (30%) | tri={len(self.tri):,} (8%) | "
            f"reds={len(self.reds):,} (22%) | games={len(self.games):,} (28%) | lsdir={len(self.lsdir):,} (12%) | "
            f"hud={hud_prob:.0%} vm={viewmodel_prob:.0%} fonts={len(fg['all'])} ({epoch_samples:,}/ep)",
            flush=True,
        )
        assert len(self.seq7) > 0 and len(self.reds) > 0 and len(self.games) > 0
        assert len(fg["all"]) >= 4, f"Expected real TTF fonts in /workspace/fonts, found {len(fg['all'])}"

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

        # Spatial/temporal flips BEFORE HUD so TrueType text is always upright & readable!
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

        # Rich TrueType 2D Static HUD & Small-Text Overlay (ON TOP of 3D world + viewmodel!)
        if self.hud_prob > 0.0 and rng.random() < self.hud_prob:
            hud_u8, hud_a, text_m = draw_rich_game_hud(TRAIN2X_HR_H, TRAIN2X_HR_W, rng, dense=False)
            fm1, f0, ft, f1 = blend_hud_onto_seq([fm1, f0, ft, f1], hud_u8, hud_a)
            ui_gt_u8 = (hud_a > 0.25).astype(np.uint8) * 255
            text_m_u8 = np.clip(np.round(text_m * 255.0), 0, 255).astype(np.uint8)
        else:
            ui_gt_u8 = np.zeros((TRAIN2X_HR_H, TRAIN2X_HR_W), dtype=np.uint8)
            text_m_u8 = np.zeros((TRAIN2X_HR_H, TRAIN2X_HR_W), dtype=np.uint8)

        def to_t(im: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))

        return (
            to_t(fm1),
            to_t(f0),
            to_t(f1),
            to_t(ft),
            torch.tensor(alpha, dtype=torch.float32),
            torch.from_numpy(ui_gt_u8).unsqueeze(0),
            torch.from_numpy(text_m_u8).unsqueeze(0),
            torch.tensor(sr_w, dtype=torch.float32),
            torch.tensor(is_3frame, dtype=torch.float32),
        )


class ValHudTextGamesDataset(Dataset):
    """Deterministic unseen PC Games + dense realistic TrueType HUD/Text (512x320) validation pool."""

    def __init__(self, bin_path: str, idx_path: str):
        self.pool = _BinPool(bin_path, idx_path)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i: int):
        img = self.pool.read_img(self.pool.idx[i, 0], self.pool.idx[i, 1])
        H, W = img.shape[:2]
        rng = np.random.default_rng(70000 + i)
        vx = float(rng.uniform(-3.0, 3.0))
        vy = float(rng.uniform(-2.0, 2.0))
        cx0 = (W - VAL2X_SR_W) * 0.5
        cy0 = (H - VAL2X_SR_H) * 0.5
        fs = []
        for k in range(4):
            dt = k - 1.5
            M = np.array([[1.0, 0.0, -(cx0 + vx * dt)], [0.0, 1.0, -(cy0 + vy * dt)]], dtype=np.float32)
            fs.append(cv2.warpAffine(img, M, (VAL2X_SR_W, VAL2X_SR_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
        hud_u8, hud_a, text_m = draw_rich_game_hud(VAL2X_SR_H, VAL2X_SR_W, rng, dense=True)
        fs = blend_hud_onto_seq(fs, hud_u8, hud_a)
        arr = np.stack(fs, axis=0)
        text_u8 = np.clip(np.round(text_m * 255.0), 0, 255).astype(np.uint8)
        return (
            torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))),
            torch.from_numpy(text_u8).unsqueeze(0),
        )


def _degrade_576_exact(hr_seq: torch.Tensor, lr_h: int, lr_w: int, deterministic: bool = False) -> torch.Tensor:
    """
    Phase-exact sub-pixel degradation for non-integer 1080p -> 576p (1.875x).
    Avoids PyTorch mode='area' (adaptive_avg_pool2d) integer-boundary phase jitter (-2.4 dB bug!).
    """
    B, T, C, _, _ = hr_seq.shape
    flat = hr_seq.reshape(B * T, C, hr_seq.shape[3], hr_seq.shape[4])
    if deterministic:
        return F.interpolate(flat, size=(lr_h, lr_w), mode="bicubic", align_corners=False, antialias=True).view(B, T, C, lr_h, lr_w).clamp(0.0, 1.0)
    out = torch.empty((B, T, C, lr_h, lr_w), device=hr_seq.device, dtype=hr_seq.dtype)
    for b in range(B):
        clip = hr_seq[b]
        u = torch.rand(1).item()
        if u < 0.35:
            out[b] = F.interpolate(clip, size=(lr_h, lr_w), mode="bicubic", align_corners=False, antialias=True)
        elif u < 0.65:
            a = float(torch.empty(1).uniform_(0.25, 0.70).item())
            out[b] = a * F.interpolate(clip, size=(lr_h, lr_w), mode="nearest") + (1.0 - a) * F.interpolate(
                clip, size=(lr_h, lr_w), mode="bilinear", align_corners=False, antialias=True
            )
        elif u < 0.85:
            out[b] = F.interpolate(clip, size=(lr_h, lr_w), mode="bilinear", align_corners=False, antialias=True)
        else:
            base_lr = F.interpolate(clip, size=(lr_h, lr_w), mode="bicubic", align_corners=False, antialias=True)
            k = torch.tensor([0.30, 1.0, 0.30], device=clip.device, dtype=clip.dtype)
            k = k / k.sum()
            k2d = (k[:, None] * k[None, :]).view(1, 1, 3, 3).expand(3, 1, 3, 3)
            blur_lr = F.conv2d(F.pad(base_lr, (1, 1, 1, 1), mode="reflect"), k2d, groups=3)
            out[b] = base_lr + float(torch.empty(1).uniform_(0.15, 0.40).item()) * (base_lr - blur_lr)
    if torch.rand(1).item() < 0.12:
        out = out + torch.randn_like(out) * 0.004
    return out.clamp(0.0, 1.0)


def make_576p_inputs(hr_seq: torch.Tensor, lr576_h: int, lr576_w: int, lr540_h: int, lr540_w: int, deterministic: bool):
    """Exact Steam 1024x576 -> ally_fg_vk.cpp VK_FILTER_LINEAR -> 960x540 NPU input pipeline."""
    B, T, C, _, _ = hr_seq.shape
    lr_576 = _degrade_576_exact(hr_seq, lr576_h, lr576_w, deterministic=deterministic)
    lr_540 = F.interpolate(
        lr_576.reshape(B * T, C, lr576_h, lr576_w),
        size=(lr540_h, lr540_w),
        mode="bilinear",
        align_corners=False,
    ).view(B, T, C, lr540_h, lr540_w).clamp(0.0, 1.0)
    return lr_540, lr_576


def forward_step_mixed_540_576(
    model: XDNAOmni2x,
    lr_curr: torch.Tensor,
    lr_prev: torch.Tensor,
    in_state: torch.Tensor,
    base_lr_a: torch.Tensor,
    base_lr_b: torch.Tensor,
    half: int,
):
    """
    Single batched NPU forward for a 50/50 split batch:
      - [:half] exact 540p -> 1080p (CatmullRom on lr_540, res_scale=1.0)
      - [half:] exact Steam 576p -> 540p -> 1080p (CatmullRom on lr_576, res_scale=504/540)
    """
    B, _, lr_h, lr_w = lr_curr.shape
    hr_h, hr_w = lr_h * 2, lr_w * 2
    H_orig, W_orig = lr_h // 2, lr_w // 2
    in_curr = s2d_2x(lr_curr * 2.0 - 1.0)
    in_prev = s2d_2x(lr_prev * 2.0 - 1.0)
    if in_state is None:
        in_state = torch.zeros((B, model.state_ch, H_orig, W_orig), dtype=lr_curr.dtype, device=lr_curr.device)

    out_res, next_state, out_flow, raw_flow = model.forward_raw(in_curr, in_prev, in_state)
    base_a = catmull_rom_5tap_torch(base_lr_a, hr_h, hr_w)
    base_b = catmull_rom_5tap_torch(base_lr_b, hr_h, hr_w)
    base = torch.cat([base_a, base_b], dim=0)
    scale_vec = torch.cat(
        [
            torch.ones((half, 1, 1, 1), device=lr_curr.device, dtype=base.dtype),
            torch.full((B - half, 1, 1, 1), RES_SCALE_576, device=lr_curr.device, dtype=base.dtype),
        ],
        dim=0,
    )
    delta = decode_sr_residual(unpack_4x4_residual(out_res)) * scale_vec
    hr_pred = torch.clamp(base + delta, 0.0, 1.0)
    return hr_pred, next_state, out_res, out_flow, raw_flow


@torch.no_grad()
def evaluate_sr_2x_path(
    model: XDNAOmni2x,
    loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    device: torch.device,
    use_576: bool = False,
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
        if use_576:
            lr_npu, lr_base = make_576p_inputs(hr_seq, VAL_576_H, VAL_576_W, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
            r_sc = RES_SCALE_576
        else:
            lr_npu = degrade_hr_to_lr(hr_seq, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
            lr_base = lr_npu
            r_sc = 1.0

        state, prev_p, prev_b, prev_g = None, None, None, None
        for t in range(hr_seq.shape[1]):
            lr_c = lr_npu[:, t]
            lr_p = lr_npu[:, t - 1] if t > 0 else lr_c
            gt = hr_seq[:, t]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, state, _, out_flow, _ = model.forward_step(lr_c, lr_p, state, base_lr_curr=lr_base[:, t], res_scale=r_sc)
                base = catmull_rom_5tap_torch(lr_base[:, t], VAL2X_SR_H, VAL2X_SR_W)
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
def evaluate_hud_text_2x(
    model: XDNAOmni2x,
    loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    masked_edge_fn: MaskedEdgeLaplacianLoss,
    device: torch.device,
    use_576: bool = True,
    max_batches: int = 30,
) -> Dict[str, float]:
    """Evaluate dedicated HUD/Small-Text clarity (masked text-stroke PSNR & edge L1 + full DISTS)."""
    model.eval()
    txt_psnr_m, txt_psnr_b = [], []
    txt_edge_m, txt_edge_b = [], []
    full_psnr_m, full_dists_m = [], []
    for bi, (clip_u8, text_u8) in enumerate(loader):
        if bi >= max_batches:
            break
        hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
        tmask = (text_u8.to(device, non_blocking=True).float() > 64.0).float()  # [B, 1, H, W]
        if use_576:
            lr_npu, lr_base = make_576p_inputs(hr_seq, VAL_576_H, VAL_576_W, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
            r_sc = RES_SCALE_576
        else:
            lr_npu = degrade_hr_to_lr(hr_seq, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
            lr_base = lr_npu
            r_sc = 1.0

        st = None
        for t in range(hr_seq.shape[1]):
            lr_c = lr_npu[:, t]
            lr_p = lr_npu[:, t - 1] if t > 0 else lr_c
            gt = hr_seq[:, t]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, st, _, _, _ = model.forward_step(lr_c, lr_p, st, base_lr_curr=lr_base[:, t], res_scale=r_sc)
                base = catmull_rom_5tap_torch(lr_base[:, t], VAL2X_SR_H, VAL2X_SR_W)
            if t == hr_seq.shape[1] - 1:
                m3 = tmask.expand_as(gt)
                denom = m3.sum().clamp(min=1.0)
                mse_m = ((pred.float() - gt.float()).pow(2) * m3).sum() / denom
                mse_b = ((base.float() - gt.float()).pow(2) * m3).sum() / denom
                txt_psnr_m.append(float(-10.0 * torch.log10(mse_m.clamp(min=1e-10)).item()))
                txt_psnr_b.append(float(-10.0 * torch.log10(mse_b.clamp(min=1e-10)).item()))
                txt_edge_m.append(float(masked_edge_fn(pred, gt, tmask).item()))
                txt_edge_b.append(float(masked_edge_fn(base, gt, tmask).item()))
                full_psnr_m.append(batch_psnr(pred, gt))
                dm, _ = perc_fn(pred, gt)
                full_dists_m.append(float(dm.mean().item()))

    tp_m = float(np.mean(txt_psnr_m))
    tp_b = float(np.mean(txt_psnr_b))
    te_m = float(np.mean(txt_edge_m))
    te_b = float(np.mean(txt_edge_b))
    return {
        "text_psnr": tp_m,
        "text_gain_db": tp_m - tp_b,
        "text_edge_l1": te_m,
        "text_edge_vs_cr_pct": 100.0 * (te_m / max(1e-6, te_b) - 1.0),
        "psnr": float(np.mean(full_psnr_m)),
        "dists": float(np.mean(full_dists_m)),
    }


@torch.no_grad()
def save_visual_hud_compare(
    v1_model: XDNAOmni2x,
    v2_model: XDNAOmni2x,
    val_hud_ds: ValHudTextGamesDataset,
    val_games_ds: ValSR2xGamesDataset,
    out_path: str,
    device: torch.device,
    tag: str = "v2-HUD",
):
    """Save 4-column 3x zoomed comparison PNG (576p Catmull-Rom | Omni-Perf v1 INT8 | New | 1080p GT)
    covering 4 dense HUD/Text crops + 2 natural PC game texture crops along the exact Steam 576p path!"""
    v1_model.eval()
    v2_model.eval()
    rows = []

    def add_row(label: str, hr_seq: torch.Tensor, focus_mask: np.ndarray = None):
        lr_npu, lr_base = make_576p_inputs(hr_seq, VAL_576_H, VAL_576_W, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
        st1 = st2 = None
        p1 = p2 = None
        for t in range(hr_seq.shape[1]):
            lc, lp, lb = lr_npu[:, t], lr_npu[:, max(0, t - 1)], lr_base[:, t]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p1, st1, _, _, _ = v1_model.forward_step(lc, lp, st1, base_lr_curr=lb, res_scale=RES_SCALE_576)
                p2, st2, _, _, _ = v2_model.forward_step(lc, lp, st2, base_lr_curr=lb, res_scale=RES_SCALE_576)
        gt = hr_seq[:, -1]
        cr = catmull_rom_5tap_torch(lr_base[:, -1], VAL2X_SR_H, VAL2X_SR_W)

        ps = 144
        half = ps // 2
        if focus_mask is not None and focus_mask.max() > 0:
            score_map = cv2.boxFilter(focus_mask.astype(np.float32), -1, (ps, ps))
            sub = score_map[half:-half, half:-half]
            cy, cx = np.unravel_index(np.argmax(sub), sub.shape)
            y0, x0 = int(cy), int(cx)
        else:
            gt_np = (gt[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            gray = cv2.cvtColor(gt_np, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            energy = cv2.boxFilter(np.hypot(gx, gy), -1, (ps, ps))
            cy, cx = np.unravel_index(np.argmax(energy[half:-half, half:-half]), energy[half:-half, half:-half].shape)
            y0, x0 = int(cy), int(cx)

        cols = []
        for cname, ten in [("576p Catmull-Rom", cr), ("Perf v1 INT8", p1), (f"Perf {tag}", p2), ("1080p GT", gt)]:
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

    for idx in [0, 3, 7, 14]:
        if idx < len(val_hud_ds):
            clip_u8, tmask_u8 = val_hud_ds[idx]
            add_row(f"HUD#{idx}", clip_u8.unsqueeze(0).to(device).float() * (1.0 / 255.0), tmask_u8[0].numpy())
    for idx in [0, 12]:
        if idx < len(val_games_ds):
            clip_u8 = val_games_ds[idx]
            add_row(f"Game#{idx}", clip_u8.unsqueeze(0).to(device).float() * (1.0 / 255.0), None)

    hdiv = np.full((4, rows[0].shape[1], 3), 12, dtype=np.uint8)
    grid = rows[0]
    for r in rows[1:]:
        grid = np.vstack([grid, hdiv, r])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"[vis-2x-hud] Saved 3x zoom HUD+Game comparison -> {out_path}", flush=True)


@torch.no_grad()
def calibrate_qat_scales_2x_hud(
    model: XDNAOmni2x,
    val_reds_loader: DataLoader,
    val_games_loader: DataLoader,
    val_hud_loader: DataLoader,
    val_vfi_loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    masked_edge_fn: MaskedEdgeLaplacianLoss,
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

    # Calibrate across natural 540p, natural 576p, crisp HUD/text 576p, AND VFI!
    for loader, use_576 in ((val_reds_loader, False), (val_games_loader, False), (val_games_loader, True)):
        for bi, clip_u8 in enumerate(loader):
            if bi >= 6:
                break
            hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
            if use_576:
                lr_seq, _ = make_576p_inputs(hr_seq, VAL_576_H, VAL_576_W, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
            else:
                lr_seq = degrade_hr_to_lr(hr_seq, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
            st = None
            for t in range(hr_seq.shape[1]):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, st, _, _, _ = model.forward_step(lr_seq[:, t], lr_seq[:, max(0, t - 1)], st)

    for bi, (clip_u8, _) in enumerate(val_hud_loader):
        if bi >= 8:
            break
        hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
        lr_seq, _ = make_576p_inputs(hr_seq, VAL_576_H, VAL_576_W, VAL2X_LR_H, VAL2X_LR_W, deterministic=True)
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
            v = float(np.percentile(act_maxes[name], 96))
            mod.scale.copy_(nearest_pow2_scale(torch.tensor(max(v, 1e-5), device=device)))
            mod.ema_max.fill_(v)
        elif isinstance(mod, QConv2d):
            ws = nearest_pow2_scale(mod.conv.weight.detach().abs().amax().float().clamp(min=1e-5), 127.0, -10, 2)
            bs = nearest_pow2_scale(mod.conv.bias.detach().abs().amax().float().clamp(min=1e-5), 127.0, -14, 2)
            mod.w_scale.copy_(ws)
            mod.b_scale.copy_(bs)

    model.set_qat(True)
    model.freeze_scales(True)
    ev_g540 = evaluate_sr_2x_path(model, val_games_loader, perc_fn, device, use_576=False)
    ev_g576 = evaluate_sr_2x_path(model, val_games_loader, perc_fn, device, use_576=True)
    ev_h576 = evaluate_hud_text_2x(model, val_hud_loader, perc_fn, masked_edge_fn, device, use_576=True)
    ev_v = evaluate_vfi_2x(model, val_vfi_loader, perc_fn, device)
    print(
        f"[cal-2x-hud] Zero-shot XINT8 PTQ: G540={ev_g540['psnr']:.2f}dB DISTS={ev_g540['dists']:.4f} | "
        f"G576={ev_g576['psnr']:.2f}dB DISTS={ev_g576['dists']:.4f} | "
        f"HUD576_TXT={ev_h576['text_psnr']:.2f}dB({ev_h576['text_gain_db']:+.2f}dB, edge={ev_h576['text_edge_vs_cr_pct']:+.1f}%) | "
        f"VFI={ev_v['vfi_psnr']:.2f}dB",
        flush=True,
    )


def composite_2x_hud_score(
    ev_g540: Dict[str, float],
    ev_g576: Dict[str, float],
    ev_h576: Dict[str, float],
    ev_h540: Dict[str, float],
    ev_r540: Dict[str, float],
    ev_v: Dict[str, float],
    ev_vm: Dict[str, float],
) -> float:
    mean_dists = (ev_g540["dists"] + ev_g576["dists"] + ev_r540["dists"]) / 3.0
    mean_psnr = (ev_g540["psnr"] + ev_g576["psnr"] + ev_r540["psnr"]) / 3.0
    shimmer_pen = (
        0.025 * max(0.0, ev_g540["warped_shimmer_pct"])
        + 0.025 * max(0.0, ev_g576["warped_shimmer_pct"])
        + 0.025 * max(0.0, ev_r540["warped_shimmer_pct"])
    )
    hud_term = (
        0.65 * ev_h576["text_psnr"]
        + 0.30 * ev_h540["text_psnr"]
        - 22.0 * ev_h576["text_edge_l1"]
        - 10.0 * ev_h540["text_edge_l1"]
    )
    return (
        -38.0 * mean_dists
        - 12.0 * ev_v["vfi_on_sr_dists"]
        + 0.40 * mean_psnr
        + hud_term
        + 0.65 * ev_v["vfi_psnr"]
        + 0.25 * ev_vm["vfi_psnr"]
        - shimmer_pen
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr-data-dir", required=True)
    ap.add_argument("--vfi-data-dir", required=True)
    ap.add_argument("--init-fp-ckpt", required=True)
    ap.add_argument("--v1-qat-ckpt", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epoch-samples", type=int, default=14400)
    ap.add_argument("--fp-epochs", type=int, default=10)
    ap.add_argument("--qat-epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--qat-lr", type=float, default=4.0e-5)
    ap.add_argument("--hud-prob", type=float, default=0.55)
    ap.add_argument("--viewmodel-prob", type=float, default=0.32)
    ap.add_argument("--w-dists", type=float, default=0.38)
    ap.add_argument("--w-vgg", type=float, default=0.09)
    ap.add_argument("--w-fft", type=float, default=0.09)
    ap.add_argument("--w-temp-warp", type=float, default=0.45)
    ap.add_argument("--w-text-edge", type=float, default=0.65)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    assert args.batch_size >= 2 and (args.batch_size % 2 == 0), "batch-size must be even for 50/50 540p+576p split"
    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    train_ds = MixedOmni2xHudTrainDataset(
        args.sr_data_dir,
        args.vfi_data_dir,
        epoch_samples=args.epoch_samples,
        hud_prob=args.hud_prob,
        viewmodel_prob=args.viewmodel_prob,
    )
    val_reds_ds = ValSR2xClipDataset(os.path.join(args.sr_data_dir, "reds_val.bin"), os.path.join(args.sr_data_dir, "reds_val.idx.npy"))
    val_games_ds = ValSR2xGamesDataset(os.path.join(args.sr_data_dir, "games_val.bin"), os.path.join(args.sr_data_dir, "games_val.idx.npy"))
    val_hud_ds = ValHudTextGamesDataset(os.path.join(args.sr_data_dir, "games_val.bin"), os.path.join(args.sr_data_dir, "games_val.idx.npy"))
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
    val_hud_loader = DataLoader(val_hud_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    val_vfi_loader = DataLoader(val_vfi_ds, batch_size=12, shuffle=False, num_workers=2, pin_memory=True)
    val_vm_loader = DataLoader(val_vm_ds, batch_size=12, shuffle=False, num_workers=2, pin_memory=True)

    # Load generator from converged v1 best_fp.pt EMA weights
    model = XDNAOmni2x().to(device=device, memory_format=torch.channels_last)
    ck_init = torch.load(args.init_fp_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck_init.get("ema", ck_init["model"]))
    model.set_qat(False)
    model.freeze_scales(False)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 1_001_024, f"Unexpected param count {n_params}"
    print(
        f"[train-2x-hud] Loaded v1 FP init from {args.init_fp_ckpt} (ep={ck_init.get('epoch')}) | "
        f"params={n_params:,} | ep={args.fp_epochs}+{args.qat_epochs} bs={args.batch_size} | "
        f"hud={args.hud_prob:.0%} 576p_mix=50% text_edge={args.w_text_edge} WarpTemp={args.w_temp_warp}",
        flush=True,
    )

    ema = ModelEMA(model, decay=0.995)

    # Reference v1 INT8 model for apples-to-apples HUD/Text + 576p comparison
    v1_ref = XDNAOmni2x().to(device=device, memory_format=torch.channels_last)
    if args.v1_qat_ckpt and os.path.exists(args.v1_qat_ckpt):
        ck_v1q = torch.load(args.v1_qat_ckpt, map_location="cpu", weights_only=False)
        v1_ref.set_qat(True)
        v1_ref.freeze_scales(True)
        v1_ref.load_state_dict(ck_v1q.get("ema", ck_v1q["model"]))
    else:
        v1_ref.load_state_dict(ck_init.get("ema", ck_init["model"]))
    v1_ref.eval()

    perc_loss = DISTSVGGPerceptualLoss().to(device)
    fft_loss = HighFreqFFTLoss().to(device)
    edge_loss = EdgeLaplacianLoss().to(device)
    masked_edge_loss = MaskedEdgeLaplacianLoss().to(device)
    census_loss = CensusLoss().to(device)

    # Measure exact v1 INT8 baseline across ALL metrics (including 576p & HUD Text!)
    ev_g540_0 = evaluate_sr_2x_path(v1_ref, val_games_loader, perc_loss, device, use_576=False)
    ev_g576_0 = evaluate_sr_2x_path(v1_ref, val_games_loader, perc_loss, device, use_576=True)
    ev_h576_0 = evaluate_hud_text_2x(v1_ref, val_hud_loader, perc_loss, masked_edge_loss, device, use_576=True)
    ev_h540_0 = evaluate_hud_text_2x(v1_ref, val_hud_loader, perc_loss, masked_edge_loss, device, use_576=False)
    ev_r540_0 = evaluate_sr_2x_path(v1_ref, val_reds_loader, perc_loss, device, use_576=False)
    ev_v0 = evaluate_vfi_2x(v1_ref, val_vfi_loader, perc_loss, device)
    ev_vm0 = evaluate_vfi_2x(v1_ref, val_vm_loader, perc_loss, device, max_batches=25)
    base_score = composite_2x_hud_score(ev_g540_0, ev_g576_0, ev_h576_0, ev_h540_0, ev_r540_0, ev_v0, ev_vm0)
    print(
        f"[v1-INT8 BASE] G540={ev_g540_0['psnr']:.2f}dB({ev_g540_0['gain_db']:+.2f}) DISTS={ev_g540_0['dists']:.4f} wSh={ev_g540_0['warped_shimmer_pct']:+.1f}% | "
        f"G576={ev_g576_0['psnr']:.2f}dB({ev_g576_0['gain_db']:+.2f}) DISTS={ev_g576_0['dists']:.4f} | "
        f"HUD576_TXT={ev_h576_0['text_psnr']:.2f}dB({ev_h576_0['text_gain_db']:+.2f}dB, edge={ev_h576_0['text_edge_vs_cr_pct']:+.1f}%) | "
        f"HUD540_TXT={ev_h540_0['text_psnr']:.2f}dB({ev_h540_0['text_gain_db']:+.2f}dB) | "
        f"VFI={ev_v0['vfi_psnr']:.2f}dB VM={ev_vm0['vfi_psnr']:.2f}dB | score={base_score:.3f}",
        flush=True,
    )

    total_epochs = args.fp_epochs + args.qat_epochs
    start_ep = 0
    best_fp_score = -1e9
    best_qat_score = -1e9
    history: List[Dict] = [
        {
            "epoch": -1,
            "phase": "v1_int8_baseline",
            "games_540": ev_g540_0,
            "games_576": ev_g576_0,
            "hud_576": ev_h576_0,
            "hud_540": ev_h540_0,
            "reds_540": ev_r540_0,
            "vfi": ev_v0,
            "vfi_viewmodel": ev_vm0,
            "score": base_score,
        }
    ]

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
        print(f"[resume-2x-hud] Resumed {args.resume} at epoch {start_ep}", flush=True)

    t_global = time.time()
    half = args.batch_size // 2

    for ep in range(start_ep, total_epochs):
        is_qat = ep >= args.fp_epochs
        if ep == args.fp_epochs:
            best_fp_path = os.path.join(args.out_dir, "best_fp.pt")
            if os.path.exists(best_fp_path):
                ck = torch.load(best_fp_path, map_location="cpu", weights_only=False)
                model.load_state_dict(ck.get("ema", ck["model"]))
                print(f"[phase2-2x-hud] Loaded best EMA FP checkpoint from epoch {ck.get('epoch')}", flush=True)
            calibrate_qat_scales_2x_hud(
                model, val_reds_loader, val_games_loader, val_hud_loader, val_vfi_loader,
                perc_loss, masked_edge_loss, device,
            )
            ema.sync_from(model)
            ema.shadow.set_qat(True)
            ema.shadow.freeze_scales(True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, betas=(0.9, 0.99), weight_decay=1e-4)

        if not is_qat:
            model.set_qat(False)
            model.freeze_scales(False)
            prog = ep / max(1, args.fp_epochs - 1)
            lr_now = args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        else:
            model.set_qat(True)
            model.freeze_scales(True)
            q_ep = ep - args.fp_epochs
            prog = q_ep / max(1, args.qat_epochs - 1)
            lr_now = args.qat_lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        _set_lr(lr_now)
        model.train()
        t0 = time.time()
        sum_sr, sum_txt, sum_vfi, n_steps = 0.0, 0.0, 0.0, 0

        for fm1_u8, f0_u8, f1_u8, ft_u8, alpha, ui_gt_u8, text_m_u8, sr_w, is_3f in train_loader:
            if args.max_steps > 0 and n_steps >= args.max_steps:
                break

            seq4 = torch.stack([fm1_u8, f0_u8, f1_u8, ft_u8], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
            seq4 = augment_color_seq(seq4)
            hr_m1, hr_0, hr_1, hr_t = seq4[:, 0], seq4[:, 1], seq4[:, 2], seq4[:, 3]
            alpha = alpha.to(device, non_blocking=True)
            ui_gt = (ui_gt_u8.to(device, non_blocking=True).float() > 127.0).float()
            text_m = text_m_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
            sr_w = sr_w.to(device, non_blocking=True)
            is_3f = is_3f.to(device, non_blocking=True)

            lossless_f = (sr_w >= 0.90).float()
            has_lossless = bool(lossless_f.sum().item() > 0.5)
            ll_denom = lossless_f.sum().clamp(min=1.0)
            has_text = bool(text_m.sum().item() > 25.0)

            # 50/50 split inside EVERY batch: [:half] exact 540p, [half:] exact Steam 576p->bilinear 540p!
            hr3 = seq4[:, :3]
            lr540_a = degrade_hr_to_lr(hr3[:half], TRAIN2X_LR_H, TRAIN2X_LR_W, deterministic=False)
            lr540_b, lr576_b = make_576p_inputs(hr3[half:], TRAIN_576_H, TRAIN_576_W, TRAIN2X_LR_H, TRAIN2X_LR_W, deterministic=False)
            lr_3 = torch.cat([lr540_a, lr540_b], dim=0)
            lr_m1, lr_0, lr_1 = lr_3[:, 0], lr_3[:, 1], lr_3[:, 2]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_m1, st0, _, _, _ = forward_step_mixed_540_576(
                    model, lr_m1, lr_m1, None, lr540_a[:, 0], lr576_b[:, 0], half
                )
                pred_0, st1, _, _, _ = forward_step_mixed_540_576(
                    model, lr_0, lr_m1, st0, lr540_a[:, 1], lr576_b[:, 1], half
                )

                cut_keep = (torch.rand((seq4.shape[0],), device=device) > 0.20).float()
                st1_in = st1 * cut_keep.view(-1, 1, 1, 1).to(st1.dtype) * is_3f.view(-1, 1, 1, 1).to(st1.dtype)

                pred_1, _, _, out_flow, raw_flow = forward_step_mixed_540_576(
                    model, lr_1, lr_0, st1_in, lr540_a[:, 2], lr576_b[:, 2], half
                )

                # ---- SR Loss: Text-Stroke Boosted Charbonnier + Masked Text Edge + Perceptual + Anti-Boiling ----
                hud_w_map = 1.0 + 1.2 * ui_gt + 3.5 * text_m
                d1 = torch.sqrt((pred_1 - hr_1).pow(2) + 1e-6) * hud_w_map
                d0 = torch.sqrt((pred_0 - hr_0).pow(2) + 1e-6) * (1.0 + 0.8 * ui_gt + 2.0 * text_m)
                l_sr_pix1 = (d1.mean(dim=(1, 2, 3)) * sr_w).sum() / sr_w.sum().clamp(min=1e-4)
                l_sr_pix0 = (d0.mean(dim=(1, 2, 3)) * sr_w).sum() / sr_w.sum().clamp(min=1e-4)
                l_sr_pix = 0.15 * charbonnier(pred_m1, hr_m1, weights=sr_w) + 0.35 * l_sr_pix0 + 0.65 * l_sr_pix1

                l_sr_edge = 0.30 * edge_loss(pred_1, hr_1) + 0.12 * edge_loss(pred_0, hr_0)
                l_txt_edge = torch.tensor(0.0, device=device)
                if has_text and args.w_text_edge > 0.0:
                    l_txt_edge = 0.70 * masked_edge_loss(pred_1, hr_1, text_m) + 0.30 * masked_edge_loss(pred_0, hr_0, text_m)

                # Extra static-HUD temporal lock: zero shimmer/breathing on HUD text across frames!
                l_sr_temp_raw = F.l1_loss(pred_1 - pred_0, hr_1 - hr_0)
                if has_text:
                    tdiff = ((pred_1.float() - pred_0.float()) - (hr_1.float() - hr_0.float())).abs().mean(dim=1, keepdim=True)
                    l_sr_temp_raw = l_sr_temp_raw + 0.35 * (tdiff * text_m).sum() / text_m.sum().clamp(min=1.0)

                l_sr = l_sr_pix + l_sr_edge + args.w_text_edge * l_txt_edge + 0.12 * l_sr_temp_raw

                if args.w_temp_warp > 0.0:
                    l_sr_tw = flow_warped_temporal_loss(pred_0, pred_1, hr_0, hr_1, out_flow.detach(), cut_keep)
                    l_sr = l_sr + args.w_temp_warp * l_sr_tw

                if has_lossless:
                    d1_dists, d1_vgg = perc_loss(pred_1, hr_1)
                    l_fft_vec = fft_loss(pred_1, hr_1)
                    l_dists_val = (d1_dists * lossless_f).sum() / ll_denom
                    l_vgg_val = (d1_vgg * lossless_f).sum() / ll_denom
                    l_fft_val = (l_fft_vec * lossless_f).sum() / ll_denom
                    l_sr = l_sr + (args.w_dists * l_dists_val + args.w_vgg * l_vgg_val + args.w_fft * l_fft_val)

                # ---- Full VFI Multi-Term Loss (Zero Regression + Crisp HUD Lock + Viewmodel Cutouts) ----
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
                    l_vfi = l_vfi + (0.12 * vfi_dists.mean() + 0.07 * vfi_vgg.mean())

                loss = l_sr + 1.15 * l_vfi

            if not torch.isfinite(loss):
                print(f"[warn-2x-hud] Non-finite loss at ep={ep} step={n_steps}; skipping", flush=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)

            sum_sr += float(l_sr.item())
            sum_txt += float(l_txt_edge.item())
            sum_vfi += float(l_vfi.item())
            n_steps += 1
            if ep == start_ep and n_steps == 10:
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"[perf-2x-hud] 10 steps in {time.time() - t0:.2f}s ({(time.time() - t0)/10*1000:.1f} ms/step) | peak_vram={peak_gb:.2f} GB",
                    flush=True,
                )

        dt = time.time() - t0
        eval_model = ema.shadow
        ev_g540 = evaluate_sr_2x_path(eval_model, val_games_loader, perc_loss, device, use_576=False)
        ev_g576 = evaluate_sr_2x_path(eval_model, val_games_loader, perc_loss, device, use_576=True)
        ev_h576 = evaluate_hud_text_2x(eval_model, val_hud_loader, perc_loss, masked_edge_loss, device, use_576=True)
        ev_h540 = evaluate_hud_text_2x(eval_model, val_hud_loader, perc_loss, masked_edge_loss, device, use_576=False)
        ev_r540 = evaluate_sr_2x_path(eval_model, val_reds_loader, perc_loss, device, use_576=False)
        ev_v = evaluate_vfi_2x(eval_model, val_vfi_loader, perc_loss, device)
        ev_vm = evaluate_vfi_2x(eval_model, val_vm_loader, perc_loss, device, max_batches=25)
        score = composite_2x_hud_score(ev_g540, ev_g576, ev_h576, ev_h540, ev_r540, ev_v, ev_vm)

        phase_tag = "QAT" if is_qat else "FP "
        print(
            f"[{phase_tag} {ep+1:02d}/{total_epochs:02d}] lr={lr_now:.2e} {dt:.1f}s | "
            f"G540={ev_g540['psnr']:.2f}dB DISTS={ev_g540['dists']:.4f} wSh={ev_g540['warped_shimmer_pct']:+.1f}% | "
            f"G576={ev_g576['psnr']:.2f}dB DISTS={ev_g576['dists']:.4f} | "
            f"HUD576_TXT={ev_h576['text_psnr']:.2f}dB({ev_h576['text_gain_db']:+.2f}dB, edge={ev_h576['text_edge_vs_cr_pct']:+.1f}%) | "
            f"HUD540_TXT={ev_h540['text_psnr']:.2f}dB({ev_h540['text_gain_db']:+.2f}dB) | "
            f"VFI={ev_v['vfi_psnr']:.2f}dB VM={ev_vm['vfi_psnr']:.2f}dB | score={score:.3f}",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "phase": "qat" if is_qat else "fp",
            "lr": lr_now,
            "sec": round(dt, 2),
            "train_txt_edge": round(sum_txt / max(1, n_steps), 5),
            "games_540": ev_g540,
            "games_576": ev_g576,
            "hud_576": ev_h576,
            "hud_540": ev_h540,
            "reds_540": ev_r540,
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
            save_visual_hud_compare(
                v1_ref, eval_model, val_hud_ds, val_games_ds,
                os.path.join(args.out_dir, "vis", "best_fp_hud_compare.png"), device, tag=f"FP ep{ep+1}",
            )
        elif is_qat and score > best_qat_score:
            best_qat_score = score
            ck_obj["best_qat_score"] = best_qat_score
            torch.save(ck_obj, os.path.join(args.out_dir, "best_qat.pt"))
            save_visual_hud_compare(
                v1_ref, eval_model, val_hud_ds, val_games_ds,
                os.path.join(args.out_dir, "vis", "best_qat_hud_compare.png"), device, tag=f"INT8 ep{ep+1}",
            )

    best_q = os.path.join(args.out_dir, "best_qat.pt")
    if os.path.exists(best_q):
        ck = torch.load(best_q, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("ema", ck["model"]))
        model.set_qat(True)
        model.freeze_scales(True)
        onnx_out = os.path.join(args.out_dir, "xdna_omni_2x_480x272_int8.onnx")
        export_xdna_omni_2x_onnx(model.cpu(), onnx_out, H=272, W=480)
        verify_parity_2x(model.cpu(), onnx_out, H=272, W=480)
    print(f"[done-2x-hud] XDNA-Omni Performance v2 (HUD+576p) complete in {(time.time() - t_global)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
