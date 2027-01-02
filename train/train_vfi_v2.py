"""
XDNA-VFI v2 Fine-Tune & Pure-XINT8 QAT Pipeline (MIT License)

Drop-in upgrade for `xdna_vfi_v1_int8.onnx` (identical 1.24 MB architecture, identical 5.80 ms
AMD XDNA 2 NPU latency, zero C++/shader/IPC changes) bringing FG-only mode up to full parity
with XDNA-Omni v2/v3:
  1. Held-viewmodel & foreground occlusion cutout augmentation (35% clips, real donor textures
     moving independently over panning 1080p footage) with 2.5x boundary Charbonnier focus so
     Layer A / Layer B separate swaying weapons/tools cleanly without blur or double-exposure.
  2. Rich 32-font TrueType HUD, translucent panels, crisp 1px crosshairs, and bright white
     unbacked logos (45% clips, mixing native 512x288 + 2x downscaled 1080p HUD) supervising
     ch 14 `ui_prob` + zero-flow locking (while keeping `ui_gt=0` on swaying viewmodels!).
  3. Quantile (`q=0.9995` sweep) power-of-two XINT8 calibration + frozen-scale EMA QAT polish
     (eliminates 4x activation scale bloat under high-contrast TrueType HUD edges).
  4. Tracks 4 deterministic validation suites against v1 INT8 baseline every epoch:
     clean Triplets, clean 1080p Seq7 (2x/3x/4x), Viewmodel Occlusion (+ edge PSNR), and
     TrueType HUD (+ UI mask F1 score), plus saves a V1 vs V2 visual comparison grid.
"""

import argparse
import copy
import json
import math
import os
import random
import signal
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Allow importing `hud_text_aug` from sibling `train_omni` / `src_omni` directory
_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (
    os.path.join(_HERE, "..", "src_omni"),
    os.path.join(_HERE, "..", "train_omni"),
    "/workspace/src_omni",
):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

from export_xdna import export_xdna_vfi_onnx
from hud_text_aug import discover_fonts, draw_rich_game_hud
from model import P2ActQuant, QConv2d, XDNAVFI, nearest_pow2_scale, synthesize_frame
from train import (
    CensusLoss,
    LaplacianPyramidLoss,
    VGGPerceptualLoss,
    compute_psnr,
    compute_ssim,
    edge_aware_smoothness,
    release_wakeproxy,
)


# =============================================================================
# Held-Viewmodel / Foreground Occlusion Cutout with Exact Boundary Mask
# =============================================================================
def composite_viewmodel_cutout_with_mask(
    frames: List[np.ndarray],
    times: List[float],
    donor_img: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Paste a crisp real-textured foreground weapon/tool/prop cutout moving independently across
    timestamps `times` (e.g. [-1, 0, alpha, 1]) over a moving 512x288 background sequence.
    Returns (composited_frames, vm_edge_mask_f32 [H, W] covering the foreground silhouette
    and disocclusion halo at t=alpha, used to weight occlusion-boundary sharpness).
    Never sets ui_gt=1 (swaying viewmodels must NOT be mislabeled as static UI!).
    """
    H, W = frames[0].shape[:2]
    dh, dw = donor_img.shape[:2]
    if dh < H or dw < W:
        tex = cv2.resize(donor_img, (W, H), interpolation=cv2.INTER_CUBIC)
    else:
        ry = int(rng.integers(0, dh - H + 1))
        rx = int(rng.integers(0, dw - W + 1))
        tex = donor_img[ry : ry + H, rx : rx + W]

    mask_u8 = np.zeros((H, W), dtype=np.uint8)
    kind = rng.random()
    if kind < 0.62:
        # Held angled first-person weapon / tool / screwdriver (handle + thinner shaft)
        right_side = rng.random() < 0.70
        bx = int(rng.uniform(0.66, 0.94) * W) if right_side else int(rng.uniform(0.06, 0.34) * W)
        by = int(rng.uniform(0.74, 0.98) * H)
        ang = float(rng.uniform(-2.45, -1.72)) if right_side else float(rng.uniform(-1.42, -0.65))
        length = float(rng.uniform(0.32, 0.66) * min(H, W))
        mx = int(bx + math.cos(ang) * length * 0.42)
        my = int(by + math.sin(ang) * length * 0.42)
        tx = int(bx + math.cos(ang) * length)
        ty = int(by + math.sin(ang) * length)
        handle_w = int(rng.integers(14, 30))
        shaft_w = int(rng.integers(6, 15))
        cv2.line(mask_u8, (bx, by), (mx, my), 255, handle_w, cv2.LINE_AA)
        cv2.line(mask_u8, (mx, my), (tx, ty), 255, shaft_w, cv2.LINE_AA)
    elif kind < 0.86:
        # Convex foreground prop (shield, car rear, shoulder, doorway edge)
        cx = float(rng.uniform(0.18, 0.82) * W)
        cy = float(rng.uniform(0.22, 0.82) * H)
        rad_x = float(rng.uniform(20.0, 62.0))
        rad_y = float(rng.uniform(20.0, 62.0))
        n_v = int(rng.integers(4, 7))
        angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=n_v))
        pts = np.stack([cx + np.cos(angles) * rad_x, cy + np.sin(angles) * rad_y], axis=1).astype(np.int32)
        cv2.fillPoly(mask_u8, [pts], 255, cv2.LINE_AA)
    else:
        # Thin vertical/angled foreground pole / railing / pillar
        x0 = int(rng.uniform(0.12, 0.88) * W)
        tilt = int(rng.integers(-36, 37))
        thick = int(rng.integers(8, 22))
        cv2.line(mask_u8, (x0, 0), (x0 + tilt, H - 1), 255, thick, cv2.LINE_AA)

    edge_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    fg_rgb = tex.astype(np.float32)
    fg_rgb[edge_u8 > 40] *= 0.65
    alpha_base = mask_u8.astype(np.float32) * (1.0 / 255.0)

    # 55% subtle held-weapon sway (+-0..3.5px), 45% faster independent object motion (+-5..16px)
    if rng.random() < 0.55:
        vx = float(rng.uniform(-3.5, 3.5))
        vy = float(rng.uniform(-3.5, 3.5))
    else:
        vx = float(rng.uniform(-16.0, 16.0))
        vy = float(rng.uniform(-10.0, 10.0))

    out = []
    alphas_t = []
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
        alphas_t.append(a_t)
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

    # Boundary + disocclusion halo mask around the foreground object across [t=0, t=alpha, t=1]
    union_fg = ((alphas_t[1] > 0.15) | (alphas_t[2] > 0.15) | (alphas_t[3] > 0.15)).astype(np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    halo = cv2.dilate(union_fg, k_dil) - cv2.erode(union_fg, k_ero)
    # Include both the silhouette halo and the interior of thin tools
    vm_mask = np.clip(halo.astype(np.float32) + 0.5 * (alphas_t[2] > 0.2).astype(np.float32), 0.0, 1.0)
    return out, vm_mask


# =============================================================================
# Realistic Multi-Scale TrueType HUD + Unbacked Bright Logo Generator
# =============================================================================
def draw_vfi_hud_overlay(
    H: int,
    W: int,
    rng: np.random.Generator,
    dense: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic static game HUD & logos at 512x288 encoder resolution:
      - 60% native 512x288 draw_rich_game_hud (panels, prompts, hotbars, bars, crosshairs)
      - 40% 1024x576 -> 512x288 INTER_AREA downscaled HUD (exact match to 1080p full-screen HUD!)
      - Optional bright white unbacked title/logo text over moving footage (Forza-style edge case)
    Returns (rgb_u8 [H, W, 3], ui_alpha_f32 [H, W]).
    """
    if (not dense) and rng.random() < 0.40:
        rgb_hi, a_hi, _ = draw_rich_game_hud(H * 2, W * 2, rng, dense=False)
        # Premultiplied-alpha area downsample prevents dark fringe halos around thin bright text
        premul = rgb_hi.astype(np.float32) * a_hi[..., None]
        premul_lo = cv2.resize(premul, (W, H), interpolation=cv2.INTER_AREA)
        a_lo = cv2.resize(a_hi, (W, H), interpolation=cv2.INTER_AREA)
        rgb_lo = np.zeros((H, W, 3), dtype=np.uint8)
        nz = a_lo > 1e-3
        rgb_lo[nz] = np.clip(premul_lo[nz] / a_lo[nz, None], 0.0, 255.0).astype(np.uint8)
        rgb_u8, ui_a = rgb_lo, np.clip(a_lo, 0.0, 1.0)
    else:
        rgb_u8, ui_a, _ = draw_rich_game_hud(H, W, rng, dense=dense)

    # 25% chance: also add a crisp unbacked bright white logo/badge (e.g. Forza / speedo / FPS)
    if rng.random() < (0.35 if dense else 0.25):
        from PIL import Image, ImageDraw
        from hud_text_aug import _pick_font

        logo_c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dr = ImageDraw.Draw(logo_c, "RGBA")
        txt = str(rng.choice(["HORIZON 6", "120 FPS", "PALWORLD", "RANK S+", "LAP 2/3", "NITRO 98%", "COMPASS N"]))
        sz = int(rng.integers(14, 24))
        font = _pick_font(rng, "bold", sz)
        lx = int(rng.integers(16, max(17, W - 150)))
        ly = int(rng.choice([rng.integers(14, 48), rng.integers(H - 52, H - 24)]))
        dr.text((lx + 1, ly + 1), txt, font=font, fill=(0, 0, 0, 160))
        dr.text((lx, ly), txt, font=font, fill=(252, 252, 255, 245))
        arr = np.asarray(logo_c, dtype=np.uint8)
        la = arr[..., 3].astype(np.float32) * (1.0 / 255.0)
        sel = la > 0.02
        if np.any(sel):
            # Porter-Duff over onto existing HUD canvas
            out_a = la[sel] + ui_a[sel] * (1.0 - la[sel])
            out_rgb = (
                arr[sel, :3].astype(np.float32) * la[sel, None]
                + rgb_u8[sel].astype(np.float32) * (ui_a[sel] * (1.0 - la[sel]))[:, None]
            ) / np.maximum(out_a[:, None], 1e-4)
            rgb_u8[sel] = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
            ui_a[sel] = np.clip(out_a, 0.0, 1.0)

    return rgb_u8, ui_a


def composite_hud(frames: List[np.ndarray], rgb_u8: np.ndarray, ui_a: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    sel = ui_a > 0.03
    if not np.any(sel):
        return frames, np.zeros(ui_a.shape, dtype=np.uint8)
    a_s = ui_a[sel, None]
    om_s = 1.0 - a_s
    h_s = rgb_u8[sel].astype(np.float32) * a_s
    out = []
    # Preserve identity if fm1 is f0
    cache = {}
    for im in frames:
        key = id(im)
        if key in cache:
            out.append(cache[key])
            continue
        cp = im.copy()
        cp[sel] = np.clip(im[sel].astype(np.float32) * om_s + h_s, 0.0, 255.0).astype(np.uint8)
        cache[key] = cp
        out.append(cp)
    # Mark static UI wherever alpha > 0.20 (captures translucent panels + anti-aliased text/logos)
    ui_gt_u8 = (ui_a > 0.20).astype(np.uint8) * 255
    return out, ui_gt_u8


# =============================================================================
# Datasets (Train + 4 Deterministic Validation Suites)
# =============================================================================
class VFIv2TrainDataset(Dataset):
    """
    Balanced per-epoch sampler over packed Vimeo-1080p 7-frame sequences (65%) and Vimeo-90K
    triplets (35%) with held-viewmodel cutouts (35%) and 32-font TrueType HUD/logos (45%).
    """

    def __init__(
        self,
        packed_dir: str,
        epoch_samples: int = 24000,
        seq7_ratio: float = 0.65,
        viewmodel_prob: float = 0.35,
        hud_prob: float = 0.45,
    ):
        self.tri_bin = os.path.join(packed_dir, "triplets_train.bin")
        self.s7_bin = os.path.join(packed_dir, "seq7_train.bin")
        self.tri_idx = np.load(os.path.join(packed_dir, "triplets_train.idx.npy"))
        self.s7_idx = np.load(os.path.join(packed_dir, "seq7_train.idx.npy"))
        self.n_tri = len(self.tri_idx)
        self.n_s7 = len(self.s7_idx)
        self.epoch_samples = epoch_samples
        self.seq7_ratio = seq7_ratio
        self.viewmodel_prob = viewmodel_prob
        self.hud_prob = hud_prob
        self._tri_fd = None
        self._s7_fd = None
        fg = discover_fonts()
        print(
            f"[data:train] tri={self.n_tri:,} seq7={self.n_s7:,} | {epoch_samples:,}/ep "
            f"(seq7={seq7_ratio:.0%}, vm={viewmodel_prob:.0%}, hud={hud_prob:.0%}, fonts={len(fg['all'])})",
            flush=True,
        )

    def _get_fd(self, is_s7: bool) -> int:
        if is_s7:
            if self._s7_fd is None:
                self._s7_fd = os.open(self.s7_bin, os.O_RDONLY)
            return self._s7_fd
        if self._tri_fd is None:
            self._tri_fd = os.open(self.tri_bin, os.O_RDONLY)
        return self._tri_fd

    def _read_u8(self, fd: int, off: int, length: int) -> np.ndarray:
        buf = os.pread(fd, int(length), int(off))
        bgr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __len__(self) -> int:
        return self.epoch_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng()
        use_s7 = rng.random() < self.seq7_ratio

        if not use_s7:
            tidx = int(rng.integers(0, self.n_tri))
            fd = self._get_fd(False)
            row = self.tri_idx[tidx]
            f0 = self._read_u8(fd, row[0, 0], row[0, 1])
            ft = self._read_u8(fd, row[1, 0], row[1, 1])
            f1 = self._read_u8(fd, row[2, 0], row[2, 1])
            fm1 = f0
            alpha = 0.5
            t_m1 = 0.0
        else:
            sidx = int(rng.integers(0, self.n_s7))
            fd = self._get_fd(True)
            row = self.s7_idx[sidx]
            mode = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.35, 0.25, 0.10]))
            if mode == 0:
                base = int(rng.choice([0, 1, 2]))
                i_m1, i_0, i_t, i_1 = base, base + 2, base + 3, base + 4
                alpha, t_m1 = 0.5, -1.0
            elif mode == 1:
                i_m1, i_0, i_1 = 0, 3, 6
                if rng.random() < 0.5:
                    i_t, alpha = 4, 1.0 / 3.0
                else:
                    i_t, alpha = 5, 2.0 / 3.0
                t_m1 = -1.0
            elif mode == 2:
                i_m1, i_0, i_1 = 0, 2, 6
                i_t, alpha = [(3, 0.25), (4, 0.50), (5, 0.75)][int(rng.choice([0, 1, 2]))]
                t_m1 = -0.5
            else:
                i_m1, i_0, i_1 = 0, 0, 6
                i_t = int(rng.integers(1, 6))
                alpha, t_m1 = float(i_t) / 6.0, 0.0
            fm1 = self._read_u8(fd, row[i_m1, 0], row[i_m1, 1])
            f0 = self._read_u8(fd, row[i_0, 0], row[i_0, 1])
            ft = self._read_u8(fd, row[i_t, 0], row[i_t, 1])
            f1 = self._read_u8(fd, row[i_1, 0], row[i_1, 1])

        # Spatial & temporal flips BEFORE viewmodel & HUD so TrueType text is always upright!
        if rng.random() < 0.5:
            fm1, f0, ft, f1 = fm1[:, ::-1], f0[:, ::-1], ft[:, ::-1], f1[:, ::-1]
        if rng.random() < 0.20:
            fm1, f0, ft, f1 = fm1[::-1, :], f0[::-1, :], ft[::-1, :], f1[::-1, :]
        if rng.random() < 0.35:
            f0, f1 = f1, f0
            fm1 = f0
            alpha = 1.0 - alpha
            t_m1 = 0.0
        if t_m1 != 0.0 and rng.random() < 0.20:
            fm1 = f0
            t_m1 = 0.0

        H, W = f0.shape[:2]
        vm_mask = np.zeros((H, W), dtype=np.float32)

        # 1. Held-viewmodel / foreground prop cutout (35% of clips; ui_gt stays 0!)
        if self.viewmodel_prob > 0.0 and rng.random() < self.viewmodel_prob:
            d_idx = int(rng.integers(0, self.n_s7))
            d_row = self.s7_idx[d_idx]
            donor = self._read_u8(self._get_fd(True), d_row[3, 0], d_row[3, 1])
            [fm1, f0, ft, f1], vm_mask = composite_viewmodel_cutout_with_mask(
                [fm1, f0, ft, f1], [t_m1, 0.0, alpha, 1.0], donor, rng
            )

        # 2. Rich TrueType HUD + unbacked bright logos (45% of clips; exact ui_gt supervision!)
        if self.hud_prob > 0.0 and rng.random() < self.hud_prob:
            hud_rgb, hud_a = draw_vfi_hud_overlay(H, W, rng, dense=False)
            [fm1, f0, ft, f1], ui_gt_u8 = composite_hud([fm1, f0, ft, f1], hud_rgb, hud_a)
            # Clear vm_mask where static HUD sits on top of the viewmodel
            vm_mask = vm_mask * (1.0 - (ui_gt_u8 > 0).astype(np.float32))
        else:
            ui_gt_u8 = np.zeros((H, W), dtype=np.uint8)

        def to_chw(im: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))

        return (
            to_chw(fm1),
            to_chw(f0),
            to_chw(f1),
            to_chw(ft),
            torch.tensor(alpha, dtype=torch.float32),
            torch.from_numpy(ui_gt_u8).unsqueeze(0),
            torch.from_numpy(vm_mask).unsqueeze(0),
        )


class ValSpecialDataset(Dataset):
    """Deterministic validation pool: clean triplets, clean seq7, viewmodel cutouts, or TrueType HUD."""

    def __init__(self, packed_dir: str, kind: str, max_items: int = 1200):
        assert kind in ("triplets", "seq7", "viewmodel", "hud")
        self.kind = kind
        is_tri = kind == "triplets"
        self.bin_path = os.path.join(packed_dir, "triplets_val.bin" if is_tri else "seq7_val.bin")
        idx_arr = np.load(os.path.join(packed_dir, "triplets_val.idx.npy" if is_tri else "seq7_val.idx.npy"))
        if len(idx_arr) > max_items:
            stride = max(1, len(idx_arr) // max_items)
            idx_arr = idx_arr[::stride][:max_items]
        self.idx_arr = idx_arr
        self._fd = None
        print(f"[data:val:{kind}] n={len(self.idx_arr):,}", flush=True)

    def _get_fd(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.bin_path, os.O_RDONLY)
        return self._fd

    def _read_u8(self, off: int, length: int) -> np.ndarray:
        buf = os.pread(self._get_fd(), int(length), int(off))
        bgr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __len__(self) -> int:
        return len(self.idx_arr)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(77000 + idx)
        row = self.idx_arr[idx]
        if self.kind == "triplets":
            f0 = self._read_u8(row[0, 0], row[0, 1])
            ft = self._read_u8(row[1, 0], row[1, 1])
            f1 = self._read_u8(row[2, 0], row[2, 1])
            fm1, alpha, t_m1 = f0, 0.5, 0.0
        else:
            mode = idx % 3
            if mode == 0:
                i_m1, i_0, i_t, i_1, alpha, t_m1 = 0, 2, 3, 4, 0.5, -1.0
            elif mode == 1:
                i_m1, i_0, i_1, t_m1 = 0, 3, 6, -1.0
                i_t, alpha = (4, 1.0 / 3.0) if ((idx // 3) % 2 == 0) else (5, 2.0 / 3.0)
            else:
                i_m1, i_0, i_1, t_m1 = 0, 2, 6, -0.5
                i_t, alpha = [(3, 0.25), (4, 0.50), (5, 0.75)][(idx // 3) % 3]
            fm1 = self._read_u8(row[i_m1, 0], row[i_m1, 1])
            f0 = self._read_u8(row[i_0, 0], row[i_0, 1])
            ft = self._read_u8(row[i_t, 0], row[i_t, 1])
            f1 = self._read_u8(row[i_1, 0], row[i_1, 1])

        H, W = f0.shape[:2]
        vm_mask = np.zeros((H, W), dtype=np.float32)
        ui_gt_u8 = np.zeros((H, W), dtype=np.uint8)

        if self.kind == "viewmodel":
            d_row = self.idx_arr[(idx * 17 + 13) % len(self.idx_arr)]
            donor = self._read_u8(d_row[3, 0], d_row[3, 1])
            [fm1, f0, ft, f1], vm_mask = composite_viewmodel_cutout_with_mask(
                [fm1, f0, ft, f1], [t_m1, 0.0, alpha, 1.0], donor, rng
            )
        elif self.kind == "hud":
            hud_rgb, hud_a = draw_vfi_hud_overlay(H, W, rng, dense=True)
            [fm1, f0, ft, f1], ui_gt_u8 = composite_hud([fm1, f0, ft, f1], hud_rgb, hud_a)

        def to_chw(im: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))

        return (
            to_chw(fm1),
            to_chw(f0),
            to_chw(f1),
            to_chw(ft),
            torch.tensor(alpha, dtype=torch.float32),
            torch.from_numpy(ui_gt_u8).unsqueeze(0),
            torch.from_numpy(vm_mask).unsqueeze(0),
        )


# =============================================================================
# Evaluation & Quantile Power-of-Two QAT Calibration (Anti-Scale-Bloat!)
# =============================================================================
@torch.no_grad()
def evaluate_suite(model: nn.Module, loader: DataLoader, device: torch.device, kind: str) -> Dict[str, float]:
    model.eval()
    psnrs, ssims, mask_psnrs = [], [], []
    tp, fp, fn = 0.0, 0.0, 0.0
    vm_false_ui = 0.0
    vm_total = 0.0

    for fm1, f0, f1, ft, alpha, ui_gt, vm_mask in loader:
        fm1 = fm1.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        f0 = f0.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        f1 = f1.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        ft = ft.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        alpha = alpha.to(device, non_blocking=True)
        ui_gt_f = ui_gt.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        vm_f = vm_mask.to(device, non_blocking=True).float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            raw_q, _ = model(
                (fm1 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                (f0 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                (f1 * 2.0 - 1.0).to(memory_format=torch.channels_last),
            )
            out = synthesize_frame(f0, f1, raw_q.float(), alpha, use_ui_lock=True)

        pred = out["pred"].clamp(0.0, 1.0)
        psnrs.append(compute_psnr(pred, ft))
        ssims.append(compute_ssim(pred, ft))

        if kind == "viewmodel":
            sel = vm_f > 0.25
            if sel.any():
                mse = ((pred - ft).pow(2).mean(dim=1, keepdim=True)[sel]).mean().clamp(min=1e-10)
                mask_psnrs.append(float((-10.0 * torch.log10(mse)).item()))
            ui_pred = (torch.sigmoid(out["ui_logit"]) > 0.5).float()
            vm_false_ui += float((ui_pred * (vm_f > 0.25).float()).sum().item())
            vm_total += float((vm_f > 0.25).float().sum().item())
        elif kind == "hud":
            sel = ui_gt_f > 0.5
            if sel.any():
                mse = ((pred - ft).pow(2).mean(dim=1, keepdim=True)[sel]).mean().clamp(min=1e-10)
                mask_psnrs.append(float((-10.0 * torch.log10(mse)).item()))
            ui_pred = (torch.sigmoid(out["ui_logit"]) > 0.5).float()
            gt_b = (ui_gt_f > 0.5).float()
            tp += float((ui_pred * gt_b).sum().item())
            fp += float((ui_pred * (1.0 - gt_b)).sum().item())
            fn += float(((1.0 - ui_pred) * gt_b).sum().item())

    res = {
        "psnr": float(np.mean(psnrs)) if psnrs else 0.0,
        "ssim": float(np.mean(ssims)) if ssims else 0.0,
    }
    if kind == "viewmodel":
        res["edge_psnr"] = float(np.mean(mask_psnrs)) if mask_psnrs else 0.0
        res["vm_false_ui_pct"] = 100.0 * vm_false_ui / max(vm_total, 1.0)
    elif kind == "hud":
        res["hud_psnr"] = float(np.mean(mask_psnrs)) if mask_psnrs else 0.0
        res["ui_f1"] = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    return res


@torch.no_grad()
def calibrate_vfi_qat_scales(
    model: XDNAVFI,
    calib_loader: DataLoader,
    device: torch.device,
    quantile: float = 0.9995,
    n_batches: int = 48,
):
    """
    Quantile power-of-two activation + weight/bias scale calibration for AMD XDNA 2 XINT8.
    Prevents 0.05% TrueType HUD edge spikes from bloating P2ActQuant scales by 4x!
    """
    model.set_qat(False)
    model.eval()

    fixed_set = {model.in_q_m1, model.in_q_0, model.in_q_1, model.out_q}
    records: Dict[P2ActQuant, List[float]] = {}
    hooks = []

    def make_hook(mod: P2ActQuant):
        def _hook(_m, inp, _out):
            x = inp[0].detach().abs().float().reshape(-1)
            if quantile >= 1.0:
                val = float(x.amax().item())
            else:
                if x.numel() > 262144:
                    step = max(1, x.numel() // 262144)
                    x = x[::step]
                val = float(torch.quantile(x, quantile).item())
            records[mod].append(max(val, 1e-5))
        return _hook

    for m in model.modules():
        if isinstance(m, P2ActQuant) and (m not in fixed_set):
            records[m] = []
            hooks.append(m.register_forward_hook(make_hook(m)))

    for bi, (fm1, f0, f1, _, _, _, _) in enumerate(calib_loader):
        if bi >= n_batches:
            break
        fm1 = (fm1.to(device).float().mul_(2.0 / 255.0).sub_(1.0)).to(memory_format=torch.channels_last)
        f0 = (f0.to(device).float().mul_(2.0 / 255.0).sub_(1.0)).to(memory_format=torch.channels_last)
        f1 = (f1.to(device).float().mul_(2.0 / 255.0).sub_(1.0)).to(memory_format=torch.channels_last)
        model(fm1, f0, f1)

    for h in hooks:
        h.remove()

    # Apply 90th percentile across calibration batches -> nearest power-of-two scale
    for m, vals in records.items():
        if not vals:
            continue
        ref_max = float(np.percentile(vals, 90.0))
        sc = nearest_pow2_scale(torch.tensor(ref_max, dtype=torch.float32), qmax=127.0)
        m.ema_max.fill_(ref_max)
        m.scale.copy_(sc.to(m.scale.device))

    for m in model.modules():
        if isinstance(m, QConv2d):
            w = m.conv.weight.detach().abs().amax().float().clamp(min=1e-5)
            b = m.conv.bias.detach().abs().amax().float().clamp(min=1e-5)
            m.w_scale.copy_(nearest_pow2_scale(w, qmax=127.0, min_exp=-10, max_exp=2).to(m.w_scale.device))
            m.b_scale.copy_(nearest_pow2_scale(b, qmax=127.0, min_exp=-14, max_exp=2).to(m.b_scale.device))

    model.set_qat(True)
    model.freeze_scales(True)


@torch.no_grad()
def save_v1_vs_v2_visual(
    v1_model: XDNAVFI,
    v2_model: XDNAVFI,
    vm_ds: Dataset,
    hud_ds: Dataset,
    device: torch.device,
    out_path: str,
):
    """Save crisp visual comparison grid: [V1 INT8 | V2 INT8 | GT | V1 ui_prob | V2 ui_prob]."""
    v1_model.eval()
    v2_model.eval()
    rows = []

    def run_pair(ds, indices, prefix):
        for idx in indices:
            fm1, f0, f1, ft, alpha, ui_gt, vm_m = ds[idx]
            fm1_t = fm1.unsqueeze(0).to(device).float().mul_(1.0 / 255.0)
            f0_t = f0.unsqueeze(0).to(device).float().mul_(1.0 / 255.0)
            f1_t = f1.unsqueeze(0).to(device).float().mul_(1.0 / 255.0)
            a_t = alpha.unsqueeze(0).to(device)
            r1, _ = v1_model(fm1_t * 2 - 1, f0_t * 2 - 1, f1_t * 2 - 1)
            r2, _ = v2_model(fm1_t * 2 - 1, f0_t * 2 - 1, f1_t * 2 - 1)
            o1 = synthesize_frame(f0_t, f1_t, r1.float(), a_t, use_ui_lock=True)
            o2 = synthesize_frame(f0_t, f1_t, r2.float(), a_t, use_ui_lock=True)

            def to_bgr(t):
                arr = (t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

            def ui_vis(logit):
                p = torch.sigmoid(logit[0, 0]).clamp(0, 1).cpu().numpy()
                u8 = (p * 255.0).astype(np.uint8)
                return cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)

            p1 = to_bgr(o1["pred"])
            p2 = to_bgr(o2["pred"])
            gt = cv2.cvtColor(ft.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR)
            u1 = ui_vis(o1["ui_logit"])
            u2 = ui_vis(o2["ui_logit"])

            # Crop a 256x192 region of interest (centered on viewmodel or HUD) and zoom 2x -> 512x384
            roi_mask = vm_m[0].numpy() if prefix == "VM" else (ui_gt[0].numpy() > 0).astype(np.float32)
            ys, xs = np.where(roi_mask > 0.25)
            H, W = gt.shape[:2]
            ch, cw = 160, 224
            if len(ys) > 20:
                cy, cx = int(np.median(ys)), int(np.median(xs))
            else:
                cy, cx = H // 2, W // 2
            y0 = int(np.clip(cy - ch // 2, 0, H - ch))
            x0 = int(np.clip(cx - cw // 2, 0, W - cw))

            tiles = []
            for img, label in (
                (p1, f"{prefix}#{idx} | V1 INT8"),
                (p2, f"{prefix}#{idx} | V2 INT8"),
                (gt, f"{prefix}#{idx} | Ground Truth"),
                (u1, "V1 ui_prob"),
                (u2, "V2 ui_prob"),
            ):
                crop = cv2.resize(img[y0 : y0 + ch, x0 : x0 + cw], (cw * 2, ch * 2), interpolation=cv2.INTER_NEAREST)
                bar = np.full((24, cw * 2, 3), 18, dtype=np.uint8)
                cv2.putText(bar, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 245), 1, cv2.LINE_AA)
                tiles.append(np.vstack([bar, crop]))
            rows.append(np.hstack(tiles))

    run_pair(vm_ds, [1, 7, 19], "VM")
    run_pair(hud_ds, [2, 11, 23], "HUD")
    grid = np.vstack(rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, grid)
    print(f"[vis-vfi-v2] Saved comparison grid -> {out_path}", flush=True)


class EMAWeights:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)


def score_metrics(m_tri, m_s7, m_vm, m_hud) -> float:
    return (
        0.22 * m_tri["psnr"]
        + 0.28 * m_s7["psnr"]
        + 0.25 * m_vm["edge_psnr"]
        + 0.15 * m_hud["hud_psnr"]
        + 4.0 * m_hud["ui_f1"]
        - 0.08 * m_vm["vm_false_ui_pct"]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/workspace/data/packed")
    ap.add_argument("--init-fp", default="/workspace/runs/xdna_vfi_v1/best_fp.pt")
    ap.add_argument("--ref-v1-qat", default="/workspace/runs/xdna_vfi_v1/best_qat.pt")
    ap.add_argument("--out-dir", default="/workspace/runs/xdna_vfi_v2")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epoch-samples", type=int, default=24000)
    ap.add_argument("--fp-epochs", type=int, default=12)
    ap.add_argument("--qat-epochs", type=int, default=10)
    ap.add_argument("--fp-lr", type=float, default=1.5e-4)
    ap.add_argument("--qat-lr", type=float, default=4.0e-5)
    ap.add_argument("--wakeproxy-release-url", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    t_start = time.time()

    stop_flag = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop_flag.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop_flag.__setitem__(0, True))

    try:
        train_ds = VFIv2TrainDataset(
            args.data_dir,
            epoch_samples=args.epoch_samples,
            seq7_ratio=0.65,
            viewmodel_prob=0.35,
            hud_prob=0.45,
        )
        val_tri_ds = ValSpecialDataset(args.data_dir, "triplets", max_items=1200)
        val_s7_ds = ValSpecialDataset(args.data_dir, "seq7", max_items=1200)
        val_vm_ds = ValSpecialDataset(args.data_dir, "viewmodel", max_items=960)
        val_hud_ds = ValSpecialDataset(args.data_dir, "hud", max_items=960)

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=args.workers > 0,
            prefetch_factor=2 if args.workers > 0 else None,
        )
        val_loaders = {
            "tri": DataLoader(val_tri_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True),
            "seq7": DataLoader(val_s7_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True),
            "vm": DataLoader(val_vm_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True),
            "hud": DataLoader(val_hud_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True),
        }

        def eval_all(m):
            mt = evaluate_suite(m, val_loaders["tri"], device, "triplets")
            ms = evaluate_suite(m, val_loaders["seq7"], device, "seq7")
            mv = evaluate_suite(m, val_loaders["vm"], device, "viewmodel")
            mh = evaluate_suite(m, val_loaders["hud"], device, "hud")
            sc = score_metrics(mt, ms, mv, mh)
            return mt, ms, mv, mh, sc

        def fmt_eval(tag, mt, ms, mv, mh, sc):
            return (
                f"[{tag}] tri={mt['psnr']:.2f}dB/{mt['ssim']:.4f} | "
                f"seq7={ms['psnr']:.2f}dB/{ms['ssim']:.4f} | "
                f"VM={mv['psnr']:.2f}dB(edge={mv['edge_psnr']:.2f}dB, falseUI={mv['vm_false_ui_pct']:.2f}%) | "
                f"HUD={mh['hud_psnr']:.2f}dB(F1={mh['ui_f1']:.3f}) | score={sc:.3f}"
            )

        # Evaluate v1 INT8 baseline for exact apples-to-apples comparison!
        v1_ref = XDNAVFI(out_ch=16).to(device=device, memory_format=torch.channels_last)
        v1_ck = torch.load(args.ref_v1_qat, map_location=device, weights_only=False)
        v1_ref.load_state_dict(v1_ck["model"])
        v1_ref.set_qat(True)
        v1_ref.freeze_scales(True)
        b_tri, b_s7, b_vm, b_hud, b_sc = eval_all(v1_ref)
        print("=" * 95, flush=True)
        print(fmt_eval("V1-INT8 BASE", b_tri, b_s7, b_vm, b_hud, b_sc), flush=True)
        print("=" * 95, flush=True)

        # Warm-start trainable model from v1 best_fp.pt
        model = XDNAVFI(out_ch=16).to(device=device, memory_format=torch.channels_last)
        fp_ck = torch.load(args.init_fp, map_location=device, weights_only=False)
        model.load_state_dict(fp_ck["model"])
        model.set_qat(False)
        print(f"[init] Warm-started from {args.init_fp} ({sum(p.numel() for p in model.parameters()):,} params)", flush=True)

        eval_model = XDNAVFI(out_ch=16).to(device=device, memory_format=torch.channels_last)
        ema = EMAWeights(model, decay=0.995)

        census_loss = CensusLoss().to(device)
        lap_loss = LaplacianPyramidLoss().to(device)
        vgg_loss = VGGPerceptualLoss().to(device)
        metrics_path = os.path.join(args.out_dir, "metrics.jsonl")

        def run_epoch(ep_idx: int, total_ep: int, phase: str, opt, lr: float):
            for pg in opt.param_groups:
                pg["lr"] = lr
            model.train()
            t0 = time.time()
            loss_sum, n_steps = 0.0, 0
            for fm1, f0, f1, ft, alpha, ui_gt, vm_mask in train_loader:
                if stop_flag[0]:
                    break
                fm1 = fm1.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                f0 = f0.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                f1 = f1.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                ft = ft.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                alpha = alpha.to(device, non_blocking=True)
                ui_f = ui_gt.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                vm_f = vm_mask.to(device, non_blocking=True).float()

                # GPU color/gamma jitter (35% of batches)
                if random.random() < 0.35:
                    B = f0.shape[0]
                    gamma = torch.empty((B, 1, 1, 1), device=device).uniform_(0.86, 1.16)
                    gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.90, 1.10)
                    fm1 = (fm1.clamp(min=1e-4).pow(gamma) * gain).clamp_(0.0, 1.0)
                    f0 = (f0.clamp(min=1e-4).pow(gamma) * gain).clamp_(0.0, 1.0)
                    f1 = (f1.clamp(min=1e-4).pow(gamma) * gain).clamp_(0.0, 1.0)
                    ft = (ft.clamp(min=1e-4).pow(gamma) * gain).clamp_(0.0, 1.0)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    raw_q, raw_pre = model(
                        (fm1 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                        (f0 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                        (f1 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                    )
                    out = synthesize_frame(f0, f1, raw_q.float(), alpha, use_ui_lock=True)
                    pred = out["pred"]
                    warped = out["warped"]

                    # Spatial emphasis on held-viewmodel occlusion boundaries (2.5x) & TrueType HUD (1.8x)
                    sp_w = 1.0 + 1.5 * vm_f + 0.8 * ui_f
                    charb_pred = (torch.sqrt((pred - ft).pow(2) + 1e-6) * sp_w).mean()
                    charb_warp = (torch.sqrt((warped - ft).pow(2) + 1e-6) * (1.0 + 1.5 * vm_f)).mean()
                    l_charb = charb_pred + 0.35 * charb_warp
                    l_census = census_loss(pred, ft)
                    l_lap = lap_loss(pred, ft)
                    l_vgg = vgg_loss(pred, ft)

                    l_smooth = (
                        edge_aware_smoothness(out["flA_0"] / 64.0, f0)
                        + edge_aware_smoothness(out["flA_1"] / 64.0, f1)
                        + 0.5 * edge_aware_smoothness(out["flB_0"] / 64.0, f0)
                        + 0.5 * edge_aware_smoothness(out["flB_1"] / 64.0, f1)
                    )
                    l_acc = (out["acc"] / 32.0).abs().mean() * 0.015

                    # Exact static UI supervision: strongly reward crisp HUD detection AND penalize
                    # false-positive ui_prob on moving held viewmodels (prevents weapon ghosting!)
                    ui_bce_map = F.binary_cross_entropy_with_logits(out["ui_logit"], ui_f, reduction="none")
                    ui_bce_w = 1.0 + 3.0 * ui_f + 2.0 * vm_f
                    l_ui_bce = (ui_bce_map * ui_bce_w).mean()

                    hud_sum = ui_f.sum().clamp(min=1.0)
                    l_ui_flow = (((out["flA_0"].abs() + out["flA_1"].abs()) / 64.0) * ui_f).sum() / hud_sum

                    with torch.no_grad():
                        err_map = (warped.detach() - ft).abs().mean(dim=1, keepdim=True)
                        conf_tgt = torch.exp(-15.0 * err_map)
                    l_conf = F.binary_cross_entropy_with_logits(out["conf_logit"], conf_tgt)
                    l_range = F.relu(raw_pre.abs() - 0.98).pow(2).mean() * 0.05

                    loss = (
                        1.00 * l_charb
                        + 0.15 * l_census
                        + 0.25 * l_lap
                        + 0.04 * l_vgg
                        + 0.012 * l_smooth
                        + l_acc
                        + 0.12 * l_ui_bce
                        + 0.08 * l_ui_flow
                        + 0.02 * l_conf
                        + l_range
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0 if phase == "qat" else 2.0)
                opt.step()
                ema.update(model)
                loss_sum += float(loss.item())
                n_steps += 1
            return loss_sum / max(1, n_steps), time.time() - t0

        # =====================================================================
        # Phase 1: FP BF16 Fine-Tune (12 epochs)
        # =====================================================================
        opt = torch.optim.AdamW(model.parameters(), lr=args.fp_lr, weight_decay=5e-5, betas=(0.9, 0.99))
        best_fp_sc = -1e9
        best_fp_path = os.path.join(args.out_dir, "best_fp.pt")

        for ep in range(1, args.fp_epochs + 1):
            if stop_flag[0]:
                break
            prog = (ep - 1) / max(1, args.fp_epochs - 1)
            lr = 1.5e-5 + 0.5 * (args.fp_lr - 1.5e-5) * (1.0 + math.cos(math.pi * prog))
            if ep == 1:
                lr = args.fp_lr * 0.5
            avg_l, dt = run_epoch(ep, args.fp_epochs, "fp", opt, lr)

            eval_model.set_qat(False)
            ema.apply_to(eval_model)
            mt, ms, mv, mh, sc = eval_all(eval_model)
            print(f"[FP {ep:02d}/{args.fp_epochs}] lr={lr:.2e} {dt:.1f}s loss={avg_l:.4f} | " + fmt_eval("EMA", mt, ms, mv, mh, sc), flush=True)
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps({"phase": "fp", "epoch": ep, "loss": avg_l, "tri": mt, "seq7": ms, "vm": mv, "hud": mh, "score": sc}) + "\n")
            if sc > best_fp_sc:
                best_fp_sc = sc
                torch.save({"model": eval_model.state_dict(), "epoch": ep, "score": sc}, best_fp_path)

        # =====================================================================
        # Quantile Power-of-Two QAT Calibration Sweep
        # =====================================================================
        print("\n" + "=" * 95, flush=True)
        print("[cal-vfi-v2] Sweeping quantile QAT calibration on best FP EMA checkpoint...", flush=True)
        best_fp_sd = torch.load(best_fp_path, map_location=device, weights_only=False)["model"]
        best_cal_sc = -1e9
        best_cal_sd = None
        best_q = 0.9995
        for q in (0.9990, 0.9995, 0.9998, 1.0):
            model.load_state_dict(best_fp_sd)
            calibrate_vfi_qat_scales(model, train_loader, device, quantile=q, n_batches=48)
            mt, ms, mv, mh, sc = eval_all(model)
            print(f"[cal q={q:.4f}] " + fmt_eval("PTQ-INT8", mt, ms, mv, mh, sc), flush=True)
            if sc > best_cal_sc:
                best_cal_sc = sc
                best_q = q
                best_cal_sd = copy.deepcopy(model.state_dict())

        print(f"[cal-vfi-v2] Winner: q={best_q:.4f} (score={best_cal_sc:.3f}) -> locking scales for XINT8 QAT", flush=True)
        print("=" * 95, flush=True)

        model.load_state_dict(best_cal_sd)
        model.set_qat(True)
        model.freeze_scales(True)
        eval_model.load_state_dict(best_cal_sd)
        eval_model.set_qat(True)
        eval_model.freeze_scales(True)
        ema = EMAWeights(model, decay=0.995)

        # =====================================================================
        # Phase 2: Frozen-Scale Pure-XINT8 QAT Polish (10 epochs)
        # =====================================================================
        opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, weight_decay=1e-6, betas=(0.9, 0.99))
        best_qat_sc = best_cal_sc
        best_qat_path = os.path.join(args.out_dir, "best_qat.pt")
        torch.save({"model": best_cal_sd, "epoch": 0, "score": best_cal_sc, "q": best_q}, best_qat_path)

        for ep in range(1, args.qat_epochs + 1):
            if stop_flag[0]:
                break
            prog = (ep - 1) / max(1, args.qat_epochs - 1) if args.qat_epochs > 1 else 1.0
            lr = 2.0e-6 + 0.5 * (args.qat_lr - 2.0e-6) * (1.0 + math.cos(math.pi * prog))
            avg_l, dt = run_epoch(ep, args.qat_epochs, "qat", opt, lr)

            ema.apply_to(eval_model)
            eval_model.set_qat(True)
            eval_model.freeze_scales(True)
            mt, ms, mv, mh, sc = eval_all(eval_model)
            print(f"[QAT {ep:02d}/{args.qat_epochs}] lr={lr:.2e} {dt:.1f}s loss={avg_l:.4f} | " + fmt_eval("INT8-EMA", mt, ms, mv, mh, sc), flush=True)
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps({"phase": "qat", "epoch": ep, "loss": avg_l, "tri": mt, "seq7": ms, "vm": mv, "hud": mh, "score": sc}) + "\n")
            if sc > best_qat_sc:
                best_qat_sc = sc
                torch.save({"model": eval_model.state_dict(), "epoch": ep, "score": sc, "q": best_q}, best_qat_path)

        # Final export + V1 vs V2 visual comparison grid!
        best_ck = torch.load(best_qat_path, map_location=device, weights_only=False)
        eval_model.load_state_dict(best_ck["model"])
        eval_model.set_qat(True)
        eval_model.freeze_scales(True)
        f_tri, f_s7, f_vm, f_hud, f_sc = eval_all(eval_model)
        print("\n" + "=" * 95, flush=True)
        print(fmt_eval("V1-INT8 BASE", b_tri, b_s7, b_vm, b_hud, b_sc), flush=True)
        print(fmt_eval("V2-INT8 BEST", f_tri, f_s7, f_vm, f_hud, f_sc), flush=True)
        print("=" * 95, flush=True)

        vis_path = os.path.join(args.out_dir, "vis", "vfi_v1_vs_v2_compare.png")
        save_v1_vs_v2_visual(v1_ref, eval_model, val_vm_ds, val_hud_ds, device, vis_path)

        eval_model.cpu()
        onnx_path = os.path.join(args.out_dir, "xdna_vfi_v1_int8.onnx")
        export_xdna_vfi_onnx(eval_model, onnx_path, H=288, W=512)
        print(f"[done-vfi-v2] Complete in {(time.time() - t_start)/60.0:.1f} min!", flush=True)
    finally:
        release_wakeproxy(args.wakeproxy_release_url)


if __name__ == "__main__":
    main()
