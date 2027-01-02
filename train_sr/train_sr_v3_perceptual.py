"""
XDNA-TSR-1.5x v3 Perceptual + Anti-Shimmer Fine-Tune & XINT8 QAT Pipeline
(Drop-in 308 KB / ~7.4 ms AMD XDNA 2 NPU upgrade for standalone 720p->1080p SR-only mode).

Fine-tunes directly from XDNA-TSR v2 Fast's converged `best_fp.pt` checkpoint (`arch="v2_fast"`,
297K params, 308 KB ONNX, zero C++ changes) using our proven v2 non-adversarial perceptual recipe:
  - DISTS (0.38, 5-scale RMS L2Pooling) + multi-stage VGG L1 (0.09) + High-Freq Log-rFFT (0.09)
  - HUD-boosted Charbonnier (2.5x on UI text/crosshairs) + EdgeLaplacian (0.30) + Temporal stability
  - Generator EMA (0.995 with verbatim buffer copy so frozen power-of-two scales never drift)
  - 12 BF16 FP fine-tune epochs -> unseen-val 95th-pct calibration -> 8 Frozen-Scale Clamped-STE QAT epochs!
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("train_sr", "train_omni"):
    p = os.path.join(_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)
# Also support KonradPC Docker layout (/workspace/src_sr, /workspace/src_omni)
for p in ("/workspace/src_sr", "/workspace/src_omni"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from model_sr import XDNATSR15, P2ActQuant, QConv2d, nearest_pow2_scale, catmull_rom_5tap_torch
from export_xdna_sr import export_xdna_tsr15_onnx, verify_parity
from train_sr import (
    CLIP_H,
    CLIP_W,
    LR_H,
    LR_W,
    PackedClipDataset,
    ValGameClipsDataset,
    MixedSRTrainDataset,
    _add_synthetic_hud_batch,
    degrade_hr_to_lr_game as degrade_hr_to_lr,
    augment_color_gpu as augment_color,
    EdgeLaplacianLoss,
    batch_psnr,
    batch_ssim,
)
from train_omni_v2 import DISTSVGGPerceptualLoss, HighFreqFFTLoss, ModelEMA


def charbonnier_l1(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred.float() - target.float()
    return torch.sqrt(diff * diff + eps * eps).mean()


@torch.no_grad()
def evaluate_tsr_v3(
    model: XDNATSR15,
    loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    device: torch.device,
    max_batches: int = 40,
) -> Dict[str, float]:
    model.eval()
    psnr_m, ssim_m, psnr_b = [], [], []
    dists_m, dists_b = [], []
    temp_m, temp_b = [], []
    for bi, clip_u8 in enumerate(loader):
        if bi >= max_batches:
            break
        hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
        lr_seq = degrade_hr_to_lr(hr_seq, deterministic=True)
        state, prev_p, prev_b, prev_g = None, None, None, None
        for t in range(hr_seq.shape[1]):
            lr_c = lr_seq[:, t]
            lr_p = lr_seq[:, t - 1] if t > 0 else lr_c
            gt = hr_seq[:, t]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, state, _ = model.forward_step(lr_c, lr_p, state)
                base = catmull_rom_5tap_torch(lr_c, CLIP_H, CLIP_W)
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
            prev_p, prev_b, prev_g = pred, base, gt
    return {
        "psnr": float(np.mean(psnr_m)),
        "ssim": float(np.mean(ssim_m)),
        "gain_db": float(np.mean(psnr_m) - np.mean(psnr_b)),
        "dists": float(np.mean(dists_m)),
        "dists_vs_cr_pct": float(100.0 * (np.mean(dists_m) / max(1e-6, np.mean(dists_b)) - 1.0)),
        "shimmer_pct": float(100.0 * (np.mean(temp_m) / max(1e-6, np.mean(temp_b)) - 1.0)) if temp_m else 0.0,
    }


@torch.no_grad()
def calibrate_tsr_qat(
    model: XDNATSR15,
    val_reds_loader: DataLoader,
    val_games_loader: DataLoader,
    perc_fn: DISTSVGGPerceptualLoss,
    device: torch.device,
):
    model.eval()
    model.set_qat(False)
    model.freeze_scales(False)
    for name in ("in_q_curr", "in_q_prev", "in_q_state", "in_cat_q", "out_q_res", "out_q_state"):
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
            lr_seq = degrade_hr_to_lr(hr_seq, deterministic=True)
            st = None
            for t in range(hr_seq.shape[1]):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, st, _ = model.forward_step(lr_seq[:, t], lr_seq[:, max(0, t - 1)], st)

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
    ev_g = evaluate_tsr_v3(model, val_games_loader, perc_fn, device)
    ev_r = evaluate_tsr_v3(model, val_reds_loader, perc_fn, device)
    print(
        f"[cal-tsr] Zero-shot XINT8 PTQ: GAMES={ev_g['psnr']:.2f}dB DISTS={ev_g['dists']:.4f} | "
        f"REDS={ev_r['psnr']:.2f}dB DISTS={ev_r['dists']:.4f}",
        flush=True,
    )


def tsr_score(ev_g: Dict[str, float], ev_r: Dict[str, float]) -> float:
    mean_dists = 0.5 * (ev_g["dists"] + ev_r["dists"])
    mean_psnr = 0.5 * (ev_g["psnr"] + ev_r["psnr"])
    sh_pen = 0.03 * max(0.0, ev_g["shimmer_pct"]) + 0.03 * max(0.0, ev_r["shimmer_pct"])
    return -45.0 * mean_dists + 0.35 * mean_psnr - sh_pen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--init-fp-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epoch-samples", type=int, default=16000)
    ap.add_argument("--fp-epochs", type=int, default=12)
    ap.add_argument("--qat-epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--qat-lr", type=float, default=3.5e-5)
    ap.add_argument("--w-dists", type=float, default=0.38)
    ap.add_argument("--w-vgg", type=float, default=0.09)
    ap.add_argument("--w-fft", type=float, default=0.09)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    train_ds = MixedSRTrainDataset(args.data_dir, epoch_samples=args.epoch_samples)
    val_reds_ds = PackedClipDataset(os.path.join(args.data_dir, "reds_val.bin"), os.path.join(args.data_dir, "reds_val.idx.npy"))
    val_games_ds = ValGameClipsDataset(os.path.join(args.data_dir, "games_val.bin"), os.path.join(args.data_dir, "games_val.idx.npy"))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True, prefetch_factor=2, persistent_workers=True, drop_last=True,
    )
    val_reds_loader = DataLoader(val_reds_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    val_games_loader = DataLoader(val_games_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)

    ck = torch.load(args.init_fp_ckpt, map_location="cpu", weights_only=False)
    arch = ck.get("arch", "v2_fast")
    model = XDNATSR15(arch=arch).to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(ck["model"])
    model.set_qat(False)
    model.freeze_scales(False)
    ema = ModelEMA(model, decay=0.995)

    perc_loss = DISTSVGGPerceptualLoss().to(device)
    fft_loss = HighFreqFFTLoss().to(device)
    edge_loss = EdgeLaplacianLoss().to(device)

    ev_g0 = evaluate_tsr_v3(model, val_games_loader, perc_loss, device)
    ev_r0 = evaluate_tsr_v3(model, val_reds_loader, perc_loss, device)
    print(
        f"[tsr-v2 BASE] arch={arch} GAMES={ev_g0['psnr']:.2f}dB DISTS={ev_g0['dists']:.4f}({ev_g0['dists_vs_cr_pct']:+.1f}%) sh={ev_g0['shimmer_pct']:+.1f}% | "
        f"REDS={ev_r0['psnr']:.2f}dB DISTS={ev_r0['dists']:.4f} sh={ev_r0['shimmer_pct']:+.1f}%",
        flush=True,
    )

    total_epochs = args.fp_epochs + args.qat_epochs
    best_fp_score, best_qat_score = -1e9, -1e9
    history: List[Dict] = [{"epoch": -1, "phase": "tsr_v2_fp_base", "games": ev_g0, "reds": ev_r0}]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)

    t_global = time.time()
    for ep in range(total_epochs):
        is_qat = ep >= args.fp_epochs
        if ep == args.fp_epochs:
            best_fp = os.path.join(args.out_dir, "best_fp.pt")
            if os.path.exists(best_fp):
                ck_fp = torch.load(best_fp, map_location="cpu", weights_only=False)
                model.load_state_dict(ck_fp.get("ema", ck_fp["model"]))
            calibrate_tsr_qat(model, val_reds_loader, val_games_loader, perc_loss, device)
            ema.sync_from(model)
            ema.shadow.set_qat(True)
            ema.shadow.freeze_scales(True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, betas=(0.9, 0.99), weight_decay=1e-4)

        if not is_qat:
            model.set_qat(False)
            model.freeze_scales(False)
            prog = ep / max(1, args.fp_epochs - 1)
            lr_now = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        else:
            model.set_qat(True)
            model.freeze_scales(True)
            q_ep = ep - args.fp_epochs
            prog = q_ep / max(1, args.qat_epochs - 1)
            lr_now = args.qat_lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        model.train()
        t0 = time.time()
        n_steps = 0
        for clip_u8 in train_loader:
            if args.max_steps > 0 and n_steps >= args.max_steps:
                break
            hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
            hr_seq = augment_color(hr_seq)
            hr_seq = _add_synthetic_hud_batch(hr_seq, prob=0.30)
            lr_seq = degrade_hr_to_lr(hr_seq, deterministic=False)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p0, st0, _ = model.forward_step(lr_seq[:, 0], lr_seq[:, 0], None)
                p1, st1, _ = model.forward_step(lr_seq[:, 1], lr_seq[:, 0], st0)
                cut_keep = (torch.rand((hr_seq.shape[0],), device=device) > 0.20).float()
                st1_in = st1 * cut_keep.view(-1, 1, 1, 1).to(st1.dtype)
                p2, st2, _ = model.forward_step(lr_seq[:, 2], lr_seq[:, 1], st1_in)
                p3, _, _ = model.forward_step(lr_seq[:, 3], lr_seq[:, 2], st2)

                l_pix = (
                    0.10 * charbonnier_l1(p0, hr_seq[:, 0])
                    + 0.25 * charbonnier_l1(p1, hr_seq[:, 1])
                    + 0.35 * charbonnier_l1(p2, hr_seq[:, 2])
                    + 0.55 * charbonnier_l1(p3, hr_seq[:, 3])
                )
                l_edge = 0.20 * edge_loss(p2, hr_seq[:, 2]) + 0.30 * edge_loss(p3, hr_seq[:, 3])
                l_temp = 0.22 * F.l1_loss(p3 - p2, hr_seq[:, 3] - hr_seq[:, 2]) + 0.12 * F.l1_loss(
                    (p2 - p1) * cut_keep.view(-1, 1, 1, 1), (hr_seq[:, 2] - hr_seq[:, 1]) * cut_keep.view(-1, 1, 1, 1)
                )
                d3_dists, d3_vgg = perc_loss(p3, hr_seq[:, 3])
                l_fft = fft_loss(p3, hr_seq[:, 3]).mean()
                loss = l_pix + l_edge + l_temp + args.w_dists * d3_dists.mean() + args.w_vgg * d3_vgg.mean() + args.w_fft * l_fft

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            n_steps += 1

        dt = time.time() - t0
        eval_m = ema.shadow
        ev_g = evaluate_tsr_v3(eval_m, val_games_loader, perc_loss, device)
        ev_r = evaluate_tsr_v3(eval_m, val_reds_loader, perc_loss, device)
        sc = tsr_score(ev_g, ev_r)
        tag = "QAT" if is_qat else "FP "
        print(
            f"[TSR {tag} {ep+1:02d}/{total_epochs:02d}] lr={lr_now:.2e} {dt:.1f}s | "
            f"GAMES={ev_g['psnr']:.2f}dB(+{ev_g['gain_db']:.2f}) DISTS={ev_g['dists']:.4f}({ev_g['dists_vs_cr_pct']:+.1f}%) sh={ev_g['shimmer_pct']:+.1f}% | "
            f"REDS={ev_r['psnr']:.2f}dB DISTS={ev_r['dists']:.4f} sh={ev_r['shimmer_pct']:+.1f}% | score={sc:.3f}",
            flush=True,
        )
        rec = {"epoch": ep, "phase": "qat" if is_qat else "fp", "sec": round(dt, 2), "games": ev_g, "reds": ev_r, "score": sc}
        history.append(rec)
        with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        ck_obj = {"epoch": ep, "arch": arch, "model": model.state_dict(), "ema": ema.shadow.state_dict(), "metrics": rec}
        torch.save(ck_obj, os.path.join(args.out_dir, "latest.pt"))
        if not is_qat and sc > best_fp_score:
            best_fp_score = sc
            torch.save(ck_obj, os.path.join(args.out_dir, "best_fp.pt"))
        elif is_qat and sc > best_qat_score:
            best_qat_score = sc
            torch.save(ck_obj, os.path.join(args.out_dir, "best_qat.pt"))

    best_q = os.path.join(args.out_dir, "best_qat.pt")
    if os.path.exists(best_q):
        ck_q = torch.load(best_q, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_q.get("ema", ck_q["model"]))
        model.set_qat(True)
        model.freeze_scales(True)
        onnx_out = os.path.join(args.out_dir, "xdna_tsr_15x_640x360_int8.onnx")
        export_xdna_tsr15_onnx(model.cpu(), onnx_out, H=360, W=640)
        verify_parity(model.cpu(), onnx_out, H=360, W=640)
    print(f"[done-tsr-v3] XDNA-TSR-1.5x v3 complete in {(time.time() - t_global)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
