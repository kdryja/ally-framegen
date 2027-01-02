"""
XDNA-Omni 1440p: Single-Pass Fused 720p->1440p (2.0x) Temporal SR + 2x/3x/4x Optical-Flow VFI
for AMD XDNA 2 NPU (Ryzen AI Z2 Extreme / Strix Point / Strix Halo, 6x8 AIE2P).

Built directly on the silicon-proven `XDNAOmni` 5-scale 640x360 backbone (`omni_G_5scale_conv`):
  - 975,544 params | ~972 KB signed INT8 ONNX | 220 nodes | metaDef=1 (100% AIE2P)
  - Warm-starts 99.3% of weights (968,584 params: full 5-scale encoder, decoder, recurrent state,
    and 320x180 16-ch optical-flow VFI head) directly from converged XDNA-Omni Quality!
  - Only `head_res` changes from 27-ch (3x3 -> 1080p) to 48-ch (4x4 -> 2560x1440 exact 2.0x),
    adding just ~0.70 GMACs (~+0.5 ms vs Quality's 8.55 ms -> ~9.0-9.3 ms on X20 silicon!).

Inputs (at S2D(2) 640x360, pure signed INT8 scale=1/128, zp=0 — zero padding needed!):
  - in_curr  : [1, 12, 360, 640] SpaceToDepth(2) of current 1280x720 RGB frame
  - in_prev  : [1, 12, 360, 640] SpaceToDepth(2) of previous 1280x720 RGB frame
  - in_state : [1,  8, 360, 640] Causal recurrent temporal memory

Outputs (pure signed INT8 scale=1/128, zp=0, tail-cut for zero NPU DepthToSpace overhead):
  - out_res   : [1, 48, 360, 640] Companded 4x4 HR RGB residual (exact 2560x1440, 11,059,200 B)
  - out_state : [1,  8, 360, 640] Next-frame causal recurrent memory
  - out_flow  : [1, 16, 180, 320] Exact 16-ch dual-layer flow/logits/acc/UI/conf in 512x288
                frame-fraction units (resolution-independent -> dualpyr_4tap.comp @ 2560x1440!)
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_omni import (
    P2ActQuant,
    QConv2d,
    QResBlock,
    QResizeUpBlock,
    s2d_2x,
    decode_sr_residual,
    catmull_rom_5tap_torch,
    compand_flow,
    _get_base_grid,
)
from model_omni_2x import unpack_4x4_residual


def synthesize_vfi_crop_1440p(
    img_0: torch.Tensor,
    img_1: torch.Tensor,
    raw_flow: torch.Tensor,
    alpha: torch.Tensor,
    use_ui_lock: bool = True,
):
    """
    Resolution-invariant differentiable mirror of shaders/dualpyr_4tap.comp for 2560x1440!
    At 2560x1440 (2.0x from 1280x720):
      1 unit in 512x288 virtual coords = 2560/512 = 1440/288 = 5.0 HR pixels (= 2.5 LR pixels!).
      Note this equals the EXACT same 2.5 LR pixels/unit as 720p->1080p (3.75 HR / 1.5x), so
      warm-started XDNA-Omni Quality flow weights start at exact zero-shot scale on step 0!
    """
    B, _, H, W = img_0.shape
    a = alpha.view(B, 1, 1, 1).to(dtype=img_0.dtype, device=img_0.device)
    om_a = 1.0 - a

    up = F.interpolate(raw_flow, size=(H, W), mode="bilinear", align_corners=False)

    flA_0 = compand_flow(up[:, 0:2], 4.0, 60.0)
    flA_1 = compand_flow(up[:, 2:4], 4.0, 60.0)
    flB_0 = compand_flow(up[:, 4:6], 4.0, 60.0)
    flB_1 = compand_flow(up[:, 6:8], 4.0, 60.0)
    logits = up[:, 8:12] * 6.0
    acc = compand_flow(up[:, 12:14], 4.0, 28.0)
    ui_logit = up[:, 14:15] * 6.0
    conf_logit = up[:, 15:16] * 6.0

    quad_t = a * om_a
    u0a = a * flA_0 + quad_t * acc
    u1a = om_a * flA_1 + quad_t * acc
    u0b = a * flB_0 + quad_t * acc
    u1b = om_a * flB_1 + quad_t * acc

    scale_xy = torch.tensor(
        [2.0 * 5.0 / float(W), 2.0 * 5.0 / float(H)], dtype=img_0.dtype, device=img_0.device
    ).view(1, 2, 1, 1)
    base_grid = _get_base_grid(H, W, img_0.dtype, img_0.device)

    def warp(img: torch.Tensor, disp_512: torch.Tensor) -> torch.Tensor:
        grid = base_grid + (disp_512 * scale_xy).permute(0, 2, 3, 1)
        return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)

    c0a = warp(img_0, u0a)
    c1a = warp(img_1, u1a)
    c0b = warp(img_0, u0b)
    c1b = warp(img_1, u1b)

    e = torch.softmax(logits, dim=1)
    w0a = e[:, 0:1] * om_a
    w1a = e[:, 1:2] * a
    w0b = e[:, 2:3] * om_a
    w1b = e[:, 3:4] * a
    w_sum = (w0a + w1a + w0b + w1b).clamp(min=1e-4)
    w0a, w1a, w0b, w1b = w0a / w_sum, w1a / w_sum, w0b / w_sum, w1b / w_sum

    warped = c0a * w0a + c1a * w1a + c0b * w0b + c1b * w1b

    if use_ui_lock:
        ui_w = torch.sigmoid(ui_logit)
        static_ref = om_a * img_0 + a * img_1
        pred = warped * (1.0 - ui_w) + static_ref * ui_w
    else:
        pred = warped

    return {
        "pred": pred,
        "warped": warped,
        "flA_0": flA_0,
        "flA_1": flA_1,
        "flB_0": flB_0,
        "flB_1": flB_1,
        "acc": acc,
        "ui_logit": ui_logit,
        "conf_logit": conf_logit,
    }


class XDNAOmni1440p(nn.Module):
    def __init__(self, c0: int = 16, c1: int = 32, c2: int = 64, c3: int = 96, state_ch: int = 8):
        super().__init__()
        self.c0, self.c1, self.c2, self.c3 = c0, c1, c2, c3
        self.state_ch = state_ch
        in_ch = 24 + state_ch

        self.in_q_curr = P2ActQuant(init_exp=-7, fixed=True)
        self.in_q_prev = P2ActQuant(init_exp=-7, fixed=True)
        self.in_q_state = P2ActQuant(init_exp=-7, fixed=True)
        self.in_cat_q = P2ActQuant(init_exp=-7, fixed=True)

        # Identical 5-Scale Shared Encoder (640x360 -> 320x180 -> 160x90 -> 80x45 -> 40x15)
        self.enc0 = QConv2d(in_ch, c0, k=3, stride=1, relu=True)
        self.enc1 = QConv2d(c0, c1, k=3, stride=2, relu=True)
        self.res1 = QResBlock(c1, dilation=1)

        self.enc2 = QConv2d(c1, c2, k=3, stride=2, relu=True)
        self.res2_a = QResBlock(c2, dilation=1)
        self.res2_b = QResBlock(c2, dilation=2)

        self.enc3 = QConv2d(c2, c3, k=3, stride=2, relu=True)

        self.enc4 = QConv2d(c3, c3, k=3, stride=(3, 2), relu=True)
        self.res4_a = QResBlock(c3, dilation=1)
        self.res4_b = QResBlock(c3, dilation=2)

        # Identical 5-Scale Unified Decoder
        self.up3 = QResizeUpBlock(c3, c3, c3, scale_hw=(3.0, 2.0))
        self.dec3 = QResBlock(c3, dilation=2)

        self.up2 = QResizeUpBlock(c3, c2, c2, scale_hw=(2.0, 2.0))
        self.dec2 = QResBlock(c2, dilation=1)

        self.up1 = QResizeUpBlock(c2, c1, c1, scale_hw=(2.0, 2.0))
        self.dec1 = QResBlock(c1, dilation=1)

        self.up0 = QResizeUpBlock(c1, c0, c0, scale_hw=(2.0, 2.0))
        self.dec0 = QConv2d(c0, c0, k=3, stride=1, relu=True)

        # 2.0x 1440p SR Head @ 640x360: 48-ch (4x4x3 -> exact 2560x1440!)
        self.head_res = QConv2d(c0, 48, k=3, stride=1, relu=False, quant_out=False)
        self.head_state = QConv2d(c0, state_ch, k=1, stride=1, relu=False, quant_out=False)

        # Identical VFI Flow Head @ 320x180 (16-ch)
        self.head_flow_mid = QConv2d(c1, 24, k=3, stride=1, relu=True)
        self.head_flow = QConv2d(24, 16, k=3, stride=1, relu=False, quant_out=False)

        nn.init.normal_(self.head_res.conv.weight, std=0.005)
        nn.init.zeros_(self.head_res.conv.bias)
        nn.init.normal_(self.head_state.conv.weight, std=0.02)
        nn.init.zeros_(self.head_state.conv.bias)
        nn.init.normal_(self.head_flow.conv.weight, std=0.002)
        nn.init.zeros_(self.head_flow.conv.bias)

        self.out_q_res = P2ActQuant(init_exp=-7, fixed=True)
        self.out_q_state = P2ActQuant(init_exp=-7, fixed=True)
        self.out_q_flow = P2ActQuant(init_exp=-7, fixed=True)

    def load_warm_start_from_omni(self, omni_sd: Dict[str, torch.Tensor]) -> Tuple[int, int]:
        """Copy all shape-matching backbone/state/flow tensors from XDNAOmni (720p->1080p)."""
        cur = self.state_dict()
        loaded, skipped = 0, 0
        for k, v in omni_sd.items():
            if k in cur and cur[k].shape == v.shape and not k.startswith("head_res."):
                cur[k] = v.clone()
                loaded += 1
            else:
                skipped += 1
        self.load_state_dict(cur, strict=True)
        return loaded, skipped

    def set_qat(self, enabled: bool):
        for m in self.modules():
            if isinstance(m, QConv2d):
                m.qat_enabled = enabled
            elif isinstance(m, P2ActQuant):
                m.enabled = enabled

    def freeze_scales(self, frozen: bool = True):
        for m in self.modules():
            if isinstance(m, P2ActQuant):
                if not hasattr(m, "_orig_fixed"):
                    m._orig_fixed = m.fixed
                m.fixed = True if frozen else m._orig_fixed
            elif isinstance(m, QConv2d):
                m.freeze_wb_scales = frozen

    def forward_raw(self, in_curr: torch.Tensor, in_prev: torch.Tensor, in_state: torch.Tensor):
        xc = self.in_q_curr(in_curr)
        xp = self.in_q_prev(in_prev)
        xs = self.in_q_state(in_state)
        x = self.in_cat_q(torch.cat([xc, xp, xs], dim=1))

        s0 = self.enc0(x)
        s1 = self.res1(self.enc1(s0))
        s2 = self.res2_b(self.res2_a(self.enc2(s1)))
        s3_in = self.enc3(s2)
        s4 = self.res4_b(self.res4_a(self.enc4(s3_in)))
        s3 = self.dec3(self.up3(s4, s3_in))

        d2 = self.dec2(self.up2(s3, s2))
        d1 = self.dec1(self.up1(d2, s1))
        d0 = self.dec0(self.up0(d1, s0))

        raw_res = self.head_res(d0)
        raw_state = self.head_state(d0)
        raw_flow = self.head_flow(self.head_flow_mid(d1))

        if self.out_q_res.enabled:
            out_res = self.out_q_res(raw_res)
            out_state = self.out_q_state(raw_state)
            out_flow = self.out_q_flow(raw_flow)
        else:
            out_res = torch.clamp(raw_res, -1.0, 127.0 / 128.0)
            out_state = torch.clamp(raw_state, -1.0, 127.0 / 128.0)
            out_flow = torch.clamp(raw_flow, -1.0, 127.0 / 128.0)
        return out_res, out_state, out_flow, raw_flow

    def forward_step(
        self,
        lr_curr: torch.Tensor,
        lr_prev: torch.Tensor,
        in_state: torch.Tensor,
        base_lr_curr: torch.Tensor = None,
        res_scale=1.0,
    ):
        B, _, lr_h, lr_w = lr_curr.shape
        H, W = lr_h // 2, lr_w // 2
        in_curr = s2d_2x(lr_curr * 2.0 - 1.0)
        in_prev = s2d_2x(lr_prev * 2.0 - 1.0)
        if in_state is None:
            in_state = torch.zeros((B, self.state_ch, H, W), dtype=lr_curr.dtype, device=lr_curr.device)

        out_res, next_state, out_flow, raw_flow = self.forward_raw(in_curr, in_prev, in_state)
        base_src = lr_curr if base_lr_curr is None else base_lr_curr
        base = catmull_rom_5tap_torch(base_src, H * 4, W * 4)
        delta = decode_sr_residual(unpack_4x4_residual(out_res))
        if not (isinstance(res_scale, (int, float)) and res_scale == 1.0):
            delta = delta * res_scale
        hr_pred = torch.clamp(base + delta, 0.0, 1.0)
        return hr_pred, next_state, out_res, out_flow, raw_flow


if __name__ == "__main__":
    m = XDNAOmni1440p()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"XDNAOmni1440p params: {n_params:,}")
    for H, W in ((144, 256), (720, 1280)):
        lr = torch.rand(1, 3, H, W)
        hr, st, res, fl, _ = m.forward_step(lr, lr, None)
        print(f"  LR {H}x{W} -> HR {tuple(hr.shape)}, res {tuple(res.shape)}, st {tuple(st.shape)}, flow {tuple(fl.shape)}")
