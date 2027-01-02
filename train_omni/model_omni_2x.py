"""
XDNA-Omni-2x: Single-Pass Fused 540p->1080p (2x) Temporal SR + 2x/3x/4x Optical-Flow VFI
for AMD XDNA 2 NPU (ROG Xbox Ally X / X20, Ryzen AI Z2 Extreme, 6x8 AIE2P).

Architecture locked by live X20 Z2E silicon sweep (`omni2x_J_480x272_c24_32_r0`):
  - 1,001,024 params | 998.2 KB signed INT8 ONNX | 234 nodes | metaDef=1 (100% AIE2P)
  - Real X20 silicon latency: 6.80 ms p50 / 6.91 ms mean (144.8 FPS) at opt_level=3
  - Verified 0.000 LSB (max=0) bit-exact parity across ALL 3 outputs at both opt=2 & opt=3!

Inputs (at S2D(2) 480x272 = 960x540 replicate-padded +4px bottom -> 960x544, pure signed INT8 scale=1/128):
  - in_curr  : [1, 12, 272, 480] SpaceToDepth(2) of current 960x544 RGB frame
  - in_prev  : [1, 12, 272, 480] SpaceToDepth(2) of previous 960x544 RGB frame
  - in_state : [1,  8, 272, 480] Causal recurrent temporal memory

Outputs (pure signed INT8 scale=1/128, zp=0, tail-cut for zero NPU DepthToSpace overhead):
  - out_res   : [1, 48, 272, 480] Companded 4x4 HR RGB residual (top 270 rows -> 1920x1080,
                480 * 270 * 48 = 6,220,800 int8 bytes: exact match to 720p->1080p SrShmSlot!)
  - out_state : [1,  8, 272, 480] Next-frame causal recurrent memory
  - out_flow  : [1, 16, 136, 240] Exact 16-ch dual-layer flow/logits/acc/UI/conf
                (top 135 rows -> 240x135 exact 16:9 flow grid for dualpyr_4tap.comp!)
"""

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
    nearest_pow2_scale,
    compand_flow,
    synthesize_vfi_crop_exact,
    _get_base_grid,
)


def unpack_4x4_residual(res_48: torch.Tensor) -> torch.Tensor:
    """Unpack [B, 48, H, W] -> [B, 3, 4H, 4W].
    Channel layout matches Vulkan sr_upscale.comp:
      sub = (py % 4) * 4 + (px % 4) in 0..15, ch = sub * 3 + c.
    """
    B, C48, H, W = res_48.shape
    assert C48 == 48, f"Expected 48 channels, got {C48}"
    # [B, 4(dy), 4(dx), 3(rgb), H, W] -> [B, 3(rgb), H, 4(dy), W, 4(dx)] -> [B, 3, 4H, 4W]
    x = res_48.view(B, 4, 4, 3, H, W).permute(0, 3, 4, 1, 5, 2).contiguous()
    return x.view(B, 3, H * 4, W * 4)


class XDNAOmni2x(nn.Module):
    """
    Single-pass fused 540p->1080p (2x) temporal SR + 240x136 16-ch VFI flow network.
    Matches silicon-verified `omni2x_J_480x272_c24_32_r0` (1,001,024 params, 234 ONNX nodes,
    6.80 ms p50 on Z2E XDNA 2 at opt_level=3, 0.000 LSB parity).
    """

    def __init__(self, state_ch: int = 8):
        super().__init__()
        c0, c1, c2, c3 = 24, 32, 64, 96
        self.state_ch = state_ch
        self.chs = (c0, c1, c2, c3)
        in_ch = 24 + state_ch  # 32

        # Fixed lossless power-of-two I/O scales (1/128, zp=0)
        self.in_q_curr = P2ActQuant(init_exp=-7, fixed=True)
        self.in_q_prev = P2ActQuant(init_exp=-7, fixed=True)
        self.in_q_state = P2ActQuant(init_exp=-7, fixed=True)
        self.in_cat_q = P2ActQuant(init_exp=-7, fixed=True)

        # 5-scale pure 2x encoder (480x272 -> 240x136 -> 120x68 -> 60x34 -> 30x17)
        self.enc0 = QConv2d(in_ch, c0, k=3, stride=1, relu=True)

        self.enc1 = QConv2d(c0, c1, k=3, stride=2, relu=True)
        self.res1 = QResBlock(c1, dilation=1)

        self.enc2 = QConv2d(c1, c2, k=3, stride=2, relu=True)
        self.res2_a = QResBlock(c2, dilation=1)
        self.res2_b = QResBlock(c2, dilation=2)

        self.enc3 = QConv2d(c2, c3, k=3, stride=2, relu=True)

        self.enc4 = QConv2d(c3, c3, k=3, stride=2, relu=True)
        self.res4_a = QResBlock(c3, dilation=1)
        self.res4_b = QResBlock(c3, dilation=2)

        # Decoder (Resize nearest 2x + skip concat + 1x1 fuse + residual refinement)
        self.up3 = QResizeUpBlock(c3, c3, c3, scale_hw=(2.0, 2.0))
        self.dec3 = QResBlock(c3, dilation=2)

        self.up2 = QResizeUpBlock(c3, c2, c2, scale_hw=(2.0, 2.0))
        self.dec2 = QResBlock(c2, dilation=2)

        self.up1 = QResizeUpBlock(c2, c1, c1, scale_hw=(2.0, 2.0))
        self.dec1 = QResBlock(c1, dilation=1)

        self.up0 = QResizeUpBlock(c1, c0, c0, scale_hw=(2.0, 2.0))
        self.dec0 = QConv2d(c0, c0, k=3, stride=1, relu=True)
        self.dec0_res = QResBlock(c0, dilation=1)

        # 2x SR Heads @ 480x272 (48-ch = 4x4x3 HR residual + 8-ch recurrent state)
        self.head_res = QConv2d(c0, 48, k=3, stride=1, relu=False, quant_out=False)
        self.head_state = QConv2d(c0, state_ch, k=1, stride=1, relu=False, quant_out=False)

        # VFI Flow Head @ 240x136 (c1->c1->16 matching silicon-verified omni2x_J)
        self.head_flow_mid = QConv2d(c1, c1, k=3, stride=1, relu=True)
        self.head_flow = QConv2d(c1, 16, k=3, stride=1, relu=False, quant_out=False)

        # Near-zero output head init (starts cleanly near Catmull-Rom + zero flow)
        nn.init.normal_(self.head_res.conv.weight, std=0.005)
        nn.init.zeros_(self.head_res.conv.bias)
        nn.init.normal_(self.head_state.conv.weight, std=0.02)
        nn.init.zeros_(self.head_state.conv.bias)
        nn.init.normal_(self.head_flow.conv.weight, std=0.002)
        nn.init.zeros_(self.head_flow.conv.bias)

        self.out_q_res = P2ActQuant(init_exp=-7, fixed=True)
        self.out_q_state = P2ActQuant(init_exp=-7, fixed=True)
        self.out_q_flow = P2ActQuant(init_exp=-7, fixed=True)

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
        d0 = self.dec0_res(self.dec0(self.up0(d1, s0)))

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
        """
        Full 2x SR + VFI step from [0, 1] LR frames [B, 3, 2H, 2W] -> [0, 1] HR [B, 3, 4H, 4W].
        Automatically bottom-replicate-pads LR if H (S2D height) is not divisible by 16
        (e.g., 960x540 -> 960x544 -> S2D 480x272 -> crop top 270 rows -> 1920x1080 + 240x135 flow).
        Optional `base_lr_curr` + `res_scale` replicate `sr_upscale.comp` for intermediate 16:9
        inputs (e.g. Steam's 1024x576 -> bilinear 960x540 NPU input, Catmull-Rom on 1024x576,
        res_scale = (1080 - 576) / (1080 - 540) = 504/540).
        """
        B, _, lr_h, lr_w = lr_curr.shape
        H_orig, W_orig = lr_h // 2, lr_w // 2
        pad_s2d_h = (16 - (H_orig % 16)) % 16
        pad_lr_h = pad_s2d_h * 2

        if pad_lr_h > 0:
            lr_c_pad = F.pad(lr_curr, (0, 0, 0, pad_lr_h), mode="replicate")
            lr_p_pad = F.pad(lr_prev, (0, 0, 0, pad_lr_h), mode="replicate")
        else:
            lr_c_pad = lr_curr
            lr_p_pad = lr_prev

        H_pad, W_pad = H_orig + pad_s2d_h, W_orig
        in_curr = s2d_2x(lr_c_pad * 2.0 - 1.0)
        in_prev = s2d_2x(lr_p_pad * 2.0 - 1.0)
        if in_state is None:
            in_state = torch.zeros((B, self.state_ch, H_pad, W_pad), dtype=lr_curr.dtype, device=lr_curr.device)

        out_res, next_state, out_flow, raw_flow = self.forward_raw(in_curr, in_prev, in_state)

        if pad_s2d_h > 0:
            out_res_act = out_res[:, :, :H_orig, :]
            out_flow_act = out_flow[:, :, : (H_orig // 2), :]
            raw_flow_act = raw_flow[:, :, : (H_orig // 2), :]
        else:
            out_res_act = out_res
            out_flow_act = out_flow
            raw_flow_act = raw_flow

        base_src = lr_curr if base_lr_curr is None else base_lr_curr
        base = catmull_rom_5tap_torch(base_src, lr_h * 2, lr_w * 2)
        delta = decode_sr_residual(unpack_4x4_residual(out_res_act))
        if not (isinstance(res_scale, (int, float)) and res_scale == 1.0):
            delta = delta * res_scale
        hr_pred = torch.clamp(base + delta, 0.0, 1.0)
        return hr_pred, next_state, out_res_act, out_flow_act, raw_flow_act


if __name__ == "__main__":
    m = XDNAOmni2x()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"XDNAOmni2x params: {n_params:,}")
    assert n_params == 1_001_024, f"Expected exact 1,001,024 params matching omni2x_J, got {n_params}"
    for H, W in ((128, 224), (160, 256), (540, 960)):
        lr = torch.rand(1, 3, H, W)
        hr, st, res, fl, _ = m.forward_step(lr, lr, None)
        print(f"  LR {H}x{W} -> HR {tuple(hr.shape)}, st {tuple(st.shape)}, flow {tuple(fl.shape)}")
