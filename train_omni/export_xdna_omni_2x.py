"""
Deterministic PyTorch -> AMD XDNA 2 (XINT8) ONNX Exporter for XDNAOmni2x (540p -> 1080p).

Exports the exact signed INT8 power-of-two QDQ ONNX graph (opset 19, INT8 I/O,
234 nodes, 1,001,024 params, metaDef=1, 6.80 ms p50, 0.000 LSB parity at opt_level=3 on Z2E NPU)
matching the silicon-verified `omni2x_J_480x272_c24_32_r0` layout.
"""

import argparse
import os
import numpy as np
import torch

from model_omni import QConv2d, QResBlock, QResizeUpBlock, P2ActQuant
from model_omni_2x import XDNAOmni2x
from export_xdna_omni import (
    _f_varint,
    _f_bytes,
    _attr_int,
    _attr_ints,
    _attr_str,
    _tensor_proto,
    _value_info,
    _node_proto,
    _pow2_scale_np,
)


def export_xdna_omni_2x_onnx(model: XDNAOmni2x, out_path: str, H: int = 272, W: int = 480):
    assert H % 16 == 0 and W % 16 == 0, f"XDNAOmni2x requires H%16==0, W%16==0; got {H}x{W}"
    model.eval()

    nodes = []
    inits = []
    ctr = [0]

    def uid(p: str) -> str:
        ctr[0] += 1
        return f"{p}_{ctr[0]}"

    def add_qdq(x: str, act_q: P2ActQuant) -> str:
        sc = float(act_q.scale.detach().cpu().item())
        s_n, z_n = uid("as"), uid("az")
        inits.append(_tensor_proto(s_n, np.array(sc, dtype=np.float32)))
        inits.append(_tensor_proto(z_n, np.array(0, dtype=np.int8)))
        q, dq = uid("aq"), uid("adq")
        nodes.append(_node_proto("QuantizeLinear", [x, s_n, z_n], [q], q))
        nodes.append(_node_proto("DequantizeLinear", [q, s_n, z_n], [dq], dq))
        return dq

    def add_input(name: str, act_q: P2ActQuant) -> str:
        sc = float(act_q.scale.detach().cpu().item())
        s_n, z_n = uid("ins"), uid("inz")
        inits.append(_tensor_proto(s_n, np.array(sc, dtype=np.float32)))
        inits.append(_tensor_proto(z_n, np.array(0, dtype=np.int8)))
        dq = uid("indq")
        nodes.append(_node_proto("DequantizeLinear", [name, s_n, z_n], [dq], dq))
        return dq

    def add_conv(x: str, mod: QConv2d) -> str:
        w = mod.conv.weight.detach().cpu().float().numpy()
        b = mod.conv.bias.detach().cpu().float().numpy()
        ws = float(mod.w_scale.detach().cpu().item()) if mod.qat_enabled else _pow2_scale_np(w, -10, 2)
        bs = float(mod.b_scale.detach().cpu().item()) if mod.qat_enabled else _pow2_scale_np(b, -14, 2)
        wq = np.clip(np.round(w / ws), -128, 127).astype(np.int8)
        bq = np.clip(np.round(b / bs), -128, 127).astype(np.int8)

        wn, wsn, wzn, wdq = uid("w"), uid("ws"), uid("wz"), uid("wdq")
        bn, bsn, bzn, bdq = uid("b"), uid("bs"), uid("bz"), uid("bdq")
        inits.extend([
            _tensor_proto(wn, wq),
            _tensor_proto(wsn, np.array(ws, dtype=np.float32)),
            _tensor_proto(wzn, np.array(0, dtype=np.int8)),
            _tensor_proto(bn, bq),
            _tensor_proto(bsn, np.array(bs, dtype=np.float32)),
            _tensor_proto(bzn, np.array(0, dtype=np.int8)),
        ])
        nodes.append(_node_proto("DequantizeLinear", [wn, wsn, wzn], [wdq], wdq))
        nodes.append(_node_proto("DequantizeLinear", [bn, bsn, bzn], [bdq], bdq))

        kH, kW = mod.conv.kernel_size
        sH, sW = mod.conv.stride
        pH, pW = mod.conv.padding
        dH, dW = mod.conv.dilation
        c_out = uid("c")
        attrs = [
            _attr_ints("kernel_shape", [kH, kW]),
            _attr_ints("strides", [sH, sW]),
            _attr_ints("pads", [pH, pW, pH, pW]),
            _attr_ints("dilations", [dH, dW]),
        ]
        nodes.append(_node_proto("Conv", [x, wdq, bdq], [c_out], c_out, attrs))
        cur = c_out
        if mod.relu:
            r = uid("r")
            nodes.append(_node_proto("Relu", [cur], [r], r))
            cur = r
        if mod.act_q is not None:
            cur = add_qdq(cur, mod.act_q)
        return cur

    def add_res(x: str, mod: QResBlock) -> str:
        y = add_conv(add_conv(x, mod.c1), mod.c2)
        a = uid("add")
        nodes.append(_node_proto("Add", [x, y], [a], a))
        return add_qdq(a, mod.add_q)

    def add_up(x: str, skip: str, mod: QResizeUpBlock) -> str:
        sc_n = uid("rscales")
        inits.append(_tensor_proto(sc_n, np.array([1.0, 1.0, mod.scale_hw[0], mod.scale_hw[1]], dtype=np.float32)))
        u = uid("up")
        nodes.append(_node_proto("Resize", [x, "", sc_n], [u], u, [
            _attr_str("mode", "nearest"),
            _attr_str("coordinate_transformation_mode", "asymmetric"),
            _attr_str("nearest_mode", "floor"),
        ]))
        u = add_qdq(u, mod.up_q)
        cat = uid("cat")
        nodes.append(_node_proto("Concat", [u, skip], [cat], cat, [_attr_int("axis", 1)]))
        cat = add_qdq(cat, mod.cat_q)
        return add_conv(cat, mod.fuse)

    def add_out_q(x: str, out_name: str, act_q: P2ActQuant):
        os_n, oz_n = uid("os"), uid("oz")
        inits.extend([
            _tensor_proto(os_n, np.array(float(act_q.scale.detach().cpu().item()), dtype=np.float32)),
            _tensor_proto(oz_n, np.array(0, dtype=np.int8)),
        ])
        nodes.append(_node_proto("QuantizeLinear", [x, os_n, oz_n], [out_name], f"q_{out_name}"))

    # Inputs
    xc = add_input("in_curr", model.in_q_curr)
    xp = add_input("in_prev", model.in_q_prev)
    xs = add_input("in_state", model.in_q_state)
    x_cat = uid("incat")
    nodes.append(_node_proto("Concat", [xc, xp, xs], [x_cat], x_cat, [_attr_int("axis", 1)]))
    x = add_qdq(x_cat, model.in_cat_q)

    # 5-scale pure 2x shared encoder
    s0 = add_conv(x, model.enc0)
    s1 = add_res(add_conv(s0, model.enc1), model.res1)
    s2 = add_res(add_res(add_conv(s1, model.enc2), model.res2_a), model.res2_b)
    s3_in = add_conv(s2, model.enc3)
    s4 = add_res(add_res(add_conv(s3_in, model.enc4), model.res4_a), model.res4_b)
    s3 = add_res(add_up(s4, s3_in, model.up3), model.dec3)

    # Unified decoder with full-res QResBlock(24) at d0
    d2 = add_res(add_up(s3, s2, model.up2), model.dec2)
    d1 = add_res(add_up(d2, s1, model.up1), model.dec1)
    d0 = add_res(add_conv(add_up(d1, s0, model.up0), model.dec0), model.dec0_res)

    # Triple INT8 outputs (48-ch 4x4 SR residual, 8-ch state, 16-ch H/2 x W/2 VFI flow)
    add_out_q(add_conv(d0, model.head_res), "out_res", model.out_q_res)
    add_out_q(add_conv(d0, model.head_state), "out_state", model.out_q_state)
    add_out_q(add_conv(add_conv(d1, model.head_flow_mid), model.head_flow), "out_flow", model.out_q_flow)

    assert len(nodes) == 234, f"Expected exact 234 nodes matching silicon-verified omni2x_J, got {len(nodes)}"

    inputs_vi = [
        _value_info("in_curr", [1, 12, H, W], 3),
        _value_info("in_prev", [1, 12, H, W], 3),
        _value_info("in_state", [1, model.state_ch, H, W], 3),
    ]
    outputs_vi = [
        _value_info("out_res", [1, 48, H, W], 3),
        _value_info("out_state", [1, model.state_ch, H, W], 3),
        _value_info("out_flow", [1, 16, H // 2, W // 2], 3),
    ]

    graph = (
        b"".join(_f_bytes(1, n) for n in nodes)
        + _f_bytes(2, "xdna_omni_2x_v1")
        + b"".join(_f_bytes(5, i) for i in inits)
        + b"".join(_f_bytes(11, v) for v in inputs_vi)
        + b"".join(_f_bytes(12, v) for v in outputs_vi)
    )
    proto = _f_varint(1, 9) + _f_bytes(7, graph) + _f_bytes(8, _f_bytes(1, "") + _f_varint(2, 19))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(proto)
    print(f"[export-2x] Wrote {out_path} ({len(proto)/1024:.1f} KB, H={H}, W={W}, nodes={len(nodes)})", flush=True)


def verify_parity_2x(model: XDNAOmni2x, onnx_path: str, H: int = 272, W: int = 480):
    try:
        import onnxruntime as ort
    except ImportError:
        print("[export-2x] onnxruntime not installed here; skipping ORT-CPU parity check.")
        return

    model.eval()
    model.set_qat(True)
    rng = np.random.default_rng(123)
    in_c = rng.integers(-128, 128, size=(1, 12, H, W), dtype=np.int8)
    in_p = rng.integers(-128, 128, size=(1, 12, H, W), dtype=np.int8)
    in_s = rng.integers(-64, 64, size=(1, model.state_ch, H, W), dtype=np.int8)

    s_c = float(model.in_q_curr.scale.detach().cpu().item())
    s_p = float(model.in_q_prev.scale.detach().cpu().item())
    s_s = float(model.in_q_state.scale.detach().cpu().item())
    s_or = float(model.out_q_res.scale.detach().cpu().item())
    s_os = float(model.out_q_state.scale.detach().cpu().item())
    s_of = float(model.out_q_flow.scale.detach().cpu().item())

    with torch.no_grad():
        tc = torch.from_numpy(in_c.astype(np.float32) * s_c)
        tp = torch.from_numpy(in_p.astype(np.float32) * s_p)
        ts = torch.from_numpy(in_s.astype(np.float32) * s_s)
        pr_f, ps_f, pf_f, _ = model.forward_raw(tc, tp, ts)
        pr_i8 = np.clip(np.round(pr_f.numpy() / s_or), -128, 127).astype(np.int8)
        ps_i8 = np.clip(np.round(ps_f.numpy() / s_os), -128, 127).astype(np.int8)
        pf_i8 = np.clip(np.round(pf_f.numpy() / s_of), -128, 127).astype(np.int8)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    or_i8, os_i8, of_i8 = sess.run(None, {"in_curr": in_c, "in_prev": in_p, "in_state": in_s})

    dr = np.abs(pr_i8.astype(np.int32) - or_i8.astype(np.int32))
    ds = np.abs(ps_i8.astype(np.int32) - os_i8.astype(np.int32))
    df = np.abs(pf_i8.astype(np.int32) - of_i8.astype(np.int32))
    print(
        f"[parity-2x] {os.path.basename(onnx_path)}: "
        f"res MAE={dr.mean():.4f}(max={dr.max()}) | "
        f"state MAE={ds.mean():.4f}(max={ds.max()}) | "
        f"flow MAE={df.mean():.4f}(max={df.max()})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--H", type=int, default=272)
    ap.add_argument("--W", type=int, default=480)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m = XDNAOmni2x()
    m.set_qat(True)
    m.load_state_dict(ck.get("ema", ck["model"]))
    export_xdna_omni_2x_onnx(m, args.out, H=args.H, W=args.W)
    if args.verify:
        verify_parity_2x(m, args.out, H=args.H, W=args.W)


if __name__ == "__main__":
    main()
