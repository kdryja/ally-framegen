"""
Deterministic PyTorch -> AMD XDNA 2 (XINT8) ONNX Exporter for XDNAOmni1440p (720p -> 1440p).

Exports the exact signed INT8 power-of-two QDQ ONNX graph (opset 19, INT8 I/O,
220 nodes, identical topology to silicon-verified `omni_G_5scale_conv`, metaDef=1):
  - in_curr   : [1, 12, 360, 640] int8 (scale=1/128, zp=0)
  - in_prev   : [1, 12, 360, 640] int8 (scale=1/128, zp=0)
  - in_state  : [1,  8, 360, 640] int8 (scale=1/128, zp=0)
  - out_res   : [1, 48, 360, 640] int8 (4x4x3 -> 2560x1440, 11,059,200 bytes)
  - out_state : [1,  8, 360, 640] int8
  - out_flow  : [1, 16, 180, 320] int8
"""

import argparse
import os
import numpy as np
import torch

from model_omni import QConv2d, QResBlock, QResizeUpBlock, P2ActQuant
from model_omni_1440p import XDNAOmni1440p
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


def export_xdna_omni_1440p_onnx(model: XDNAOmni1440p, out_path: str, H: int = 360, W: int = 640):
    assert H % 24 == 0 and W % 16 == 0, f"XDNAOmni1440p requires H%24==0, W%16==0; got {H}x{W}"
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

    xc = add_input("in_curr", model.in_q_curr)
    xp = add_input("in_prev", model.in_q_prev)
    xs = add_input("in_state", model.in_q_state)
    x_cat = uid("incat")
    nodes.append(_node_proto("Concat", [xc, xp, xs], [x_cat], x_cat, [_attr_int("axis", 1)]))
    x = add_qdq(x_cat, model.in_cat_q)

    s0 = add_conv(x, model.enc0)
    s1 = add_res(add_conv(s0, model.enc1), model.res1)
    s2 = add_res(add_res(add_conv(s1, model.enc2), model.res2_a), model.res2_b)
    s3_in = add_conv(s2, model.enc3)
    s4 = add_res(add_res(add_conv(s3_in, model.enc4), model.res4_a), model.res4_b)
    s3 = add_res(add_up(s4, s3_in, model.up3), model.dec3)

    d2 = add_res(add_up(s3, s2, model.up2), model.dec2)
    d1 = add_res(add_up(d2, s1, model.up1), model.dec1)
    d0 = add_conv(add_up(d1, s0, model.up0), model.dec0)

    add_out_q(add_conv(d0, model.head_res), "out_res", model.out_q_res)
    add_out_q(add_conv(d0, model.head_state), "out_state", model.out_q_state)
    add_out_q(add_conv(add_conv(d1, model.head_flow_mid), model.head_flow), "out_flow", model.out_q_flow)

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
        + _f_bytes(2, "xdna_omni_1440p")
        + b"".join(_f_bytes(5, i) for i in inits)
        + b"".join(_f_bytes(11, v) for v in inputs_vi)
        + b"".join(_f_bytes(12, v) for v in outputs_vi)
    )
    proto = _f_varint(1, 9) + _f_bytes(7, graph) + _f_bytes(8, _f_bytes(1, "") + _f_varint(2, 19))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(proto)
    print(f"[export-1440p] Wrote {out_path} ({len(proto)/1024:.1f} KB, H={H}, W={W}, nodes={len(nodes)})", flush=True)


def verify_parity_1440p(model: XDNAOmni1440p, onnx_path: str, H: int = 360, W: int = 640):
    try:
        import onnxruntime as ort
    except ImportError:
        print("[export-1440p] onnxruntime not installed here; skipping ORT-CPU parity check.")
        return

    model.eval()
    model.set_qat(True)
    rng = np.random.default_rng(1440)
    in_c = rng.integers(-128, 128, size=(1, 12, H, W), dtype=np.int8)
    in_p = rng.integers(-128, 128, size=(1, 12, H, W), dtype=np.int8)
    in_s = rng.integers(-64, 64, size=(1, model.state_ch, H, W), dtype=np.int8)

    with torch.no_grad():
        tc = torch.from_numpy(in_c.astype(np.float32)) / 128.0
        tp = torch.from_numpy(in_p.astype(np.float32)) / 128.0
        ts = torch.from_numpy(in_s.astype(np.float32)) / 128.0
        pr, ps, pf, _ = model.forward_raw(tc, tp, ts)
        pt_outs = [
            np.clip(np.round(t.numpy() * 128.0), -128, 127).astype(np.int8)
            for t in (pr, ps, pf)
        ]

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"in_curr": in_c, "in_prev": in_p, "in_state": in_s})
    for name, a, b in zip(("out_res", "out_state", "out_flow"), pt_outs, ort_outs):
        diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
        print(
            f"[parity-1440p] {name:9s} shape={list(b.shape)} MAE={diff.mean():.4f} LSB, max={diff.max()} LSB",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m = XDNAOmni1440p()
    m.load_state_dict(ck.get("ema", ck["model"]))
    m.set_qat(True)
    m.freeze_scales(True)
    export_xdna_omni_1440p_onnx(m, args.out, H=args.height, W=args.width)
    if args.verify:
        verify_parity_1440p(m, args.out, H=args.height, W=args.width)


if __name__ == "__main__":
    main()
