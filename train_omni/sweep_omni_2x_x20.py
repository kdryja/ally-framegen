"""
Live X20 AMD XDNA 2 Silicon Sweep for XDNA-Omni-2x (Fused Single-Pass 540p->1080p SR + 2x/3x/4x VFI).

960x540 -> S2D(2) 480x270 (or padded 480x272 / 480x288) -> 48-ch (4x4x3) 1920x1080 HR residual
(480 * 270 * 48 = 6,220,800 int8 bytes: EXACT byte-for-byte match to 720p->1080p SrShmSlot!)
+ 8-ch recurrent state + 16-ch VFI optical flow at H/2 x W/2 (240x136 or 240x144).

Generates 6 Pareto XINT8 ONNX candidates obeying all Ryzen AI 1.9 VAIP compiler rules
(signed INT8 zp=0, power-of-two scales, max dilation=2, Resize(nearest), no k=5 s=4).
"""

import os
import sys
import numpy as np


def _varint(v: int) -> bytes:
    out = bytearray()
    if v < 0:
        v &= (1 << 64) - 1
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _fv(fn: int, v: int) -> bytes:
    return _varint((fn << 3) | 0) + _varint(v)


def _fb(fn: int, b) -> bytes:
    if isinstance(b, str):
        b = b.encode("utf-8")
    return _varint((fn << 3) | 2) + _varint(len(b)) + b


def _ai(n: str, v: int) -> bytes:
    return _fb(1, n) + _fv(3, v) + _fv(20, 2)


def _ais(n: str, vs) -> bytes:
    b = _fb(1, n) + _fv(20, 7)
    for v in vs:
        b += _fv(8, v)
    return b


def _as(n: str, s: str) -> bytes:
    return _fb(1, n) + _fb(4, s) + _fv(20, 3)


def _tp(name: str, arr: np.ndarray) -> bytes:
    dt = {np.float32: 1, np.uint8: 2, np.int8: 3, np.int64: 7}[arr.dtype.type]
    b = b"".join(_fv(1, int(d)) for d in arr.shape)
    return b + _fv(2, dt) + _fb(8, name) + _fb(9, np.ascontiguousarray(arr).tobytes())


def _vi(name: str, shape, dt: int = 3) -> bytes:
    dims = b"".join(_fb(1, _fv(1, int(d))) for d in shape)
    return _fb(1, name) + _fb(2, _fb(1, _fv(1, dt) + _fb(2, dims)))


def _np(op: str, ins, outs, name: str, attrs=()) -> bytes:
    return (
        b"".join(_fb(1, i) for i in ins)
        + b"".join(_fb(2, o) for o in outs)
        + _fb(3, name)
        + _fb(4, op)
        + b"".join(_fb(5, a) for a in attrs)
    )


class Omni2xBuilder:
    def __init__(self, seed: int = 42):
        self.nodes, self.inits, self.ctr = [], [], 0
        self.rng = np.random.default_rng(seed)
        self.params = 0

    def uid(self, p: str) -> str:
        self.ctr += 1
        return f"{p}_{self.ctr}"

    def qdq(self, x: str, sc: float = 1.0 / 32.0) -> str:
        sn, zn = self.uid("as"), self.uid("az")
        self.inits += [_tp(sn, np.array(sc, dtype=np.float32)), _tp(zn, np.array(0, dtype=np.int8))]
        q, dq = self.uid("aq"), self.uid("adq")
        self.nodes += [_np("QuantizeLinear", [x, sn, zn], [q], q), _np("DequantizeLinear", [q, sn, zn], [dq], dq)]
        return dq

    def inp(self, name: str, sc: float = 1.0 / 128.0) -> str:
        sn, zn = self.uid("ins"), self.uid("inz")
        self.inits += [_tp(sn, np.array(sc, dtype=np.float32)), _tp(zn, np.array(0, dtype=np.int8))]
        dq = self.uid("indq")
        self.nodes.append(_np("DequantizeLinear", [name, sn, zn], [dq], dq))
        return dq

    def conv(self, x, ic, oc, k=3, s=(1, 1), d=(1, 1), relu=True, quant_out=True):
        if isinstance(s, int):
            s = (s, s)
        if isinstance(d, int):
            d = (d, d)
        if isinstance(k, int):
            k = (k, k)
        wq = self.rng.integers(-20, 21, size=(oc, ic, k[0], k[1]), dtype=np.int8)
        bq = np.zeros((oc,), dtype=np.int8)
        self.params += int(wq.size + bq.size)
        wn, wsn, wzn, wdq = self.uid("w"), self.uid("ws"), self.uid("wz"), self.uid("wdq")
        bn, bsn, bzn, bdq = self.uid("b"), self.uid("bs"), self.uid("bz"), self.uid("bdq")
        self.inits += [
            _tp(wn, wq),
            _tp(wsn, np.array(1.0 / 64.0, dtype=np.float32)),
            _tp(wzn, np.array(0, dtype=np.int8)),
            _tp(bn, bq),
            _tp(bsn, np.array(1.0 / 4096.0, dtype=np.float32)),
            _tp(bzn, np.array(0, dtype=np.int8)),
        ]
        self.nodes += [
            _np("DequantizeLinear", [wn, wsn, wzn], [wdq], wdq),
            _np("DequantizeLinear", [bn, bsn, bzn], [bdq], bdq),
        ]
        p0, p1 = (k[0] // 2) * d[0], (k[1] // 2) * d[1]
        co = self.uid("c")
        self.nodes.append(
            _np(
                "Conv",
                [x, wdq, bdq],
                [co],
                co,
                [
                    _ais("kernel_shape", [k[0], k[1]]),
                    _ais("strides", [s[0], s[1]]),
                    _ais("pads", [p0, p1, p0, p1]),
                    _ais("dilations", [d[0], d[1]]),
                ],
            )
        )
        cur = co
        if relu:
            r = self.uid("r")
            self.nodes.append(_np("Relu", [cur], [r], r))
            cur = r
        if quant_out:
            cur = self.qdq(cur)
        return cur

    def res(self, x, ch, d=1):
        y = self.conv(self.conv(x, ch, ch, 3, 1, d, True, True), ch, ch, 3, 1, d, False, True)
        a = self.uid("add")
        self.nodes.append(_np("Add", [x, y], [a], a))
        return self.qdq(a)

    def up(self, x, skip, ic, sc_ch, oc, scale_hw=(2.0, 2.0)):
        rn = self.uid("rscales")
        self.inits.append(_tp(rn, np.array([1.0, 1.0, float(scale_hw[0]), float(scale_hw[1])], dtype=np.float32)))
        u = self.uid("up")
        self.nodes.append(
            _np(
                "Resize",
                [x, "", rn],
                [u],
                u,
                [
                    _as("mode", "nearest"),
                    _as("coordinate_transformation_mode", "asymmetric"),
                    _as("nearest_mode", "floor"),
                ],
            )
        )
        u = self.qdq(u)
        cat = self.uid("cat")
        self.nodes.append(_np("Concat", [u, skip], [cat], cat, [_ai("axis", 1)]))
        cat = self.qdq(cat)
        return self.conv(cat, ic + sc_ch, oc, k=1, s=1, d=1, relu=True, quant_out=True)

    def out_q(self, x: str, name: str, sc: float = 1.0 / 128.0):
        sn, zn = self.uid("os"), self.uid("oz")
        self.inits += [_tp(sn, np.array(sc, dtype=np.float32)), _tp(zn, np.array(0, dtype=np.int8))]
        self.nodes.append(_np("QuantizeLinear", [x, sn, zn], [name], f"q_{name}"))

    def write(self, path: str, name: str, H: int, W: int, state_ch: int = 8):
        ins = [
            _vi("in_curr", [1, 12, H, W], 3),
            _vi("in_prev", [1, 12, H, W], 3),
            _vi("in_state", [1, state_ch, H, W], 3),
        ]
        outs = [
            _vi("out_res", [1, 48, H, W], 3),
            _vi("out_state", [1, state_ch, H, W], 3),
            _vi("out_flow", [1, 16, H // 2, W // 2], 3),
        ]
        graph = (
            b"".join(_fb(1, n) for n in self.nodes)
            + _fb(2, name)
            + b"".join(_fb(5, i) for i in self.inits)
            + b"".join(_fb(11, v) for v in ins)
            + b"".join(_fb(12, v) for v in outs)
        )
        proto = _fv(1, 9) + _fb(7, graph) + _fb(8, _fb(1, "") + _fv(2, 19))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(proto)
        return len(proto)


def build_candidate(out_path: str, name: str, H: int, W: int, chs, strides, extra_dec0_res: bool = False):
    c0, c1, c2, c3 = chs
    state_ch = 8
    b = Omni2xBuilder(seed=42)

    xc = b.inp("in_curr")
    xp = b.inp("in_prev")
    xs = b.inp("in_state")
    x_cat = b.uid("incat")
    b.nodes.append(_np("Concat", [xc, xp, xs], [x_cat], x_cat, [_ai("axis", 1)]))
    x = b.qdq(x_cat, 1.0 / 128.0)

    s0 = b.conv(x, 24 + state_ch, c0, 3, 1, 1)
    s1 = b.res(b.conv(s0, c0, c1, 3, strides[0], 1), c1, 1)
    s2 = b.res(b.res(b.conv(s1, c1, c2, 3, strides[1], 1), c2, 1), c2, 2)
    s3_in = b.conv(s2, c2, c3, 3, strides[2], 1)

    if len(strides) == 4:
        s4 = b.res(b.res(b.conv(s3_in, c3, c3, 3, strides[3], 1), c3, 1), c3, 2)
        s3 = b.res(b.up(s4, s3_in, c3, c3, c3, strides[3]), c3, 2)
    else:
        s3 = b.res(b.res(s3_in, c3, 1), c3, 2)

    d2 = b.res(b.up(s3, s2, c3, c2, c2, strides[2]), c2, 2)
    d1 = b.res(b.up(d2, s1, c2, c1, c1, strides[1]), c1, 1)
    d0 = b.conv(b.up(d1, s0, c1, c0, c0, strides[0]), c0, c0, 3, 1, 1)
    if extra_dec0_res:
        d0 = b.res(d0, c0, 1)

    # 48-ch (4x4x3) 2x HR SR residual + 8-ch recurrent state + 16-ch H/2 x W/2 VFI flow
    b.out_q(b.conv(d0, c0, 48, 3, 1, 1, relu=False, quant_out=False), "out_res")
    b.out_q(b.conv(d0, c0, state_ch, 1, 1, 1, relu=False, quant_out=False), "out_state")
    f_mid = b.conv(d1, c1, c1, 3, 1, 1, relu=True, quant_out=True)
    b.out_q(b.conv(f_mid, c1, 16, 3, 1, 1, relu=False, quant_out=False), "out_flow")

    nbytes = b.write(out_path, name, H, W, state_ch)
    print(f"[gen] {name:36s} {W}x{H} ch={chs} params={b.params:9,d} nodes={len(b.nodes):3d} size={nbytes/1024:.1f}KB")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/omni2x_sweep"
    os.makedirs(out_dir, exist_ok=True)
    specs = [
        ("omni2x_A_480x272_5s_base",  272, 480, (16, 32, 64, 96), [(2, 2), (2, 2), (2, 2), (2, 2)], False),
        ("omni2x_B_480x288_5s_3x2",   288, 480, (16, 32, 64, 96), [(2, 2), (2, 2), (2, 2), (3, 2)], False),
        ("omni2x_C_480x288_5s_2x2",   288, 480, (16, 32, 64, 96), [(2, 2), (2, 2), (2, 2), (2, 2)], False),
        ("omni2x_D_480x288_5s_wide",  288, 480, (24, 40, 64, 96), [(2, 2), (2, 2), (2, 2), (2, 2)], False),
        ("omni2x_E_480x272_5s_wide",  272, 480, (24, 40, 64, 96), [(2, 2), (2, 2), (2, 2), (2, 2)], False),
        ("omni2x_F_480x288_5s_dec0r", 288, 480, (24, 40, 64, 96), [(2, 2), (2, 2), (2, 2), (3, 2)], True),
        ("omni2x_G_480x270_4s_nopad", 270, 480, (24, 40, 64, 96), [(2, 2), (3, 2), (3, 2)],         False),
    ]
    for name, H, W, chs, strides, dec0r in specs:
        build_candidate(os.path.join(out_dir, f"{name}.onnx"), name, H, W, chs, strides, dec0r)


if __name__ == "__main__":
    main()
