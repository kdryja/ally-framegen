#!/usr/bin/env python3
"""Compile GLSL compute shaders into C++ SPIR-V headers (RGBA8 + RGBA16F, or --rgba8-only)."""
import os
import shutil
import struct
import subprocess
import sys
import tempfile


def compile_spv(compiler: str, src: str, out_spv: str, defines: list[str]) -> list[int]:
    if os.path.basename(compiler) == "glslangValidator":
        cmd = [compiler, "-V", "--target-env", "vulkan1.0", "-S", "comp"]
        for d in defines:
            cmd.append(f"-D{d}")
        cmd.extend([src, "-o", out_spv])
    else:
        cmd = [compiler, "--target-env=vulkan1.0", "-fshader-stage=compute", "-O"]
        for d in defines:
            cmd.append(f"-D{d}")
        cmd.extend([src, "-o", out_spv])
    subprocess.run(cmd, check=True)
    with open(out_spv, "rb") as f:
        raw = f.read()
    if len(raw) % 4 != 0:
        raise RuntimeError(f"SPIR-V output {out_spv} size {len(raw)} is not 4-byte aligned")
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def format_array(name: str, words: list[int]) -> str:
    lines = [f"static constexpr uint32_t {name}[{len(words)}] = {{"]
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def main():
    args = [a for a in sys.argv[1:] if a != "--rgba8-only"]
    rgba8_only = "--rgba8-only" in sys.argv[1:]
    if len(args) not in (2, 3):
        sys.exit("Usage: gen_spv_header.py [--rgba8-only] <shader.comp> <out_spv.hpp> [symbol_prefix]")
    src, dst = args[0], args[1]
    prefix = args[2] if len(args) == 3 else "kDualpyr"
    compiler = shutil.which("glslangValidator") or shutil.which("glslc")
    if not compiler:
        sys.exit("Neither glslangValidator nor glslc found in PATH")

    with tempfile.TemporaryDirectory(prefix="ally-fg-spv-") as td:
        w8 = compile_spv(compiler, src, os.path.join(td, "rgba8.spv"), [])
        body = format_array(f"{prefix}Rgba8Spv", w8) + "\n"
        if not rgba8_only:
            w16 = compile_spv(compiler, src, os.path.join(td, "rgba16f.spv"), ["OUT_FMT_RGBA16F"])
            body += format_array(f"{prefix}Rgba16fSpv", w16) + "\n"
            summary = f"{len(w8)} + {len(w16)}"
        else:
            summary = f"{len(w8)}"

    header = "#pragma once\n#include <cstdint>\nnamespace allyfg {\n" + body + "} // namespace allyfg\n"
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(header)
    os.replace(tmp, dst)
    print(f"Generated {dst} ({summary} SPIR-V words via {os.path.basename(compiler)})")


if __name__ == "__main__":
    main()
