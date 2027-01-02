#!/usr/bin/env python3
"""Build the Decky plugin ZIP for "Install Plugin from ZIP File" / "Install Plugin from URL".

Decky expects one top-level folder containing plugin.json and extracts it into
~/homebrew/plugins/<NAME>. Using the folder name "ally-framegen" matches install.sh
so ZIP installs upgrade in place and preserve ~/homebrew/settings/ally-framegen.

Usage: python3 tools/build_zip.py [OUT_DIR]   (default: build/)
Writes OUT_DIR/ally-framegen.zip and OUT_DIR/ally-framegen.zip.sha256.
Entries are sorted and carry the last commit's timestamp for reproducible builds.
"""
import hashlib
import os
import subprocess
import sys
import time
import zipfile

NAME = "ally-framegen"

FILES = [
    ("plugin.json", 0o644),
    ("package.json", 0o644),
    ("main.py", 0o644),
    ("dist/index.js", 0o644),
    ("LICENSE", 0o644),
    ("README.md", 0o644),
    ("install.sh", 0o755),
    ("bin/ally-fg-npud", 0o755),
    ("bin/libally_fg_vk.so", 0o755),
    ("bin/VkLayer_ALLYFG_frame_generation.json", 0o644),
    ("models/xdna_vfi_v1_int8.onnx", 0o644),
    ("models/xdna_tsr_15x_640x360_int8.onnx", 0o644),
    ("models/xdna_omni_v1_640x360_int8.onnx", 0o644),
    ("models/xdna_omni_2x_480x272_int8.onnx", 0o644),
    ("models/xdna_omni_1440p_640x360_int8.onnx", 0o644),
]

OPTIONAL_FILES = [
    ("models/xdna_tsr_15x_640x384_int8.onnx", 0o644),
    ("models/xdna_tsr_15x_int8.onnx", 0o644),
]

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plugin_dir = os.path.join(root, "plugin")
out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "build"))
os.makedirs(out, exist_ok=True)

missing = [rel for rel, _ in FILES if not os.path.isfile(os.path.join(plugin_dir, rel))]
if missing:
    sys.exit(f"Missing required plugin files (run `make` first): {', '.join(missing)}")

bundle_files = list(FILES) + [
    (rel, mode) for rel, mode in OPTIONAL_FILES if os.path.isfile(os.path.join(plugin_dir, rel))
]

try:
    stamp = int(
        subprocess.run(
            ["git", "-C", root, "log", "-1", "--format=%ct"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
except (OSError, subprocess.CalledProcessError, ValueError):
    stamp = int(time.time())
date_time = time.gmtime(max(stamp, 315532800))[:6]  # ZIP minimum timestamp is 1980-01-01

zip_path = os.path.join(out, f"{NAME}.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for rel, mode in sorted(bundle_files, key=lambda x: x[0]):
        info = zipfile.ZipInfo(f"{NAME}/{rel}", date_time)
        info.create_system = 3  # UNIX so external_attr POSIX mode bits apply cleanly
        info.external_attr = (0o100000 | mode) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        with open(os.path.join(plugin_dir, rel), "rb") as f:
            z.writestr(info, f.read())

with open(zip_path, "rb") as f:
    digest = hashlib.sha256(f.read()).hexdigest()
with open(zip_path + ".sha256", "w", encoding="utf-8") as f:
    f.write(f"{digest}  {NAME}.zip\n")
print(f"{zip_path}\nsha256 {digest}")
