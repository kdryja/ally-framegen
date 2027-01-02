#!/bin/bash
# Install XDNA Omni into Decky Loader. Run from the staged plugin directory: sudo ./install.sh
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run with sudo."; exit 1; }
SRC=$(cd "$(dirname "$0")" && pwd)
USER_HOME=$(getent passwd "${SUDO_USER:?run with sudo from your user account}" | cut -d: -f6)
PLUGINS="$USER_HOME/homebrew/plugins"
DST="$PLUGINS/ally-framegen"
[ -d "$PLUGINS" ] || { echo "Decky Loader not found in $USER_HOME/homebrew"; exit 1; }

install -d -o root -g root -m 755 "$DST" "$DST/dist" "$DST/bin"
install -o root -g root -m 644 "$SRC/plugin.json" "$SRC/package.json" "$SRC/main.py" "$DST/"
[ -f "$SRC/LICENSE" ] && install -o root -g root -m 644 "$SRC/LICENSE" "$DST/"
[ -f "$SRC/README.md" ] && install -o root -g root -m 644 "$SRC/README.md" "$DST/"
install -o root -g root -m 644 "$SRC/dist/index.js" "$DST/dist/"
install -o root -g root -m 755 "$SRC/bin/ally-fg-npud" "$SRC/bin/libally_fg_vk.so" "$DST/bin/"
install -o root -g root -m 644 "$SRC/bin/VkLayer_ALLYFG_frame_generation.json" "$DST/bin/"
rm -f "$DST/bin/patch_xclbin.py"
rm -rf "$DST/__pycache__"
if [ -d "$SRC/models" ]; then
    install -d -o root -g root -m 755 "$DST/models"
    for mf in "$SRC/models/"*.onnx; do
        [ -f "$mf" ] && install -o root -g root -m 644 "$mf" "$DST/models/"
    done
fi

systemctl restart plugin_loader
echo "Installed XDNA Omni to $DST and restarted Decky."
