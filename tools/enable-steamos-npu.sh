#!/usr/bin/env bash
# Enable AMD XDNA 2 NPU (amdxdna) on official SteamOS 3.8 / 3.9+ (ROG Xbox Ally X / Z2E).
#
# Official SteamOS 3.8+ already ships amdxdna.ko and /usr/lib/firmware/amdnpu/17f0_11,
# but Valve's jupiter-hw-support package hardcodes `amd_iommu=off` in /etc/default/grub-steamos.
# AMD XDNA 2 requires IOMMUv2 SVA/PASID, so amdxdna refuses to probe unless `amd_iommu=off`
# is removed (replacing it with `iommu=pt` keeps zero GPU/NVMe DMA translation overhead).
#
# Because /etc is a writable overlay on SteamOS, this works with `steamos-readonly` left ON.
#
# Usage:
#   sudo bash enable-steamos-npu.sh          # enable NPU + regenerate GRUB
#   sudo bash enable-steamos-npu.sh --force  # skip PCI 1022:17f0 hardware check
#   sudo bash enable-steamos-npu.sh --revert # restore original GRUB, modprobe & limits
set -Eeuo pipefail

GRUB_STEAMOS="/etc/default/grub-steamos"
LIMITS_FILE="/etc/security/limits.d/90-ally-fg-memlock.conf"

MODE="apply"
FORCE=0

usage() {
    cat <<'EOF'
Usage: sudo bash enable-steamos-npu.sh [--force | --revert | --help]
  (default)  Enable AMD XDNA 2 NPU on SteamOS 3.8+/3.9+ and regenerate GRUB
  --force    Skip AMD XDNA 2 PCI (1022:17f0) check
  --revert   Restore all backed-up GRUB/modprobe files and remove memlock limits
  -h, --help Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --revert) MODE="revert" ;;
        --force)  FORCE=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "Error: unknown argument '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

if [[ "$(id -u)" -ne 0 ]]; then
    echo "Error: run this script as root (e.g. sudo bash enable-steamos-npu.sh)" >&2
    exit 1
fi

regen_grub() {
    if command -v update-grub >/dev/null 2>&1; then
        echo "==> Running update-grub..."
        update-grub
    elif command -v grub-mkconfig >/dev/null 2>&1; then
        local out="/boot/grub/grub.cfg"
        [[ -f /efi/EFI/steamos/grub.cfg ]] && out="/efi/EFI/steamos/grub.cfg"
        echo "==> Running grub-mkconfig -o ${out}..."
        grub-mkconfig -o "${out}"
    else
        echo "Warning: neither update-grub nor grub-mkconfig found — regenerate GRUB manually." >&2
    fi
}

if [[ "${MODE}" == "revert" ]]; then
    echo "==> Reverting XDNA Omni SteamOS NPU changes..."
    restored_grub=0
    REVERTED_BACKUPS=()
    shopt -s nullglob
    for bak in "${GRUB_STEAMOS}.bak.ally-fg" /etc/default/grub.bak.ally-fg /etc/default/grub.d/*.cfg.bak.ally-fg; do
        [[ -f "${bak}" ]] || continue
        orig="${bak%.bak.ally-fg}"
        cp -a "${bak}" "${orig}"
        REVERTED_BACKUPS+=("${bak}")
        echo "  Restored ${orig} from backup."
        restored_grub=1
    done
    for bak in /etc/modprobe.d/*.conf.bak.ally-fg; do
        [[ -f "${bak}" ]] || continue
        orig="${bak%.bak.ally-fg}"
        cp -a "${bak}" "${orig}"
        REVERTED_BACKUPS+=("${bak}")
        echo "  Restored ${orig} from backup."
    done
    shopt -u nullglob
    if [[ -f "${LIMITS_FILE}" ]]; then
        rm -f "${LIMITS_FILE}"
        echo "  Removed ${LIMITS_FILE}."
    fi
    if [[ "${restored_grub}" -eq 1 ]]; then
        regen_grub
    else
        echo "  No GRUB backups found (leaving GRUB untouched)."
    fi
    for bak in "${REVERTED_BACKUPS[@]}"; do
        rm -f "${bak}"
    done
    echo "Done. Reboot to restore default SteamOS boot flags."
    exit 0
fi

# 1. Verify XDNA 2 PCI device (1022:17f0)
found_xdna2=0
for d in /sys/bus/pci/devices/*; do
    [[ -r "$d/vendor" && -r "$d/device" ]] || continue
    v="$(cat "$d/vendor" 2>/dev/null || true)"
    p="$(cat "$d/device" 2>/dev/null || true)"
    if [[ "${v,,}" == "0x1022" && "${p,,}" == "0x17f0" ]]; then
        found_xdna2=1
        break
    fi
done
if [[ "${found_xdna2}" -eq 0 && "${FORCE}" -eq 0 ]]; then
    echo "Error: No AMD XDNA 2 NPU (PCI 1022:17f0) detected on this device." >&2
    echo "  XDNA Omni requires Ryzen AI Z2 Extreme / Strix Point / Strix Halo." >&2
    echo "  (Pass --force to override.)" >&2
    exit 1
fi

# 2. Verify running kernel ships amdxdna.ko (SteamOS 3.7 uses 6.11 and does not!)
krel="$(uname -r)"
has_mod=0
if [[ -d /sys/module/amdxdna ]] \
    || compgen -G "/lib/modules/${krel}/kernel/drivers/accel/amdxdna/amdxdna.ko*" >/dev/null 2>&1 \
    || grep -q "amdxdna" "/lib/modules/${krel}/modules.dep" 2>/dev/null \
    || grep -q "amdxdna" "/lib/modules/${krel}/modules.builtin" 2>/dev/null; then
    has_mod=1
fi
if [[ "${has_mod}" -eq 0 ]]; then
    echo "Error: Running kernel (${krel}) does not include the amdxdna driver (requires Linux >= 6.14)." >&2
    echo "  If you are on SteamOS 3.7, update to SteamOS 3.8 / 3.9 Stable first" >&2
    echo "  (Settings -> System -> Update), reboot, and re-run this script." >&2
    exit 1
fi

# 3. Check amdnpu firmware (covers Z2E 17f0_11, Strix Point 17f0_10, Krackan 17f0_12, Strix Halo 17f0_20)
if ! compgen -G "/usr/lib/firmware/amdnpu/17f0_*/npu*.sbin*" >/dev/null 2>&1; then
    echo "Warning: /usr/lib/firmware/amdnpu/17f0_* firmware not found — update linux-firmware." >&2
fi

# Warn if read-only vendor modprobe dirs blacklist amdxdna
shopt -s nullglob
for vf in /usr/lib/modprobe.d/*.conf /lib/modprobe.d/*.conf; do
    if grep -Eq '^[[:space:]]*(blacklist[[:space:]]+amdxdna|install[[:space:]]+amdxdna[[:space:]].*(false|true))' "$vf"; then
        echo "Warning: system file ${vf} blacklists amdxdna; an /etc/modprobe.d override may be required." >&2
    fi
done
shopt -u nullglob

# Track modified files so an unexpected failure (e.g. broken grub-mkconfig) rolls back cleanly
MODIFIED_FILES=()
NEW_BACKUPS=()
CREATED_LIMITS=0
rollback_on_err() {
    local rc=$?
    echo "Error: script failed (exit ${rc}); rolling back modified files..." >&2
    for f in "${MODIFIED_FILES[@]}"; do
        if [[ -f "${f}.bak.ally-fg" ]]; then
            cp -a "${f}.bak.ally-fg" "$f" || true
        fi
    done
    for b in "${NEW_BACKUPS[@]}"; do
        rm -f "$b" || true
    done
    if [[ "${CREATED_LIMITS}" -eq 1 ]]; then
        rm -f "${LIMITS_FILE}" || true
    fi
    exit "${rc}"
}
trap rollback_on_err ERR

# 4. Unblacklist amdxdna if a SteamOS tweak guide blacklisted it in /etc/modprobe.d
shopt -s nullglob
for f in /etc/modprobe.d/*.conf; do
    if grep -Eq '^[[:space:]]*(blacklist[[:space:]]+amdxdna|install[[:space:]]+amdxdna[[:space:]].*(false|true))' "$f"; then
        echo "==> Removing amdxdna blacklist in $f (backup: ${f}.bak.ally-fg)..."
        if [[ ! -f "${f}.bak.ally-fg" ]]; then
            cp -a "$f" "${f}.bak.ally-fg"
            NEW_BACKUPS+=("${f}.bak.ally-fg")
        fi
        MODIFIED_FILES+=("$f")
        sed -i -E 's|^([[:space:]]*(blacklist[[:space:]]+amdxdna|install[[:space:]]+amdxdna[[:space:]].*(false|true).*))$|# disabled by xdna-omni: \1|' "$f"
    fi
done

# 5. Swap amd_iommu=off / iommu=off -> iommu=pt in GRUB defaults (skipping comments, looping for adjacent/comma tokens)
changed_grub=0
for gf in "${GRUB_STEAMOS}" /etc/default/grub /etc/default/grub.d/*.cfg; do
    [[ -f "$gf" ]] || continue
    if grep -Eq '^[^#]*(^|[[:space:]"'\''])(amd_iommu=([^[:space:]"'\'']*,)?off([,[:space:]"'\'']|$)|iommu=off([[:space:]"'\'']|$))' "$gf"; then
        echo "==> Updating ${gf}: replacing amd_iommu=off / iommu=off with iommu=pt..."
        # Create backup if missing, OR refresh backup if a SteamOS A/B update restored a clean file (no iommu=pt yet)
        if [[ ! -f "${gf}.bak.ally-fg" ]]; then
            cp -a "$gf" "${gf}.bak.ally-fg"
            NEW_BACKUPS+=("${gf}.bak.ally-fg")
        elif ! grep -Eq '^[^#]*(^|[[:space:]"'\''])iommu=pt([[:space:]"'\'']|$)' "$gf"; then
            cp -a "$gf" "${gf}.bak.ally-fg"
        fi
        MODIFIED_FILES+=("$gf")
        sed -i -E \
            -e '/^[[:space:]]*#/b' \
            -e ':loop' \
            -e 's/(^|[[:space:]"'\''])amd_iommu=off([[:space:]"'\'']|$)/\1iommu=pt\2/g' \
            -e 's/(^|[[:space:]"'\''])iommu=off([[:space:]"'\'']|$)/\1iommu=pt\2/g' \
            -e 's/(^|[[:space:]"'\''])amd_iommu=off,([^[:space:]"'\'']+)/\1amd_iommu=\2 iommu=pt/g' \
            -e 's/(^|[[:space:]"'\''])amd_iommu=([^[:space:]"'\'']+),off([[:space:]"'\'']|$)/\1amd_iommu=\2 iommu=pt\3/g' \
            -e 's/(^|[[:space:]"'\''])amd_iommu=([^[:space:]"'\'']+),off,([^[:space:]"'\'']+)/\1amd_iommu=\2,\3 iommu=pt/g' \
            -e 't loop' \
            "$gf"
        changed_grub=1
    fi
done
shopt -u nullglob

if [[ "${changed_grub}" -eq 0 ]]; then
    echo "==> No amd_iommu=off / iommu=off found in GRUB defaults."
fi

# 6. Raise RLIMIT_MEMLOCK so amdxdna DMA buffer mmap (64 MB+) succeeds in systemd --user
echo "==> Writing ${LIMITS_FILE}..."
mkdir -p "$(dirname "${LIMITS_FILE}")"
if [[ ! -f "${LIMITS_FILE}" ]]; then
    CREATED_LIMITS=1
fi
cat > "${LIMITS_FILE}" <<'EOF'
# Allow AMD XDNA 2 NPU driver (amdxdna) to lock DMA buffers for XDNA Omni
* soft memlock unlimited
* hard memlock unlimited
EOF

# 7. Regenerate GRUB config
if [[ "${changed_grub}" -eq 1 ]]; then
    regen_grub
    for cfg in /efi/EFI/steamos/grub.cfg /boot/grub/grub.cfg; do
        [[ -f "$cfg" ]] || continue
        if grep -Eq '(^|[[:space:]"'\''])(amd_iommu=([^[:space:]"'\'']*,)?off([,[:space:]"'\'']|$)|iommu=off([[:space:]"'\'']|$))' "$cfg"; then
            echo "Warning: amd_iommu=off or iommu=off still appears in ${cfg} — check /etc/default/grub*." >&2
        else
            echo "  Verified: amd_iommu=off / iommu=off removed from ${cfg}."
        fi
    done
fi

trap - ERR

echo ""
echo "All set! Reboot your handheld now."
echo "After reboot, verify with: ls -la /dev/accel/accel0"
echo "(To undo anytime: curl -fsSL https://raw.githubusercontent.com/kdryja/xdna-omni/main/tools/enable-steamos-npu.sh | sudo bash -s -- --revert)"
