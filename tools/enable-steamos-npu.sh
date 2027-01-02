#!/usr/bin/env bash
# Enable AMD XDNA 2 NPU (amdxdna) on official SteamOS 3.8 / 3.9+ (ROG Xbox Ally X / Z2E).
#
# Official SteamOS 3.8+ already ships amdxdna.ko and /usr/lib/firmware/amdnpu/17f0_11,
# but Valve's jupiter-hw-support package hardcodes `amd_iommu=off` in /etc/default/grub-steamos.
# AMD XDNA 2 requires IOMMUv2 SVA/PASID, so amdxdna refuses to probe unless `amd_iommu=off`
# is removed (replacing it with `iommu=pt` keeps zero GPU/NVMe DMA translation overhead).
#
# If steamos-readonly is enabled while regenerating GRUB, the script temporarily unlocks it
# and guarantees re-enabling it on exit via an EXIT trap.
#
# Usage:
#   sudo bash enable-steamos-npu.sh          # enable NPU + regenerate GRUB
#   sudo bash enable-steamos-npu.sh --force  # skip PCI 1022:17f0 hardware check
#   sudo bash enable-steamos-npu.sh --revert # restore original GRUB, modprobe, limits & drop-ins
set -Eeuo pipefail

ROOT="${ROOT:-}"
GRUB_STEAMOS="${ROOT}/etc/default/grub-steamos"
LIMITS_FILE="${ROOT}/etc/security/limits.d/90-ally-fg-memlock.conf"
SYSTEMD_USER_SVC_DROPIN="${ROOT}/etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf"
SYSTEMD_USER_CONF_DROPIN="${ROOT}/etc/systemd/user.conf.d/90-ally-fg-memlock.conf"
# Must be numbered < 73 so it runs BEFORE systemd's /usr/lib/udev/rules.d/73-seat-late.rules (TAG+="uaccess")
UDEV_ACCEL_RULE="${ROOT}/etc/udev/rules.d/70-ally-fg-accel.rules"
LEGACY_UDEV_ACCEL_RULE="${ROOT}/etc/udev/rules.d/90-ally-fg-accel.rules"

MODE="apply"
FORCE=0
REENABLE_READONLY=0

usage() {
    cat <<'EOF'
Usage: sudo bash enable-steamos-npu.sh [--force | --revert | --help]
  (default)  Enable AMD XDNA 2 NPU on SteamOS 3.8+/3.9+ and regenerate GRUB
  --force    Skip AMD XDNA 2 PCI (1022:17f0) check
  --revert   Restore all backed-up GRUB/modprobe files and remove memlock/udev drop-ins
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

restore_steamos_readonly() {
    if [[ "${REENABLE_READONLY}" -eq 1 ]]; then
        REENABLE_READONLY=0
        echo "==> Re-enabling steamos-readonly..."
        steamos-readonly enable >/dev/null 2>&1 || echo "Warning: failed to re-enable steamos-readonly — run 'sudo steamos-readonly enable'." >&2
    fi
}
trap restore_steamos_readonly EXIT

is_grub_pointer_stub() {
    local f="$1"
    [[ -f "$f" ]] || return 1
    local sz
    sz="$(wc -c < "$f" 2>/dev/null || echo 0)"
    if [[ "${sz}" -lt 512 ]] && grep -Eq '(^|[[:space:]])configfile([[:space:]]|$)' "$f" 2>/dev/null; then
        return 0
    fi
    return 1
}

regen_grub() {
    if command -v steamos-readonly >/dev/null 2>&1; then
        local ro_status
        ro_status="$(steamos-readonly status 2>/dev/null || true)"
        if [[ "${ro_status,,}" == *enabled* ]]; then
            echo "==> Temporarily disabling steamos-readonly for GRUB update..."
            steamos-readonly disable
            REENABLE_READONLY=1
        fi
    fi
    if [[ -z "${ROOT}" ]] && command -v update-grub >/dev/null 2>&1; then
        echo "==> Running update-grub..."
        update-grub
    elif command -v grub-mkconfig >/dev/null 2>&1; then
        local out="${ROOT}/boot/grub/grub.cfg"
        # NEVER overwrite Valve's small EFI configfile pointer stub!
        if [[ -f "${ROOT}/efi/EFI/steamos/grub.cfg" ]] && ! is_grub_pointer_stub "${ROOT}/efi/EFI/steamos/grub.cfg"; then
            out="${ROOT}/efi/EFI/steamos/grub.cfg"
        elif [[ -f "${ROOT}/boot/efi/EFI/steamos/grub.cfg" ]] && ! is_grub_pointer_stub "${ROOT}/boot/efi/EFI/steamos/grub.cfg"; then
            out="${ROOT}/boot/efi/EFI/steamos/grub.cfg"
        fi
        mkdir -p "$(dirname "${out}")"
        echo "==> Running grub-mkconfig -o ${out}..."
        grub-mkconfig -o "${out}"
    else
        echo "Warning: neither update-grub nor grub-mkconfig found — regenerate GRUB manually." >&2
    fi
    restore_steamos_readonly
}

if [[ "${MODE}" == "revert" ]]; then
    echo "==> Reverting XDNA Omni SteamOS NPU changes..."
    restored_grub=0
    REVERTED_BACKUPS=()
    shopt -s nullglob
    for bak in "${GRUB_STEAMOS}.bak.ally-fg" "${ROOT}/etc/default/grub.bak.ally-fg" "${ROOT}/etc/default/grub.d/"*.cfg.bak.ally-fg; do
        [[ -f "${bak}" ]] || continue
        orig="${bak%.bak.ally-fg}"
        cp -a "${bak}" "${orig}"
        REVERTED_BACKUPS+=("${bak}")
        echo "  Restored ${orig} from backup."
        restored_grub=1
    done
    for bak in "${ROOT}/etc/modprobe.d/"*.conf.bak.ally-fg; do
        [[ -f "${bak}" ]] || continue
        orig="${bak%.bak.ally-fg}"
        cp -a "${bak}" "${orig}"
        REVERTED_BACKUPS+=("${bak}")
        echo "  Restored ${orig} from backup."
    done
    shopt -u nullglob
    if [[ "${restored_grub}" -eq 1 ]]; then
        regen_grub
    else
        echo "  No GRUB backups found (leaving GRUB untouched)."
    fi
    # Remove limits, systemd drop-ins, udev rule (plus legacy 90- rule), and backups ONLY after regen_grub succeeds
    for gen_f in "${LIMITS_FILE}" "${SYSTEMD_USER_SVC_DROPIN}" "${SYSTEMD_USER_CONF_DROPIN}" "${UDEV_ACCEL_RULE}" "${LEGACY_UDEV_ACCEL_RULE}"; do
        if [[ -f "${gen_f}" ]]; then
            rm -f "${gen_f}"
            echo "  Removed ${gen_f}."
        fi
    done
    for bak in "${REVERTED_BACKUPS[@]}"; do
        rm -f "${bak}"
    done
    echo "Done. Reboot to restore default SteamOS boot flags."
    exit 0
fi

# 1. Verify XDNA 2 PCI device (1022:17f0)
found_xdna2=0
for d in "${ROOT}"/sys/bus/pci/devices/*; do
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
if [[ -d "${ROOT}/sys/module/amdxdna" ]] \
    || compgen -G "${ROOT}/lib/modules/${krel}/kernel/drivers/accel/amdxdna/amdxdna.ko*" >/dev/null 2>&1 \
    || grep -q "amdxdna" "${ROOT}/lib/modules/${krel}/modules.dep" 2>/dev/null \
    || grep -q "amdxdna" "${ROOT}/lib/modules/${krel}/modules.builtin" 2>/dev/null; then
    has_mod=1
fi
if [[ "${has_mod}" -eq 0 ]]; then
    echo "Error: Running kernel (${krel}) does not include the amdxdna driver (requires Linux >= 6.14)." >&2
    echo "  If you are on SteamOS 3.7, update to SteamOS 3.8 / 3.9 Stable first" >&2
    echo "  (Settings -> System -> Update), reboot, and re-run this script." >&2
    exit 1
fi

# 3. Check amdnpu firmware (covers Z2E 17f0_11, Strix Point 17f0_10, Krackan 17f0_12, Strix Halo 17f0_20)
if ! compgen -G "${ROOT}/usr/lib/firmware/amdnpu/17f0_*/npu*.sbin*" >/dev/null 2>&1 \
    && ! compgen -G "${ROOT}/lib/firmware/amdnpu/17f0_*/npu*.sbin*" >/dev/null 2>&1; then
    echo "Warning: /usr/lib/firmware/amdnpu/17f0_* firmware not found — update linux-firmware." >&2
fi

# Warn if read-only vendor modprobe dirs blacklist amdxdna (deduplicated via realpath for merged-/usr)
declare -A SEEN_VENDOR_MODPROBE=()
shopt -s nullglob
for vf in "${ROOT}/usr/lib/modprobe.d/"*.conf "${ROOT}/lib/modprobe.d/"*.conf; do
    rpath="$(realpath "$vf" 2>/dev/null || echo "$vf")"
    [[ -n "${SEEN_VENDOR_MODPROBE[$rpath]:-}" ]] && continue
    SEEN_VENDOR_MODPROBE[$rpath]=1
    if grep -Eq '^[[:space:]]*(blacklist[[:space:]]+amdxdna([[:space:]]|$)|install[[:space:]]+amdxdna[[:space:]].*(false|true))' "$vf"; then
        echo "Warning: system file ${vf} blacklists amdxdna; an /etc/modprobe.d override may be required." >&2
    fi
done
shopt -u nullglob

# Track modified/created files so an unexpected failure (e.g. broken grub-mkconfig) rolls back cleanly
MODIFIED_FILES=()
NEW_BACKUPS=()
CREATED_FILES=()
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
    for cf in "${CREATED_FILES[@]}"; do
        rm -f "$cf" || true
    done
    restore_steamos_readonly
    exit "${rc}"
}
trap rollback_on_err ERR

# 4. Unblacklist amdxdna if a SteamOS tweak guide blacklisted it in /etc/modprobe.d
shopt -s nullglob
for f in "${ROOT}/etc/modprobe.d/"*.conf; do
    if grep -Eq '^[[:space:]]*(blacklist[[:space:]]+amdxdna([[:space:]]|$)|install[[:space:]]+amdxdna[[:space:]].*(false|true))' "$f"; then
        echo "==> Removing amdxdna blacklist in $f (backup: ${f}.bak.ally-fg)..."
        if [[ ! -f "${f}.bak.ally-fg" ]]; then
            cp -a "$f" "${f}.bak.ally-fg"
            NEW_BACKUPS+=("${f}.bak.ally-fg")
        fi
        MODIFIED_FILES+=("$f")
        sed -i -E 's@^([[:space:]]*(blacklist[[:space:]]+amdxdna([[:space:]]|$).*|install[[:space:]]+amdxdna[[:space:]].*(false|true).*))$@# disabled by xdna-omni: \1@' "$f"
    fi
done

# 5. Swap amd_iommu=off / iommu=off -> iommu=pt in GRUB defaults (skipping comments, looping for adjacent/comma tokens)
changed_grub=0
for gf in "${GRUB_STEAMOS}" "${ROOT}/etc/default/grub" "${ROOT}/etc/default/grub.d/"*.cfg; do
    [[ -f "$gf" ]] || continue
    if grep -Eq '^[^#]*(^|[[:space:]"'\''=])(amd_iommu=([^[:space:]"'\'']*,)?off([,[:space:]"'\'']|$)|iommu=off([[:space:]"'\'']|$))' "$gf"; then
        echo "==> Updating ${gf}: replacing amd_iommu=off / iommu=off with iommu=pt..."
        # Create backup if missing, OR refresh backup if a SteamOS A/B update restored a clean file (no iommu=pt yet)
        if [[ ! -f "${gf}.bak.ally-fg" ]]; then
            cp -a "$gf" "${gf}.bak.ally-fg"
            NEW_BACKUPS+=("${gf}.bak.ally-fg")
        elif ! grep -Eq '^[^#]*(^|[[:space:]"'\''=])iommu=pt([[:space:]"'\'']|$)' "$gf"; then
            cp -a "$gf" "${gf}.bak.ally-fg"
        fi
        MODIFIED_FILES+=("$gf")
        sed -i -E \
            -e '/^[[:space:]]*#/b' \
            -e ':loop' \
            -e 's/(^|[[:space:]"'\''=])amd_iommu=off([[:space:]"'\'']|$)/\1iommu=pt\2/g' \
            -e 's/(^|[[:space:]"'\''=])iommu=off([[:space:]"'\'']|$)/\1iommu=pt\2/g' \
            -e 's/(^|[[:space:]"'\''=])amd_iommu=off,([^[:space:]"'\'']+)/\1amd_iommu=\2 iommu=pt/g' \
            -e 's/(^|[[:space:]"'\''=])amd_iommu=([^[:space:]"'\'']+),off([[:space:]"'\'']|$)/\1amd_iommu=\2 iommu=pt\3/g' \
            -e 's/(^|[[:space:]"'\''=])amd_iommu=([^[:space:]"'\'']+),off,([^[:space:]"'\'']+)/\1amd_iommu=\2,\3 iommu=pt/g' \
            -e 't loop' \
            "$gf"
        changed_grub=1
    fi
done
shopt -u nullglob

if [[ "${changed_grub}" -eq 0 ]]; then
    echo "==> No amd_iommu=off / iommu=off found in GRUB defaults."
fi

# 6. Raise RLIMIT_MEMLOCK in BOTH PAM limits.d AND systemd user@.service / user.conf.d + udev accel access
write_dropin() {
    local dst="$1"
    local content="$2"
    mkdir -p "$(dirname "${dst}")"
    if [[ ! -f "${dst}" ]]; then
        CREATED_FILES+=("${dst}")
    fi
    printf '%s' "${content}" > "${dst}"
}

echo "==> Writing memlock limits & systemd user drop-ins..."
write_dropin "${LIMITS_FILE}" "# Allow AMD XDNA 2 NPU driver (amdxdna) to lock DMA buffers for XDNA Omni
* soft memlock unlimited
* hard memlock unlimited
"
write_dropin "${SYSTEMD_USER_SVC_DROPIN}" "# Ensure systemd --user services (ally-fg-npud) inherit unlimited RLIMIT_MEMLOCK
[Service]
LimitMEMLOCK=infinity
"
write_dropin "${SYSTEMD_USER_CONF_DROPIN}" "# Ensure user-session services inherit unlimited RLIMIT_MEMLOCK
[Manager]
DefaultLimitMEMLOCK=infinity
"
write_dropin "${UDEV_ACCEL_RULE}" "# Grant render group and active session user (uaccess) rw access to /dev/accel/accel*
SUBSYSTEM==\"accel\", GROUP=\"render\", MODE=\"0660\", TAG+=\"uaccess\"
"

# 7. Regenerate GRUB config if defaults changed OR if generated grub.cfg still carries amd_iommu=off
need_regen="${changed_grub}"
if [[ "${need_regen}" -eq 0 ]]; then
    for cfg in "${ROOT}/boot/grub/grub.cfg" "${ROOT}/efi/EFI/steamos/grub.cfg" "${ROOT}/boot/efi/EFI/steamos/grub.cfg"; do
        [[ -f "$cfg" ]] || continue
        if grep -Eq '^[^#]*(^|[[:space:]"'\''=])(amd_iommu=([^[:space:]"'\'']*,)?off([,[:space:]"'\'']|$)|iommu=off([[:space:]"'\'']|$))' "$cfg"; then
            echo "==> Generated ${cfg} still contains amd_iommu=off / iommu=off; regenerating GRUB..."
            need_regen=1
            break
        fi
    done
fi

if [[ "${need_regen}" -eq 1 ]]; then
    regen_grub
fi

for cfg in "${ROOT}/boot/grub/grub.cfg" "${ROOT}/efi/EFI/steamos/grub.cfg" "${ROOT}/boot/efi/EFI/steamos/grub.cfg"; do
    [[ -f "$cfg" ]] || continue
    if is_grub_pointer_stub "$cfg"; then
        continue
    fi
    if grep -Eq '^[^#]*(^|[[:space:]"'\''=])(amd_iommu=([^[:space:]"'\'']*,)?off([,[:space:]"'\'']|$)|iommu=off([[:space:]"'\'']|$))' "$cfg"; then
        echo "Warning: amd_iommu=off or iommu=off still appears in ${cfg} — check /etc/default/grub*." >&2
    else
        echo "  Verified: amd_iommu=off / iommu=off removed from ${cfg}."
    fi
done

trap - ERR
# Clean up legacy 90-ally-fg-accel.rules from older versions of this script if present
if [[ -f "${LEGACY_UDEV_ACCEL_RULE}" ]]; then
    rm -f "${LEGACY_UDEV_ACCEL_RULE}"
fi

echo ""
echo "All set! Reboot your handheld now."
echo "After reboot, verify with: ls -la /dev/accel/accel0"
echo "(To undo anytime: curl -fsSL https://raw.githubusercontent.com/kdryja/xdna-omni/main/tools/enable-steamos-npu.sh | sudo bash -s -- --revert)"
