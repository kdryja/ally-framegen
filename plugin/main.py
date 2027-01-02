"""XDNA Omni Decky Plugin backend.

Zero launch options required:
- Installs user-local Vulkan implicit layer (~/.local/share/vulkan/implicit_layer.d/
  VkLayer_ALLYFG_frame_generation.json + ~/.local/lib/libally_fg_vk.so)
- libally_fg_vk.so automatically arms for Steam games (via SteamAppId/SteamGameId) while
  staying completely transparent for Gamescope, Steam UI, desktop apps, and LSFG-VK games
- Writes per-game [app:<appid>] and [global] config to ~/.config/ally-fg/config.ini,
  reloaded live mid-game with no restart
- Manages host AMD XDNA 2 NPU daemon (ally-fg-npud) with 30s idle unload to D3hot
"""
import asyncio
import filecmp
import glob
import grp
import json
import math
import os
import pwd
import resource
import shutil
import signal
import stat
import struct
import subprocess
import tempfile
import threading
import time
import zipfile

import decky

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
BIN_DIR = os.path.join(PLUGIN_DIR, "bin")

USER_HOME = getattr(decky, "DECKY_USER_HOME", os.path.expanduser("~"))
SETTINGS_DIR = getattr(
    decky,
    "DECKY_PLUGIN_SETTINGS_DIR",
    os.path.join(USER_HOME, "homebrew", "settings", "ally-framegen"),
)
SETTINGS_PATH = os.path.join(SETTINGS_DIR, "settings.json")

SHARE_DIR = os.path.join(USER_HOME, ".local", "share", "ally-fg")
RUNTIME_LIB_DIR = os.path.join(SHARE_DIR, "runtime", "lib")
MODELS_DIR = os.path.join(SHARE_DIR, "models")
DAEMON_BIN = os.path.join(SHARE_DIR, "bin", "ally-fg-npud")

LOCAL_LIB_DIR = os.path.join(USER_HOME, ".local", "lib")
LAYER_SO_DST = os.path.join(LOCAL_LIB_DIR, "libally_fg_vk.so")
LAYER_JSON_DIR = os.path.join(USER_HOME, ".local", "share", "vulkan", "implicit_layer.d")
LAYER_JSON_DST = os.path.join(LAYER_JSON_DIR, "VkLayer_ALLYFG_frame_generation.json")

CONFIG_DIR = os.path.join(USER_HOME, ".config", "ally-fg")
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.ini")

# Socket + stats live in ~/.local/share/ally-fg so Steam pressure-vessel containers can connect
SOCK_PATH = os.path.join(SHARE_DIR, "ally-fg.sock")
STATS_PATH = os.path.join(SHARE_DIR, "stats.json")
LAYER_STATS_PATH = os.path.join(SHARE_DIR, "layer_stats.json")
DAEMON_LOG = os.path.join(SHARE_DIR, "ally-fg-npud.log")
SYSTEMD_USER_DIR = os.path.join(USER_HOME, ".config", "systemd", "user")
SERVICE_NAME = "ally-fg-npud.service"
SERVICE_PATH = os.path.join(SYSTEMD_USER_DIR, SERVICE_NAME)

XRT_URL = "https://download.amd.com/opendownload/RyzenAI/1.9.0/RAI_1.9_Linux_NPU_XRT.zip"
RAI_DEB_URL = "https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen-ai-runtime_1.9.0-1_amd64.deb"

XDNA_MODEL_FILE = "xdna_vfi_v1_int8.onnx"
SR_MODEL_FILES = ("xdna_tsr_15x_640x360_int8.onnx", "xdna_tsr_15x_640x384_int8.onnx", "xdna_tsr_15x_int8.onnx")
OMNI_MODEL_FILE = "xdna_omni_v1_640x360_int8.onnx"
OMNI_2X_MODEL_FILE = "xdna_omni_2x_480x272_int8.onnx"
OMNI_1440P_MODEL_FILE = "xdna_omni_1440p_640x360_int8.onnx"
REQUIRED_LIBS = (
    "libonnxruntime.so.1.30.0",
    "libonnxruntime_providers_shared.so",
    "libonnxruntime_vitisai_ep.so",
    "libdyn_dispatch_core.so",
    "libxrt_core.so.2.26.89",
    "libxrt_coreutil.so.2.26.89",
    "libxrt_driver_xdna.so.2.26.260102.59.release",
)
REQUIRED_SYMLINKS = (
    "libonnxruntime.so.1",
    "libxrt_core.so.2",
    "libxrt_coreutil.so.2",
    "libxrt_driver_xdna.so.2",
)

DEFAULT_GLOBAL = {
    "enabled": False,
    "multiplier": 2,
    "async_npu": True,
    "hud_lock": True,
    "present_mode": "fifo",
    "model": "xdna_vfi",
    "edge_bilateral": True,
    "upscale_enabled": False,
    "upscale_npu": True,
    "upscale_target": "auto",
    "upscale_sharpness": 0.35,
    "split_screen": False,
}

DEFAULT_SETTINGS = {
    "autostart": True,
    "idle_unload_sec": 30,
}


def _target_uid():
    uid = os.getuid()
    if uid == 0:
        try:
            return os.stat(USER_HOME).st_uid
        except OSError:
            pass
    return uid


def _runtime_dir():
    uid = _target_uid()
    env_dir = os.environ.get("XDG_RUNTIME_DIR")
    if env_dir and os.path.isdir(env_dir):
        try:
            if os.stat(env_dir).st_uid == uid:
                return env_dir
        except OSError:
            pass
    cand = f"/run/user/{uid}"
    if os.path.isdir(cand):
        return cand
    return "/tmp"


def _clean_env():
    env = dict(os.environ)
    for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"):
        env.pop(k, None)
    run_dir = _runtime_dir()
    env["HOME"] = USER_HOME
    env["XDG_RUNTIME_DIR"] = run_dir
    bus = os.path.join(run_dir, "bus")
    if os.path.exists(bus):
        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


def _load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            merged = dict(default)
            merged.update(data)
            return merged
    except Exception:
        pass
    return dict(default)


def _save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _parse_val(k, v):
    kl = k.lower()
    vl = str(v).strip().lower()
    if kl in ("enabled", "default_enabled"):
        return "enabled", vl in ("1", "true", "yes", "on")
    if kl in ("multiplier", "mult"):
        try:
            mv = int(v)
        except (TypeError, ValueError):
            return None, None
        return "multiplier", max(2, min(4, mv))
    if kl in ("async_npu", "async"):
        return "async_npu", vl in ("1", "true", "yes", "on")
    if kl == "hud_lock":
        return "hud_lock", vl in ("1", "true", "yes", "on")
    if kl == "present_mode":
        return "present_mode", "game" if vl in ("game", "default", "passthrough") else "fifo"
    if kl == "model":
        return "model", "xdna_vfi"
    if kl in ("edge_bilateral", "bilateral"):
        return "edge_bilateral", vl in ("1", "true", "yes", "on")
    if kl in ("upscale_enabled", "upscale", "sr_enabled"):
        return "upscale_enabled", vl in ("1", "true", "yes", "on")
    if kl in ("upscale_npu", "sr_npu"):
        return "upscale_npu", vl in ("1", "true", "yes", "on")
    if kl in ("upscale_target", "sr_target"):
        if vl in ("1440", "1440p", "qhd"):
            return "upscale_target", "1440p"
        if vl in ("1080", "1080p", "fhd"):
            return "upscale_target", "1080p"
        return "upscale_target", "auto"
    if kl in ("upscale_sharpness", "sr_sharpness"):
        try:
            sv = float(v)
        except (TypeError, ValueError):
            sv = 0.35
        if not math.isfinite(sv):
            sv = 0.35
        if sv > 1.0:
            sv *= 0.01
        return "upscale_sharpness", round(max(0.0, min(1.0, sv)), 3)
    if kl in ("split_screen", "split"):
        # Retired from QAM UI; coerce legacy config.ini values off so upgraded users aren't stuck
        return "split_screen", False
    return None, None


def _read_all_configs():
    """Returns (global_cfg, apps_dict) where apps_dict maps game_id -> partial/full cfg dict."""
    gcfg = dict(DEFAULT_GLOBAL)
    apps = {}
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            sec = "global"
            for raw in f:
                line = raw.split("#", 1)[0].split(";", 1)[0].strip()
                if not line:
                    continue
                if line.startswith("[") and line.endswith("]"):
                    sec = line[1:-1].strip()
                    continue
                if "=" not in line:
                    continue
                k, v = [x.strip() for x in line.split("=", 1)]
                nk, nv = _parse_val(k, v)
                if nk is None:
                    continue
                if sec.lower() == "global":
                    gcfg[nk] = nv
                else:
                    gid = sec[4:] if sec.lower().startswith("app:") else sec
                    apps.setdefault(gid, {})[nk] = nv
    except Exception:
        pass
    return gcfg, apps


def _write_all_configs(gcfg, apps):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    tmp = CONFIG_PATH + ".tmp"
    lines = [
        "[global]",
        f"enabled = {1 if gcfg['enabled'] else 0}",
        f"multiplier = {int(gcfg['multiplier'])}",
        f"async_npu = {1 if gcfg['async_npu'] else 0}",
        f"hud_lock = {1 if gcfg['hud_lock'] else 0}",
        f"present_mode = {gcfg['present_mode']}",
        f"model = {gcfg.get('model', 'xdna_vfi')}",
        f"edge_bilateral = {1 if gcfg.get('edge_bilateral', True) else 0}",
        f"upscale_enabled = {1 if gcfg.get('upscale_enabled', False) else 0}",
        f"upscale_npu = {1 if gcfg.get('upscale_npu', True) else 0}",
        f"upscale_target = {gcfg.get('upscale_target', 'auto')}",
        f"upscale_sharpness = {float(gcfg.get('upscale_sharpness', 0.35)):.3f}",
        f"split_screen = {1 if gcfg.get('split_screen', False) else 0}",
        "",
    ]
    for gid in sorted(apps.keys()):
        acfg = apps[gid]
        if not acfg:
            continue
        lines.append(f"[app:{gid}]")
        for key in (
            "enabled", "multiplier", "async_npu", "hud_lock", "present_mode", "model", "edge_bilateral",
            "upscale_enabled", "upscale_npu", "upscale_target", "upscale_sharpness",
        ):
            if key not in acfg:
                continue
            val = acfg[key]
            if isinstance(val, bool):
                lines.append(f"{key} = {1 if val else 0}")
            elif isinstance(val, float):
                lines.append(f"{key} = {val:.3f}")
            else:
                lines.append(f"{key} = {val}")
        lines.append("")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    os.replace(tmp, CONFIG_PATH)


def _apply_patch(target, patch):
    if not isinstance(patch, dict):
        return
    if "enabled" in patch:
        target["enabled"] = bool(patch["enabled"])
    if "multiplier" in patch:
        try:
            target["multiplier"] = max(2, min(4, int(patch["multiplier"])))
        except (TypeError, ValueError):
            pass
    if "async_npu" in patch:
        target["async_npu"] = bool(patch["async_npu"])
    if "hud_lock" in patch:
        target["hud_lock"] = bool(patch["hud_lock"])
    if "present_mode" in patch:
        target["present_mode"] = "game" if patch["present_mode"] == "game" else "fifo"
    if "model" in patch:
        target["model"] = "xdna_vfi"
    if "edge_bilateral" in patch:
        target["edge_bilateral"] = bool(patch["edge_bilateral"])
    if "upscale_enabled" in patch:
        target["upscale_enabled"] = bool(patch["upscale_enabled"])
    if "upscale_npu" in patch:
        target["upscale_npu"] = bool(patch["upscale_npu"])
    if "upscale_target" in patch:
        tv = str(patch["upscale_target"]).strip().lower()
        target["upscale_target"] = "1440p" if tv in ("1440", "1440p", "qhd") else ("1080p" if tv in ("1080", "1080p", "fhd") else "auto")
    if "upscale_sharpness" in patch:
        try:
            sv = float(patch["upscale_sharpness"])
        except (TypeError, ValueError):
            sv = 0.35
        if not math.isfinite(sv):
            sv = 0.35
        if sv > 1.0:
            sv *= 0.01
        target["upscale_sharpness"] = round(max(0.0, min(1.0, sv)), 3)
    if "split_screen" in patch:
        target["split_screen"] = False


def _sync_file_if_changed(src, dst, mode):
    """Copy src -> dst atomically if dst is missing or differs byte-for-byte.

    Returns (present, changed) where present is True if src exists and changed is True if dst was updated.
    """
    if not os.path.isfile(src):
        return False, False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    need = True
    if os.path.isfile(dst):
        try:
            if filecmp.cmp(src, dst, shallow=False):
                need = False
        except OSError:
            pass
    if need:
        tmp = dst + ".tmp"
        shutil.copy2(src, tmp)
        os.chmod(tmp, mode)
        os.replace(tmp, dst)
    return True, need


def _copy_if_newer(src, dst, mode):
    present, _ = _sync_file_if_changed(src, dst, mode)
    return present


def _fnv1a_64_file(path):
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            for b in chunk:
                h ^= b
                h = (h * 1099511628211) & mask
    return f"{h:016x}"


def _safe_extract_zip(zip_path, dst_dir, cancel_event=None):
    """Pure-Python ZIP extractor with Zip Slip path traversal protection (no `unzip` CLI dependency)."""
    os.makedirs(dst_dir, exist_ok=True)
    dst_real = os.path.realpath(dst_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Installation cancelled")
            name = info.filename
            if not name or name.startswith("/") or name.startswith("\\"):
                raise RuntimeError(f"Unsafe absolute path in ZIP: {name}")
            target = os.path.realpath(os.path.join(dst_real, name))
            if target != dst_real and not target.startswith(dst_real + os.sep):
                raise RuntimeError(f"Unsafe path traversal in ZIP: {name}")
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            if target == dst_real:
                raise RuntimeError(f"Unsafe root file entry in ZIP: {name}")
            # Skip symlinks inside downloaded archives for safety
            if stat.S_ISLNK((info.external_attr >> 16) & 0o170000):
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info, "r") as src_f, open(target, "wb") as out_f:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Installation cancelled")
                    chunk = src_f.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)


def _rotate_log_if_large(log_path, max_bytes=2 * 1024 * 1024, keep_bytes=256 * 1024):
    """Trim daemon log in place when > 2 MB while preserving the most recent 256 KB."""
    try:
        st = os.stat(log_path)
        if st.st_size <= max_bytes:
            return
        with open(log_path, "rb") as f:
            f.seek(max(0, st.st_size - keep_bytes))
            tail = f.read()
        nl = tail.find(b"\n")
        if nl >= 0 and nl + 1 < len(tail):
            tail = tail[nl + 1:]
        tmp = log_path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(tail)
        os.replace(tmp, log_path)
    except OSError:
        pass


def _daemon_exe_stale(pid, expected_bin=None, proc_root="/proc"):
    """Return True if running daemon PID points to a deleted or different binary than DAEMON_BIN."""
    if expected_bin is None:
        expected_bin = DAEMON_BIN
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 1 or not os.path.isfile(expected_bin):
        return False
    exe_link = os.path.join(proc_root, str(pid_int), "exe")
    try:
        target = os.readlink(exe_link)
        if target.endswith(" (deleted)"):
            return True
        st_run = os.stat(exe_link)
        st_bin = os.stat(expected_bin)
        return (st_run.st_dev, st_run.st_ino) != (st_bin.st_dev, st_bin.st_ino)
    except OSError:
        return False


def _systemd_quote(arg):
    escaped = str(arg).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _clean_game_id(game_id):
    if not game_id or game_id in ("default", "global", "0"):
        return None
    return str(game_id).strip()


def _find_system_lib(names, search_dirs=("/usr/lib64", "/usr/lib", "/usr/lib/x86_64-linux-gnu", "/lib64", "/lib")):
    """Locate a shared library across Arch/CachyOS, Fedora/Bazzite, SteamOS, and Debian/Ubuntu."""
    for d in search_dirs:
        for name in names:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None


def _find_deb_data_tar_span(deb_path):
    """Locate (member_name, byte_offset, byte_size) of data.tar.* inside a Debian .deb (ar) archive."""
    with open(deb_path, "rb") as f:
        magic = f.read(8)
        if magic != b"!<arch>\n":
            raise RuntimeError(f"Invalid .deb archive header in {os.path.basename(deb_path)}")
        while True:
            hdr = f.read(60)
            if not hdr:
                break
            if len(hdr) < 60 or hdr[58:60] != b"`\n":
                raise RuntimeError(f"Corrupt ar member header in {os.path.basename(deb_path)}")
            raw_name = hdr[:16].decode("ascii", "replace").strip().rstrip("/")
            size = int(hdr[48:58].decode("ascii", "replace").strip())
            data_off = f.tell()
            if raw_name.startswith("data.tar"):
                return raw_name, data_off, size
            f.seek(size + (size & 1), os.SEEK_CUR)
    raise RuntimeError(f"No data.tar.* member found in {os.path.basename(deb_path)}")


def _tar_comp_flags(member_name):
    if member_name.endswith(".xz"):
        return ("-J",)
    if member_name.endswith(".zst"):
        return ("--zstd",)
    if member_name.endswith(".gz"):
        return ("-z",)
    if member_name.endswith(".bz2"):
        return ("-j",)
    return ()


def _extract_deb_data_tar(deb_path, dst_dir, cancel_event=None):
    """Pure-Python Debian .deb (ar) extractor — avoids depending on `ar` (binutils) on Bazzite/SteamOS."""
    raw_name, data_off, size = _find_deb_data_tar_span(deb_path)
    out_path = os.path.join(dst_dir, raw_name)
    remaining = size
    with open(deb_path, "rb") as f:
        f.seek(data_off)
        with open(out_path, "wb") as out_f:
            while remaining > 0:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Installation cancelled")
                chunk = f.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise RuntimeError(f"Truncated {raw_name} in {os.path.basename(deb_path)}")
                out_f.write(chunk)
                remaining -= len(chunk)
    return out_path


def _parse_posix_acl_rw(xattr_bytes, uid, user_gids, st_gid):
    """Evaluate Linux system.posix_acl_access xattr for read+write (0x06) access."""
    if not xattr_bytes or len(xattr_bytes) < 4:
        return None
    ver = struct.unpack_from("<I", xattr_bytes, 0)[0]
    if ver != 2:
        return None
    entries = []
    off = 4
    while off + 8 <= len(xattr_bytes):
        tag, perm, eid = struct.unpack_from("<HHI", xattr_bytes, off)
        entries.append((tag, perm, eid))
        off += 8
    if not entries:
        return None
    mask = 0o7
    for tag, perm, _ in entries:
        if tag == 0x10:  # ACL_MASK
            mask = perm
            break
    # Named user entry (systemd-logind uaccess sets ACL_USER for active session user)
    for tag, perm, eid in entries:
        if tag == 0x02 and eid == uid:  # ACL_USER
            return ((perm & mask) & 0x06) == 0x06
    # Owning group + named groups
    matched_group = False
    for tag, perm, eid in entries:
        if tag == 0x04 and st_gid in user_gids:  # ACL_GROUP_OBJ
            matched_group = True
            if ((perm & mask) & 0x06) == 0x06:
                return True
        elif tag == 0x08 and eid in user_gids:  # ACL_GROUP
            matched_group = True
            if ((perm & mask) & 0x06) == 0x06:
                return True
    if matched_group:
        return False
    for tag, perm, _ in entries:
        if tag == 0x20:  # ACL_OTHER
            return (perm & 0x06) == 0x06
    return False


def _user_can_rw_device(dev_path, uid=None):
    """Check whether the non-root user running the NPU daemon can open dev_path read/write.

    Supports standard UNIX permissions, supplementary groups, and Linux POSIX ACLs
    (systemd-logind uaccess on Bazzite / Fedora / CachyOS / SteamOS).
    Note: Decky Loader drops privileges via setgid+setuid WITHOUT initgroups(), so
    os.access() can falsely return False for users whose access comes from /etc/group
    (e.g., `render`). Therefore only fast-path True on os.access() and fall through
    to stat + /etc/group + POSIX ACL evaluation on False.
    """
    if uid is None and os.getuid() != 0 and os.access(dev_path, os.R_OK | os.W_OK):
        return True
    try:
        st = os.stat(dev_path)
    except OSError:
        return False
    if uid is None:
        uid = _target_uid()
    if uid == 0:
        return True
    mode = stat.S_IMODE(st.st_mode)
    if st.st_uid == uid:
        return (mode & 0o600) == 0o600

    user_gids = set()
    try:
        pw = pwd.getpwuid(uid)
        user_gids.add(pw.pw_gid)
        if hasattr(os, "getgrouplist"):
            try:
                user_gids.update(os.getgrouplist(pw.pw_name, pw.pw_gid))
            except OSError:
                pass
        for gr in grp.getgrall():
            if pw.pw_name in gr.gr_mem:
                user_gids.add(gr.gr_gid)
    except KeyError:
        pass

    # Check POSIX ACL xattr first if present (e.g. systemd uaccess on /dev/accel/accel0)
    if hasattr(os, "getxattr"):
        try:
            acl_bytes = os.getxattr(dev_path, "system.posix_acl_access")
            acl_res = _parse_posix_acl_rw(acl_bytes, uid, user_gids, st.st_gid)
            if acl_res is not None:
                return acl_res
        except OSError:
            pass

    if st.st_gid in user_gids:
        return (mode & 0o060) == 0o060
    return (mode & 0o006) == 0o006


def _find_amdxdna_blacklist(modprobe_dirs=("/etc/modprobe.d", "/usr/lib/modprobe.d", "/lib/modprobe.d")):
    """Detect common SteamOS/handheld tweaks that blacklist amdxdna (e.g. /etc/modprobe.d/amdxdna.conf)."""
    for mdir in modprobe_dirs:
        if not os.path.isdir(mdir):
            continue
        try:
            entries = sorted(os.listdir(mdir))
        except OSError:
            continue
        for fn in entries:
            if not fn.endswith(".conf"):
                continue
            path = os.path.join(mdir, fn)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    for raw in f:
                        line = raw.split("#", 1)[0].strip()
                        if not line:
                            continue
                        toks = line.split()
                        if len(toks) >= 2 and toks[0] == "blacklist" and toks[1] == "amdxdna":
                            return path
                        if len(toks) >= 3 and toks[0] == "install" and toks[1] == "amdxdna" and ("false" in toks[2] or "true" in toks[2]):
                            return path
            except OSError:
                continue
    return None


def _cmdline_disables_iommu(cmdline_path="/proc/cmdline"):
    """Return the offending boot token if the kernel cmdline disables AMD IOMMU (e.g. SteamOS default amd_iommu=off)."""
    try:
        with open(cmdline_path, "r", encoding="utf-8", errors="ignore") as f:
            toks = f.read().split()
    except OSError:
        return None
    for tok in toks:
        tl = tok.lower()
        if tl in ("amd_iommu=off", "iommu=off"):
            return tok
        if tl.startswith("amd_iommu=") and "off" in tl.split("=", 1)[1].split(","):
            return tok
    return None


def _cmdline_blacklists_amdxdna(cmdline_path="/proc/cmdline"):
    """Return offending boot token if kernel cmdline blacklists amdxdna."""
    try:
        with open(cmdline_path, "r", encoding="utf-8", errors="ignore") as f:
            toks = f.read().split()
    except OSError:
        return None
    for tok in toks:
        tl = tok.lower()
        if tl == "amdxdna.blacklist=1":
            return tok
        if tl.startswith(("modprobe.blacklist=", "module_blacklist=", "rd.driver.blacklist=")):
            mods = [m.strip() for m in tl.split("=", 1)[1].split(",")]
            if "amdxdna" in mods:
                return tok
    return None


def _has_amdxdna_module(modules_dir=None, sys_module_dir="/sys/module/amdxdna"):
    """Return True if amdxdna is loaded or available in the running kernel's module tree."""
    if sys_module_dir and os.path.isdir(sys_module_dir):
        return True
    if modules_dir is None:
        try:
            rel = os.uname().release
        except AttributeError:
            rel = ""
        modules_dir = os.path.join("/lib/modules", rel) if rel else "/lib/modules"
    if not os.path.isdir(modules_dir):
        return False
    for pat in (
        os.path.join(modules_dir, "kernel", "drivers", "accel", "amdxdna", "amdxdna.ko*"),
        os.path.join(modules_dir, "extra", "*amdxdna*.ko*"),
        os.path.join(modules_dir, "updates", "**", "amdxdna.ko*"),
    ):
        if glob.glob(pat, recursive="**" in pat):
            return True
    for meta in ("modules.builtin", "modules.dep"):
        mp = os.path.join(modules_dir, meta)
        try:
            with open(mp, "r", encoding="utf-8", errors="ignore") as f:
                if "amdxdna" in f.read():
                    return True
        except OSError:
            pass
    return False


def _has_amdnpu_firmware(fw_dir="/usr/lib/firmware/amdnpu", pci_rev=None):
    """Return True if XDNA 2 NPU firmware (matching pci_rev when known, else any 17f0_*) is installed."""
    dirs = [fw_dir]
    if fw_dir == "/usr/lib/firmware/amdnpu" and os.path.isdir("/lib/firmware/amdnpu"):
        if os.path.realpath("/lib/firmware/amdnpu") != os.path.realpath(fw_dir):
            dirs.append("/lib/firmware/amdnpu")
    sub_pat = f"17f0_{pci_rev}" if pci_rev else "17f0_*"
    for d in dirs:
        if not os.path.isdir(d):
            continue
        if any(os.path.isfile(p) for p in glob.glob(os.path.join(d, sub_pat, "npu*.sbin*"))):
            return True
    return False


def _accel_node_pci_ids(dev_path, sys_accel_dir="/sys/class/accel"):
    """Return (vendor, device) lowercase hex strings for /dev/accel/accelN, or (None, None) if unavailable."""
    name = os.path.basename(dev_path)
    dev_sys = os.path.join(sys_accel_dir, name, "device")
    try:
        with open(os.path.join(dev_sys, "vendor"), "r", encoding="utf-8") as vf:
            vendor = vf.read().strip().lower()
        with open(os.path.join(dev_sys, "device"), "r", encoding="utf-8") as df:
            device = df.read().strip().lower()
        return vendor, device
    except OSError:
        return None, None


def _detect_npu(
    accel_dir="/dev/accel",
    pci_dir="/sys/bus/pci/devices",
    modprobe_dirs=("/etc/modprobe.d", "/usr/lib/modprobe.d", "/lib/modprobe.d"),
    uid=None,
    cmdline_path="/proc/cmdline",
    modules_dir=None,
    sys_module_dir="/sys/module/amdxdna",
    fw_dir="/usr/lib/firmware/amdnpu",
    sys_accel_dir="/sys/class/accel",
):
    """Detect AMD XDNA 2 NPU device node + actionable diagnostics across CachyOS, Bazzite, and SteamOS."""
    found_xdna2 = False
    found_xdna1 = False
    xdna2_rev = None
    if os.path.isdir(pci_dir):
        try:
            for entry in os.listdir(pci_dir):
                vp = os.path.join(pci_dir, entry, "vendor")
                dp = os.path.join(pci_dir, entry, "device")
                try:
                    with open(vp, "r", encoding="utf-8") as vf:
                        vendor = vf.read().strip().lower()
                    with open(dp, "r", encoding="utf-8") as df:
                        device = df.read().strip().lower()
                except OSError:
                    continue
                if vendor == "0x1022":
                    if device == "0x17f0":
                        found_xdna2 = True
                        rp = os.path.join(pci_dir, entry, "revision")
                        try:
                            with open(rp, "r", encoding="utf-8") as rf:
                                rv = rf.read().strip().lower()
                            if rv.startswith("0x"):
                                rv = rv[2:]
                            if rv and len(rv) <= 4 and all(c in "0123456789abcdef" for c in rv):
                                xdna2_rev = rv.zfill(2)
                        except OSError:
                            pass
                    elif device == "0x1502":
                        found_xdna1 = True
        except OSError:
            pass

    # Match /dev/accel/accel* strictly against AMD XDNA 2 (1022:17f0) so Intel VPU or XDNA 1
    # never masquerades as a working XDNA 2 device.
    devs = sorted(glob.glob(os.path.join(accel_dir, "accel*")))
    xdna2_dev = None
    for dev in devs:
        v, d = _accel_node_pci_ids(dev, sys_accel_dir=sys_accel_dir)
        if v is not None:
            if v == "0x1022" and d == "0x17f0":
                xdna2_dev = dev
                found_xdna2 = True
                break
            if v == "0x1022" and d == "0x1502":
                found_xdna1 = True
        elif found_xdna2:
            # Synthetic test / minimal sysfs fallback: accept only when PCI confirmed XDNA 2
            xdna2_dev = dev
            break

    if xdna2_dev:
        if _user_can_rw_device(xdna2_dev, uid=uid):
            return {"has_dev": True, "dev": xdna2_dev, "status": "ok", "hint": ""}
        return {
            "has_dev": True,
            "dev": xdna2_dev,
            "status": "permission",
            "hint": f"{xdna2_dev} is not writable — add your user to the 'render' group (sudo usermod -aG render $USER) and reboot",
        }

    if found_xdna2:
        bl = _find_amdxdna_blacklist(modprobe_dirs)
        if bl:
            return {
                "has_dev": False,
                "dev": None,
                "status": "blacklisted",
                "hint": f"XDNA 2 NPU found, but amdxdna is blacklisted in {bl} — remove it & reboot",
            }
        cmd_bl = _cmdline_blacklists_amdxdna(cmdline_path)
        if cmd_bl:
            return {
                "has_dev": False,
                "dev": None,
                "status": "blacklisted",
                "hint": f"XDNA 2 NPU found, but kernel cmdline sets '{cmd_bl}' — remove it from GRUB & reboot",
            }
        if not _has_amdxdna_module(modules_dir=modules_dir, sys_module_dir=sys_module_dir):
            return {
                "has_dev": False,
                "dev": None,
                "status": "kernel_missing",
                "hint": "XDNA 2 NPU found, but this kernel lacks amdxdna — update to SteamOS 3.8+/3.9 or Linux kernel ≥6.14",
            }
        iommu_off = _cmdline_disables_iommu(cmdline_path)
        if iommu_off:
            return {
                "has_dev": False,
                "dev": None,
                "status": "iommu_disabled",
                "hint": f"XDNA 2 NPU found, but boot flag '{iommu_off}' disables it (SteamOS default) — run enable-steamos-npu.sh or swap to iommu=pt & reboot",
            }
        if not _has_amdnpu_firmware(fw_dir, pci_rev=xdna2_rev):
            fw_tag = f"17f0_{xdna2_rev}" if xdna2_rev else "17f0_11"
            return {
                "has_dev": False,
                "dev": None,
                "status": "firmware_missing",
                "hint": f"XDNA 2 NPU found, but /usr/lib/firmware/amdnpu/{fw_tag} firmware is missing — update linux-firmware & reboot",
            }
        return {
            "has_dev": False,
            "dev": None,
            "status": "driver_missing",
            "hint": "XDNA 2 NPU (1022:17f0) found, but amdxdna didn't bind — check 'dmesg | grep -iE amdxdna|iommu'",
        }
    if found_xdna1:
        return {
            "has_dev": False,
            "dev": None,
            "status": "unsupported_xdna1",
            "hint": "Detected XDNA 1 NPU (1022:1502); XDNA Omni requires XDNA 2 (Ryzen AI Z2 Extreme / Strix)",
        }
    return {
        "has_dev": False,
        "dev": None,
        "status": "not_found",
        "hint": "No AMD XDNA 2 NPU detected (requires Ryzen AI Z2 Extreme / Strix Point / Strix Halo APU)",
    }


def _parse_systemd_show_props(stdout):
    """Parse Key=Value lines from `systemctl show` (independent of D-Bus property emission order)."""
    props = {}
    for ln in (stdout or "").splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            props[k.strip()] = v.strip()
    return props


def _read_proc_memlock_bytes(pid, proc_root="/proc"):
    """Read soft RLIMIT_MEMLOCK in bytes from /proc/<pid>/limits. Returns None if unlimited or unreadable."""
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return None
    if pid_int <= 1:
        return None
    try:
        with open(os.path.join(proc_root, str(pid_int), "limits"), "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("Max locked memory"):
                    rest = line[len("Max locked memory"):].strip().split()
                    if not rest:
                        return None
                    if rest[0].lower() == "unlimited":
                        return None
                    return int(rest[0])
    except (OSError, ValueError):
        return None
    return None


def _pid_is_npud(pid, proc_root="/proc"):
    """Return True iff pid's /proc/<pid>/cmdline argv[0] basename is exactly 'ally-fg-npud'."""
    try:
        pid_int = int(pid)
        if pid_int <= 1:
            return False
        with open(os.path.join(proc_root, str(pid_int), "cmdline"), "rb") as cf:
            cmd = cf.read()
        if not cmd:
            return False
        argv0 = cmd.split(b"\0", 1)[0]
        return os.path.basename(argv0) == b"ally-fg-npud"
    except (OSError, TypeError, ValueError):
        return False


VAIP_CACHE_PREFIXES = ("xdna_vfi_", "xdna_tsr", "xdna_omni_")


class Plugin:
    def __init__(self):
        self._proc = None
        self._autostart_task = None
        self._install_task = None
        self._bench_task = None
        self._unloading = False
        self._last_start_error = ""
        self._last_start_error_ts = 0.0
        self._install_state = {"installing": False, "step": "", "error": ""}
        self._benching = False
        self._bench_result = None
        self._lock = asyncio.Lock()
        self._daemon_io_lock = threading.Lock()

    def _prune_stale_vaip_cache(self):
        """Remove stale VAIP cache directories for older model hashes. ONLY call while daemon is stopped."""
        cache_dir = os.path.join(SHARE_DIR, "cache")
        if not os.path.isdir(cache_dir):
            return
        active_hashes = set()
        for fn in (XDNA_MODEL_FILE, *SR_MODEL_FILES, OMNI_MODEL_FILE, OMNI_2X_MODEL_FILE, OMNI_1440P_MODEL_FILE):
            p = os.path.join(MODELS_DIR, fn)
            if os.path.isfile(p):
                try:
                    active_hashes.add(_fnv1a_64_file(p))
                except OSError:
                    pass
        if not active_hashes:
            return
        try:
            for entry in os.listdir(cache_dir):
                if not entry.startswith(VAIP_CACHE_PREFIXES):
                    continue
                if any(h in entry for h in active_hashes):
                    continue
                full = os.path.join(cache_dir, entry)
                try:
                    if os.path.isdir(full) and not os.path.islink(full):
                        shutil.rmtree(full, ignore_errors=True)
                    else:
                        os.unlink(full)
                except OSError:
                    pass
        except OSError:
            pass

    def _sync_bundled_assets(self):
        _, l_so_chg = _sync_file_if_changed(os.path.join(BIN_DIR, "libally_fg_vk.so"), LAYER_SO_DST, 0o755)
        _, l_js_chg = _sync_file_if_changed(os.path.join(BIN_DIR, "VkLayer_ALLYFG_frame_generation.json"), LAYER_JSON_DST, 0o644)
        _, daemon_chg = _sync_file_if_changed(os.path.join(BIN_DIR, "ally-fg-npud"), DAEMON_BIN, 0o755)
        models_chg = False
        for mfile in (XDNA_MODEL_FILE, *SR_MODEL_FILES, OMNI_MODEL_FILE, OMNI_2X_MODEL_FILE, OMNI_1440P_MODEL_FILE):
            bundled = os.path.join(PLUGIN_DIR, "models", mfile)
            if os.path.isfile(bundled):
                _, chg = _sync_file_if_changed(bundled, os.path.join(MODELS_DIR, mfile), 0o644)
                if chg:
                    models_chg = True

        if not os.path.isfile(CONFIG_PATH):
            _write_all_configs(DEFAULT_GLOBAL, {})
        self._ensure_ncurses_symlink()
        return {
            "daemon_changed": daemon_chg,
            "models_changed": models_chg,
            "layer_changed": l_so_chg or l_js_chg,
        }

    def _ensure_ncurses_symlink(self):
        """Ensure runtime/lib/libncurses.so.6 points to a valid host library (Arch /usr/lib vs Fedora/Bazzite /usr/lib64)."""
        if not os.path.isdir(RUNTIME_LIB_DIR):
            return
        lp = os.path.join(RUNTIME_LIB_DIR, "libncurses.so.6")
        if os.path.exists(lp):
            return
        sys_nc = _find_system_lib(("libncursesw.so.6", "libncurses.so.6"))
        if sys_nc:
            tmp_lp = lp + ".tmp"
            if os.path.lexists(tmp_lp):
                os.unlink(tmp_lp)
            os.symlink(sys_nc, tmp_lp)
            os.replace(tmp_lp, lp)

    def _has_runtime(self):
        return (
            all(os.path.isfile(os.path.join(RUNTIME_LIB_DIR, f)) for f in REQUIRED_LIBS)
            and all(os.path.exists(os.path.join(RUNTIME_LIB_DIR, f)) for f in REQUIRED_SYMLINKS)
        )

    def _has_xdna_model(self):
        return os.path.isfile(os.path.join(MODELS_DIR, XDNA_MODEL_FILE))

    def _has_sr_model(self):
        return any(os.path.isfile(os.path.join(MODELS_DIR, f)) for f in SR_MODEL_FILES)

    def _has_omni_model(self):
        return os.path.isfile(os.path.join(MODELS_DIR, OMNI_MODEL_FILE))

    def _has_omni_2x_model(self):
        return os.path.isfile(os.path.join(MODELS_DIR, OMNI_2X_MODEL_FILE))

    def _has_omni_1440p_model(self):
        return os.path.isfile(os.path.join(MODELS_DIR, OMNI_1440P_MODEL_FILE))

    def _has_npu_models(self):
        return (
            self._has_xdna_model()
            or self._has_omni_model()
            or self._has_omni_2x_model()
            or self._has_omni_1440p_model()
            or self._has_sr_model()
        )

    def _ensure_systemd_unit(self):
        settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
        idle_s = int(settings.get("idle_unload_sec", 30))
        os.makedirs(SYSTEMD_USER_DIR, exist_ok=True)
        exec_cmd = " ".join((
            _systemd_quote(DAEMON_BIN),
            "--base", _systemd_quote(SHARE_DIR),
            "--socket", _systemd_quote(SOCK_PATH),
            "--stats", _systemd_quote(STATS_PATH),
            "--idle-unload", str(idle_s),
        ))
        unit = (
            "[Unit]\n"
            "Description=XDNA Omni AMD XDNA 2 NPU Daemon\n"
            "\n"
            "[Service]\n"
            "Type=simple\n"
            f"ExecStart={exec_cmd}\n"
            "Restart=on-failure\n"
            "RestartSec=2\n"
            f"StandardOutput=append:{DAEMON_LOG}\n"
            f"StandardError=append:{DAEMON_LOG}\n"
            "\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )
        old = ""
        try:
            with open(SERVICE_PATH, "r", encoding="utf-8") as f:
                old = f.read()
        except OSError:
            pass
        if old != unit:
            tmp = SERVICE_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(unit)
            os.replace(tmp, SERVICE_PATH)
            self._systemctl_user("daemon-reload")

    def _tail_daemon_log_error(self):
        try:
            with open(DAEMON_LOG, "rb") as f:
                f.seek(0, os.SEEK_END)
                sz = f.tell()
                f.seek(max(0, sz - 4096))
                tail = f.read().decode("utf-8", "replace")
            lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
            return lines[-1][-180:] if lines else ""
        except OSError:
            return ""

    def _systemctl_user(self, *args):
        try:
            return subprocess.run(
                ["systemctl", "--user", *args],
                env=_clean_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=8,
            )
        except Exception:
            return None

    def _daemon_running(self, query_systemd=False):
        proc = self._proc
        if proc is not None and proc.poll() is None:
            return True, proc.pid
        try:
            with open(STATS_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
            pid = int(st.get("pid", 0))
            if _pid_is_npud(pid):
                return True, pid
        except Exception:
            pass
        if query_systemd:
            r = self._systemctl_user("show", "-p", "MainPID,ActiveState", SERVICE_NAME)
            if r is not None and r.returncode == 0:
                props = _parse_systemd_show_props(r.stdout)
                if props.get("ActiveState") in ("active", "activating"):
                    try:
                        pid = int(props.get("MainPID", "0") or "0")
                        if pid > 1:
                            return True, pid
                    except ValueError:
                        pass
        return False, 0

    def _start_daemon_sync(self):
        with self._daemon_io_lock:
            if self._unloading:
                return False, 0
            running, pid = self._daemon_running(query_systemd=True)
            if running:
                self._last_start_error = ""
                self._last_start_error_ts = 0.0
                return True, pid
            if not (os.path.isfile(DAEMON_BIN) and self._has_runtime() and self._has_npu_models()):
                return False, 0
            os.makedirs(SHARE_DIR, exist_ok=True)
            _rotate_log_if_large(DAEMON_LOG)
            # Prefer systemd --user so ally-fg-npud inherits PAM's 2 GB RLIMIT_MEMLOCK and `render` group
            # (plugin_loader.service only has 8 MB memlock and no supplementary groups, which breaks amdxdna).
            self._ensure_systemd_unit()
            if self._unloading:
                return False, 0
            r = self._systemctl_user("start", SERVICE_NAME)
            if r is not None and r.returncode == 0:
                for _ in range(25):
                    if self._unloading:
                        return False, 0
                    ok, pid = self._daemon_running(query_systemd=True)
                    if ok:
                        self._last_start_error = ""
                        self._last_start_error_ts = 0.0
                        decky.logger.info(f"Started {SERVICE_NAME} via systemd --user (pid={pid})")
                        return True, pid
                    time.sleep(0.1)
                # Do not spawn a duplicate unmanaged daemon when systemd accepted start
                tail = self._tail_daemon_log_error()
                if tail:
                    self._last_start_error = f"Daemon failed to start: {tail}"
                    self._last_start_error_ts = time.time()
                decky.logger.warning(f"systemd --user accepted start for {SERVICE_NAME}, still starting")
                return False, 0
            # Avoid spawning a permanently wedged 8 MB memlock Popen daemon on systemd hosts during cold boot
            if os.path.isdir("/run/systemd/system"):
                try:
                    _, hard_ml = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                except (OSError, ValueError):
                    hard_ml = 0
                if hard_ml != resource.RLIM_INFINITY and hard_ml < 64 * 1024 * 1024:
                    self._last_start_error = "systemd --user unavailable and RLIMIT_MEMLOCK < 64 MB"
                    self._last_start_error_ts = time.time()
                    decky.logger.warning(
                        f"Skipping direct daemon spawn: systemd --user unavailable and RLIMIT_MEMLOCK hard={hard_ml} (<64 MB)"
                    )
                    return False, 0
            if self._unloading:
                return False, 0
            # Fallback for non-systemd environments or sessions with sufficient memlock
            settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
            idle_s = int(settings.get("idle_unload_sec", 30))
            with open(DAEMON_LOG, "ab") as log_f:
                proc = subprocess.Popen(
                    [
                        DAEMON_BIN,
                        "--base", SHARE_DIR,
                        "--socket", SOCK_PATH,
                        "--stats", STATS_PATH,
                        "--idle-unload", str(idle_s),
                    ],
                    env=_clean_env(),
                    stdout=log_f,
                    stderr=log_f,
                    start_new_session=True,
                )
            self._proc = proc
            self._last_start_error = ""
            self._last_start_error_ts = 0.0
            decky.logger.info(f"Started ally-fg-npud directly (pid={proc.pid})")
            return True, proc.pid

    def _stop_daemon_sync(self):
        with self._daemon_io_lock:
            self._last_start_error = ""
            self._last_start_error_ts = 0.0
            self._systemctl_user("stop", SERVICE_NAME)
            running, pid = self._daemon_running()
            proc = self._proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass
                self._proc = None
            elif running and _pid_is_npud(pid):
                try:
                    os.kill(pid, signal.SIGTERM)
                    for _ in range(20):
                        if not _pid_is_npud(pid):
                            break
                        time.sleep(0.1)
                    if _pid_is_npud(pid):
                        os.kill(pid, signal.SIGKILL)
                        for _ in range(10):
                            if not _pid_is_npud(pid):
                                break
                            time.sleep(0.05)
                except Exception:
                    pass

    def _read_stats(self):
        try:
            with open(STATS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _read_layer_stats(self):
        try:
            with open(LAYER_STATS_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
            pid = int(st.get("pid", 0))
            ts = int(st.get("ts", 0))
            if pid > 1 and os.path.exists(f"/proc/{pid}") and (time.time() - ts) < 6.0:
                return st
        except Exception:
            pass
        return {}

    def _build_state(self, game_id=None):
        gid = _clean_game_id(game_id)
        gcfg, apps = _read_all_configs()
        has_override = bool(gid and gid in apps)
        effective = dict(gcfg)
        if has_override:
            effective.update(apps[gid])
        settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
        running, pid = self._daemon_running()
        npu = _detect_npu()
        has_npu = bool(npu["has_dev"])
        npu_hint = npu["hint"]
        if running and pid > 1 and npu["status"] == "ok" and not npu_hint:
            ml = _read_proc_memlock_bytes(pid)
            if ml is not None and ml < 64 * 1024 * 1024:
                ml_str = f"{ml // (1024 * 1024)} MB" if ml >= 1024 * 1024 else f"{ml // 1024} KB"
                npu_hint = (
                    f"NPU daemon RLIMIT_MEMLOCK is only {ml_str} (need ≥64 MB for amdxdna DMA). "
                    "Fix: set LimitMEMLOCK=infinity in /etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf "
                    "(or '* soft/hard memlock unlimited' in /etc/security/limits.d/90-ally-fg-memlock.conf) and reboot."
                )
        has_rt = self._has_runtime()
        has_xdna = self._has_xdna_model()
        has_sr = self._has_sr_model()
        has_omni = self._has_omni_model()
        has_omni_2x = self._has_omni_2x_model()
        has_omni_1440p = self._has_omni_1440p_model()
        has_models = self._has_npu_models()
        raw_stats = self._read_stats()
        if running:
            self._last_start_error = ""
            self._last_start_error_ts = 0.0
            raw_pid = raw_stats.get("pid")
            if raw_pid is None or int(raw_pid or 0) == pid:
                stats = raw_stats
            else:
                stats = {}
        elif (
            raw_stats.get("state") == "error"
            and raw_stats.get("error")
            and (time.time() - int(raw_stats.get("ts", 0))) < 60.0
        ):
            stats = {"state": "error", "error": str(raw_stats["error"])}
        elif self._last_start_error and (time.time() - self._last_start_error_ts) < 60.0:
            stats = {"state": "error", "error": self._last_start_error}
        else:
            if self._last_start_error and (time.time() - self._last_start_error_ts) >= 60.0:
                self._last_start_error = ""
                self._last_start_error_ts = 0.0
            stats = {}
        layer_stats = self._read_layer_stats()
        return {
            "game_id": gid,
            "has_override": has_override,
            "config": effective,
            "global_config": gcfg,
            "daemon": {
                "running": running,
                "pid": pid,
                "autostart": bool(settings.get("autostart", True)),
            },
            "runtime": {
                "ready": has_npu and npu["status"] == "ok" and has_rt and has_models,
                "has_npu_dev": has_npu,
                "npu_status": npu["status"],
                "npu_hint": npu_hint,
                "has_runtime": has_rt,
                "has_models": has_models,
                "has_xdna_model": has_xdna,
                "has_sr_model": has_sr,
                "has_omni_model": has_omni,
                "has_omni_2x_model": has_omni_2x,
                "has_omni_1440p_model": has_omni_1440p,
                "installing": self._install_state["installing"],
                "install_step": self._install_state["step"],
                "install_error": self._install_state["error"],
            },
            "layer": {
                "installed": os.path.isfile(LAYER_SO_DST) and os.path.isfile(LAYER_JSON_DST),
            },
            "stats": stats,
            "layer_stats": layer_stats,
            "bench": self._bench_result,
            "benching": self._benching,
        }

    async def _autostart_daemon(self, force_restart=False, prune_cache=False):
        """Wait for systemd --user bus on cold boot before starting/restarting the NPU daemon."""
        if os.path.isdir("/run/systemd/system"):
            for _ in range(20):
                if os.path.exists(os.path.join(_runtime_dir(), "bus")):
                    break
                await asyncio.sleep(1.0)
        async with self._lock:
            if self._unloading or self._install_state["installing"] or self._benching:
                return
            if not (self._has_runtime() and self._has_npu_models()):
                return
            if force_restart:
                running, _ = await asyncio.to_thread(self._daemon_running, True)
                if running:
                    decky.logger.info("Restarting running NPU daemon to pick up upgraded binary/models")
                    await asyncio.to_thread(self._stop_daemon_sync)
                    if prune_cache:
                        await asyncio.to_thread(self._prune_stale_vaip_cache)
                    await asyncio.to_thread(self._start_daemon_sync)
                    return
                if prune_cache:
                    await asyncio.to_thread(self._prune_stale_vaip_cache)
            settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
            if settings.get("autostart", True):
                await asyncio.to_thread(self._start_daemon_sync)

    async def _main(self):
        decky.logger.info("XDNA Omni plugin starting")
        async with self._lock:
            changes = {"daemon_changed": False, "models_changed": False, "layer_changed": False}
            try:
                changes = await asyncio.to_thread(self._sync_bundled_assets)
            except Exception as e:
                decky.logger.error(f"Asset sync failed: {e}")
            running, pid = await asyncio.to_thread(self._daemon_running, True)
            if not running and changes.get("models_changed"):
                await asyncio.to_thread(self._prune_stale_vaip_cache)
            need_restart = running and (
                changes.get("daemon_changed")
                or changes.get("models_changed")
                or _daemon_exe_stale(pid)
            )
            settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
            if (need_restart or settings.get("autostart", True)) and self._has_runtime() and self._has_npu_models():
                self._autostart_task = asyncio.create_task(
                    self._autostart_daemon(force_restart=need_restart, prune_cache=bool(changes.get("models_changed")))
                )

    async def _unload(self):
        decky.logger.info("XDNA Omni plugin unloading")
        self._unloading = True
        for task in (self._autostart_task, self._install_task, self._bench_task):
            if task and not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=5)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass
        await asyncio.to_thread(self._systemctl_user, "stop", "ally-fg-bench.service")
        await asyncio.to_thread(self._stop_daemon_sync)

    async def get_state(self, game_id=None):
        async with self._lock:
            return await asyncio.to_thread(self._build_state, game_id)

    async def set_config(self, patch, game_id=None, view_game_id=None):
        async with self._lock:
            gid = _clean_game_id(game_id)
            view_gid = _clean_game_id(view_game_id) if view_game_id is not None else gid
            gcfg, apps = _read_all_configs()
            if gid:
                acfg = apps.setdefault(gid, {})
                _apply_patch(acfg, patch)
            else:
                _apply_patch(gcfg, patch)
            _write_all_configs(gcfg, apps)
            return await asyncio.to_thread(self._build_state, view_gid)

    async def clear_game_override(self, game_id):
        async with self._lock:
            gid = _clean_game_id(game_id)
            gcfg, apps = _read_all_configs()
            if gid and gid in apps:
                del apps[gid]
                _write_all_configs(gcfg, apps)
            return await asyncio.to_thread(self._build_state, gid)

    async def daemon_control(self, action, game_id=None):
        async with self._lock:
            settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
            if action == "autostart_on":
                settings["autostart"] = True
                _save_json(SETTINGS_PATH, settings)
                return await asyncio.to_thread(self._build_state, game_id)
            if action == "autostart_off":
                settings["autostart"] = False
                _save_json(SETTINGS_PATH, settings)
                return await asyncio.to_thread(self._build_state, game_id)
            if self._install_state["installing"] or self._benching:
                return await asyncio.to_thread(self._build_state, game_id)
            if action == "start":
                await asyncio.to_thread(self._sync_bundled_assets)
                await asyncio.to_thread(self._start_daemon_sync)
            elif action == "stop":
                await asyncio.to_thread(self._stop_daemon_sync)
            elif action == "restart":
                await asyncio.to_thread(self._stop_daemon_sync)
                changes = await asyncio.to_thread(self._sync_bundled_assets)
                if changes.get("models_changed"):
                    await asyncio.to_thread(self._prune_stale_vaip_cache)
                await asyncio.to_thread(self._start_daemon_sync)
            return await asyncio.to_thread(self._build_state, game_id)

    async def run_bench(self, game_id=None):
        async with self._lock:
            if self._unloading or self._install_state["installing"] or self._benching:
                return await asyncio.to_thread(self._build_state, game_id)
            if not (os.path.isfile(DAEMON_BIN) and self._has_runtime() and self._has_npu_models()):
                self._bench_result = "Runtime/models missing"
                return await asyncio.to_thread(self._build_state, game_id)
            self._benching = True
            self._bench_task = asyncio.current_task()

        was_running = False
        proc = None
        used_systemd_run = False
        bench_unit = "ally-fg-bench.service"

        async def _cleanup_bench_proc():
            if used_systemd_run:
                try:
                    await asyncio.to_thread(self._systemctl_user, "stop", bench_unit)
                except Exception:
                    pass
            if proc is not None and proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except Exception:
                    pass

        try:
            async with self._lock:
                gid = _clean_game_id(game_id)
                gcfg, apps = _read_all_configs()
                eff = dict(gcfg)
                if gid and gid in apps:
                    eff.update(apps[gid])
                ls = self._read_layer_stats()
                try:
                    lr_h = int(ls.get("lr_h", 0) or 0)
                except (TypeError, ValueError):
                    lr_h = 0
                want_2x = (
                    eff.get("upscale_enabled")
                    and eff.get("upscale_target") != "1440p"
                    and (ls.get("sr_backend") == "xdna_omni_2x" or (0 < lr_h <= 648))
                    and self._has_omni_2x_model()
                )
                if eff.get("upscale_enabled") and eff.get("upscale_target") == "1440p" and self._has_omni_1440p_model():
                    model_arg = "omni1440p"
                elif want_2x:
                    model_arg = "omni2x"
                elif eff.get("upscale_enabled") and self._has_omni_model():
                    model_arg = "omni"
                elif eff.get("upscale_enabled") and not eff.get("enabled") and self._has_sr_model():
                    model_arg = "sr"
                elif self._has_xdna_model():
                    model_arg = "xdna"
                elif self._has_omni_model():
                    model_arg = "omni"
                elif self._has_omni_2x_model():
                    model_arg = "omni2x"
                elif self._has_omni_1440p_model():
                    model_arg = "omni1440p"
                else:
                    model_arg = "sr"
                was_running, _ = await asyncio.to_thread(self._daemon_running, True)
                if was_running:
                    await asyncio.to_thread(self._stop_daemon_sync)

            env = _clean_env()
            cmd = [DAEMON_BIN, "--base", SHARE_DIR, "--bench", "--model", model_arg]
            if os.path.exists(os.path.join(_runtime_dir(), "bus")) and shutil.which("systemd-run"):
                used_systemd_run = True
                await asyncio.to_thread(self._systemctl_user, "stop", bench_unit)
                await asyncio.to_thread(self._systemctl_user, "reset-failed", bench_unit)
                cmd = [
                    "systemd-run", "--user", "--wait", "--pipe", "--collect", "--quiet",
                    "--unit=ally-fg-bench", "--property=RuntimeMaxSec=45",
                    "--property=TimeoutStopSec=5", "--",
                ] + cmd
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=45)
            except asyncio.TimeoutError:
                await _cleanup_bench_proc()
                self._bench_result = "Bench timed out"
            else:
                txt = out.decode("utf-8", "replace").strip()
                if proc.returncode == 0 and txt:
                    self._bench_result = txt.splitlines()[-1]
                else:
                    self._bench_result = (err.decode("utf-8", "replace").strip() or "Bench failed")[-160:]
        except BaseException as e:
            await _cleanup_bench_proc()
            if isinstance(e, asyncio.CancelledError):
                raise
            self._bench_result = f"Bench error: {e}"
        finally:
            try:
                if was_running and not self._unloading:
                    async with self._lock:
                        if not self._unloading:
                            await asyncio.to_thread(self._start_daemon_sync)
            except Exception as e:
                decky.logger.error(f"Failed restarting daemon after bench: {e}")
            finally:
                self._benching = False
                self._bench_task = None
        async with self._lock:
            return await asyncio.to_thread(self._build_state, game_id)

    async def install_runtime(self, game_id=None):
        async with self._lock:
            if self._unloading or self._install_state["installing"] or self._benching:
                return await asyncio.to_thread(self._build_state, game_id)
            self._install_state = {"installing": True, "step": "Starting...", "error": ""}
            self._install_task = asyncio.create_task(self._do_install_runtime())
            return await asyncio.to_thread(self._build_state, game_id)

    async def _do_install_runtime(self):
        tmp_dir = None
        env = _clean_env()

        async def run_cmd(*args):
            p = await asyncio.create_subprocess_exec(
                *args, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            try:
                out, err = await p.communicate()
            except BaseException:
                if p.returncode is None:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        try:
                            p.kill()
                        except Exception:
                            pass
                    try:
                        await asyncio.wait_for(p.wait(), timeout=5)
                    except Exception:
                        pass
                raise
            if p.returncode != 0:
                raise RuntimeError(f"{args[0]} failed: {err.decode('utf-8', 'replace')[-200:]}")
            return out

        cancel_ev = threading.Event()
        active_io_fut = None

        async def run_io(fn, *args):
            nonlocal active_io_fut
            fut = asyncio.create_task(asyncio.to_thread(fn, *args))
            active_io_fut = fut
            try:
                # Shield fut so cancelling _install_task does NOT mark fut.done() early while
                # the worker thread is still executing fn(*args); drain waits for actual thread exit!
                return await asyncio.shield(fut)
            except BaseException:
                cancel_ev.set()
                raise

        async def drain_active_io(timeout=5):
            fut = active_io_fut
            if fut is not None and not fut.done():
                try:
                    await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)
                except BaseException:
                    pass
            if fut is not None and fut.done() and not fut.cancelled():
                try:
                    fut.exception()
                except BaseException:
                    pass
            return fut

        def _copy_chunked_cancel(src_f, tmp_f):
            with open(src_f, "rb") as sf, open(tmp_f, "wb") as df:
                while True:
                    if cancel_ev.is_set():
                        raise RuntimeError("Installation cancelled")
                    chunk = sf.read(1024 * 1024)
                    if not chunk:
                        break
                    df.write(chunk)
            shutil.copystat(src_f, tmp_f)

        def _atomic_copy_and_link(file_pairs, xclbin_src, xclbin_dst, symlinks):
            # Two-phase install: copy ALL files to .tmp first (aborting cleanly on cancel without
            # leaving mixed-version libraries or stray .tmp files), then atomically os.replace all!
            staged = []
            try:
                if xclbin_src:
                    os.makedirs(os.path.dirname(xclbin_dst), exist_ok=True)
                    xt = xclbin_dst + ".tmp"
                    staged.append((xt, xclbin_dst))
                    _copy_chunked_cancel(xclbin_src, xt)
                for src_f, dst_f in file_pairs:
                    tmp_f = dst_f + ".tmp"
                    staged.append((tmp_f, dst_f))
                    _copy_chunked_cancel(src_f, tmp_f)
                if cancel_ev.is_set():
                    raise RuntimeError("Installation cancelled")
                for tmp_f, dst_f in staged:
                    os.replace(tmp_f, dst_f)
                staged.clear()
                for link_name, target in symlinks:
                    lp = os.path.join(RUNTIME_LIB_DIR, link_name)
                    tmp_lp = lp + ".tmp"
                    if os.path.lexists(tmp_lp):
                        os.unlink(tmp_lp)
                    os.symlink(target, tmp_lp)
                    os.replace(tmp_lp, lp)
            except BaseException:
                for tmp_f, _ in staged:
                    try:
                        if os.path.lexists(tmp_f):
                            os.unlink(tmp_f)
                    except OSError:
                        pass
                raise

        stopped_for_install = False
        was_running = False
        try:
            if self._unloading:
                raise asyncio.CancelledError()
            cache_dir = os.path.join(USER_HOME, ".cache")
            os.makedirs(cache_dir, exist_ok=True)
            free_bytes = shutil.disk_usage(cache_dir).free
            if free_bytes < 3_800_000_000:
                raise RuntimeError(f"Need ~4 GB free in {cache_dir} (only {free_bytes // (1024 * 1024)} MB free)")
            tmp_dir = tempfile.mkdtemp(prefix="ally-fg-inst-", dir=cache_dir)

            os.makedirs(RUNTIME_LIB_DIR, exist_ok=True)
            os.makedirs(MODELS_DIR, exist_ok=True)

            curl_opts = (
                "curl", "-fSL", "--retry", "3", "--retry-delay", "3",
                "--connect-timeout", "20", "--speed-time", "60", "--speed-limit", "10240",
            )

            self._install_state["step"] = "Downloading AMD XRT (90 MB)..."
            xrt_zip = os.path.join(tmp_dir, "xrt.zip")
            await run_cmd(*curl_opts, XRT_URL, "-o", xrt_zip)
            xrt_unzip = os.path.join(tmp_dir, "xrt_unzip")
            await run_io(_safe_extract_zip, xrt_zip, xrt_unzip, cancel_ev)
            try:
                os.unlink(xrt_zip)
            except OSError:
                pass
            xrt_ext = os.path.join(tmp_dir, "xrt_ext")
            os.makedirs(xrt_ext, exist_ok=True)
            for fn in os.listdir(xrt_unzip):
                if fn.endswith(("-base.deb", "-npu.deb", "-amdxdna.deb")):
                    dsub = os.path.join(tmp_dir, "deb_" + fn)
                    os.makedirs(dsub, exist_ok=True)
                    data_tar = await run_io(_extract_deb_data_tar, os.path.join(xrt_unzip, fn), dsub, cancel_ev)
                    await run_cmd("tar", "-xf", data_tar, "-C", xrt_ext)
                    await run_io(shutil.rmtree, dsub, True)
            await run_io(shutil.rmtree, xrt_unzip, True)

            self._install_state["step"] = "Downloading Ryzen AI 1.9 runtime (2.3 GB)..."
            rai_deb = os.path.join(tmp_dir, "rai.deb")
            await run_cmd(*curl_opts, RAI_DEB_URL, "-o", rai_deb)
            self._install_state["step"] = "Extracting minimal NPU libraries..."
            rai_sub = os.path.join(tmp_dir, "rai_deb")
            os.makedirs(rai_sub, exist_ok=True)
            # Stream data.tar.* directly from rai.deb into tar stdin (avoids writing a 2.3 GB duplicate temp file!)
            rai_member, rai_off, rai_sz = await run_io(_find_deb_data_tar_span, rai_deb)
            rai_members = (
                "./opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime.so.1.30.0",
                "./opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime_providers_shared.so",
                "./opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime_vitisai_ep.so",
                "./opt/amd/ryzenai/1.9.0/deployment/lib/libdyn_dispatch_core.so",
                "*AMD_AIE2P_4x8_CMC_Overlay.xclbin",
            )
            tar_cmd = ["tar", *_tar_comp_flags(rai_member), "-xf", "-", "-C", rai_sub, "--wildcards", *rai_members]
            tar_env = dict(env, LC_ALL="C")
            tp = await asyncio.create_subprocess_exec(
                *tar_cmd,
                env=tar_env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            stderr_task = asyncio.create_task(tp.stderr.read())
            pipe_broken = False
            try:
                rf = open(rai_deb, "rb")
                try:
                    rf.seek(rai_off)
                    rem = rai_sz
                    while rem > 0:
                        chunk = await run_io(rf.read, min(rem, 1024 * 1024))
                        if not chunk:
                            raise RuntimeError(f"Truncated {rai_member} in rai.deb")
                        rem -= len(chunk)
                        try:
                            tp.stdin.write(chunk)
                            await tp.stdin.drain()
                        except (BrokenPipeError, ConnectionResetError):
                            pipe_broken = (rem > 0)
                            break
                finally:
                    rf_fut = await drain_active_io(5)
                    if rf_fut is None or rf_fut.done():
                        rf.close()
                    else:
                        def _close_rf(f, fh=rf):
                            try:
                                if not f.cancelled():
                                    f.exception()
                            except BaseException:
                                pass
                            try:
                                fh.close()
                            except Exception:
                                pass
                        rf_fut.add_done_callback(_close_rf)
                try:
                    tp.stdin.close()
                    await tp.stdin.wait_closed()
                except Exception:
                    pass
                await tp.wait()
                tar_err = await stderr_task
            except BaseException:
                try:
                    if tp.stdin is not None:
                        tp.stdin.close()
                except Exception:
                    pass
                if tp.returncode is None:
                    try:
                        os.killpg(tp.pid, signal.SIGKILL)
                    except OSError:
                        try:
                            tp.kill()
                        except Exception:
                            pass
                    try:
                        await asyncio.wait_for(tp.wait(), timeout=5)
                    except Exception:
                        pass
                raise
            finally:
                if not stderr_task.done():
                    stderr_task.cancel()
                    try:
                        await stderr_task
                    except BaseException:
                        pass
            try:
                os.unlink(rai_deb)
            except OSError:
                pass

            xclbin_src = None
            xclbin_dst = os.path.join(SHARE_DIR, "runtime", "xclbin", "AMD_AIE2P_4x8_CMC_Overlay.xclbin")
            for root_d, _, fnames in os.walk(rai_sub):
                if "AMD_AIE2P_4x8_CMC_Overlay.xclbin" in fnames:
                    xclbin_src = os.path.join(root_d, "AMD_AIE2P_4x8_CMC_Overlay.xclbin")
                    break

            src_files = (
                os.path.join(rai_sub, "opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime.so.1.30.0"),
                os.path.join(rai_sub, "opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime_providers_shared.so"),
                os.path.join(rai_sub, "opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime_vitisai_ep.so"),
                os.path.join(rai_sub, "opt/amd/ryzenai/1.9.0/deployment/lib/libdyn_dispatch_core.so"),
                os.path.join(xrt_ext, "opt/xilinx/xrt/lib/libxrt_core.so.2.26.89"),
                os.path.join(xrt_ext, "opt/xilinx/xrt/lib/libxrt_coreutil.so.2.26.89"),
                os.path.join(xrt_ext, "opt/xilinx/xrt/lib/libxrt_driver_xdna.so.2.26.260102.59.release"),
            )
            missing_so = [os.path.basename(f) for f in src_files if not os.path.isfile(f)]
            tar_err_txt = tar_err.decode("utf-8", "replace").strip() if tar_err else ""
            if missing_so:
                raise RuntimeError(f"Failed extracting NPU libraries ({', '.join(missing_so)}): {tar_err_txt[-200:]}")
            if tp.returncode != 0 or pipe_broken:
                err_lines = [ln.strip() for ln in tar_err_txt.splitlines() if ln.strip()]
                only_opt_xclbin = (
                    not pipe_broken
                    and xclbin_src is None
                    and bool(err_lines)
                    and all(
                        ("AMD_AIE2P_4x8_CMC_Overlay.xclbin: Not found in archive" in ln)
                        or ln.endswith("Exiting with failure status due to previous errors")
                        for ln in err_lines
                    )
                )
                if not only_opt_xclbin:
                    raise RuntimeError(
                        f"tar extraction failed (rc={tp.returncode}, broken_pipe={pipe_broken}): {tar_err_txt[-200:]}"
                    )
            file_pairs = [(f, os.path.join(RUNTIME_LIB_DIR, os.path.basename(f))) for f in src_files]
            sys_ncurses = _find_system_lib(("libncursesw.so.6", "libncurses.so.6"))
            symlinks = [
                ("libonnxruntime.so.1", "libonnxruntime.so.1.30.0"),
                ("libonnxruntime.so", "libonnxruntime.so.1"),
                ("libxrt_core.so.2", "libxrt_core.so.2.26.89"),
                ("libxrt_coreutil.so.2", "libxrt_coreutil.so.2.26.89"),
                ("libxrt_driver_xdna.so.2", "libxrt_driver_xdna.so.2.26.260102.59.release"),
            ]
            if sys_ncurses:
                symlinks.append(("libncurses.so.6", sys_ncurses))

            # Defer stopping the running daemon until all downloads & extractions succeed!
            async with self._lock:
                if self._unloading:
                    raise asyncio.CancelledError()
                was_running, _ = await asyncio.to_thread(self._daemon_running, True)
                if was_running:
                    stopped_for_install = True
                    await asyncio.to_thread(self._stop_daemon_sync)

            if self._unloading:
                raise asyncio.CancelledError()
            await run_io(_atomic_copy_and_link, file_pairs, xclbin_src, xclbin_dst, symlinks)
            changes = await asyncio.to_thread(self._sync_bundled_assets)
            if changes.get("models_changed"):
                await asyncio.to_thread(self._prune_stale_vaip_cache)
            if not self._has_runtime():
                raise RuntimeError("Installed runtime is missing required shared libraries or SONAME symlinks")
            self._install_state["step"] = "Starting NPU daemon..."
            async with self._lock:
                if not self._unloading:
                    await asyncio.to_thread(self._start_daemon_sync)
                self._install_state = {"installing": False, "step": "Done", "error": ""}
        except asyncio.CancelledError:
            cancel_ev.set()
            rem_fut = await drain_active_io(5)
            if self._unloading:
                self._install_state = {"installing": False, "step": "", "error": ""}
                raise
            async with self._lock:
                if (
                    stopped_for_install
                    and was_running
                    and not self._unloading
                    and (rem_fut is None or rem_fut.done())
                    and self._has_runtime()
                ):
                    try:
                        await asyncio.to_thread(self._start_daemon_sync)
                    except Exception:
                        pass
                self._install_state = {"installing": False, "step": "", "error": ""}
            raise
        except Exception as e:
            decky.logger.error(f"Runtime install failed: {e}")
            async with self._lock:
                if stopped_for_install and was_running and not self._unloading and self._has_runtime():
                    try:
                        await asyncio.to_thread(self._start_daemon_sync)
                    except Exception:
                        pass
                self._install_state = {"installing": False, "step": "", "error": str(e)}
        finally:
            cancel_ev.set()
            if tmp_dir:
                pending_fut = await drain_active_io(5)
                if pending_fut is None or pending_fut.done():
                    await asyncio.to_thread(shutil.rmtree, tmp_dir, True)
                else:
                    def _rm_after_io(f, d=tmp_dir):
                        try:
                            if not f.cancelled():
                                f.exception()
                        except BaseException:
                            pass
                        threading.Thread(target=shutil.rmtree, args=(d, True), daemon=True).start()
                    pending_fut.add_done_callback(_rm_after_io)
