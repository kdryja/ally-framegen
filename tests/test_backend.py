"""Unit tests for XDNA Omni Decky backend."""
import asyncio
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest
import zipfile
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "plugin"))

# Provide a minimal stub `decky` module when running outside Decky Loader.
if "decky" not in sys.modules:
    decky_stub = types.ModuleType("decky")

    class _Logger:
        def info(self, *a, **kw): pass
        def warning(self, *a, **kw): pass
        def error(self, *a, **kw): pass

    decky_stub.logger = _Logger()
    sys.modules["decky"] = decky_stub

import main as plugin_main  # noqa: E402


class TestConfigBackend(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._saved_paths = {
            "CONFIG_DIR": plugin_main.CONFIG_DIR,
            "CONFIG_PATH": plugin_main.CONFIG_PATH,
            "SETTINGS_PATH": plugin_main.SETTINGS_PATH,
            "STATS_PATH": plugin_main.STATS_PATH,
            "LAYER_STATS_PATH": plugin_main.LAYER_STATS_PATH,
            "SHARE_DIR": plugin_main.SHARE_DIR,
            "MODELS_DIR": plugin_main.MODELS_DIR,
            "DAEMON_LOG": plugin_main.DAEMON_LOG,
        }
        plugin_main.CONFIG_DIR = os.path.join(self._td.name, "cfg")
        plugin_main.CONFIG_PATH = os.path.join(plugin_main.CONFIG_DIR, "config.ini")
        plugin_main.SETTINGS_PATH = os.path.join(self._td.name, "settings.json")
        plugin_main.SHARE_DIR = os.path.join(self._td.name, "share")
        plugin_main.MODELS_DIR = os.path.join(plugin_main.SHARE_DIR, "models")
        plugin_main.STATS_PATH = os.path.join(plugin_main.SHARE_DIR, "stats.json")
        plugin_main.LAYER_STATS_PATH = os.path.join(plugin_main.SHARE_DIR, "layer_stats.json")
        plugin_main.DAEMON_LOG = os.path.join(plugin_main.SHARE_DIR, "ally-fg-npud.log")
        os.makedirs(plugin_main.CONFIG_DIR, exist_ok=True)
        os.makedirs(plugin_main.MODELS_DIR, exist_ok=True)

    def tearDown(self):
        for k, v in self._saved_paths.items():
            setattr(plugin_main, k, v)
        self._td.cleanup()

    def test_parse_and_clamp(self):
        self.assertEqual(plugin_main._parse_val("enabled", "1"), ("enabled", True))
        self.assertEqual(plugin_main._parse_val("enabled", "off"), ("enabled", False))
        self.assertEqual(plugin_main._parse_val("multiplier", "9"), ("multiplier", 4))
        self.assertEqual(plugin_main._parse_val("multiplier", "1"), ("multiplier", 2))
        self.assertEqual(plugin_main._parse_val("async_npu", "true"), ("async_npu", True))
        self.assertEqual(plugin_main._parse_val("present_mode", "game"), ("present_mode", "game"))
        self.assertEqual(plugin_main._parse_val("present_mode", "fifo"), ("present_mode", "fifo"))
        self.assertEqual(plugin_main._parse_val("model", "xdna_vfi"), ("model", "xdna_vfi"))
        self.assertEqual(plugin_main._parse_val("model", "dualpyr"), ("model", "xdna_vfi"))
        self.assertEqual(plugin_main._parse_val("multiplier", "abc"), (None, None))
        self.assertEqual(plugin_main._parse_val("upscale_sharpness", "nan"), ("upscale_sharpness", 0.35))
        self.assertEqual(plugin_main._parse_val("upscale_sharpness", "inf"), ("upscale_sharpness", 0.35))
        self.assertEqual(plugin_main._parse_val("edge_bilateral", "0"), ("edge_bilateral", False))
        self.assertEqual(plugin_main._parse_val("edge_bilateral", "1"), ("edge_bilateral", True))
        self.assertEqual(plugin_main._parse_val("upscale_enabled", "1"), ("upscale_enabled", True))
        self.assertEqual(plugin_main._parse_val("upscale_enabled", "off"), ("upscale_enabled", False))
        self.assertEqual(plugin_main._parse_val("upscale_npu", "0"), ("upscale_npu", False))
        self.assertEqual(plugin_main._parse_val("sr_npu", "on"), ("upscale_npu", True))
        self.assertEqual(plugin_main._parse_val("upscale_target", "1440p"), ("upscale_target", "1440p"))
        self.assertEqual(plugin_main._parse_val("upscale_target", "1080"), ("upscale_target", "1080p"))
        self.assertEqual(plugin_main._parse_val("upscale_target", "weird"), ("upscale_target", "auto"))
        self.assertEqual(plugin_main._parse_val("upscale_sharpness", "0.5"), ("upscale_sharpness", 0.5))
        self.assertEqual(plugin_main._parse_val("upscale_sharpness", "75"), ("upscale_sharpness", 0.75))
        self.assertEqual(plugin_main._parse_val("upscale_sharpness", "-5"), ("upscale_sharpness", 0.0))
        self.assertEqual(plugin_main._parse_val("split_screen", "1"), ("split_screen", False))
        self.assertEqual(plugin_main._parse_val("split", "off"), ("split_screen", False))

    def test_global_and_per_game_overrides(self):
        plugin = plugin_main.Plugin()
        asyncio.run(plugin.set_config({"enabled": False, "multiplier": 2, "model": "xdna_vfi"}, None))
        asyncio.run(plugin.set_config({"enabled": True, "multiplier": 3, "async_npu": False, "model": "dualpyr", "edge_bilateral": False, "upscale_enabled": True, "upscale_npu": False, "upscale_target": "1440p", "upscale_sharpness": 0.65, "split_screen": True}, "427410"))

        st_game = asyncio.run(plugin.get_state("427410"))
        self.assertTrue(st_game["has_override"])
        self.assertTrue(st_game["config"]["enabled"])
        self.assertEqual(st_game["config"]["multiplier"], 3)
        self.assertFalse(st_game["config"]["async_npu"])
        self.assertEqual(st_game["config"]["model"], "xdna_vfi")
        self.assertFalse(st_game["config"]["edge_bilateral"])
        self.assertTrue(st_game["config"]["upscale_enabled"])
        self.assertFalse(st_game["config"]["upscale_npu"])
        self.assertEqual(st_game["config"]["upscale_target"], "1440p")
        self.assertAlmostEqual(st_game["config"]["upscale_sharpness"], 0.65)
        self.assertFalse(st_game["config"]["split_screen"])
        self.assertFalse(st_game["global_config"]["enabled"])
        self.assertFalse(st_game["global_config"]["upscale_enabled"])
        self.assertTrue(st_game["global_config"]["upscale_npu"])
        self.assertFalse(st_game["global_config"]["split_screen"])
        self.assertEqual(st_game["global_config"]["upscale_target"], "auto")
        self.assertEqual(st_game["global_config"]["multiplier"], 2)
        self.assertEqual(st_game["global_config"]["model"], "xdna_vfi")
        self.assertTrue(st_game["global_config"]["edge_bilateral"])

        st_other = asyncio.run(plugin.get_state("999999"))
        self.assertFalse(st_other["has_override"])
        self.assertFalse(st_other["config"]["enabled"])
        self.assertEqual(st_other["config"]["multiplier"], 2)

        st_cleared = asyncio.run(plugin.clear_game_override("427410"))
        self.assertFalse(st_cleared["has_override"])
        self.assertFalse(st_cleared["config"]["enabled"])
        self.assertEqual(st_cleared["config"]["multiplier"], 2)

        with open(plugin_main.CONFIG_PATH, encoding="utf-8") as f:
            raw = f.read()
        self.assertIn("split_screen = 0", raw)
        self.assertNotIn("[app:427410]", raw)

    def test_malformed_config_preserves_subsequent_profiles(self):
        with open(plugin_main.CONFIG_PATH, "w", encoding="utf-8") as f:
            f.write("[global]\nmultiplier = notanint\nupscale_sharpness = NaN\n[app:2246340]\nenabled = 1\nmultiplier = 3\n")
        gcfg, apps = plugin_main._read_all_configs()
        self.assertEqual(gcfg["multiplier"], 2)
        self.assertAlmostEqual(gcfg["upscale_sharpness"], 0.35)
        self.assertIn("2246340", apps)
        self.assertTrue(apps["2246340"]["enabled"])
        self.assertEqual(apps["2246340"]["multiplier"], 3)

    def test_set_config_global_preserves_active_game_view(self):
        plugin = plugin_main.Plugin()
        asyncio.run(plugin.set_config({"enabled": True, "multiplier": 4}, "427410"))
        st = asyncio.run(plugin.set_config({"enabled": False, "multiplier": 3}, None, "427410"))
        self.assertEqual(st["game_id"], "427410")
        self.assertTrue(st["has_override"])
        self.assertTrue(st["config"]["enabled"])
        self.assertEqual(st["config"]["multiplier"], 4)
        self.assertEqual(st["global_config"]["multiplier"], 3)

    def test_copy_if_newer_detects_same_size_content_change(self):
        src = os.path.join(self._td.name, "src.bin")
        dst = os.path.join(self._td.name, "dst.bin")
        with open(src, "wb") as f:
            f.write(b"AAAA")
        with open(dst, "wb") as f:
            f.write(b"BBBB")
        now = time.time()
        os.utime(src, (now - 10, now - 10))
        os.utime(dst, (now, now))
        self.assertTrue(plugin_main._copy_if_newer(src, dst, 0o644))
        with open(dst, "rb") as f:
            self.assertEqual(f.read(), b"AAAA")

    def test_recent_fatal_stats_surfaced_when_daemon_stopped(self):
        orig_stats = plugin_main.STATS_PATH
        try:
            plugin_main.STATS_PATH = os.path.join(self._td.name, "stats.json")
            with open(plugin_main.STATS_PATH, "w", encoding="utf-8") as f:
                json.dump({"ts": int(time.time()), "pid": 99999999, "state": "error", "error": "XRT boom"}, f)
            plugin = plugin_main.Plugin()
            st = asyncio.run(plugin.get_state(None))
            self.assertFalse(st["daemon"]["running"])
            self.assertEqual(st["stats"].get("state"), "error")
            self.assertEqual(st["stats"].get("error"), "XRT boom")
        finally:
            plugin_main.STATS_PATH = orig_stats

    def test_last_start_error_clears_on_stop_recovery_and_expiry(self):
        plugin = plugin_main.Plugin()
        ok_npu = {"has_dev": True, "dev": "/dev/accel/accel0", "status": "ok", "hint": ""}
        with (
            mock.patch.object(plugin_main, "_detect_npu", return_value=ok_npu),
            mock.patch.object(plugin, "_has_runtime", return_value=True),
            mock.patch.object(plugin, "_has_npu_models", return_value=True),
            mock.patch.object(plugin, "_read_stats", return_value={}),
            mock.patch.object(plugin, "_read_layer_stats", return_value={}),
            mock.patch.object(plugin, "_systemctl_user", return_value=None),
        ):
            # Recent start error surfaces while daemon is stopped
            plugin._last_start_error = "Daemon failed to start: boom"
            plugin._last_start_error_ts = time.time()
            with mock.patch.object(plugin, "_daemon_running", return_value=(False, 0)):
                st = plugin._build_state(None)
                self.assertEqual(st["stats"].get("state"), "error")
                self.assertIn("boom", st["stats"].get("error", ""))

            # Recovering (running=True) clears stale _last_start_error so later stop shows clean idle
            with mock.patch.object(plugin, "_daemon_running", return_value=(True, 4321)):
                plugin._build_state(None)
            self.assertEqual(plugin._last_start_error, "")

            # Manual stop also clears _last_start_error
            plugin._last_start_error = "Transient error"
            plugin._last_start_error_ts = time.time()
            with mock.patch.object(plugin, "_daemon_running", return_value=(False, 0)):
                plugin._stop_daemon_sync()
                st2 = plugin._build_state(None)
                self.assertEqual(st2["stats"], {})

            # Error older than 60s expires automatically
            plugin._last_start_error = "Old error"
            plugin._last_start_error_ts = time.time() - 120.0
            with mock.patch.object(plugin, "_daemon_running", return_value=(False, 0)):
                st3 = plugin._build_state(None)
                self.assertEqual(st3["stats"], {})
                self.assertEqual(plugin._last_start_error, "")


class TestDistroPortability(unittest.TestCase):
    def _build_ar(self, members):
        out = bytearray(b"!<arch>\n")
        for name, payload in members:
            hdr = f"{name:<16}{'0':<12}{'0':<6}{'0':<6}{'100644':<8}{len(payload):<10}`\n".encode("ascii")
            self.assertEqual(len(hdr), 60)
            out.extend(hdr)
            out.extend(payload)
            if len(payload) & 1:
                out.append(ord("\n"))
        return bytes(out)

    def test_pure_python_deb_extract_handles_odd_padding(self):
        with tempfile.TemporaryDirectory() as td:
            deb = os.path.join(td, "sample.deb")
            want = b"fake-tar-xz-payload-bytes"
            raw = self._build_ar([
                ("debian-binary", b"2.0\n"),
                ("control.tar.zst", b"12345"),
                ("data.tar.xz", want),
            ])
            with open(deb, "wb") as f:
                f.write(raw)
            out_path = plugin_main._extract_deb_data_tar(deb, td)
            self.assertEqual(os.path.basename(out_path), "data.tar.xz")
            with open(out_path, "rb") as f:
                self.assertEqual(f.read(), want)

    def test_find_system_lib_prefers_lib64_then_lib(self):
        with tempfile.TemporaryDirectory() as td:
            d64 = os.path.join(td, "lib64")
            d32 = os.path.join(td, "lib")
            os.makedirs(d64)
            os.makedirs(d32)
            p_arch = os.path.join(d32, "libncursesw.so.6")
            with open(p_arch, "wb") as f:
                f.write(b"x")
            self.assertEqual(plugin_main._find_system_lib(("libncursesw.so.6",), (d64, d32)), p_arch)
            p_fed = os.path.join(d64, "libncursesw.so.6")
            with open(p_fed, "wb") as f:
                f.write(b"y")
            self.assertEqual(plugin_main._find_system_lib(("libncursesw.so.6",), (d64, d32)), p_fed)

    def test_detect_npu_diagnostics(self):
        with tempfile.TemporaryDirectory() as td:
            accel = os.path.join(td, "accel")
            sys_accel = os.path.join(td, "sys_accel")
            pci = os.path.join(td, "pci")
            modp = os.path.join(td, "modprobe.d")
            mods = os.path.join(td, "modules")
            sysmod = os.path.join(td, "sys_amdxdna")
            fw = os.path.join(td, "fw_amdnpu")
            cmdline = os.path.join(td, "cmdline")
            os.makedirs(accel)
            os.makedirs(sys_accel)
            os.makedirs(pci)
            os.makedirs(modp)
            os.makedirs(mods)
            with open(cmdline, "w", encoding="utf-8") as f:
                f.write("BOOT_IMAGE=/vmlinuz quiet iommu=pt\n")

            def detect():
                return plugin_main._detect_npu(
                    accel, pci, (modp,), uid=1000,
                    cmdline_path=cmdline, modules_dir=mods,
                    sys_module_dir=sysmod, fw_dir=fw,
                    sys_accel_dir=sys_accel,
                )

            r = detect()
            self.assertFalse(r["has_dev"])
            self.assertEqual(r["status"], "not_found")

            d0 = os.path.join(pci, "0000:65:00.1")
            os.makedirs(d0)
            with open(os.path.join(d0, "vendor"), "w", encoding="utf-8") as f:
                f.write("0x1022\n")
            with open(os.path.join(d0, "device"), "w", encoding="utf-8") as f:
                f.write("0x1502\n")
            self.assertEqual(detect()["status"], "unsupported_xdna1")

            # XDNA 2 PCI present, kernel lacks amdxdna.ko (e.g. SteamOS 3.7 / kernel 6.11)
            with open(os.path.join(d0, "device"), "w", encoding="utf-8") as f:
                f.write("0x17f0\n")
            r = detect()
            self.assertEqual(r["status"], "kernel_missing")
            self.assertIn("SteamOS", r["hint"])

            # Kernel ships amdxdna.ko, but SteamOS boot flag sets amd_iommu=off
            ko_dir = os.path.join(mods, "kernel", "drivers", "accel", "amdxdna")
            os.makedirs(ko_dir)
            open(os.path.join(ko_dir, "amdxdna.ko.zst"), "wb").close()
            with open(cmdline, "w", encoding="utf-8") as f:
                f.write("log_buf_len=4M amd_iommu=off audit=0\n")
            r = detect()
            self.assertEqual(r["status"], "iommu_disabled")
            self.assertIn("amd_iommu=off", r["hint"])

            # IOMMU enabled, but /usr/lib/firmware/amdnpu/17f0_11 missing (e.g. bad Bazzite/Fedora fw)
            with open(cmdline, "w", encoding="utf-8") as f:
                f.write("log_buf_len=4M iommu=pt audit=0\n")
            r = detect()
            self.assertEqual(r["status"], "firmware_missing")
            self.assertIn("17f0_11", r["hint"])

            # Firmware present, generic probe failure
            os.makedirs(os.path.join(fw, "17f0_11"))
            open(os.path.join(fw, "17f0_11", "npu.sbin.zst"), "wb").close()
            r = detect()
            self.assertEqual(r["status"], "driver_missing")
            self.assertIn("1022:17f0", r["hint"])

            # Blacklisted in /etc/modprobe.d/amdxdna.conf
            bl = os.path.join(modp, "amdxdna.conf")
            with open(bl, "w", encoding="utf-8") as f:
                f.write("blacklist amdxdna\ninstall amdxdna /usr/bin/false\n")
            r = detect()
            self.assertEqual(r["status"], "blacklisted")
            self.assertIn("amdxdna.conf", r["hint"])

            # Device node exists and writable -> ok
            dev = os.path.join(accel, "accel0")
            open(dev, "wb").close()
            os.chmod(dev, 0o666)
            r = detect()
            self.assertTrue(r["has_dev"])
            self.assertEqual(r["status"], "ok")

            # XDNA 1 PCI + /dev/accel/accel0 MUST report unsupported_xdna1 (never ok!)
            with open(os.path.join(d0, "device"), "w", encoding="utf-8") as f:
                f.write("0x1502\n")
            r = detect()
            self.assertFalse(r["has_dev"])
            self.assertEqual(r["status"], "unsupported_xdna1")

            # Intel VPU PCI (8086:7d1d) + /dev/accel/accel0 MUST report not_found (never ok!)
            with open(os.path.join(d0, "vendor"), "w", encoding="utf-8") as f:
                f.write("0x8086\n")
            with open(os.path.join(d0, "device"), "w", encoding="utf-8") as f:
                f.write("0x7d1d\n")
            r = detect()
            self.assertFalse(r["has_dev"])
            self.assertEqual(r["status"], "not_found")

            # Populated /sys/class/accel: Intel VPU on accel0 + AMD XDNA 2 on accel1 -> selects accel1!
            dev1 = os.path.join(accel, "accel1")
            open(dev1, "wb").close()
            os.chmod(dev1, 0o666)
            os.makedirs(os.path.join(sys_accel, "accel0", "device"))
            with open(os.path.join(sys_accel, "accel0", "device", "vendor"), "w", encoding="utf-8") as f:
                f.write("0x8086\n")
            with open(os.path.join(sys_accel, "accel0", "device", "device"), "w", encoding="utf-8") as f:
                f.write("0x7d1d\n")
            os.makedirs(os.path.join(sys_accel, "accel1", "device"))
            with open(os.path.join(sys_accel, "accel1", "device", "vendor"), "w", encoding="utf-8") as f:
                f.write("0x1022\n")
            with open(os.path.join(sys_accel, "accel1", "device", "device"), "w", encoding="utf-8") as f:
                f.write("0x17f0\n")
            r = detect()
            self.assertTrue(r["has_dev"])
            self.assertEqual(r["status"], "ok")
            self.assertEqual(r["dev"], dev1)

    def test_strix_halo_firmware_glob(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(plugin_main._has_amdnpu_firmware(td))
            os.makedirs(os.path.join(td, "17f0_20"))
            open(os.path.join(td, "17f0_20", "npu.sbin.zst"), "wb").close()
            self.assertTrue(plugin_main._has_amdnpu_firmware(td))

    def test_posix_acl_uaccess_parser(self):
        def build_acl(entries):
            buf = bytearray(struct.pack("<I", 2))
            for tag, perm, eid in entries:
                buf.extend(struct.pack("<HHI", tag, perm, eid))
            return bytes(buf)

        # systemd-logind uaccess: ACL_USER(uid=1000, rw-) + ACL_MASK(rw-) + ACL_OTHER(---)
        acl_allow = build_acl([
            (0x01, 0o6, 0xFFFFFFFF),
            (0x02, 0o6, 1000),
            (0x04, 0o6, 0xFFFFFFFF),
            (0x10, 0o6, 0xFFFFFFFF),
            (0x20, 0o0, 0xFFFFFFFF),
        ])
        self.assertTrue(plugin_main._parse_posix_acl_rw(acl_allow, 1000, {1000}, 990))
        self.assertFalse(plugin_main._parse_posix_acl_rw(acl_allow, 1001, {1001}, 990))

        # ACL_MASK restricting write denies ACL_USER
        acl_masked = build_acl([
            (0x01, 0o6, 0xFFFFFFFF),
            (0x02, 0o6, 1000),
            (0x10, 0o4, 0xFFFFFFFF),
            (0x20, 0o0, 0xFFFFFFFF),
        ])
        self.assertFalse(plugin_main._parse_posix_acl_rw(acl_masked, 1000, {1000}, 990))

    def test_user_can_rw_device_falls_through_when_os_access_false(self):
        # Decky Loader drops to uid=1000 WITHOUT initgroups(), so os.access() returns False
        # for root:render 0660 devices even when the user is in the `render` group in /etc/group!
        with tempfile.TemporaryDirectory() as td:
            dev = os.path.join(td, "accel0")
            open(dev, "wb").close()
            fake_st = os.stat_result((0o020660, 1, 1, 1, 0, 990, 0, 0, 0, 0))
            fake_pw = types.SimpleNamespace(pw_name="deck", pw_gid=1000)
            fake_gr = types.SimpleNamespace(gr_name="render", gr_gid=990, gr_mem=["deck"])
            with (
                mock.patch("os.getuid", return_value=1000),
                mock.patch("os.access", return_value=False),
                mock.patch("os.stat", return_value=fake_st),
                mock.patch("pwd.getpwuid", return_value=fake_pw),
                mock.patch("grp.getgrall", return_value=[fake_gr]),
                mock.patch("os.getxattr", side_effect=OSError("no xattr")),
            ):
                self.assertTrue(plugin_main._user_can_rw_device(dev, uid=None))

    def test_parse_systemd_show_reversed_dbus_order(self):
        # systemd emits ActiveState (Unit interface) BEFORE MainPID (Service interface)
        props = plugin_main._parse_systemd_show_props("ActiveState=active\nMainPID=4242\n")
        self.assertEqual(props["ActiveState"], "active")
        self.assertEqual(props["MainPID"], "4242")

    def test_deb_span_and_tar_comp_flags(self):
        with tempfile.TemporaryDirectory() as td:
            deb = os.path.join(td, "sample.deb")
            payload = b"hello-tar-payload"
            raw = self._build_ar([("debian-binary", b"2.0\n"), ("data.tar.zst", payload)])
            with open(deb, "wb") as f:
                f.write(raw)
            name, off, sz = plugin_main._find_deb_data_tar_span(deb)
            self.assertEqual(name, "data.tar.zst")
            self.assertEqual(sz, len(payload))
            with open(deb, "rb") as f:
                f.seek(off)
                self.assertEqual(f.read(sz), payload)
            self.assertEqual(plugin_main._tar_comp_flags("data.tar.zst"), ("--zstd",))
            self.assertEqual(plugin_main._tar_comp_flags("data.tar.xz"), ("-J",))
            self.assertEqual(plugin_main._tar_comp_flags("data.tar.gz"), ("-z",))

    def test_autostart_allowed_during_bench_and_benching_exposed(self):
        with tempfile.TemporaryDirectory() as td:
            orig_settings = plugin_main.SETTINGS_PATH
            orig_cfg_dir = plugin_main.CONFIG_DIR
            orig_cfg_path = plugin_main.CONFIG_PATH
            try:
                plugin_main.SETTINGS_PATH = os.path.join(td, "settings.json")
                plugin_main.CONFIG_DIR = td
                plugin_main.CONFIG_PATH = os.path.join(td, "config.ini")
                plugin = plugin_main.Plugin()
                plugin._benching = True
                st = asyncio.run(plugin.daemon_control("autostart_off", None))
                self.assertTrue(st["benching"])
                self.assertFalse(st["daemon"]["autostart"])
            finally:
                plugin_main.SETTINGS_PATH = orig_settings
                plugin_main.CONFIG_DIR = orig_cfg_dir
                plugin_main.CONFIG_PATH = orig_cfg_path

    def test_user_can_rw_device_dac_group_precedence(self):
        # Linux generic_permission(): owning group bits (0o000) override other bits (0o006)
        with tempfile.TemporaryDirectory() as td:
            dev = os.path.join(td, "accel0")
            open(dev, "wb").close()
            fake_st = os.stat_result((0o020606, 1, 1, 1, 0, 990, 0, 0, 0, 0))
            fake_pw = types.SimpleNamespace(pw_name="deck", pw_gid=1000)
            fake_gr = types.SimpleNamespace(gr_name="render", gr_gid=990, gr_mem=["deck"])
            with (
                mock.patch("os.getuid", return_value=1000),
                mock.patch("os.access", return_value=False),
                mock.patch("os.stat", return_value=fake_st),
                mock.patch("pwd.getpwuid", return_value=fake_pw),
                mock.patch("grp.getgrall", return_value=[fake_gr]),
                mock.patch("os.getxattr", side_effect=OSError("no xattr")),
            ):
                self.assertFalse(plugin_main._user_can_rw_device(dev, uid=None))

    def test_run_bench_clears_benching_if_daemon_restart_raises(self):
        plugin = plugin_main.Plugin()
        fake_proc = mock.MagicMock()
        fake_proc.returncode = 0
        fake_proc.communicate = mock.AsyncMock(return_value=(b"XDNA-VFI: 1.9 ms\n", b""))
        with (
            mock.patch("os.path.isfile", return_value=True),
            mock.patch.object(plugin, "_has_runtime", return_value=True),
            mock.patch.object(plugin, "_has_npu_models", return_value=True),
            mock.patch.object(plugin, "_has_xdna_model", return_value=True),
            mock.patch.object(plugin, "_daemon_running", return_value=(True, 1234)),
            mock.patch.object(plugin, "_stop_daemon_sync"),
            mock.patch.object(plugin, "_start_daemon_sync", side_effect=PermissionError("log denied")),
            mock.patch.object(plugin, "_build_state", return_value={"benching": False}),
            mock.patch("os.path.exists", return_value=False),
            mock.patch("asyncio.create_subprocess_exec", new=mock.AsyncMock(return_value=fake_proc)),
        ):
            asyncio.run(plugin.run_bench(None))
            self.assertFalse(plugin._benching)
            self.assertEqual(plugin._bench_result, "XDNA-VFI: 1.9 ms")

    def test_read_proc_memlock_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            def write_limits(pid, val):
                pdir = os.path.join(td, str(pid))
                os.makedirs(pdir, exist_ok=True)
                with open(os.path.join(pdir, "limits"), "w", encoding="utf-8") as f:
                    f.write("Limit                     Soft Limit           Hard Limit           Units\n")
                    f.write(f"Max locked memory         {val:<20} {val:<20} bytes\n")

            write_limits(100, "unlimited")
            write_limits(101, "8388608")
            write_limits(102, "65536")
            write_limits(103, "2147483648")

            self.assertIsNone(plugin_main._read_proc_memlock_bytes(100, td))
            self.assertEqual(plugin_main._read_proc_memlock_bytes(101, td), 8388608)
            self.assertEqual(plugin_main._read_proc_memlock_bytes(102, td), 65536)
            self.assertEqual(plugin_main._read_proc_memlock_bytes(103, td), 2147483648)
            self.assertIsNone(plugin_main._read_proc_memlock_bytes(999, td))
            self.assertIsNone(plugin_main._read_proc_memlock_bytes(0, td))
            self.assertIsNone(plugin_main._read_proc_memlock_bytes(None, td))

    def test_build_state_warns_on_low_daemon_memlock(self):
        plugin = plugin_main.Plugin()
        ok_npu = {"has_dev": True, "dev": "/dev/accel/accel0", "status": "ok", "hint": ""}
        with (
            mock.patch.object(plugin, "_daemon_running", return_value=(True, 4321)),
            mock.patch.object(plugin_main, "_detect_npu", return_value=ok_npu),
            mock.patch.object(plugin, "_has_runtime", return_value=True),
            mock.patch.object(plugin, "_has_xdna_model", return_value=True),
            mock.patch.object(plugin, "_has_sr_model", return_value=True),
            mock.patch.object(plugin, "_has_omni_model", return_value=True),
            mock.patch.object(plugin, "_read_stats", return_value={"state": "idle"}),
            mock.patch.object(plugin, "_read_layer_stats", return_value={}),
        ):
            with mock.patch.object(plugin_main, "_read_proc_memlock_bytes", return_value=8 * 1024 * 1024):
                st_low = plugin._build_state(None)
                self.assertIn("8 MB", st_low["runtime"]["npu_hint"])
                self.assertIn("90-ally-fg-memlock.conf", st_low["runtime"]["npu_hint"])

            with mock.patch.object(plugin_main, "_read_proc_memlock_bytes", return_value=64 * 1024):
                st_kb = plugin._build_state(None)
                self.assertIn("64 KB", st_kb["runtime"]["npu_hint"])

            with mock.patch.object(plugin_main, "_read_proc_memlock_bytes", return_value=None):
                st_ok = plugin._build_state(None)
                self.assertEqual(st_ok["runtime"]["npu_hint"], "")

            with mock.patch.object(plugin_main, "_read_proc_memlock_bytes", return_value=128 * 1024 * 1024):
                st_ok2 = plugin._build_state(None)
                self.assertEqual(st_ok2["runtime"]["npu_hint"], "")

    def test_omni_2x_model_sync_and_state(self):
        with tempfile.TemporaryDirectory() as td:
            pdir = os.path.join(td, "plugin")
            mdir = os.path.join(td, "share_models")
            os.makedirs(os.path.join(pdir, "models"), exist_ok=True)
            os.makedirs(os.path.join(pdir, "bin"), exist_ok=True)
            os.makedirs(mdir, exist_ok=True)
            src_2x = os.path.join(pdir, "models", plugin_main.OMNI_2X_MODEL_FILE)
            with open(src_2x, "wb") as f:
                f.write(b"fake-omni-2x-onnx")

            plugin = plugin_main.Plugin()
            ok_npu = {"has_dev": True, "dev": "/dev/accel/accel0", "status": "ok", "hint": ""}
            with (
                mock.patch.object(plugin_main, "PLUGIN_DIR", pdir),
                mock.patch.object(plugin_main, "BIN_DIR", os.path.join(pdir, "bin")),
                mock.patch.object(plugin_main, "MODELS_DIR", mdir),
                mock.patch.object(plugin_main, "CONFIG_DIR", os.path.join(td, "cfg")),
                mock.patch.object(plugin_main, "CONFIG_PATH", os.path.join(td, "cfg", "config.ini")),
                mock.patch.object(plugin_main, "RUNTIME_LIB_DIR", os.path.join(td, "rt_lib")),
                mock.patch.object(plugin_main, "_detect_npu", return_value=ok_npu),
                mock.patch.object(plugin, "_daemon_running", return_value=(False, 0)),
                mock.patch.object(plugin, "_has_runtime", return_value=True),
                mock.patch.object(plugin, "_read_stats", return_value={}),
                mock.patch.object(plugin, "_read_layer_stats", return_value={}),
            ):
                self.assertFalse(plugin._has_omni_2x_model())
                plugin._sync_bundled_assets()
                self.assertTrue(plugin._has_omni_2x_model())
                self.assertTrue(plugin._has_npu_models())
                st = plugin._build_state(None)
                self.assertTrue(st["runtime"]["has_omni_2x_model"])
                self.assertTrue(st["runtime"]["ready"])

    def test_omni_1440p_model_sync_and_target_config(self):
        with tempfile.TemporaryDirectory() as td:
            pdir = os.path.join(td, "plugin")
            mdir = os.path.join(td, "share_models")
            os.makedirs(os.path.join(pdir, "models"), exist_ok=True)
            os.makedirs(os.path.join(pdir, "bin"), exist_ok=True)
            os.makedirs(mdir, exist_ok=True)
            src_1440 = os.path.join(pdir, "models", plugin_main.OMNI_1440P_MODEL_FILE)
            with open(src_1440, "wb") as f:
                f.write(b"fake-omni-1440p-onnx")

            plugin = plugin_main.Plugin()
            ok_npu = {"has_dev": True, "dev": "/dev/accel/accel0", "status": "ok", "hint": ""}
            with (
                mock.patch.object(plugin_main, "PLUGIN_DIR", pdir),
                mock.patch.object(plugin_main, "BIN_DIR", os.path.join(pdir, "bin")),
                mock.patch.object(plugin_main, "MODELS_DIR", mdir),
                mock.patch.object(plugin_main, "CONFIG_DIR", os.path.join(td, "cfg")),
                mock.patch.object(plugin_main, "CONFIG_PATH", os.path.join(td, "cfg", "config.ini")),
                mock.patch.object(plugin_main, "RUNTIME_LIB_DIR", os.path.join(td, "rt_lib")),
                mock.patch.object(plugin_main, "_detect_npu", return_value=ok_npu),
                mock.patch.object(plugin, "_daemon_running", return_value=(False, 0)),
                mock.patch.object(plugin, "_has_runtime", return_value=True),
                mock.patch.object(plugin, "_read_stats", return_value={}),
                mock.patch.object(plugin, "_read_layer_stats", return_value={}),
            ):
                self.assertFalse(plugin._has_omni_1440p_model())
                plugin._sync_bundled_assets()
                self.assertTrue(plugin._has_omni_1440p_model())
                self.assertTrue(plugin._has_npu_models())
                st = plugin._build_state(None)
                self.assertTrue(st["runtime"]["has_omni_1440p_model"])
                self.assertTrue(st["runtime"]["ready"])

                # Round-trip upscale_target = 1440p in per-game config
                gcfg, apps = plugin_main._read_all_configs()
                plugin_main._apply_patch(apps.setdefault("12345", {}), {"upscale_enabled": True, "upscale_target": "1440p"})
                plugin_main._write_all_configs(gcfg, apps)
                st_g = plugin._build_state("12345")
                self.assertEqual(st_g["config"]["upscale_target"], "1440p")
                self.assertEqual(st_g["global_config"]["upscale_target"], "auto")

    def test_detect_npu_revision_aware_and_cmdline_blacklist(self):
        with tempfile.TemporaryDirectory() as td:
            accel = os.path.join(td, "accel")
            sys_accel = os.path.join(td, "sys_accel")
            pci = os.path.join(td, "pci")
            modp = os.path.join(td, "modprobe.d")
            mods = os.path.join(td, "modules")
            sysmod = os.path.join(td, "sys_amdxdna")
            fw = os.path.join(td, "fw_amdnpu")
            cmdline = os.path.join(td, "cmdline")
            os.makedirs(accel)
            os.makedirs(sys_accel)
            os.makedirs(modp)
            os.makedirs(os.path.join(mods, "kernel", "drivers", "accel", "amdxdna"))
            open(os.path.join(mods, "kernel", "drivers", "accel", "amdxdna", "amdxdna.ko.zst"), "wb").close()
            d0 = os.path.join(pci, "0000:65:00.1")
            os.makedirs(d0)
            with open(os.path.join(d0, "vendor"), "w", encoding="utf-8") as f:
                f.write("0x1022\n")
            with open(os.path.join(d0, "device"), "w", encoding="utf-8") as f:
                f.write("0x17f0\n")
            with open(os.path.join(d0, "revision"), "w", encoding="utf-8") as f:
                f.write("0x20\n")

            # cmdline modprobe.blacklist=amdxdna must be caught
            with open(cmdline, "w", encoding="utf-8") as f:
                f.write("quiet modprobe.blacklist=nouveau,amdxdna iommu=pt\n")
            r = plugin_main._detect_npu(accel, pci, (modp,), uid=1000, cmdline_path=cmdline,
                                        modules_dir=mods, sys_module_dir=sysmod, fw_dir=fw, sys_accel_dir=sys_accel)
            self.assertEqual(r["status"], "blacklisted")
            self.assertIn("modprobe.blacklist", r["hint"])

            # Clear cmdline blacklist; only 17f0_11 firmware exists, NOT 17f0_20 -> firmware_missing!
            with open(cmdline, "w", encoding="utf-8") as f:
                f.write("quiet iommu=pt\n")
            os.makedirs(os.path.join(fw, "17f0_11"))
            open(os.path.join(fw, "17f0_11", "npu.sbin.zst"), "wb").close()
            r = plugin_main._detect_npu(accel, pci, (modp,), uid=1000, cmdline_path=cmdline,
                                        modules_dir=mods, sys_module_dir=sysmod, fw_dir=fw, sys_accel_dir=sys_accel)
            self.assertEqual(r["status"], "firmware_missing")
            self.assertIn("17f0_20", r["hint"])

            # Installing matching 17f0_20 firmware clears firmware_missing
            os.makedirs(os.path.join(fw, "17f0_20"))
            open(os.path.join(fw, "17f0_20", "npu.sbin.zst"), "wb").close()
            r = plugin_main._detect_npu(accel, pci, (modp,), uid=1000, cmdline_path=cmdline,
                                        modules_dir=mods, sys_module_dir=sysmod, fw_dir=fw, sys_accel_dir=sys_accel)
            self.assertEqual(r["status"], "driver_missing")

    def test_safe_extract_zip_blocks_zip_slip(self):
        with tempfile.TemporaryDirectory() as td:
            zpath = os.path.join(td, "evil.zip")
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("../../escaped.txt", "boom")
            with self.assertRaises(RuntimeError):
                plugin_main._safe_extract_zip(zpath, os.path.join(td, "out"))
            zdot = os.path.join(td, "dot.zip")
            with zipfile.ZipFile(zdot, "w") as zf:
                zf.writestr(".", "not-a-dir")
            with self.assertRaises(RuntimeError):
                plugin_main._safe_extract_zip(zdot, os.path.join(td, "out2"))

    def test_pid_is_npud_matches_argv0_basename_only(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "1001"))
            with open(os.path.join(td, "1001", "cmdline"), "wb") as f:
                f.write(b"/home/deck/.local/share/ally-fg/bin/ally-fg-npud\0--base\0/tmp\0")
            os.makedirs(os.path.join(td, "1002"))
            with open(os.path.join(td, "1002", "cmdline"), "wb") as f:
                f.write(b"/usr/bin/tail\0-f\0/home/deck/.local/share/ally-fg/ally-fg-npud.log\0")
            self.assertTrue(plugin_main._pid_is_npud(1001, proc_root=td))
            self.assertFalse(plugin_main._pid_is_npud(1002, proc_root=td))
            self.assertFalse(plugin_main._pid_is_npud(9999, proc_root=td))

    def test_cmdline_blacklists_module_and_rd_driver_forms(self):
        with tempfile.TemporaryDirectory() as td:
            for tok in ("module_blacklist=amdxdna", "rd.driver.blacklist=nouveau,amdxdna"):
                p = os.path.join(td, "cmdline")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(f"quiet {tok} iommu=pt\n")
                self.assertEqual(plugin_main._cmdline_blacklists_amdxdna(p), tok)

    def test_prune_stale_vaip_cache_keeps_current_and_unrelated(self):
        with tempfile.TemporaryDirectory() as td:
            share_dir = os.path.join(td, "share")
            models_dir = os.path.join(share_dir, "models")
            cache_dir = os.path.join(share_dir, "cache")
            os.makedirs(models_dir)
            os.makedirs(cache_dir)
            mpath = os.path.join(models_dir, plugin_main.OMNI_MODEL_FILE)
            with open(mpath, "wb") as f:
                f.write(b"v3-onnx-model-bytes")
            h = plugin_main._fnv1a_64_file(mpath)
            keep_dir = os.path.join(cache_dir, f"xdna_omni_v1_o3_{h}")
            stale_dir = os.path.join(cache_dir, "xdna_omni_v1_o3_0000000000000000")
            unrelated_dir = os.path.join(cache_dir, "custom_user_cache")
            os.makedirs(keep_dir)
            os.makedirs(stale_dir)
            os.makedirs(unrelated_dir)
            open(os.path.join(keep_dir, "cache.bin"), "wb").close()
            open(os.path.join(stale_dir, "cache.bin"), "wb").close()
            open(os.path.join(unrelated_dir, "keep.txt"), "wb").close()

            plugin = plugin_main.Plugin()
            with (
                mock.patch.object(plugin_main, "SHARE_DIR", share_dir),
                mock.patch.object(plugin_main, "MODELS_DIR", models_dir),
            ):
                plugin._prune_stale_vaip_cache()
            self.assertTrue(os.path.isdir(keep_dir))
            self.assertFalse(os.path.exists(stale_dir))
            self.assertTrue(os.path.isdir(unrelated_dir))

    def test_main_restarts_running_daemon_on_upgrade_even_when_autostart_off(self):
        with tempfile.TemporaryDirectory() as td:
            settings_p = os.path.join(td, "settings.json")
            with open(settings_p, "w", encoding="utf-8") as f:
                json.dump({"autostart": False, "idle_unload_sec": 30}, f)
            plugin = plugin_main.Plugin()
            stop_m = mock.MagicMock()
            start_m = mock.MagicMock(return_value=(True, 5678))
            with (
                mock.patch.object(plugin_main, "SETTINGS_PATH", settings_p),
                mock.patch.object(plugin, "_sync_bundled_assets", return_value={"daemon_changed": True, "models_changed": False, "layer_changed": False}),
                mock.patch.object(plugin, "_daemon_running", return_value=(True, 1234)),
                mock.patch.object(plugin, "_has_runtime", return_value=True),
                mock.patch.object(plugin, "_has_npu_models", return_value=True),
                mock.patch.object(plugin, "_stop_daemon_sync", stop_m),
                mock.patch.object(plugin, "_start_daemon_sync", start_m),
                mock.patch("os.path.isdir", return_value=False),
            ):
                async def run():
                    await plugin._main()
                    if plugin._autostart_task:
                        await plugin._autostart_task
                asyncio.run(run())
            stop_m.assert_called_once()
            start_m.assert_called_once()

    def test_run_bench_routes_omni2x_from_active_layer_stats(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_dir = os.path.join(td, "cfg")
            os.makedirs(cfg_dir)
            cfg_path = os.path.join(cfg_dir, "config.ini")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("[global]\nenabled = 1\nupscale_enabled = 1\nupscale_target = auto\n")
            plugin = plugin_main.Plugin()
            fake_proc = mock.MagicMock()
            fake_proc.returncode = 0
            fake_proc.communicate = mock.AsyncMock(return_value=(b"BENCH XDNA-Omni Performance: 6.2 ms\n", b""))
            exec_mock = mock.AsyncMock(return_value=fake_proc)
            with (
                mock.patch.object(plugin_main, "CONFIG_DIR", cfg_dir),
                mock.patch.object(plugin_main, "CONFIG_PATH", cfg_path),
                mock.patch("os.path.isfile", return_value=True),
                mock.patch("os.path.exists", return_value=False),
                mock.patch.object(plugin, "_has_runtime", return_value=True),
                mock.patch.object(plugin, "_has_npu_models", return_value=True),
                mock.patch.object(plugin, "_has_omni_2x_model", return_value=True),
                mock.patch.object(plugin, "_has_omni_model", return_value=True),
                mock.patch.object(plugin, "_read_layer_stats", return_value={"sr_backend": "xdna_omni_2x", "lr_h": 540}),
                mock.patch.object(plugin, "_daemon_running", return_value=(False, 0)),
                mock.patch.object(plugin, "_build_state", return_value={"benching": False}),
                mock.patch("asyncio.create_subprocess_exec", new=exec_mock),
            ):
                asyncio.run(plugin.run_bench(None))
            cmd_args = exec_mock.call_args.args
            self.assertIn("--model", cmd_args)
            self.assertEqual(cmd_args[cmd_args.index("--model") + 1], "omni2x")

    def test_install_runtime_respects_unloading_and_drains_io_before_rmtree(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. install_runtime() refuses to spawn while _unloading is True
            plugin_u = plugin_main.Plugin()
            plugin_u._unloading = True
            with mock.patch.object(plugin_u, "_build_state", return_value={"runtime": {"installing": False}}):
                asyncio.run(plugin_u.install_runtime(None))
            self.assertIsNone(plugin_u._install_task)
            self.assertFalse(plugin_u._install_state["installing"])

            # 2. Cancelling _do_install_runtime() mid-extract waits for worker thread BEFORE rmtree
            plugin = plugin_main.Plugin()
            events = []
            entered = plugin_main.threading.Event()
            orig_rmtree = shutil.rmtree

            def fake_extract_zip(zip_path, dst_dir, cancel_event=None):
                events.append("worker_enter")
                entered.set()
                # Wait briefly until cancel_event fires, then sleep 50ms to verify rmtree waits!
                cancel_event.wait(timeout=2.0)
                time.sleep(0.05)
                events.append("worker_exit")
                raise RuntimeError("Installation cancelled")

            def tracked_rmtree(path, ignore_errors=False):
                events.append("rmtree_enter")
                return orig_rmtree(path, ignore_errors=ignore_errors)

            fake_curl = mock.MagicMock()
            fake_curl.returncode = 0
            fake_curl.communicate = mock.AsyncMock(return_value=(b"", b""))

            async def run_cancel():
                with (
                    mock.patch.object(plugin_main, "USER_HOME", td),
                    mock.patch.object(plugin_main, "RUNTIME_LIB_DIR", os.path.join(td, "rt_lib")),
                    mock.patch.object(plugin_main, "MODELS_DIR", os.path.join(td, "models")),
                    mock.patch.object(plugin_main, "_safe_extract_zip", side_effect=fake_extract_zip),
                    mock.patch.object(shutil, "disk_usage", return_value=types.SimpleNamespace(free=10_000_000_000)),
                    mock.patch.object(shutil, "rmtree", side_effect=tracked_rmtree),
                    mock.patch("asyncio.create_subprocess_exec", new=mock.AsyncMock(return_value=fake_curl)),
                ):
                    task = asyncio.create_task(plugin._do_install_runtime())
                    while not entered.is_set():
                        await asyncio.sleep(0.01)
                    plugin._unloading = True
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

            asyncio.run(run_cancel())
            self.assertIn("worker_exit", events)
            self.assertIn("rmtree_enter", events)
            self.assertLess(events.index("worker_exit"), events.index("rmtree_enter"))


class TestUiStatusSummary(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node CLI not installed")
    def test_status_summary_logic_in_node(self):
        idx_path = os.path.join(ROOT, "plugin", "dist", "index.js")
        js = f"""
const fs = require("fs");
const assert = require("assert");
const src = fs.readFileSync({json.dumps(idx_path)}, "utf8");
const m = src.match(/function statusSummary\\([\\s\\S]*?\\n\\}}/);
assert(m, "statusSummary not found");
const statusSummary = new Function("return (" + m[0] + ")")();

// 1. NPU/runtime/daemon errors MUST take priority over srWaitingRes
assert.strictEqual(
  statusSummary({{
    runtime: {{ has_npu_dev: true, npu_status: "permission", ready: false }},
    config: {{ upscale_enabled: true, upscale_target: "auto" }},
    layer_stats: {{ sr_active: false, lr_w: 1920, lr_h: 1080 }},
    daemon: {{ running: false }},
    stats: {{}},
  }}, {{ id: "1" }}, false),
  "NPU permission denied"
);
assert.strictEqual(
  statusSummary({{
    runtime: {{ has_npu_dev: true, npu_status: "ok", ready: true }},
    config: {{ upscale_enabled: true, upscale_target: "auto" }},
    layer_stats: {{ sr_active: false, lr_w: 1920, lr_h: 1080 }},
    daemon: {{ running: false }},
    stats: {{}},
  }}, {{ id: "1" }}, false),
  "Daemon stopped"
);

// 2. srWaitingRes distinguishes resolution too high vs SR pending at lower res
assert.ok(
  statusSummary({{
    runtime: {{ has_npu_dev: true, npu_status: "ok", ready: true, has_omni_2x_model: true }},
    config: {{ upscale_enabled: true, upscale_target: "auto" }},
    layer_stats: {{ sr_active: false, lr_w: 1920, lr_h: 1080 }},
    daemon: {{ running: true }},
    stats: {{}},
  }}, {{ id: "1" }}, false).includes("Waiting: game is 1920×1080")
);
assert.ok(
  statusSummary({{
    runtime: {{ has_npu_dev: true, npu_status: "ok", ready: true, has_omni_2x_model: true }},
    config: {{ upscale_enabled: true, upscale_target: "auto" }},
    layer_stats: {{ sr_active: false, lr_w: 1280, lr_h: 720 }},
    daemon: {{ running: true }},
    stats: {{}},
  }}, {{ id: "1" }}, false).includes("SR pending")
);

// 3. No dangling dot when npu_ms is 0 in active SR+FG
const noDot = statusSummary({{
  runtime: {{ has_npu_dev: true, npu_status: "ok", ready: true }},
  config: {{ upscale_enabled: true, enabled: true }},
  layer_stats: {{ sr_active: true, lr_h: 720, hr_h: 1080 }},
  daemon: {{ running: true }},
  stats: {{ state: "active", app: "game", fg_active: true, model: "xdna_vfi", real_fps: 45, out_fps: 90, npu_ms: 0 }},
}}, {{ id: "1" }}, false);
assert(!noDot.endsWith("·") && !noDot.endsWith("· "), "Dangling separator: " + noDot);

// 4. SR-only Omni Quality label
assert.strictEqual(
  statusSummary({{
    runtime: {{ has_npu_dev: true, npu_status: "ok", ready: true }},
    config: {{ upscale_enabled: true, enabled: false }},
    layer_stats: {{ sr_active: true, lr_h: 720, hr_h: 1080, sr_backend: "xdna_omni", sr_npu_ms: 8.5, out_fps: 60 }},
    daemon: {{ running: true }},
    stats: {{}},
  }}, {{ id: "1" }}, false),
  "720p→1080p · 60 FPS · 8.5ms Omni"
);

// 5. Active SR in daemon stats without layer_stats must NOT say Off (passthrough)
assert.strictEqual(
  statusSummary({{
    runtime: {{ has_npu_dev: true, npu_status: "ok", ready: true }},
    config: {{ upscale_enabled: true, enabled: false }},
    layer_stats: {{}},
    daemon: {{ running: true }},
    stats: {{ state: "active", app: "game", fg_active: false, sr_active: true }},
  }}, {{ id: "1" }}, false),
  "NPU Upscaling active"
);

// 6. Explicit layer_stats.sr_backend === "catmull_rcas" overrides stale daemon stats.model === "xdna_omni"
assert.strictEqual(
  statusSummary({{
    runtime: {{ has_npu_dev: true, npu_status: "ok", ready: true }},
    config: {{ upscale_enabled: true, enabled: true }},
    layer_stats: {{ sr_active: true, lr_h: 720, hr_h: 1080, sr_backend: "catmull_rcas" }},
    daemon: {{ running: true }},
    stats: {{ state: "active", app: "game", fg_active: true, model: "xdna_omni", real_fps: 45, out_fps: 90, npu_ms: 4.0 }},
  }}, {{ id: "1" }}, false),
  "720p→1080p · 45→90 FPS · 4.0ms Spatial"
);
console.log("JS statusSummary tests passed");
"""
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, f"node failed:\nstdout={r.stdout}\nstderr={r.stderr}")


class TestSteamOsNpuScript(unittest.TestCase):
    @unittest.skipUnless(os.geteuid() == 0, "requires root to exercise enable-steamos-npu.sh without weakening root check")
    def test_apply_revert_and_rollback(self):
        script = os.path.join(ROOT, "tools", "enable-steamos-npu.sh")
        krel = os.uname().release
        with tempfile.TemporaryDirectory() as td:
            root = os.path.join(td, "sysroot")
            fake_bin = os.path.join(td, "bin")
            ro_log = os.path.join(td, "ro.log")
            os.makedirs(fake_bin)
            os.makedirs(os.path.join(root, "sys", "bus", "pci", "devices", "0000:65:00.1"))
            with open(os.path.join(root, "sys", "bus", "pci", "devices", "0000:65:00.1", "vendor"), "w") as f:
                f.write("0x1022\n")
            with open(os.path.join(root, "sys", "bus", "pci", "devices", "0000:65:00.1", "device"), "w") as f:
                f.write("0x17f0\n")
            os.makedirs(os.path.join(root, "lib", "modules", krel, "kernel", "drivers", "accel", "amdxdna"))
            open(os.path.join(root, "lib", "modules", krel, "kernel", "drivers", "accel", "amdxdna", "amdxdna.ko.zst"), "wb").close()
            os.makedirs(os.path.join(root, "usr", "lib", "firmware", "amdnpu", "17f0_11"))
            open(os.path.join(root, "usr", "lib", "firmware", "amdnpu", "17f0_11", "npu.sbin.zst"), "wb").close()

            os.makedirs(os.path.join(root, "etc", "default"))
            os.makedirs(os.path.join(root, "etc", "modprobe.d"))
            os.makedirs(os.path.join(root, "efi", "EFI", "steamos"))
            os.makedirs(os.path.join(root, "boot", "grub"))

            grub_steamos = os.path.join(root, "etc", "default", "grub-steamos")
            orig_grub = 'GRUB_CMDLINE_LINUX_DEFAULT="loglevel=3 quiet amd_iommu=off"\n'
            with open(grub_steamos, "w") as f:
                f.write(orig_grub)

            bl_file = os.path.join(root, "etc", "modprobe.d", "amdxdna.conf")
            orig_bl = "blacklist amdxdna\ninstall amdxdna /usr/bin/false\n"
            with open(bl_file, "w") as f:
                f.write(orig_bl)

            # Small EFI configfile pointer stub that MUST NEVER be overwritten!
            efi_stub = os.path.join(root, "efi", "EFI", "steamos", "grub.cfg")
            orig_stub = "search --no-floppy --set=root\nconfigfile ($root)/boot/grub/grub.cfg\n"
            with open(efi_stub, "w") as f:
                f.write(orig_stub)

            # Fake steamos-readonly + grub-mkconfig + trap update-grub (must NEVER run when ROOT is set!)
            ro_bin = os.path.join(fake_bin, "steamos-readonly")
            with open(ro_bin, "w") as f:
                f.write(
                    "#!/usr/bin/env bash\n"
                    f"echo \"$1\" >> {ro_log}\n"
                    "if [[ \"$1\" == \"status\" ]]; then echo enabled; fi\n"
                )
            os.chmod(ro_bin, 0o755)

            upd_bin = os.path.join(fake_bin, "update-grub")
            with open(upd_bin, "w") as f:
                f.write("#!/usr/bin/env bash\necho 'update-grub must not run when ROOT is set!' >&2\nexit 99\n")
            os.chmod(upd_bin, 0o755)

            mkcfg_bin = os.path.join(fake_bin, "grub-mkconfig")
            with open(mkcfg_bin, "w") as f:
                f.write(
                    "#!/usr/bin/env bash\n"
                    "if [[ \"${FAIL_GRUB:-0}\" == \"1\" ]]; then exit 1; fi\n"
                    "out=\"\"; while [[ $# -gt 0 ]]; do if [[ \"$1\" == \"-o\" ]]; then out=\"$2\"; shift; fi; shift; done\n"
                    "printf '# comment mentioning amd_iommu=off should not warn\\n' > \"$out\"\n"
                    f"cat {grub_steamos} >> \"$out\"\n"
                )
            os.chmod(mkcfg_bin, 0o755)

            # Seed legacy 90-ally-fg-accel.rules to verify apply cleans it up in favor of 70-ally-fg-accel.rules
            legacy_udev = os.path.join(root, "etc", "udev", "rules.d", "90-ally-fg-accel.rules")
            os.makedirs(os.path.dirname(legacy_udev), exist_ok=True)
            open(legacy_udev, "w").close()

            env = dict(os.environ)
            env["ROOT"] = root
            env["PATH"] = f"{fake_bin}:/usr/bin:/bin"

            # 1. Apply mode
            r = subprocess.run(["bash", script], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"apply failed:\n{r.stdout}\n{r.stderr}")
            self.assertNotIn("Warning: amd_iommu=off", r.stderr)
            with open(grub_steamos) as f:
                new_grub = f.read()
            self.assertIn("iommu=pt", new_grub)
            self.assertNotIn("amd_iommu=off", new_grub)
            with open(bl_file) as f:
                new_bl = f.read()
            self.assertNotRegex(new_bl, r"(?m)^[ \t]*(blacklist|install)[ \t]+amdxdna")
            # EFI pointer stub must be completely untouched; /boot/grub/grub.cfg updated!
            with open(efi_stub) as f:
                self.assertEqual(f.read(), orig_stub)
            with open(os.path.join(root, "boot", "grub", "grub.cfg")) as f:
                self.assertIn("iommu=pt", f.read())
            # All 4 drop-ins/limits/udev created (and legacy 90- rule cleaned up!)
            self.assertTrue(os.path.isfile(os.path.join(root, "etc/security/limits.d/90-ally-fg-memlock.conf")))
            self.assertTrue(os.path.isfile(os.path.join(root, "etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf")))
            self.assertTrue(os.path.isfile(os.path.join(root, "etc/systemd/user.conf.d/90-ally-fg-memlock.conf")))
            self.assertTrue(os.path.isfile(os.path.join(root, "etc/udev/rules.d/70-ally-fg-accel.rules")))
            self.assertFalse(os.path.exists(legacy_udev))
            with open(ro_log) as f:
                ro_events = f.read().splitlines()
            self.assertEqual(ro_events, ["status", "disable", "enable"])

            # 2. Revert mode
            r_rev = subprocess.run(["bash", script, "--revert"], env=env, capture_output=True, text=True)
            self.assertEqual(r_rev.returncode, 0, f"revert failed:\n{r_rev.stdout}\n{r_rev.stderr}")
            with open(grub_steamos) as f:
                self.assertEqual(f.read(), orig_grub)
            with open(bl_file) as f:
                self.assertEqual(f.read(), orig_bl)
            self.assertFalse(os.path.exists(os.path.join(root, "etc/security/limits.d/90-ally-fg-memlock.conf")))
            self.assertFalse(os.path.exists(os.path.join(root, "etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf")))
            self.assertFalse(os.path.exists(os.path.join(root, "etc/systemd/user.conf.d/90-ally-fg-memlock.conf")))
            self.assertFalse(os.path.exists(os.path.join(root, "etc/udev/rules.d/70-ally-fg-accel.rules")))

            # 3. Rollback on grub-mkconfig failure
            env_fail = dict(env, FAIL_GRUB="1")
            r_fail = subprocess.run(["bash", script], env=env_fail, capture_output=True, text=True)
            self.assertNotEqual(r_fail.returncode, 0)
            with open(grub_steamos) as f:
                self.assertEqual(f.read(), orig_grub)
            with open(bl_file) as f:
                self.assertEqual(f.read(), orig_bl)
            self.assertFalse(os.path.exists(os.path.join(root, "etc/security/limits.d/90-ally-fg-memlock.conf")))
            self.assertFalse(os.path.exists(os.path.join(root, "etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf")))
            # steamos-readonly MUST have been re-enabled even on failure!
            with open(ro_log) as f:
                self.assertEqual(f.read().splitlines()[-1], "enable")


if __name__ == "__main__":
    unittest.main()
