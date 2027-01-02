"""Unit tests for XDNA Omni Decky backend."""
import asyncio
import json
import os
import struct
import sys
import tempfile
import time
import types
import unittest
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
        self._orig_cfg_dir = plugin_main.CONFIG_DIR
        self._orig_cfg_path = plugin_main.CONFIG_PATH
        plugin_main.CONFIG_DIR = self._td.name
        plugin_main.CONFIG_PATH = os.path.join(self._td.name, "config.ini")

    def tearDown(self):
        plugin_main.CONFIG_DIR = self._orig_cfg_dir
        plugin_main.CONFIG_PATH = self._orig_cfg_path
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
            pci = os.path.join(td, "pci")
            modp = os.path.join(td, "modprobe.d")
            mods = os.path.join(td, "modules")
            sysmod = os.path.join(td, "sys_amdxdna")
            fw = os.path.join(td, "fw_amdnpu")
            cmdline = os.path.join(td, "cmdline")
            os.makedirs(accel)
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


if __name__ == "__main__":
    unittest.main()
