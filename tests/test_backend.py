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
        self.assertEqual(plugin_main._parse_val("split_screen", "1"), ("split_screen", True))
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
        self.assertTrue(st_game["config"]["split_screen"])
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


if __name__ == "__main__":
    unittest.main()
