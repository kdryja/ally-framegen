<p align="center">
  <img src="docs/banner.svg" alt="XDNA Omni — AMD XDNA 2 NPU Upscaling &amp; Frame Generation for Linux Handhelds" width="100%">
</p>

<p align="center">
  <a href="https://github.com/kdryja/xdna-omni/releases/latest"><img src="https://img.shields.io/github/v/release/kdryja/xdna-omni?style=flat-square&color=06b6d4" alt="Latest Release"></a>
  <a href="https://github.com/kdryja/xdna-omni/actions/workflows/build.yml"><img src="https://img.shields.io/github/actions/workflow/status/kdryja/xdna-omni/build.yml?style=flat-square" alt="Build Status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3b82f6?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Hardware-AMD%20XDNA%202%20NPU-ef4444?style=flat-square" alt="AMD XDNA 2 NPU">
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#visual-comparison">Visual Comparison</a> ·
  <a href="#install">Install</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#compatibility">Compatibility</a> ·
  <a href="#technical-details">Technical Details</a>
</p>

A [Decky Loader](https://decky.xyz/) plugin that offloads **neural upscaling (`540p/576p/720p → 1080p` and native `720p/900p → 1440p`)** and **2× / 3× / 4× optical-flow frame generation** onto the **AMD XDNA 2 NPU** *(formerly Ally FrameGen)*.

Instead of competing with your game for Radeon iGPU compute, all neural inference runs on the dedicated AIE2P NPU (`6.2–10.4 ms` per frame across 1080p & 1440p) while lightweight Vulkan compute shaders composite directly into the game's swapchain. Zero Steam launch options, live mid-game toggles, and all five pure-`XINT8` models are trained from scratch under the MIT license.

<p align="center">
  <img src="docs/pipeline.svg" alt="XDNA Omni Hybrid Radeon iGPU and AMD XDNA 2 NPU Pipeline" width="100%">
</p>

---

## Benchmarks

Measured on a **ROG Xbox Ally X20** (Ryzen AI Z2 Extreme, `6×8` AIE2P, Linux `amdxdna` + Ryzen AI 1.9, default power mode):

<p align="center">
  <img src="docs/benchmarks.svg" alt="XDNA Omni Live X20 Silicon Latency and Image Quality Benchmarks" width="100%">
</p>

| Mode | Model | Input → Output | `--bench` NPU / Total | In-Game NPU | Effective Ceiling |
|---|---|---|---:|---:|---:|
| **FG only** | `XDNA-VFI v2` | Any res · `256×144` flow | `5.80` / `6.65 ms` | `9.1–9.9 ms` (17 W) | ~90 base FPS |
| **SR + FG (Perf)** | `XDNA-Omni Performance` | `540p/576p → 1080p` + `240×135` flow | **`6.22` / `6.95 ms`** | `~10–11 ms` (15–21 W) | **~80+ base / 120 FPS** |
| **SR only (720p)** | `XDNA-TSR v3` | `720p → 1080p` | `~7.4` / `~7.8 ms` | `~12.4 ms` (21 W) | ~70+ FPS |
| **SR + FG (Quality)** | `XDNA-Omni Quality v3` | `720p → 1080p` + `320×180` flow | **`8.55` / `9.88 ms`** *(9.44 bat)* | `13.0–14.7 ms` (21–25 W) | **~60 base / 120 FPS 2×** |
| **SR + FG (1440p)** | `XDNA-Omni 1440p` | `720p/900p → 1440p` + `320×180` flow | **`10.38` / `11.75 ms`** *(battery)* | *Docked / 1440p* | **~85 FPS bench (~120+ 2×)** |
| *Old sequential SR+FG* | *TSR + VFI (2 passes)* | *`720p → 1080p` + `256×144` flow* | *`13.8` / `15.9 ms`* | *`~23.1 ms` (21 W)* | *~38 base FPS* |

### Live In-Game Telemetry

25-second gameplay capture (`26` one-second windows, `0` errors) in **Forza Horizon 6** on a **ROG Xbox Ally X20** (CachyOS `7.3.9-2-ogc-vrr`, battery @ `25 W` APU PPT, `XDNA-Omni Quality v3`, `1280×720 → 1920×1080` + `2×` FG, `RCAS 0.35`, `HUD Lock ON`):

| Metric | Median | P5 – P95 | Min – Max |
|---|---:|---:|---:|
| **Base FPS (720p render)** | **47.5 FPS** | 41.1 – 49.5 | 37.0 – 49.6 |
| **Output FPS (1080p presented)** | **95.0 FPS** | 82.1 – 99.1 | 74.0 – 99.2 |
| **Effective Multiplier** | **2.000×** | 2.000× – 2.000× | 1.917× – 2.000× |
| **Fused NPU Time (SR + VFI)** | **14.37 ms** | 14.13 – 14.66 ms | 14.09 – 14.67 ms |
| **CPU Glue** | **1.46 ms** | 1.25 – 1.67 ms | 1.23 – 1.69 ms |
| **Radeon 890M Busy** | **94.5%** | 92% – 97% | 92% – 98% |

---

## Visual Comparison

Unseen validation crops at **2× zoom** from `1280×720 → 1920×1080` (**XDNA-Omni Quality v3**, pure `XINT8` on NPU, `8.55 ms` fused SR + FG):

<p align="center">
  <img src="docs/visual_comparison.png" alt="2x Zoom Comparison: 720p Catmull-Rom vs XDNA-Omni Quality v3 NPU INT8 vs Native 1080p" width="100%">
</p>

---

## Install

### Decky Loader (recommended)

1. In Decky, enable **Settings → General → Developer mode**.
2. In **Settings → Developer**, either:
   - choose **Install Plugin from URL** with:
     ```text
     https://github.com/kdryja/xdna-omni/releases/latest/download/ally-framegen.zip
     ```
   - or download `ally-framegen.zip` from [Releases](https://github.com/kdryja/xdna-omni/releases) and use **Install Plugin from ZIP File**.
3. Open **XDNA Omni** in the Quick Access Menu and tap **Install NPU Runtime** (~873 MB slim AMD XRT 2.26 + Ryzen AI 1.9 libs; all 5 ONNX models are already bundled).

> [!TIP]
> Upgrading from **Ally FrameGen**? Installing the ZIP upgrades in place and keeps your existing NPU runtime and per-game configs.

### Manual install

```bash
unzip ally-framegen.zip && cd ally-framegen && sudo ./install.sh
```

---

## Usage

1. Launch any Steam game — **no launch options needed**.
2. Open **Quick Access Menu → Decky → XDNA Omni**.
3. Toggle **NPU Upscaling**, **Frame Generation (`2× / 3× / 4×`)**, or both — changes apply live mid-game with no restart and save per game.

To control which upscaling tier activates, set the game's resolution (in-game or in **Steam → Properties → General → Game Resolution**):

| Game Resolution | Active NPU Model (SR + FG) | Best For |
|---|---|---|
| **`1024×576` / `960×540`** *(any `≤ 648p` 16:9, 1080p target)* | **`XDNA-Omni Performance`** (`6.22 ms`) | Battery / 15 W TDP, heavy UE5 & DX12 titles |
| **`1280×720`** *(any `> 648p` 16:9, 1080p target)* | **`XDNA-Omni Quality`** (`8.55 ms`) / **`XDNA-TSR v3`** | Maximum sharpness & crisp HUD text on 1080p screens |
| **`1280×720` / `1600×900`** *(**Advanced → 1440p Upscale Target**)* | **`XDNA-Omni 1440p`** (`10.38 ms`) | Native `2560×1440` docked / external 1440p monitors |

> [!NOTE]
> Override env vars: `DISABLE_ALLY_FG=1` bypasses the layer completely for a game; `ALLY_FG=1` / `ALLY_SR=1` opt in non-Steam desktop Vulkan apps. Games launched with `ENABLE_LSFG=1` / `LSFG_DLL_PATH` / `LSFG_PROCESS` are automatically skipped so XDNA Omni coexists cleanly with `lsfg-vk`.

---

## Compatibility

### Hardware

Requires an **AMD XDNA 2 NPU** (`PCI 1022:17f0`) — e.g. **ROG Xbox Ally X / X20** (`Ryzen AI Z2 Extreme`) and **Ryzen AI 300 / Strix Point / Strix Halo** handhelds &amp; mini-PCs.

*Not supported:* non-AI `Z2 Extreme` devices without an NPU (e.g. retail Lenovo Legion Go 2), 2024 ROG Ally / Ally X (`Z1 Extreme`), white Xbox Ally (`Z2 A`), or XDNA 1 (`1022:1502`, Ryzen 7040/8040).

### Distros

| Distro | Status | Notes |
|---|---|---|
| **CachyOS Handheld Edition** | Works out of the box | Kernel ≥6.14, `amdxdna`, `amdnpu` firmware, and IOMMU enabled by default. |
| **Bazzite / Fedora** | Works out of the box | Check `ls /dev/accel/accel0`. Avoid broken `linux-firmware 20260221-1` (`ujust update`). If warned about low `memlock` (`8 MB`), set `LimitMEMLOCK=infinity` in `/etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf` (or `memlock unlimited` in `/etc/security/limits.d/90-ally-fg-memlock.conf`) and reboot. |
| **Official SteamOS 3.8 / 3.9+** | 1-line boot flag fix | SteamOS includes `amdxdna` + firmware, but Valve hardcodes `amd_iommu=off` in `/etc/default/grub-steamos`. Run the helper below and reboot. |
| **Official SteamOS 3.7** | Update required | Kernel 6.11 lacks `amdxdna` — update to **SteamOS 3.8 / 3.9+** first. |

<details>
<summary><strong>Official SteamOS 3.8 / 3.9+ one-time NPU enable command</strong></summary>

Run once in Desktop Mode Konsole (replaces `amd_iommu=off` with `iommu=pt`, unblacklists `amdxdna` if needed, writes PAM + `systemd --user` `LimitMEMLOCK=infinity` and `accel` udev drop-ins, temporarily unlocks `steamos-readonly` only during `update-grub` and restores it on exit):

```bash
curl -fsSL https://raw.githubusercontent.com/kdryja/xdna-omni/main/tools/enable-steamos-npu.sh | sudo bash
```

Reboot and check `/dev/accel/accel0`. To revert cleanly:

```bash
curl -fsSL https://raw.githubusercontent.com/kdryja/xdna-omni/main/tools/enable-steamos-npu.sh | sudo bash -s -- --revert
```

</details>

---

## Technical Details

<details>
<summary><strong>Bundled MIT Models &amp; Validation Metrics</strong></summary>

All five models are pure power-of-two signed `XINT8` ONNX graphs (0 CPU fallback, compiled to 1 AIE2P DPU subgraph via VAIP `target=X2` with content-hashed caching: `~2.4–3.1 s` cold compile, `~230–495 ms` warm load):

| Model | File | Size | Accuracy (Pure `XINT8` Validation) |
|---|---|---:|---|
| **XDNA-Omni Quality (v3)** | `xdna_omni_v1_640x360_int8.onnx` | 969 KiB | Games 720p SR `38.25 dB` (DISTS `0.0412`, shimmer `-5.8%`); REDS `34.60 dB` (DISTS `0.0508`); **720p TrueType HUD text `17.07 dB` (`+2.03 dB`, `-29.1%` edge err)**; 1080p VFI `30.04 dB` (VM `29.30 dB`) |
| **XDNA-Omni Performance** | `xdna_omni_2x_480x272_int8.onnx` | 998 KiB | Games 576p `36.65 dB` (DISTS `0.0729`); Games 540p `36.26 dB` (DISTS `0.0691`); 576p TrueType HUD text `+0.89 dB` / `-14.6%` edge err; VFI `30.01 dB` (VM `29.38 dB`) |
| **XDNA-Omni 1440p** | `xdna_omni_1440p_640x360_int8.onnx` | 972 KiB | Native 720p→1440p `36.10 dB` (`+0.28 dB`, DISTS `-18.3%`); 900p→1440p `38.68 dB` (`+0.22 dB`); 720p→1440p TrueType HUD text `14.80 dB` (`+0.62 dB`, `-10.8%` edge err); VFI `30.16 dB` (VM `29.42 dB`) |
| **XDNA-TSR v3** | `xdna_tsr_15x_640x360_int8.onnx` | 301 KiB | Standalone 720p→1080p perceptual `DISTS + VGG + Log-rFFT` SR (`-46%` DISTS vs Catmull-Rom) |
| **XDNA-VFI v2** | `xdna_vfi_v1_int8.onnx` | 1.21 MiB | Vimeo-90K 2× `35.08 dB` (`0.9633` SSIM); 1080p 7-frame 2×/3×/4× `31.31 dB` (`0.9079` SSIM); TrueType HUD `0.978` F1 (`35.86 dB`); held-viewmodel occlusion `+0.43 dB` edge PSNR |

Training and QAT export pipelines live in [`train/`](train/README.md), [`train_sr/`](train_sr/), and [`train_omni/`](train_omni/).

</details>

<details>
<summary><strong>Linux &amp; Gamescope Engineering Notes</strong></summary>

- **Zero-dependency Vulkan implicit layer (`libally_fg_vk.so`):** Statically links `libstdc++`/`libgcc`, exports only the 3 Vulkan layer entrypoints, and depends solely on `libc.so.6` and `libm.so.6` so it loads cleanly inside Steam's `pressure-vessel` container. Automatically ignores Gamescope, Steam UI, Wine helpers, media apps, and games using `lsfg-vk`.
- **Zero-drain async NPU feeder:** Background feeder thread retires GPU capture fences and runs `memfd` shared-memory IPC to `ally-fg-npud` completely off the game's present thread.
- **Gamescope &amp; HDR10 integration:**
  - Automatically syncs Gamescope's XWayland touchscreen `Coordinate Transformation Matrix` when virtual SR is active.
  - Runtime `dlopen("libxcb.so.1")` bypass probe matches `Gamescope WSI::canBypassXWayland()` to defer virtual SR during transient `flip: false` X11 fallbacks (preventing cropped swapchains) and upgrades back once Wayland bypass resumes.
  - Signals caller `VkSwapchainPresentFenceInfoEXT` fences on early-out and `VK_ERROR_OUT_OF_DATE_KHR` paths to prevent `vkd3d-proton` startup deadlocks.
  - HDR10 PQ (`A2B10G10R10`) &amp; scRGB (`RGBA16F`) compute shaders with local 5-tap LR anti-ringing clamping and static-object/HUD edge stabilization.
- **Unprivileged NPU daemon (`ally-fg-npud`):** Runs as a `systemd --user` service (inheriting PAM `RLIMIT_MEMLOCK` instead of Decky's 8 MB service cap), communicates over `~/.local/share/ally-fg/ally-fg.sock` (mode `0600`, `SO_PEERCRED` UID verified), and auto-unloads after 30 s idle so the NPU enters `D3hot`.
- **Immutable-distro runtime installer:** Pure-Python `.deb` extraction (no `ar`/`binutils`) pulls only the 7 required AMD XRT + Ryzen AI `.so` files and auto-links `libncurses.so.6` across `/usr/lib` (Arch/SteamOS) and `/usr/lib64` (Bazzite/Fedora).

</details>

<details>
<summary><strong>Building from Source</strong></summary>

Requirements: `g++` (C++17), `python3`, `glslangValidator` (or `glslc`), and ONNX Runtime `1.30.0` (`ORT_DIR`).

```bash
mkdir -p /tmp/ort
curl -fsSL https://github.com/microsoft/onnxruntime/releases/download/v1.30.0/onnxruntime-linux-x64-1.30.0.tgz \
  | tar -xz --strip-components=1 -C /tmp/ort

make shaders
make all ORT_DIR=/tmp/ort
make test
make zip ORT_DIR=/tmp/ort
```

</details>

---

## Companion Plugin

- **[X20 Control Center](https://github.com/kdryja/x20-control-center)** — All-in-one Decky plugin for the ROG Xbox Ally X20 on Linux (flat per-game TDP, 80% charge limit, Travel Mode, Aura RGB &amp; Xbox LED, fan recovery, InputPlumber controller, speaker sound &amp; Home VPN).

## License &amp; Credits

- Plugin, Vulkan implicit layer, Linux NPU daemon, and all five **`XDNA-Omni` / `XDNA-TSR` / `XDNA-VFI` models &amp; training code:** [MIT License](LICENSE).
- Original 4-tap softmax optical-flow composite concept inspired by [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) (MIT).
- AMD XRT and Ryzen AI 1.9 runtime libraries are downloaded directly from AMD for personal use on AMD XDNA 2 hardware. Khronos Vulkan headers in `third_party/include/` are Apache-2.0 / MIT.
