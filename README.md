# XDNA Omni

AMD XDNA 2 NPU-powered **540p/576p & 720p → 1080p temporal neural upscaling**, **2× / 3× / 4× optical-flow frame generation**, and **single-pass fused SR + FG** Decky Loader plugin for Linux handhelds & APUs *(formerly Ally FrameGen)*.

Offloads both super-resolution and optical-flow frame generation onto the dedicated AMD XDNA 2 NPU instead of the iGPU, leaving the Radeon 890M/8060S free to render the game while lightweight Vulkan compute shaders composite upscaled and interpolated frames directly into the game's swapchain.

All four bundled pure-`XINT8` models are trained from scratch and **100% MIT licensed**:
- **`XDNA-Omni Quality`** (`xdna_omni_v1_640x360_int8.onnx`, `969 KB`) — perceptual + anti-shimmer single-pass model running **720p→1080p temporal neural SR + 320×180 16-ch optical-flow 2×/3×/4× VFI + learned HUD lock** in one NPU call whenever both Upscaling and Frame Gen are enabled at `> 648p` (e.g. `1280×720`, `1600×900`).
- **`XDNA-Omni Performance`** (`xdna_omni_2x_480x272_int8.onnx`, `998 KB`) — TrueType HUD/text & `576p`-tuned single-pass **540p/576p→1080p (2×) temporal neural SR + 240×135 16-ch optical-flow VFI** model (`6.22 ms` NPU — **28% faster** than Quality), automatically selected for any `≤ 648p` 16:9 resolution (e.g. Steam's `1024×576` or `960×540`) in both SR-only and fused SR+FG modes.
- **`XDNA-TSR v3`** (`xdna_tsr_15x_640x360_int8.onnx`, `308 KB`) — perceptual + anti-shimmer standalone temporal neural **720p→1080p** upscaler when Upscaling is enabled without Frame Gen.
- **`XDNA-VFI v1`** (`xdna_vfi_v1_int8.onnx`, `1.24 MB`) — standalone 2×/3×/4× optical-flow frame generator when Frame Gen is enabled without Upscaling.

## Highlights

- **Automatic Performance (`540p/576p`) & Quality (`720p`) single-pass `XDNA-Omni`:** Pure power-of-two `XINT8` models compiled to **1 single AIE2P subgraph (0 CPU fallback)** — **`6.22 ms` NPU (`143.9 FPS`)** for Performance (`480×272` S2D → `1080p` SR + `240×135` flow) and **`8.55 ms` NPU (`101–106 FPS`)** for Quality (`640×360` S2D → `1080p` SR + `320×180` flow).
- **Zero-drain async NPU pipeline:** Background feeder thread decouples GPU capture fences and NPU IPC from the game's render/present queue for maximum base FPS, paired with HDR10 (`A2B10G10R10` PQ / `RGBA16F` scRGB) & SDR (`RGBA8`) compute shaders with local anti-ringing clamping and universal static-object/HUD edge stabilization.
- **Gamescope Game Mode polish:** Automatic Gamescope touchscreen coordinate alignment when virtual SR is active, XWayland non-bypass (`flip: false`) detection to prevent cropped swapchains on DX12 titles (e.g. Forza Horizon 6), and `VK_EXT_swapchain_maintenance1` present-fence safety on `VK_ERROR_OUT_OF_DATE_KHR`.
- **Independent or combined toggles:** Flip **NPU Upscaling**, **Frame Generation** (`2× / 3× / 4×`), or both live mid-game in Decky QAM with zero restart.
- **Zero Steam launch options:** `libally_fg_vk.so` registers as a user-local Vulkan implicit layer, automatically detects Steam games (`SteamAppId` / `SteamGameId`), and passes through cleanly for Gamescope, Steam UI, desktop apps, media players, and games using `lsfg-vk`.
- **No root or DKMS needed for the NPU:** Uses the upstream in-tree Linux `amdxdna` driver (`/dev/accel/accel0`), running the host NPU daemon as a `systemd --user` service with automatic 30 s idle unload to `D3hot`.
- **One-click slim runtime setup:** Pure-Python `.deb` extraction (works on immutable Bazzite & SteamOS without `binutils`/`ar`) pulls only the 7 required AMD XRT 2.26 + Ryzen AI 1.9 `.so` libraries (~873 MB on disk) and auto-links `libncurses.so.6` across Arch (`/usr/lib`) and Fedora/Bazzite (`/usr/lib64`).

## Live X20 Silicon Benchmarks

Measured on **ROG Xbox Ally X20** (Ryzen AI Z2 Extreme, `6×8` AIE2P, Linux `amdxdna` + Ryzen AI 1.9, unprivileged `POWER_MODE_DEFAULT`):

| Mode / Model | Output | `--bench` NPU / Total | Live In-Game NPU | Effective Ceiling |
|---|---|---:|---:|---:|
| **`XDNA-VFI v1`** (FG-only) | `256×144` 16ch flow | **`5.80` / `6.65 ms`** (`150.3 FPS`) | **`9.1 – 9.9 ms`** (17 W) | **`~90 base FPS`** |
| **`XDNA-Omni Performance`** *(540p/576p SR+FG)* | **`540p/576p→1080p` + `240×135`** | **`6.22` / `6.95 ms`** (`143.9 FPS`) | **`~10 – 11 ms`** (15–21 W) | **`~80+ base / 120 FPS`** |
| **`XDNA-TSR v3`** (720p SR-only) | `720p → 1080p` SR | **`~7.4 – 8.0 ms`** (`~110 FPS`) | **`~12.4 ms`** (21 W) | **`~70+ FPS`** |
| **`XDNA-Omni Quality`** *(720p SR+FG)* | **`720p→1080p` + `320×180`** | **`8.55 – 9.20` / `9.88 ms`** (`101–106 FPS`) | **`13.0 – 14.4 ms`** (21 W) | **`~60 base / 120 FPS 2×`** |

Validation accuracy of the bundled pure `XINT8` models (reproducible training code in [`train/`](train/README.md), [`train_sr/`](train_sr/), and [`train_omni/`](train_omni/)):
- **`XDNA-Omni Quality`** (`xdna_omni_v1_640x360_int8.onnx`): **PC Games 720p SR** `38.35 dB` (`+2.16 dB` vs Catmull-Rom, `DISTS 0.0398` / `-45.9%` vs CR, shimmer `-15.5%`), **REDS 120fps SR** `34.61 dB` (`DISTS 0.0493` / `-47.0%`, shimmer `-19.4%`), **1080p 2×/3×/4× VFI** `30.13 dB`.
- **`XDNA-Omni Performance`** (`xdna_omni_2x_480x272_int8.onnx`, TrueType HUD/text + `576p`-matched perceptual fine-tune): **PC Games `576p→1080p`** `36.65 dB` (`DISTS 0.0729`), **PC Games `540p→1080p`** `36.26 dB` (`DISTS 0.0691`), **`576p` HUD Text** `+0.89 dB` / `-14.6%` edge error over Catmull-Rom, **1080p VFI** `30.01 dB` (**Viewmodel** `29.38 dB`).
- **`XDNA-TSR v3`** (`xdna_tsr_15x_640x360_int8.onnx`): perceptual `DISTS + VGG + Log-rFFT` fine-tuned 720p→1080p standalone SR (`DISTS` `-46%` vs Catmull-Rom, zero ringing).
- **`XDNA-VFI v1`** (`xdna_vfi_v1_int8.onnx`, 65 FP + 23 QAT epochs): **Vimeo-90K (2×)** `34.77 dB` / `0.9635` SSIM, **1080p 7-frame (2×/3×/4×)** `31.07 dB` / `0.9016` SSIM.

## Requirements & Distro Setup

- **Hardware:** AMD **XDNA 2** NPU (PCI `1022:17f0`) — e.g. **ROG Xbox Ally X / X20** (`Ryzen AI Z2 Extreme`), **Lenovo Legion Go 2** (`Z2 Extreme`), and **Ryzen AI 300 / Strix Point / Strix Halo** handhelds & mini-PCs.
  - *Not supported:* 2024 ROG Ally / Ally X (`Z1 Extreme`, no NPU), white Xbox Ally (`Z2 A`, no NPU), or XDNA 1 (`1022:1502`, Ryzen 7040/8040).
- **UI:** [Decky Loader](https://decky.xyz/) in Steam Game Mode (Gamescope).
- **Games:** Vulkan or DirectX (via DXVK / vkd3d-proton).

| Distro | Status | Notes |
|---|---|---|
| **CachyOS Handheld Edition** | Works out of the box | Ships kernel ≥6.14, `amdxdna`, `amdnpu` firmware, and IOMMU enabled. |
| **Bazzite / Fedora** | Works out of the box | Verify `ls /dev/accel/accel0`. If missing, avoid broken `linux-firmware 20260221-1` (`ujust update` to a newer image) and ensure you haven't blacklisted `amdxdna`. If the plugin warns about low `RLIMIT_MEMLOCK` (`8 MB`), raise `memlock` to `unlimited` in `/etc/security/limits.d/90-ally-fg-memlock.conf` and reboot. |
| **Official SteamOS 3.8 / 3.9+** | One-time boot flag fix | SteamOS ships `amdxdna.ko` + `amdnpu` firmware, **but** Valve hardcodes `amd_iommu=off` in `/etc/default/grub-steamos`. Run the 1-line helper below & reboot. |
| **Official SteamOS 3.7** | Update required | Ships kernel 6.11 (`linux-neptune-611`), which lacks `amdxdna`. Update to **SteamOS 3.8 / 3.9 Stable** first (`Settings → System → Update`). |

### Official SteamOS 3.8 / 3.9+ Setup

Run once in Desktop Mode Konsole (works with `steamos-readonly` left **enabled** — swaps `amd_iommu=off` → `iommu=pt` in `/etc/default/grub-steamos`, unblacklists `amdxdna` if a tweak guide disabled it, raises `memlock`, and runs `update-grub`):

```bash
curl -fsSL https://raw.githubusercontent.com/kdryja/xdna-omni/main/tools/enable-steamos-npu.sh | sudo bash
```

Reboot afterwards and verify `/dev/accel/accel0` exists. To revert cleanly at any time:

```bash
curl -fsSL https://raw.githubusercontent.com/kdryja/xdna-omni/main/tools/enable-steamos-npu.sh | sudo bash -s -- --revert
```

## Install

### Option 1: Decky Loader (recommended)

1. In Decky, enable **Settings → General → Developer mode**.
2. In **Settings → Developer**, either:
   - Use **Install Plugin from URL** with:
     ```
     https://github.com/kdryja/xdna-omni/releases/latest/download/ally-framegen.zip
     ```
   - Or download the release ZIP from [Releases](https://github.com/kdryja/xdna-omni/releases) and use **Install Plugin from ZIP File**.
3. Open **XDNA Omni** in the Quick Access Menu and tap **Install NPU Runtime**.
   - *Upgrading from **Ally FrameGen**? Installing the new ZIP upgrades in place and preserves your existing AMD NPU runtime and per-game configs.*

### Option 2: Manual install from a release ZIP

```bash
unzip ally-framegen.zip
cd ally-framegen
sudo ./install.sh
```

## Usage

1. Launch any Steam game — no launch options required.
2. Open the Quick Access Menu → **Decky** → **XDNA Omni**.
3. Toggle what you want (reloads live with zero restart, saved per-game in `~/.config/ally-fg/config.ini`):
   - **NPU Upscaling:** Set the game resolution (in-game or in Steam → Properties → General → Game Resolution):
     - **`1024×576` or `960×540`** (any `≤ 648p` 16:9) → automatically uses **`XDNA-Omni Performance`** (`6.22 ms` NPU) for maximum battery/TDP headroom.
     - **`1280×720`** (any `> 648p` 16:9) → automatically uses **`XDNA-Omni Quality`** / **`XDNA-TSR v3`** for maximum crispness.
   - **Frame Generation (`2×` / `3×` / `4×`):** Works at any resolution.
   - **Both enabled together:** Automatically fuses SR + optical-flow FG into a single NPU pass (`XDNA-Omni Performance` or `Quality`).

### Environment overrides

- `DISABLE_ALLY_FG=1` — completely bypasses the Vulkan layer for a game.
- `ALLY_FG=1` — forces activation on non-Steam desktop Vulkan applications.

## Architecture

```
Steam Game (Vulkan / DXVK / vkd3d-proton inside pressure-vessel)
  └─ libally_fg_vk.so  (zero-dep C++17 Vulkan implicit layer: libc + libm only)
       ├─ Virtual SR swapchain (540p/576p/720p -> 1080p) + zero-drain async NPU feeder
       ├─ Gamescope XWayland non-bypass guard + present-fence & touch-scale sync
       ├─ Unix socket IPC (~/.local/share/ally-fg/ally-fg.sock, pressure-vessel safe)
       └─ SR composite (sr_upscale.comp) + 4-tap softmax/quadratic/bilateral FG shader (RGBA8 & RGBA16F)
            ▲
            │ 1080p SR residual + 320×180 / 240×135 / 256×144 FP16 flow/aux
            ▼
ally-fg-npud  (host systemd --user daemon, inherits PAM RLIMIT_MEMLOCK)
  └─ AMD XRT 2.26 + Ryzen AI 1.9 VitisAIExecutionProvider (/dev/accel/accel0)
       ├─ XDNA-Omni Quality     (xdna_omni_v1_640x360_int8.onnx — 720p SR+FG, 1 IPU subgraph, opt_level=3)
       ├─ XDNA-Omni Performance (xdna_omni_2x_480x272_int8.onnx — 540p/576p SR+FG, 1 IPU subgraph, opt_level=3)
       ├─ XDNA-TSR v3           (xdna_tsr_15x_640x360_int8.onnx — 720p SR-only, 1 IPU subgraph, opt_level=3)
       └─ XDNA-VFI v1           (xdna_vfi_v1_int8.onnx — standalone FG, 1 IPU subgraph, opt_level=2)
```

### Notable Linux engineering details

- **Zero-host-QDQ `XINT8` compilation:** All four NPU models take signed `INT8` inputs and output signed `INT8` residuals/flows directly, eliminating host CPU FP32↔INT8 QDQ overhead. Compiled on first load with VAIP `target=X2` and content-hashed `cache_key` (`~3.1 s` cold compile, `~230–490 ms` warm load).
- **`pressure-vessel` compatibility:** Steam's container runtime mounts a private `tmpfs` over `/run/user/$UID`, so IPC sockets and telemetry live in `~/.local/share/ally-fg/` (bind-mounted read-write) and `libally_fg_vk.so` statically links `libstdc++`/`libgcc` to avoid container C++ runtime conflicts.
- **DMA `RLIMIT_MEMLOCK`:** `amdxdna` requires ≥64 MB locked DMA memory (`mmap(..., MAP_LOCKED)`). Decky's `plugin_loader.service` has an 8 MB limit, so `ally-fg-npud` runs via `systemd --user` to inherit PAM limits, and both the daemon and Decky UI proactively inspect `/proc/<pid>/limits` to warn if the host's PAM memlock limit is below 64 MB.

## Building from Source

Requirements: `g++` (C++17), `python3`, `glslangValidator` (or `glslc`), and ONNX Runtime 1.30.0 headers/library (`ORT_DIR`).

```bash
# Download ONNX Runtime 1.30.0 (exact ABI match for AMD Ryzen AI 1.9)
mkdir -p /tmp/ort
curl -fsSL https://github.com/microsoft/onnxruntime/releases/download/v1.30.0/onnxruntime-linux-x64-1.30.0.tgz \
  | tar -xz --strip-components=1 -C /tmp/ort

# Build SPIR-V headers, Vulkan layer, NPU daemon, run tests, and package Decky ZIP
make shaders
make all ORT_DIR=/tmp/ort
make test
make zip ORT_DIR=/tmp/ort
```

See [`train/`](train/README.md), [`train_sr/`](train_sr/), and [`train_omni/`](train_omni/) to retrain or customize the NPU models from scratch on any CUDA GPU.

## Credits & Licenses

- Plugin, Vulkan implicit layer, Linux NPU daemon, and all **`XDNA-Omni Quality` / `XDNA-Omni Performance` / `XDNA-TSR v3` / `XDNA-VFI v1` architectures, training code, and bundled `.onnx` weights**: **MIT License** ([LICENSE](LICENSE)).
- Original 4-tap softmax optical-flow composite shader concept inspired by [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) (MIT License).
- AMD XRT and Ryzen AI 1.9 runtime libraries are downloaded directly from AMD for personal use on AMD XDNA 2 hardware.
- Khronos Vulkan headers in `third_party/include/` are licensed under Apache-2.0 / MIT.
