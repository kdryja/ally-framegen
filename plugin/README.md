# XDNA Omni (Decky Plugin)

AMD XDNA 2 NPU-powered **720p → 1080p temporal neural upscaling**, **2× / 3× / 4× optical-flow frame generation**, and **single-pass fused SR + FG (`XDNA-Omni v2`)** for Linux handhelds (CachyOS, Bazzite, SteamOS 3.8 / 3.9+).

## Zero Launch Options

No Steam launch options are needed:
- `libally_fg_vk.so` registers as a user-local Vulkan implicit layer and automatically detects Steam games (`SteamAppId` / `SteamGameId`), staying completely transparent for Gamescope, Steam UI, desktop apps, media players, and games running `lsfg-vk`.
- Open **XDNA Omni** in the Decky Quick Access Menu while in any game to toggle **NPU Upscaling** (`720p → 1080p`), **Frame Generation** (`2× / 3× / 4×`), or **both** (automatically fuses into single-pass `XDNA-Omni v2`).
- *(Optional escape hatches: `DISABLE_ALLY_FG=1` disables the layer completely; `ALLY_FG=1` forces activation on non-Steam desktop Vulkan apps.)*

## Install

```bash
sudo ./install.sh
```
