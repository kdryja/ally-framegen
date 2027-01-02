# XDNA Omni (Decky Plugin)

AMD XDNA 2 NPU-powered **540p/576p/720p → 1080p and native 720p/900p → 1440p temporal neural upscaling**, **2× / 3× / 4× optical-flow frame generation**, and **single-pass fused SR + FG (`XDNA-Omni Performance`, `Quality`, & `1440p`)** for Linux handhelds (CachyOS, Bazzite, SteamOS 3.8 / 3.9+).

## Zero Launch Options

No Steam launch options are needed:
- `libally_fg_vk.so` registers as a user-local Vulkan implicit layer and automatically detects Steam games (`SteamAppId` / `SteamGameId`), staying completely transparent for Gamescope, Steam UI, desktop apps, media players, and games running `lsfg-vk`.
- Open **XDNA Omni** in the Decky Quick Access Menu while in any game to toggle **NPU Upscaling** (automatically routes `≤ 648p` such as `1024×576`/`960×540` to **XDNA-Omni Performance**, `> 648p` such as `1280×720` to **XDNA-Omni Quality** / **XDNA-TSR v3**, or `720p/900p → 1440p` to **XDNA-Omni 1440p** when **Advanced → 1440p Upscale Target** is enabled), **Frame Generation** (`2× / 3× / 4×`), or **both** in a single NPU pass.
- *(Optional escape hatches: `DISABLE_ALLY_FG=1` disables the layer completely; `ALLY_FG=1` forces activation on non-Steam desktop Vulkan apps.)*

## Install

```bash
sudo ./install.sh
```
