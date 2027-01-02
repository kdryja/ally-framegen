#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace allyfg {

static constexpr uint32_t IPC_MAGIC   = 0x41464732u; // "AFG2"
static constexpr uint32_t IPC_VERSION = 5u;

// Model IDs (matches ModelCfg in config.hpp)
static constexpr uint32_t MODEL_XDNA_VFI        = 0u;
static constexpr uint32_t MODEL_XDNA_TSR        = 2u;
static constexpr uint32_t MODEL_XDNA_OMNI       = 3u; // Fused single-pass 720p->1080p SR + 320x180 16-ch VFI!
static constexpr uint32_t MODEL_XDNA_OMNI_2X    = 4u; // Fused single-pass 540p->1080p SR + 240x135 16-ch VFI!
static constexpr uint32_t MODEL_XDNA_OMNI_1440P = 5u; // Fused single-pass 720p->1440p SR + 320x180 16-ch VFI!

// XDNA-VFI v2 geometry (native 16:9, 4 RGBA16F output planes)
static constexpr uint32_t XV_ENC_W   = 512u;
static constexpr uint32_t XV_ENC_H   = 288u;
static constexpr uint32_t XV_OUT_W   = 256u;
static constexpr uint32_t XV_OUT_H   = 144u;
static constexpr uint32_t XV_OUT_HW  = XV_OUT_W * XV_OUT_H; // 36,864
static constexpr uint32_t XV_PLANES  = 4u;                  // flowA, flowB, c_logits, aux(acc_x,acc_y,ui_prob,conf)

// XDNA-Omni Quality v3 / 1440p flow head geometry (native 16:9 320x180, 1.25x sharper than XDNA-VFI v2)
static constexpr uint32_t OMNI_OUT_W   = 320u;
static constexpr uint32_t OMNI_OUT_H   = 180u;
static constexpr uint32_t OMNI_OUT_HW  = OMNI_OUT_W * OMNI_OUT_H; // 57,600
static constexpr uint32_t OMNI_PLANES  = 4u;                      // flowA, flowB, c_logits, aux(acc_x,acc_y,ui_prob,conf)

// XDNA-Omni-2x flow head geometry (native 16:9 240x135 cropped from 240x136 padded NPU output)
static constexpr uint32_t OMNI2X_OUT_W   = 240u;
static constexpr uint32_t OMNI2X_OUT_H   = 135u;
static constexpr uint32_t OMNI2X_PAD_H   = 136u;
static constexpr uint32_t OMNI2X_OUT_HW  = OMNI2X_OUT_W * OMNI2X_OUT_H; // 32,400
static constexpr uint32_t OMNI2X_PLANES  = 4u;                          // flowA, flowB, c_logits, aux

// Max buffer sizes shared across all flow models
static constexpr uint32_t MAX_ENC_W         = XV_ENC_W;
static constexpr uint32_t MAX_ENC_H         = XV_ENC_H;
static constexpr uint32_t MAX_IN_BYTES      = MAX_ENC_W * MAX_ENC_H * 4u;              // 589,824 bytes (RGBA8/BGRA8)
static constexpr uint32_t MAX_OUT_F16_COUNT = OMNI_PLANES * OMNI_OUT_HW * 4u;          // 921,600 u16 = 1,843,200 bytes
static constexpr uint32_t SHM_SLOTS         = 2u;

// XDNA-TSR-1.5x / XDNA-Omni Super-Resolution geometry (1280x720 -> 1920x1080 exact 1.5x, S2D(2) 640x360)
static constexpr uint32_t SR_IN_W           = 1280u;
static constexpr uint32_t SR_IN_H           = 720u;
static constexpr uint32_t SR_IN_BYTES       = SR_IN_W * SR_IN_H * 4u;                  // 3,686,400 bytes (RGBA8/BGRA8)
static constexpr uint32_t SR_GRID_W         = 640u;
static constexpr uint32_t SR_GRID_H         = 360u;
static constexpr uint32_t SR_RES_CH         = 27u;                                     // 3x3 HR sub-pixels x 3 RGB
static constexpr uint32_t SR_STATE_CH       = 8u;
static constexpr uint32_t SR_OUT_BYTES      = SR_RES_CH * SR_GRID_H * SR_GRID_W;       // 6,220,800 int8 bytes (NCHW)

// XDNA-Omni-2x Super-Resolution geometry (960x540 -> 1920x1080 exact 2.0x, S2D(2) 480x270 padded to 480x272)
static constexpr uint32_t SR2X_IN_W         = 960u;
static constexpr uint32_t SR2X_IN_H         = 540u;
static constexpr uint32_t SR2X_IN_BYTES     = SR2X_IN_W * SR2X_IN_H * 4u;              // 2,073,600 bytes (fits in SR_IN_BYTES)
static constexpr uint32_t SR2X_GRID_W       = 480u;
static constexpr uint32_t SR2X_GRID_H       = 270u;
static constexpr uint32_t SR2X_PAD_H        = 272u;                                    // 16-aligned NPU height (2 bottom pad rows)
static constexpr uint32_t SR2X_RES_CH       = 48u;                                     // 4x4 HR sub-pixels x 3 RGB
static constexpr uint32_t SR2X_OUT_BYTES    = SR2X_RES_CH * SR2X_GRID_H * SR2X_GRID_W; // 6,220,800 int8 bytes (exact SR_OUT_BYTES!)

// XDNA-Omni 1440p Super-Resolution geometry (1280x720 -> 2560x1440 exact 2.0x, S2D(2) 640x360)
static constexpr uint32_t SR1440_RES_CH     = 48u;                                     // 4x4 HR sub-pixels x 3 RGB -> 2560x1440
static constexpr uint32_t SR1440_OUT_BYTES  = SR1440_RES_CH * SR_GRID_H * SR_GRID_W;   // 11,059,200 int8 bytes (NCHW)
static constexpr uint32_t MAX_SR_OUT_BYTES  = SR1440_OUT_BYTES;                        // max across 1080p & 1440p models

static_assert(SR2X_IN_BYTES <= SR_IN_BYTES, "SR2X_IN_BYTES must fit inside SrShmSlot::in_pixels");
static_assert(SR2X_OUT_BYTES == SR_OUT_BYTES, "SR2X_OUT_BYTES must match 1080p SR_OUT_BYTES");
static_assert(SR_OUT_BYTES <= MAX_SR_OUT_BYTES, "SR_OUT_BYTES must fit inside SrShmSlot::out_res_i8");
static_assert(OMNI2X_PLANES * OMNI2X_OUT_HW * 4u <= MAX_OUT_F16_COUNT, "OMNI2X flow must fit inside ShmSlot::out_pack_f16");

// ShmRegion::has_sr_model capability bitmask (set by daemon on handshake)
static constexpr uint32_t CAP_SR_TSR        = 1u << 0; // standalone XDNA-TSR-1.5x available (720p->1080p)
static constexpr uint32_t CAP_SR_OMNI       = 1u << 1; // fused single-pass XDNA-Omni Quality available (720p->1080p)
static constexpr uint32_t CAP_SR_OMNI_2X    = 1u << 2; // fused single-pass XDNA-Omni Performance available (540p->1080p)
static constexpr uint32_t CAP_SR_OMNI_1440P = 1u << 3; // fused single-pass XDNA-Omni 1440p available (720p->1440p)

// ShmRegion::loaded_models bitmask (updated atomically by daemon on load/unload)
static constexpr uint32_t LOADED_VFI                   = 1u << 0;
static constexpr uint32_t LOADED_TSR                   = 1u << 1;
static constexpr uint32_t LOADED_OMNI                  = 1u << 2;
static constexpr uint32_t LOADED_NO_CONCURRENT_SR_VFI  = 1u << 3;
static constexpr uint32_t LOADED_OMNI_2X               = 1u << 4;
static constexpr uint32_t LOADED_OMNI_1440P            = 1u << 5;

// ShmSlot / SrShmSlot flags bits
static constexpr uint32_t FLAG_INPUT_BGRA      = 1u << 0;
static constexpr uint32_t FLAG_SKIP_STATIC     = 1u << 1;
static constexpr uint32_t FLAG_SR_TARGET_1440P = 1u << 2; // SrShmSlot::flags -> route 1280x720 input to XDNA-Omni 1440p (2560x1440)

// IpcReq::op values
static constexpr uint32_t OP_PROCESS       = 1u;
static constexpr uint32_t OP_RESET         = 2u;
static constexpr uint32_t OP_PING          = 3u;
static constexpr uint32_t OP_SR_PROCESS    = 4u;
static constexpr uint32_t OP_SR_RESET      = 5u;
static constexpr uint32_t OP_SR_FG_PROCESS = 6u; // Combined async SR + FG in 1 NPU round-trip!
static constexpr uint32_t OP_SET_VIRTUAL_SR = 7u; // Sync Virtual SR LR/HR geometry for Gamescope XWayland touch alignment

struct ShmSlot {
    // Request (written by Vulkan layer before OP_PROCESS)
    uint64_t seq;
    uint64_t gen;
    uint32_t flags;
    uint32_t model_id; // MODEL_XDNA_VFI
    uint32_t in_w;     // 512 (XDNA-VFI)
    uint32_t in_h;     // 288 (XDNA-VFI)
    uint8_t  in_pixels[MAX_IN_BYTES];

    // Response (written by ally-fg-npud before sending IpcResp)
    uint64_t resp_seq;
    uint64_t pair_a;
    uint64_t pair_b;
    uint32_t ready;
    uint32_t scene_cut;
    uint32_t is_static;
    uint32_t status;       // 0 = OK, non-zero = error
    uint32_t out_model_id; // MODEL_XDNA_VFI, MODEL_XDNA_OMNI, MODEL_XDNA_OMNI_2X, or MODEL_XDNA_OMNI_1440P
    uint32_t out_w;        // 256 (VFI), 320 (Omni Quality/1440p), or 240 (Omni Performance)
    uint32_t out_h;        // 144 (VFI), 180 (Omni Quality/1440p), or 135 (Omni Performance)
    uint32_t out_planes;   // 4 (flowA, flowB, c_logits, aux)
    float    mean_diff;
    float    npu_ms;
    float    cpu_glue_ms;
    float    _pad1;
    // Tightly packed planes of size (out_w * out_h * 4) uint16_t each:
    //   Plane 0: flowA    [a0x, a0y, a1x, a1y]
    //   Plane 1: flowB    [b0x, b0y, b1x, b1y]
    //   Plane 2: c_logits [l0a, l1a, l0b, l1b]
    //   Plane 3: aux      [acc_x, acc_y, ui_prob, conf]
    uint16_t out_pack_f16[MAX_OUT_F16_COUNT];
};

struct SrShmSlot {
    // Request (written by Vulkan layer before OP_SR_PROCESS / OP_SR_FG_PROCESS)
    uint64_t seq;
    uint64_t gen;
    uint32_t flags;   // FLAG_INPUT_BGRA | FLAG_SR_TARGET_1440P
    uint32_t in_w;    // 1280 (720p Quality / 1440p) or 960 (540p Performance)
    uint32_t in_h;    // 720 (720p Quality / 1440p) or 540 (540p Performance)
    uint32_t _pad0;
    uint8_t  in_pixels[SR_IN_BYTES];

    // Response (written by ally-fg-npud before sending IpcResp)
    uint64_t resp_seq;
    uint32_t ready;     // 1 = out_res_i8 valid, 0 = fallback to Catmull-Rom
    uint32_t scene_cut;
    uint32_t status;    // 0 = OK, 1 = no SR model / unavailable, 2 = error
    uint32_t out_w;     // 640 (720p->1080p / 1440p) or 480 (540p->1080p)
    uint32_t out_h;     // 360 (720p->1080p / 1440p) or 270 (540p->1080p)
    float    npu_ms;
    float    cpu_glue_ms;
    uint32_t _pad1;
    // Tightly packed NCHW signed int8 companded residuals (scale = 1/128):
    //   1080p Quality: [27, 360, 640] (6.22 MB) | 1080p Perf: [48, 270, 480] (6.22 MB) | 1440p: [48, 360, 640] (11.06 MB)
    int8_t   out_res_i8[MAX_SR_OUT_BYTES];
};

struct ShmRegion {
    uint32_t magic;
    uint32_t version;
    uint32_t num_slots;
    uint32_t client_pid;
    uint32_t has_sr_model; // Bitmask (CAP_SR_TSR | CAP_SR_OMNI | CAP_SR_OMNI_2X | CAP_SR_OMNI_1440P), set on handshake before 'K' ack
    uint32_t loaded_models;// Bitmask (LOADED_VFI | LOADED_TSR | LOADED_OMNI | LOADED_NO_CONCURRENT_SR_VFI | LOADED_OMNI_2X | LOADED_OMNI_1440P)
    char     app_name[128];
    ShmSlot   slots[SHM_SLOTS];
    SrShmSlot sr_slots[SHM_SLOTS];
};

struct IpcReq {
    uint32_t op;
    uint32_t slot;
    float    real_fps;
    float    out_fps;
    uint32_t mult;
    uint32_t active;
};

struct IpcResp {
    uint32_t status; // 0 = OK
    uint32_t slot;
};

inline std::string default_runtime_dir() {
    // Must live inside $HOME/.local/share/ally-fg so Steam pressure-vessel (srt-bwrap)
    // containers can reach the host daemon socket (srt-bwrap isolates /run/user/<uid>).
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::string(home) + "/.local/share/ally-fg";
    }
    if (const char* xdg = std::getenv("XDG_RUNTIME_DIR"); xdg && xdg[0] != '\0') {
        return std::string(xdg);
    }
    return "/tmp";
}

inline std::string default_socket_path() {
    if (const char* env = std::getenv("ALLY_FG_SOCKET"); env && env[0] != '\0') {
        return std::string(env);
    }
    return default_runtime_dir() + "/ally-fg.sock";
}

inline std::string default_stats_path() {
    return default_runtime_dir() + "/stats.json";
}

} // namespace allyfg
