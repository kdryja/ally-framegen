// ally-fg-npud — Host AMD XDNA 2 NPU daemon for XDNA Omni on Linux
// Supports:
//   - XDNA-Omni v2:   single-pass fused 720p->1080p temporal SR + 320x180 16-ch VFI (~8.6-9.2 ms)
//   - XDNA-Omni-2x:   single-pass fused 540p->1080p temporal SR + 240x135 16-ch VFI (~6.8 ms)
//   - XDNA-TSR-1.5x:  standalone 720p->1080p temporal neural SR (~7.4-8.0 ms)
//   - XDNA-VFI v1:    standalone 512x288->256x144 native-16:9 VFI (~5.8 ms)
// Clean-room C++17 implementation (MIT License)

#include "../common/ipc.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <poll.h>
#include <setjmp.h>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true, std::memory_order_relaxed);
}

inline bool file_exists(const std::string& p) {
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// =========================================================================
// Gamescope XWayland Touch Alignment Guard (runtime dlopen libX11 + libXi)
//
// When Virtual SR presents an HR swapchain (e.g. 1920x1080) onto a lower-res
// Gamescope XWayland game surface (e.g. 1024x576 or 1280x720 on :1), Gamescope
// derives focusedWindowScale from the committed HR buffer (1.0x) and forwards
// wl_touch coordinates in HR space to XWayland's LR screen. Setting XInput2's
// "Coordinate Transformation Matrix" on xwayland-touch* (on GAMESCOPE_XWAYLAND_SERVER_ID >= 1
// ONLY — never :0 Steam UI or regular X11 desktops) scales touch 1:1 back to LR
// before Xorg clips it, and unconditionally restores identity on stop or game crash!
// =========================================================================
class GamescopeTouchScaleGuard {
public:
    ~GamescopeTouchScaleGuard() { restore_all(); }

    void apply(uint64_t conn_id, uint32_t display_num,
               uint32_t lr_w, uint32_t lr_h, uint32_t hr_w, uint32_t hr_h) {
        if (display_num == 0 || display_num > 64 || lr_w == 0 || lr_h == 0 || hr_w <= lr_w || hr_h <= lr_h) {
            restore_if_owner(conn_id);
            return;
        }
        const float sx = std::clamp(static_cast<float>(lr_w) / static_cast<float>(hr_w), 0.2f, 1.0f);
        const float sy = std::clamp(static_cast<float>(lr_h) / static_cast<float>(hr_h), 0.2f, 1.0f);
        if (scaled_ && active_display_ == display_num
            && std::fabs(cur_sx_ - sx) < 1e-4f && std::fabs(cur_sy_ - sy) < 1e-4f) {
            owner_conn_id_ = conn_id;
            return;
        }
        if (scaled_ && active_display_ != display_num) {
            restore_all();
        }
        if (set_display_touch_ctm(display_num, sx, sy)) {
            scaled_ = true;
            owner_conn_id_ = conn_id;
            active_display_ = display_num;
            cur_sx_ = sx;
            cur_sy_ = sy;
            std::fprintf(stderr, "[ally-fg-npud] Aligned Gamescope touch on :%u for Virtual SR %ux%u -> %ux%u (CTM %.4f x %.4f)\n",
                         display_num, lr_w, lr_h, hr_w, hr_h, sx, sy);
            std::fflush(stderr);
        }
    }

    void restore_if_owner(uint64_t conn_id) {
        if (!scaled_ || (conn_id != 0 && conn_id != owner_conn_id_)) return;
        restore_all();
    }

    void restore_all() {
        if (!scaled_) return;
        const uint32_t dnum = active_display_;
        scaled_ = false;
        owner_conn_id_ = 0;
        active_display_ = 0;
        cur_sx_ = 1.0f;
        cur_sy_ = 1.0f;
        if (dnum >= 1 && set_display_touch_ctm(dnum, 1.0f, 1.0f)) {
            std::fprintf(stderr, "[ally-fg-npud] Restored Gamescope touch CTM on :%u to 1.0\n", dnum);
            std::fflush(stderr);
        }
    }

private:
    struct XIDeviceInfoMin {
        int         deviceid;
        char*       name;
        int         use;
        int         attachment;
        int         enabled;
        int         num_classes;
        void*       classes;
    };

    using FnXOpenDisplay = void* (*)(const char*);
    using FnXCloseDisplay = int (*)(void*);
    using FnXDefaultRootWindow = unsigned long (*)(void*);
    using FnXInternAtom = unsigned long (*)(void*, const char*, int);
    using FnXGetWindowProperty = int (*)(void*, unsigned long, unsigned long, long, long, int,
                                         unsigned long, unsigned long*, int*, unsigned long*,
                                         unsigned long*, unsigned char**);
    using FnXFree = int (*)(void*);
    using FnXSync = int (*)(void*, int);
    using FnXErrorHandler = int (*)(void*, void*);
    using FnXSetErrorHandler = FnXErrorHandler (*)(FnXErrorHandler);
    using FnXIOErrorHandler = int (*)(void*);
    using FnXSetIOErrorHandler = FnXIOErrorHandler (*)(FnXIOErrorHandler);
    using FnXIQueryDevice = XIDeviceInfoMin* (*)(void*, int, int*);
    using FnXIFreeDeviceInfo = void (*)(XIDeviceInfoMin*);
    using FnXIChangeProperty = void (*)(void*, int, unsigned long, unsigned long, int, int,
                                        const unsigned char*, int);

    static inline thread_local sigjmp_buf g_xio_env_;
    static inline thread_local bool g_xio_armed_ = false;

    static int quiet_x_error_handler(void*, void*) { return 0; }
    static int quiet_xio_error_handler(void*) {
        if (g_xio_armed_) {
            g_xio_armed_ = false;
            siglongjmp(g_xio_env_, 1);
        }
        return 0;
    }

    bool ensure_libs() {
        if (libs_attempted_) return libs_ok_;
        libs_attempted_ = true;
        x11_dl_ = dlopen("libX11.so.6", RTLD_LAZY);
        xi_dl_  = dlopen("libXi.so.6", RTLD_LAZY);
        if (!x11_dl_ || !xi_dl_) return false;
        pXOpenDisplay       = reinterpret_cast<FnXOpenDisplay>(dlsym(x11_dl_, "XOpenDisplay"));
        pXCloseDisplay      = reinterpret_cast<FnXCloseDisplay>(dlsym(x11_dl_, "XCloseDisplay"));
        pXDefaultRootWindow = reinterpret_cast<FnXDefaultRootWindow>(dlsym(x11_dl_, "XDefaultRootWindow"));
        pXInternAtom        = reinterpret_cast<FnXInternAtom>(dlsym(x11_dl_, "XInternAtom"));
        pXGetWindowProperty = reinterpret_cast<FnXGetWindowProperty>(dlsym(x11_dl_, "XGetWindowProperty"));
        pXFree              = reinterpret_cast<FnXFree>(dlsym(x11_dl_, "XFree"));
        pXSync              = reinterpret_cast<FnXSync>(dlsym(x11_dl_, "XSync"));
        pXSetErrorHandler   = reinterpret_cast<FnXSetErrorHandler>(dlsym(x11_dl_, "XSetErrorHandler"));
        pXSetIOErrorHandler = reinterpret_cast<FnXSetIOErrorHandler>(dlsym(x11_dl_, "XSetIOErrorHandler"));
        pXIQueryDevice      = reinterpret_cast<FnXIQueryDevice>(dlsym(xi_dl_, "XIQueryDevice"));
        pXIFreeDeviceInfo   = reinterpret_cast<FnXIFreeDeviceInfo>(dlsym(xi_dl_, "XIFreeDeviceInfo"));
        pXIChangeProperty   = reinterpret_cast<FnXIChangeProperty>(dlsym(xi_dl_, "XIChangeProperty"));
        libs_ok_ = pXOpenDisplay && pXCloseDisplay && pXDefaultRootWindow && pXInternAtom
                && pXGetWindowProperty && pXFree && pXSync && pXIQueryDevice
                && pXIFreeDeviceInfo && pXIChangeProperty;
        if (libs_ok_ && pXSetErrorHandler) {
            pXSetErrorHandler(&quiet_x_error_handler);
        }
        if (libs_ok_ && pXSetIOErrorHandler) {
            pXSetIOErrorHandler(&quiet_xio_error_handler);
        }
        return libs_ok_;
    }

    bool set_display_touch_ctm(uint32_t display_num, float sx, float sy) {
        if (display_num < 1 || display_num > 64 || !ensure_libs()) return false;
        char sock_path[64];
        std::snprintf(sock_path, sizeof(sock_path), "/tmp/.X11-unix/X%u", display_num);
        if (access(sock_path, R_OK | W_OK) != 0) return false;

        char dname[32];
        std::snprintf(dname, sizeof(dname), ":%u", display_num);

        // Guard against libX11's fatal XIOError calling exit(1) if a nested Xwayland exits mid-call
        if (sigsetjmp(g_xio_env_, 1) != 0) {
            g_xio_armed_ = false;
            return false;
        }
        g_xio_armed_ = true;

        void* dpy = pXOpenDisplay(dname);
        if (!dpy) {
            g_xio_armed_ = false;
            return false;
        }

        bool changed = false;
        const unsigned long root = pXDefaultRootWindow(dpy);
        const unsigned long gs_atom = pXInternAtom(dpy, "GAMESCOPE_XWAYLAND_SERVER_ID", 1);
        if (gs_atom != 0) {
            unsigned long atype = 0, nitems = 0, bytes_after = 0;
            int afmt = 0;
            unsigned char* prop = nullptr;
            // XA_CARDINAL = 6
            if (pXGetWindowProperty(dpy, root, gs_atom, 0, 1, 0, 6,
                                    &atype, &afmt, &nitems, &bytes_after, &prop) == 0
                && prop && nitems == 1 && afmt == 32) {
                unsigned long srv_id = 0;
                std::memcpy(&srv_id, prop, sizeof(srv_id));
                if (srv_id >= 1) {
                    const unsigned long ctm_atom = pXInternAtom(dpy, "Coordinate Transformation Matrix", 0);
                    const unsigned long flt_atom = pXInternAtom(dpy, "FLOAT", 0);
                    if (ctm_atom != 0 && flt_atom != 0) {
                        int ndevs = 0;
                        XIDeviceInfoMin* devs = pXIQueryDevice(dpy, 0 /* XIAllDevices */, &ndevs);
                        if (devs) {
                            const float mat[9] = {sx, 0.0f, 0.0f, 0.0f, sy, 0.0f, 0.0f, 0.0f, 1.0f};
                            for (int i = 0; i < ndevs; ++i) {
                                if (devs[i].name && std::strncmp(devs[i].name, "xwayland-touch", 14) == 0) {
                                    pXIChangeProperty(dpy, devs[i].deviceid, ctm_atom, flt_atom,
                                                      32, 0 /* PropModeReplace */,
                                                      reinterpret_cast<const unsigned char*>(mat), 9);
                                    changed = true;
                                }
                            }
                            pXIFreeDeviceInfo(devs);
                        }
                        if (changed) pXSync(dpy, 0);
                    }
                }
            }
            if (prop) pXFree(prop);
        }
        pXCloseDisplay(dpy);
        g_xio_armed_ = false;
        return changed;
    }

    bool libs_attempted_ = false;
    bool libs_ok_ = false;
    void* x11_dl_ = nullptr;
    void* xi_dl_ = nullptr;
    FnXOpenDisplay pXOpenDisplay = nullptr;
    FnXCloseDisplay pXCloseDisplay = nullptr;
    FnXDefaultRootWindow pXDefaultRootWindow = nullptr;
    FnXInternAtom pXInternAtom = nullptr;
    FnXGetWindowProperty pXGetWindowProperty = nullptr;
    FnXFree pXFree = nullptr;
    FnXSync pXSync = nullptr;
    FnXSetErrorHandler pXSetErrorHandler = nullptr;
    FnXSetIOErrorHandler pXSetIOErrorHandler = nullptr;
    FnXIQueryDevice pXIQueryDevice = nullptr;
    FnXIFreeDeviceInfo pXIFreeDeviceInfo = nullptr;
    FnXIChangeProperty pXIChangeProperty = nullptr;

    bool scaled_ = false;
    uint64_t owner_conn_id_ = 0;
    uint32_t active_display_ = 0;
    float cur_sx_ = 1.0f;
    float cur_sy_ = 1.0f;
};

// =========================================================================
// IEEE-754 f32 -> f16
// =========================================================================
inline uint16_t f32_to_f16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu);
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t new_exp = exp - 112;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        uint32_t m = (mant | 0x00800000u) >> (13 - new_exp);
        return static_cast<uint16_t>(sign | ((m + 1u) >> 1));
    }
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        int32_t e2 = new_exp + 1;
        if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(e2) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(new_exp) << 10) | static_cast<uint16_t>(rounded >> 13));
}

// =========================================================================
// Persistent 4-thread pool (0% idle CPU, used by SR/Omni S2D pack & LUT unpack)
// =========================================================================
class CpuPool {
public:
    explicit CpuPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        for (int i = 1; i < n_threads_; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }
    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            shutdown_ = true;
            fn_ = nullptr;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    template <typename Fn>
    void parallel_for(int n_chunks, Fn&& fn) {
        if (n_threads_ == 1 || n_chunks <= 1) {
            for (int c = 0; c < n_chunks; ++c) fn(c);
            return;
        }
        next_chunk_.store(0, std::memory_order_relaxed);
        done_workers_.store(0, std::memory_order_release);
        std::function<void(int)> bound(std::ref(fn));
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &bound;
            total_chunks_ = n_chunks;
            gen_++;
        }
        cv_.notify_all();
        for (;;) {
            int c = next_chunk_.fetch_add(1, std::memory_order_relaxed);
            if (c >= n_chunks) break;
            fn(c);
        }
        const int target = n_threads_ - 1;
        int spins = 0;
        while (done_workers_.load(std::memory_order_acquire) < target) {
            if (spins < 64) {
                ++spins;
                __builtin_ia32_pause();
            } else {
                std::this_thread::yield();
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        fn_ = nullptr;
    }

private:
    void worker_loop() {
        uint64_t seen_gen = 0;
        for (;;) {
            std::function<void(int)>* task = nullptr;
            int total = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != seen_gen || shutdown_; });
                if (shutdown_) return;
                seen_gen = gen_;
                task = fn_;
                total = total_chunks_;
            }
            if (task) {
                for (;;) {
                    int c = next_chunk_.fetch_add(1, std::memory_order_relaxed);
                    if (c >= total) break;
                    (*task)(c);
                }
            }
            done_workers_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
    std::function<void(int)>* fn_ = nullptr;
    int total_chunks_ = 0;
    uint64_t gen_ = 0;
    bool shutdown_ = false;
    std::atomic<int> next_chunk_{0};
    std::atomic<int> done_workers_{0};
};

inline bool is_scene_cut(float mean_diff, float rgb_hist_l1) {
    return mean_diff > 0.16f
        || (mean_diff > 0.035f && rgb_hist_l1 > 0.28f)
        || (mean_diff > 0.025f && rgb_hist_l1 > 0.42f);
}

// =========================================================================
// AMD XDNA 2 NPU Engine (XDNA-Omni v2 + XDNA-TSR-1.5x + XDNA-VFI v1)
// =========================================================================
class NpuEngine {
public:
    NpuEngine(std::string base_dir, std::string model_dir, std::string runtime_dir, std::string ep_lib_path)
        : base_dir_(std::move(base_dir)),
          model_dir_(std::move(model_dir)),
          runtime_dir_(std::move(runtime_dir)),
          ep_lib_path_(std::move(ep_lib_path)),
          pool_(4),
          mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
          // XDNA-VFI v1 buffers (3-frame signed INT8 ring)
          xv_m1_(3 * allyfg::XV_ENC_H * allyfg::XV_ENC_W, 0),
          xv_0_(3 * allyfg::XV_ENC_H * allyfg::XV_ENC_W, 0),
          xv_1_(3 * allyfg::XV_ENC_H * allyfg::XV_ENC_W, 0) {
        init_luts();
    }

    bool has_xdna_model() const {
        return file_exists(xdna_model_path());
    }

    std::string sr_model_path() const {
        std::string p360 = model_dir_ + "/xdna_tsr_15x_640x360_int8.onnx";
        if (file_exists(p360)) return p360;
        std::string p384 = model_dir_ + "/xdna_tsr_15x_640x384_int8.onnx";
        if (file_exists(p384)) return p384;
        return model_dir_ + "/xdna_tsr_15x_int8.onnx";
    }

    bool has_sr_model() const {
        return file_exists(sr_model_path());
    }

    std::string omni_model_path() const {
        return model_dir_ + "/xdna_omni_v1_640x360_int8.onnx";
    }

    bool has_omni_model() const {
        return file_exists(omni_model_path());
    }

    std::string omni_2x_model_path() const {
        return model_dir_ + "/xdna_omni_2x_480x272_int8.onnx";
    }

    bool has_omni_2x_model() const {
        return file_exists(omni_2x_model_path());
    }

    std::string omni_1440p_model_path() const {
        return model_dir_ + "/xdna_omni_1440p_640x360_int8.onnx";
    }

    bool has_omni_1440p_model() const {
        return file_exists(omni_1440p_model_path());
    }

    bool is_loaded() const { return xv_loaded_ || sr_loaded_ || omni_loaded_ || omni_2x_loaded_ || omni_1440p_loaded_; }
    bool xv_loaded() const { return xv_loaded_; }
    uint32_t loaded_models_mask() const {
        return (xv_loaded_ ? allyfg::LOADED_VFI : 0u)
             | (sr_loaded_ ? allyfg::LOADED_TSR : 0u)
             | (omni_loaded_ ? allyfg::LOADED_OMNI : 0u)
             | (omni_2x_loaded_ ? allyfg::LOADED_OMNI_2X : 0u)
             | (omni_1440p_loaded_ ? allyfg::LOADED_OMNI_1440P : 0u)
             | (concurrent_sr_vfi_unsupported_ ? allyfg::LOADED_NO_CONCURRENT_SR_VFI : 0u);
    }
    bool concurrent_sr_vfi_unsupported() const { return concurrent_sr_vfi_unsupported_; }
    uint32_t active_model_id() const { return active_model_; }

    void ensure_env() {
        if (env_) return;
        auto local_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ally_fg_npud");
        local_env->RegisterExecutionProviderLibrary("VitisAIExecutionProvider", ep_lib_path_);
        auto devs = local_env->GetEpDevices();
        std::vector<Ort::ConstEpDevice> local_devs;
        for (const auto& d : devs) {
            if (std::string(d.EpName()) == "VitisAIExecutionProvider") {
                local_devs.push_back(d);
                break;
            }
        }
        if (local_devs.empty()) {
            throw std::runtime_error("VitisAIExecutionProvider device not found");
        }
        env_ = std::move(local_env);
        npu_devs_ = std::move(local_devs);
    }

    void ensure_xdna_loaded() {
        if (xv_loaded_) return;
        if (!file_exists(xdna_model_path())) {
            throw std::runtime_error("XDNA-VFI v1 ONNX model not installed");
        }
        auto t0 = Clock::now();
        ensure_env();

        std::string cache_dir = base_dir_ + "/cache";
        mkdir(cache_dir.c_str(), 0755);

        // Include fast FNV-1a content hash of ONNX in cache_key so updated weights auto-recompile
        uint64_t h = 14695981039346656037ULL;
        {
            std::ifstream mf(xdna_model_path(), std::ios::binary);
            char buf[65536];
            while (mf) {
                mf.read(buf, sizeof(buf));
                std::streamsize n = mf.gcount();
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= static_cast<uint8_t>(buf[i]);
                    h *= 1099511628211ULL;
                }
            }
        }
        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_vfi_v1_o2_%016llx", static_cast<unsigned long long>(h));

        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        so.AddConfigEntry("session.inter_op.allow_spinning", "0");

        std::unordered_map<std::string, std::string> opts;
        opts["cache_dir"] = cache_dir;
        opts["cache_key"] = key_buf;
        opts["enable_cache_file_io_in_mem"] = "0";
        opts["target"] = "X2";
        opts["opt_level"] = "2";
        if (file_exists(xclbin_path())) {
            opts["xclbin"] = xclbin_path();
        }
        so.AppendExecutionProvider_V2(*env_, npu_devs_, opts);

        if (concurrent_sr_vfi_unsupported_ && sr_loaded_) {
            unload_sr();
        }
        try {
            sess_xdna_ = std::make_unique<Ort::Session>(*env_, xdna_model_path().c_str(), so);
        } catch (const std::exception&) {
            if (sr_loaded_ || omni_loaded_ || omni_2x_loaded_ || omni_1440p_loaded_) {
                const bool had_sr = sr_loaded_;
                unload_sr();
                unload_omni();
                unload_omni_2x();
                unload_omni_1440p();
                sess_xdna_ = std::make_unique<Ort::Session>(*env_, xdna_model_path().c_str(), so);
                if (had_sr) concurrent_sr_vfi_unsupported_ = true;
            } else {
                throw;
            }
        }
        xv_loaded_ = true;
        active_model_ = allyfg::MODEL_XDNA_VFI;
        reset_vfi_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-VFI v1 (512x288->256x144 XINT8) on AMD XDNA 2 NPU in %.1f ms\n", ms);
        std::fflush(stderr);
    }

    void ensure_sr_loaded() {
        if (sr_loaded_) return;
        std::string mpath = sr_model_path();
        if (!file_exists(mpath)) {
            throw std::runtime_error("XDNA-TSR-1.5x ONNX model not installed");
        }
        auto t0 = Clock::now();
        ensure_env();

        std::string cache_dir = base_dir_ + "/cache";
        mkdir(cache_dir.c_str(), 0755);

        uint64_t h = 14695981039346656037ULL;
        {
            std::ifstream mf(mpath, std::ios::binary);
            char buf[65536];
            while (mf) {
                mf.read(buf, sizeof(buf));
                std::streamsize n = mf.gcount();
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= static_cast<uint8_t>(buf[i]);
                    h *= 1099511628211ULL;
                }
            }
        }
        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_tsr15_o3_%016llx", static_cast<unsigned long long>(h));

        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        so.AddConfigEntry("session.inter_op.allow_spinning", "0");

        std::unordered_map<std::string, std::string> opts;
        opts["cache_dir"] = cache_dir;
        opts["cache_key"] = key_buf;
        opts["enable_cache_file_io_in_mem"] = "0";
        opts["target"] = "X2";
        opts["opt_level"] = "3";
        if (file_exists(xclbin_path())) {
            opts["xclbin"] = xclbin_path();
        }
        so.AppendExecutionProvider_V2(*env_, npu_devs_, opts);

        if (omni_loaded_) {
            unload_omni();
        }
        if (omni_2x_loaded_) {
            unload_omni_2x();
        }
        if (omni_1440p_loaded_) {
            unload_omni_1440p();
        }
        if (concurrent_sr_vfi_unsupported_ && xv_loaded_) {
            unload_xdna();
        }
        try {
            sess_sr_ = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        } catch (const std::exception&) {
            // If XRT columns were busy with XDNA-VFI or XDNA-Omni, unload and retry cleanly
            if (xv_loaded_ || omni_loaded_ || omni_2x_loaded_ || omni_1440p_loaded_) {
                const bool had_xv = xv_loaded_;
                unload_xdna();
                unload_omni();
                unload_omni_2x();
                unload_omni_1440p();
                sess_sr_ = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
                if (had_xv) concurrent_sr_vfi_unsupported_ = true;
            } else {
                throw;
            }
        }

        auto ti = sess_sr_->GetInputTypeInfo(0);
        auto shp = ti.GetTensorTypeAndShapeInfo().GetShape();
        sr_in_h_ = (shp.size() == 4 && shp[2] > 0) ? static_cast<uint32_t>(shp[2]) : allyfg::SR_GRID_H;
        sr_in_w_ = (shp.size() == 4 && shp[3] > 0) ? static_cast<uint32_t>(shp[3]) : allyfg::SR_GRID_W;
        if (sr_in_w_ != allyfg::SR_GRID_W || sr_in_h_ < allyfg::SR_GRID_H || sr_in_h_ > 512u) {
            sess_sr_.reset();
            throw std::runtime_error("Unexpected XDNA-TSR input dimensions");
        }

        const size_t grid_hw = static_cast<size_t>(sr_in_h_) * sr_in_w_;
        sr_curr_.assign(12 * grid_hw, 0);
        sr_prev_.assign(12 * grid_hw, 0);
        sr_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        sr_next_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        sr_loaded_ = true;
        reset_sr_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-TSR-1.5x (640x%u -> 1920x1080 XINT8) on AMD XDNA 2 NPU in %.1f ms\n",
                     sr_in_h_, ms);
        std::fflush(stderr);
    }

    void ensure_omni_loaded() {
        if (omni_loaded_) return;
        std::string mpath = omni_model_path();
        if (!file_exists(mpath)) {
            throw std::runtime_error("XDNA-Omni ONNX model not installed");
        }
        auto t0 = Clock::now();
        ensure_env();

        std::string cache_dir = base_dir_ + "/cache";
        mkdir(cache_dir.c_str(), 0755);

        uint64_t h = 14695981039346656037ULL;
        {
            std::ifstream mf(mpath, std::ios::binary);
            char buf[65536];
            while (mf) {
                mf.read(buf, sizeof(buf));
                std::streamsize n = mf.gcount();
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= static_cast<uint8_t>(buf[i]);
                    h *= 1099511628211ULL;
                }
            }
        }
        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_omni_v1_o3_%016llx", static_cast<unsigned long long>(h));

        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        so.AddConfigEntry("session.inter_op.allow_spinning", "0");

        std::unordered_map<std::string, std::string> opts;
        opts["cache_dir"] = cache_dir;
        opts["cache_key"] = key_buf;
        opts["enable_cache_file_io_in_mem"] = "0";
        opts["target"] = "X2";
        opts["opt_level"] = "3";
        if (file_exists(xclbin_path())) {
            opts["xclbin"] = xclbin_path();
        }
        so.AppendExecutionProvider_V2(*env_, npu_devs_, opts);

        if (omni_2x_loaded_) {
            unload_omni_2x();
        }
        if (omni_1440p_loaded_) {
            unload_omni_1440p();
        }
        try {
            sess_omni_ = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        } catch (const std::exception&) {
            if (sr_loaded_ || xv_loaded_ || omni_2x_loaded_ || omni_1440p_loaded_) {
                unload_sr();
                unload_xdna();
                unload_omni_2x();
                unload_omni_1440p();
                sess_omni_ = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
            } else {
                throw;
            }
        }

        const size_t grid_hw = static_cast<size_t>(allyfg::SR_GRID_H) * allyfg::SR_GRID_W;
        omni_curr_.assign(12 * grid_hw, 0);
        omni_prev_.assign(12 * grid_hw, 0);
        omni_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        omni_next_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        omni_loaded_ = true;
        reset_omni_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-Omni v2 (fused 720p->1080p SR + 320x180 VFI XINT8) on AMD XDNA 2 NPU in %.1f ms\n", ms);
        std::fflush(stderr);
    }

    void ensure_omni_2x_loaded() {
        if (omni_2x_loaded_) return;
        std::string mpath = omni_2x_model_path();
        if (!file_exists(mpath)) {
            throw std::runtime_error("XDNA-Omni-2x ONNX model not installed");
        }
        auto t0 = Clock::now();
        ensure_env();

        std::string cache_dir = base_dir_ + "/cache";
        mkdir(cache_dir.c_str(), 0755);

        uint64_t h = 14695981039346656037ULL;
        {
            std::ifstream mf(mpath, std::ios::binary);
            char buf[65536];
            while (mf) {
                mf.read(buf, sizeof(buf));
                std::streamsize n = mf.gcount();
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= static_cast<uint8_t>(buf[i]);
                    h *= 1099511628211ULL;
                }
            }
        }
        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_omni_2x_o3_%016llx", static_cast<unsigned long long>(h));

        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        so.AddConfigEntry("session.inter_op.allow_spinning", "0");

        std::unordered_map<std::string, std::string> opts;
        opts["cache_dir"] = cache_dir;
        opts["cache_key"] = key_buf;
        opts["enable_cache_file_io_in_mem"] = "0";
        opts["target"] = "X2";
        opts["opt_level"] = "3";
        if (file_exists(xclbin_path())) {
            opts["xclbin"] = xclbin_path();
        }
        so.AppendExecutionProvider_V2(*env_, npu_devs_, opts);

        if (omni_loaded_) {
            unload_omni();
        }
        if (omni_1440p_loaded_) {
            unload_omni_1440p();
        }
        if (sr_loaded_) {
            unload_sr();
        }
        try {
            sess_omni_2x_ = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        } catch (const std::exception&) {
            if (sr_loaded_ || xv_loaded_ || omni_loaded_ || omni_1440p_loaded_) {
                unload_sr();
                unload_xdna();
                unload_omni();
                unload_omni_1440p();
                sess_omni_2x_ = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
            } else {
                throw;
            }
        }

        auto ti = sess_omni_2x_->GetInputTypeInfo(0);
        auto shp = ti.GetTensorTypeAndShapeInfo().GetShape();
        if (shp.size() != 4 || shp[1] != 12
            || shp[2] != static_cast<int64_t>(allyfg::SR2X_PAD_H)
            || shp[3] != static_cast<int64_t>(allyfg::SR2X_GRID_W)) {
            sess_omni_2x_.reset();
            throw std::runtime_error("Unexpected XDNA-Omni-2x input dimensions (expected [1,12,272,480])");
        }

        const size_t grid_hw = static_cast<size_t>(allyfg::SR2X_PAD_H) * allyfg::SR2X_GRID_W;
        omni2x_curr_.assign(12 * grid_hw, 0);
        omni2x_prev_.assign(12 * grid_hw, 0);
        omni2x_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        omni2x_next_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        omni_2x_loaded_ = true;
        reset_omni_2x_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-Omni-2x (fused 540p->1080p SR + 240x135 VFI XINT8) on AMD XDNA 2 NPU in %.1f ms\n", ms);
        std::fflush(stderr);
    }

    void ensure_omni_1440p_loaded() {
        if (omni_1440p_loaded_) return;
        std::string mpath = omni_1440p_model_path();
        if (!file_exists(mpath)) {
            throw std::runtime_error("XDNA-Omni 1440p ONNX model not installed");
        }
        auto t0 = Clock::now();
        ensure_env();

        std::string cache_dir = base_dir_ + "/cache";
        mkdir(cache_dir.c_str(), 0755);

        uint64_t h = 14695981039346656037ULL;
        {
            std::ifstream mf(mpath, std::ios::binary);
            char buf[65536];
            while (mf) {
                mf.read(buf, sizeof(buf));
                std::streamsize n = mf.gcount();
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= static_cast<uint8_t>(buf[i]);
                    h *= 1099511628211ULL;
                }
            }
        }
        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_omni_1440p_o3_%016llx", static_cast<unsigned long long>(h));

        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        so.AddConfigEntry("session.inter_op.allow_spinning", "0");

        std::unordered_map<std::string, std::string> opts;
        opts["cache_dir"] = cache_dir;
        opts["cache_key"] = key_buf;
        opts["enable_cache_file_io_in_mem"] = "0";
        opts["target"] = "X2";
        opts["opt_level"] = "3";
        if (file_exists(xclbin_path())) {
            opts["xclbin"] = xclbin_path();
        }
        so.AppendExecutionProvider_V2(*env_, npu_devs_, opts);

        if (omni_loaded_) unload_omni();
        if (omni_2x_loaded_) unload_omni_2x();
        if (sr_loaded_) unload_sr();
        try {
            sess_omni_1440p_ = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        } catch (const std::exception&) {
            if (sr_loaded_ || xv_loaded_ || omni_loaded_ || omni_2x_loaded_) {
                unload_sr();
                unload_xdna();
                unload_omni();
                unload_omni_2x();
                sess_omni_1440p_ = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
            } else {
                throw;
            }
        }

        auto ti = sess_omni_1440p_->GetInputTypeInfo(0);
        auto shp = ti.GetTensorTypeAndShapeInfo().GetShape();
        if (shp.size() != 4 || shp[1] != 12
            || shp[2] != static_cast<int64_t>(allyfg::SR_GRID_H)
            || shp[3] != static_cast<int64_t>(allyfg::SR_GRID_W)) {
            sess_omni_1440p_.reset();
            throw std::runtime_error("Unexpected XDNA-Omni 1440p input dimensions (expected [1,12,360,640])");
        }

        const size_t grid_hw = static_cast<size_t>(allyfg::SR_GRID_H) * allyfg::SR_GRID_W;
        omni1440_curr_.assign(12 * grid_hw, 0);
        omni1440_prev_.assign(12 * grid_hw, 0);
        omni1440_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        omni1440_next_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        omni_1440p_loaded_ = true;
        reset_omni_1440p_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-Omni 1440p (fused 720p->1440p SR + 320x180 VFI XINT8) on AMD XDNA 2 NPU in %.1f ms\n", ms);
        std::fflush(stderr);
    }

    void unload_omni_1440p() {
        if (!omni_1440p_loaded_) return;
        sess_omni_1440p_.reset();
        omni_1440p_loaded_ = false;
        reset_omni_1440p_ring();
    }

    void unload_omni_2x() {
        if (!omni_2x_loaded_) return;
        sess_omni_2x_.reset();
        omni_2x_loaded_ = false;
        reset_omni_2x_ring();
    }

    void unload_omni() {
        if (!omni_loaded_) return;
        sess_omni_.reset();
        omni_loaded_ = false;
        reset_omni_ring();
    }

    void unload_sr() {
        if (!sr_loaded_) return;
        sess_sr_.reset();
        sr_loaded_ = false;
        reset_sr_ring();
    }

    void unload_xdna() {
        if (!xv_loaded_) return;
        sess_xdna_.reset();
        xv_loaded_ = false;
        reset_vfi_ring();
    }

    void unload() {
        if (!is_loaded()) return;
        unload_omni_1440p();
        unload_omni_2x();
        unload_omni();
        unload_sr();
        unload_xdna();
        reset_ring();
        std::fprintf(stderr, "[ally-fg-npud] Unloaded NPU sessions (idle)\n");
        std::fflush(stderr);
    }

    void reset_vfi_ring() {
        primed_ = 0;
        static_streak_ = 0;
        prev_gen_ = 0;
        prev_frame_id_ = 0;
        vfi_owner_ = 0;
    }

    void reset_vfi_ring_if_owner(uint64_t client_key) {
        if (vfi_owner_ == 0 || vfi_owner_ == client_key) reset_vfi_ring();
    }

    void reset_omni_ring() {
        omni_primed_ = false;
        omni_static_streak_ = 0;
        omni_prev_gen_ = 0;
        omni_prev_frame_id_ = 0;
        omni_owner_ = 0;
        std::fill(omni_state_.begin(), omni_state_.end(), static_cast<int8_t>(0));
    }

    void reset_omni_ring_if_owner(uint64_t client_key) {
        if (omni_owner_ == 0 || omni_owner_ == client_key) reset_omni_ring();
    }

    void reset_omni_2x_ring() {
        omni2x_primed_ = false;
        omni2x_static_streak_ = 0;
        omni2x_prev_gen_ = 0;
        omni2x_prev_frame_id_ = 0;
        omni2x_owner_ = 0;
        std::fill(omni2x_state_.begin(), omni2x_state_.end(), static_cast<int8_t>(0));
    }

    void reset_omni_2x_ring_if_owner(uint64_t client_key) {
        if (omni2x_owner_ == 0 || omni2x_owner_ == client_key) reset_omni_2x_ring();
    }

    void reset_omni_1440p_ring() {
        omni1440_primed_ = false;
        omni1440_static_streak_ = 0;
        omni1440_prev_gen_ = 0;
        omni1440_prev_frame_id_ = 0;
        omni1440_owner_ = 0;
        std::fill(omni1440_state_.begin(), omni1440_state_.end(), static_cast<int8_t>(0));
    }

    void reset_omni_1440p_ring_if_owner(uint64_t client_key) {
        if (omni1440_owner_ == 0 || omni1440_owner_ == client_key) reset_omni_1440p_ring();
    }

    void reset_sr_ring() {
        sr_primed_ = false;
        sr_prev_gen_ = 0;
        sr_owner_ = 0;
        std::fill(sr_state_.begin(), sr_state_.end(), static_cast<int8_t>(0));
    }

    void reset_sr_ring_if_owner(uint64_t client_key) {
        if (sr_owner_ == 0 || sr_owner_ == client_key) reset_sr_ring();
    }

    void reset_ring() {
        reset_vfi_ring();
        reset_sr_ring();
        reset_omni_ring();
        reset_omni_2x_ring();
        reset_omni_1440p_ring();
    }

    // ---------------------------------------------------------------------
    // XDNA-Omni 1440p: Single-Pass 720p->1440p (2.0x) SR + optional 320x180 VFI Flow!
    // Serves BOTH OP_SR_PROCESS (fg_slot == nullptr) AND OP_SR_FG_PROCESS!
    // ---------------------------------------------------------------------
    void process_omni_1440p_slot(allyfg::SrShmSlot& sr_slot, allyfg::ShmSlot* fg_slot, uint64_t client_key = 0) {
        sr_slot.ready = 0;
        sr_slot.scene_cut = 0;
        sr_slot.status = 0;
        sr_slot.resp_seq = sr_slot.seq;
        sr_slot.out_w = allyfg::SR_GRID_W;
        sr_slot.out_h = allyfg::SR_GRID_H;
        sr_slot.npu_ms = 0.0f;
        sr_slot.cpu_glue_ms = 0.0f;

        if (fg_slot) {
            fg_slot->status = 0;
            fg_slot->ready = 0;
            fg_slot->scene_cut = 0;
            fg_slot->is_static = 0;
            fg_slot->resp_seq = fg_slot->seq;
            fg_slot->out_model_id = allyfg::MODEL_XDNA_OMNI_1440P;
            fg_slot->out_w = allyfg::OMNI_OUT_W;
            fg_slot->out_h = allyfg::OMNI_OUT_H;
            fg_slot->out_planes = allyfg::OMNI_PLANES;
            fg_slot->npu_ms = 0.0f;
            fg_slot->cpu_glue_ms = 0.0f;
        }

        if (!has_omni_1440p_model() || sr_slot.in_w != allyfg::SR_IN_W || sr_slot.in_h != allyfg::SR_IN_H) {
            sr_slot.status = 1;
            if (fg_slot) fg_slot->status = 1;
            return;
        }

        ensure_omni_1440p_loaded();
        active_model_ = allyfg::MODEL_XDNA_OMNI_1440P;
        omni1440_owner_ = client_key;

        auto t_total = Clock::now();
        const uint64_t scoped_gen = (client_key << 24) ^ sr_slot.gen ^ 0x31343430ULL;
        const bool bgra = (sr_slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const bool skip_static = fg_slot && ((fg_slot->flags & allyfg::FLAG_SKIP_STATIC) != 0);
        constexpr uint32_t GW = allyfg::SR_GRID_W; // 640
        constexpr uint32_t GH = allyfg::SR_GRID_H; // 360
        constexpr size_t plane = static_cast<size_t>(GW) * GH;
        const uint8_t* px = sr_slot.in_pixels;
        const int8_t* lut = u8_to_i8_lut_.data();

        // 1. 4-thread S2D(2) 1280x720 RGBA8 -> INT8 [12, 360, 640]
        pool_.parallel_for(4, [&](int chunk) {
            const uint32_t y0 = (GH * static_cast<uint32_t>(chunk)) / 4u;
            const uint32_t y1 = (GH * static_cast<uint32_t>(chunk + 1)) / 4u;
            for (uint32_t by = y0; by < y1; ++by) {
                const uint8_t* row0 = px + static_cast<size_t>(by * 2u) * allyfg::SR_IN_W * 4u;
                const uint8_t* row1 = row0 + static_cast<size_t>(allyfg::SR_IN_W) * 4u;
                const size_t dst_row = static_cast<size_t>(by) * GW;
                int8_t* c0  = omni1440_curr_.data() + 0  * plane + dst_row;
                int8_t* c1  = omni1440_curr_.data() + 1  * plane + dst_row;
                int8_t* c2  = omni1440_curr_.data() + 2  * plane + dst_row;
                int8_t* c3  = omni1440_curr_.data() + 3  * plane + dst_row;
                int8_t* c4  = omni1440_curr_.data() + 4  * plane + dst_row;
                int8_t* c5  = omni1440_curr_.data() + 5  * plane + dst_row;
                int8_t* c6  = omni1440_curr_.data() + 6  * plane + dst_row;
                int8_t* c7  = omni1440_curr_.data() + 7  * plane + dst_row;
                int8_t* c8  = omni1440_curr_.data() + 8  * plane + dst_row;
                int8_t* c9  = omni1440_curr_.data() + 9  * plane + dst_row;
                int8_t* c10 = omni1440_curr_.data() + 10 * plane + dst_row;
                int8_t* c11 = omni1440_curr_.data() + 11 * plane + dst_row;
                if (bgra) {
                    for (uint32_t bx = 0; bx < GW; ++bx) {
                        const uint8_t* p00 = row0 + bx * 8u;
                        const uint8_t* p01 = p00 + 4u;
                        const uint8_t* p10 = row1 + bx * 8u;
                        const uint8_t* p11 = p10 + 4u;
                        c0[bx]  = lut[p00[2]]; c1[bx]  = lut[p00[1]]; c2[bx]  = lut[p00[0]];
                        c3[bx]  = lut[p01[2]]; c4[bx]  = lut[p01[1]]; c5[bx]  = lut[p01[0]];
                        c6[bx]  = lut[p10[2]]; c7[bx]  = lut[p10[1]]; c8[bx]  = lut[p10[0]];
                        c9[bx]  = lut[p11[2]]; c10[bx] = lut[p11[1]]; c11[bx] = lut[p11[0]];
                    }
                } else {
                    for (uint32_t bx = 0; bx < GW; ++bx) {
                        const uint8_t* p00 = row0 + bx * 8u;
                        const uint8_t* p01 = p00 + 4u;
                        const uint8_t* p10 = row1 + bx * 8u;
                        const uint8_t* p11 = p10 + 4u;
                        c0[bx]  = lut[p00[0]]; c1[bx]  = lut[p00[1]]; c2[bx]  = lut[p00[2]];
                        c3[bx]  = lut[p01[0]]; c4[bx]  = lut[p01[1]]; c5[bx]  = lut[p01[2]];
                        c6[bx]  = lut[p10[0]]; c7[bx]  = lut[p10[1]]; c8[bx]  = lut[p10[2]];
                        c9[bx]  = lut[p11[0]]; c10[bx] = lut[p11[1]]; c11[bx] = lut[p11[2]];
                    }
                }
            }
        });

        // 2. Fast subsampled scene-cut & frozen-frame check
        bool reset_state = (!omni1440_primed_ || scoped_gen != omni1440_prev_gen_);
        bool is_cut = false;
        bool is_st = false;
        if (!reset_state && !skip_static) {
            constexpr float inv256 = 1.0f / 256.0f;
            float sad = 0.0f;
            uint32_t cnt = 0;
            uint32_t h_prev[3][16] = {};
            uint32_t h_curr[3][16] = {};
            for (size_t p = 0; p < plane; p += 29) {
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t idx = static_cast<size_t>(ch) * plane + p;
                    const int a = static_cast<int>(omni1440_prev_[idx]) + 128;
                    const int b = static_cast<int>(omni1440_curr_[idx]) + 128;
                    sad += static_cast<float>(std::abs(b - a)) * inv256;
                    h_prev[ch][a >> 4]++;
                    h_curr[ch][b >> 4]++;
                }
                cnt++;
            }
            const float mean_diff = sad / static_cast<float>(std::max(1u, cnt * 3u));
            if (fg_slot) fg_slot->mean_diff = mean_diff;
            const float inv_cnt = 1.0f / static_cast<float>(std::max(1u, cnt));
            float hist_sum = 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                for (int b = 0; b < 16; ++b) {
                    hist_sum += std::fabs(static_cast<float>(h_curr[ch][b]) - static_cast<float>(h_prev[ch][b])) * inv_cnt;
                }
            }
            const float rgb_hist_l1 = hist_sum / 3.0f;
            is_cut = is_scene_cut(mean_diff, rgb_hist_l1);
            constexpr float FROZEN_DIFF_THR = 0.00015f;
            constexpr uint32_t FROZEN_STREAK_MIN = 30u;
            if (is_cut) {
                reset_state = true;
                sr_slot.scene_cut = 1u;
                if (fg_slot) fg_slot->scene_cut = 1u;
                omni1440_static_streak_ = 0;
                is_st = false;
            } else if (fg_slot && mean_diff < FROZEN_DIFF_THR) {
                if (omni1440_static_streak_ < FROZEN_STREAK_MIN) omni1440_static_streak_++;
                is_st = (omni1440_static_streak_ >= FROZEN_STREAK_MIN);
                if (is_st) fg_slot->is_static = 1u;
            } else {
                omni1440_static_streak_ = 0;
                is_st = false;
            }
        } else {
            if (fg_slot) fg_slot->mean_diff = 0.0f;
            omni1440_static_streak_ = 0;
        }

        if (reset_state) {
            std::memcpy(omni1440_prev_.data(), omni1440_curr_.data(), omni1440_curr_.size());
            std::fill(omni1440_state_.begin(), omni1440_state_.end(), static_cast<int8_t>(0));
        }

        // 3. ONE fused XDNA-Omni 1440p NPU pass -> out_res [48,360,640] + out_state [8,360,640] + out_flow [16,180,320]
        const char* in_n[]  = {"in_curr", "in_prev", "in_state"};
        const char* out_n[] = {"out_res", "out_state", "out_flow"};
        int64_t shp12[] = {1, 12, static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp8[]  = {1, static_cast<int64_t>(allyfg::SR_STATE_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        std::vector<Ort::Value> ins;
        ins.reserve(3);
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni1440_curr_.data(), omni1440_curr_.size(), shp12, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni1440_prev_.data(), omni1440_prev_.size(), shp12, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni1440_state_.data(), omni1440_state_.size(), shp8, 4));

        auto t_npu = Clock::now();
        auto outs = sess_omni_1440p_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, 3);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();

        if (outs.size() != 3) {
            throw std::runtime_error("Unexpected XDNA-Omni 1440p output tensor count");
        }
        auto ti0 = outs[0].GetTensorTypeAndShapeInfo();
        auto ti1 = outs[1].GetTensorTypeAndShapeInfo();
        auto ti2 = outs[2].GetTensorTypeAndShapeInfo();
        if (ti0.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti0.GetElementCount() != allyfg::SR1440_OUT_BYTES) {
            throw std::runtime_error("Unexpected XDNA-Omni 1440p SR residual tensor type/size");
        }
        if (ti1.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti1.GetElementCount() != omni1440_next_state_.size()) {
            throw std::runtime_error("Unexpected XDNA-Omni 1440p state tensor type/size");
        }
        constexpr size_t OHW = allyfg::OMNI_OUT_HW;
        if (ti2.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti2.GetElementCount() != 16 * OHW) {
            throw std::runtime_error("Unexpected XDNA-Omni 1440p flow tensor type/size");
        }

        // 4. Copy 11.06 MB 4x4 SR residual + recurrent state
        std::memcpy(sr_slot.out_res_i8, outs[0].GetTensorData<int8_t>(), allyfg::SR1440_OUT_BYTES);
        std::memcpy(omni1440_next_state_.data(), outs[1].GetTensorData<int8_t>(), omni1440_next_state_.size());
        sr_slot.ready = 1u;

        // 5. Pack 320x180 4-plane RGBA16F flow/logits/aux via LUTs when FG is requested
        if (fg_slot) {
            const bool emit_flow = (!reset_state && !is_st);
            if (emit_flow) {
                const int8_t* raw = outs[2].GetTensorData<int8_t>();
                uint16_t* pack_a   = fg_slot->out_pack_f16;
                uint16_t* pack_b   = pack_a   + OHW * 4;
                uint16_t* pack_c   = pack_b   + OHW * 4;
                uint16_t* pack_aux = pack_c   + OHW * 4;

                const uint16_t* lf = lut_flow_f16_.data()  + 128;
                const uint16_t* ll = lut_logit_f16_.data() + 128;
                const uint16_t* la = lut_acc_f16_.data()   + 128;
                const uint16_t* ls = lut_sig6_f16_.data()  + 128;

                pool_.parallel_for(4, [&](int chunk) {
                    const size_t i0 = (OHW * static_cast<size_t>(chunk)) / 4u;
                    const size_t i1 = (OHW * static_cast<size_t>(chunk + 1)) / 4u;
                    for (size_t i = i0; i < i1; ++i) {
                        const size_t d = i * 4;
                        pack_a[d + 0]   = lf[raw[ 0 * OHW + i]];
                        pack_a[d + 1]   = lf[raw[ 1 * OHW + i]];
                        pack_a[d + 2]   = lf[raw[ 2 * OHW + i]];
                        pack_a[d + 3]   = lf[raw[ 3 * OHW + i]];
                        pack_b[d + 0]   = lf[raw[ 4 * OHW + i]];
                        pack_b[d + 1]   = lf[raw[ 5 * OHW + i]];
                        pack_b[d + 2]   = lf[raw[ 6 * OHW + i]];
                        pack_b[d + 3]   = lf[raw[ 7 * OHW + i]];
                        pack_c[d + 0]   = ll[raw[ 8 * OHW + i]];
                        pack_c[d + 1]   = ll[raw[ 9 * OHW + i]];
                        pack_c[d + 2]   = ll[raw[10 * OHW + i]];
                        pack_c[d + 3]   = ll[raw[11 * OHW + i]];
                        pack_aux[d + 0] = la[raw[12 * OHW + i]];
                        pack_aux[d + 1] = la[raw[13 * OHW + i]];
                        pack_aux[d + 2] = ls[raw[14 * OHW + i]];
                        pack_aux[d + 3] = ls[raw[15 * OHW + i]];
                    }
                });
                fg_slot->pair_a = omni1440_prev_frame_id_;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            } else if (is_cut || is_st) {
                fg_slot->pair_a = omni1440_prev_frame_id_;
                fg_slot->pair_b = fg_slot->seq;
            }
        }

        if (!is_st) {
            std::swap(omni1440_prev_, omni1440_curr_);
            std::swap(omni1440_state_, omni1440_next_state_);
            if (fg_slot) omni1440_prev_frame_id_ = fg_slot->seq;
        }
        omni1440_primed_ = true;
        omni1440_prev_gen_ = scoped_gen;

        double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total).count();
        float cpu_ms = static_cast<float>(std::max(0.0, total_ms - npu_ms));
        sr_slot.npu_ms = static_cast<float>(npu_ms);
        sr_slot.cpu_glue_ms = cpu_ms;
        if (fg_slot) {
            fg_slot->npu_ms = static_cast<float>(npu_ms);
            fg_slot->cpu_glue_ms = cpu_ms;
        }
    }

    // ---------------------------------------------------------------------
    // XDNA-Omni-2x: Single-Pass 540p->1080p SR + optional 240x135 VFI Flow!
    // Serves BOTH OP_SR_PROCESS (fg_slot == nullptr) AND OP_SR_FG_PROCESS!
    // ---------------------------------------------------------------------
    void process_omni_2x_slot(allyfg::SrShmSlot& sr_slot, allyfg::ShmSlot* fg_slot, uint64_t client_key = 0) {
        sr_slot.ready = 0;
        sr_slot.scene_cut = 0;
        sr_slot.status = 0;
        sr_slot.resp_seq = sr_slot.seq;
        sr_slot.out_w = allyfg::SR2X_GRID_W;
        sr_slot.out_h = allyfg::SR2X_GRID_H;
        sr_slot.npu_ms = 0.0f;
        sr_slot.cpu_glue_ms = 0.0f;

        if (fg_slot) {
            fg_slot->status = 0;
            fg_slot->ready = 0;
            fg_slot->scene_cut = 0;
            fg_slot->is_static = 0;
            fg_slot->resp_seq = fg_slot->seq;
            fg_slot->out_model_id = allyfg::MODEL_XDNA_OMNI_2X;
            fg_slot->out_w = allyfg::OMNI2X_OUT_W;
            fg_slot->out_h = allyfg::OMNI2X_OUT_H;
            fg_slot->out_planes = allyfg::OMNI2X_PLANES;
            fg_slot->npu_ms = 0.0f;
            fg_slot->cpu_glue_ms = 0.0f;
        }

        if (!has_omni_2x_model() || sr_slot.in_w != allyfg::SR2X_IN_W || sr_slot.in_h != allyfg::SR2X_IN_H) {
            sr_slot.status = 1;
            if (fg_slot) fg_slot->status = 1;
            return;
        }

        ensure_omni_2x_loaded();
        active_model_ = allyfg::MODEL_XDNA_OMNI_2X;
        omni2x_owner_ = client_key;

        auto t_total = Clock::now();
        const uint64_t scoped_gen = (client_key << 24) ^ sr_slot.gen ^ 0x4F4D3258ULL;
        const bool bgra = (sr_slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const bool skip_static = fg_slot ? ((fg_slot->flags & allyfg::FLAG_SKIP_STATIC) != 0) : false;
        constexpr uint32_t GW = allyfg::SR2X_GRID_W; // 480
        constexpr uint32_t GH = allyfg::SR2X_GRID_H; // 270 active rows
        constexpr uint32_t PH = allyfg::SR2X_PAD_H;  // 272 padded NPU rows
        constexpr size_t pad_plane = static_cast<size_t>(GW) * PH;
        constexpr size_t act_plane = static_cast<size_t>(GW) * GH;
        const uint8_t* px = sr_slot.in_pixels;
        const int8_t* lut = u8_to_i8_lut_.data();

        // 1. 4-thread S2D(2) RGBA8/BGRA8 (960x540) -> INT8 [12, 272, 480]
        pool_.parallel_for(4, [&](int chunk) {
            const uint32_t y0 = (GH * static_cast<uint32_t>(chunk)) / 4u;
            const uint32_t y1 = (GH * static_cast<uint32_t>(chunk + 1)) / 4u;
            for (uint32_t by = y0; by < y1; ++by) {
                const uint8_t* row0 = px + static_cast<size_t>(by * 2u) * allyfg::SR2X_IN_W * 4u;
                const uint8_t* row1 = row0 + static_cast<size_t>(allyfg::SR2X_IN_W) * 4u;
                const size_t dst_row = static_cast<size_t>(by) * GW;
                int8_t* c0  = omni2x_curr_.data() + 0  * pad_plane + dst_row;
                int8_t* c1  = omni2x_curr_.data() + 1  * pad_plane + dst_row;
                int8_t* c2  = omni2x_curr_.data() + 2  * pad_plane + dst_row;
                int8_t* c3  = omni2x_curr_.data() + 3  * pad_plane + dst_row;
                int8_t* c4  = omni2x_curr_.data() + 4  * pad_plane + dst_row;
                int8_t* c5  = omni2x_curr_.data() + 5  * pad_plane + dst_row;
                int8_t* c6  = omni2x_curr_.data() + 6  * pad_plane + dst_row;
                int8_t* c7  = omni2x_curr_.data() + 7  * pad_plane + dst_row;
                int8_t* c8  = omni2x_curr_.data() + 8  * pad_plane + dst_row;
                int8_t* c9  = omni2x_curr_.data() + 9  * pad_plane + dst_row;
                int8_t* c10 = omni2x_curr_.data() + 10 * pad_plane + dst_row;
                int8_t* c11 = omni2x_curr_.data() + 11 * pad_plane + dst_row;
                if (bgra) {
                    for (uint32_t bx = 0; bx < GW; ++bx) {
                        const uint8_t* p00 = row0 + bx * 8u;
                        const uint8_t* p01 = p00 + 4u;
                        const uint8_t* p10 = row1 + bx * 8u;
                        const uint8_t* p11 = p10 + 4u;
                        c0[bx]  = lut[p00[2]]; c1[bx]  = lut[p00[1]]; c2[bx]  = lut[p00[0]];
                        c3[bx]  = lut[p01[2]]; c4[bx]  = lut[p01[1]]; c5[bx]  = lut[p01[0]];
                        c6[bx]  = lut[p10[2]]; c7[bx]  = lut[p10[1]]; c8[bx]  = lut[p10[0]];
                        c9[bx]  = lut[p11[2]]; c10[bx] = lut[p11[1]]; c11[bx] = lut[p11[0]];
                    }
                } else {
                    for (uint32_t bx = 0; bx < GW; ++bx) {
                        const uint8_t* p00 = row0 + bx * 8u;
                        const uint8_t* p01 = p00 + 4u;
                        const uint8_t* p10 = row1 + bx * 8u;
                        const uint8_t* p11 = p10 + 4u;
                        c0[bx]  = lut[p00[0]]; c1[bx]  = lut[p00[1]]; c2[bx]  = lut[p00[2]];
                        c3[bx]  = lut[p01[0]]; c4[bx]  = lut[p01[1]]; c5[bx]  = lut[p01[2]];
                        c6[bx]  = lut[p10[0]]; c7[bx]  = lut[p10[1]]; c8[bx]  = lut[p10[2]];
                        c9[bx]  = lut[p11[0]]; c10[bx] = lut[p11[1]]; c11[bx] = lut[p11[2]];
                    }
                }
            }
        });

        // Bottom-replicate LR row 539 into S2D pad rows 270..271 (exact match to F.pad(..., mode="replicate") + s2d_2x!)
        // In S2D row 269, channels 6..11 hold LR row 539; padded rows 270..271 have row0 = row1 = LR row 539.
        for (uint32_t sub = 0; sub < 6u; ++sub) {
            const int8_t* src_bot = omni2x_curr_.data() + (6u + sub) * pad_plane + static_cast<size_t>(GH - 1u) * GW;
            for (uint32_t by = GH; by < PH; ++by) {
                std::memcpy(omni2x_curr_.data() + sub * pad_plane + static_cast<size_t>(by) * GW, src_bot, GW);
                std::memcpy(omni2x_curr_.data() + (6u + sub) * pad_plane + static_cast<size_t>(by) * GW, src_bot, GW);
            }
        }

        // 2. Fast subsampled scene-cut & static check over active 480x270 rows
        bool reset_state = (!omni2x_primed_ || scoped_gen != omni2x_prev_gen_);
        bool is_cut = false;
        bool is_st = false;
        if (!reset_state && !skip_static) {
            constexpr float inv256 = 1.0f / 256.0f;
            float sad = 0.0f;
            uint32_t cnt = 0;
            uint32_t h_prev[3][16] = {};
            uint32_t h_curr[3][16] = {};
            for (size_t p = 0; p < act_plane; p += 23) {
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t idx = static_cast<size_t>(ch) * pad_plane + p;
                    const int a = static_cast<int>(omni2x_prev_[idx]) + 128;
                    const int b = static_cast<int>(omni2x_curr_[idx]) + 128;
                    sad += static_cast<float>(std::abs(b - a)) * inv256;
                    h_prev[ch][a >> 4]++;
                    h_curr[ch][b >> 4]++;
                }
                cnt++;
            }
            const float mean_diff = sad / static_cast<float>(std::max(1u, cnt * 3u));
            if (fg_slot) fg_slot->mean_diff = mean_diff;
            const float inv_cnt = 1.0f / static_cast<float>(std::max(1u, cnt));
            float hist_sum = 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                for (int b = 0; b < 16; ++b) {
                    hist_sum += std::fabs(static_cast<float>(h_curr[ch][b]) - static_cast<float>(h_prev[ch][b])) * inv_cnt;
                }
            }
            const float rgb_hist_l1 = hist_sum / 3.0f;
            is_cut = is_scene_cut(mean_diff, rgb_hist_l1);
            // Fused XDNA-Omni-2x runs the NPU every frame for SR anyway, so skipping FG flow saves
            // zero NPU time while causing 1x/2x judder on slow pans or dark indoor scenes. Only
            // pause interpolation when the image is genuinely frozen for >= 30 consecutive frames,
            // with zero sticky hysteresis so motion resumes on the very first moving frame.
            constexpr float FROZEN_DIFF_THR = 0.00015f;
            constexpr uint32_t FROZEN_STREAK_MIN = 30u;
            if (is_cut) {
                reset_state = true;
                sr_slot.scene_cut = 1u;
                if (fg_slot) fg_slot->scene_cut = 1u;
                omni2x_static_streak_ = 0;
                is_st = false;
            } else if (fg_slot != nullptr && mean_diff < FROZEN_DIFF_THR) {
                if (omni2x_static_streak_ < FROZEN_STREAK_MIN) omni2x_static_streak_++;
                is_st = (omni2x_static_streak_ >= FROZEN_STREAK_MIN);
                if (is_st) fg_slot->is_static = 1u;
            } else {
                omni2x_static_streak_ = 0;
                is_st = false;
            }
        } else {
            if (fg_slot) fg_slot->mean_diff = 0.0f;
            omni2x_static_streak_ = 0;
        }

        if (reset_state) {
            std::memcpy(omni2x_prev_.data(), omni2x_curr_.data(), omni2x_curr_.size());
            std::fill(omni2x_state_.begin(), omni2x_state_.end(), static_cast<int8_t>(0));
        }

        // 3. ONE fused XDNA-Omni-2x NPU pass (~6.8 ms) -> emits out_res + out_state + out_flow!
        const char* in_n[]  = {"in_curr", "in_prev", "in_state"};
        const char* out_n[] = {"out_res", "out_state", "out_flow"};
        int64_t shp12[] = {1, 12, static_cast<int64_t>(PH), static_cast<int64_t>(GW)};
        int64_t shp8[]  = {1, static_cast<int64_t>(allyfg::SR_STATE_CH), static_cast<int64_t>(PH), static_cast<int64_t>(GW)};
        std::vector<Ort::Value> ins;
        ins.reserve(3);
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni2x_curr_.data(), omni2x_curr_.size(), shp12, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni2x_prev_.data(), omni2x_prev_.size(), shp12, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni2x_state_.data(), omni2x_state_.size(), shp8, 4));

        auto t_npu = Clock::now();
        auto outs = sess_omni_2x_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, 3);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();

        if (outs.size() != 3) {
            throw std::runtime_error("Unexpected XDNA-Omni-2x output tensor count");
        }
        auto ti0 = outs[0].GetTensorTypeAndShapeInfo();
        auto ti1 = outs[1].GetTensorTypeAndShapeInfo();
        auto ti2 = outs[2].GetTensorTypeAndShapeInfo();
        constexpr size_t SRC_FHW = static_cast<size_t>(allyfg::OMNI2X_PAD_H) * allyfg::OMNI2X_OUT_W; // 136 * 240
        constexpr size_t DST_FHW = allyfg::OMNI2X_OUT_HW;                                            // 135 * 240
        if (ti0.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
            || ti0.GetElementCount() != static_cast<size_t>(allyfg::SR2X_RES_CH) * pad_plane) {
            throw std::runtime_error("Unexpected XDNA-Omni-2x SR residual tensor type/size");
        }
        if (ti1.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
            || ti1.GetElementCount() != omni2x_next_state_.size()) {
            throw std::runtime_error("Unexpected XDNA-Omni-2x state tensor type/size");
        }
        if (ti2.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8
            || ti2.GetElementCount() != 16 * SRC_FHW) {
            throw std::runtime_error("Unexpected XDNA-Omni-2x flow tensor type/size");
        }

        // 4. Copy top 270 active rows per channel of SR residual (48*270*480 == 6,220,800 == SR_OUT_BYTES!)
        const int8_t* raw_res = outs[0].GetTensorData<int8_t>();
        for (uint32_t ch = 0; ch < allyfg::SR2X_RES_CH; ++ch) {
            std::memcpy(sr_slot.out_res_i8 + static_cast<size_t>(ch) * act_plane,
                        raw_res + static_cast<size_t>(ch) * pad_plane,
                        act_plane);
        }
        std::memcpy(omni2x_next_state_.data(), outs[1].GetTensorData<int8_t>(), omni2x_next_state_.size());
        sr_slot.ready = 1u;

        // 5. If FG requested, pack top 135 active rows (240x135) of 4-plane RGBA16F flow/logits/aux via LUTs
        if (fg_slot) {
            const bool emit_flow = (!reset_state && !is_st);
            if (emit_flow) {
                const int8_t* raw = outs[2].GetTensorData<int8_t>();
                uint16_t* pack_a   = fg_slot->out_pack_f16;
                uint16_t* pack_b   = pack_a   + DST_FHW * 4;
                uint16_t* pack_c   = pack_b   + DST_FHW * 4;
                uint16_t* pack_aux = pack_c   + DST_FHW * 4;

                const uint16_t* lf = lut_flow_f16_.data()  + 128;
                const uint16_t* ll = lut_logit_f16_.data() + 128;
                const uint16_t* la = lut_acc_f16_.data()   + 128;
                const uint16_t* ls = lut_sig6_f16_.data()  + 128;

                pool_.parallel_for(4, [&](int chunk) {
                    const size_t i0 = (DST_FHW * static_cast<size_t>(chunk)) / 4u;
                    const size_t i1 = (DST_FHW * static_cast<size_t>(chunk + 1)) / 4u;
                    for (size_t i = i0; i < i1; ++i) {
                        const size_t d = i * 4;
                        pack_a[d + 0]   = lf[raw[ 0 * SRC_FHW + i]];
                        pack_a[d + 1]   = lf[raw[ 1 * SRC_FHW + i]];
                        pack_a[d + 2]   = lf[raw[ 2 * SRC_FHW + i]];
                        pack_a[d + 3]   = lf[raw[ 3 * SRC_FHW + i]];
                        pack_b[d + 0]   = lf[raw[ 4 * SRC_FHW + i]];
                        pack_b[d + 1]   = lf[raw[ 5 * SRC_FHW + i]];
                        pack_b[d + 2]   = lf[raw[ 6 * SRC_FHW + i]];
                        pack_b[d + 3]   = lf[raw[ 7 * SRC_FHW + i]];
                        pack_c[d + 0]   = ll[raw[ 8 * SRC_FHW + i]];
                        pack_c[d + 1]   = ll[raw[ 9 * SRC_FHW + i]];
                        pack_c[d + 2]   = ll[raw[10 * SRC_FHW + i]];
                        pack_c[d + 3]   = ll[raw[11 * SRC_FHW + i]];
                        pack_aux[d + 0] = la[raw[12 * SRC_FHW + i]];
                        pack_aux[d + 1] = la[raw[13 * SRC_FHW + i]];
                        pack_aux[d + 2] = ls[raw[14 * SRC_FHW + i]];
                        pack_aux[d + 3] = ls[raw[15 * SRC_FHW + i]];
                    }
                });
                fg_slot->pair_a = omni2x_prev_frame_id_;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            } else if (is_cut || is_st) {
                fg_slot->pair_a = omni2x_prev_frame_id_;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            }
        }

        if (!is_st) {
            std::swap(omni2x_prev_, omni2x_curr_);
            std::swap(omni2x_state_, omni2x_next_state_);
            if (fg_slot) omni2x_prev_frame_id_ = fg_slot->seq;
        }
        omni2x_primed_ = true;
        omni2x_prev_gen_ = scoped_gen;

        double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total).count();
        float cpu_ms = static_cast<float>(std::max(0.0, tot_ms - npu_ms));
        sr_slot.npu_ms = static_cast<float>(npu_ms);
        sr_slot.cpu_glue_ms = cpu_ms;
        if (fg_slot) {
            fg_slot->npu_ms = static_cast<float>(npu_ms);
            fg_slot->cpu_glue_ms = cpu_ms;
        }
    }

    // ---------------------------------------------------------------------
    // XDNA-Omni v1: Single-Pass Fused 720p->1080p SR + 320x180 VFI Flow!
    // ---------------------------------------------------------------------
    void process_omni_slot(allyfg::SrShmSlot& sr_slot, allyfg::ShmSlot& fg_slot, uint64_t client_key = 0) {
        sr_slot.ready = 0;
        sr_slot.scene_cut = 0;
        sr_slot.status = 0;
        sr_slot.resp_seq = sr_slot.seq;
        sr_slot.out_w = allyfg::SR_GRID_W;
        sr_slot.out_h = allyfg::SR_GRID_H;
        sr_slot.npu_ms = 0.0f;
        sr_slot.cpu_glue_ms = 0.0f;

        fg_slot.status = 0;
        fg_slot.ready = 0;
        fg_slot.scene_cut = 0;
        fg_slot.is_static = 0;
        fg_slot.resp_seq = fg_slot.seq;
        fg_slot.out_model_id = allyfg::MODEL_XDNA_OMNI;
        fg_slot.out_w = allyfg::OMNI_OUT_W;
        fg_slot.out_h = allyfg::OMNI_OUT_H;
        fg_slot.out_planes = allyfg::OMNI_PLANES;
        fg_slot.npu_ms = 0.0f;
        fg_slot.cpu_glue_ms = 0.0f;

        if (!has_omni_model() || sr_slot.in_w != allyfg::SR_IN_W || sr_slot.in_h != allyfg::SR_IN_H) {
            sr_slot.status = 1;
            fg_slot.status = 1;
            return;
        }

        ensure_omni_loaded();
        active_model_ = allyfg::MODEL_XDNA_OMNI;
        omni_owner_ = client_key;

        auto t_total = Clock::now();
        const uint64_t scoped_gen = (client_key << 24) ^ sr_slot.gen ^ 0x4F4D4E49ULL;
        const bool bgra = (sr_slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const bool skip_static = (fg_slot.flags & allyfg::FLAG_SKIP_STATIC) != 0;
        constexpr uint32_t GW = allyfg::SR_GRID_W; // 640
        constexpr uint32_t GH = allyfg::SR_GRID_H; // 360
        constexpr size_t plane = static_cast<size_t>(GW) * GH;
        const uint8_t* px = sr_slot.in_pixels;
        const int8_t* lut = u8_to_i8_lut_.data();

        // 1. Single 4-thread S2D(2) RGBA8 -> INT8 [12, 360, 640] pack (serves BOTH SR + VFI!)
        pool_.parallel_for(4, [&](int chunk) {
            const uint32_t y0 = (GH * static_cast<uint32_t>(chunk)) / 4u;
            const uint32_t y1 = (GH * static_cast<uint32_t>(chunk + 1)) / 4u;
            for (uint32_t by = y0; by < y1; ++by) {
                const uint8_t* row0 = px + static_cast<size_t>(by * 2u) * allyfg::SR_IN_W * 4u;
                const uint8_t* row1 = row0 + static_cast<size_t>(allyfg::SR_IN_W) * 4u;
                const size_t dst_row = static_cast<size_t>(by) * GW;
                int8_t* c0  = omni_curr_.data() + 0  * plane + dst_row;
                int8_t* c1  = omni_curr_.data() + 1  * plane + dst_row;
                int8_t* c2  = omni_curr_.data() + 2  * plane + dst_row;
                int8_t* c3  = omni_curr_.data() + 3  * plane + dst_row;
                int8_t* c4  = omni_curr_.data() + 4  * plane + dst_row;
                int8_t* c5  = omni_curr_.data() + 5  * plane + dst_row;
                int8_t* c6  = omni_curr_.data() + 6  * plane + dst_row;
                int8_t* c7  = omni_curr_.data() + 7  * plane + dst_row;
                int8_t* c8  = omni_curr_.data() + 8  * plane + dst_row;
                int8_t* c9  = omni_curr_.data() + 9  * plane + dst_row;
                int8_t* c10 = omni_curr_.data() + 10 * plane + dst_row;
                int8_t* c11 = omni_curr_.data() + 11 * plane + dst_row;
                if (bgra) {
                    for (uint32_t bx = 0; bx < GW; ++bx) {
                        const uint8_t* p00 = row0 + bx * 8u;
                        const uint8_t* p01 = p00 + 4u;
                        const uint8_t* p10 = row1 + bx * 8u;
                        const uint8_t* p11 = p10 + 4u;
                        c0[bx]  = lut[p00[2]]; c1[bx]  = lut[p00[1]]; c2[bx]  = lut[p00[0]];
                        c3[bx]  = lut[p01[2]]; c4[bx]  = lut[p01[1]]; c5[bx]  = lut[p01[0]];
                        c6[bx]  = lut[p10[2]]; c7[bx]  = lut[p10[1]]; c8[bx]  = lut[p10[0]];
                        c9[bx]  = lut[p11[2]]; c10[bx] = lut[p11[1]]; c11[bx] = lut[p11[0]];
                    }
                } else {
                    for (uint32_t bx = 0; bx < GW; ++bx) {
                        const uint8_t* p00 = row0 + bx * 8u;
                        const uint8_t* p01 = p00 + 4u;
                        const uint8_t* p10 = row1 + bx * 8u;
                        const uint8_t* p11 = p10 + 4u;
                        c0[bx]  = lut[p00[0]]; c1[bx]  = lut[p00[1]]; c2[bx]  = lut[p00[2]];
                        c3[bx]  = lut[p01[0]]; c4[bx]  = lut[p01[1]]; c5[bx]  = lut[p01[2]];
                        c6[bx]  = lut[p10[0]]; c7[bx]  = lut[p10[1]]; c8[bx]  = lut[p10[2]];
                        c9[bx]  = lut[p11[0]]; c10[bx] = lut[p11[1]]; c11[bx] = lut[p11[2]];
                    }
                }
            }
        });

        // 2. Fast subsampled scene-cut & static check directly on omni_curr_ vs omni_prev_
        bool reset_state = (!omni_primed_ || scoped_gen != omni_prev_gen_);
        bool is_cut = false;
        bool is_st = false;
        if (!reset_state && !skip_static) {
            constexpr float inv256 = 1.0f / 256.0f;
            float sad = 0.0f;
            uint32_t cnt = 0;
            uint32_t h_prev[3][16] = {};
            uint32_t h_curr[3][16] = {};
            for (size_t p = 0; p < plane; p += 29) {
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t idx = static_cast<size_t>(ch) * plane + p;
                    const int a = static_cast<int>(omni_prev_[idx]) + 128;
                    const int b = static_cast<int>(omni_curr_[idx]) + 128;
                    sad += static_cast<float>(std::abs(b - a)) * inv256;
                    h_prev[ch][a >> 4]++;
                    h_curr[ch][b >> 4]++;
                }
                cnt++;
            }
            const float mean_diff = sad / static_cast<float>(std::max(1u, cnt * 3u));
            fg_slot.mean_diff = mean_diff;
            const float inv_cnt = 1.0f / static_cast<float>(std::max(1u, cnt));
            float hist_sum = 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                for (int b = 0; b < 16; ++b) {
                    hist_sum += std::fabs(static_cast<float>(h_curr[ch][b]) - static_cast<float>(h_prev[ch][b])) * inv_cnt;
                }
            }
            const float rgb_hist_l1 = hist_sum / 3.0f;
            is_cut = is_scene_cut(mean_diff, rgb_hist_l1);
            // Fused XDNA-Omni runs the NPU every frame for SR anyway, so skipping FG flow saves
            // zero NPU time while causing 1x/2x judder on slow pans or dark indoor scenes. Only
            // pause interpolation when the image is genuinely frozen for >= 30 consecutive frames,
            // with zero sticky hysteresis so motion resumes on the very first moving frame.
            constexpr float FROZEN_DIFF_THR = 0.00015f;
            constexpr uint32_t FROZEN_STREAK_MIN = 30u;
            if (is_cut) {
                reset_state = true;
                sr_slot.scene_cut = 1u;
                fg_slot.scene_cut = 1u;
                omni_static_streak_ = 0;
                is_st = false;
            } else if (mean_diff < FROZEN_DIFF_THR) {
                if (omni_static_streak_ < FROZEN_STREAK_MIN) omni_static_streak_++;
                is_st = (omni_static_streak_ >= FROZEN_STREAK_MIN);
                if (is_st) fg_slot.is_static = 1u;
            } else {
                omni_static_streak_ = 0;
                is_st = false;
            }
        } else {
            fg_slot.mean_diff = 0.0f;
            omni_static_streak_ = 0;
        }

        if (reset_state) {
            std::memcpy(omni_prev_.data(), omni_curr_.data(), omni_curr_.size());
            std::fill(omni_state_.begin(), omni_state_.end(), static_cast<int8_t>(0));
        }

        // 3. ONE fused XDNA-Omni NPU pass -> emits out_res + out_state + out_flow!
        const char* in_n[]  = {"in_curr", "in_prev", "in_state"};
        const char* out_n[] = {"out_res", "out_state", "out_flow"};
        int64_t shp12[] = {1, 12, static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp8[]  = {1, static_cast<int64_t>(allyfg::SR_STATE_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        std::vector<Ort::Value> ins;
        ins.reserve(3);
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni_curr_.data(), omni_curr_.size(), shp12, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni_prev_.data(), omni_prev_.size(), shp12, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, omni_state_.data(), omni_state_.size(), shp8, 4));

        auto t_npu = Clock::now();
        auto outs = sess_omni_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, 3);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();

        if (outs.size() != 3) {
            throw std::runtime_error("Unexpected XDNA-Omni output tensor count");
        }
        auto ti0 = outs[0].GetTensorTypeAndShapeInfo();
        auto ti1 = outs[1].GetTensorTypeAndShapeInfo();
        auto ti2 = outs[2].GetTensorTypeAndShapeInfo();
        if (ti0.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti0.GetElementCount() != allyfg::SR_OUT_BYTES) {
            throw std::runtime_error("Unexpected XDNA-Omni SR residual tensor type/size");
        }
        if (ti1.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti1.GetElementCount() != omni_next_state_.size()) {
            throw std::runtime_error("Unexpected XDNA-Omni state tensor type/size");
        }
        constexpr size_t OHW = allyfg::OMNI_OUT_HW;
        if (ti2.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti2.GetElementCount() != 16 * OHW) {
            throw std::runtime_error("Unexpected XDNA-Omni flow tensor type/size");
        }

        // 4. Copy SR residual + recurrent state
        std::memcpy(sr_slot.out_res_i8, outs[0].GetTensorData<int8_t>(), allyfg::SR_OUT_BYTES);
        std::memcpy(omni_next_state_.data(), outs[1].GetTensorData<int8_t>(), omni_next_state_.size());
        sr_slot.ready = 1u;

        // 5. Pack 320x180 4-plane RGBA16F flow/logits/aux via LUTs (4 threads, <0.25 ms!)
        const bool emit_flow = (!reset_state && !is_st);
        if (emit_flow) {
            const int8_t* raw = outs[2].GetTensorData<int8_t>();
            uint16_t* pack_a   = fg_slot.out_pack_f16;
            uint16_t* pack_b   = pack_a   + OHW * 4;
            uint16_t* pack_c   = pack_b   + OHW * 4;
            uint16_t* pack_aux = pack_c   + OHW * 4;

            const uint16_t* lf = lut_flow_f16_.data()  + 128;
            const uint16_t* ll = lut_logit_f16_.data() + 128;
            const uint16_t* la = lut_acc_f16_.data()   + 128;
            const uint16_t* ls = lut_sig6_f16_.data()  + 128;

            pool_.parallel_for(4, [&](int chunk) {
                const size_t i0 = (OHW * static_cast<size_t>(chunk)) / 4u;
                const size_t i1 = (OHW * static_cast<size_t>(chunk + 1)) / 4u;
                for (size_t i = i0; i < i1; ++i) {
                    const size_t d = i * 4;
                    pack_a[d + 0]   = lf[raw[ 0 * OHW + i]];
                    pack_a[d + 1]   = lf[raw[ 1 * OHW + i]];
                    pack_a[d + 2]   = lf[raw[ 2 * OHW + i]];
                    pack_a[d + 3]   = lf[raw[ 3 * OHW + i]];
                    pack_b[d + 0]   = lf[raw[ 4 * OHW + i]];
                    pack_b[d + 1]   = lf[raw[ 5 * OHW + i]];
                    pack_b[d + 2]   = lf[raw[ 6 * OHW + i]];
                    pack_b[d + 3]   = lf[raw[ 7 * OHW + i]];
                    pack_c[d + 0]   = ll[raw[ 8 * OHW + i]];
                    pack_c[d + 1]   = ll[raw[ 9 * OHW + i]];
                    pack_c[d + 2]   = ll[raw[10 * OHW + i]];
                    pack_c[d + 3]   = ll[raw[11 * OHW + i]];
                    pack_aux[d + 0] = la[raw[12 * OHW + i]];
                    pack_aux[d + 1] = la[raw[13 * OHW + i]];
                    pack_aux[d + 2] = ls[raw[14 * OHW + i]];
                    pack_aux[d + 3] = ls[raw[15 * OHW + i]];
                }
            });
            fg_slot.pair_a = omni_prev_frame_id_;
            fg_slot.pair_b = fg_slot.seq;
            fg_slot.ready = 1u;
        } else if (is_cut || is_st) {
            fg_slot.pair_a = omni_prev_frame_id_;
            fg_slot.pair_b = fg_slot.seq;
            fg_slot.ready = 1u;
        }

        if (!is_st) {
            std::swap(omni_prev_, omni_curr_);
            std::swap(omni_state_, omni_next_state_);
            omni_prev_frame_id_ = fg_slot.seq;
        }
        omni_primed_ = true;
        omni_prev_gen_ = scoped_gen;

        double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total).count();
        float cpu_ms = static_cast<float>(std::max(0.0, tot_ms - npu_ms));
        sr_slot.npu_ms = static_cast<float>(npu_ms);
        sr_slot.cpu_glue_ms = cpu_ms;
        fg_slot.npu_ms = static_cast<float>(npu_ms);
        fg_slot.cpu_glue_ms = cpu_ms;
    }

    void process_sr_slot(allyfg::SrShmSlot& slot, uint64_t client_key = 0) {
        slot.ready = 0;
        slot.scene_cut = 0;
        slot.status = 0;
        slot.resp_seq = slot.seq;
        slot.out_w = allyfg::SR_GRID_W;
        slot.out_h = allyfg::SR_GRID_H;
        slot.npu_ms = 0.0f;
        slot.cpu_glue_ms = 0.0f;

        if (!has_sr_model() || slot.in_w != allyfg::SR_IN_W || slot.in_h != allyfg::SR_IN_H) {
            slot.status = 1;
            return;
        }
        ensure_sr_loaded();
        sr_owner_ = client_key;

        auto t_total = Clock::now();
        const uint64_t scoped_gen = (client_key << 24) ^ slot.gen ^ 0x54535231ULL;
        const bool bgra = (slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const uint32_t GW = sr_in_w_; // 640
        const uint32_t GH = sr_in_h_; // 360 or 384
        const size_t plane = static_cast<size_t>(GW) * GH;
        const uint8_t* px = slot.in_pixels;
        const int8_t* lut = u8_to_i8_lut_.data();

        // Fast 4-thread S2D(2) RGBA8 -> INT8 [12, GH, 640] packing (matches s2d_2x in model_sr.py!)
        pool_.parallel_for(4, [&](int chunk) {
            const uint32_t y0 = (allyfg::SR_GRID_H * static_cast<uint32_t>(chunk)) / 4u;
            const uint32_t y1 = (allyfg::SR_GRID_H * static_cast<uint32_t>(chunk + 1)) / 4u;
            for (uint32_t by = y0; by < y1; ++by) {
                const uint8_t* row0 = px + static_cast<size_t>(by * 2u) * allyfg::SR_IN_W * 4u;
                const uint8_t* row1 = row0 + static_cast<size_t>(allyfg::SR_IN_W) * 4u;
                const size_t dst_row = static_cast<size_t>(by) * GW;
                int8_t* c0  = sr_curr_.data() + 0  * plane + dst_row;
                int8_t* c1  = sr_curr_.data() + 1  * plane + dst_row;
                int8_t* c2  = sr_curr_.data() + 2  * plane + dst_row;
                int8_t* c3  = sr_curr_.data() + 3  * plane + dst_row;
                int8_t* c4  = sr_curr_.data() + 4  * plane + dst_row;
                int8_t* c5  = sr_curr_.data() + 5  * plane + dst_row;
                int8_t* c6  = sr_curr_.data() + 6  * plane + dst_row;
                int8_t* c7  = sr_curr_.data() + 7  * plane + dst_row;
                int8_t* c8  = sr_curr_.data() + 8  * plane + dst_row;
                int8_t* c9  = sr_curr_.data() + 9  * plane + dst_row;
                int8_t* c10 = sr_curr_.data() + 10 * plane + dst_row;
                int8_t* c11 = sr_curr_.data() + 11 * plane + dst_row;
                if (bgra) {
                    for (uint32_t bx = 0; bx < GW; ++bx) {
                        const uint8_t* p00 = row0 + bx * 8u;
                        const uint8_t* p01 = p00 + 4u;
                        const uint8_t* p10 = row1 + bx * 8u;
                        const uint8_t* p11 = p10 + 4u;
                        c0[bx]  = lut[p00[2]]; c1[bx]  = lut[p00[1]]; c2[bx]  = lut[p00[0]];
                        c3[bx]  = lut[p01[2]]; c4[bx]  = lut[p01[1]]; c5[bx]  = lut[p01[0]];
                        c6[bx]  = lut[p10[2]]; c7[bx]  = lut[p10[1]]; c8[bx]  = lut[p10[0]];
                        c9[bx]  = lut[p11[2]]; c10[bx] = lut[p11[1]]; c11[bx] = lut[p11[0]];
                    }
                } else {
                    for (uint32_t bx = 0; bx < GW; ++bx) {
                        const uint8_t* p00 = row0 + bx * 8u;
                        const uint8_t* p01 = p00 + 4u;
                        const uint8_t* p10 = row1 + bx * 8u;
                        const uint8_t* p11 = p10 + 4u;
                        c0[bx]  = lut[p00[0]]; c1[bx]  = lut[p00[1]]; c2[bx]  = lut[p00[2]];
                        c3[bx]  = lut[p01[0]]; c4[bx]  = lut[p01[1]]; c5[bx]  = lut[p01[2]];
                        c6[bx]  = lut[p10[0]]; c7[bx]  = lut[p10[1]]; c8[bx]  = lut[p10[2]];
                        c9[bx]  = lut[p11[0]]; c10[bx] = lut[p11[1]]; c11[bx] = lut[p11[2]];
                    }
                }
            }
        });

        // Edge-replicate bottom pad rows (360..383) if using 32-aligned 640x384 ONNX
        if (GH > allyfg::SR_GRID_H) {
            for (uint32_t ch = 0; ch < 12u; ++ch) {
                const int8_t* src_last = sr_curr_.data() + ch * plane + static_cast<size_t>(allyfg::SR_GRID_H - 1u) * GW;
                for (uint32_t by = allyfg::SR_GRID_H; by < GH; ++by) {
                    std::memcpy(sr_curr_.data() + ch * plane + static_cast<size_t>(by) * GW, src_last, GW);
                }
            }
        }

        // Fast subsampled scene-cut check -> reset recurrent state cleanly on cuts (zero ghosting!)
        bool reset_state = (!sr_primed_ || scoped_gen != sr_prev_gen_);
        if (!reset_state) {
            int64_t sad = 0;
            uint32_t cnt = 0;
            for (uint32_t by = 0; by < allyfg::SR_GRID_H; by += 10u) {
                const size_t row = static_cast<size_t>(by) * GW;
                for (uint32_t bx = 0; bx < GW; bx += 10u) {
                    sad += std::abs(static_cast<int>(sr_curr_[row + bx]) - static_cast<int>(sr_prev_[row + bx]));
                    sad += std::abs(static_cast<int>(sr_curr_[plane + row + bx]) - static_cast<int>(sr_prev_[plane + row + bx]));
                    sad += std::abs(static_cast<int>(sr_curr_[2 * plane + row + bx]) - static_cast<int>(sr_prev_[2 * plane + row + bx]));
                    cnt += 3u;
                }
            }
            float mad = static_cast<float>(sad) / (static_cast<float>(cnt) * 256.0f);
            if (mad > 0.22f) {
                reset_state = true;
                slot.scene_cut = 1u;
            }
        }
        if (reset_state) {
            std::memcpy(sr_prev_.data(), sr_curr_.data(), sr_curr_.size());
            std::fill(sr_state_.begin(), sr_state_.end(), static_cast<int8_t>(0));
        }

        // Run XDNA-TSR-1.5x single-pass INT8 inference on AMD XDNA 2 NPU!
        const char* in_n[]  = {"in_curr", "in_prev", "in_state"};
        const char* out_n[] = {"out_res", "out_state"};
        int64_t shp12[] = {1, 12, static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp8[]  = {1, static_cast<int64_t>(allyfg::SR_STATE_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        std::vector<Ort::Value> ins;
        ins.reserve(3);
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, sr_curr_.data(), sr_curr_.size(), shp12, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, sr_prev_.data(), sr_prev_.size(), shp12, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, sr_state_.data(), sr_state_.size(), shp8, 4));

        auto t_npu = Clock::now();
        auto outs = sess_sr_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), ins.size(), out_n, 2);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();

        if (outs.size() != 2) {
            throw std::runtime_error("Unexpected XDNA-TSR output tensor count");
        }
        auto ti0 = outs[0].GetTensorTypeAndShapeInfo();
        auto ti1 = outs[1].GetTensorTypeAndShapeInfo();
        if (ti0.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti0.GetElementCount() != static_cast<size_t>(allyfg::SR_RES_CH) * plane) {
            throw std::runtime_error("Unexpected XDNA-TSR residual tensor type/size");
        }
        if (ti1.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti1.GetElementCount() != sr_next_state_.size()) {
            throw std::runtime_error("Unexpected XDNA-TSR state tensor type/size");
        }

        const int8_t* raw_res = outs[0].GetTensorData<int8_t>();
        const int8_t* raw_st  = outs[1].GetTensorData<int8_t>();
        const size_t dst_plane = static_cast<size_t>(allyfg::SR_GRID_H) * allyfg::SR_GRID_W;
        if (GH == allyfg::SR_GRID_H) {
            std::memcpy(slot.out_res_i8, raw_res, allyfg::SR_OUT_BYTES);
        } else {
            for (uint32_t ch = 0; ch < allyfg::SR_RES_CH; ++ch) {
                std::memcpy(slot.out_res_i8 + ch * dst_plane, raw_res + ch * plane, dst_plane);
            }
        }
        std::memcpy(sr_next_state_.data(), raw_st, sr_next_state_.size());

        std::swap(sr_prev_, sr_curr_);
        std::swap(sr_state_, sr_next_state_);
        sr_primed_ = true;
        sr_prev_gen_ = scoped_gen;

        double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total).count();
        slot.npu_ms = static_cast<float>(npu_ms);
        slot.cpu_glue_ms = static_cast<float>(std::max(0.0, tot_ms - npu_ms));
        slot.ready = 1u;
    }

    void process_slot(allyfg::ShmSlot& slot, uint64_t client_key = 0) {
        process_slot_xdna(slot, client_key);
    }

private:
    std::string xdna_model_path() const { return model_dir_ + "/xdna_vfi_v1_int8.onnx"; }
    std::string xclbin_path() const { return runtime_dir_ + "/xclbin/AMD_AIE2P_4x8_CMC_Overlay.xclbin"; }

    void init_luts() {
        for (int u = 0; u < 256; ++u) {
            // Exact match to PyTorch: clamp(round(((u/255)*2 - 1) * 128), -128, 127)
            float f = (static_cast<float>(u) * (2.0f / 255.0f) - 1.0f) * 128.0f;
            int q = std::clamp(static_cast<int>(std::lround(f)), -128, 127);
            u8_to_i8_lut_[u] = static_cast<int8_t>(q);
        }
        for (int qi = -128; qi <= 127; ++qi) {
            const int idx = qi + 128;
            const float q = static_cast<float>(qi) * (1.0f / 128.0f);
            const float a = std::fabs(q);
            const float sgn = (q < 0.0f) ? -1.0f : ((q > 0.0f) ? 1.0f : 0.0f);
            // Smooth sub-pixel flow compander (512x288 pixels): +-64px @ 512x288 = +-240px @ 1080p
            lut_flow_f16_[idx]  = f32_to_f16(sgn * (4.0f * a + 60.0f * a * a));
            // 4-way softmax logits (scaled x6)
            lut_logit_f16_[idx] = f32_to_f16(q * 6.0f);
            // Quadratic curvature acceleration (512x288 pixels): +-32px curvature
            lut_acc_f16_[idx]   = f32_to_f16(sgn * (4.0f * a + 28.0f * a * a));
            // Sigmoid(q * 6) for UI mask & confidence
            lut_sig6_f16_[idx]  = f32_to_f16(1.0f / (1.0f + std::exp(-q * 6.0f)));
        }
    }

    // ---------------------------------------------------------------------
    // XDNA-VFI v1 Single-Pass XINT8 Path (512x288 -> 256x144, 0 CPU glue!)
    // ---------------------------------------------------------------------
    void pixels_to_planar_i8(const uint8_t* px, uint32_t src_w, uint32_t src_h, bool bgra, std::vector<int8_t>& dst) {
        constexpr uint32_t DW = allyfg::XV_ENC_W;
        constexpr uint32_t DH = allyfg::XV_ENC_H;
        constexpr size_t plane = static_cast<size_t>(DW) * DH;
        int8_t* r = dst.data();
        int8_t* g = r + plane;
        int8_t* b = g + plane;
        const int8_t* lut = u8_to_i8_lut_.data();

        if (src_w == DW && src_h == DH) {
            if (bgra) {
                for (size_t i = 0; i < plane; ++i) {
                    const size_t p = i * 4;
                    b[i] = lut[px[p + 0]];
                    g[i] = lut[px[p + 1]];
                    r[i] = lut[px[p + 2]];
                }
            } else {
                for (size_t i = 0; i < plane; ++i) {
                    const size_t p = i * 4;
                    r[i] = lut[px[p + 0]];
                    g[i] = lut[px[p + 1]];
                    b[i] = lut[px[p + 2]];
                }
            }
        } else {
            // Fast nearest-neighbor fallback if geometry mismatched during live model switch
            const uint32_t sw = std::max(1u, src_w);
            const uint32_t sh = std::max(1u, src_h);
            for (uint32_t y = 0; y < DH; ++y) {
                uint32_t sy = static_cast<uint32_t>((static_cast<uint64_t>(y) * sh) / DH);
                for (uint32_t x = 0; x < DW; ++x) {
                    uint32_t sx = static_cast<uint32_t>((static_cast<uint64_t>(x) * sw) / DW);
                    size_t si = (static_cast<size_t>(sy) * sw + sx) * 4;
                    size_t di = static_cast<size_t>(y) * DW + x;
                    if (bgra) {
                        b[di] = lut[px[si + 0]];
                        g[di] = lut[px[si + 1]];
                        r[di] = lut[px[si + 2]];
                    } else {
                        r[di] = lut[px[si + 0]];
                        g[di] = lut[px[si + 1]];
                        b[di] = lut[px[si + 2]];
                    }
                }
            }
        }
    }

    void process_slot_xdna(allyfg::ShmSlot& slot, uint64_t client_key) {
        slot.status = 0;
        slot.ready = 0;
        slot.scene_cut = 0;
        slot.is_static = 0;
        slot.resp_seq = slot.seq;
        slot.out_model_id = allyfg::MODEL_XDNA_VFI;
        slot.out_w = allyfg::XV_OUT_W;
        slot.out_h = allyfg::XV_OUT_H;
        slot.out_planes = allyfg::XV_PLANES;
        slot.npu_ms = 0.0f;
        slot.cpu_glue_ms = 0.0f;

        const uint32_t in_w = slot.in_w ? slot.in_w : allyfg::XV_ENC_W;
        const uint32_t in_h = slot.in_h ? slot.in_h : allyfg::XV_ENC_H;
        if (in_w == 0 || in_h == 0 ||
            static_cast<uint64_t>(in_w) * static_cast<uint64_t>(in_h) > allyfg::MAX_IN_BYTES / 4ULL) {
            slot.status = 1;
            return;
        }

        ensure_xdna_loaded();
        active_model_ = allyfg::MODEL_XDNA_VFI;
        vfi_owner_ = client_key;

        const uint64_t scoped_gen = (client_key << 24) ^ slot.gen ^ 0x58444E41ULL;
        if (scoped_gen != prev_gen_) {
            primed_ = 0;
            static_streak_ = 0;
            prev_gen_ = scoped_gen;
            prev_frame_id_ = 0;
        } else if (primed_ >= 1 && slot.seq < prev_frame_id_) {
            primed_ = 0;
            static_streak_ = 0;
            prev_frame_id_ = 0;
        } else if (primed_ >= 1 && slot.seq == prev_frame_id_) {
            return;
        }

        const bool is_bgra = (slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const bool skip_static = (slot.flags & allyfg::FLAG_SKIP_STATIC) != 0;

        auto t_total = Clock::now();
        pixels_to_planar_i8(slot.in_pixels, in_w, in_h, is_bgra, xv_1_);

        // Fast sampled scene-cut & static check directly on signed int8 planes
        if (!skip_static && primed_ >= 1) {
            constexpr size_t plane = static_cast<size_t>(allyfg::XV_ENC_W) * allyfg::XV_ENC_H;
            constexpr float inv256 = 1.0f / 256.0f;
            float sad = 0.0f;
            uint32_t cnt = 0;
            uint32_t h_prev[3][16] = {};
            uint32_t h_curr[3][16] = {};
            for (size_t p = 0; p < plane; p += 23) {
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t idx = ch * plane + p;
                    const int a = static_cast<int>(xv_0_[idx]) + 128; // [0..255]
                    const int b = static_cast<int>(xv_1_[idx]) + 128;
                    sad += static_cast<float>(std::abs(b - a)) * inv256;
                    h_prev[ch][a >> 4]++;
                    h_curr[ch][b >> 4]++;
                }
                cnt++;
            }
            const float mean_diff = sad / static_cast<float>(std::max(1u, cnt * 3u));
            slot.mean_diff = mean_diff;
            const float inv_cnt = 1.0f / static_cast<float>(std::max(1u, cnt));
            float hist_sum = 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                for (int b = 0; b < 16; ++b) {
                    hist_sum += std::fabs(static_cast<float>(h_curr[ch][b]) - static_cast<float>(h_prev[ch][b])) * inv_cnt;
                }
            }
            const float rgb_hist_l1 = hist_sum / 3.0f;
            const bool cut = is_scene_cut(mean_diff, rgb_hist_l1);
            slot.scene_cut = cut ? 1u : 0u;
            // Only skip standalone VFI when genuinely frozen for >= 20 consecutive frames
            // (eliminates 1x/2x micro-stutter on dark indoor scenes & slow camera drift).
            constexpr float FROZEN_DIFF_THR = 0.00015f;
            constexpr uint32_t FROZEN_STREAK_MIN = 20u;
            bool is_st = false;
            if (!cut && mean_diff < FROZEN_DIFF_THR) {
                if (static_streak_ < FROZEN_STREAK_MIN) static_streak_++;
                is_st = (static_streak_ >= FROZEN_STREAK_MIN);
            } else {
                static_streak_ = 0;
            }
            slot.is_static = is_st ? 1u : 0u;
            if (is_st) {
                slot.pair_a = prev_frame_id_;
                slot.pair_b = slot.seq;
                slot.npu_ms = 0.0f;
                slot.cpu_glue_ms = 0.0f;
                slot.ready = 1u;
                return;
            }
        } else {
            slot.mean_diff = 0.0f;
            static_streak_ = 0;
        }

        if (primed_ == 0 || slot.scene_cut) {
            const bool was_cut = (primed_ >= 1 && slot.scene_cut);
            const uint64_t prev_id = prev_frame_id_;
            std::swap(xv_0_, xv_1_);
            prev_gen_ = scoped_gen;
            prev_frame_id_ = slot.seq;
            primed_ = 1;
            if (was_cut) {
                slot.pair_a = prev_id;
                slot.pair_b = slot.seq;
                slot.npu_ms = 0.0f;
                slot.cpu_glue_ms = static_cast<float>(std::chrono::duration<double, std::milli>(Clock::now() - t_total).count());
                slot.ready = 1u;
            }
            return;
        }

        // Single fused XDNA-VFI v1 NPU call!
        // On primed_ == 1, reuse xv_0_ as img_m1 (exact 2-frame fallback trained into the model).
        auto& m1_vec = (primed_ >= 2) ? xv_m1_ : xv_0_;
        int64_t sh[4] = {1, 3, allyfg::XV_ENC_H, allyfg::XV_ENC_W};
        const char* in_n[] = {"img_m1", "img_0", "img_1"};
        const char* out_n[] = {"output"};
        std::vector<Ort::Value> ins;
        ins.reserve(3);
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, m1_vec.data(), m1_vec.size(), sh, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, xv_0_.data(), xv_0_.size(), sh, 4));
        ins.push_back(Ort::Value::CreateTensor<int8_t>(mem_info_, xv_1_.data(), xv_1_.size(), sh, 4));

        auto t_npu = Clock::now();
        auto outs = sess_xdna_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, 1);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();

        constexpr size_t OHW = allyfg::XV_OUT_HW;
        if (outs.size() != 1) {
            throw std::runtime_error("Unexpected XDNA-VFI output tensor count");
        }
        auto ti0 = outs[0].GetTensorTypeAndShapeInfo();
        if (ti0.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 || ti0.GetElementCount() != 16 * OHW) {
            throw std::runtime_error("Unexpected XDNA-VFI output tensor type/size");
        }
        const int8_t* raw = outs[0].GetTensorData<int8_t>();

        // LUT-accelerated 4-plane RGBA16F packing (zero float math!)
        uint16_t* pack_a   = slot.out_pack_f16;
        uint16_t* pack_b   = pack_a   + OHW * 4;
        uint16_t* pack_c   = pack_b   + OHW * 4;
        uint16_t* pack_aux = pack_c   + OHW * 4;

        const int8_t* c0  = raw +  0 * OHW;
        const int8_t* c1  = raw +  1 * OHW;
        const int8_t* c2  = raw +  2 * OHW;
        const int8_t* c3  = raw +  3 * OHW;
        const int8_t* c4  = raw +  4 * OHW;
        const int8_t* c5  = raw +  5 * OHW;
        const int8_t* c6  = raw +  6 * OHW;
        const int8_t* c7  = raw +  7 * OHW;
        const int8_t* c8  = raw +  8 * OHW;
        const int8_t* c9  = raw +  9 * OHW;
        const int8_t* c10 = raw + 10 * OHW;
        const int8_t* c11 = raw + 11 * OHW;
        const int8_t* c12 = raw + 12 * OHW;
        const int8_t* c13 = raw + 13 * OHW;
        const int8_t* c14 = raw + 14 * OHW;
        const int8_t* c15 = raw + 15 * OHW;

        const uint16_t* lf = lut_flow_f16_.data()  + 128;
        const uint16_t* ll = lut_logit_f16_.data() + 128;
        const uint16_t* la = lut_acc_f16_.data()   + 128;
        const uint16_t* ls = lut_sig6_f16_.data()  + 128;

        for (size_t i = 0; i < OHW; ++i) {
            const size_t d = i * 4;
            pack_a[d + 0]   = lf[c0[i]];
            pack_a[d + 1]   = lf[c1[i]];
            pack_a[d + 2]   = lf[c2[i]];
            pack_a[d + 3]   = lf[c3[i]];
            pack_b[d + 0]   = lf[c4[i]];
            pack_b[d + 1]   = lf[c5[i]];
            pack_b[d + 2]   = lf[c6[i]];
            pack_b[d + 3]   = lf[c7[i]];
            pack_c[d + 0]   = ll[c8[i]];
            pack_c[d + 1]   = ll[c9[i]];
            pack_c[d + 2]   = ll[c10[i]];
            pack_c[d + 3]   = ll[c11[i]];
            pack_aux[d + 0] = la[c12[i]];
            pack_aux[d + 1] = la[c13[i]];
            pack_aux[d + 2] = ls[c14[i]];
            pack_aux[d + 3] = ls[c15[i]];
        }

        double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total).count();
        slot.npu_ms = static_cast<float>(npu_ms);
        slot.cpu_glue_ms = static_cast<float>(std::max(0.0, tot_ms - npu_ms));
        slot.pair_a = prev_frame_id_;
        slot.pair_b = slot.seq;
        slot.ready = 1u;

        // O(1) 3-frame ring rotation: xv_m1_ <- xv_0_ <- xv_1_
        std::swap(xv_m1_, xv_0_);
        std::swap(xv_0_, xv_1_);
        primed_ = 2;
        prev_gen_ = scoped_gen;
        prev_frame_id_ = slot.seq;
    }

    std::string base_dir_;
    std::string model_dir_;
    std::string runtime_dir_;
    std::string ep_lib_path_;
    CpuPool pool_;
    std::unique_ptr<Ort::Env> env_;
    std::vector<Ort::ConstEpDevice> npu_devs_;
    Ort::MemoryInfo mem_info_;

    // XDNA-VFI v1 session, 3-frame INT8 ring & lookup tables
    std::unique_ptr<Ort::Session> sess_xdna_;
    bool xv_loaded_ = false;
    bool concurrent_sr_vfi_unsupported_ = false;
    std::vector<int8_t> xv_m1_, xv_0_, xv_1_;

    // XDNA-TSR-1.5x (720p -> 1080p) causal temporal SR session & zero-copy ping-pong buffers
    std::unique_ptr<Ort::Session> sess_sr_;
    bool sr_loaded_ = false;
    uint32_t sr_in_w_ = allyfg::SR_GRID_W;
    uint32_t sr_in_h_ = allyfg::SR_GRID_H;
    std::vector<int8_t> sr_curr_, sr_prev_, sr_state_, sr_next_state_;
    bool sr_primed_ = false;
    uint64_t sr_prev_gen_ = 0;

    // XDNA-Omni v1/v2 (fused 720p->1080p SR + 320x180 VFI) session & ping-pong buffers
    std::unique_ptr<Ort::Session> sess_omni_;
    bool omni_loaded_ = false;
    std::vector<int8_t> omni_curr_, omni_prev_, omni_state_, omni_next_state_;
    bool omni_primed_ = false;
    uint32_t omni_static_streak_ = 0;
    uint64_t omni_prev_gen_ = 0;
    uint64_t omni_prev_frame_id_ = 0;

    // XDNA-Omni-2x (fused 540p->1080p SR + 240x135 VFI) session & ping-pong buffers
    std::unique_ptr<Ort::Session> sess_omni_2x_;
    bool omni_2x_loaded_ = false;
    std::vector<int8_t> omni2x_curr_, omni2x_prev_, omni2x_state_, omni2x_next_state_;
    bool omni2x_primed_ = false;
    uint32_t omni2x_static_streak_ = 0;
    uint64_t omni2x_prev_gen_ = 0;
    uint64_t omni2x_prev_frame_id_ = 0;

    // XDNA-Omni 1440p (fused 720p->1440p SR + 320x180 VFI) session & ping-pong buffers
    std::unique_ptr<Ort::Session> sess_omni_1440p_;
    bool omni_1440p_loaded_ = false;
    std::vector<int8_t> omni1440_curr_, omni1440_prev_, omni1440_state_, omni1440_next_state_;
    bool omni1440_primed_ = false;
    uint32_t omni1440_static_streak_ = 0;
    uint64_t omni1440_prev_gen_ = 0;
    uint64_t omni1440_prev_frame_id_ = 0;

    std::array<int8_t, 256> u8_to_i8_lut_{};
    std::array<uint16_t, 256> lut_flow_f16_{};
    std::array<uint16_t, 256> lut_logit_f16_{};
    std::array<uint16_t, 256> lut_acc_f16_{};
    std::array<uint16_t, 256> lut_sig6_f16_{};

    uint32_t active_model_ = allyfg::MODEL_XDNA_VFI;
    uint8_t  primed_ = 0;
    uint32_t static_streak_ = 0;
    uint64_t prev_gen_ = 0;
    uint64_t prev_frame_id_ = 0;
    uint64_t vfi_owner_ = 0;
    uint64_t sr_owner_ = 0;
    uint64_t omni_owner_ = 0;
    uint64_t omni2x_owner_ = 0;
    uint64_t omni1440_owner_ = 0;
};

// =========================================================================
// Telemetry writer (atomic JSON for Decky plugin UI)
// =========================================================================
struct Telemetry {
    std::string state = "idle"; // "idle", "active", "error"
    std::string app_name;
    std::string model = "xdna_vfi";
    uint32_t client_pid = 0;
    uint32_t mult = 2;
    bool fg_active = false;
    bool sr_active = false;
    bool has_sr_model = false;
    bool npu_loaded = false;
    float npu_ms = 0.0f;
    float cpu_glue_ms = 0.0f;
    float sr_npu_ms = 0.0f;
    float sr_cpu_ms = 0.0f;
    float real_fps = 0.0f;
    float out_fps = 0.0f;
    std::string last_error;
};

inline float safe_float(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"' || c == '\\') {
            o.push_back('\\');
            o.push_back(static_cast<char>(c));
            ++i;
        } else if (c >= 0x20 && c < 0x7F) {
            o.push_back(static_cast<char>(c));
            ++i;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n && c >= 0xC2 && c <= 0xDF &&
                   (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
            o.append(s, i, 2);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            bool valid_b1 = (c == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                          : (c == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                          : ((b1 & 0xC0) == 0x80);
            if (valid_b1 && (b2 & 0xC0) == 0x80) {
                o.append(s, i, 3);
                i += 3;
            } else {
                ++i;
            }
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n && c <= 0xF4) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
            bool valid_b1 = (c == 0xF0) ? (b1 >= 0x90 && b1 <= 0xBF)
                          : (c == 0xF4) ? (b1 >= 0x80 && b1 <= 0x8F)
                          : ((b1 & 0xC0) == 0x80);
            if (valid_b1 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                o.append(s, i, 4);
                i += 4;
            } else {
                ++i;
            }
        } else {
            // Strip control bytes (0x00-0x1F, 0x7F) and invalid UTF-8 bytes
            ++i;
        }
    }
    return o;
}

void write_stats(const std::string& path, const Telemetry& t) {
    std::string tmp = path + ".tmp." + std::to_string(getpid());
    unlink(tmp.c_str());
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return;
    FILE* fp = fdopen(fd, "w");
    if (!fp) {
        close(fd);
        unlink(tmp.c_str());
        return;
    }
    auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                     std::chrono::system_clock::now().time_since_epoch())
                     .count();
    std::fprintf(fp,
        "{\"ts\":%lld,\"pid\":%d,\"state\":\"%s\",\"model\":\"%s\","
        "\"npu_loaded\":%s,\"client_pid\":%u,\"app\":\"%s\","
        "\"fg_active\":%s,\"sr_active\":%s,\"has_sr_model\":%s,"
        "\"mult\":%u,\"real_fps\":%.3f,\"out_fps\":%.3f,"
        "\"npu_ms\":%.3f,\"cpu_glue_ms\":%.3f,\"sr_npu_ms\":%.3f,\"sr_cpu_ms\":%.3f,"
        "\"error\":\"%s\"}\n",
        static_cast<long long>(now_s),
        static_cast<int>(getpid()),
        json_escape(t.state).c_str(),
        json_escape(t.model).c_str(),
        t.npu_loaded ? "true" : "false",
        t.client_pid,
        json_escape(t.app_name).c_str(),
        t.fg_active ? "true" : "false",
        t.sr_active ? "true" : "false",
        t.has_sr_model ? "true" : "false",
        t.mult,
        static_cast<double>(safe_float(t.real_fps)),
        static_cast<double>(safe_float(t.out_fps)),
        static_cast<double>(safe_float(t.npu_ms)),
        static_cast<double>(safe_float(t.cpu_glue_ms)),
        static_cast<double>(safe_float(t.sr_npu_ms)),
        static_cast<double>(safe_float(t.sr_cpu_ms)),
        json_escape(t.last_error).c_str());
    bool ok = (std::fflush(fp) == 0);
    if (std::fclose(fp) != 0) ok = false;
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
    }
}

// =========================================================================
// Socket helpers
// =========================================================================
bool read_exact(int fd, void* dst, size_t n) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r == 0) return false;
        if (r < 0) {
            if (errno == EINTR) {
                if (g_stop.load(std::memory_order_relaxed)) return false;
                continue;
            }
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

bool write_exact(int fd, const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t r = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                if (g_stop.load(std::memory_order_relaxed)) return false;
                continue;
            }
            return false;
        }
        sent += static_cast<size_t>(r);
    }
    return true;
}

int recv_memfd(int sock_fd) {
    char buf = 0;
    struct iovec iov{};
    iov.iov_base = &buf;
    iov.iov_len = 1;
    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 8)] = {};
    struct msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);

    ssize_t r = -1;
    for (;;) {
        r = recvmsg(sock_fd, &msg, MSG_CMSG_CLOEXEC);
        if (r < 0 && errno == EINTR) {
            if (g_stop.load(std::memory_order_relaxed)) return -1;
            continue;
        }
        break;
    }

    std::vector<int> fds;
    if (r > 0) {
        for (struct cmsghdr* c = CMSG_FIRSTHDR(&msg); c != nullptr; c = CMSG_NXTHDR(&msg, c)) {
            if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS && c->cmsg_len >= CMSG_LEN(sizeof(int))) {
                size_t data_bytes = c->cmsg_len - CMSG_LEN(0);
                size_t count = data_bytes / sizeof(int);
                const unsigned char* data = CMSG_DATA(c);
                for (size_t i = 0; i < count; ++i) {
                    int fd = -1;
                    std::memcpy(&fd, data + i * sizeof(int), sizeof(int));
                    if (fd >= 0) fds.push_back(fd);
                }
            }
        }
    }

    if (r <= 0 || buf != 'H' || (msg.msg_flags & MSG_CTRUNC) != 0 || fds.empty()) {
        for (int fd : fds) close(fd);
        return -1;
    }
    int kept = fds[0];
    for (size_t i = 1; i < fds.size(); ++i) {
        close(fds[i]);
    }
    return kept;
}

struct ClientConn {
    int fd = -1;
    int shm_fd = -1;
    allyfg::ShmRegion* shm = nullptr;
    std::string app_name;
    uint32_t pid = 0;
    uint64_t conn_id = 0;

    ~ClientConn() {
        if (shm && shm != MAP_FAILED) munmap(shm, sizeof(allyfg::ShmRegion));
        if (shm_fd >= 0) close(shm_fd);
        if (fd >= 0) close(fd);
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string home = std::getenv("HOME") ? std::getenv("HOME") : "/tmp";
    std::string base_dir = home + "/.local/share/ally-fg";
    std::string sock_path = allyfg::default_socket_path();
    std::string stats_path = allyfg::default_stats_path();
    std::string bench_model = "auto";
    bool bench_mode = false;
    bool preload = false;
    int idle_unload_sec = 30;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--base" && i + 1 < argc) base_dir = argv[++i];
        else if (a == "--socket" && i + 1 < argc) sock_path = argv[++i];
        else if (a == "--stats" && i + 1 < argc) stats_path = argv[++i];
        else if (a == "--idle-unload" && i + 1 < argc) idle_unload_sec = std::atoi(argv[++i]);
        else if (a == "--model" && i + 1 < argc) bench_model = argv[++i];
        else if (a == "--preload") preload = true;
        else if (a == "--bench") bench_mode = true;
    }

    std::string runtime_dir = base_dir + "/runtime";
    std::string model_dir   = base_dir + "/models";
    std::string ep_lib      = runtime_dir + "/lib/libonnxruntime_vitisai_ep.so";

    setenv("XILINX_XRT", runtime_dir.c_str(), 1);

    // Raise soft RLIMIT_MEMLOCK to hard limit before --bench OR daemon mode so amdxdna BO mmap succeeds
    bool memlock_too_low = false;
    uint64_t memlock_bytes = 0;
    {
        struct rlimit rl{};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
            if (rl.rlim_cur < rl.rlim_max) {
                rl.rlim_cur = rl.rlim_max;
                setrlimit(RLIMIT_MEMLOCK, &rl);
                getrlimit(RLIMIT_MEMLOCK, &rl);
            }
            if (rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur < (64ULL * 1024ULL * 1024ULL)) {
                memlock_too_low = true;
                memlock_bytes = static_cast<uint64_t>(rl.rlim_cur);
            }
            if (!bench_mode) {
                std::fprintf(stderr, "[ally-fg-npud] RLIMIT_MEMLOCK soft=%llu hard=%llu\n",
                             static_cast<unsigned long long>(rl.rlim_cur),
                             static_cast<unsigned long long>(rl.rlim_max));
                if (memlock_too_low) {
                    std::fprintf(stderr,
                                 "[ally-fg-npud] WARNING: RLIMIT_MEMLOCK is only %llu bytes (need >= 64 MB for amdxdna DMA BOs). "
                                 "Add '* soft memlock unlimited' and '* hard memlock unlimited' to "
                                 "/etc/security/limits.d/90-ally-fg-memlock.conf and reboot.\n",
                                 static_cast<unsigned long long>(memlock_bytes));
                }
            }
        }
    }

    auto format_npu_error = [&](const std::exception& e) -> std::string {
        if (!memlock_too_low) return e.what();
        char buf[320];
        if (memlock_bytes >= (1024ULL * 1024ULL)) {
            std::snprintf(buf, sizeof(buf),
                          "RLIMIT_MEMLOCK too low (%llu MB, need >=64 MB) - add '* soft/hard memlock unlimited' in "
                          "/etc/security/limits.d/90-ally-fg-memlock.conf and reboot. Detail: ",
                          static_cast<unsigned long long>(memlock_bytes / (1024ULL * 1024ULL)));
        } else {
            std::snprintf(buf, sizeof(buf),
                          "RLIMIT_MEMLOCK too low (%llu KB, need >=64 MB) - add '* soft/hard memlock unlimited' in "
                          "/etc/security/limits.d/90-ally-fg-memlock.conf and reboot. Detail: ",
                          static_cast<unsigned long long>(memlock_bytes / 1024ULL));
        }
        return std::string(buf) + e.what();
    };

    std::unique_ptr<NpuEngine> engine_ptr;
    try {
        engine_ptr = std::make_unique<NpuEngine>(base_dir, model_dir, runtime_dir, ep_lib);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ally-fg-npud] Engine init failed: %s\n", e.what());
        return 1;
    }
    NpuEngine& engine = *engine_ptr;

    if (bench_mode) {
        auto run_xdna_bench = [&]() {
            if (!engine.has_xdna_model()) {
                throw std::runtime_error("XDNA-VFI v1 ONNX model not installed");
            }
            const uint32_t w = allyfg::XV_ENC_W;
            const uint32_t h = allyfg::XV_ENC_H;
            auto slot = std::make_unique<allyfg::ShmSlot>();
            std::memset(slot.get(), 0, sizeof(*slot));
            slot->gen = 1;
            slot->model_id = allyfg::MODEL_XDNA_VFI;
            slot->in_w = w;
            slot->in_h = h;
            slot->flags = allyfg::FLAG_SKIP_STATIC;
            auto fill = [&](float dx, float dy) {
                for (uint32_t y = 0; y < h; ++y) {
                    for (uint32_t x = 0; x < w; ++x) {
                        float sx = x - dx, sy = y - dy;
                        uint8_t r = static_cast<uint8_t>(std::clamp(128.0f + 90.0f * std::sin(sx * 0.04f + sy * 0.02f), 0.0f, 255.0f));
                        uint8_t g = static_cast<uint8_t>(std::clamp(128.0f + 90.0f * std::cos(sx * 0.03f - sy * 0.05f), 0.0f, 255.0f));
                        uint8_t b = static_cast<uint8_t>(std::clamp(128.0f + 90.0f * std::sin(sx * 0.06f - sy * 0.03f), 0.0f, 255.0f));
                        size_t off = (static_cast<size_t>(y) * w + x) * 4;
                        slot->in_pixels[off + 0] = r;
                        slot->in_pixels[off + 1] = g;
                        slot->in_pixels[off + 2] = b;
                        slot->in_pixels[off + 3] = 255;
                    }
                }
            };
            fill(-8, -4); slot->seq = 1; engine.process_slot(*slot);
            fill(0, 0);   slot->seq = 2; engine.process_slot(*slot);
            double sum_npu = 0, sum_cpu = 0;
            for (int k = 0; k < 20; ++k) {
                fill((k % 2) ? 8.0f : 0.0f, (k % 2) ? 4.0f : 0.0f);
                slot->seq = 3 + k;
                engine.process_slot(*slot);
                if (slot->status != 0 || slot->ready == 0) {
                    throw std::runtime_error("XDNA-VFI bench frame failed");
                }
                sum_npu += slot->npu_ms;
                sum_cpu += slot->cpu_glue_ms;
            }
            double avg_npu = sum_npu / 20.0;
            double avg_cpu = sum_cpu / 20.0;
            double avg_tot = avg_npu + avg_cpu;
            double fps = (avg_tot > 1e-6) ? (1000.0 / avg_tot) : 0.0;
            std::printf("BENCH XDNA-VFI (FG): npu=%.2f ms, cpu=%.2f ms, total=%.2f ms (%.1f FPS)\n",
                        avg_npu, avg_cpu, avg_tot, fps);
        };
        auto run_sr_bench = [&]() {
            if (!engine.has_sr_model()) {
                throw std::runtime_error("XDNA-TSR-1.5x ONNX model not installed");
            }
            auto slot = std::make_unique<allyfg::SrShmSlot>();
            std::memset(slot.get(), 0, sizeof(*slot));
            slot->gen = 777;
            slot->in_w = allyfg::SR_IN_W;
            slot->in_h = allyfg::SR_IN_H;
            for (size_t i = 0; i < allyfg::SR_IN_BYTES; ++i) {
                slot->in_pixels[i] = static_cast<uint8_t>((i * 37u) & 255u);
            }
            slot->seq = 1; engine.process_sr_slot(*slot);
            slot->seq = 2; engine.process_sr_slot(*slot);
            double sum_npu = 0, sum_cpu = 0;
            for (int k = 0; k < 20; ++k) {
                slot->in_pixels[0] = static_cast<uint8_t>(k);
                slot->seq = 3 + k;
                engine.process_sr_slot(*slot);
                if (slot->status != 0 || slot->ready == 0) {
                    throw std::runtime_error("XDNA-TSR bench frame failed");
                }
                sum_npu += slot->npu_ms;
                sum_cpu += slot->cpu_glue_ms;
            }
            double avg_npu = sum_npu / 20.0;
            double avg_cpu = sum_cpu / 20.0;
            double avg_tot = avg_npu + avg_cpu;
            double fps = (avg_tot > 1e-6) ? (1000.0 / avg_tot) : 0.0;
            std::printf("BENCH XDNA-TSR (720p SR): npu=%.2f ms, cpu=%.2f ms, total=%.2f ms (%.1f FPS)\n",
                        avg_npu, avg_cpu, avg_tot, fps);
        };
        auto run_omni_bench = [&]() {
            if (!engine.has_omni_model()) {
                throw std::runtime_error("XDNA-Omni ONNX model not installed");
            }
            auto sr_slot = std::make_unique<allyfg::SrShmSlot>();
            auto fg_slot = std::make_unique<allyfg::ShmSlot>();
            std::memset(sr_slot.get(), 0, sizeof(*sr_slot));
            std::memset(fg_slot.get(), 0, sizeof(*fg_slot));
            sr_slot->gen = 888;
            sr_slot->in_w = allyfg::SR_IN_W;
            sr_slot->in_h = allyfg::SR_IN_H;
            fg_slot->gen = 888;
            fg_slot->flags = allyfg::FLAG_SKIP_STATIC;
            for (size_t i = 0; i < allyfg::SR_IN_BYTES; ++i) {
                sr_slot->in_pixels[i] = static_cast<uint8_t>((i * 37u) & 255u);
            }
            sr_slot->seq = fg_slot->seq = 1; engine.process_omni_slot(*sr_slot, *fg_slot);
            sr_slot->seq = fg_slot->seq = 2; engine.process_omni_slot(*sr_slot, *fg_slot);
            double sum_npu = 0, sum_cpu = 0;
            for (int k = 0; k < 20; ++k) {
                sr_slot->in_pixels[0] = static_cast<uint8_t>(k);
                sr_slot->seq = fg_slot->seq = 3 + k;
                engine.process_omni_slot(*sr_slot, *fg_slot);
                if (sr_slot->status != 0 || sr_slot->ready == 0) {
                    throw std::runtime_error("XDNA-Omni bench frame failed");
                }
                sum_npu += sr_slot->npu_ms;
                sum_cpu += sr_slot->cpu_glue_ms;
            }
            double avg_npu = sum_npu / 20.0;
            double avg_cpu = sum_cpu / 20.0;
            double avg_tot = avg_npu + avg_cpu;
            double fps = (avg_tot > 1e-6) ? (1000.0 / avg_tot) : 0.0;
            std::printf("BENCH XDNA-Omni Quality (720p SR+FG): npu=%.2f ms, cpu=%.2f ms, total=%.2f ms (%.1f FPS)\n",
                        avg_npu, avg_cpu, avg_tot, fps);
        };
        auto run_omni_2x_bench = [&]() {
            if (!engine.has_omni_2x_model()) {
                throw std::runtime_error("XDNA-Omni-2x ONNX model not installed");
            }
            auto sr_slot = std::make_unique<allyfg::SrShmSlot>();
            auto fg_slot = std::make_unique<allyfg::ShmSlot>();
            std::memset(sr_slot.get(), 0, sizeof(*sr_slot));
            std::memset(fg_slot.get(), 0, sizeof(*fg_slot));
            sr_slot->gen = 999;
            sr_slot->in_w = allyfg::SR2X_IN_W;
            sr_slot->in_h = allyfg::SR2X_IN_H;
            fg_slot->gen = 999;
            fg_slot->flags = allyfg::FLAG_SKIP_STATIC;
            for (size_t i = 0; i < allyfg::SR2X_IN_BYTES; ++i) {
                sr_slot->in_pixels[i] = static_cast<uint8_t>((i * 37u) & 255u);
            }
            sr_slot->seq = fg_slot->seq = 1; engine.process_omni_2x_slot(*sr_slot, fg_slot.get());
            sr_slot->seq = fg_slot->seq = 2; engine.process_omni_2x_slot(*sr_slot, fg_slot.get());
            double sum_npu = 0, sum_cpu = 0;
            for (int k = 0; k < 20; ++k) {
                sr_slot->in_pixels[0] = static_cast<uint8_t>(k);
                sr_slot->seq = fg_slot->seq = 3 + k;
                engine.process_omni_2x_slot(*sr_slot, fg_slot.get());
                if (sr_slot->status != 0 || sr_slot->ready == 0) {
                    throw std::runtime_error("XDNA-Omni-2x bench frame failed");
                }
                sum_npu += sr_slot->npu_ms;
                sum_cpu += sr_slot->cpu_glue_ms;
            }
            double avg_npu = sum_npu / 20.0;
            double avg_cpu = sum_cpu / 20.0;
            double avg_tot = avg_npu + avg_cpu;
            double fps = (avg_tot > 1e-6) ? (1000.0 / avg_tot) : 0.0;
            std::printf("BENCH XDNA-Omni Performance (540p SR+FG): npu=%.2f ms, cpu=%.2f ms, total=%.2f ms (%.1f FPS)\n",
                        avg_npu, avg_cpu, avg_tot, fps);
        };
        auto run_omni_1440p_bench = [&]() {
            if (!engine.has_omni_1440p_model()) {
                throw std::runtime_error("XDNA-Omni 1440p ONNX model not installed");
            }
            auto sr_slot = std::make_unique<allyfg::SrShmSlot>();
            auto fg_slot = std::make_unique<allyfg::ShmSlot>();
            std::memset(sr_slot.get(), 0, sizeof(*sr_slot));
            std::memset(fg_slot.get(), 0, sizeof(*fg_slot));
            sr_slot->gen = 1440;
            sr_slot->flags = allyfg::FLAG_SR_TARGET_1440P;
            sr_slot->in_w = allyfg::SR_IN_W;
            sr_slot->in_h = allyfg::SR_IN_H;
            fg_slot->gen = 1440;
            fg_slot->flags = allyfg::FLAG_SKIP_STATIC;
            for (size_t i = 0; i < allyfg::SR_IN_BYTES; ++i) {
                sr_slot->in_pixels[i] = static_cast<uint8_t>((i * 37u) & 255u);
            }
            sr_slot->seq = fg_slot->seq = 1; engine.process_omni_1440p_slot(*sr_slot, fg_slot.get());
            sr_slot->seq = fg_slot->seq = 2; engine.process_omni_1440p_slot(*sr_slot, fg_slot.get());
            double sum_npu = 0, sum_cpu = 0;
            for (int k = 0; k < 20; ++k) {
                sr_slot->in_pixels[0] = static_cast<uint8_t>(k);
                sr_slot->seq = fg_slot->seq = 3 + k;
                engine.process_omni_1440p_slot(*sr_slot, fg_slot.get());
                if (sr_slot->status != 0 || sr_slot->ready == 0) {
                    throw std::runtime_error("XDNA-Omni 1440p bench frame failed");
                }
                sum_npu += sr_slot->npu_ms;
                sum_cpu += sr_slot->cpu_glue_ms;
            }
            double avg_npu = sum_npu / 20.0;
            double avg_cpu = sum_cpu / 20.0;
            double avg_tot = avg_npu + avg_cpu;
            double fps = (avg_tot > 1e-6) ? (1000.0 / avg_tot) : 0.0;
            std::printf("BENCH XDNA-Omni 1440p (720p->1440p SR+FG): npu=%.2f ms, cpu=%.2f ms, total=%.2f ms (%.1f FPS)\n",
                        avg_npu, avg_cpu, avg_tot, fps);
        };
        try {
            if (bench_model == "xdna") {
                run_xdna_bench();
            } else if (bench_model == "sr") {
                run_sr_bench();
            } else if (bench_model == "omni") {
                run_omni_bench();
            } else if (bench_model == "omni2x") {
                run_omni_2x_bench();
            } else if (bench_model == "omni1440p") {
                run_omni_1440p_bench();
            } else if (bench_model == "both" || bench_model == "all") {
                if (engine.has_xdna_model()) run_xdna_bench();
                if (engine.has_sr_model()) run_sr_bench();
                if (engine.has_omni_model()) run_omni_bench();
                if (engine.has_omni_2x_model()) run_omni_2x_bench();
                if (engine.has_omni_1440p_model()) run_omni_1440p_bench();
            } else {
                if (engine.has_omni_model()) run_omni_bench();
                else if (engine.has_omni_2x_model()) run_omni_2x_bench();
                else if (engine.has_omni_1440p_model()) run_omni_1440p_bench();
                else if (engine.has_xdna_model()) run_xdna_bench();
                else run_sr_bench();
            }
            return 0;
        } catch (const std::exception& e) {
            std::string msg = format_npu_error(e);
            std::fprintf(stderr, "BENCH FAILED: %s\n", msg.c_str());
            return 1;
        }
    }

    // Install SIGINT/SIGTERM without SA_RESTART so blocking syscalls wake cleanly on shutdown
    struct sigaction sa{};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "Socket path too long: %s\n", sock_path.c_str());
        return 1;
    }

    // Acquire exclusive instance lock BEFORE unlinking/binding socket so two daemons never clobber each other
    std::string lock_path = sock_path + ".lock";
    int lock_fd = open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lock_fd < 0) {
        std::perror("open lockfile");
        return 1;
    }
    if (flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
        std::fprintf(stderr, "[ally-fg-npud] Another instance is already running on %s\n", sock_path.c_str());
        close(lock_fd);
        return 1;
    }

    unlink(sock_path.c_str());
    int listen_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (listen_fd < 0) {
        std::perror("socket");
        close(lock_fd);
        return 1;
    }
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    mode_t old_umask = umask(0077);
    int bind_rc = bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
    umask(old_umask);
    if (bind_rc < 0) {
        std::perror("bind");
        close(listen_fd);
        close(lock_fd);
        return 1;
    }
    chmod(sock_path.c_str(), 0600);
    if (listen(listen_fd, 8) < 0) {
        std::perror("listen");
        close(listen_fd);
        unlink(sock_path.c_str());
        close(lock_fd);
        return 1;
    }

    Telemetry tel;
    tel.model = "xdna_vfi";
    tel.has_sr_model = engine.has_sr_model() || engine.has_omni_model() || engine.has_omni_2x_model() || engine.has_omni_1440p_model();
    if (preload) {
        try {
            if (engine.has_xdna_model()) engine.ensure_xdna_loaded();
            else if (engine.has_omni_model()) engine.ensure_omni_loaded();
            else if (engine.has_omni_2x_model()) engine.ensure_omni_2x_loaded();
            else if (engine.has_omni_1440p_model()) engine.ensure_omni_1440p_loaded();
            tel.npu_loaded = engine.is_loaded();
        } catch (const std::exception& e) {
            tel.state = "error";
            tel.last_error = format_npu_error(e);
            std::fprintf(stderr, "[ally-fg-npud] Preload failed: %s\n", tel.last_error.c_str());
        }
    }
    write_stats(stats_path, tel);
    std::fprintf(stderr, "[ally-fg-npud] Listening on %s (models: %s, xdna_vfi=%s, xdna_tsr15=%s, xdna_omni=%s, xdna_omni2x=%s, xdna_omni1440p=%s)\n",
                 sock_path.c_str(), model_dir.c_str(),
                 engine.has_xdna_model() ? "yes" : "no",
                 engine.has_sr_model() ? "yes" : "no",
                 engine.has_omni_model() ? "yes" : "no",
                 engine.has_omni_2x_model() ? "yes" : "no",
                 engine.has_omni_1440p_model() ? "yes" : "no");
    std::fflush(stderr);

    static constexpr size_t MAX_CLIENTS = 16;
    std::vector<std::unique_ptr<ClientConn>> clients;
    GamescopeTouchScaleGuard touch_guard;
    uint64_t next_conn_id = 1;
    uint64_t active_conn_id = 0;
    uint64_t fg_conn_id = 0;
    auto last_npu_work = Clock::now();
    auto last_stats_write = Clock::now();
    Clock::time_point sr_err_until{};
    Clock::time_point fg_err_until{};
    float ema_npu_ms = 0.0f;
    float ema_cpu_ms = 0.0f;
    float ema_sr_npu_ms = 0.0f;
    float ema_sr_cpu_ms = 0.0f;

    auto sync_loaded_models_mask = [&](uint32_t mask) {
        for (const auto& cl : clients) {
            if (cl && cl->shm) {
                __atomic_store_n(&cl->shm->loaded_models, mask, __ATOMIC_RELEASE);
            }
        }
    };
    auto sync_loaded_models = [&]() {
        sync_loaded_models_mask(engine.loaded_models_mask());
    };

    auto reset_telemetry_idle = [&]() {
        tel.state = "idle";
        tel.client_pid = 0;
        tel.app_name.clear();
        tel.fg_active = false;
        tel.sr_active = false;
        tel.real_fps = 0.0f;
        tel.out_fps = 0.0f;
        ema_npu_ms = 0.0f;
        ema_cpu_ms = 0.0f;
        ema_sr_npu_ms = 0.0f;
        ema_sr_cpu_ms = 0.0f;
        tel.npu_ms = 0.0f;
        tel.cpu_glue_ms = 0.0f;
        tel.sr_npu_ms = 0.0f;
        tel.sr_cpu_ms = 0.0f;
        tel.last_error.clear();
        active_conn_id = 0;
        fg_conn_id = 0;
    };

    while (!g_stop.load(std::memory_order_relaxed)) {
        std::vector<struct pollfd> pfds;
        pfds.reserve(1 + clients.size());
        pfds.push_back({listen_fd, POLLIN, 0});
        for (const auto& c : clients) {
            pfds.push_back({c->fd, POLLIN, 0});
        }

        int pr = poll(pfds.data(), pfds.size(), 500);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }

        // Accept new clients
        if (pfds[0].revents & POLLIN) {
            int cfd = accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
            if (cfd >= 0) {
                // Bound every client recv/send so a stalled/malicious peer can never freeze the daemon
                struct timeval tv{0, 300000};
                setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

                bool ok = false;
                struct ucred cred{};
                socklen_t cred_len = sizeof(cred);
                const bool cred_ok = (getsockopt(cfd, SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) == 0
                                   && cred.uid == geteuid());

                if (cred_ok && clients.size() < MAX_CLIENTS) {
                    int shm_fd = recv_memfd(cfd);
                    if (shm_fd >= 0) {
                        struct stat st{};
                        int seals = fcntl(shm_fd, F_GET_SEALS);
                        const bool shm_valid = (fstat(shm_fd, &st) == 0)
                                            && S_ISREG(st.st_mode)
                                            && st.st_size >= static_cast<off_t>(sizeof(allyfg::ShmRegion))
                                            && seals >= 0
                                            && (seals & F_SEAL_SHRINK) != 0;
                        void* ptr = shm_valid
                            ? mmap(nullptr, sizeof(allyfg::ShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0)
                            : MAP_FAILED;
                        if (ptr != MAP_FAILED) {
                            auto* reg = static_cast<allyfg::ShmRegion*>(ptr);
                            if (reg->magic == allyfg::IPC_MAGIC && reg->version == allyfg::IPC_VERSION) {
                                reg->has_sr_model = (engine.has_sr_model() ? allyfg::CAP_SR_TSR : 0u)
                                                  | (engine.has_omni_model() ? allyfg::CAP_SR_OMNI : 0u)
                                                  | (engine.has_omni_2x_model() ? allyfg::CAP_SR_OMNI_2X : 0u)
                                                  | (engine.has_omni_1440p_model() ? allyfg::CAP_SR_OMNI_1440P : 0u);
                                __atomic_store_n(&reg->loaded_models, engine.loaded_models_mask(), __ATOMIC_RELEASE);
                                char name_buf[sizeof(reg->app_name)] = {};
                                std::memcpy(name_buf, reg->app_name, sizeof(name_buf));
                                name_buf[sizeof(name_buf) - 1] = '\0';
                                uint32_t peer_pid = (cred.pid > 0) ? static_cast<uint32_t>(cred.pid) : reg->client_pid;

                                char ack = 'K';
                                if (write_exact(cfd, &ack, 1)) {
                                    auto conn = std::make_unique<ClientConn>();
                                    conn->fd = cfd;
                                    conn->shm_fd = shm_fd;
                                    conn->shm = reg;
                                    conn->pid = peer_pid;
                                    conn->app_name = name_buf;
                                    conn->conn_id = next_conn_id++;
                                    cfd = -1;
                                    shm_fd = -1;
                                    std::fprintf(stderr, "[ally-fg-npud] Client connected: id=%llu pid=%u app=%s\n",
                                                 static_cast<unsigned long long>(conn->conn_id),
                                                 conn->pid, conn->app_name.c_str());
                                    std::fflush(stderr);
                                    clients.push_back(std::move(conn));
                                    ok = true;
                                }
                            }
                            if (!ok) {
                                munmap(ptr, sizeof(allyfg::ShmRegion));
                            }
                        }
                        if (shm_fd >= 0) close(shm_fd);
                    }
                }
                if (!ok && cfd >= 0) {
                    char nak = 'E';
                    (void)write_exact(cfd, &nak, 1);
                    close(cfd);
                }
            }
        }

        // Handle client requests
        for (size_t i = 0; i < clients.size(); ) {
            if (i + 1 >= pfds.size()) break;
            short rev = pfds[i + 1].revents;
            if (rev == 0) { ++i; continue; }
            auto& c = clients[i];
            bool drop = false;
            if (rev & (POLLERR | POLLHUP | POLLNVAL)) {
                drop = true;
            } else if (rev & POLLIN) {
                allyfg::IpcReq req{};
                if (!read_exact(c->fd, &req, sizeof(req))) {
                    drop = true;
                } else {
                    allyfg::IpcResp resp{0, req.slot};
                    bool update_tel = false;
                    if (req.op == allyfg::OP_PING) {
                        resp.status = 0;
                    } else if (req.op == allyfg::OP_SET_VIRTUAL_SR) {
                        const uint32_t lr_w = req.slot & 0xFFFFu;
                        const uint32_t lr_h = (req.slot >> 16) & 0xFFFFu;
                        const uint32_t hr_w = req.mult & 0xFFFFu;
                        const uint32_t hr_h = (req.mult >> 16) & 0xFFFFu;
                        const uint32_t disp_num = (req.active > 1u) ? (req.active - 1u) : 0u;
                        touch_guard.apply(c->conn_id, disp_num, lr_w, lr_h, hr_w, hr_h);
                        resp.status = 0;
                    } else if (req.op == allyfg::OP_RESET) {
                        engine.reset_vfi_ring_if_owner(c->conn_id);
                        engine.reset_omni_ring_if_owner(c->conn_id);
                        engine.reset_omni_2x_ring_if_owner(c->conn_id);
                        engine.reset_omni_1440p_ring_if_owner(c->conn_id);
                        if (c->conn_id == fg_conn_id && req.active == 0) {
                            tel.fg_active = false;
                            fg_conn_id = 0;
                        }
                        if (active_conn_id == 0 || c->conn_id == active_conn_id) {
                            tel.fg_active = req.active != 0;
                            if (tel.fg_active) fg_conn_id = c->conn_id;
                            else if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                            if (!tel.fg_active && (tel.model == "xdna_omni" || tel.model == "xdna_omni_2x" || tel.model == "xdna_omni_1440p")) {
                                tel.sr_active = false;
                            }
                            if (!tel.fg_active && !tel.sr_active) {
                                tel.state = "idle";
                            }
                            update_tel = true;
                        }
                    } else if (req.op == allyfg::OP_SR_RESET) {
                        engine.reset_sr_ring_if_owner(c->conn_id);
                        engine.reset_omni_ring_if_owner(c->conn_id);
                        engine.reset_omni_2x_ring_if_owner(c->conn_id);
                        engine.reset_omni_1440p_ring_if_owner(c->conn_id);
                        if (active_conn_id == 0 || c->conn_id == active_conn_id) {
                            tel.sr_active = req.active != 0;
                            if (!tel.fg_active && !tel.sr_active) {
                                tel.state = "idle";
                            }
                            update_tel = true;
                        }
                    } else if (req.op == allyfg::OP_SR_PROCESS) {
                        if (req.slot >= allyfg::SHM_SLOTS) {
                            resp.status = 1;
                        } else if (engine.concurrent_sr_vfi_unsupported() && (req.mult > 1u || tel.fg_active)) {
                            auto& sr_slot = c->shm->sr_slots[req.slot];
                            sr_slot.status = 1;
                            sr_slot.ready = 0;
                            if (active_conn_id == 0 || c->conn_id == active_conn_id) {
                                tel.sr_active = false;
                            }
                        } else if (Clock::now() < sr_err_until) {
                            auto& sr_slot = c->shm->sr_slots[req.slot];
                            sr_slot.status = 1;
                            sr_slot.ready = 0;
                            if (active_conn_id == 0 || c->conn_id == active_conn_id) {
                                tel.sr_active = false;
                            }
                        } else {
                            active_conn_id = c->conn_id;
                            update_tel = true;
                            auto& sr_slot = c->shm->sr_slots[req.slot];
                            const bool is_1440p = (sr_slot.flags & allyfg::FLAG_SR_TARGET_1440P) != 0;
                            const bool is_2x = !is_1440p && (sr_slot.in_w == allyfg::SR2X_IN_W && sr_slot.in_h == allyfg::SR2X_IN_H);
                            try {
                                if (is_1440p) {
                                    engine.process_omni_1440p_slot(sr_slot, nullptr, c->conn_id);
                                } else if (is_2x) {
                                    engine.process_omni_2x_slot(sr_slot, nullptr, c->conn_id);
                                } else {
                                    engine.process_sr_slot(sr_slot, c->conn_id);
                                }
                                sync_loaded_models();
                                tel.npu_loaded = engine.is_loaded();
                                tel.has_sr_model = engine.has_sr_model() || engine.has_omni_model() || engine.has_omni_2x_model() || engine.has_omni_1440p_model();
                                tel.model = is_1440p ? "xdna_omni_1440p" : (is_2x ? "xdna_omni_2x" : "xdna_tsr");
                                tel.sr_active = sr_slot.ready != 0;
                                if (sr_slot.ready) {
                                    last_npu_work = Clock::now();
                                    tel.state = "active";
                                    tel.last_error.clear();
                                    if (sr_slot.npu_ms > 0.0f) {
                                        ema_sr_npu_ms = (ema_sr_npu_ms == 0.0f) ? sr_slot.npu_ms : (ema_sr_npu_ms * 0.85f + sr_slot.npu_ms * 0.15f);
                                        ema_sr_cpu_ms = (ema_sr_cpu_ms == 0.0f) ? sr_slot.cpu_glue_ms : (ema_sr_cpu_ms * 0.85f + sr_slot.cpu_glue_ms * 0.15f);
                                    }
                                }
                            } catch (const std::exception& e) {
                                // Non-fatal for SR: unload broken XRT session so post-resume recovery works cleanly
                                if (is_1440p) engine.unload_omni_1440p();
                                else if (is_2x) engine.unload_omni_2x();
                                else engine.unload_sr();
                                sync_loaded_models();
                                sr_err_until = Clock::now() + std::chrono::seconds(3);
                                resp.status = 1;
                                c->shm->sr_slots[req.slot].status = 2;
                                c->shm->sr_slots[req.slot].ready = 0;
                                tel.npu_loaded = engine.is_loaded();
                                tel.sr_active = false;
                                tel.last_error = format_npu_error(e);
                                std::fprintf(stderr, "[ally-fg-npud] NPU SR error (unloaded SR session; falling back to spatial): %s\n", tel.last_error.c_str());
                                std::fflush(stderr);
                            }
                        }
                    } else if (req.op == allyfg::OP_SR_FG_PROCESS) {
                        if (req.slot >= allyfg::SHM_SLOTS) {
                            resp.status = 1;
                        } else if (Clock::now() < fg_err_until) {
                            active_conn_id = c->conn_id;
                            update_tel = true;
                            auto& sr_slot = c->shm->sr_slots[req.slot];
                            auto& fg_slot = c->shm->slots[req.slot];
                            sr_slot.status = 2; sr_slot.ready = 0;
                            fg_slot.status = 2; fg_slot.ready = 0;
                            tel.fg_active = false;
                            if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                            tel.sr_active = false;
                            resp.status = 2;
                        } else {
                            active_conn_id = c->conn_id;
                            update_tel = true;
                            auto& sr_slot = c->shm->sr_slots[req.slot];
                            auto& fg_slot = c->shm->slots[req.slot];
                            const bool want_1440p = (sr_slot.flags & allyfg::FLAG_SR_TARGET_1440P) != 0;
                            const bool use_omni_1440p = want_1440p
                                                     && engine.has_omni_1440p_model()
                                                     && (fg_slot.model_id == allyfg::MODEL_XDNA_VFI)
                                                     && (sr_slot.in_w == allyfg::SR_IN_W && sr_slot.in_h == allyfg::SR_IN_H);
                            const bool use_omni_2x = !want_1440p
                                                  && engine.has_omni_2x_model()
                                                  && (fg_slot.model_id == allyfg::MODEL_XDNA_VFI)
                                                  && (sr_slot.in_w == allyfg::SR2X_IN_W && sr_slot.in_h == allyfg::SR2X_IN_H);
                            const bool use_omni = !want_1440p && !use_omni_2x
                                               && engine.has_omni_model()
                                               && (fg_slot.model_id == allyfg::MODEL_XDNA_VFI)
                                               && (sr_slot.in_w == allyfg::SR_IN_W && sr_slot.in_h == allyfg::SR_IN_H);
                            if (use_omni_1440p || use_omni_2x || use_omni) {
                                // Single-pass fused XDNA-Omni (1440p, 720p->1080p, or 540p->1080p) in 1 NPU call!
                                try {
                                    uint32_t prev_m = engine.active_model_id();
                                    if (use_omni_1440p) {
                                        engine.process_omni_1440p_slot(sr_slot, &fg_slot, c->conn_id);
                                    } else if (use_omni_2x) {
                                        engine.process_omni_2x_slot(sr_slot, &fg_slot, c->conn_id);
                                    } else {
                                        engine.process_omni_slot(sr_slot, fg_slot, c->conn_id);
                                    }
                                    sync_loaded_models();
                                    last_npu_work = Clock::now();
                                    if (engine.active_model_id() != prev_m) {
                                        ema_npu_ms = 0.0f;
                                        ema_cpu_ms = 0.0f;
                                    }
                                    tel.npu_loaded = engine.is_loaded();
                                    tel.has_sr_model = engine.has_sr_model() || engine.has_omni_model() || engine.has_omni_2x_model() || engine.has_omni_1440p_model();
                                    tel.model = use_omni_1440p ? "xdna_omni_1440p" : (use_omni_2x ? "xdna_omni_2x" : "xdna_omni");
                                    tel.state = "active";
                                    tel.sr_active = sr_slot.ready != 0;
                                    tel.fg_active = true;
                                    fg_conn_id = c->conn_id;
                                    tel.last_error.clear();
                                    if (sr_slot.npu_ms > 0.0f) {
                                        ema_npu_ms = (ema_npu_ms == 0.0f) ? sr_slot.npu_ms : (ema_npu_ms * 0.85f + sr_slot.npu_ms * 0.15f);
                                        ema_cpu_ms = (ema_cpu_ms == 0.0f) ? sr_slot.cpu_glue_ms : (ema_cpu_ms * 0.85f + sr_slot.cpu_glue_ms * 0.15f);
                                        ema_sr_npu_ms = ema_npu_ms;
                                        ema_sr_cpu_ms = ema_cpu_ms;
                                    }
                                } catch (const std::exception& e) {
                                    sync_loaded_models_mask(engine.concurrent_sr_vfi_unsupported() ? allyfg::LOADED_NO_CONCURRENT_SR_VFI : 0u);
                                    engine.unload();
                                    sync_loaded_models();
                                    fg_err_until = Clock::now() + std::chrono::seconds(3);
                                    resp.status = 2;
                                    fg_slot.status = 2;
                                    fg_slot.ready = 0;
                                    sr_slot.status = 2;
                                    sr_slot.ready = 0;
                                    tel.npu_loaded = false;
                                    tel.fg_active = false;
                                    if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                    tel.sr_active = false;
                                    tel.state = "error";
                                    tel.last_error = format_npu_error(e);
                                    write_stats(stats_path, tel);
                                    std::fprintf(stderr, "[ally-fg-npud] %s error (unloaded for recovery): %s\n",
                                                 use_omni_1440p ? "XDNA-Omni-1440p" : (use_omni_2x ? "XDNA-Omni-2x" : "XDNA-Omni"),
                                                 tel.last_error.c_str());
                                    std::fflush(stderr);
                                }
                            } else {
                                // Fallback: sequential XDNA-TSR + XDNA-VFI (1080p only; skip SR if 1440p or XRT can't hold both)
                                if (!want_1440p && !engine.concurrent_sr_vfi_unsupported() && engine.has_sr_model() && Clock::now() >= sr_err_until) {
                                    try {
                                        engine.process_sr_slot(sr_slot, c->conn_id);
                                        sync_loaded_models();
                                        tel.has_sr_model = engine.has_sr_model() || engine.has_omni_model() || engine.has_omni_2x_model() || engine.has_omni_1440p_model();
                                        tel.sr_active = sr_slot.ready != 0;
                                        if (sr_slot.ready && sr_slot.npu_ms > 0.0f) {
                                            ema_sr_npu_ms = (ema_sr_npu_ms == 0.0f) ? sr_slot.npu_ms : (ema_sr_npu_ms * 0.85f + sr_slot.npu_ms * 0.15f);
                                            ema_sr_cpu_ms = (ema_sr_cpu_ms == 0.0f) ? sr_slot.cpu_glue_ms : (ema_sr_cpu_ms * 0.85f + sr_slot.cpu_glue_ms * 0.15f);
                                        }
                                    } catch (const std::exception& e) {
                                        engine.unload_sr();
                                        sync_loaded_models();
                                        sr_err_until = Clock::now() + std::chrono::seconds(3);
                                        sr_slot.status = 2;
                                        sr_slot.ready = 0;
                                        tel.sr_active = false;
                                        std::string msg = format_npu_error(e);
                                        std::fprintf(stderr, "[ally-fg-npud] NPU SR error in SR+FG (unloaded SR; falling back to spatial): %s\n", msg.c_str());
                                        std::fflush(stderr);
                                    }
                                } else {
                                    sr_slot.status = 1;
                                    sr_slot.ready = 0;
                                    tel.sr_active = false;
                                }
                                try {
                                    uint32_t prev_m = engine.active_model_id();
                                    engine.process_slot(fg_slot, c->conn_id);
                                    sync_loaded_models();
                                    last_npu_work = Clock::now();
                                    if (engine.active_model_id() != prev_m) {
                                        ema_npu_ms = 0.0f;
                                        ema_cpu_ms = 0.0f;
                                    }
                                    tel.npu_loaded = engine.is_loaded();
                                    tel.model = "xdna_vfi";
                                    tel.state = "active";
                                    tel.fg_active = true;
                                    fg_conn_id = c->conn_id;
                                    tel.last_error.clear();
                                    if (fg_slot.npu_ms > 0.0f) {
                                        ema_npu_ms = (ema_npu_ms == 0.0f) ? fg_slot.npu_ms : (ema_npu_ms * 0.85f + fg_slot.npu_ms * 0.15f);
                                        ema_cpu_ms = (ema_cpu_ms == 0.0f) ? fg_slot.cpu_glue_ms : (ema_cpu_ms * 0.85f + fg_slot.cpu_glue_ms * 0.15f);
                                    }
                                } catch (const std::exception& e) {
                                    sync_loaded_models_mask(engine.concurrent_sr_vfi_unsupported() ? allyfg::LOADED_NO_CONCURRENT_SR_VFI : 0u);
                                    engine.unload();
                                    sync_loaded_models();
                                    fg_err_until = Clock::now() + std::chrono::seconds(3);
                                    resp.status = 2;
                                    fg_slot.status = 2;
                                    fg_slot.ready = 0;
                                    sr_slot.status = 2;
                                    sr_slot.ready = 0;
                                    tel.npu_loaded = false;
                                    tel.fg_active = false;
                                    if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                    tel.sr_active = false;
                                    tel.state = "error";
                                    tel.last_error = format_npu_error(e);
                                    write_stats(stats_path, tel);
                                    std::fprintf(stderr, "[ally-fg-npud] NPU FG error (unloaded for recovery): %s\n", tel.last_error.c_str());
                                    std::fflush(stderr);
                                }
                            }
                        }
                    } else if (req.op == allyfg::OP_PROCESS) {
                        if (req.slot >= allyfg::SHM_SLOTS) {
                            resp.status = 1;
                        } else if (Clock::now() < fg_err_until) {
                            active_conn_id = c->conn_id;
                            update_tel = true;
                            tel.sr_active = false;
                            tel.fg_active = false;
                            if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                            c->shm->slots[req.slot].status = 2;
                            c->shm->slots[req.slot].ready = 0;
                            resp.status = 2;
                        } else {
                            active_conn_id = c->conn_id;
                            update_tel = true;
                            tel.sr_active = false;
                            try {
                                auto& slot = c->shm->slots[req.slot];
                                uint32_t prev_m = engine.active_model_id();
                                engine.process_slot(slot, c->conn_id);
                                sync_loaded_models();
                                if (slot.status == 0) {
                                    last_npu_work = Clock::now();
                                }
                                if (engine.active_model_id() != prev_m) {
                                    ema_npu_ms = 0.0f;
                                    ema_cpu_ms = 0.0f;
                                }
                                tel.npu_loaded = engine.is_loaded();
                                tel.model = "xdna_vfi";
                                tel.state = "active";
                                tel.last_error.clear();
                                if (slot.npu_ms > 0.0f) {
                                    ema_npu_ms = (ema_npu_ms == 0.0f) ? slot.npu_ms : (ema_npu_ms * 0.85f + slot.npu_ms * 0.15f);
                                    ema_cpu_ms = (ema_cpu_ms == 0.0f) ? slot.cpu_glue_ms : (ema_cpu_ms * 0.85f + slot.cpu_glue_ms * 0.15f);
                                }
                            } catch (const std::exception& e) {
                                sync_loaded_models_mask(engine.concurrent_sr_vfi_unsupported() ? allyfg::LOADED_NO_CONCURRENT_SR_VFI : 0u);
                                engine.unload();
                                sync_loaded_models();
                                fg_err_until = Clock::now() + std::chrono::seconds(3);
                                resp.status = 2;
                                c->shm->slots[req.slot].status = 2;
                                c->shm->slots[req.slot].ready = 0;
                                tel.npu_loaded = false;
                                tel.fg_active = false;
                                if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                tel.state = "error";
                                tel.last_error = format_npu_error(e);
                                write_stats(stats_path, tel);
                                std::fprintf(stderr, "[ally-fg-npud] NPU error (unloaded for recovery): %s\n", tel.last_error.c_str());
                                std::fflush(stderr);
                            }
                        }
                    } else {
                        resp.status = 1;
                    }
                    if (update_tel) {
                        tel.client_pid = c->pid;
                        tel.app_name = c->app_name;
                        tel.real_fps = safe_float(req.real_fps);
                        tel.out_fps = safe_float(req.out_fps);
                        tel.mult = req.mult;
                        if (req.op == allyfg::OP_PROCESS && resp.status == 0) {
                            tel.fg_active = req.active != 0;
                            if (tel.fg_active) fg_conn_id = c->conn_id;
                            else if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                        }
                        tel.npu_ms = ema_npu_ms;
                        tel.cpu_glue_ms = ema_cpu_ms;
                        tel.sr_npu_ms = ema_sr_npu_ms;
                        tel.sr_cpu_ms = ema_sr_cpu_ms;
                    }
                    if (!write_exact(c->fd, &resp, sizeof(resp))) {
                        drop = true;
                    }
                }
            }
            if (drop) {
                const uint64_t dropped_id = c->conn_id;
                std::fprintf(stderr, "[ally-fg-npud] Client disconnected: id=%llu pid=%u app=%s\n",
                             static_cast<unsigned long long>(dropped_id), c->pid, c->app_name.c_str());
                std::fflush(stderr);
                clients.erase(clients.begin() + static_cast<ptrdiff_t>(i));
                touch_guard.restore_if_owner(dropped_id);
                engine.reset_vfi_ring_if_owner(dropped_id);
                engine.reset_sr_ring_if_owner(dropped_id);
                engine.reset_omni_ring_if_owner(dropped_id);
                engine.reset_omni_2x_ring_if_owner(dropped_id);
                engine.reset_omni_1440p_ring_if_owner(dropped_id);
                if (clients.empty()) {
                    touch_guard.restore_all();
                    engine.reset_ring();
                    reset_telemetry_idle();
                    write_stats(stats_path, tel);
                } else if (dropped_id == active_conn_id) {
                    reset_telemetry_idle();
                    write_stats(stats_path, tel);
                } else if (dropped_id == fg_conn_id) {
                    tel.fg_active = false;
                    fg_conn_id = 0;
                    write_stats(stats_path, tel);
                }
                break;
            }
            ++i;
        }

        auto now = Clock::now();
        if (engine.is_loaded() && idle_unload_sec > 0 &&
            std::chrono::duration_cast<std::chrono::seconds>(now - last_npu_work).count() >= idle_unload_sec) {
            // Clear loaded_models BEFORE tearing down sessions so any racing client sees load budget needed
            sync_loaded_models_mask(engine.concurrent_sr_vfi_unsupported() ? allyfg::LOADED_NO_CONCURRENT_SR_VFI : 0u);
            engine.unload();
            sync_loaded_models();
            tel.npu_loaded = false;
            reset_telemetry_idle();
            write_stats(stats_path, tel);
        }

        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_stats_write).count() >= 500) {
            last_stats_write = now;
            tel.npu_loaded = engine.is_loaded();
            write_stats(stats_path, tel);
        }
    }

    close(listen_fd);
    unlink(sock_path.c_str());
    unlink(stats_path.c_str());
    close(lock_fd);
    return 0;
}
