// libally_fg_vk.so — Zero-dependency Vulkan implicit layer for Ally FrameGen (AMD XDNA 2 NPU)
// Clean-room C++17 implementation (MIT License)

#define VK_NO_PROTOTYPES
#include "../third_party/include/vulkan/vk_layer.h"
#include "../third_party/include/vulkan/vulkan.h"

#include "../common/config.hpp"
#include "../common/ipc.hpp"
#include "downscale_box_spv.hpp"
#include "dualpyr_4tap_spv.hpp"
#include "sr_upscale_spv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef VK_LAYER_EXPORT
#define VK_LAYER_EXPORT __attribute__((visibility("default")))
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct ProcessIdentity {
    std::string display_name;            // shown in Decky telemetry
    std::vector<std::string> match_keys; // SteamAppId, SteamGameId, shortcut appid, exe name
    bool should_hook = false;            // true only for Steam games / opted-in apps / ALLY_FG=1
};

bool is_blocked_helper_exe(const std::string& lower_name) {
    static const char* const kBlocked[] = {
        "gamescope", "steam", "steamwebhelper", "steam-runtime", "fossilize_replay",
        "kwin_wayland", "kwin_x11", "plasmashell", "xwayland", "pipewire", "mangoapp",
        "vulkaninfo", "plex", "plezy", "moonlight", "mpv", "firefox", "chromium", "chrome",
        "wine", "wine64", "wine-preloader", "wine64-preloader",
        "steam.exe", "explorer.exe", "tabtip.exe", "xalia.exe", "services.exe", "winedevice.exe",
        "plugplay.exe", "svchost.exe", "rpcss.exe", "conhost.exe", "start.exe",
        "rundll32.exe", "msiexec.exe", "wineboot.exe", "wineserver", "proton",
        "crashhandler.exe", "crashreport.exe", "unitycrashhandler64.exe", "unitycrashhandler32.exe",
        "unrealcefsubprocess.exe", "epicwebhelper.exe", "eadesktop.exe", "eabackgroundservice.exe",
        "ubisoftconnect.exe", "upc.exe", "battle.net.exe", "launcher.exe", "socialclubhelper.exe",
        "gameoverlayui", "cmd.exe", "winecfg.exe", "regedit.exe", "vulkandriverquery", "steamservice.exe",
    };
    for (const char* b : kBlocked) {
        if (lower_name == b) return true;
    }
    if (lower_name.find("crashhandler") != std::string::npos) return true;
    if (lower_name.find("crashreport") != std::string::npos) return true;
    if (lower_name.find("cefsubprocess") != std::string::npos) return true;
    if (lower_name.find("webhelper") != std::string::npos) return true;
    return false;
}

std::string extract_exe_from_token(const std::string& raw) {
    // Strip surrounding quotes and split out the .exe token if flags were appended in one arg
    std::string s = raw;
    if (!s.empty() && (s.front() == '"' || s.front() == '\'')) s.erase(s.begin());
    std::string lower = allyfg::lower_str(s);
    size_t exe_pos = lower.find(".exe");
    while (exe_pos != std::string::npos) {
        size_t end = exe_pos + 4;
        if (end == s.size() || s[end] == ' ' || s[end] == '\t' || s[end] == '"' || s[end] == '\'') {
            std::string path_part = s.substr(0, end);
            auto slash = path_part.find_last_of("/\\");
            std::string base = (slash != std::string::npos) ? path_part.substr(slash + 1) : path_part;
            if (base.size() > 4) return base;
        }
        exe_pos = lower.find(".exe", exe_pos + 4);
    }
    return {};
}

bool is_env_set_nonfalse(const char* name) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    std::string l = allyfg::lower_str(v);
    return l != "0" && l != "false" && l != "no" && l != "off";
}

ProcessIdentity identify_process() {
    ProcessIdentity id;

    char buf[512] = {};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    std::string exe = (n > 0) ? std::string(buf, static_cast<size_t>(n)) : "unknown";
    auto slash = exe.rfind('/');
    if (slash != std::string::npos) exe = exe.substr(slash + 1);
    std::string wine_exe;

    // Only scan /proc/self/cmdline arguments and /proc/self/maps for a Windows .exe when
    // /proc/self/exe itself is a Wine/Proton host binary (or already ends in .exe).
    // Never extract trailing child-command .exe arguments from native wrappers like
    // `gamescope -w 1280 -h 720 -- /path/to/Game.exe`!
    const std::string lower_exe = allyfg::lower_str(exe);
    const bool is_wine_host = (lower_exe.find("wine") != std::string::npos
                            || lower_exe.find("proton") != std::string::npos
                            || (lower_exe.size() > 4 && lower_exe.substr(lower_exe.size() - 4) == ".exe"));
    if (is_wine_host) {
        std::ifstream cf("/proc/self/cmdline", std::ios::binary);
        if (cf.is_open()) {
            std::string arg;
            while (std::getline(cf, arg, '\0')) {
                std::string cand = extract_exe_from_token(arg);
                if (!cand.empty()) {
                    wine_exe = cand;
                    break;
                }
            }
        }
        if (wine_exe.empty()) {
            // Record the FIRST mapped .exe even if it is a blocked helper, so blocked Wine helpers
            // remain identified as blocked instead of falling back to wine64-preloader.
            std::ifstream mf("/proc/self/maps");
            std::string line;
            while (mf.is_open() && std::getline(mf, line)) {
                if (line.size() > 4 && allyfg::lower_str(line.substr(line.size() - 4)) == ".exe") {
                    auto pos = line.find_last_of("/\\");
                    if (pos != std::string::npos) {
                        wine_exe = line.substr(pos + 1);
                        break;
                    }
                }
            }
        }
    }

    id.display_name = !wine_exe.empty() ? wine_exe : exe;
    const std::string lower_name = allyfg::lower_str(id.display_name);

    // Collect match keys: SteamAppId, SteamGameId, shortcut 32-bit appid, and exe name
    std::string steam_app_id;
    if (const char* s = std::getenv("SteamAppId"); s && s[0] != '\0' && std::string(s) != "0") {
        steam_app_id = s;
        id.match_keys.push_back(steam_app_id);
    } else if (const char* s2 = std::getenv("STEAM_COMPAT_APP_ID"); s2 && s2[0] != '\0' && std::string(s2) != "0") {
        steam_app_id = s2;
        id.match_keys.push_back(steam_app_id);
    }
    std::string steam_game_id;
    if (const char* sg = std::getenv("SteamGameId"); sg && sg[0] != '\0' && std::string(sg) != "0") {
        steam_game_id = sg;
        id.match_keys.push_back(steam_game_id);
        // Non-Steam shortcuts encode Decky's 32-bit appid in upper 32 bits of SteamGameId
        uint64_t gid = std::strtoull(sg, nullptr, 10);
        if (gid > 0xFFFFFFFFULL) {
            uint32_t shortcut_id = static_cast<uint32_t>(gid >> 32);
            if (shortcut_id != 0) id.match_keys.push_back(std::to_string(shortcut_id));
        }
    }
    id.match_keys.push_back(id.display_name);

    // Hard opt-outs: explicit disable or active LSFG-VK env (including ENABLE_LSFG=1 / LSFG_DLL_PATH)
    if (is_env_set_nonfalse("DISABLE_ALLY_FG")) {
        id.should_hook = false;
        return id;
    }
    if (is_env_set_nonfalse("ENABLE_LSFG") || is_env_set_nonfalse("LSFG_DLL_PATH")
        || is_env_set_nonfalse("LSFGVK_ENV") || is_env_set_nonfalse("LSFGVK_PROFILE")
        || is_env_set_nonfalse("LSFG_PROCESS")) {
        id.should_hook = false;
        return id;
    }

    // Skip system compositors, Steam UI, Wine helper processes, crash handlers, and media apps
    // BEFORE ALLY_FG=1 / SteamAppId checks. Match only by explicit executable name (never inherited SteamAppId).
    if (is_blocked_helper_exe(lower_name)) {
        if (const char* frc = std::getenv("ALLY_FG_FORCE"); frc && std::string(frc) == "1") {
            id.should_hook = true;
            return id;
        }
        id.should_hook = allyfg::has_explicit_app_profile({id.display_name});
        return id;
    }

    // Explicit ALLY_FG=1 or ALLY_SR=1 hooks non-blocked apps (desktop tests like vkcube or standalone emulators)
    if (const char* en = std::getenv("ALLY_FG"); en && std::string(en) == "1") {
        id.should_hook = true;
        return id;
    }
    if (const char* en = std::getenv("ALLY_SR"); en && std::string(en) == "1") {
        id.should_hook = true;
        return id;
    }

    // Auto-arm for any Steam game or Steam shortcut (zero overhead while disabled; allows live Decky toggle!)
    if (!steam_app_id.empty() || !steam_game_id.empty()) {
        id.should_hook = true;
        return id;
    }

    // Non-Steam standalone apps only hook if explicitly listed in config.ini
    id.should_hook = allyfg::has_explicit_app_profile(id.match_keys);
    return id;
}

bool is_srgb_format(VkFormat fmt) {
    return fmt == VK_FORMAT_B8G8R8A8_SRGB
        || fmt == VK_FORMAT_R8G8B8A8_SRGB
        || fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

VkFormat srgb_to_unorm_format(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_B8G8R8A8_SRGB:        return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_R8G8B8A8_SRGB:        return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        default:                             return VK_FORMAT_UNDEFINED;
    }
}

bool is_wide_or_hdr_format(VkFormat fmt) {
    return fmt == VK_FORMAT_R16G16B16A16_SFLOAT
        || fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32
        || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32
        || fmt == VK_FORMAT_R16G16B16A16_UNORM;
}

// =========================================================================
// IPC Client to host ally-fg-npud (Unix socket + memfd SCM_RIGHTS)
// =========================================================================
class NpuIpcClient {
public:
    explicit NpuIpcClient(std::string app_name) : app_name_(std::move(app_name)) {}
    ~NpuIpcClient() { disconnect(); }

    bool ensure_connected() {
        if (sock_fd_ >= 0 && shm_) return true;
        auto now = Clock::now();
        if (has_tried_ && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_try_).count() < 5000) {
            return false;
        }
        has_tried_ = true;
        last_try_ = now;

        std::string spath = allyfg::default_socket_path();
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (spath.size() >= sizeof(addr.sun_path)) {
            if (!logged_conn_err_) {
                logged_conn_err_ = true;
                std::fprintf(stderr, "[ally-fg-vk] Socket path too long (%zu >= %zu)\n",
                             spath.size(), sizeof(addr.sun_path));
            }
            return false;
        }
        std::memcpy(addr.sun_path, spath.c_str(), spath.size() + 1);

        // Allocate, seal, mmap, and initialize header BEFORE connect() so we never stall the
        // daemon's 300ms handshake timeout while faulting/creating the memfd. Linux memfd pages
        // are already zero-filled by the kernel (no 34.4 MB memset needed).
        int mfd = memfd_create("ally-fg-shm", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (mfd < 0) return false;
        if (ftruncate(mfd, static_cast<off_t>(sizeof(allyfg::ShmRegion))) != 0) {
            close(mfd);
            return false;
        }
        (void)fcntl(mfd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL);
        void* ptr = mmap(nullptr, sizeof(allyfg::ShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
        if (ptr == MAP_FAILED) {
            close(mfd);
            return false;
        }
        auto* reg = static_cast<allyfg::ShmRegion*>(ptr);
        reg->magic = allyfg::IPC_MAGIC;
        reg->version = allyfg::IPC_VERSION;
        reg->num_slots = allyfg::SHM_SLOTS;
        reg->client_pid = static_cast<uint32_t>(getpid());
        reg->has_sr_model = 0;
        reg->loaded_models = 0;
        std::memset(reg->app_name, 0, sizeof(reg->app_name));
        std::strncpy(reg->app_name, app_name_.c_str(), sizeof(reg->app_name) - 1);

        int sfd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (sfd < 0) {
            munmap(ptr, sizeof(allyfg::ShmRegion));
            close(mfd);
            return false;
        }
        if (connect(sfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            bool connected = false;
            if (errno == EINPROGRESS) {
                auto deadline = Clock::now() + std::chrono::milliseconds(150);
                for (;;) {
                    auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
                    if (rem <= 0) break;
                    struct pollfd pfd{sfd, POLLOUT, 0};
                    int pr = poll(&pfd, 1, static_cast<int>(rem));
                    if (pr < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (pr > 0 && (pfd.revents & POLLOUT) && !(pfd.revents & (POLLERR | POLLHUP))) {
                        int so_err = 0;
                        socklen_t slen = sizeof(so_err);
                        if (getsockopt(sfd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                            connected = true;
                        }
                    }
                    break;
                }
            }
            if (!connected) {
                if (!logged_conn_err_) {
                    logged_conn_err_ = true;
                    std::fprintf(stderr, "[ally-fg-vk] Cannot connect to %s (daemon offline/busy)\n", spath.c_str());
                }
                close(sfd);
                munmap(ptr, sizeof(allyfg::ShmRegion));
                close(mfd);
                return false;
            }
        }
        // Switch back to blocking mode with short timeouts handled via poll()
        int fl = fcntl(sfd, F_GETFL, 0);
        if (fl >= 0) fcntl(sfd, F_SETFL, fl & ~O_NONBLOCK);
        logged_conn_err_ = false;

        // Send 'H' + memfd via SCM_RIGHTS (retry on EINTR from Wine/Proton signals)
        char hello = 'H';
        struct iovec iov{};
        iov.iov_base = &hello;
        iov.iov_len = 1;
        alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
        struct msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        struct cmsghdr* c = CMSG_FIRSTHDR(&msg);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(c), &mfd, sizeof(int));

        ssize_t sr = 0;
        do {
            sr = sendmsg(sfd, &msg, MSG_NOSIGNAL);
        } while (sr < 0 && errno == EINTR);
        if (sr <= 0) {
            close(sfd);
            munmap(ptr, sizeof(allyfg::ShmRegion));
            close(mfd);
            return false;
        }

        char ack = 0;
        if (!recv_exact_timeout(sfd, &ack, 1, 500) || ack != 'K') {
            if (ack == 'V' && !logged_ver_err_) {
                logged_ver_err_ = true;
                std::fprintf(stderr,
                    "[ally-fg-vk] IPC v%u version/layout mismatch with ally-fg-npud (daemon needs restart after plugin upgrade)\n",
                    allyfg::IPC_VERSION);
            }
            close(sfd);
            munmap(ptr, sizeof(allyfg::ShmRegion));
            close(mfd);
            return false;
        }
        logged_ver_err_ = false;

        sock_fd_ = sfd;
        shm_fd_ = mfd;
        shm_ = reg;
        in_flight_ = false;
        sr_in_flight_ = false;
        in_flight_op_ = 0;
        in_flight_is_2x_ = false;
        in_flight_is_1440p_ = false;
        got_first_vfi_ = false;
        got_first_sr_ = false;
        got_first_omni_ = false;
        got_first_omni_2x_ = false;
        got_first_omni_1440p_ = false;
        connect_epoch_++;
        std::fprintf(stderr, "[ally-fg-vk] Connected to ally-fg-npud (%s) for '%s' (tsr=%s, omni=%s, omni2x=%s, omni1440p=%s)\n",
                     spath.c_str(), app_name_.c_str(),
                     (reg->has_sr_model & allyfg::CAP_SR_TSR) ? "yes" : "no",
                     (reg->has_sr_model & allyfg::CAP_SR_OMNI) ? "yes" : "no",
                     (reg->has_sr_model & allyfg::CAP_SR_OMNI_2X) ? "yes" : "no",
                     (reg->has_sr_model & allyfg::CAP_SR_OMNI_1440P) ? "yes" : "no");
        return true;
    }

    void disconnect() {
        in_flight_ = false;
        sr_in_flight_ = false;
        in_flight_op_ = 0;
        in_flight_is_2x_ = false;
        in_flight_is_1440p_ = false;
        got_first_vfi_ = false;
        got_first_sr_ = false;
        got_first_omni_ = false;
        got_first_omni_2x_ = false;
        got_first_omni_1440p_ = false;
        auto* old_shm = shm_;
        shm_ = nullptr;
        const int old_shm_fd = shm_fd_;
        shm_fd_ = -1;
        const int old_sock_fd = sock_fd_;
        sock_fd_ = -1;
        if (old_shm && old_shm != MAP_FAILED) munmap(old_shm, sizeof(allyfg::ShmRegion));
        if (old_shm_fd >= 0) close(old_shm_fd);
        if (old_sock_fd >= 0) close(old_sock_fd);
    }

    allyfg::ShmRegion* shm() { return shm_; }
    bool is_connected() const { return sock_fd_ >= 0 && shm_ != nullptr; }
    uint64_t connect_epoch() const { return connect_epoch_; }
    bool has_tsr_model() const { return shm_ && (shm_->has_sr_model & allyfg::CAP_SR_TSR) != 0; }
    bool has_omni_model() const { return shm_ && (shm_->has_sr_model & allyfg::CAP_SR_OMNI) != 0; }
    bool has_omni_2x_model() const { return shm_ && (shm_->has_sr_model & allyfg::CAP_SR_OMNI_2X) != 0; }
    bool has_omni_1440p_model() const { return shm_ && (shm_->has_sr_model & allyfg::CAP_SR_OMNI_1440P) != 0; }
    bool has_sr_or_omni_model() const { return has_tsr_model() || has_omni_model(); }
    bool has_in_flight() const { return in_flight_; }
    uint32_t in_flight_slot() const { return in_flight_slot_; }
    bool has_sr_in_flight() const { return sr_in_flight_; }
    uint32_t sr_in_flight_slot() const { return sr_in_flight_slot_; }

    bool send_req(const allyfg::IpcReq& req, bool is_2x = false, bool is_1440p = false) {
        if (sock_fd_ < 0) return false;
        const auto* p = reinterpret_cast<const uint8_t*>(&req);
        size_t sent = 0;
        while (sent < sizeof(req)) {
            ssize_t r = send(sock_fd_, p + sent, sizeof(req) - sent, MSG_NOSIGNAL);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                disconnect();
                return false;
            }
            sent += static_cast<size_t>(r);
        }
        if (req.op == allyfg::OP_PROCESS) {
            in_flight_ = true;
            in_flight_slot_ = req.slot;
            in_flight_op_ = req.op;
            in_flight_is_2x_ = false;
            in_flight_is_1440p_ = false;
        } else if (req.op == allyfg::OP_SR_PROCESS) {
            sr_in_flight_ = true;
            sr_in_flight_slot_ = req.slot;
            in_flight_op_ = req.op;
            in_flight_is_2x_ = is_2x;
            in_flight_is_1440p_ = is_1440p;
        } else if (req.op == allyfg::OP_SR_FG_PROCESS) {
            in_flight_ = true;
            in_flight_slot_ = req.slot;
            in_flight_op_ = req.op;
            in_flight_is_2x_ = is_2x;
            in_flight_is_1440p_ = is_1440p;
        }
        return true;
    }

    bool wait_resp(allyfg::IpcResp& resp, int timeout_ms = 350) {
        if (sock_fd_ < 0) return false;
        const uint32_t op = in_flight_op_;
        const bool req_is_2x = in_flight_is_2x_;
        const bool req_is_1440p = in_flight_is_1440p_;
        auto needs_load_budget = [&](uint32_t lm) -> bool {
            if (op == allyfg::OP_PROCESS) {
                return !got_first_vfi_ || ((lm & allyfg::LOADED_VFI) == 0);
            } else if (op == allyfg::OP_SR_PROCESS) {
                if (req_is_1440p) {
                    return !got_first_omni_1440p_ || ((lm & allyfg::LOADED_OMNI_1440P) == 0);
                }
                if (req_is_2x) {
                    return !got_first_omni_2x_ || ((lm & allyfg::LOADED_OMNI_2X) == 0);
                }
                return !got_first_sr_ || (has_omni_model() ? ((lm & allyfg::LOADED_OMNI) == 0)
                                                           : ((lm & allyfg::LOADED_TSR) == 0));
            } else if (op == allyfg::OP_SR_FG_PROCESS) {
                if (req_is_1440p && has_omni_1440p_model()) {
                    return !got_first_omni_1440p_ || ((lm & allyfg::LOADED_OMNI_1440P) == 0);
                }
                if (req_is_2x && has_omni_2x_model()) {
                    return !got_first_omni_2x_ || ((lm & allyfg::LOADED_OMNI_2X) == 0);
                }
                const bool omni_expected = !req_is_1440p && !req_is_2x && has_omni_model();
                bool loaded = false;
                if (omni_expected) {
                    loaded = ((lm & allyfg::LOADED_OMNI) != 0);
                } else if ((lm & allyfg::LOADED_NO_CONCURRENT_SR_VFI) != 0 || !has_tsr_model()) {
                    loaded = ((lm & allyfg::LOADED_VFI) != 0);
                } else {
                    loaded = ((lm & (allyfg::LOADED_VFI | allyfg::LOADED_TSR)) == (allyfg::LOADED_VFI | allyfg::LOADED_TSR));
                }
                return !got_first_omni_ || !loaded;
            }
            return false;
        };
        const uint32_t lm0 = shm_ ? __atomic_load_n(&shm_->loaded_models, __ATOMIC_ACQUIRE) : 0u;
        const int eff_ms = needs_load_budget(lm0) ? std::max(timeout_ms, 15000) : timeout_ms;
        size_t got = 0;
        RecvStatus rs = recv_exact_timeout(sock_fd_, &resp, sizeof(resp), eff_ms, got);
        if (rs == RecvStatus::Timeout && eff_ms < 15000 && shm_) {
            // Re-check loaded_models in case idle unload raced right as we sent the request
            const uint32_t lm1 = __atomic_load_n(&shm_->loaded_models, __ATOMIC_ACQUIRE);
            if (needs_load_budget(lm1)) {
                rs = recv_exact_timeout(sock_fd_, &resp, sizeof(resp), 15000 - eff_ms, got);
            }
        }
        if (rs != RecvStatus::Ok) {
            std::fprintf(stderr, "[ally-fg-vk] NPU daemon response timeout/error; disconnecting\n");
            disconnect();
            return false;
        }
        in_flight_ = false;
        sr_in_flight_ = false;
        in_flight_op_ = 0;
        in_flight_is_2x_ = false;
        in_flight_is_1440p_ = false;
        if (resp.status == 0) {
            if (op == allyfg::OP_PROCESS)            got_first_vfi_ = true;
            else if (req_is_1440p)                   got_first_omni_1440p_ = true;
            else if (req_is_2x)                      got_first_omni_2x_ = true;
            else if (op == allyfg::OP_SR_PROCESS)    got_first_sr_ = true;
            else if (op == allyfg::OP_SR_FG_PROCESS) got_first_omni_ = true;
        }
        return resp.status == 0;
    }

    bool send_reset(float real_fps, float out_fps, uint32_t mult, bool active) {
        if (sock_fd_ < 0) return false;
        if (in_flight_ || sr_in_flight_) {
            allyfg::IpcResp dummy{};
            (void)wait_resp(dummy, 350);
            if (sock_fd_ < 0) return false;
        }
        allyfg::IpcReq req{allyfg::OP_RESET, 0, real_fps, out_fps, mult, active ? 1u : 0u};
        if (!send_req(req)) return false;
        allyfg::IpcResp resp{};
        return wait_resp(resp, 350);
    }

    bool send_sr_reset(float real_fps, float out_fps, bool active) {
        if (sock_fd_ < 0) return false;
        if (in_flight_ || sr_in_flight_) {
            allyfg::IpcResp dummy{};
            (void)wait_resp(dummy, 350);
            if (sock_fd_ < 0) return false;
        }
        allyfg::IpcReq req{allyfg::OP_SR_RESET, 0, real_fps, out_fps, 1u, active ? 1u : 0u};
        if (!send_req(req)) return false;
        allyfg::IpcResp resp{};
        return wait_resp(resp, 350);
    }

    bool send_virtual_sr(uint32_t lr_w, uint32_t lr_h, uint32_t hr_w, uint32_t hr_h, uint32_t x11_disp_num) {
        if (sock_fd_ < 0) return false;
        if (in_flight_ || sr_in_flight_) {
            allyfg::IpcResp dummy{};
            (void)wait_resp(dummy, 350);
            if (sock_fd_ < 0) return false;
        }
        const uint32_t packed_lr = (lr_w & 0xFFFFu) | ((lr_h & 0xFFFFu) << 16);
        const uint32_t packed_hr = (hr_w & 0xFFFFu) | ((hr_h & 0xFFFFu) << 16);
        const uint32_t active = (x11_disp_num >= 1u && lr_w > 0u && lr_h > 0u && hr_w > lr_w && hr_h > lr_h)
                              ? (x11_disp_num + 1u) : 0u;
        allyfg::IpcReq req{allyfg::OP_SET_VIRTUAL_SR, packed_lr, 0.0f, 0.0f, packed_hr, active};
        if (!send_req(req)) return false;
        allyfg::IpcResp resp{};
        return wait_resp(resp, 350);
    }

private:
    enum class RecvStatus { Ok, Timeout, Error };

    static RecvStatus recv_exact_timeout(int fd, void* dst, size_t n, int timeout_ms, size_t& got) {
        auto* p = static_cast<uint8_t*>(dst);
        auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        while (got < n) {
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (rem <= 0) return RecvStatus::Timeout;
            struct pollfd pfd{fd, POLLIN, 0};
            int pr = poll(&pfd, 1, static_cast<int>(rem));
            if (pr < 0) {
                if (errno == EINTR) continue;
                return RecvStatus::Error;
            }
            if (pr == 0) return RecvStatus::Timeout;
            ssize_t r = recv(fd, p + got, n - got, 0);
            if (r == 0) return RecvStatus::Error;
            if (r < 0) {
                if (errno == EINTR) continue;
                return RecvStatus::Error;
            }
            got += static_cast<size_t>(r);
        }
        return RecvStatus::Ok;
    }

    static bool recv_exact_timeout(int fd, void* dst, size_t n, int timeout_ms) {
        size_t got = 0;
        return recv_exact_timeout(fd, dst, n, timeout_ms, got) == RecvStatus::Ok;
    }

    std::string app_name_;
    int sock_fd_ = -1;
    int shm_fd_ = -1;
    allyfg::ShmRegion* shm_ = nullptr;
    bool in_flight_ = false;
    uint32_t in_flight_slot_ = 0;
    bool sr_in_flight_ = false;
    uint32_t sr_in_flight_slot_ = 0;
    uint32_t in_flight_op_ = 0;
    bool in_flight_is_2x_ = false;
    bool in_flight_is_1440p_ = false;
    bool got_first_vfi_ = false;
    bool got_first_sr_ = false;
    bool got_first_omni_ = false;
    bool got_first_omni_2x_ = false;
    bool got_first_omni_1440p_ = false;
    uint64_t connect_epoch_ = 0;
    bool has_tried_ = false;
    bool logged_conn_err_ = false;
    bool logged_ver_err_ = false;
    Clock::time_point last_try_{};
};

// =========================================================================
// Gamescope XWayland Bypass Probe (zero DT_NEEDED via dlopen("libxcb.so.1"))
// =========================================================================
// Matches ValveSoftware/gamescope VkLayer_FROG_gamescope_wsi.cpp::canBypassXWayland().
// When Gamescope WSI cannot bypass XWayland ("flip: false"), it falls back to a plain
// X11 XCB swapchain on the app's LR window; presenting an oversized virtual SR swapchain
// (e.g. 1920x1080 into a 1280x720 X11 window) crops the top-left corner via X11 Present.
// Detecting non-bypass lets us keep native uncropped LR until bypass becomes available
// and automatically upgrade back to HR Virtual SR once bypass is active.

struct AllyVkXcbSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    void*           connection;
    uint32_t        window;
};

struct AllyVkXlibSurfaceCreateInfoKHR {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    void*           dpy;
    unsigned long   window;
};

typedef VkResult (VKAPI_PTR *PFN_ally_vkCreateXcbSurfaceKHR)(
    VkInstance, const AllyVkXcbSurfaceCreateInfoKHR*, const VkAllocationCallbacks*, VkSurfaceKHR*);
typedef VkResult (VKAPI_PTR *PFN_ally_vkCreateXlibSurfaceKHR)(
    VkInstance, const AllyVkXlibSurfaceCreateInfoKHR*, const VkAllocationCallbacks*, VkSurfaceKHR*);

bool is_gamescope_wsi_active() {
    const char* en = std::getenv("ENABLE_GAMESCOPE_WSI");
    if (!en || std::strcmp(en, "1") != 0) return false;
    const char* gs_wl = std::getenv("GAMESCOPE_WAYLAND_DISPLAY");
    return gs_wl && gs_wl[0] != '\0';
}

bool is_gamescope_hdr_colorspace(VkColorSpaceKHR cs) {
    return cs == VK_COLOR_SPACE_HDR10_ST2084_EXT
        || cs == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
}

class GamescopeXcbProbe {
public:
    static GamescopeXcbProbe& get() {
        static GamescopeXcbProbe* p = new GamescopeXcbProbe();
        return *p;
    }

    // Returns true if Gamescope WSI can bypass XWayland (flip: true) OR if probing is unavailable.
    // Returns false ONLY when live XCB inspection confirms Gamescope WSI will fall back to X11 (flip: false).
    bool can_bypass(uint32_t window, bool is_hdr_colorspace, const std::vector<uint32_t>& other_xids) {
        if (window == 0 || !is_gamescope_wsi_active()) return true;
        std::lock_guard<std::mutex> lk(mu_);
        if (!ensure_connected_locked()) return true;

        // Pipeline initial geometry, _WINE_ALLOW_FLIP, and window tree requests in a single X11 round-trip
        XcbCookie c_geom = fn_get_geom_(conn_, window);
        XcbCookie c_prop{};
        const bool query_prop = (!is_hdr_colorspace && atom_wine_allow_flip_ != 0);
        if (query_prop) {
            c_prop = fn_get_prop_(conn_, 0, window, atom_wine_allow_flip_, 6u /*XCB_ATOM_CARDINAL*/, 0, 1);
        }
        XcbCookie c_tree = fn_query_tree_(conn_, window);

        ReplyPtr<XcbGetGeometryReply> r_geom(fn_get_geom_reply_(conn_, c_geom, nullptr));
        ReplyPtr<XcbGetPropertyReply> r_prop(query_prop ? fn_get_prop_reply_(conn_, c_prop, nullptr) : nullptr);
        ReplyPtr<XcbQueryTreeReply>   r_tree(fn_query_tree_reply_(conn_, c_tree, nullptr));

        if (!r_geom || !r_tree) {
            return false;
        }
        GeomRect rect{r_geom->x, r_geom->y, r_geom->width, r_geom->height};
        uint32_t parent = r_tree->parent;
        uint32_t root   = r_tree->root;

        if (!is_hdr_colorspace) {
            bool has_allow_flip = false;
            uint32_t allow_flip = 1;
            if (r_prop && r_prop->type == 6u && fn_get_prop_val_len_(r_prop.ptr) >= 4) {
                std::memcpy(&allow_flip, fn_get_prop_val_(r_prop.ptr), sizeof(allow_flip));
                has_allow_flip = true;
            }
            if (has_allow_flip) {
                if (allow_flip == 0) return false;
            } else if (parent != 0 && parent != root) {
                XcbCookie c_pg = fn_get_geom_(conn_, parent);
                XcbCookie c_pa = fn_get_attrs_(conn_, parent);
                XcbCookie c_pw = fn_get_prop_(conn_, 0, parent, 67u /*XCB_ATOM_WM_CLASS*/, 0u /*XCB_ATOM_ANY*/, 0, 0);
                ReplyPtr<XcbGetGeometryReply> rp_g(fn_get_geom_reply_(conn_, c_pg, nullptr));
                ReplyPtr<XcbGetWinAttrsReply> rp_a(fn_get_attrs_reply_(conn_, c_pa, nullptr));
                ReplyPtr<XcbGetPropertyReply> rp_w(fn_get_prop_reply_(conn_, c_pw, nullptr));
                if (rp_g && rp_g->width == 1 && rp_g->height == 1
                    && rp_a && rp_a->override_redirect != 0
                    && (!rp_w || rp_w->type == 0u)) {
                    return false;
                }
            }
        }

        const char* fb_env = std::getenv("GAMESCOPE_WSI_FORCE_BYPASS");
        const bool force_bypass = (fb_env && fb_env[0] != '\0' && std::atoi(fb_env) != 0);

        uint32_t toplevel = window;
        if (root != window && parent != root && parent != 0) {
            if (!get_toplevel_locked(parent, toplevel)) {
                return false;
            }
        }
        GeomRect tl_rect = rect;
        if (toplevel != window) {
            if (!get_geometry_locked(toplevel, tl_rect)) {
                return false;
            }
        }

        if (force_bypass) return true;

        // Check for any viewable non-override-redirect child > 1x1 overlapping window [0..rect.w, 0..rect.h]
        if (r_tree->children_len > 0) {
            const uint32_t* ch = fn_query_tree_children_(r_tree.ptr);
            const size_t nch = ch ? static_cast<size_t>(r_tree->children_len) : 0u;
            if (nch > 0) {
                std::vector<XcbCookie> ca(nch), cg(nch);
                for (size_t i = 0; i < nch; ++i) {
                    ca[i] = fn_get_attrs_(conn_, ch[i]);
                    cg[i] = fn_get_geom_(conn_, ch[i]);
                }
                bool obscured = false;
                for (size_t i = 0; i < nch; ++i) {
                    ReplyPtr<XcbGetWinAttrsReply> ra(fn_get_attrs_reply_(conn_, ca[i], nullptr));
                    ReplyPtr<XcbGetGeometryReply> rg(fn_get_geom_reply_(conn_, cg[i], nullptr));
                    if (!obscured && ra && rg && ra->map_state == 2u /*XCB_MAP_STATE_VIEWABLE*/ && !ra->override_redirect) {
                        int32_t x0 = std::max<int32_t>(0, rg->x);
                        int32_t y0 = std::max<int32_t>(0, rg->y);
                        int32_t x1 = std::min<int32_t>(rect.w, static_cast<int32_t>(rg->x) + static_cast<int32_t>(rg->width));
                        int32_t y1 = std::min<int32_t>(rect.h, static_cast<int32_t>(rg->y) + static_cast<int32_t>(rg->height));
                        int32_t cw = std::max<int32_t>(0, x1 - x0);
                        int32_t ch_h = std::max<int32_t>(0, y1 - y0);
                        if (cw > 0 && ch_h > 0 && (cw > 1 || ch_h > 1)) {
                            obscured = true;
                        }
                    }
                }
                if (obscured) return false;
            }
        }

        // Check window matches toplevel within 2px (ignoring 1x1 Wine placeholder toplevels)
        if (toplevel != window && (tl_rect.w > 1u || tl_rect.h > 1u)) {
            if (std::abs(static_cast<int32_t>(rect.x)) > 1
                || std::abs(static_cast<int32_t>(rect.y)) > 1
                || std::abs(static_cast<int32_t>(tl_rect.w) - static_cast<int32_t>(rect.w)) > 2
                || std::abs(static_cast<int32_t>(tl_rect.h) - static_cast<int32_t>(rect.h)) > 2) {
                return false;
            }
        }

        // Check if another active Vulkan X11 surface in this process targets this same window or shares the same toplevel
        if (!is_hdr_colorspace) {
            for (uint32_t ox : other_xids) {
                if (ox == 0) continue;
                if (ox == window) return false;
                uint32_t cur = ox;
                for (int hop = 0; hop < 32 && cur != 0; ++hop) {
                    if (cur == toplevel) return false;
                    uint32_t par = 0, rt = 0;
                    if (!get_parent_locked(cur, par, rt) || par == 0 || par == rt) break;
                    cur = par;
                }
            }
        }

        return true;
    }

private:
    struct XcbCookie { unsigned int sequence; };
    struct XcbInternAtomReply {
        uint8_t response_type, pad0;
        uint16_t sequence;
        uint32_t length, atom;
    };
    struct XcbGetPropertyReply {
        uint8_t response_type, format;
        uint16_t sequence;
        uint32_t length, type, bytes_after, value_len;
        uint8_t pad0[12];
    };
    struct XcbQueryTreeReply {
        uint8_t response_type, pad0;
        uint16_t sequence;
        uint32_t length, root, parent;
        uint16_t children_len;
        uint8_t pad1[14];
    };
    struct XcbGetWinAttrsReply {
        uint8_t response_type, backing_store;
        uint16_t sequence;
        uint32_t length, visual;
        uint16_t _class;
        uint8_t bit_gravity, win_gravity;
        uint32_t backing_planes, backing_pixel;
        uint8_t save_under, map_is_installed, map_state, override_redirect;
        uint32_t colormap, all_event_masks, your_event_mask;
        uint16_t do_not_propagate_mask;
        uint8_t pad0[2];
    };
    struct XcbGetGeometryReply {
        uint8_t response_type, depth;
        uint16_t sequence;
        uint32_t length, root;
        int16_t x, y;
        uint16_t width, height, border_width;
        uint8_t pad0[2];
    };
    struct GeomRect { int16_t x = 0, y = 0; uint16_t w = 0, h = 0; };

    template <typename T>
    struct ReplyPtr {
        T* ptr = nullptr;
        explicit ReplyPtr(T* p) : ptr(p) {}
        ~ReplyPtr() { std::free(ptr); }
        ReplyPtr(const ReplyPtr&) = delete;
        ReplyPtr& operator=(const ReplyPtr&) = delete;
        explicit operator bool() const { return ptr != nullptr; }
        T* operator->() const { return ptr; }
    };

    bool ensure_connected_locked() {
        if (!tried_dlopen_) {
            tried_dlopen_ = true;
            dl_ = dlopen("libxcb.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (dl_) {
                fn_connect_ = reinterpret_cast<void*(*)(const char*, int*)>(dlsym(dl_, "xcb_connect"));
                fn_disconnect_ = reinterpret_cast<void(*)(void*)>(dlsym(dl_, "xcb_disconnect"));
                fn_has_error_ = reinterpret_cast<int(*)(void*)>(dlsym(dl_, "xcb_connection_has_error"));
                fn_intern_atom_ = reinterpret_cast<XcbCookie(*)(void*, uint8_t, uint16_t, const char*)>(dlsym(dl_, "xcb_intern_atom"));
                fn_intern_atom_reply_ = reinterpret_cast<XcbInternAtomReply*(*)(void*, XcbCookie, void**)>(dlsym(dl_, "xcb_intern_atom_reply"));
                fn_get_prop_ = reinterpret_cast<XcbCookie(*)(void*, uint8_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>(dlsym(dl_, "xcb_get_property"));
                fn_get_prop_reply_ = reinterpret_cast<XcbGetPropertyReply*(*)(void*, XcbCookie, void**)>(dlsym(dl_, "xcb_get_property_reply"));
                fn_get_prop_val_ = reinterpret_cast<void*(*)(const XcbGetPropertyReply*)>(dlsym(dl_, "xcb_get_property_value"));
                fn_get_prop_val_len_ = reinterpret_cast<int(*)(const XcbGetPropertyReply*)>(dlsym(dl_, "xcb_get_property_value_length"));
                fn_query_tree_ = reinterpret_cast<XcbCookie(*)(void*, uint32_t)>(dlsym(dl_, "xcb_query_tree"));
                fn_query_tree_reply_ = reinterpret_cast<XcbQueryTreeReply*(*)(void*, XcbCookie, void**)>(dlsym(dl_, "xcb_query_tree_reply"));
                fn_query_tree_children_ = reinterpret_cast<uint32_t*(*)(const XcbQueryTreeReply*)>(dlsym(dl_, "xcb_query_tree_children"));
                fn_get_attrs_ = reinterpret_cast<XcbCookie(*)(void*, uint32_t)>(dlsym(dl_, "xcb_get_window_attributes"));
                fn_get_attrs_reply_ = reinterpret_cast<XcbGetWinAttrsReply*(*)(void*, XcbCookie, void**)>(dlsym(dl_, "xcb_get_window_attributes_reply"));
                fn_get_geom_ = reinterpret_cast<XcbCookie(*)(void*, uint32_t)>(dlsym(dl_, "xcb_get_geometry"));
                fn_get_geom_reply_ = reinterpret_cast<XcbGetGeometryReply*(*)(void*, XcbCookie, void**)>(dlsym(dl_, "xcb_get_geometry_reply"));
                syms_ok_ = fn_connect_ && fn_disconnect_ && fn_has_error_
                        && fn_intern_atom_ && fn_intern_atom_reply_
                        && fn_get_prop_ && fn_get_prop_reply_ && fn_get_prop_val_ && fn_get_prop_val_len_
                        && fn_query_tree_ && fn_query_tree_reply_ && fn_query_tree_children_
                        && fn_get_attrs_ && fn_get_attrs_reply_
                        && fn_get_geom_ && fn_get_geom_reply_;
            }
        }
        if (!syms_ok_) return false;
        if (conn_ && fn_has_error_(conn_) != 0) {
            fn_disconnect_(conn_);
            conn_ = nullptr;
            atom_wine_allow_flip_ = 0;
        }
        if (!conn_) {
            auto now = Clock::now();
            if (has_conn_fail_ && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_conn_fail_).count() < 2000) {
                return false;
            }
            void* c = fn_connect_(nullptr, nullptr);
            if (!c || fn_has_error_(c) != 0) {
                if (c) fn_disconnect_(c);
                has_conn_fail_ = true;
                last_conn_fail_ = now;
                return false;
            }
            conn_ = c;
            has_conn_fail_ = false;
            atom_wine_allow_flip_ = intern_atom_locked("_WINE_ALLOW_FLIP");
        }
        return conn_ != nullptr;
    }

    uint32_t intern_atom_locked(const char* name) {
        const uint16_t len = static_cast<uint16_t>(std::strlen(name));
        ReplyPtr<XcbInternAtomReply> r(fn_intern_atom_reply_(conn_, fn_intern_atom_(conn_, 0, len, name), nullptr));
        return r ? r->atom : 0u;
    }

    bool get_geometry_locked(uint32_t win, GeomRect& out) {
        ReplyPtr<XcbGetGeometryReply> r(fn_get_geom_reply_(conn_, fn_get_geom_(conn_, win), nullptr));
        if (!r) return false;
        out = {r->x, r->y, r->width, r->height};
        return true;
    }

    bool get_win_attrs_locked(uint32_t win, uint8_t& map_state, uint8_t& override_redirect) {
        ReplyPtr<XcbGetWinAttrsReply> r(fn_get_attrs_reply_(conn_, fn_get_attrs_(conn_, win), nullptr));
        if (!r) return false;
        map_state = r->map_state;
        override_redirect = r->override_redirect;
        return true;
    }

    bool get_cardinal_prop_locked(uint32_t win, uint32_t atom, uint32_t& out) {
        if (atom == 0) return false;
        ReplyPtr<XcbGetPropertyReply> r(fn_get_prop_reply_(conn_, fn_get_prop_(conn_, 0, win, atom, 6u /*XCB_ATOM_CARDINAL*/, 0, 1), nullptr));
        if (!r || r->type != 6u || fn_get_prop_val_len_(r.ptr) < 4) return false;
        std::memcpy(&out, fn_get_prop_val_(r.ptr), sizeof(out));
        return true;
    }

    bool has_property_locked(uint32_t win, uint32_t atom) {
        ReplyPtr<XcbGetPropertyReply> r(fn_get_prop_reply_(conn_, fn_get_prop_(conn_, 0, win, atom, 0u /*XCB_ATOM_ANY*/, 0, 0), nullptr));
        return r && r->type != 0u;
    }

    bool get_parent_locked(uint32_t win, uint32_t& parent, uint32_t& root) {
        ReplyPtr<XcbQueryTreeReply> r(fn_query_tree_reply_(conn_, fn_query_tree_(conn_, win), nullptr));
        if (!r) return false;
        parent = r->parent;
        root = r->root;
        return true;
    }

    bool get_children_locked(uint32_t win, std::vector<uint32_t>& out) {
        ReplyPtr<XcbQueryTreeReply> r(fn_query_tree_reply_(conn_, fn_query_tree_(conn_, win), nullptr));
        if (!r) return false;
        out.clear();
        if (r->children_len > 0) {
            const uint32_t* ch = fn_query_tree_children_(r.ptr);
            if (ch) out.assign(ch, ch + r->children_len);
        }
        return true;
    }

    bool get_toplevel_locked(uint32_t win, uint32_t& out) {
        uint32_t cur = win;
        for (int hop = 0; hop < 32; ++hop) {
            ReplyPtr<XcbQueryTreeReply> r(fn_query_tree_reply_(conn_, fn_query_tree_(conn_, cur), nullptr));
            if (!r) return false;
            if (r->root == cur || r->parent == r->root || r->parent == 0) {
                out = cur;
                return true;
            }
            cur = r->parent;
        }
        return false;
    }

    std::mutex mu_;
    bool tried_dlopen_ = false;
    bool syms_ok_ = false;
    void* dl_ = nullptr;
    void* conn_ = nullptr;
    uint32_t atom_wine_allow_flip_ = 0;
    bool has_conn_fail_ = false;
    Clock::time_point last_conn_fail_{};

    void* (*fn_connect_)(const char*, int*) = nullptr;
    void  (*fn_disconnect_)(void*) = nullptr;
    int   (*fn_has_error_)(void*) = nullptr;
    XcbCookie (*fn_intern_atom_)(void*, uint8_t, uint16_t, const char*) = nullptr;
    XcbInternAtomReply* (*fn_intern_atom_reply_)(void*, XcbCookie, void**) = nullptr;
    XcbCookie (*fn_get_prop_)(void*, uint8_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) = nullptr;
    XcbGetPropertyReply* (*fn_get_prop_reply_)(void*, XcbCookie, void**) = nullptr;
    void* (*fn_get_prop_val_)(const XcbGetPropertyReply*) = nullptr;
    int   (*fn_get_prop_val_len_)(const XcbGetPropertyReply*) = nullptr;
    XcbCookie (*fn_query_tree_)(void*, uint32_t) = nullptr;
    XcbQueryTreeReply* (*fn_query_tree_reply_)(void*, XcbCookie, void**) = nullptr;
    uint32_t* (*fn_query_tree_children_)(const XcbQueryTreeReply*) = nullptr;
    XcbCookie (*fn_get_attrs_)(void*, uint32_t) = nullptr;
    XcbGetWinAttrsReply* (*fn_get_attrs_reply_)(void*, XcbCookie, void**) = nullptr;
    XcbCookie (*fn_get_geom_)(void*, uint32_t) = nullptr;
    XcbGetGeometryReply* (*fn_get_geom_reply_)(void*, XcbCookie, void**) = nullptr;
};

// =========================================================================
// Vulkan Dispatch Tables
// =========================================================================
struct InstanceData {
    VkInstance instance = VK_NULL_HANDLE;
    bool active = false;
    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR GetPhysicalDeviceSurfaceCapabilitiesKHR = nullptr;
    PFN_vkDestroySurfaceKHR DestroySurfaceKHR = nullptr;
    PFN_ally_vkCreateXcbSurfaceKHR CreateXcbSurfaceKHR = nullptr;
    PFN_ally_vkCreateXlibSurfaceKHR CreateXlibSurfaceKHR = nullptr;

    std::mutex x11_mu;
    std::unordered_map<VkSurfaceKHR, uint32_t> x11_surfaces;

    void record_x11_surface(VkSurfaceKHR surf, uint32_t xid) {
        if (surf == VK_NULL_HANDLE || xid == 0) return;
        std::lock_guard<std::mutex> lk(x11_mu);
        x11_surfaces[surf] = xid;
    }

    void erase_x11_surface(VkSurfaceKHR surf) {
        if (surf == VK_NULL_HANDLE) return;
        std::lock_guard<std::mutex> lk(x11_mu);
        x11_surfaces.erase(surf);
    }

    uint32_t get_x11_window(VkSurfaceKHR surf, std::vector<uint32_t>* out_others = nullptr) {
        if (surf == VK_NULL_HANDLE) return 0;
        std::lock_guard<std::mutex> lk(x11_mu);
        auto it = x11_surfaces.find(surf);
        if (it == x11_surfaces.end()) return 0;
        const uint32_t win = it->second;
        if (out_others) {
            out_others->clear();
            for (const auto& kv : x11_surfaces) {
                if (kv.first != surf && kv.second != 0) {
                    out_others->push_back(kv.second);
                }
            }
        }
        return win;
    }
};

struct DeviceData {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physdev = VK_NULL_HANDLE;
    bool active = false;
    std::shared_ptr<InstanceData> inst;
    PFN_vkGetDeviceProcAddr nextGDPA = nullptr;
    PFN_vkSetDeviceLoaderData setLoaderData = nullptr;

    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2 GetDeviceQueue2 = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueSubmit2 QueueSubmit2 = nullptr;
    PFN_vkQueueSubmit2KHR QueueSubmit2KHR = nullptr;
    PFN_vkQueueBindSparse QueueBindSparse = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR = nullptr;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR = nullptr;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR = nullptr;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR = nullptr;
    PFN_vkAcquireNextImage2KHR AcquireNextImage2KHR = nullptr;

    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkCreateSampler CreateSampler = nullptr;
    PFN_vkDestroySampler DestroySampler = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdBlitImage CmdBlitImage = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkGetFenceStatus GetFenceStatus = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkResetFences ResetFences = nullptr;

    VkPhysicalDeviceMemoryProperties memProps{};
    std::vector<VkQueueFlags> queue_family_flags;

    // Per-queue external synchronization mutexes (Vulkan spec requires external sync for
    // vkQueuePresentKHR / vkQueueSubmit / vkQueueSubmit2 / vkQueueBindSparse / vkQueueWaitIdle
    // when the paced presenter thread submits presents asynchronously on the same VkQueue).
    std::mutex queue_mu_map_mu;
    std::unordered_map<VkQueue, std::shared_ptr<std::mutex>> queue_mus;

    std::shared_ptr<std::mutex> get_queue_mutex(VkQueue q) {
        std::lock_guard<std::mutex> lk(queue_mu_map_mu);
        auto& m = queue_mus[q];
        if (!m) m = std::make_shared<std::mutex>();
        return m;
    }

    VkResult locked_queue_submit(VkQueue q, uint32_t count, const VkSubmitInfo* subs, VkFence fence) {
        if (!QueueSubmit) return VK_ERROR_INITIALIZATION_FAILED;
        auto qm = get_queue_mutex(q);
        std::lock_guard<std::mutex> lk(*qm);
        return QueueSubmit(q, count, subs, fence);
    }

    VkResult locked_queue_present(VkQueue q, const VkPresentInfoKHR* pi) {
        if (!QueuePresentKHR) return VK_ERROR_INITIALIZATION_FAILED;
        auto qm = get_queue_mutex(q);
        std::lock_guard<std::mutex> lk(*qm);
        return QueuePresentKHR(q, pi);
    }

    VkResult locked_queue_wait_idle(VkQueue q) {
        if (!QueueWaitIdle) return VK_SUCCESS;
        auto qm = get_queue_mutex(q);
        std::lock_guard<std::mutex> lk(*qm);
        return QueueWaitIdle(q);
    }

    std::mutex sr_disabled_mu;
    std::unordered_set<VkSurfaceKHR> sr_disabled_surfaces;
    struct NonBypassTracker {
        uint32_t subopt_count = 0;
        uint32_t cooldown_strikes = 0;
        Clock::time_point last_subopt{};
        Clock::time_point cooldown_until{};
    };
    std::unordered_map<VkSurfaceKHR, NonBypassTracker> sr_nonbypass_track;

    void mark_sr_disabled(VkSurfaceKHR surf) {
        if (surf == VK_NULL_HANDLE) return;
        std::lock_guard<std::mutex> lk(sr_disabled_mu);
        sr_disabled_surfaces.insert(surf);
    }

    bool is_sr_disabled(VkSurfaceKHR surf) {
        if (surf == VK_NULL_HANDLE) return false;
        std::lock_guard<std::mutex> lk(sr_disabled_mu);
        return sr_disabled_surfaces.count(surf) != 0;
    }

    void clear_sr_disabled(VkSurfaceKHR surf) {
        if (surf == VK_NULL_HANDLE) return;
        std::lock_guard<std::mutex> lk(sr_disabled_mu);
        sr_disabled_surfaces.erase(surf);
        sr_nonbypass_track.erase(surf);
    }

    // Track AcquireNextImage VK_SUBOPTIMAL_KHR bursts on Gamescope X11 virtual SR swapchains.
    // On a brief race (1-2 retries), allows immediate recreate back to flip:true; if persistent
    // (>=3 within 2s), sets an exponentially backed-off cooldown (2s, 4s, 8s, 16s, 32s, 60s)
    // so CreateSwapchainKHR stays cleanly at uncropped LR instead of thrashing every 2s.
    void note_sr_nonbypass_suboptimal(VkSurfaceKHR surf) {
        if (surf == VK_NULL_HANDLE) return;
        auto now = Clock::now();
        std::lock_guard<std::mutex> lk(sr_disabled_mu);
        auto& tr = sr_nonbypass_track[surf];
        // Reset backoff tier only after >30s of healthy operation AFTER the previous cooldown ended
        // (measuring against last_subopt alone would reset right after a 32s/60s cooldown!)
        const auto quiet_since = (tr.cooldown_until > tr.last_subopt) ? tr.cooldown_until : tr.last_subopt;
        if (quiet_since.time_since_epoch().count() != 0
            && now > quiet_since
            && std::chrono::duration_cast<std::chrono::seconds>(now - quiet_since).count() > 30) {
            tr.cooldown_strikes = 0;
        }
        if (tr.subopt_count > 0 && std::chrono::duration_cast<std::chrono::milliseconds>(now - tr.last_subopt).count() > 2000) {
            tr.subopt_count = 0;
        }
        tr.subopt_count++;
        tr.last_subopt = now;
        if (tr.subopt_count >= 3u) {
            const uint32_t shift = std::min<uint32_t>(tr.cooldown_strikes, 4u);
            const int64_t ms = (tr.cooldown_strikes >= 5u) ? 60000LL : (2000LL << shift);
            tr.cooldown_until = now + std::chrono::milliseconds(ms);
            if (tr.cooldown_strikes < 10u) tr.cooldown_strikes++;
            tr.subopt_count = 0;
        }
    }

    bool is_sr_nonbypass_cooldown(VkSurfaceKHR surf) {
        if (surf == VK_NULL_HANDLE) return false;
        auto now = Clock::now();
        std::lock_guard<std::mutex> lk(sr_disabled_mu);
        auto it = sr_nonbypass_track.find(surf);
        return it != sr_nonbypass_track.end() && now < it->second.cooldown_until;
    }

    // Semaphore ring for multi-swapchain virtual_sr present wait fanout (destroyed in DestroyDevice)
    std::mutex fanout_mu;
    static constexpr size_t FANOUT_SEM_RING = 32;
    std::array<VkSemaphore, FANOUT_SEM_RING> fanout_sems{};
    std::vector<VkSemaphore> retired_fanout_sems;
    size_t fanout_cursor = 0;

    bool alloc_fanout_sems(uint32_t count, std::vector<VkSemaphore>& out, std::vector<size_t>& out_slots) {
        if (count == 0 || count > FANOUT_SEM_RING || !CreateSemaphore) return false;
        std::lock_guard<std::mutex> lk(fanout_mu);
        out.resize(count);
        out_slots.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            const size_t slot = fanout_cursor;
            VkSemaphore& s = fanout_sems[slot];
            if (s == VK_NULL_HANDLE) {
                VkSemaphoreCreateInfo sci{};
                sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
                if (CreateSemaphore(device, &sci, nullptr, &s) != VK_SUCCESS) {
                    out.clear();
                    out_slots.clear();
                    return false;
                }
            }
            out[i] = s;
            out_slots[i] = slot;
            fanout_cursor = (fanout_cursor + 1) % FANOUT_SEM_RING;
        }
        return true;
    }

    // Retire (do NOT immediately destroy) a fanout semaphore that may have been handed to downstream
    // vkQueuePresentKHR (VUID-vkDestroySemaphore-semaphore-05149); destroyed in destroy_fanout_sems().
    void recreate_fanout_sem(size_t slot) {
        if (slot >= FANOUT_SEM_RING || !CreateSemaphore) return;
        std::lock_guard<std::mutex> lk(fanout_mu);
        if (fanout_sems[slot] != VK_NULL_HANDLE) {
            retired_fanout_sems.push_back(fanout_sems[slot]);
            fanout_sems[slot] = VK_NULL_HANDLE;
        }
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        (void)CreateSemaphore(device, &sci, nullptr, &fanout_sems[slot]);
    }

    void destroy_fanout_sems() {
        std::lock_guard<std::mutex> lk(fanout_mu);
        for (auto& s : fanout_sems) {
            if (s && DestroySemaphore) DestroySemaphore(device, s, nullptr);
            s = VK_NULL_HANDLE;
        }
        for (auto& s : retired_fanout_sems) {
            if (s && DestroySemaphore) DestroySemaphore(device, s, nullptr);
        }
        retired_fanout_sems.clear();
    }

    bool has_graphics_compute_queue() const {
        if (queue_family_flags.empty()) return true;
        const VkQueueFlags req = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        for (VkQueueFlags f : queue_family_flags) {
            if ((f & req) == req) return true;
        }
        return false;
    }

    bool queue_family_supports_graphics_compute(uint32_t qf) const {
        if (qf == UINT32_MAX) return false;
        if (queue_family_flags.empty()) return true;
        if (qf >= queue_family_flags.size()) return false;
        const VkQueueFlags req = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        return (queue_family_flags[qf] & req) == req;
    }

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & req) == req) {
                return i;
            }
        }
        return UINT32_MAX;
    }
};

struct GpuImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageView unorm_view = VK_NULL_HANDLE; // Optional *_UNORM alias view for perceptual sRGB sampling
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;

    bool create(DeviceData& d, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                VkImageCreateFlags flags = 0, const void* pNext = nullptr,
                VkImageUsageFlags view_usage_override = 0,
                VkSharingMode sharing_mode = VK_SHARING_MODE_EXCLUSIVE,
                uint32_t qf_count = 0, const uint32_t* qf_indices = nullptr,
                VkFormat extra_unorm_fmt = VK_FORMAT_UNDEFINED) {
        width = w; height = h; format = fmt;
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.pNext = pNext;
        ici.flags = flags;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.sharingMode = sharing_mode;
        if (sharing_mode == VK_SHARING_MODE_CONCURRENT && qf_count > 0 && qf_indices) {
            ici.queueFamilyIndexCount = qf_count;
            ici.pQueueFamilyIndices = qf_indices;
        }
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (d.CreateImage(d.device, &ici, nullptr, &image) != VK_SUCCESS) { destroy(d); return false; }

        VkMemoryRequirements mr{};
        d.GetImageMemoryRequirements(d.device, image, &mr);
        uint32_t mt = d.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) { destroy(d); return false; }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (d.AllocateMemory(d.device, &mai, nullptr, &mem) != VK_SUCCESS) { destroy(d); return false; }
        if (d.BindImageMemory(d.device, image, mem, 0) != VK_SUCCESS) { destroy(d); return false; }

        // Per VUID-VkImageViewCreateInfo-image-04441, transfer-only images cannot have VkImageViews
        const VkImageUsageFlags view_usages = usage & ~(VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        if (view_usages != 0u) {
            VkImageViewUsageCreateInfo vuci{};
            vuci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
            vuci.usage = view_usage_override;

            VkImageViewCreateInfo vci{};
            vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.pNext = view_usage_override ? &vuci : nullptr;
            vci.image = image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = fmt;
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (d.CreateImageView(d.device, &vci, nullptr, &view) != VK_SUCCESS) { destroy(d); return false; }

            if (extra_unorm_fmt != VK_FORMAT_UNDEFINED && (usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0u) {
                VkImageViewUsageCreateInfo uvuci{};
                uvuci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
                uvuci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
                VkImageViewCreateInfo uvci{};
                uvci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                uvci.pNext = &uvuci;
                uvci.image = image;
                uvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                uvci.format = extra_unorm_fmt;
                uvci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                if (d.CreateImageView(d.device, &uvci, nullptr, &unorm_view) != VK_SUCCESS) {
                    unorm_view = VK_NULL_HANDLE; // non-fatal: shader bit6 fallback handles linear sRGB
                }
            }
        }
        return true;
    }

    void destroy(DeviceData& d) {
        if (unorm_view) d.DestroyImageView(d.device, unorm_view, nullptr);
        if (view) d.DestroyImageView(d.device, view, nullptr);
        if (image) d.DestroyImage(d.device, image, nullptr);
        if (mem) d.FreeMemory(d.device, mem, nullptr);
        unorm_view = VK_NULL_HANDLE; view = VK_NULL_HANDLE; image = VK_NULL_HANDLE; mem = VK_NULL_HANDLE;
    }
};

struct HostBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;

    bool create(DeviceData& d, VkDeviceSize sz, VkBufferUsageFlags usage, bool prefer_cached,
                bool prefer_device_local = false) {
        size = sz;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (d.CreateBuffer(d.device, &bci, nullptr, &buf) != VK_SUCCESS) { destroy(d); return false; }

        VkMemoryRequirements mr{};
        d.GetBufferMemoryRequirements(d.device, buf, &mr);
        uint32_t mt = UINT32_MAX;
        if (prefer_device_local) {
            mt = d.find_mem_type(mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (mt == UINT32_MAX && prefer_cached) {
            mt = d.find_mem_type(mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        }
        if (mt == UINT32_MAX) {
            mt = d.find_mem_type(mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (mt == UINT32_MAX) { destroy(d); return false; }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (d.AllocateMemory(d.device, &mai, nullptr, &mem) != VK_SUCCESS) { destroy(d); return false; }
        if (d.BindBufferMemory(d.device, buf, mem, 0) != VK_SUCCESS) { destroy(d); return false; }
        if (d.MapMemory(d.device, mem, 0, sz, 0, &mapped) != VK_SUCCESS) { destroy(d); return false; }
        return true;
    }

    void destroy(DeviceData& d) {
        if (mapped && mem) d.UnmapMemory(d.device, mem);
        if (buf) d.DestroyBuffer(d.device, buf, nullptr);
        if (mem) d.FreeMemory(d.device, mem, nullptr);
        mapped = nullptr; buf = VK_NULL_HANDLE; mem = VK_NULL_HANDLE;
    }
};

VkImageMemoryBarrier mk_barrier(VkImage img, VkAccessFlags srcA, VkAccessFlags dstA,
                                VkImageLayout oldL, VkImageLayout newL) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = srcA;
    b.dstAccessMask = dstA;
    b.oldLayout = oldL;
    b.newLayout = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return b;
}

VkBufferMemoryBarrier mk_buf_readback_barrier(VkBuffer buf, VkDeviceSize sz) {
    VkBufferMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buf;
    b.offset = 0;
    b.size = sz;
    return b;
}

struct PushConstants {
    float res_x;
    float res_y;
    float alpha;
    uint32_t flags;
};

struct SrPushConstants {
    float lr_x;
    float lr_y;
    float hr_x;
    float hr_y;
    float sharpness;
    uint32_t flags;
};

struct DownBoxPushConstants {
    float src_x;
    float src_y;
    float dst_x;
    float dst_y;
    uint32_t flags;
};

VkExtent2D compute_upscale_target(VkExtent2D lr, allyfg::UpscaleTargetCfg tcfg, VkExtent2D max_ext) {
    uint32_t target_h = (tcfg == allyfg::UpscaleTargetCfg::P1440) ? 1440u : 1080u;
    // Support 16:10 panels (e.g. 1920x1200) when Auto target sees a 16:10 cap and 16:10 LR input
    if (tcfg == allyfg::UpscaleTargetCfg::Auto
        && max_ext.height == 1200u && max_ext.width >= 1920u
        && std::llabs(static_cast<long long>(lr.width) * 10LL - static_cast<long long>(lr.height) * 16LL)
           <= static_cast<long long>(lr.height)) {
        target_h = 1200u;
    }
    if (lr.width < 320u || lr.height < 240u || lr.height >= target_h) {
        return lr;
    }
    double scale = static_cast<double>(target_h) / static_cast<double>(lr.height);
    if (max_ext.width > 0) {
        scale = std::min(scale, static_cast<double>(max_ext.width) / static_cast<double>(lr.width));
    }
    if (max_ext.height > 0) {
        scale = std::min(scale, static_cast<double>(max_ext.height) / static_cast<double>(lr.height));
    }
    if (scale <= 1.0) return lr;
    uint32_t target_w = static_cast<uint32_t>(static_cast<double>(lr.width) * scale + 0.5);
    uint32_t target_hh = static_cast<uint32_t>(static_cast<double>(lr.height) * scale + 0.5);
    target_w = (target_w + 1u) & ~1u;
    target_hh = (target_hh + 1u) & ~1u;
    // Snap near-16:9 PC resolutions (1366x768, 1360x768, 854x480) cleanly to exact 1920x1080 / 2560x1440
    // so NPU SR activates without falling back to spatial scaling over a 2-8px rounding difference!
    if (target_hh == 1080u && std::abs(static_cast<int>(target_w) - 1920) <= 10
        && (max_ext.width == 0 || max_ext.width >= 1920u)) {
        target_w = 1920u;
    } else if (target_hh == 1440u && std::abs(static_cast<int>(target_w) - 2560) <= 16
        && (max_ext.width == 0 || max_ext.width >= 2560u)) {
        target_w = 2560u;
    }
    if (max_ext.width > 0 && target_w > max_ext.width) target_w = max_ext.width & ~1u;
    if (max_ext.height > 0 && target_hh > max_ext.height) target_hh = max_ext.height & ~1u;
    if (target_w <= lr.width || target_hh <= lr.height) return lr;
    return {target_w, target_hh};
}

std::string layer_stats_path() {
    return allyfg::default_runtime_dir() + "/layer_stats.json";
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
        else if (c >= 0x20 && c < 0x7F) out.push_back(static_cast<char>(c));
    }
    return out;
}

// =========================================================================
// Swapchain FrameGen Context
// =========================================================================
static std::atomic<uint64_t> g_swapchain_gen_counter{1};

struct PresentPNextPatcher {
    VkSwapchainPresentFenceInfoEXT fence_copy{};
    VkSwapchainPresentModeInfoEXT  mode_copy{};
    VkPresentIdKHR                 id_copy{};
    VkDeviceGroupPresentInfoKHR    dg_copy{};
    VkPresentModeKHR               fifo_modes[4] = {
        VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_FIFO_KHR,
        VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_FIFO_KHR
    };

    const void* build(const void* orig_pnext, bool force_fifo, bool strip_regions, bool inject_fifo = false) {
        if (!orig_pnext) {
            if (force_fifo && inject_fifo) {
                mode_copy = {};
                mode_copy.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT;
                mode_copy.pNext = nullptr;
                mode_copy.swapchainCount = 1;
                mode_copy.pPresentModes = fifo_modes;
                return &mode_copy;
            }
            return nullptr;
        }
        if (!force_fifo && !strip_regions) return orig_pnext;
        bool has_mode = false;
        bool need_patch = false;
        for (auto* p = reinterpret_cast<const VkBaseInStructure*>(orig_pnext); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT) {
                has_mode = true;
                if (force_fifo) need_patch = true;
            }
            if (strip_regions && p->sType == VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR) need_patch = true;
        }
        if (!need_patch) {
            if (force_fifo && inject_fifo && !has_mode) {
                mode_copy = {};
                mode_copy.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT;
                mode_copy.pNext = orig_pnext;
                mode_copy.swapchainCount = 1;
                mode_copy.pPresentModes = fifo_modes;
                return &mode_copy;
            }
            return orig_pnext;
        }

        // Rebuild prefix cleanly without ever mutating caller-owned structs.
        // If an unknown extension struct precedes the target, bail and return orig_pnext safely.
        std::vector<VkBaseOutStructure*> chain;
        bool used_fence = false, used_mode = false, used_id = false, used_dg = false;
        const void* tail = nullptr;
        for (auto* p = reinterpret_cast<const VkBaseInStructure*>(orig_pnext); p; p = p->pNext) {
            if (strip_regions && p->sType == VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR) {
                continue;
            }
            if (force_fifo && p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT) {
                if (used_mode) return orig_pnext;
                auto* src = reinterpret_cast<const VkSwapchainPresentModeInfoEXT*>(p);
                if (src->swapchainCount > 4) return orig_pnext;
                mode_copy = *src;
                mode_copy.pNext = nullptr;
                mode_copy.pPresentModes = fifo_modes;
                used_mode = true;
                chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&mode_copy));
                continue;
            }
            // Check if any remaining node after p still needs patching
            bool more_needed = false;
            for (auto* q = p->pNext; q; q = q->pNext) {
                if (force_fifo && q->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT) more_needed = true;
                if (strip_regions && q->sType == VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR) more_needed = true;
            }
            if (!more_needed) {
                tail = p;
                break;
            }
            if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT && !used_fence) {
                fence_copy = *reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(p);
                fence_copy.pNext = nullptr;
                used_fence = true;
                chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&fence_copy));
            } else if (p->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR && !used_id) {
                id_copy = *reinterpret_cast<const VkPresentIdKHR*>(p);
                id_copy.pNext = nullptr;
                used_id = true;
                chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&id_copy));
            } else if (p->sType == VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR && !used_dg) {
                dg_copy = *reinterpret_cast<const VkDeviceGroupPresentInfoKHR*>(p);
                dg_copy.pNext = nullptr;
                used_dg = true;
                chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&dg_copy));
            } else {
                // Unknown struct precedes target; keep original chain rather than mutating caller memory
                return orig_pnext;
            }
        }
        const void* res_head = nullptr;
        if (chain.empty()) {
            res_head = tail;
        } else {
            for (size_t i = 0; i + 1 < chain.size(); ++i) {
                chain[i]->pNext = chain[i + 1];
            }
            chain.back()->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(tail));
            res_head = chain.front();
        }
        if (force_fifo && inject_fifo && !used_mode) {
            mode_copy = {};
            mode_copy.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT;
            mode_copy.pNext = res_head;
            mode_copy.swapchainCount = 1;
            mode_copy.pPresentModes = fifo_modes;
            return &mode_copy;
        }
        return res_head;
    }
};

bool has_present_fence_pnext(const void* pnext) {
    for (auto* p = reinterpret_cast<const VkBaseInStructure*>(pnext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
            const auto* pf = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(p);
            if (pf->swapchainCount > 0 && pf->pFences && pf->pFences[0] != VK_NULL_HANDLE) {
                return true;
            }
        }
    }
    return false;
}

bool has_dynamic_present_mode_pnext(const void* pnext) {
    for (auto* p = reinterpret_cast<const VkBaseInStructure*>(pnext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT) {
            return true;
        }
    }
    return false;
}

struct PacedPresentItem {
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t img_idx = 0;
    VkSemaphore wait_sem = VK_NULL_HANDLE;
    size_t psem_slot = SIZE_MAX;
    VkSemaphore wait_sem2 = VK_NULL_HANDLE;
    size_t psem_slot2 = SIZE_MAX;
    bool is_real = false;
    Clock::time_point target_tp{};
    // Deep-copied pNext values (zero pointers into caller stack!)
    bool has_fence = false;
    VkFence fence = VK_NULL_HANDLE;
    bool has_mode = false;
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    bool has_id = false;
    uint64_t present_id = 0;
    bool has_dg = false;
    uint32_t dg_mask = 0;
    VkDeviceGroupPresentModeFlagBitsKHR dg_mode = VK_DEVICE_GROUP_PRESENT_MODE_LOCAL_BIT_KHR;
};

// Deep-copies supported VkPresentInfoKHR pNext structs (for idx=0) into PacedPresentItem.
// Returns false if an unknown extension struct is present so caller falls back to synchronous present.
bool deep_copy_present_pnext(const void* orig_pnext, bool force_fifo, bool inject_fifo, bool strip_regions,
                             PacedPresentItem& item) {
    for (auto* p = reinterpret_cast<const VkBaseInStructure*>(orig_pnext); p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR) {
            if (strip_regions) continue;
            return false; // regions contain deep arrays; keep sync when not stripping
        } else if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
            if (item.has_fence) return false;
            const auto* src = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(p);
            if (src->swapchainCount > 0 && src->pFences && src->pFences[0] != VK_NULL_HANDLE) {
                item.has_fence = true;
                item.fence = src->pFences[0];
            }
        } else if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT) {
            if (item.has_mode) return false;
            const auto* src = reinterpret_cast<const VkSwapchainPresentModeInfoEXT*>(p);
            if (src->swapchainCount > 0 && src->pPresentModes) {
                item.has_mode = true;
                item.mode = force_fifo ? VK_PRESENT_MODE_FIFO_KHR : src->pPresentModes[0];
            }
        } else if (p->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
            if (item.has_id) return false;
            const auto* src = reinterpret_cast<const VkPresentIdKHR*>(p);
            if (src->swapchainCount > 0 && src->pPresentIds) {
                item.has_id = true;
                item.present_id = src->pPresentIds[0];
            }
        } else if (p->sType == VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR) {
            if (item.has_dg) return false;
            const auto* src = reinterpret_cast<const VkDeviceGroupPresentInfoKHR*>(p);
            if (src->swapchainCount > 0 && src->pDeviceMasks) {
                item.has_dg = true;
                item.dg_mask = src->pDeviceMasks[0];
                item.dg_mode = src->mode;
            }
        } else {
            return false;
        }
    }
    if (force_fifo && inject_fifo && !item.has_mode) {
        item.has_mode = true;
        item.mode = VK_PRESENT_MODE_FIFO_KHR;
    }
    return true;
}

struct SwapchainState {
    std::mutex mu;
    std::shared_ptr<DeviceData> dev;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    std::vector<VkImage> sc_images; // Real swapchain images (HR extent when virtual_sr)
    std::vector<GpuImage> lr_imgs;  // Virtual LR images handed to the game when virtual_sr
    VkFormat sc_format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};            // Real swapchain extent (HR when virtual_sr)
    VkExtent2D lr_extent{};         // Game's requested extent (LR when virtual_sr)
    VkExtent2D max_image_extent{16384u, 16384u};
    uint32_t min_sc_images = 2u;
    bool virtual_sr = false;
    bool sr_create_failed = false;
    bool sr_deferred_non_bypass = false;
    bool sr_bypass_ready = false;
    bool gamescope_x11_surface = false;
    bool sc_hdr_colorspace = false;
    uint32_t x11_window = 0;
    std::atomic<bool> force_recreate_nonbypass{false};
    mutable std::mutex bypass_probe_mu;
    mutable Clock::time_point last_bypass_probe{};
    mutable std::atomic<bool> cached_can_bypass{true};
    mutable uint32_t bypass_early_frames = 0;
    bool sc_fg_ready = false;
    bool fg_create_failed = false;
    bool fifo_mode_allowed = true;
    bool sc_forced_fifo = false;
    VkPresentModeKHR orig_present_mode = VK_PRESENT_MODE_FIFO_KHR;
    bool game_used_dynamic_present_mode = false;
    bool usable = false;
    bool fg_usable = false;
    std::atomic<bool> retired{false};
    std::string app_name;

    uint64_t gen_id = 0;
    uint64_t last_ipc_epoch = 0;
    uint32_t x11_display_num = 0;
    bool touch_scale_sent = false;
    uint64_t touch_scale_epoch = 0;
    bool gpu_init_attempted = false;
    bool gpu_ready = false;
    bool sr_init_attempted = false;
    bool sr_ready = false;
    uint32_t sr_queue_family = UINT32_MAX;
    uint32_t fg_queue_family = UINT32_MAX;

    // Shared 4x4 box-filter + perceptual/scRGB tonemap compute pipeline (used for both SR and FG captures)
    VkSampler downbox_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout downbox_desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout downbox_pipe_layout = VK_NULL_HANDLE;
    VkShaderModule downbox_shader_mod = VK_NULL_HANDLE;
    VkPipeline downbox_pipeline = VK_NULL_HANDLE;

    // Virtual-swapchain SR compute resources (lightweight: allocated even when FG is OFF)
    GpuImage sr_out_img;
    std::array<GpuImage, 2> sr_cap_imgs;
    std::array<GpuImage, 3> sr_lr_ring;
    std::array<HostBuffer, 2> sr_in_stages;
    std::array<HostBuffer, 2> sr_res_bufs;
    std::array<uint32_t, 2> sr_res_last_img{UINT32_MAX, UINT32_MAX};
    VkDeviceSize sr_res_buf_sz = 0;
    bool sr_lr_has_unorm = false;
    bool sr_ring_has_unorm = false;
    bool sr_npu_cap_ready = false;
    bool sr_is_2x = false;
    bool sr_is_1440p = false;
    uint32_t sr_cap_w = 0;
    uint32_t sr_cap_h = 0;
    uint32_t sr_cap_bytes = 0;
    uint64_t sr_frame_seq = 0;
    uint32_t sr_last_img_idx = UINT32_MAX;
    bool sr_using_npu = false;
    bool sr_using_omni = false;
    bool sr_was_async = false;
    bool prev_want_npu_sr = false;
    float est_sr_npu_ms = 0.0f;
    VkSampler sr_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout sr_desc_layout = VK_NULL_HANDLE;
    VkDescriptorPool sr_desc_pool = VK_NULL_HANDLE;
    std::array<std::vector<VkDescriptorSet>, 2> sr_desc_sets;
    std::array<std::array<VkDescriptorSet, 3>, 2> sr_ring_desc_sets{};
    VkDescriptorPool sr_cap_box_pool = VK_NULL_HANDLE;
    std::vector<std::array<VkDescriptorSet, 2>> sr_cap_box_sets; // [image_idx][cap_cur]
    VkPipelineLayout sr_pipe_layout = VK_NULL_HANDLE;
    VkShaderModule sr_shader_mod = VK_NULL_HANDLE;
    VkPipeline sr_pipeline = VK_NULL_HANDLE;
    VkCommandPool sr_cmd_pool = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, 2> sr_cmd_caps{};
    std::array<VkFence, 2> sr_fence_caps{};
    std::array<bool, 2> sr_cap_submitted{false, false};
    std::vector<VkCommandBuffer> sr_cmd_bufs;
    std::vector<VkFence> sr_fences;
    std::vector<bool> sr_fence_submitted;
    static constexpr size_t PSEM_RING = 48;
    std::array<VkSemaphore, PSEM_RING> sr_sem_present{};
    size_t sr_psem_cursor = 0;

    // 3-frame ring for full-res & downscaled frames (XDNA-VFI 512x288, perceptual RGBA8 UNORM)
    std::array<GpuImage, 3> src_imgs;
    std::array<GpuImage, 3> down_imgs_xv; // 512x288
    GpuImage out_img;
    // XDNA-VFI v2 flow/aux textures (256x144, 4 planes)
    GpuImage flow_a_xv, flow_b_xv, c_logits_xv, aux_xv;
    // XDNA-Omni Quality v3 / 1440p fused SR+FG flow/aux textures (320x180, 4 planes)
    GpuImage flow_a_omni, flow_b_omni, c_logits_omni, aux_omni;
    // XDNA-Omni Performance fused 540p SR+FG flow/aux textures (240x135, 4 planes)
    GpuImage flow_a_omni2x, flow_b_omni2x, c_logits_omni2x, aux_omni2x;
    std::array<HostBuffer, 2> down_stages;
    HostBuffer flow_stage;

    // Direct SR -> src_imgs[dst_ring] descriptors [rb 0..1][lr_slot 0..2][dst_ring 0..2]
    VkDescriptorPool sr_to_src_desc_pool = VK_NULL_HANDLE;
    std::array<std::array<std::array<VkDescriptorSet, 3>, 3>, 2> sr_to_src_desc_sets{};
    bool sr_to_src_ready = false;

    // Pre-bound downscale_box descriptor sets for FG 512x288 downscaling:
    //   virtual_sr: [image_idx * 3 + curr_ring] (lr_imgs[image_idx] -> down_imgs_xv[curr_ring])
    //   native FG:  [curr_ring]                 (src_imgs[curr_ring] -> down_imgs_xv[curr_ring])
    VkDescriptorPool fg_down_box_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> fg_down_box_sets;

    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, 2> cmd_captures{};
    std::array<VkCommandBuffer, 3> cmd_interp{}; // up to 4x -> 3 interpolated frames
    VkCommandBuffer cmd_real = VK_NULL_HANDLE;

    std::array<VkFence, 2> fence_captures{};
    std::array<bool, 2> fg_cap_submitted{false, false};
    VkFence fence_present = VK_NULL_HANDLE;
    bool present_fence_submitted = false;

    // Zero-drain background NPU feeder: waits on cap_fence, copies captured pixels -> SHM,
    // and runs NPU IPC completely off the game's present thread for BOTH SR-only and FG modes!
    struct AsyncNpuJob {
        bool is_sr_only = false;
        bool is_sr_fg = false;
        bool is_2x = false;
        bool is_1440p = false;
        bool copy_down = false;
        uint32_t cap_idx = 0;
        uint32_t shm_slot = 0;
        uint64_t seq = 0;
        uint64_t gen = 0;
        uint32_t req_in_w = 0;
        uint32_t req_in_h = 0;
        size_t   req_in_bytes = 0;
        uint32_t sr_cap_w = 0;
        uint32_t sr_cap_h = 0;
        uint32_t sr_cap_bytes = 0;
        allyfg::IpcReq req{};
        VkFence cap_fence = VK_NULL_HANDLE;
        const void* sr_src = nullptr;
        const void* down_src = nullptr;
    };
    std::mutex feeder_mu;
    std::condition_variable feeder_cv;
    std::thread feeder_thread;
    bool feeder_running = false;
    bool feeder_stop = false;
    bool feeder_has_job = false;
    bool feeder_has_result = false;
    bool feeder_resp_ok = false;
    bool feeder_dev_lost = false;
    bool feeder_fence_signaled = false;
    bool feeder_result_is_sr_only = false;
    uint32_t feeder_result_slot = 0;
    uint32_t feeder_result_cap = 0;
    AsyncNpuJob feeder_job{};

    // Paced presenter thread: spaces interpolated + real presents evenly across T_real / mult
    // (eliminating 3:1 VRR judder and MAILBOX dropped interpolated frames without FIFO lag buildup).
    std::mutex pacer_mu;
    std::condition_variable pacer_cv;
    std::condition_variable pacer_done_cv;
    std::thread pacer_thread;
    bool pacer_running = false;
    bool pacer_stop = false;
    bool pacer_flush_now = false;
    bool pacer_presenting = false;
    VkQueue pacer_active_queue = VK_NULL_HANDLE;
    std::deque<PacedPresentItem> pacer_queue;
    VkResult pacer_last_err = VK_SUCCESS;
    std::vector<size_t> pacer_bad_sem_slots;
    std::atomic<uint32_t> pacer_presented_cnt{0};
    Clock::time_point last_fg_burst_tp{};
    bool has_fg_burst_tp = false;
    double ema_frame_ns = 16666667.0;

    std::array<VkSemaphore, 3> sem_acquire{};
    std::array<VkSemaphore, 3> sem_chain{};
    std::array<VkSemaphore, PSEM_RING> sem_present{};
    std::vector<VkSemaphore> retired_wsi_sems;
    size_t psem_cursor = 0;

    std::unique_ptr<NpuIpcClient> ipc;
    // Main-thread snapshot of ipc state, refreshed ONLY when feeder_thread is idle
    // so main thread never races feeder_thread's send_req/wait_resp/disconnect calls!
    bool ipc_cached_connected = false;
    uint64_t ipc_cached_epoch = 0;
    uint32_t ipc_cached_caps = 0;
    uint32_t ipc_cached_loaded = 0;
    bool prev_want_npu_sr_fg = false;
    allyfg::ConfigWatcher cfg_watch;
    bool prev_enabled = true;
    bool prev_async = true;
    bool prev_sr_npu = true;
    allyfg::PresentModeCfg prev_present_mode = allyfg::PresentModeCfg::Fifo;
    allyfg::ModelCfg prev_model = allyfg::ModelCfg::XdnaVfi;
    bool live_recreate_sent = false;
    uint32_t recreate_retry_frames = 0;
    uint32_t recreate_retry_count = 0;

    uint64_t frame_seq = 0;
    bool has_prev_frame = false;
    uint64_t last_presented_count = 0;

    // FPS & telemetry tracking
    Clock::time_point fps_t0 = Clock::now();
    Clock::time_point last_stats_write{};
    uint32_t fps_real_cnt = 0;
    uint32_t fps_out_cnt = 0;
    float est_real_fps = 0.0f;
    float est_out_fps = 0.0f;

    SwapchainState(std::shared_ptr<DeviceData> d, VkSurfaceKHR surf, VkSwapchainKHR sc, VkFormat fmt,
                   VkColorSpaceKHR color_space,
                   VkExtent2D real_ext, VkExtent2D game_ext, VkExtent2D max_ext,
                   uint32_t min_imgs,
                   bool sr_failed, bool sr_defer_nb, uint32_t win_xid, bool gs_x11,
                   bool fg_ready, bool fg_failed, bool fifo_ok,
                   bool forced_fifo, VkPresentModeKHR orig_pm,
                   std::vector<VkImage> imgs, std::vector<GpuImage> v_lr_imgs,
                   const ProcessIdentity& proc)
        : dev(std::move(d)), surface(surf), swapchain(sc), sc_images(std::move(imgs)), lr_imgs(std::move(v_lr_imgs)),
          sc_format(fmt), extent(real_ext), lr_extent(game_ext), max_image_extent(max_ext),
          min_sc_images(std::max(1u, min_imgs)),
          virtual_sr(!lr_imgs.empty()), sr_create_failed(sr_failed),
          sr_deferred_non_bypass(sr_defer_nb), gamescope_x11_surface(gs_x11),
          sc_hdr_colorspace(is_gamescope_hdr_colorspace(color_space)), x11_window(win_xid),
          sc_fg_ready(fg_ready), fg_create_failed(fg_failed), fifo_mode_allowed(fifo_ok),
          sc_forced_fifo(forced_fifo), orig_present_mode(orig_pm),
          app_name(proc.display_name),
          gen_id(g_swapchain_gen_counter.fetch_add(1)),
          ipc(std::make_unique<NpuIpcClient>(proc.display_name)),
          cfg_watch(proc.match_keys) {
        usable = (extent.width >= 320u && extent.height >= 240u)
              && (!virtual_sr && !sc_fg_ready ? true : sc_images.size() >= 2);
        fg_usable = sc_fg_ready && extent.width >= allyfg::MAX_ENC_W
                 && extent.height >= allyfg::MAX_ENC_H
                 && sc_images.size() > static_cast<size_t>(min_sc_images);
        prev_enabled = cfg_watch.get().enabled && sc_fg_ready;
        prev_async = cfg_watch.get().async_npu;
        prev_sr_npu = cfg_watch.get().upscale_npu;
        prev_present_mode = cfg_watch.get().present_mode;
        prev_model = cfg_watch.get().model;
        if (const char* disp = std::getenv("DISPLAY"); disp && disp[0] == ':') {
            char* endp = nullptr;
            long dn = std::strtol(disp + 1, &endp, 10);
            if (endp != disp + 1 && dn >= 1 && dn <= 64) {
                x11_display_num = static_cast<uint32_t>(dn);
            }
        }
    }

    ~SwapchainState() {
        clear_layer_stats();
        destroy_gpu();
    }

    static bool wait_and_reset_fence(DeviceData& d, VkFence fence, bool& submitted) {
        if (!submitted || !fence) return true;
        VkResult r = d.WaitForFences(d.device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (r != VK_SUCCESS) {
            return false;
        }
        d.ResetFences(d.device, 1, &fence);
        submitted = false;
        return true;
    }

    static bool wait_and_reset_fence_ref(DeviceData& d, VkFence fence, std::vector<bool>& vec, size_t idx) {
        if (idx >= vec.size() || !vec[idx] || !fence) return true;
        VkResult r = d.WaitForFences(d.device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (r != VK_SUCCESS) {
            return false;
        }
        d.ResetFences(d.device, 1, &fence);
        vec[idx] = false;
        return true;
    }

    static bool recreate_semaphore(DeviceData& d, VkSemaphore& sem) {
        if (sem) d.DestroySemaphore(d.device, sem, nullptr);
        sem = VK_NULL_HANDLE;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        return d.CreateSemaphore(d.device, &sci, nullptr, &sem) == VK_SUCCESS;
    }

    // Retire a semaphore that was already handed to downstream vkQueuePresentKHR (destroyed only in
    // destroy_deferred_sems() after vkDestroySwapchainKHR so WSI never sees VUID-vkDestroySemaphore-semaphore-05149).
    bool retire_and_replace_wsi_sem(DeviceData& d, VkSemaphore& sem) {
        if (sem != VK_NULL_HANDLE) {
            retired_wsi_sems.push_back(sem);
            sem = VK_NULL_HANDLE;
        }
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        return d.CreateSemaphore(d.device, &sci, nullptr, &sem) == VK_SUCCESS;
    }

    // Consume orig_info->pWaitSemaphores (per vkQueuePresentKHR spec on OUT_OF_DATE / SURFACE_LOST)
    // and signal any caller-provided VkSwapchainPresentFenceInfoEXT fences on early-out paths where
    // downstream vkQueuePresentKHR was NEVER called. (Once downstream vkQueuePresentKHR is called with
    // the caller's fence, WSI owns that fence — never double-submit it or we violate VUID-vkQueueSubmit-fence-00064!)
    // Returns true if orig_info->pWaitSemaphores were consumed here.
    static bool signal_present_fences(DeviceData& d, VkQueue queue, const VkPresentInfoKHR* orig_info,
                                      bool wait_already_consumed, bool /*unused*/ = false) {
        if (!orig_info || !d.QueueSubmit) return false;
        std::vector<VkFence> fences;
        for (auto* p = reinterpret_cast<const VkBaseInStructure*>(orig_info->pNext); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
                const auto* pf = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(p);
                if (!pf->pFences) continue;
                for (uint32_t i = 0; i < pf->swapchainCount; ++i) {
                    VkFence f = pf->pFences[i];
                    if (f == VK_NULL_HANDLE) continue;
                    if (d.GetFenceStatus && d.GetFenceStatus(d.device, f) != VK_NOT_READY) {
                        continue;
                    }
                    fences.push_back(f);
                }
            }
        }
        const bool need_consume = !wait_already_consumed
            && orig_info->waitSemaphoreCount > 0 && orig_info->pWaitSemaphores;
        if (fences.empty() && !need_consume) return false;
        bool consumed_now = false;
        if (need_consume) {
            std::vector<VkPipelineStageFlags> wstages(
                orig_info->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            VkSubmitInfo sub{};
            sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            sub.waitSemaphoreCount = orig_info->waitSemaphoreCount;
            sub.pWaitSemaphores = orig_info->pWaitSemaphores;
            sub.pWaitDstStageMask = wstages.data();
            VkFence first_f = fences.empty() ? VK_NULL_HANDLE : fences[0];
            if (d.locked_queue_submit(queue, 1, &sub, first_f) == VK_SUCCESS) {
                consumed_now = true;
                if (!fences.empty()) fences.erase(fences.begin());
            }
        }
        for (VkFence f : fences) {
            (void)d.locked_queue_submit(queue, 0, nullptr, f);
        }
        return consumed_now;
    }

    void write_layer_stats(const allyfg::Config& cfg, bool sr_on, bool fg_on) {
        auto now = Clock::now();
        if (last_stats_write.time_since_epoch().count() != 0 &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_stats_write).count() < 500) {
            return;
        }
        last_stats_write = now;
        std::string p = layer_stats_path();
        std::string tmp = p + ".tmp." + std::to_string(getpid()) + "." + std::to_string(gen_id);
        std::ofstream f(tmp);
        if (!f.is_open()) return;
        auto ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const float reported_sr_ms = sr_using_npu ? est_sr_npu_ms : 0.0f;
        const char* sr_backend_str = sr_using_npu
            ? (sr_is_1440p ? "xdna_omni_1440p"
                           : (sr_is_2x ? "xdna_omni_2x"
                                       : (sr_using_omni ? "xdna_omni" : "xdna_tsr_15x")))
            : "catmull_rcas";
        f << "{\"ts\":" << ts
          << ",\"pid\":" << getpid()
          << ",\"gen\":" << gen_id
          << ",\"app\":\"" << json_escape(app_name) << "\""
          << ",\"sr_active\":" << (sr_on ? "true" : "false")
          << ",\"fg_active\":" << (fg_on ? "true" : "false")
          << ",\"lr_w\":" << lr_extent.width
          << ",\"lr_h\":" << lr_extent.height
          << ",\"hr_w\":" << extent.width
          << ",\"hr_h\":" << extent.height
          << ",\"sr_backend\":\"" << sr_backend_str << "\""
          << ",\"sr_npu_ms\":" << reported_sr_ms
          << ",\"sharpness\":" << cfg.upscale_sharpness
          << ",\"real_fps\":" << est_real_fps
          << ",\"out_fps\":" << est_out_fps
          << "}\n";
        f.close();
        std::rename(tmp.c_str(), p.c_str());
    }

    void clear_layer_stats() {
        if (retired.load(std::memory_order_acquire)) return;
        std::string p = layer_stats_path();
        std::ifstream f(p);
        if (!f.is_open()) return;
        std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        f.close();
        std::string needle = "\"pid\":" + std::to_string(getpid()) + ",\"gen\":" + std::to_string(gen_id) + ",";
        if (body.find(needle) != std::string::npos) {
            unlink(p.c_str());
        }
    }

    bool probe_gamescope_bypass_throttled(bool force_now = false) const {
        if (!gamescope_x11_surface || x11_window == 0 || !dev || !dev->inst) return true;
        bool should_probe = false;
        {
            std::lock_guard<std::mutex> blk(bypass_probe_mu);
            auto now = Clock::now();
            should_probe = force_now || (bypass_early_frames < 8u)
                || (last_bypass_probe.time_since_epoch().count() == 0)
                || (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_bypass_probe).count() >= 50);
            if (should_probe) {
                if (bypass_early_frames < 8u) bypass_early_frames++;
                last_bypass_probe = now;
            }
        }
        if (should_probe) {
            std::vector<uint32_t> others;
            (void)dev->inst->get_x11_window(surface, &others);
            cached_can_bypass.store(
                GamescopeXcbProbe::get().can_bypass(x11_window, sc_hdr_colorspace, others),
                std::memory_order_release);
        }
        return cached_can_bypass.load(std::memory_order_acquire);
    }

    bool is_synthetic_virtual_sr_mismatch(VkResult r, bool from_pacer = false, bool force_probe = false) const {
        (void)from_pacer;
        if (!virtual_sr || (r != VK_ERROR_OUT_OF_DATE_KHR && r != VK_SUBOPTIMAL_KHR)) {
            return false;
        }
        if (retired.load(std::memory_order_acquire)) {
            return false;
        }
        // If Gamescope XWayland bypass dropped to false (or AcquireNextImage detected non-bypass
        // X11 fallback SUBOPTIMAL), NEVER swallow OUT_OF_DATE / SUBOPTIMAL so the app immediately
        // recreates out of a cropped X11 fallback swapchain.
        if (force_recreate_nonbypass.load(std::memory_order_acquire)) {
            return false;
        }
        if (gamescope_x11_surface) {
            if (!probe_gamescope_bypass_throttled(force_probe)) return false;
        }
        // Gamescope WSI (XWayland / Steam Game Mode) presents our oversized HR swapchain
        // image cleanly via Wayland (consuming pWaitSemaphores and signaling present fences)
        // and then synthetically returns VK_ERROR_OUT_OF_DATE_KHR at the end of QueuePresentKHR
        // whenever cachedWindowRect.extent != swapchain.extent (without retiring the swapchain).
        // Suppress ONLY when the surface reports a concrete currentExtent still matching our
        // original lr_extent (never masking genuine resizes or 0xFFFFFFFF Wayland dynamic extents).
        // Genuine retired swapchains still return VK_ERROR_OUT_OF_DATE_KHR from AcquireNextImage.
        if (dev && dev->inst && dev->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR && surface != VK_NULL_HANDLE) {
            VkSurfaceCapabilitiesKHR caps{};
            if (dev->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR(dev->physdev, surface, &caps) == VK_SUCCESS) {
                bool is_wl_dyn = (caps.currentExtent.width == 0xFFFFFFFFu && caps.currentExtent.height == 0xFFFFFFFFu);
                bool same_lr   = (caps.currentExtent.width == lr_extent.width && caps.currentExtent.height == lr_extent.height);
                if (!is_wl_dyn && same_lr) {
                    return true;
                }
            }
        }
        return false;
    }

    VkResult filter_wsi_result(VkResult r, bool force_recreate, const void* orig_pnext = nullptr) {
        if (is_synthetic_virtual_sr_mismatch(r)) {
            r = VK_SUCCESS;
        }
        // Never overwrite or mask any genuine negative WSI error (DEVICE_LOST, real OUT_OF_DATE_KHR, SURFACE_LOST_KHR, etc.):
        // genuine OUT_OF_DATE means WSI rejected the present and did NOT consume pWaitSemaphores or signal present fences.
        if (r < 0) return r;
        const bool has_pf = has_present_fence_pnext(orig_pnext);
        if (force_recreate) {
            // When the caller uses VK_EXT_swapchain_maintenance1 present fences and QueuePresentKHR
            // accepted the present (VK_SUCCESS or VK_SUBOPTIMAL_KHR), return VK_SUBOPTIMAL_KHR so
            // vkd3d-proton / DXVK still wait on the present fence before destroying/recreating.
            if (has_pf) {
                return VK_SUBOPTIMAL_KHR;
            }
            return VK_ERROR_OUT_OF_DATE_KHR;
        }
        return r;
    }

    bool ensure_downbox_pipeline() {
        if (downbox_pipeline != VK_NULL_HANDLE) return true;
        if (!dev) return false;
        auto& d = *dev;

        auto fail_db = [&]() -> bool {
            destroy_downbox_pipeline();
            return false;
        };

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d.CreateSampler(d.device, &sci, nullptr, &downbox_sampler) != VK_SUCCESS) return fail_db();

        VkDescriptorSetLayoutBinding bindings[2] = {};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2;
        dslci.pBindings = bindings;
        if (d.CreateDescriptorSetLayout(d.device, &dslci, nullptr, &downbox_desc_layout) != VK_SUCCESS) return fail_db();

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DownBoxPushConstants)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &downbox_desc_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (d.CreatePipelineLayout(d.device, &plci, nullptr, &downbox_pipe_layout) != VK_SUCCESS) return fail_db();

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sizeof(allyfg::kDownscaleBoxRgba8Spv);
        smci.pCode = allyfg::kDownscaleBoxRgba8Spv;
        if (d.CreateShaderModule(d.device, &smci, nullptr, &downbox_shader_mod) != VK_SUCCESS) return fail_db();

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = downbox_shader_mod;
        cpci.stage.pName = "main";
        cpci.layout = downbox_pipe_layout;
        if (d.CreateComputePipelines(d.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &downbox_pipeline) != VK_SUCCESS) return fail_db();
        return true;
    }

    void destroy_downbox_pipeline() {
        if (!dev) return;
        auto& d = *dev;
        if (downbox_pipeline)    { d.DestroyPipeline(d.device, downbox_pipeline, nullptr); downbox_pipeline = VK_NULL_HANDLE; }
        if (downbox_shader_mod)  { d.DestroyShaderModule(d.device, downbox_shader_mod, nullptr); downbox_shader_mod = VK_NULL_HANDLE; }
        if (downbox_pipe_layout) { d.DestroyPipelineLayout(d.device, downbox_pipe_layout, nullptr); downbox_pipe_layout = VK_NULL_HANDLE; }
        if (downbox_desc_layout) { d.DestroyDescriptorSetLayout(d.device, downbox_desc_layout, nullptr); downbox_desc_layout = VK_NULL_HANDLE; }
        if (downbox_sampler)     { d.DestroySampler(d.device, downbox_sampler, nullptr); downbox_sampler = VK_NULL_HANDLE; }
    }

    void record_downscale_box(VkCommandBuffer cb, VkDescriptorSet dset,
                              uint32_t src_w, uint32_t src_h, uint32_t dst_w, uint32_t dst_h) {
        auto& d = *dev;
        d.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, downbox_pipeline);
        d.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, downbox_pipe_layout, 0, 1, &dset, 0, nullptr);
        const uint32_t flags = (is_srgb_format(sc_format) ? 1u : 0u)
                             | ((sc_format == VK_FORMAT_R16G16B16A16_SFLOAT) ? 2u : 0u);
        DownBoxPushConstants pc{
            static_cast<float>(src_w),
            static_cast<float>(src_h),
            static_cast<float>(dst_w),
            static_cast<float>(dst_h),
            flags,
        };
        d.CmdPushConstants(cb, downbox_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        d.CmdDispatch(cb, (dst_w + 15u) / 16u, (dst_h + 15u) / 16u, 1u);
    }

    bool init_sr_gpu(uint32_t qf) {
        if (sr_init_attempted) return sr_ready && (qf == sr_queue_family);
        sr_init_attempted = true;
        if (!dev || !virtual_sr || lr_imgs.size() != sc_images.size()) return false;
        if (!dev->queue_family_supports_graphics_compute(qf)) {
            std::fprintf(stderr, "[ally-fg-vk] Present queue family %u lacks graphics+compute; bypassing SR\n", qf);
            return false;
        }
        sr_queue_family = qf;

        auto fail_sr = [&]() -> bool {
            destroy_sr_gpu();
            sr_init_attempted = true; // don't retry failing allocation every frame
            return false;
        };

        auto& d = *dev;
        const bool srgb = is_srgb_format(sc_format);
        const bool wide = is_wide_or_hdr_format(sc_format);
        const bool use_fp16 = srgb || wide;
        const VkFormat work_fmt = use_fp16 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;

        if (!sr_out_img.create(d, extent.width, extent.height, work_fmt,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return fail_sr();

        // Allocate NPU residual SSBO:
        //   - 1920x1080 target (6.22 MB): <=648p -> XDNA-Omni Performance (960x540), >648p -> Quality / TSR (1280x720)
        //   - 2560x1440 target (11.06 MB): 540p..1080p 16:9 -> XDNA-Omni 1440p (1280x720 -> 4x4 2560x1440)
        //   - tiny 256B stub otherwise (falls back to spatial Catmull-Rom + RCAS)
        const bool is_1080p_hr = (extent.width == 1920u && extent.height == 1080u);
        const bool is_1440p_hr = (extent.width == 2560u && extent.height == 1440u);
        const bool is_16_9_aspect = std::llabs(static_cast<long long>(lr_extent.width) * 9LL
                                             - static_cast<long long>(lr_extent.height) * 16LL)
                                    <= static_cast<long long>(lr_extent.height);
        const bool is_1080p_npu = is_1080p_hr && is_16_9_aspect
                               && lr_extent.width >= 640u && lr_extent.height >= 360u && lr_extent.height < 1080u;
        const bool is_1440p_npu = is_1440p_hr && is_16_9_aspect
                               && lr_extent.width >= 960u && lr_extent.height >= 540u && lr_extent.height < 1440u;
        const bool is_npu_sr_geom = is_1080p_npu || is_1440p_npu;
        sr_is_1440p = is_1440p_npu;
        sr_is_2x = is_1080p_npu && (lr_extent.height <= 648u);
        sr_cap_w = is_npu_sr_geom ? (sr_is_2x ? allyfg::SR2X_IN_W : allyfg::SR_IN_W) : 0u;
        sr_cap_h = is_npu_sr_geom ? (sr_is_2x ? allyfg::SR2X_IN_H : allyfg::SR_IN_H) : 0u;
        sr_cap_bytes = sr_cap_w * sr_cap_h * 4u;
        const VkDeviceSize res_buf_sz = sr_is_1440p ? allyfg::SR1440_OUT_BYTES
                                      : (is_npu_sr_geom ? allyfg::SR_OUT_BYTES : 256u);
        sr_res_buf_sz = res_buf_sz;
        for (size_t rb = 0; rb < 2; ++rb) {
            if (!sr_res_bufs[rb].create(d, res_buf_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, true))
                return fail_sr();
            std::memset(sr_res_bufs[rb].mapped, 0, static_cast<size_t>(res_buf_sz));
            sr_res_last_img[rb] = UINT32_MAX;
        }

        sr_npu_cap_ready = false;
        sr_ring_has_unorm = false;
        if (is_npu_sr_geom && ensure_downbox_pipeline()) {
            const VkFormat unorm_fmt = srgb_to_unorm_format(sc_format);
            bool ok = true;
            for (size_t i = 0; i < 2 && ok; ++i) {
                // Storage image MUST be R8G8B8A8_UNORM; downscale_box.comp encodes perceptual sRGB / scRGB Reinhard!
                ok = sr_cap_imgs[i].create(d, sr_cap_w, sr_cap_h, VK_FORMAT_R8G8B8A8_UNORM,
                                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                  && sr_in_stages[i].create(d, sr_cap_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            }
            bool all_ring_unorm = (unorm_fmt != VK_FORMAT_UNDEFINED);
            for (size_t i = 0; i < 3 && ok; ++i) {
                bool created = false;
                if (unorm_fmt != VK_FORMAT_UNDEFINED) {
                    VkFormat fmts[2] = {sc_format, unorm_fmt};
                    VkImageFormatListCreateInfo fl{};
                    fl.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
                    fl.viewFormatCount = 2;
                    fl.pViewFormats = fmts;
                    created = sr_lr_ring[i].create(d, lr_extent.width, lr_extent.height, sc_format,
                                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                                   VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, &fl, 0u,
                                                   VK_SHARING_MODE_EXCLUSIVE, 0u, nullptr, unorm_fmt);
                }
                if (!created) {
                    all_ring_unorm = false;
                    created = sr_lr_ring[i].create(d, lr_extent.width, lr_extent.height, sc_format,
                                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
                }
                if (!created || sr_lr_ring[i].unorm_view == VK_NULL_HANDLE) all_ring_unorm = false;
                ok = created;
            }
            if (ok) {
                sr_ring_has_unorm = all_ring_unorm;
                sr_npu_cap_ready = true;
            } else {
                for (auto& c : sr_cap_imgs)  c.destroy(d);
                for (auto& s : sr_in_stages) s.destroy(d);
                for (auto& r : sr_lr_ring)   r.destroy(d);
            }
        }

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d.CreateSampler(d.device, &sci, nullptr, &sr_sampler) != VK_SUCCESS) return fail_sr();

        VkDescriptorSetLayoutBinding bindings[3] = {};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 3;
        dslci.pBindings = bindings;
        if (d.CreateDescriptorSetLayout(d.device, &dslci, nullptr, &sr_desc_layout) != VK_SUCCESS) return fail_sr();

        const uint32_t n = static_cast<uint32_t>(lr_imgs.size());
        const uint32_t sets_per_rb = n + (sr_npu_cap_ready ? 3u : 0u);
        const uint32_t total_sets = sets_per_rb * 2u;
        VkDescriptorPoolSize psizes[3] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, total_sets},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          total_sets},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         total_sets},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = total_sets;
        dpci.poolSizeCount = 3;
        dpci.pPoolSizes = psizes;
        if (d.CreateDescriptorPool(d.device, &dpci, nullptr, &sr_desc_pool) != VK_SUCCESS) return fail_sr();

        std::vector<VkDescriptorSetLayout> layouts(total_sets, sr_desc_layout);
        std::vector<VkDescriptorSet> all_sets(total_sets, VK_NULL_HANDLE);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = sr_desc_pool;
        dsai.descriptorSetCount = total_sets;
        dsai.pSetLayouts = layouts.data();
        if (d.AllocateDescriptorSets(d.device, &dsai, all_sets.data()) != VK_SUCCESS) return fail_sr();

        sr_lr_has_unorm = !lr_imgs.empty();
        for (const auto& li : lr_imgs) {
            if (li.unorm_view == VK_NULL_HANDLE) { sr_lr_has_unorm = false; break; }
        }

        auto write_sr_set = [&](VkDescriptorSet dst_set, VkImageView lr_view, VkBuffer res_buf) {
            VkDescriptorImageInfo di0{sr_sampler, lr_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo di1{VK_NULL_HANDLE, sr_out_img.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo db2{res_buf, 0, res_buf_sz};
            VkWriteDescriptorSet ws[3] = {};
            ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[0].dstSet = dst_set; ws[0].dstBinding = 0; ws[0].descriptorCount = 1;
            ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[0].pImageInfo = &di0;
            ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[1].dstSet = dst_set; ws[1].dstBinding = 1; ws[1].descriptorCount = 1;
            ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[1].pImageInfo = &di1;
            ws[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[2].dstSet = dst_set; ws[2].dstBinding = 2; ws[2].descriptorCount = 1;
            ws[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[2].pBufferInfo = &db2;
            d.UpdateDescriptorSets(d.device, 3, ws, 0, nullptr);
        };
        for (size_t rb = 0; rb < 2; ++rb) {
            const size_t base = rb * sets_per_rb;
            sr_desc_sets[rb].assign(all_sets.begin() + static_cast<ptrdiff_t>(base),
                                    all_sets.begin() + static_cast<ptrdiff_t>(base + n));
            for (uint32_t i = 0; i < n; ++i) {
                VkImageView v = (sr_lr_has_unorm && lr_imgs[i].unorm_view) ? lr_imgs[i].unorm_view : lr_imgs[i].view;
                write_sr_set(sr_desc_sets[rb][i], v, sr_res_bufs[rb].buf);
            }
            if (sr_npu_cap_ready) {
                for (size_t i = 0; i < 3; ++i) {
                    sr_ring_desc_sets[rb][i] = all_sets[base + n + i];
                    VkImageView v = (sr_ring_has_unorm && sr_lr_ring[i].unorm_view) ? sr_lr_ring[i].unorm_view : sr_lr_ring[i].view;
                    write_sr_set(sr_ring_desc_sets[rb][i], v, sr_res_bufs[rb].buf);
                }
            }
        }

        // Pre-allocate static downscale_box descriptor sets [image_idx][cap_cur] for SR capture
        if (sr_npu_cap_ready) {
            const uint32_t cap_sets_n = n * 2u;
            VkDescriptorPoolSize cps[2] = {
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, cap_sets_n},
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          cap_sets_n},
            };
            VkDescriptorPoolCreateInfo cpdp{};
            cpdp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            cpdp.maxSets = cap_sets_n;
            cpdp.poolSizeCount = 2;
            cpdp.pPoolSizes = cps;
            if (d.CreateDescriptorPool(d.device, &cpdp, nullptr, &sr_cap_box_pool) != VK_SUCCESS) return fail_sr();
            std::vector<VkDescriptorSetLayout> dls(cap_sets_n, downbox_desc_layout);
            std::vector<VkDescriptorSet> csets(cap_sets_n, VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo csai{};
            csai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            csai.descriptorPool = sr_cap_box_pool;
            csai.descriptorSetCount = cap_sets_n;
            csai.pSetLayouts = dls.data();
            if (d.AllocateDescriptorSets(d.device, &csai, csets.data()) != VK_SUCCESS) return fail_sr();
            sr_cap_box_sets.resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                for (size_t c = 0; c < 2; ++c) {
                    VkDescriptorSet ds = csets[i * 2u + c];
                    sr_cap_box_sets[i][c] = ds;
                    VkDescriptorImageInfo d0{downbox_sampler, lr_imgs[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo d1{VK_NULL_HANDLE, sr_cap_imgs[c].view, VK_IMAGE_LAYOUT_GENERAL};
                    VkWriteDescriptorSet ws[2] = {};
                    ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[0].dstSet = ds; ws[0].dstBinding = 0; ws[0].descriptorCount = 1;
                    ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[0].pImageInfo = &d0;
                    ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[1].dstSet = ds; ws[1].dstBinding = 1; ws[1].descriptorCount = 1;
                    ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[1].pImageInfo = &d1;
                    d.UpdateDescriptorSets(d.device, 2, ws, 0, nullptr);
                }
            }
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SrPushConstants)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &sr_desc_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (d.CreatePipelineLayout(d.device, &plci, nullptr, &sr_pipe_layout) != VK_SUCCESS) return fail_sr();

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        if (use_fp16) {
            smci.codeSize = sizeof(allyfg::kSrUpscaleRgba16fSpv);
            smci.pCode = allyfg::kSrUpscaleRgba16fSpv;
        } else {
            smci.codeSize = sizeof(allyfg::kSrUpscaleRgba8Spv);
            smci.pCode = allyfg::kSrUpscaleRgba8Spv;
        }
        if (d.CreateShaderModule(d.device, &smci, nullptr, &sr_shader_mod) != VK_SUCCESS) return fail_sr();

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sr_shader_mod;
        cpci.stage.pName = "main";
        cpci.layout = sr_pipe_layout;
        if (d.CreateComputePipelines(d.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &sr_pipeline) != VK_SUCCESS) return fail_sr();

        VkCommandPoolCreateInfo cmdpci{};
        cmdpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cmdpci.queueFamilyIndex = sr_queue_family;
        if (d.CreateCommandPool(d.device, &cmdpci, nullptr, &sr_cmd_pool) != VK_SUCCESS) return fail_sr();

        std::vector<VkCommandBuffer> all_cbs(n + 2u, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = sr_cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = n + 2u;
        if (d.AllocateCommandBuffers(d.device, &cbai, all_cbs.data()) != VK_SUCCESS) return fail_sr();
        for (VkCommandBuffer cb : all_cbs) {
            if (d.setLoaderData) d.setLoaderData(d.device, cb);
        }
        sr_cmd_bufs.assign(all_cbs.begin(), all_cbs.begin() + n);
        sr_cmd_caps[0] = all_cbs[n + 0];
        sr_cmd_caps[1] = all_cbs[n + 1];

        sr_fences.resize(n, VK_NULL_HANDLE);
        sr_fence_submitted.assign(n, false);
        sr_cap_submitted = {false, false};
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        for (uint32_t i = 0; i < n; ++i) {
            if (d.CreateFence(d.device, &fci, nullptr, &sr_fences[i]) != VK_SUCCESS) return fail_sr();
        }
        for (size_t i = 0; i < 2; ++i) {
            if (d.CreateFence(d.device, &fci, nullptr, &sr_fence_caps[i]) != VK_SUCCESS) return fail_sr();
        }
        VkSemaphoreCreateInfo semci{};
        semci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (auto& s : sr_sem_present) {
            if (d.CreateSemaphore(d.device, &semci, nullptr, &s) != VK_SUCCESS) return fail_sr();
        }

        sr_ready = true;
        std::fprintf(stderr, "[ally-fg-vk] Virtual SR swapchain %ux%u -> %ux%u fmt=%d (%s) ready\n",
                     lr_extent.width, lr_extent.height, extent.width, extent.height,
                     static_cast<int>(sc_format), use_fp16 ? "RGBA16F" : "RGBA8");
        return true;
    }

    VkSemaphore next_sr_present_sem() {
        VkSemaphore s = sr_sem_present[sr_psem_cursor];
        sr_psem_cursor = (sr_psem_cursor + 1) % PSEM_RING;
        return s;
    }

    bool drain_sr_caps() {
        bool hr = false, ok_f = false;
        uint32_t sl = 0;
        bool ok = collect_feeder(hr, ok_f, sl);
        auto& d = *dev;
        for (size_t i = 0; i < 2; ++i) {
            if (!wait_and_reset_fence(d, sr_fence_caps[i], sr_cap_submitted[i])) {
                ok = false;
            }
        }
        sr_frame_seq = 0;
        sr_was_async = false;
        return ok;
    }

    bool init_gpu(uint32_t qf) {
        if (gpu_init_attempted) return gpu_ready && (qf == fg_queue_family);
        gpu_init_attempted = true;
        if (!dev || !sc_fg_ready || !dev->queue_family_supports_graphics_compute(qf)) {
            if (dev && sc_fg_ready) {
                std::fprintf(stderr, "[ally-fg-vk] Present queue family %u lacks graphics+compute; bypassing FG\n", qf);
            }
            return false;
        }
        fg_queue_family = qf;

        auto fail_fg = [&]() -> bool {
            destroy_fg_gpu();
            gpu_init_attempted = true; // don't retry failing allocation every frame
            return false;
        };

        auto& d = *dev;
        const bool srgb = is_srgb_format(sc_format);
        const bool wide = is_wide_or_hdr_format(sc_format);
        const bool use_fp16 = srgb || wide;
        const VkFormat work_fmt = use_fp16 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        // downscale_box.comp encodes perceptual sRGB / scRGB Reinhard into R8G8B8A8_UNORM so BOTH
        // NPU INT8 inputs AND dualpyr_4tap.comp td0/td1 fetches live in the exact same perceptual space!
        if (!ensure_downbox_pipeline()) return fail_fg();

        for (int i = 0; i < 3; ++i) {
            if (!src_imgs[i].create(d, extent.width, extent.height, work_fmt,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                    | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT))
                return fail_fg();
            if (!down_imgs_xv[i].create(d, allyfg::XV_ENC_W, allyfg::XV_ENC_H, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
                return fail_fg();
        }
        if (!out_img.create(d, extent.width, extent.height, work_fmt,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return fail_fg();
        if (!flow_a_xv.create(d, allyfg::XV_OUT_W, allyfg::XV_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!flow_b_xv.create(d, allyfg::XV_OUT_W, allyfg::XV_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!c_logits_xv.create(d, allyfg::XV_OUT_W, allyfg::XV_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!aux_xv.create(d, allyfg::XV_OUT_W, allyfg::XV_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!flow_a_omni.create(d, allyfg::OMNI_OUT_W, allyfg::OMNI_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!flow_b_omni.create(d, allyfg::OMNI_OUT_W, allyfg::OMNI_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!c_logits_omni.create(d, allyfg::OMNI_OUT_W, allyfg::OMNI_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!aux_omni.create(d, allyfg::OMNI_OUT_W, allyfg::OMNI_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!flow_a_omni2x.create(d, allyfg::OMNI2X_OUT_W, allyfg::OMNI2X_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!flow_b_omni2x.create(d, allyfg::OMNI2X_OUT_W, allyfg::OMNI2X_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!c_logits_omni2x.create(d, allyfg::OMNI2X_OUT_W, allyfg::OMNI2X_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();
        if (!aux_omni2x.create(d, allyfg::OMNI2X_OUT_W, allyfg::OMNI2X_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return fail_fg();

        for (size_t i = 0; i < 2; ++i) {
            if (!down_stages[i].create(d, allyfg::MAX_IN_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))
                return fail_fg();
        }
        if (!flow_stage.create(d, allyfg::MAX_OUT_F16_COUNT * sizeof(uint16_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, true))
            return fail_fg();

        // Pre-bind 18 descriptor sets [rb 0..1][lr_slot 0..2][dst_ring 0..2] so sr_upscale.comp writes directly into src_imgs[dst_ring]!
        sr_to_src_ready = false;
        if (virtual_sr && sr_ready && sr_npu_cap_ready && sr_desc_layout && sr_sampler
            && sr_res_bufs[0].buf && sr_res_bufs[1].buf && sr_res_buf_sz > 0) {
            constexpr uint32_t kNumSets = 18u;
            VkDescriptorPoolSize srp[3] = {
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kNumSets},
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          kNumSets},
                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         kNumSets},
            };
            VkDescriptorPoolCreateInfo srpci{};
            srpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            srpci.maxSets = kNumSets;
            srpci.poolSizeCount = 3;
            srpci.pPoolSizes = srp;
            if (d.CreateDescriptorPool(d.device, &srpci, nullptr, &sr_to_src_desc_pool) == VK_SUCCESS) {
                std::array<VkDescriptorSetLayout, kNumSets> sls;
                sls.fill(sr_desc_layout);
                std::array<VkDescriptorSet, kNumSets> sets{};
                VkDescriptorSetAllocateInfo srai{};
                srai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                srai.descriptorPool = sr_to_src_desc_pool;
                srai.descriptorSetCount = kNumSets;
                srai.pSetLayouts = sls.data();
                if (d.AllocateDescriptorSets(d.device, &srai, sets.data()) == VK_SUCCESS) {
                    size_t idx = 0;
                    for (size_t rb = 0; rb < 2; ++rb) {
                        for (size_t lr_i = 0; lr_i < 3; ++lr_i) {
                            VkImageView lrv = (sr_ring_has_unorm && sr_lr_ring[lr_i].unorm_view)
                                            ? sr_lr_ring[lr_i].unorm_view : sr_lr_ring[lr_i].view;
                            for (size_t dst_i = 0; dst_i < 3; ++dst_i) {
                                VkDescriptorSet s = sets[idx++];
                                sr_to_src_desc_sets[rb][lr_i][dst_i] = s;
                                VkDescriptorImageInfo di0{sr_sampler, lrv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                                VkDescriptorImageInfo di1{VK_NULL_HANDLE, src_imgs[dst_i].view, VK_IMAGE_LAYOUT_GENERAL};
                                VkDescriptorBufferInfo db2{sr_res_bufs[rb].buf, 0, sr_res_buf_sz};
                                VkWriteDescriptorSet ws[3] = {};
                                ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                ws[0].dstSet = s; ws[0].dstBinding = 0; ws[0].descriptorCount = 1;
                                ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[0].pImageInfo = &di0;
                                ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                ws[1].dstSet = s; ws[1].dstBinding = 1; ws[1].descriptorCount = 1;
                                ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[1].pImageInfo = &di1;
                                ws[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                ws[2].dstSet = s; ws[2].dstBinding = 2; ws[2].descriptorCount = 1;
                                ws[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ws[2].pBufferInfo = &db2;
                                d.UpdateDescriptorSets(d.device, 3, ws, 0, nullptr);
                            }
                        }
                    }
                    sr_to_src_ready = true;
                }
            }
        }

        // Pre-bind static downscale_box descriptor sets for 512x288 perceptual downscaling
        {
            const uint32_t dsets_n = virtual_sr ? (static_cast<uint32_t>(lr_imgs.size()) * 3u) : 3u;
            VkDescriptorPoolSize dps[2] = {
                {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, dsets_n},
                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          dsets_n},
            };
            VkDescriptorPoolCreateInfo dp_ci{};
            dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            dp_ci.maxSets = dsets_n;
            dp_ci.poolSizeCount = 2;
            dp_ci.pPoolSizes = dps;
            if (d.CreateDescriptorPool(d.device, &dp_ci, nullptr, &fg_down_box_pool) != VK_SUCCESS) return fail_fg();
            std::vector<VkDescriptorSetLayout> dls(dsets_n, downbox_desc_layout);
            fg_down_box_sets.assign(dsets_n, VK_NULL_HANDLE);
            VkDescriptorSetAllocateInfo ds_ai{};
            ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            ds_ai.descriptorPool = fg_down_box_pool;
            ds_ai.descriptorSetCount = dsets_n;
            ds_ai.pSetLayouts = dls.data();
            if (d.AllocateDescriptorSets(d.device, &ds_ai, fg_down_box_sets.data()) != VK_SUCCESS) return fail_fg();
            if (virtual_sr) {
                for (size_t i = 0; i < lr_imgs.size(); ++i) {
                    for (size_t r = 0; r < 3; ++r) {
                        VkDescriptorSet ds = fg_down_box_sets[i * 3u + r];
                        VkDescriptorImageInfo d0{downbox_sampler, lr_imgs[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                        VkDescriptorImageInfo d1{VK_NULL_HANDLE, down_imgs_xv[r].view, VK_IMAGE_LAYOUT_GENERAL};
                        VkWriteDescriptorSet ws[2] = {};
                        ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        ws[0].dstSet = ds; ws[0].dstBinding = 0; ws[0].descriptorCount = 1;
                        ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[0].pImageInfo = &d0;
                        ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        ws[1].dstSet = ds; ws[1].dstBinding = 1; ws[1].descriptorCount = 1;
                        ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[1].pImageInfo = &d1;
                        d.UpdateDescriptorSets(d.device, 2, ws, 0, nullptr);
                    }
                }
            } else {
                for (size_t r = 0; r < 3; ++r) {
                    VkDescriptorSet ds = fg_down_box_sets[r];
                    VkDescriptorImageInfo d0{downbox_sampler, src_imgs[r].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                    VkDescriptorImageInfo d1{VK_NULL_HANDLE, down_imgs_xv[r].view, VK_IMAGE_LAYOUT_GENERAL};
                    VkWriteDescriptorSet ws[2] = {};
                    ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[0].dstSet = ds; ws[0].dstBinding = 0; ws[0].descriptorCount = 1;
                    ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[0].pImageInfo = &d0;
                    ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[1].dstSet = ds; ws[1].dstBinding = 1; ws[1].descriptorCount = 1;
                    ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; ws[1].pImageInfo = &d1;
                    d.UpdateDescriptorSets(d.device, 2, ws, 0, nullptr);
                }
            }
        }

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d.CreateSampler(d.device, &sci, nullptr, &linear_sampler) != VK_SUCCESS) return fail_fg();

        VkDescriptorSetLayoutBinding bindings[9] = {};
        for (uint32_t i = 0; i < 9; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = (i == 7) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 9;
        dslci.pBindings = bindings;
        if (d.CreateDescriptorSetLayout(d.device, &dslci, nullptr, &desc_layout) != VK_SUCCESS) return fail_fg();

        VkDescriptorPoolSize psizes[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = psizes;
        if (d.CreateDescriptorPool(d.device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) return fail_fg();

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &desc_layout;
        if (d.AllocateDescriptorSets(d.device, &dsai, &desc_set) != VK_SUCCESS) return fail_fg();

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConstants);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &desc_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (d.CreatePipelineLayout(d.device, &plci, nullptr, &pipe_layout) != VK_SUCCESS) return fail_fg();

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        if (use_fp16) {
            smci.codeSize = sizeof(allyfg::kDualpyrRgba16fSpv);
            smci.pCode = allyfg::kDualpyrRgba16fSpv;
        } else {
            smci.codeSize = sizeof(allyfg::kDualpyrRgba8Spv);
            smci.pCode = allyfg::kDualpyrRgba8Spv;
        }
        if (d.CreateShaderModule(d.device, &smci, nullptr, &shader_mod) != VK_SUCCESS) return fail_fg();

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = shader_mod;
        cpci.stage.pName = "main";
        cpci.layout = pipe_layout;
        if (d.CreateComputePipelines(d.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) != VK_SUCCESS) return fail_fg();

        VkCommandPoolCreateInfo cmdpci{};
        cmdpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cmdpci.queueFamilyIndex = fg_queue_family;
        if (d.CreateCommandPool(d.device, &cmdpci, nullptr, &cmd_pool) != VK_SUCCESS) return fail_fg();

        VkCommandBuffer cbs[6] = {};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 6;
        if (d.AllocateCommandBuffers(d.device, &cbai, cbs) != VK_SUCCESS) return fail_fg();
        for (VkCommandBuffer cb : cbs) {
            if (d.setLoaderData) d.setLoaderData(d.device, cb);
        }
        cmd_captures[0] = cbs[0];
        cmd_captures[1] = cbs[1];
        cmd_interp[0] = cbs[2];
        cmd_interp[1] = cbs[3];
        cmd_interp[2] = cbs[4];
        cmd_real = cbs[5];

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fg_cap_submitted = {false, false};
        for (size_t i = 0; i < 2; ++i) {
            if (d.CreateFence(d.device, &fci, nullptr, &fence_captures[i]) != VK_SUCCESS) return fail_fg();
        }
        if (d.CreateFence(d.device, &fci, nullptr, &fence_present) != VK_SUCCESS) return fail_fg();

        VkSemaphoreCreateInfo semci{};
        semci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (auto& s : sem_acquire) if (d.CreateSemaphore(d.device, &semci, nullptr, &s) != VK_SUCCESS) return fail_fg();
        for (auto& s : sem_chain)   if (d.CreateSemaphore(d.device, &semci, nullptr, &s) != VK_SUCCESS) return fail_fg();
        for (auto& s : sem_present) if (d.CreateSemaphore(d.device, &semci, nullptr, &s) != VK_SUCCESS) return fail_fg();

        gpu_ready = true;
        std::fprintf(stderr, "[ally-fg-vk] Swapchain %ux%u fmt=%d (%s) sc_imgs=%zu ready\n",
                     extent.width, extent.height, static_cast<int>(sc_format),
                     use_fp16 ? "RGBA16F" : "RGBA8", sc_images.size());
        return true;
    }

    void destroy_sr_gpu(bool destroy_sems = true) {
        stop_feeder();
        if (!dev) return;
        auto& d = *dev;
        // Wait only on our own fences (NEVER vkDeviceWaitIdle, which races concurrent app queues!)
        if (d.WaitForFences) {
            for (size_t i = 0; i < sr_fences.size(); ++i) {
                if (i < sr_fence_submitted.size() && sr_fence_submitted[i] && sr_fences[i]) {
                    (void)d.WaitForFences(d.device, 1, &sr_fences[i], VK_TRUE, UINT64_MAX);
                }
            }
            for (size_t i = 0; i < 2; ++i) {
                if (sr_cap_submitted[i] && sr_fence_caps[i]) {
                    (void)d.WaitForFences(d.device, 1, &sr_fence_caps[i], VK_TRUE, UINT64_MAX);
                }
            }
        }
        if (destroy_sems) {
            for (auto& s : sr_sem_present) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        }
        for (auto& f : sr_fences)      if (f) { d.DestroyFence(d.device, f, nullptr); f = VK_NULL_HANDLE; }
        for (auto& f : sr_fence_caps)  if (f) { d.DestroyFence(d.device, f, nullptr); f = VK_NULL_HANDLE; }
        sr_fences.clear();
        sr_fence_submitted.clear();
        sr_cap_submitted = {false, false};
        sr_cmd_bufs.clear();
        sr_cmd_caps = {};
        if (sr_cmd_pool)     { d.DestroyCommandPool(d.device, sr_cmd_pool, nullptr); sr_cmd_pool = VK_NULL_HANDLE; }
        if (sr_pipeline)     { d.DestroyPipeline(d.device, sr_pipeline, nullptr); sr_pipeline = VK_NULL_HANDLE; }
        if (sr_shader_mod)   { d.DestroyShaderModule(d.device, sr_shader_mod, nullptr); sr_shader_mod = VK_NULL_HANDLE; }
        if (sr_pipe_layout)  { d.DestroyPipelineLayout(d.device, sr_pipe_layout, nullptr); sr_pipe_layout = VK_NULL_HANDLE; }
        if (sr_cap_box_pool) { d.DestroyDescriptorPool(d.device, sr_cap_box_pool, nullptr); sr_cap_box_pool = VK_NULL_HANDLE; }
        sr_cap_box_sets.clear();
        if (sr_desc_pool)    { d.DestroyDescriptorPool(d.device, sr_desc_pool, nullptr); sr_desc_pool = VK_NULL_HANDLE; }
        sr_desc_sets[0].clear();
        sr_desc_sets[1].clear();
        sr_ring_desc_sets = {};
        if (sr_desc_layout)  { d.DestroyDescriptorSetLayout(d.device, sr_desc_layout, nullptr); sr_desc_layout = VK_NULL_HANDLE; }
        if (sr_sampler)      { d.DestroySampler(d.device, sr_sampler, nullptr); sr_sampler = VK_NULL_HANDLE; }
        for (auto& s : sr_in_stages) s.destroy(d);
        for (auto& b : sr_res_bufs)  b.destroy(d);
        sr_res_last_img = {UINT32_MAX, UINT32_MAX};
        sr_res_buf_sz = 0;
        for (auto& r : sr_lr_ring)   r.destroy(d);
        for (auto& c : sr_cap_imgs)  c.destroy(d);
        sr_out_img.destroy(d);
        sr_lr_has_unorm = false;
        sr_ring_has_unorm = false;
        sr_npu_cap_ready = false;
        sr_is_2x = false;
        sr_is_1440p = false;
        sr_cap_w = 0;
        sr_cap_h = 0;
        sr_cap_bytes = 0;
        sr_frame_seq = 0;
        sr_last_img_idx = UINT32_MAX;
        sr_was_async = false;
        prev_want_npu_sr = false;
        sr_ready = false;
        sr_init_attempted = false;
    }

    void feeder_loop() {
        while (true) {
            AsyncNpuJob job{};
            {
                std::unique_lock<std::mutex> lk(feeder_mu);
                feeder_cv.wait(lk, [&]() { return feeder_stop || feeder_has_job; });
                if (feeder_stop && !feeder_has_job) break;
                job = feeder_job;
            }

            bool fence_ok = false;
            bool dev_lost = false;
            if (job.cap_fence != VK_NULL_HANDLE && dev && dev->WaitForFences) {
                VkResult wr = dev->WaitForFences(dev->device, 1, &job.cap_fence, VK_TRUE, 2000ULL * 1000 * 1000);
                if (wr == VK_SUCCESS) {
                    fence_ok = true;
                } else if (wr == VK_ERROR_DEVICE_LOST) {
                    dev_lost = true;
                }
            }

            bool resp_ok = false;
            if (fence_ok && ipc) {
                auto* shm = ipc->shm();
                if (shm && job.shm_slot < allyfg::SHM_SLOTS) {
                    if (job.is_sr_only) {
                        if (job.sr_src) {
                            auto& sslot = shm->sr_slots[job.shm_slot];
                            sslot.seq = job.seq;
                            sslot.gen = job.gen;
                            sslot.flags = job.is_1440p ? allyfg::FLAG_SR_TARGET_1440P : 0u;
                            sslot.in_w = job.sr_cap_w;
                            sslot.in_h = job.sr_cap_h;
                            std::memcpy(sslot.in_pixels, job.sr_src, job.sr_cap_bytes);
                        }
                    } else {
                        auto& fslot = shm->slots[job.shm_slot];
                        fslot.seq = job.seq;
                        fslot.gen = job.gen;
                        fslot.flags = 0;
                        fslot.model_id = allyfg::MODEL_XDNA_VFI;
                        fslot.in_w = job.req_in_w;
                        fslot.in_h = job.req_in_h;
                        if (job.copy_down && job.down_src) {
                            std::memcpy(fslot.in_pixels, job.down_src, job.req_in_bytes);
                        }
                        if (job.is_sr_fg && job.sr_src) {
                            auto& sslot = shm->sr_slots[job.shm_slot];
                            sslot.seq = job.seq;
                            sslot.gen = job.gen;
                            sslot.flags = job.is_1440p ? allyfg::FLAG_SR_TARGET_1440P : 0u;
                            sslot.in_w = job.sr_cap_w;
                            sslot.in_h = job.sr_cap_h;
                            std::memcpy(sslot.in_pixels, job.sr_src, job.sr_cap_bytes);
                        }
                    }
                    if (ipc->send_req(job.req, job.is_2x, job.is_1440p)) {
                        allyfg::IpcResp resp{};
                        if (ipc->wait_resp(resp, 350)) {
                            resp_ok = true;
                        }
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(feeder_mu);
                feeder_has_job = false;
                feeder_has_result = true;
                feeder_resp_ok = resp_ok;
                feeder_dev_lost = dev_lost;
                feeder_fence_signaled = fence_ok;
                feeder_result_is_sr_only = job.is_sr_only;
                feeder_result_slot = job.shm_slot;
                feeder_result_cap = job.cap_idx;
            }
            feeder_cv.notify_all();
        }
    }

    bool is_feeder_busy() {
        if (!feeder_running) return false;
        std::lock_guard<std::mutex> lk(feeder_mu);
        return feeder_has_job;
    }

    // Must ONLY be called when feeder_thread is idle (not executing a job)!
    void refresh_ipc_snapshot() {
        if (!ipc || !ipc->is_connected()) {
            ipc_cached_connected = false;
            ipc_cached_epoch = 0;
            ipc_cached_caps = 0;
            ipc_cached_loaded = 0;
            return;
        }
        auto* s = ipc->shm();
        ipc_cached_connected = (s != nullptr);
        ipc_cached_epoch = ipc->connect_epoch();
        ipc_cached_caps = s ? s->has_sr_model : 0u;
        ipc_cached_loaded = s ? __atomic_load_n(&s->loaded_models, __ATOMIC_ACQUIRE) : 0u;
    }

    void ensure_feeder_started() {
        if (feeder_running) return;
        feeder_stop = false;
        feeder_has_job = false;
        feeder_has_result = false;
        feeder_running = true;
        feeder_thread = std::thread(&SwapchainState::feeder_loop, this);
    }

    // Waits for any in-flight feeder job and resets its signaled capture fence on the main thread.
    // Returns false only on VK_ERROR_DEVICE_LOST.
    bool collect_feeder(bool& out_has_res, bool& out_resp_ok, uint32_t& out_slot) {
        out_has_res = false;
        out_resp_ok = false;
        out_slot = 0;
        if (!feeder_running) {
            refresh_ipc_snapshot();
            return true;
        }
        bool dev_lost = false;
        bool fence_sig = false;
        bool res_is_sr_only = false;
        uint32_t cap_c = 0;
        {
            std::unique_lock<std::mutex> lk(feeder_mu);
            feeder_cv.wait(lk, [&]() { return !feeder_has_job; });
            if (feeder_has_result) {
                out_has_res = true;
                out_resp_ok = feeder_resp_ok;
                out_slot = feeder_result_slot;
                cap_c = feeder_result_cap;
                fence_sig = feeder_fence_signaled;
                dev_lost = feeder_dev_lost;
                res_is_sr_only = feeder_result_is_sr_only;
                feeder_has_result = false;
                feeder_dev_lost = false;
                feeder_fence_signaled = false;
                feeder_result_is_sr_only = false;
            }
        }
        refresh_ipc_snapshot();
        if (dev_lost) return false;
        if (out_has_res && cap_c < 2 && dev) {
            VkFence& f_ref = res_is_sr_only ? sr_fence_caps[cap_c] : fence_captures[cap_c];
            bool& sub_ref  = res_is_sr_only ? sr_cap_submitted[cap_c] : fg_cap_submitted[cap_c];
            if (f_ref) {
                if (fence_sig) {
                    dev->ResetFences(dev->device, 1, &f_ref);
                    sub_ref = false;
                } else if (!wait_and_reset_fence(*dev, f_ref, sub_ref)) {
                    return false;
                }
            }
        }
        return true;
    }

    bool drain_feeder_and_caps() {
        bool hr = false, ok = false;
        uint32_t sl = 0;
        bool res = collect_feeder(hr, ok, sl);
        if (dev) {
            for (size_t i = 0; i < 2; ++i) {
                if (!wait_and_reset_fence(*dev, fence_captures[i], fg_cap_submitted[i])) {
                    res = false;
                }
            }
        }
        return res;
    }

    void stop_feeder() {
        if (!feeder_running) return;
        {
            std::lock_guard<std::mutex> lk(feeder_mu);
            feeder_stop = true;
        }
        feeder_cv.notify_all();
        if (feeder_thread.joinable()) feeder_thread.join();
        feeder_running = false;
        feeder_stop = false;
        feeder_has_job = false;
        feeder_has_result = false;
        feeder_dev_lost = false;
        feeder_fence_signaled = false;
        feeder_result_is_sr_only = false;
    }

    void pacer_loop() {
        while (true) {
            PacedPresentItem item{};
            {
                std::unique_lock<std::mutex> lk(pacer_mu);
                pacer_cv.wait(lk, [&]() { return pacer_stop || !pacer_queue.empty(); });
                if (pacer_stop && pacer_queue.empty()) break;
                item = pacer_queue.front();
                if (!pacer_flush_now && !pacer_stop) {
                    pacer_cv.wait_until(lk, item.target_tp, [&]() { return pacer_stop || pacer_flush_now; });
                }
                pacer_queue.pop_front();
                if (pacer_queue.empty()) pacer_flush_now = false;
                pacer_presenting = true;
                pacer_active_queue = item.queue;
            }

            // Reconstruct deep-copied pNext chain strictly on this thread's stack (zero caller stack pointers!)
            VkSwapchainPresentFenceInfoEXT p_fence{};
            VkSwapchainPresentModeInfoEXT  p_mode{};
            VkPresentIdKHR                 p_id{};
            VkDeviceGroupPresentInfoKHR    p_dg{};
            VkBaseOutStructure* head = nullptr;
            auto push_node = [&](VkBaseOutStructure* n) {
                n->pNext = head;
                head = n;
            };
            if (item.has_dg) {
                p_dg.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR;
                p_dg.swapchainCount = 1;
                p_dg.pDeviceMasks = &item.dg_mask;
                p_dg.mode = item.dg_mode;
                push_node(reinterpret_cast<VkBaseOutStructure*>(&p_dg));
            }
            if (item.has_id) {
                p_id.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
                p_id.swapchainCount = 1;
                p_id.pPresentIds = &item.present_id;
                push_node(reinterpret_cast<VkBaseOutStructure*>(&p_id));
            }
            if (item.has_mode) {
                p_mode.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT;
                p_mode.swapchainCount = 1;
                p_mode.pPresentModes = &item.mode;
                push_node(reinterpret_cast<VkBaseOutStructure*>(&p_mode));
            }
            if (item.has_fence) {
                p_fence.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT;
                p_fence.swapchainCount = 1;
                p_fence.pFences = &item.fence;
                push_node(reinterpret_cast<VkBaseOutStructure*>(&p_fence));
            }

            VkSemaphore wsems[2];
            uint32_t wcnt = 0;
            if (item.wait_sem)  wsems[wcnt++] = item.wait_sem;
            if (item.wait_sem2) wsems[wcnt++] = item.wait_sem2;

            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.pNext = head;
            pi.waitSemaphoreCount = wcnt;
            pi.pWaitSemaphores = (wcnt > 0) ? wsems : nullptr;
            pi.swapchainCount = 1;
            pi.pSwapchains = &swapchain;
            pi.pImageIndices = &item.img_idx;

            VkResult raw_pr = VK_ERROR_DEVICE_LOST;
            if (dev) {
                raw_pr = dev->locked_queue_present(item.queue, &pi);
            }
            VkResult norm_pr = is_synthetic_virtual_sr_mismatch(raw_pr, /*from_pacer=*/true, /*force_probe=*/item.has_fence)
                             ? VK_SUCCESS : raw_pr;
            bool record_bad_sem = false;
            bool record_bad_sem2 = false;
            if (norm_pr < 0) {
                if (norm_pr != VK_ERROR_DEVICE_LOST && dev) {
                    (void)dev->locked_queue_wait_idle(item.queue);
                    record_bad_sem = (item.psem_slot < sem_present.size());
                    record_bad_sem2 = (item.psem_slot2 < sem_present.size());
                    // Downstream vkQueuePresentKHR already owns item.fence — never double-submit it!
                }
            } else {
                pacer_presented_cnt.fetch_add(1u, std::memory_order_relaxed);
            }

            {
                std::lock_guard<std::mutex> lk(pacer_mu);
                if (norm_pr < 0 && (pacer_last_err >= 0 || norm_pr == VK_ERROR_DEVICE_LOST)) {
                    pacer_last_err = norm_pr;
                }
                if (record_bad_sem) {
                    pacer_bad_sem_slots.push_back(item.psem_slot);
                }
                if (record_bad_sem2) {
                    pacer_bad_sem_slots.push_back(item.psem_slot2);
                }
                pacer_presenting = false;
                pacer_active_queue = VK_NULL_HANDLE;
            }
            pacer_done_cv.notify_all();
        }
    }

    void ensure_pacer_started() {
        std::lock_guard<std::mutex> lk(pacer_mu);
        if (pacer_running) return;
        pacer_stop = false;
        pacer_flush_now = false;
        pacer_presenting = false;
        pacer_active_queue = VK_NULL_HANDLE;
        pacer_last_err = VK_SUCCESS;
        pacer_running = true;
        pacer_thread = std::thread(&SwapchainState::pacer_loop, this);
    }

    // Waits for queued paced presents to finish (if flush_now=true, wakes immediately without sleeping).
    // Safe to call from QueueWaitIdle/DeviceWaitIdle/CreateSwapchainKHR (without holding st->mu) when recreate_sems=false!
    VkResult drain_pacer(bool flush_now, bool recreate_sems = true, VkQueue filter_queue = VK_NULL_HANDLE) {
        VkResult err = VK_SUCCESS;
        std::vector<size_t> bad_slots;
        {
            std::unique_lock<std::mutex> lk(pacer_mu);
            auto has_matching = [&]() -> bool {
                if (filter_queue == VK_NULL_HANDLE) {
                    return !pacer_queue.empty() || pacer_presenting;
                }
                if (pacer_presenting && pacer_active_queue == filter_queue) return true;
                for (const auto& it : pacer_queue) {
                    if (it.queue == filter_queue) return true;
                }
                return false;
            };
            if (pacer_running || has_matching()) {
                if (has_matching()) {
                    if (flush_now && !pacer_queue.empty()) {
                        pacer_flush_now = true;
                        pacer_cv.notify_all();
                    }
                    pacer_done_cv.wait(lk, [&]() { return !has_matching(); });
                    if (flush_now && pacer_queue.empty()) pacer_flush_now = false;
                }
            }
            err = pacer_last_err;
            if (recreate_sems) {
                pacer_last_err = VK_SUCCESS;
                bad_slots.swap(pacer_bad_sem_slots);
            }
        }
        if (recreate_sems && dev && err != VK_ERROR_DEVICE_LOST) {
            for (size_t s : bad_slots) {
                if (s < sem_present.size() && !retire_and_replace_wsi_sem(*dev, sem_present[s])) {
                    usable = false;
                }
            }
        }
        return err;
    }

    void stop_pacer() {
        std::thread to_join;
        {
            std::unique_lock<std::mutex> lk(pacer_mu);
            if (!pacer_running) return;
            pacer_flush_now = true;
            pacer_cv.notify_all();
            pacer_done_cv.wait(lk, [&]() { return pacer_queue.empty() && !pacer_presenting; });
            pacer_stop = true;
            pacer_running = false;
            to_join = std::move(pacer_thread);
        }
        pacer_cv.notify_all();
        if (to_join.joinable()) to_join.join();
        {
            std::lock_guard<std::mutex> lk(pacer_mu);
            pacer_stop = false;
            pacer_flush_now = false;
            pacer_presenting = false;
            pacer_active_queue = VK_NULL_HANDLE;
            pacer_queue.clear();
            pacer_bad_sem_slots.clear();
            pacer_last_err = VK_SUCCESS;
        }
    }

    void destroy_fg_gpu(bool destroy_sems = true) {
        stop_pacer();
        stop_feeder();
        if (!dev) return;
        auto& d = *dev;
        if (d.WaitForFences) {
            if (present_fence_submitted && fence_present) {
                (void)d.WaitForFences(d.device, 1, &fence_present, VK_TRUE, UINT64_MAX);
                present_fence_submitted = false;
            }
            for (size_t i = 0; i < 2; ++i) {
                if (fg_cap_submitted[i] && fence_captures[i]) {
                    (void)d.WaitForFences(d.device, 1, &fence_captures[i], VK_TRUE, UINT64_MAX);
                    fg_cap_submitted[i] = false;
                }
            }
            // Wait AND reset sr_fence_caps[0] before freeing sr_to_src_desc_pool & src_imgs[0..2]
            // so if init_gpu() fails and falls back to present_sr_only(), sr_fence_caps[0] stays unsignaled!
            if (sr_cap_submitted[0] && sr_fence_caps[0]) {
                (void)wait_and_reset_fence(d, sr_fence_caps[0], sr_cap_submitted[0]);
            }
        }
        if (destroy_sems) {
            for (auto& s : sem_present) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
            for (auto& s : sem_acquire) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        }
        for (auto& s : sem_chain) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        if (fence_present) { d.DestroyFence(d.device, fence_present, nullptr); fence_present = VK_NULL_HANDLE; }
        for (auto& f : fence_captures) if (f) { d.DestroyFence(d.device, f, nullptr); f = VK_NULL_HANDLE; }
        fg_cap_submitted = {false, false};
        cmd_captures = {};
        if (cmd_pool)      { d.DestroyCommandPool(d.device, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
        if (pipeline)      { d.DestroyPipeline(d.device, pipeline, nullptr); pipeline = VK_NULL_HANDLE; }
        if (shader_mod)    { d.DestroyShaderModule(d.device, shader_mod, nullptr); shader_mod = VK_NULL_HANDLE; }
        if (pipe_layout)   { d.DestroyPipelineLayout(d.device, pipe_layout, nullptr); pipe_layout = VK_NULL_HANDLE; }
        if (fg_down_box_pool) { d.DestroyDescriptorPool(d.device, fg_down_box_pool, nullptr); fg_down_box_pool = VK_NULL_HANDLE; }
        fg_down_box_sets.clear();
        if (sr_to_src_desc_pool) { d.DestroyDescriptorPool(d.device, sr_to_src_desc_pool, nullptr); sr_to_src_desc_pool = VK_NULL_HANDLE; }
        sr_to_src_desc_sets = {};
        sr_to_src_ready = false;
        if (desc_pool)     { d.DestroyDescriptorPool(d.device, desc_pool, nullptr); desc_pool = VK_NULL_HANDLE; }
        if (desc_layout)   { d.DestroyDescriptorSetLayout(d.device, desc_layout, nullptr); desc_layout = VK_NULL_HANDLE; }
        if (linear_sampler){ d.DestroySampler(d.device, linear_sampler, nullptr); linear_sampler = VK_NULL_HANDLE; }

        flow_stage.destroy(d);
        for (auto& ds : down_stages) ds.destroy(d);
        aux_omni2x.destroy(d);
        c_logits_omni2x.destroy(d);
        flow_b_omni2x.destroy(d);
        flow_a_omni2x.destroy(d);
        aux_omni.destroy(d);
        c_logits_omni.destroy(d);
        flow_b_omni.destroy(d);
        flow_a_omni.destroy(d);
        aux_xv.destroy(d);
        c_logits_xv.destroy(d);
        flow_b_xv.destroy(d);
        flow_a_xv.destroy(d);
        out_img.destroy(d);
        for (auto& img : down_imgs_xv) img.destroy(d);
        for (auto& img : src_imgs)  img.destroy(d);

        gpu_ready = false;
        gpu_init_attempted = false;
    }

    void destroy_deferred_sems(DeviceData& d) {
        for (auto& s : sr_sem_present)   if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        for (auto& s : sem_present)      if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        for (auto& s : sem_acquire)      if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        for (auto& s : retired_wsi_sems) if (s) { d.DestroySemaphore(d.device, s, nullptr); }
        retired_wsi_sems.clear();
    }

    void sync_touch_scale(bool active_sr) {
        if (!ipc || !ipc->is_connected()) return;
        if (active_sr && virtual_sr && x11_display_num >= 1u) {
            if (!touch_scale_sent || touch_scale_epoch != ipc->connect_epoch()) {
                if (ipc->send_virtual_sr(lr_extent.width, lr_extent.height, extent.width, extent.height, x11_display_num)) {
                    touch_scale_sent = true;
                    touch_scale_epoch = ipc->connect_epoch();
                }
            }
        } else if (touch_scale_sent) {
            (void)ipc->send_virtual_sr(0, 0, 0, 0, 0);
            touch_scale_sent = false;
        }
    }

    void destroy_gpu(bool defer_wsi_sems = false) {
        stop_pacer();
        stop_feeder();
        if (!dev) return;
        auto& d = *dev;
        if (touch_scale_sent && ipc && ipc->is_connected()) {
            (void)ipc->send_virtual_sr(0, 0, 0, 0, 0);
            touch_scale_sent = false;
        }
        if (gpu_init_attempted) destroy_fg_gpu(!defer_wsi_sems);
        if (sr_init_attempted) destroy_sr_gpu(!defer_wsi_sems);
        if (!defer_wsi_sems) destroy_deferred_sems(d);
        destroy_downbox_pipeline();
        for (auto& img : lr_imgs) img.destroy(d);
        lr_imgs.clear();
        virtual_sr = false;
        if (ipc) ipc->disconnect();
    }

    VkSemaphore next_present_sem() {
        VkSemaphore s = sem_present[psem_cursor];
        psem_cursor = (psem_cursor + 1) % PSEM_RING;
        return s;
    }

    void update_descriptors(size_t slot_a, size_t slot_b, uint32_t out_model_id) {
        auto& d = *dev;
        const bool is_omni2x = (out_model_id == allyfg::MODEL_XDNA_OMNI_2X);
        const bool is_omni   = (out_model_id == allyfg::MODEL_XDNA_OMNI || out_model_id == allyfg::MODEL_XDNA_OMNI_1440P);
        VkImageView va = is_omni2x ? flow_a_omni2x.view   : (is_omni ? flow_a_omni.view   : flow_a_xv.view);
        VkImageView vb = is_omni2x ? flow_b_omni2x.view   : (is_omni ? flow_b_omni.view   : flow_b_xv.view);
        VkImageView vc = is_omni2x ? c_logits_omni2x.view : (is_omni ? c_logits_omni.view : c_logits_xv.view);
        VkImageView vx = is_omni2x ? aux_omni2x.view      : (is_omni ? aux_omni.view      : aux_xv.view);
        VkDescriptorImageInfo imgs[9] = {};
        imgs[0] = {linear_sampler, src_imgs[slot_a].view,     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[1] = {linear_sampler, src_imgs[slot_b].view,     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[2] = {linear_sampler, va,                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[3] = {linear_sampler, vb,                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[4] = {linear_sampler, vc,                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[5] = {linear_sampler, down_imgs_xv[slot_b].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[6] = {linear_sampler, down_imgs_xv[slot_a].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[7] = {VK_NULL_HANDLE, out_img.view,              VK_IMAGE_LAYOUT_GENERAL};
        imgs[8] = {linear_sampler, vx,                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        VkWriteDescriptorSet writes[9] = {};
        for (uint32_t i = 0; i < 9; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i == 7) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &imgs[i];
        }
        d.UpdateDescriptorSets(d.device, 9, writes, 0, nullptr);
    }

    VkResult present(VkQueue queue, uint32_t qf, const VkPresentInfoKHR* orig_info, uint32_t image_idx,
                     bool* out_wait_sems_consumed = nullptr) {
        if (out_wait_sems_consumed) *out_wait_sems_consumed = false;
        std::lock_guard<std::mutex> slk(mu);
        if (!dev) return VK_ERROR_DEVICE_LOST;
        auto& d = *dev;
        auto mark_wait_consumed = [&]() {
            if (out_wait_sems_consumed) *out_wait_sems_consumed = true;
        };
        auto passthrough_orig = [&](bool force_recreate) -> VkResult {
            VkResult raw = d.locked_queue_present(queue, orig_info);
            VkResult norm = is_synthetic_virtual_sr_mismatch(raw) ? VK_SUCCESS : raw;
            if (norm >= 0) mark_wait_consumed();
            return filter_wsi_result(norm, force_recreate, orig_info->pNext);
        };
        if (has_dynamic_present_mode_pnext(orig_info->pNext)) {
            game_used_dynamic_present_mode = true;
        }
        if (!usable || ((virtual_sr || sc_fg_ready) && image_idx >= sc_images.size())) {
            (void)drain_pacer(/*flush_now=*/true);
            if (virtual_sr) {
                // Never present UNDEFINED sc_images directly when virtual_sr swapchain is unusable
                if (signal_present_fences(d, queue, orig_info, false, false)) mark_wait_consumed();
                return VK_ERROR_OUT_OF_DATE_KHR;
            }
            return passthrough_orig(false);
        }

        // Poll config live (throttled to 150ms so steady-state frames avoid per-frame stat() syscalls)
        bool cfg_changed = cfg_watch.poll_reload_throttled(150);
        if (cfg_changed) {
            live_recreate_sent = false;
            recreate_retry_frames = 0;
            recreate_retry_count = 0;
        }
        const allyfg::Config cfg = cfg_watch.get();

        // Update FPS counters (including frames presented by the paced presenter thread)
        fps_real_cnt++;
        fps_out_cnt += pacer_presented_cnt.exchange(0u, std::memory_order_relaxed);
        auto now = Clock::now();
        double dt = std::chrono::duration<double>(now - fps_t0).count();
        if (dt >= 0.5) {
            est_real_fps = static_cast<float>(fps_real_cnt / dt);
            est_out_fps  = static_cast<float>(fps_out_cnt / dt);
            fps_real_cnt = 0;
            fps_out_cnt = 0;
            fps_t0 = now;
        }

        // If Virtual SR was deferred because Gamescope XWayland bypass was transiently unavailable
        // (flip: false), periodically re-check so we automatically upgrade back to 1080p Virtual SR
        // once bypass becomes available and any cooldown has elapsed.
        if (sr_deferred_non_bypass && !sr_bypass_ready && cfg.upscale_enabled && !d.is_sr_nonbypass_cooldown(surface)) {
            if (!gamescope_x11_surface || probe_gamescope_bypass_throttled()) {
                sr_bypass_ready = true;
                live_recreate_sent = false;
                recreate_retry_frames = 0;
            }
        }

        // Check if live Upscaling, FrameGen, or PresentMode toggle requires a clean swapchain recreate
        const VkExtent2D desired_hr = cfg.upscale_enabled
            ? compute_upscale_target(lr_extent, cfg.upscale_target, max_image_extent)
            : lr_extent;
        const bool want_virtual = cfg.upscale_enabled && !sr_create_failed && !d.is_sr_disabled(surface)
            && (!sr_deferred_non_bypass || sr_bypass_ready)
            && (desired_hr.width > lr_extent.width && desired_hr.height > lr_extent.height);
        const bool need_sr_recreate = (want_virtual != virtual_sr)
            || (virtual_sr && (desired_hr.width != extent.width || desired_hr.height != extent.height))
            || force_recreate_nonbypass.load(std::memory_order_acquire);
        const VkExtent2D eff_ext = want_virtual ? desired_hr : lr_extent;
        const bool need_fg_recreate = cfg.enabled && !sc_fg_ready && !fg_create_failed
            && (eff_ext.width >= allyfg::MAX_ENC_W && eff_ext.height >= allyfg::MAX_ENC_H)
            && d.queue_family_supports_graphics_compute(qf);
        const bool need_pm_recreate = (sc_fg_ready && fifo_mode_allowed && cfg.present_mode != prev_present_mode)
            || (!cfg.enabled && sc_forced_fifo && orig_present_mode != VK_PRESENT_MODE_FIFO_KHR);
        const bool want_recreate_any = need_sr_recreate || need_fg_recreate || need_pm_recreate;
        if (live_recreate_sent && want_recreate_any && recreate_retry_count < 3u) {
            // Bounded retry if an engine ignored a single VK_SUBOPTIMAL_KHR (never loops back-to-back)
            if (++recreate_retry_frames >= 180u) {
                live_recreate_sent = false;
                recreate_retry_frames = 0;
                recreate_retry_count++;
            }
        }
        const bool need_recreate = !live_recreate_sent && want_recreate_any;
        if (need_recreate) {
            live_recreate_sent = true;
            std::fprintf(stderr, "[ally-fg-vk] Requesting swapchain recreate (sr=%s fg=%s pm=%d %ux%u -> %ux%u deferred_nb=%d force_nb=%d)\n",
                         want_virtual ? "ON" : "OFF", cfg.enabled ? "ON" : "OFF",
                         static_cast<int>(cfg.present_mode),
                         lr_extent.width, lr_extent.height, desired_hr.width, desired_hr.height,
                         sr_deferred_non_bypass ? 1 : 0,
                         force_recreate_nonbypass.load(std::memory_order_relaxed) ? 1 : 0);
        }

        // Helper: submit SR compute upscale (with optional NPU residual in 1-frame async or sync mode) and present
        auto present_sr_only = [&]() -> VkResult {
            if (!init_sr_gpu(qf)) {
                fps_out_cnt++;
                d.mark_sr_disabled(surface);
                if (virtual_sr) {
                    sr_create_failed = true;
                    live_recreate_sent = true;
                    // Never present UNDEFINED sc_images when virtual_sr init failed; force clean recreate
                    if (signal_present_fences(d, queue, orig_info, false, false)) mark_wait_consumed();
                    return VK_ERROR_OUT_OF_DATE_KHR;
                }
                return passthrough_orig(need_recreate);
            }
            if (!wait_and_reset_fence_ref(d, sr_fences[image_idx], sr_fence_submitted, image_idx)) {
                return VK_ERROR_DEVICE_LOST;
            }

            const bool sc_is_srgb  = is_srgb_format(sc_format);
            const bool sc_is_scrgb = (sc_format == VK_FORMAT_R16G16B16A16_SFLOAT);
            bool has_npu_res = false;
            bool use_ring_prev = false;
            bool consumed_wait_sems = false;
            bool pending_sr_feeder = false;
            AsyncNpuJob sr_job{};
            size_t ring_prev_idx = 0;
            size_t active_rb = 0;

            const bool sr_feeder_busy = is_feeder_busy();
            if (!sr_feeder_busy) {
                if (ipc) (void)ipc->ensure_connected();
                refresh_ipc_snapshot();
                if (virtual_sr && x11_display_num >= 1u && ipc && ipc->is_connected()
                    && !ipc->has_sr_in_flight() && !ipc->has_in_flight()) {
                    sync_touch_scale(true);
                }
            }
            const bool has_sr_for_res = ipc_cached_connected
                && (sr_is_1440p ? ((ipc_cached_caps & allyfg::CAP_SR_OMNI_1440P) != 0u)
                                : (sr_is_2x ? ((ipc_cached_caps & allyfg::CAP_SR_OMNI_2X) != 0u)
                                            : (((ipc_cached_caps & allyfg::CAP_SR_OMNI) != 0u)
                                               || ((ipc_cached_caps & allyfg::CAP_SR_TSR) != 0u))));
            const size_t sr_copy_bytes = sr_is_1440p ? allyfg::SR1440_OUT_BYTES : allyfg::SR_OUT_BYTES;
            const bool want_npu_sr = cfg.upscale_npu && sr_npu_cap_ready && !need_recreate && has_sr_for_res;
            if (want_npu_sr && ipc_cached_epoch != last_ipc_epoch) {
                if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
                last_ipc_epoch = ipc_cached_epoch;
                frame_seq = 0;
                has_prev_frame = false;
            }

            if (want_npu_sr && cfg.async_npu) {
                // Zero-drain 1-frame-lag async SR via background feeder_thread + double-buffered sr_res_bufs[2]:
                //   1. Submit frame sk's box-downscale capture + LR ring copy immediately (NO WaitForFences!).
                //   2. Collect frame sk-1's already-finished NPU residual from feeder_thread -> sr_res_bufs[rb].
                //   3. Shade sr_lr_ring[(sk-1)%3] + sr_res_bufs[rb] (zero sr_last_img_idx drain!).
                //   4. Present and kick feeder_thread(sk) so NPU(sk) runs in parallel with game render(sk+1)!
                if (!sr_was_async) {
                    if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
                    if (ipc && ipc->has_sr_in_flight()) {
                        (void)ipc->send_sr_reset(est_real_fps, est_out_fps, false);
                    }
                    sr_was_async = true;
                }
                const uint64_t sk = sr_frame_seq;
                const size_t cap_cur = static_cast<size_t>(sk % 2);
                const size_t lr_cur  = static_cast<size_t>(sk % 3);
                const size_t lr_disp = (sk >= 1) ? static_cast<size_t>((sk - 1) % 3) : lr_cur;
                const uint32_t curr_sr_slot = static_cast<uint32_t>(sk % allyfg::SHM_SLOTS);
                active_rb = static_cast<size_t>(sk & 1u);

                // Wait on cap_cur only if it wasn't already retired by sk-1's collect_feeder
                if (!wait_and_reset_fence(d, sr_fence_caps[cap_cur], sr_cap_submitted[cap_cur])) {
                    return VK_ERROR_DEVICE_LOST;
                }

                // Step 1: Queue frame sk's anti-aliased 4x4 box-downscale capture + LR ring copy
                VkCommandBuffer cap_cb = sr_cmd_caps[cap_cur];
                d.ResetCommandBuffer(cap_cb, 0);
                VkCommandBufferBeginInfo cap_bi{};
                cap_bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cap_bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                d.BeginCommandBuffer(cap_cb, &cap_bi);

                VkImageMemoryBarrier bc_in[3] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    mk_barrier(sr_cap_imgs[cap_cur].image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                    mk_barrier(sr_lr_ring[lr_cur].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 3u, bc_in);

                record_downscale_box(cap_cb, sr_cap_box_sets[image_idx][cap_cur],
                                     lr_extent.width, lr_extent.height, sr_cap_w, sr_cap_h);

                VkImageMemoryBarrier bc_mid[2] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(sr_cap_imgs[cap_cur].image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                };
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2u, bc_mid);

                VkImageBlit lr_blit{};
                lr_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                lr_blit.srcOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
                lr_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                lr_blit.dstOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
                d.CmdBlitImage(cap_cb, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               sr_lr_ring[lr_cur].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &lr_blit, VK_FILTER_NEAREST);

                VkBufferImageCopy sbic{};
                sbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                sbic.imageExtent = {sr_cap_w, sr_cap_h, 1};
                d.CmdCopyImageToBuffer(cap_cb, sr_cap_imgs[cap_cur].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       sr_in_stages[cap_cur].buf, 1, &sbic);

                VkImageMemoryBarrier bc_out[2] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_TRANSFER_READ_BIT, 0,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
                    mk_barrier(sr_lr_ring[lr_cur].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                };
                VkBufferMemoryBarrier bb_out = mk_buf_readback_barrier(sr_in_stages[cap_cur].buf, sr_cap_bytes);
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, 1u, &bb_out, 2u, bc_out);
                d.EndCommandBuffer(cap_cb);

                std::vector<VkPipelineStageFlags> cap_w(orig_info->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                VkSubmitInfo sub_cap{};
                sub_cap.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                sub_cap.waitSemaphoreCount = orig_info->waitSemaphoreCount;
                sub_cap.pWaitSemaphores = orig_info->pWaitSemaphores;
                sub_cap.pWaitDstStageMask = cap_w.data();
                sub_cap.commandBufferCount = 1;
                sub_cap.pCommandBuffers = &cap_cb;
                if (d.locked_queue_submit(queue, 1, &sub_cap, sr_fence_caps[cap_cur]) == VK_SUCCESS) {
                    consumed_wait_sems = true;
                    mark_wait_consumed();
                    sr_cap_submitted[cap_cur] = true;
                    use_ring_prev = true;
                    ring_prev_idx = lr_disp;

                    // Step 2: Collect frame sk-1's finished NPU residual from feeder_thread
                    bool f_got = false, f_ok = false;
                    uint32_t f_slot = 0;
                    if (!collect_feeder(f_got, f_ok, f_slot)) {
                        return VK_ERROR_DEVICE_LOST;
                    }
                    if (virtual_sr && x11_display_num >= 1u && ipc && ipc->is_connected()
                        && (!touch_scale_sent || touch_scale_epoch != ipc->connect_epoch())
                        && !ipc->has_sr_in_flight() && !ipc->has_in_flight()) {
                        sync_touch_scale(true);
                    }
                    auto* shm = ipc ? ipc->shm() : nullptr;
                    if (sk >= 1 && f_got && f_ok && shm && f_slot < allyfg::SHM_SLOTS) {
                        const auto& prev_s = shm->sr_slots[f_slot];
                        if (prev_s.ready && prev_s.status == 0) {
                            // Wait ONLY on the 2-frames-old pass that last read sr_res_bufs[active_rb] (never sr_last_img_idx!)
                            if (sr_res_last_img[active_rb] < sr_fences.size()) {
                                if (!wait_and_reset_fence_ref(d, sr_fences[sr_res_last_img[active_rb]],
                                                              sr_fence_submitted, sr_res_last_img[active_rb])) {
                                    return VK_ERROR_DEVICE_LOST;
                                }
                            }
                            std::memcpy(sr_res_bufs[active_rb].mapped, prev_s.out_res_i8, sr_copy_bytes);
                            has_npu_res = true;
                            const uint32_t lm_now = __atomic_load_n(&shm->loaded_models, __ATOMIC_ACQUIRE);
                            sr_using_omni = sr_is_1440p || sr_is_2x || ((lm_now & allyfg::LOADED_OMNI) != 0u);
                            if (prev_s.npu_ms > 0.0f) {
                                est_sr_npu_ms = (est_sr_npu_ms == 0.0f) ? prev_s.npu_ms : (est_sr_npu_ms * 0.85f + prev_s.npu_ms * 0.15f);
                            }
                        }
                    }

                    // Prepare background feeder job for frame sk (kicked after present!)
                    if (ipc->shm()) {
                        sr_job.is_sr_only = true;
                        sr_job.is_sr_fg = false;
                        sr_job.is_2x = sr_is_2x;
                        sr_job.is_1440p = sr_is_1440p;
                        sr_job.cap_idx = static_cast<uint32_t>(cap_cur);
                        sr_job.shm_slot = curr_sr_slot;
                        sr_job.seq = sk + 1;
                        sr_job.gen = gen_id;
                        sr_job.sr_cap_w = sr_cap_w;
                        sr_job.sr_cap_h = sr_cap_h;
                        sr_job.sr_cap_bytes = sr_cap_bytes;
                        sr_job.req = allyfg::IpcReq{allyfg::OP_SR_PROCESS, curr_sr_slot, est_real_fps, est_out_fps, 1u, 1u};
                        sr_job.cap_fence = sr_fence_caps[cap_cur];
                        sr_job.sr_src = sr_in_stages[cap_cur].mapped;
                        pending_sr_feeder = true;
                    }
                    sr_frame_seq++;
                }
            } else if (want_npu_sr) {
                // Sync low-latency path (!cfg.async_npu): box-downscale capture -> wait -> sync OP_SR_PROCESS
                if (sr_was_async || is_feeder_busy()) {
                    if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
                }
                if (ipc && ipc->has_sr_in_flight()) {
                    allyfg::IpcResp dummy{};
                    (void)ipc->wait_resp(dummy, 350);
                }
                if (!wait_and_reset_fence(d, sr_fence_caps[0], sr_cap_submitted[0])) {
                    return VK_ERROR_DEVICE_LOST;
                }
                const uint64_t sk = sr_frame_seq;
                const uint32_t curr_sr_slot = static_cast<uint32_t>(sk % allyfg::SHM_SLOTS);
                active_rb = static_cast<size_t>(sk & 1u);

                VkCommandBuffer cap_cb = sr_cmd_caps[0];
                d.ResetCommandBuffer(cap_cb, 0);
                VkCommandBufferBeginInfo cap_bi{};
                cap_bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cap_bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                d.BeginCommandBuffer(cap_cb, &cap_bi);

                VkImageMemoryBarrier bc_in[2] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    mk_barrier(sr_cap_imgs[0].image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                };
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2u, bc_in);

                record_downscale_box(cap_cb, sr_cap_box_sets[image_idx][0],
                                     lr_extent.width, lr_extent.height, sr_cap_w, sr_cap_h);

                VkImageMemoryBarrier bc_mid[2] = {
                    mk_barrier(sr_cap_imgs[0].image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_SHADER_READ_BIT, 0,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
                };
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     0, 0, nullptr, 0, nullptr, 2u, bc_mid);

                VkBufferImageCopy sbic{};
                sbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                sbic.imageExtent = {sr_cap_w, sr_cap_h, 1};
                d.CmdCopyImageToBuffer(cap_cb, sr_cap_imgs[0].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       sr_in_stages[0].buf, 1, &sbic);

                VkBufferMemoryBarrier bb_out = mk_buf_readback_barrier(sr_in_stages[0].buf, sr_cap_bytes);
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, 1u, &bb_out, 0, nullptr);
                d.EndCommandBuffer(cap_cb);

                std::vector<VkPipelineStageFlags> cap_w(orig_info->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                VkSubmitInfo sub_cap{};
                sub_cap.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                sub_cap.waitSemaphoreCount = orig_info->waitSemaphoreCount;
                sub_cap.pWaitSemaphores = orig_info->pWaitSemaphores;
                sub_cap.pWaitDstStageMask = cap_w.data();
                sub_cap.commandBufferCount = 1;
                sub_cap.pCommandBuffers = &cap_cb;
                if (d.locked_queue_submit(queue, 1, &sub_cap, sr_fence_caps[0]) == VK_SUCCESS) {
                    consumed_wait_sems = true;
                    mark_wait_consumed();
                    sr_cap_submitted[0] = true;
                    if (!wait_and_reset_fence(d, sr_fence_caps[0], sr_cap_submitted[0])) {
                        return VK_ERROR_DEVICE_LOST;
                    }

                    auto* shm = ipc->shm();
                    if (shm) {
                        auto& slot = shm->sr_slots[curr_sr_slot];
                        slot.seq = sk + 1;
                        slot.gen = gen_id;
                        slot.flags = sr_is_1440p ? allyfg::FLAG_SR_TARGET_1440P : 0u;
                        slot.in_w = sr_cap_w;
                        slot.in_h = sr_cap_h;
                        std::memcpy(slot.in_pixels, sr_in_stages[0].mapped, sr_cap_bytes);

                        allyfg::IpcReq req{allyfg::OP_SR_PROCESS, curr_sr_slot, est_real_fps, est_out_fps, 1u, 1u};
                        if (ipc->send_req(req, sr_is_2x, sr_is_1440p)) {
                            allyfg::IpcResp resp{};
                            if (ipc->wait_resp(resp, 350)) {
                                shm = ipc->shm();
                                if (shm) {
                                    const auto& cur_s = shm->sr_slots[curr_sr_slot];
                                    if (cur_s.ready && cur_s.status == 0) {
                                        if (sr_res_last_img[active_rb] < sr_fences.size()) {
                                            if (!wait_and_reset_fence_ref(d, sr_fences[sr_res_last_img[active_rb]],
                                                                          sr_fence_submitted, sr_res_last_img[active_rb])) {
                                                return VK_ERROR_DEVICE_LOST;
                                            }
                                        }
                                        std::memcpy(sr_res_bufs[active_rb].mapped, cur_s.out_res_i8, sr_copy_bytes);
                                        has_npu_res = true;
                                        const uint32_t lm_now = __atomic_load_n(&shm->loaded_models, __ATOMIC_ACQUIRE);
                                        sr_using_omni = sr_is_1440p || sr_is_2x || ((lm_now & allyfg::LOADED_OMNI) != 0u);
                                        if (cur_s.npu_ms > 0.0f) {
                                            est_sr_npu_ms = (est_sr_npu_ms == 0.0f) ? cur_s.npu_ms : (est_sr_npu_ms * 0.85f + cur_s.npu_ms * 0.15f);
                                        }
                                    }
                                }
                            }
                        }
                        sr_frame_seq++;
                    }
                }
            } else {
                if (sr_cap_submitted[0] || sr_cap_submitted[1] || sr_was_async || is_feeder_busy()) {
                    if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
                }
                if (ipc && (ipc->has_sr_in_flight() || prev_want_npu_sr)) {
                    (void)ipc->send_sr_reset(est_real_fps, est_out_fps, false);
                }
                sr_frame_seq = 0;
            }
            prev_want_npu_sr = want_npu_sr;

            sr_using_npu = has_npu_res;
            if (!has_npu_res) {
                sr_using_omni = false;
                est_sr_npu_ms = 0.0f;
            }
            write_layer_stats(cfg, virtual_sr, false);

            VkCommandBuffer cb = sr_cmd_bufs[image_idx];
            d.ResetCommandBuffer(cb, 0);
            VkCommandBufferBeginInfo cbi{};
            cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            d.BeginCommandBuffer(cb, &cbi);

            // Serialize sr_out_img write after previous frame's TRANSFER_READ on the same queue (zero CPU fence drain!)
            if (use_ring_prev) {
                VkImageMemoryBarrier b_in = mk_barrier(
                    sr_out_img.image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_in);
            } else {
                VkImageMemoryBarrier b_in[2] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    mk_barrier(sr_out_img.image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                };
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, b_in);
            }

            VkDescriptorSet active_set = use_ring_prev ? sr_ring_desc_sets[active_rb][ring_prev_idx]
                                                       : sr_desc_sets[active_rb][image_idx];
            const bool using_unorm = use_ring_prev ? sr_ring_has_unorm : sr_lr_has_unorm;
            d.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipeline);
            d.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipe_layout, 0, 1, &active_set, 0, nullptr);
            uint32_t sr_flags = (cfg.split_screen ? 1u : 0u)
                              | (sc_is_scrgb ? 2u : 0u)
                              | (has_npu_res ? 4u : 0u)
                              | (sc_is_srgb ? 8u : 0u)
                              | ((has_npu_res && sr_is_2x) ? 16u : 0u)
                              | ((has_npu_res && sr_is_1440p) ? 32u : 0u)
                              | ((sc_is_srgb && !using_unorm) ? 64u : 0u);
            SrPushConstants spc{
                static_cast<float>(lr_extent.width),
                static_cast<float>(lr_extent.height),
                static_cast<float>(extent.width),
                static_cast<float>(extent.height),
                cfg.upscale_sharpness,
                sr_flags,
            };
            d.CmdPushConstants(cb, sr_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            d.CmdDispatch(cb, (extent.width + 63u) / 64u, (extent.height + 3u) / 4u, 1u);

            if (use_ring_prev) {
                VkImageMemoryBarrier b_mid[2] = {
                    mk_barrier(sr_out_img.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(sc_images[image_idx], 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, b_mid);
            } else {
                VkImageMemoryBarrier b_mid[3] = {
                    mk_barrier(sr_out_img.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(sc_images[image_idx], 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_SHADER_READ_BIT, 0,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
                };
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     0, 0, nullptr, 0, nullptr, 3, b_mid);
            }

            VkImageBlit hr_blit{};
            hr_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            hr_blit.srcOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
            hr_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            hr_blit.dstOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
            d.CmdBlitImage(cb, sr_out_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           sc_images[image_idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &hr_blit, VK_FILTER_NEAREST);

            VkImageMemoryBarrier b_out = mk_barrier(
                sc_images[image_idx], VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
            d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_out);
            d.EndCommandBuffer(cb);

            std::vector<VkPipelineStageFlags> wstages(consumed_wait_sems ? 0 : orig_info->waitSemaphoreCount,
                                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            const size_t sr_psem_slot = sr_psem_cursor;
            VkSemaphore psem = next_sr_present_sem();
            VkSubmitInfo sub{};
            sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            sub.waitSemaphoreCount = consumed_wait_sems ? 0u : orig_info->waitSemaphoreCount;
            sub.pWaitSemaphores = consumed_wait_sems ? nullptr : orig_info->pWaitSemaphores;
            sub.pWaitDstStageMask = consumed_wait_sems ? nullptr : wstages.data();
            sub.commandBufferCount = 1;
            sub.pCommandBuffers = &cb;
            sub.signalSemaphoreCount = 1;
            sub.pSignalSemaphores = &psem;
            VkResult sub_res = d.locked_queue_submit(queue, 1, &sub, sr_fences[image_idx]);
            if (sub_res != VK_SUCCESS) {
                if (virtual_sr) {
                    if (sub_res != VK_ERROR_DEVICE_LOST) {
                        if (signal_present_fences(d, queue, orig_info, consumed_wait_sems, false)) mark_wait_consumed();
                        return VK_ERROR_OUT_OF_DATE_KHR;
                    }
                    return VK_ERROR_DEVICE_LOST;
                }
                fps_out_cnt++;
                if (consumed_wait_sems) {
                    VkPresentInfoKHR pi = *orig_info;
                    pi.waitSemaphoreCount = 0;
                    pi.pWaitSemaphores = nullptr;
                    return filter_wsi_result(d.locked_queue_present(queue, &pi), need_recreate, orig_info->pNext);
                }
                return passthrough_orig(need_recreate);
            }
            if (!consumed_wait_sems) mark_wait_consumed();
            sr_fence_submitted[image_idx] = true;
            sr_last_img_idx = image_idx;
            sr_res_last_img[active_rb] = image_idx;

            PresentPNextPatcher sr_pnext;
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.pNext = sr_pnext.build(orig_info->pNext, false, virtual_sr);
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &psem;
            pi.swapchainCount = 1;
            pi.pSwapchains = &swapchain;
            pi.pImageIndices = &image_idx;
            VkResult raw_pr = d.locked_queue_present(queue, &pi);
            VkResult norm_pr = is_synthetic_virtual_sr_mismatch(raw_pr) ? VK_SUCCESS : raw_pr;
            if (norm_pr < 0 && norm_pr != VK_ERROR_DEVICE_LOST) {
                (void)d.locked_queue_wait_idle(queue);
                // Retire (do not destroy) the WSI wait semaphore until after vkDestroySwapchainKHR,
                // and do NOT double-submit orig_info present fences (downstream WSI already owns them!).
                if (!retire_and_replace_wsi_sem(d, sr_sem_present[sr_psem_slot])) usable = false;
            }
            VkResult pr = filter_wsi_result(norm_pr, need_recreate, orig_info->pNext);
            if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) {
                fps_out_cnt++;
                if (pending_sr_feeder) {
                    ensure_feeder_started();
                    {
                        std::lock_guard<std::mutex> lk(feeder_mu);
                        feeder_job = sr_job;
                        feeder_has_job = true;
                        feeder_has_result = false;
                    }
                    feeder_cv.notify_one();
                }
            }
            return pr;
        };

        // FrameGen OFF, swapchain created passively without FG flags, FG unusable / failed init, or pending recreate:
        // avoid allocating FG buffers or consuming present_sr_only()'s async NPU SR results before falling back.
        if (!cfg.enabled || !sc_fg_ready || !fg_usable
            || (gpu_init_attempted && (!gpu_ready || fg_queue_family != qf))
            || need_recreate) {
            (void)drain_pacer(/*flush_now=*/true);
            if (prev_enabled) {
                if (!drain_feeder_and_caps()) {
                    return VK_ERROR_DEVICE_LOST;
                }
                if (!wait_and_reset_fence(d, fence_present, present_fence_submitted)) {
                    return VK_ERROR_DEVICE_LOST;
                }
                if (sr_cap_submitted[0]) {
                    if (!wait_and_reset_fence(d, sr_fence_caps[0], sr_cap_submitted[0])) {
                        return VK_ERROR_DEVICE_LOST;
                    }
                }
                if (ipc && ipc->has_in_flight()) {
                    allyfg::IpcResp dummy{};
                    (void)ipc->wait_resp(dummy, 350);
                }
                if (ipc) (void)ipc->send_reset(est_real_fps, est_real_fps, cfg.multiplier, false);
                frame_seq = 0;
                has_prev_frame = false;
                sr_frame_seq = 0;
                sr_was_async = false;
                prev_enabled = false;
                prev_want_npu_sr_fg = false;
            }
            if (virtual_sr) {
                return present_sr_only();
            }
            sr_using_npu = false;
            sr_using_omni = false;
            est_sr_npu_ms = 0.0f;
            write_layer_stats(cfg, false, false);
            fps_out_cnt++;
            return passthrough_orig(need_recreate);
        }

        // Fast steady-state check: when already initialized and no mode transition is pending,
        // we can defer collect_feeder() until AFTER submitting cmd_cap(k) (native FG / non-NPU SR)
        // so the GPU never waits behind remaining NPU time, OR in Virtual SR+FG async mode we can
        // submit up_cb(k-1) + cmd_interp(k-2,k-1) + cmd_real(k-1) BEFORE cmd_cap(k) so frame k-1
        // never waits behind frame k's heavy 3D render!
        // IMPORTANT: never dereference ipc / shm before collect_feeder() while feeder_thread is busy!
        bool feeder_got_res = false;
        bool feeder_res_ok = false;
        uint32_t feeder_res_slot = 0;
        bool feeder_collected = false;

        if (!is_feeder_busy()) {
            refresh_ipc_snapshot();
        }
        auto compute_sr_fg_caps = [&]() {
            const bool no_conc = (ipc_cached_loaded & allyfg::LOADED_NO_CONCURRENT_SR_VFI) != 0u;
            const bool fused   = sr_is_1440p ? ((ipc_cached_caps & allyfg::CAP_SR_OMNI_1440P) != 0u)
                                             : (sr_is_2x ? ((ipc_cached_caps & allyfg::CAP_SR_OMNI_2X) != 0u)
                                                         : ((ipc_cached_caps & allyfg::CAP_SR_OMNI) != 0u));
            const bool has_res = sr_is_1440p ? ((ipc_cached_caps & allyfg::CAP_SR_OMNI_1440P) != 0u)
                                             : (sr_is_2x ? ((ipc_cached_caps & allyfg::CAP_SR_OMNI_2X) != 0u)
                                                         : (((ipc_cached_caps & allyfg::CAP_SR_OMNI) != 0u)
                                                            || (!no_conc && ((ipc_cached_caps & allyfg::CAP_SR_TSR) != 0u))));
            const bool want    = virtual_sr && cfg.upscale_npu && sr_npu_cap_ready
                              && ipc_cached_connected && has_res;
            return std::pair<bool, bool>{fused, want};
        };
        auto [use_fused_omni, want_npu_sr_fg] = compute_sr_fg_caps();

        const bool mode_or_state_change = !fg_usable || (virtual_sr && (!sr_ready || sr_queue_family != qf))
            || !gpu_ready || fg_queue_family != qf
            || !ipc || !ipc_cached_connected || ipc_cached_epoch != last_ipc_epoch
            || sr_was_async || sr_cap_submitted[1]
            || !prev_enabled || cfg.async_npu != prev_async || cfg.model != prev_model
            || cfg.upscale_npu != prev_sr_npu
            || (want_npu_sr_fg != prev_want_npu_sr_fg);

        if (mode_or_state_change) {
            if (!collect_feeder(feeder_got_res, feeder_res_ok, feeder_res_slot)) {
                return VK_ERROR_DEVICE_LOST;
            }
            feeder_collected = true;

            if (!fg_usable || (virtual_sr && !init_sr_gpu(qf)) || !init_gpu(qf) || !ipc->ensure_connected()) {
                refresh_ipc_snapshot();
                (void)drain_pacer(/*flush_now=*/true);
                (void)drain_feeder_and_caps();
                if (ipc && (ipc->has_in_flight() || ipc->has_sr_in_flight())) {
                    allyfg::IpcResp dummy{};
                    (void)ipc->wait_resp(dummy, 350);
                }
                frame_seq = 0;
                has_prev_frame = false;
                prev_want_npu_sr_fg = false;
                if (virtual_sr) return present_sr_only();
                sr_using_npu = false;
                sr_using_omni = false;
                est_sr_npu_ms = 0.0f;
                write_layer_stats(cfg, false, false);
                fps_out_cnt++;
                return passthrough_orig(need_recreate);
            }
            refresh_ipc_snapshot();
            std::tie(use_fused_omni, want_npu_sr_fg) = compute_sr_fg_caps();

            if (ipc->connect_epoch() != last_ipc_epoch) {
                (void)drain_pacer(/*flush_now=*/true);
                if (!drain_feeder_and_caps()) return VK_ERROR_DEVICE_LOST;
                feeder_got_res = false;
                last_ipc_epoch = ipc->connect_epoch();
                frame_seq = 0;
                has_prev_frame = false;
            }

            // Drain any pending async SR-only GPU captures & IPC before entering FG path
            if (sr_was_async || sr_cap_submitted[1]) {
                if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
                feeder_got_res = false;
            }
            if (sr_last_img_idx < sr_fences.size()) {
                if (!wait_and_reset_fence_ref(d, sr_fences[sr_last_img_idx], sr_fence_submitted, sr_last_img_idx)) {
                    return VK_ERROR_DEVICE_LOST;
                }
            }
            if (ipc->has_sr_in_flight()) {
                if (!drain_feeder_and_caps()) return VK_ERROR_DEVICE_LOST;
                feeder_got_res = false;
                (void)ipc->send_sr_reset(est_real_fps, est_out_fps, false);
                sr_frame_seq = 0;
                sr_was_async = false;
            }
            sync_touch_scale(virtual_sr);

            if (!prev_enabled || cfg.async_npu != prev_async || cfg.model != prev_model
                || cfg.upscale_npu != prev_sr_npu || want_npu_sr_fg != prev_want_npu_sr_fg) {
                (void)drain_pacer(/*flush_now=*/true);
                if (!drain_feeder_and_caps()) return VK_ERROR_DEVICE_LOST;
                feeder_got_res = false;
                (void)ipc->send_reset(est_real_fps, est_out_fps, cfg.multiplier, true);
                frame_seq = 0;
                has_prev_frame = false;
                prev_enabled = true;
                prev_async = cfg.async_npu;
                prev_sr_npu = cfg.upscale_npu;
                prev_model = cfg.model;
                prev_want_npu_sr_fg = want_npu_sr_fg;
            }
        } else if (virtual_sr && x11_display_num >= 1u && (!touch_scale_sent || touch_scale_epoch != ipc_cached_epoch)) {
            if (!collect_feeder(feeder_got_res, feeder_res_ok, feeder_res_slot)) {
                return VK_ERROR_DEVICE_LOST;
            }
            feeder_collected = true;
            sync_touch_scale(true);
        }

        if (want_npu_sr_fg) {
            prev_want_npu_sr = true;
        }

        // Wait on previous frame's composite/present GPU work before reusing cmd buffers / images
        if (!wait_and_reset_fence(d, fence_present, present_fence_submitted)) {
            return VK_ERROR_DEVICE_LOST;
        }
        if (sr_cap_submitted[0]) {
            if (!wait_and_reset_fence(d, sr_fence_caps[0], sr_cap_submitted[0])) {
                return VK_ERROR_DEVICE_LOST;
            }
        }

        const uint64_t k = frame_seq;
        const size_t curr_ring = static_cast<size_t>(k % 3);
        const size_t cap_cur   = static_cast<size_t>(k % 2);
        const uint32_t curr_shm = static_cast<uint32_t>(k % allyfg::SHM_SLOTS);
        const size_t active_rb = static_cast<size_t>(k & 1u);
        const VkImage sc_img = sc_images[image_idx];
        const bool sc_is_srgb  = is_srgb_format(sc_format);
        const bool sc_is_scrgb = (sc_format == VK_FORMAT_R16G16B16A16_SFLOAT);

        // Ensure capture slot cap_cur (from k-2) is retired before recording cmd_captures[cap_cur]
        if (!wait_and_reset_fence(d, fence_captures[cap_cur], fg_cap_submitted[cap_cur])) {
            return VK_ERROR_DEVICE_LOST;
        }

        const uint32_t req_in_w = allyfg::XV_ENC_W;
        const uint32_t req_in_h = allyfg::XV_ENC_H;
        const size_t req_in_bytes = static_cast<size_t>(req_in_w) * req_in_h * 4u;
        GpuImage& curr_down = down_imgs_xv[curr_ring];

        // ---- Optional Stage 2 NPU SR inside FG+SR mode (unified single-pass OP_SR_FG_PROCESS!) ----
        // Note: ipc->shm() is NOT dereferenced until after collect_feeder() below so main thread
        // never races feeder_thread!
        bool have_flow = false;
        uint32_t flow_out_model_id = allyfg::MODEL_XDNA_VFI;
        uint32_t flow_out_planes = allyfg::XV_PLANES;
        size_t pair_slot_a = 0, pair_slot_b = 0;
        bool present_prev_as_real = false;
        bool fg_sr_has_npu = false;

        const size_t fg_sr_copy_bytes = sr_is_1440p ? allyfg::SR1440_OUT_BYTES : allyfg::SR_OUT_BYTES;
        const bool async_npu_sr_fg = want_npu_sr_fg && cfg.async_npu;
        // Zero-drain background feeder eliminates fence_capture CPU/GPU serialization with ZERO extra latency!
        // Only frame k==0 in native non-SR mode waits synchronously (because need_blit_real is false on k==0).
        const bool use_async_feeder = cfg.async_npu && (virtual_sr || k >= 1);
        const bool need_down_readback = (!want_npu_sr_fg) || (!use_fused_omni);
        // Use all 3 slots of sr_lr_ring[3] so cap(k) NEVER races up_cb(k-1) or up_cb(k-2)!
        const size_t curr_sr_r = static_cast<size_t>(k % 3);
        const size_t prev_sr_r = (k >= 1) ? static_cast<size_t>((k - 1) % 3) : 0u;
        // In Virtual SR+FG async mode (k >= 1), deferring cmd_cap(k) until AFTER up_cb(k-1)+cmd_interp+cmd_real
        // lets the Radeon GPU shade & interpolate frame k-1 immediately without waiting behind frame k's render!
        const bool defer_cap_after_composite = async_npu_sr_fg && (k >= 1);

        // Copy ready NPU flow planes into flow_stage BEFORE calling send_req() (send_req can disconnect & munmap shm!).
        auto stage_flow_from_slot = [&](const allyfg::ShmRegion* reg, uint32_t slot_idx) -> bool {
            if (!reg || slot_idx >= allyfg::SHM_SLOTS) return false;
            const auto& fslot = reg->slots[slot_idx];
            if (!fslot.ready || fslot.scene_cut || fslot.is_static || fslot.status != 0) return false;
            const bool out_is_omni2x = (fslot.out_model_id == allyfg::MODEL_XDNA_OMNI_2X && fslot.out_planes >= 4u);
            const bool out_is_omni   = ((fslot.out_model_id == allyfg::MODEL_XDNA_OMNI
                                      || fslot.out_model_id == allyfg::MODEL_XDNA_OMNI_1440P)
                                      && fslot.out_planes >= 4u);
            const uint32_t fw = out_is_omni2x ? allyfg::OMNI2X_OUT_W : (out_is_omni ? allyfg::OMNI_OUT_W : allyfg::XV_OUT_W);
            const uint32_t fh = out_is_omni2x ? allyfg::OMNI2X_OUT_H : (out_is_omni ? allyfg::OMNI_OUT_H : allyfg::XV_OUT_H);
            if (fslot.out_w != fw || fslot.out_h != fh) return false;
            const size_t total_f16_bytes = static_cast<size_t>(fw) * fh * 4u * sizeof(uint16_t) * allyfg::XV_PLANES;
            if (total_f16_bytes > allyfg::MAX_OUT_F16_COUNT * sizeof(uint16_t)) return false;
            std::memcpy(flow_stage.mapped, fslot.out_pack_f16, total_f16_bytes);
            flow_out_model_id = out_is_omni2x ? allyfg::MODEL_XDNA_OMNI_2X
                              : (out_is_omni  ? fslot.out_model_id : allyfg::MODEL_XDNA_VFI);
            flow_out_planes = allyfg::XV_PLANES;
            return true;
        };

        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

        VkImageBlit full_blit{};
        full_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        full_blit.srcOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
        full_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        full_blit.dstOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};

        bool cap_submitted = false;
        bool consumed_wait_sems = false;

        // ---- Step A helper: Record & Submit Capture of frame k into slot cap_cur ----
        auto submit_fg_capture = [&](VkSemaphore signal_sem = VK_NULL_HANDLE) -> VkResult {
            VkCommandBuffer cmd_cap = cmd_captures[cap_cur];
            d.ResetCommandBuffer(cmd_cap, 0);
            d.BeginCommandBuffer(cmd_cap, &cbi);

            if (want_npu_sr_fg) {
                // Anti-aliased 4x4 box-downscale into sr_cap_imgs[cap_cur] + curr_down (512x288 perceptual UNORM)
                // + 1:1 copy into sr_lr_ring[curr_sr_r], with explicit TRANSFER_WRITE -> HOST_READ barriers!
                VkImageMemoryBarrier b_in[4] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    mk_barrier(sr_cap_imgs[cap_cur].image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                    mk_barrier(curr_down.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                    mk_barrier(sr_lr_ring[curr_sr_r].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 4u, b_in);

                record_downscale_box(cmd_cap, sr_cap_box_sets[image_idx][cap_cur],
                                     lr_extent.width, lr_extent.height, sr_cap_w, sr_cap_h);
                record_downscale_box(cmd_cap, fg_down_box_sets[image_idx * 3u + curr_ring],
                                     lr_extent.width, lr_extent.height, req_in_w, req_in_h);

                VkImageMemoryBarrier b_mid[3] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(sr_cap_imgs[cap_cur].image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(curr_down.image, VK_ACCESS_SHADER_WRITE_BIT,
                               need_down_readback ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL,
                               need_down_readback ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                };
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 3u, b_mid);

                VkImageBlit lr_blit{};
                lr_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                lr_blit.srcOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
                lr_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                lr_blit.dstOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
                d.CmdBlitImage(cmd_cap, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               sr_lr_ring[curr_sr_r].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &lr_blit, VK_FILTER_NEAREST);

                VkBufferImageCopy sbic{};
                sbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                sbic.imageExtent = {sr_cap_w, sr_cap_h, 1};
                d.CmdCopyImageToBuffer(cmd_cap, sr_cap_imgs[cap_cur].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       sr_in_stages[cap_cur].buf, 1, &sbic);

                VkBufferMemoryBarrier bbs[2];
                uint32_t bb_cnt = 0;
                bbs[bb_cnt++] = mk_buf_readback_barrier(sr_in_stages[cap_cur].buf, sr_cap_bytes);

                VkImageMemoryBarrier b_out[3];
                uint32_t bo_cnt = 0;
                b_out[bo_cnt++] = mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_TRANSFER_READ_BIT, 0,
                                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
                b_out[bo_cnt++] = mk_barrier(sr_lr_ring[curr_sr_r].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                if (need_down_readback) {
                    VkBufferImageCopy bic{};
                    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic.imageExtent = {req_in_w, req_in_h, 1};
                    d.CmdCopyImageToBuffer(cmd_cap, curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           down_stages[cap_cur].buf, 1, &bic);
                    bbs[bb_cnt++] = mk_buf_readback_barrier(down_stages[cap_cur].buf, req_in_bytes);
                    b_out[bo_cnt++] = mk_barrier(curr_down.image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                }
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, bb_cnt, bbs, bo_cnt, b_out);
            } else if (virtual_sr) {
                // Spatial SR upscale (lr_imgs -> sr_out_img -> src_imgs[curr_ring]) + 4x4 box downscale (lr_imgs -> curr_down)
                VkImageMemoryBarrier b_sr_in[3] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    mk_barrier(sr_out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                    mk_barrier(curr_down.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                };
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 3u, b_sr_in);

                d.CmdBindPipeline(cmd_cap, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipeline);
                d.CmdBindDescriptorSets(cmd_cap, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipe_layout,
                                        0, 1, &sr_desc_sets[active_rb][image_idx], 0, nullptr);
                uint32_t sr_flags = (cfg.split_screen ? 1u : 0u)
                                  | (sc_is_scrgb ? 2u : 0u)
                                  | (sc_is_srgb ? 8u : 0u)
                                  | ((sc_is_srgb && !sr_lr_has_unorm) ? 64u : 0u);
                SrPushConstants spc{
                    static_cast<float>(lr_extent.width),
                    static_cast<float>(lr_extent.height),
                    static_cast<float>(extent.width),
                    static_cast<float>(extent.height),
                    cfg.upscale_sharpness,
                    sr_flags,
                };
                d.CmdPushConstants(cmd_cap, sr_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
                d.CmdDispatch(cmd_cap, (extent.width + 63u) / 64u, (extent.height + 3u) / 4u, 1u);

                record_downscale_box(cmd_cap, fg_down_box_sets[image_idx * 3u + curr_ring],
                                     lr_extent.width, lr_extent.height, req_in_w, req_in_h);

                VkImageMemoryBarrier b_pre[4] = {
                    mk_barrier(sr_out_img.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(curr_down.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(src_imgs[curr_ring].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_SHADER_READ_BIT, 0,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
                };
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     0, 0, nullptr, 0, nullptr, 4u, b_pre);

                d.CmdBlitImage(cmd_cap, sr_out_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               src_imgs[curr_ring].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &full_blit, VK_FILTER_NEAREST);

                VkBufferImageCopy bic{};
                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bic.imageExtent = {req_in_w, req_in_h, 1};
                d.CmdCopyImageToBuffer(cmd_cap, curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       down_stages[cap_cur].buf, 1, &bic);

                VkImageMemoryBarrier b_out[2] = {
                    mk_barrier(curr_down.image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    mk_barrier(src_imgs[curr_ring].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                };
                VkBufferMemoryBarrier bb_out = mk_buf_readback_barrier(down_stages[cap_cur].buf, req_in_bytes);
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, 1u, &bb_out, 2u, b_out);
            } else {
                // Native non-SR FG: blit sc_img -> src_imgs[curr_ring] (1:1), then 4x4 box downscale
                // src_imgs[curr_ring] -> curr_down (512x288 perceptual UNORM) -> down_stages[cap_cur]
                VkImageMemoryBarrier b_pre[2] = {
                    mk_barrier(sc_img, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(src_imgs[curr_ring].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2u, b_pre);

                d.CmdBlitImage(cmd_cap, sc_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               src_imgs[curr_ring].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &full_blit, VK_FILTER_NEAREST);

                VkImageMemoryBarrier b_mid[3] = {
                    mk_barrier(src_imgs[curr_ring].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    mk_barrier(curr_down.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                    mk_barrier(sc_img, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
                };
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 3u, b_mid);

                record_downscale_box(cmd_cap, fg_down_box_sets[curr_ring],
                                     extent.width, extent.height, req_in_w, req_in_h);

                VkImageMemoryBarrier b_down_src = mk_barrier(
                    curr_down.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1u, &b_down_src);

                VkBufferImageCopy bic{};
                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bic.imageExtent = {req_in_w, req_in_h, 1};
                d.CmdCopyImageToBuffer(cmd_cap, curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       down_stages[cap_cur].buf, 1, &bic);

                VkImageMemoryBarrier b_down_ro = mk_barrier(
                    curr_down.image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                VkBufferMemoryBarrier bb_out = mk_buf_readback_barrier(down_stages[cap_cur].buf, req_in_bytes);
                d.CmdPipelineBarrier(cmd_cap, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, 1u, &bb_out, 1u, &b_down_ro);
            }

            d.EndCommandBuffer(cmd_cap);

            std::vector<VkPipelineStageFlags> wait_stages(orig_info->waitSemaphoreCount,
                                                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            VkSubmitInfo sub_cap{};
            sub_cap.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            sub_cap.waitSemaphoreCount = orig_info->waitSemaphoreCount;
            sub_cap.pWaitSemaphores = orig_info->pWaitSemaphores;
            sub_cap.pWaitDstStageMask = wait_stages.data();
            sub_cap.commandBufferCount = 1;
            sub_cap.pCommandBuffers = &cmd_cap;
            sub_cap.signalSemaphoreCount = (signal_sem != VK_NULL_HANDLE) ? 1u : 0u;
            sub_cap.pSignalSemaphores = (signal_sem != VK_NULL_HANDLE) ? &signal_sem : nullptr;
            VkResult cap_res = d.locked_queue_submit(queue, 1, &sub_cap, fence_captures[cap_cur]);
            if (cap_res == VK_SUCCESS) {
                cap_submitted = true;
                consumed_wait_sems = true;
                mark_wait_consumed();
                fg_cap_submitted[cap_cur] = true;
            }
            return cap_res;
        };

        // Submit cmd_cap(k) BEFORE collect_feeder() whenever we don't defer it past composite,
        // so GPU capture of frame k overlaps cleanly with any remaining NPU(k-1) execution!
        if (!defer_cap_after_composite) {
            VkResult cap_res = submit_fg_capture();
            if (cap_res != VK_SUCCESS) {
                if (virtual_sr) {
                    if (cap_res != VK_ERROR_DEVICE_LOST) {
                        if (signal_present_fences(d, queue, orig_info, false, false)) mark_wait_consumed();
                        return VK_ERROR_OUT_OF_DATE_KHR;
                    }
                    return VK_ERROR_DEVICE_LOST;
                }
                fps_out_cnt++;
                return passthrough_orig(need_recreate);
            }
        }

        // Collect frame k-1's background NPU result if not already collected during mode check
        if (!feeder_collected) {
            if (!collect_feeder(feeder_got_res, feeder_res_ok, feeder_res_slot)) {
                return VK_ERROR_DEVICE_LOST;
            }
            feeder_collected = true;
        }

        // ---- Step B: Stage ready NPU results (k-1 in zero-drain async mode, or sync k in low-latency mode) ----
        allyfg::ShmRegion* shm = ipc ? ipc->shm() : nullptr;
        bool pending_feeder_kick = false;
        AsyncNpuJob next_job{};

        if (use_async_feeder) {
            // Zero-drain path: DO NOT wait on fence_captures[cap_cur] here!
            if (feeder_got_res && feeder_res_ok && shm) {
                if (want_npu_sr_fg) {
                    const auto& ps = shm->sr_slots[feeder_res_slot];
                    if (k >= 1 && ps.ready && ps.status == 0) {
                        std::memcpy(sr_res_bufs[active_rb].mapped, ps.out_res_i8, fg_sr_copy_bytes);
                        fg_sr_has_npu = true;
                        if (ps.npu_ms > 0.0f) {
                            est_sr_npu_ms = (est_sr_npu_ms == 0.0f) ? ps.npu_ms : (est_sr_npu_ms * 0.85f + ps.npu_ms * 0.15f);
                        }
                    }
                }
                if (k >= 2 && stage_flow_from_slot(shm, feeder_res_slot)) {
                    have_flow = true;
                    pair_slot_a = static_cast<size_t>((k - 2) % 3);
                    pair_slot_b = static_cast<size_t>((k - 1) % 3);
                }
            }
            if (k >= 1) {
                present_prev_as_real = true;
                pair_slot_b = static_cast<size_t>((k - 1) % 3);
            }
            // Prepare background feeder job for frame k (kicked right after GPU submits Step C+D + cap!)
            if (shm) {
                next_job.is_sr_only = false;
                next_job.is_sr_fg = want_npu_sr_fg;
                next_job.is_2x = want_npu_sr_fg && sr_is_2x;
                next_job.is_1440p = want_npu_sr_fg && sr_is_1440p;
                next_job.copy_down = need_down_readback;
                next_job.cap_idx = static_cast<uint32_t>(cap_cur);
                next_job.shm_slot = curr_shm;
                next_job.seq = k + 1;
                next_job.gen = gen_id;
                next_job.req_in_w = req_in_w;
                next_job.req_in_h = req_in_h;
                next_job.req_in_bytes = req_in_bytes;
                next_job.sr_cap_w = sr_cap_w;
                next_job.sr_cap_h = sr_cap_h;
                next_job.sr_cap_bytes = sr_cap_bytes;
                next_job.req = allyfg::IpcReq{
                    want_npu_sr_fg ? allyfg::OP_SR_FG_PROCESS : allyfg::OP_PROCESS,
                    curr_shm, est_real_fps, est_out_fps, cfg.multiplier, 1u
                };
                next_job.cap_fence = fence_captures[cap_cur];
                next_job.sr_src = want_npu_sr_fg ? sr_in_stages[cap_cur].mapped : nullptr;
                next_job.down_src = need_down_readback ? down_stages[cap_cur].mapped : nullptr;
                pending_feeder_kick = true;
            }
        } else {
            // Synchronous capture wait (used only when !cfg.async_npu, or on native non-SR frame k==0)
            if (!wait_and_reset_fence(d, fence_captures[cap_cur], fg_cap_submitted[cap_cur])) {
                return VK_ERROR_DEVICE_LOST;
            }
            if (ipc->has_in_flight() && ipc->in_flight_slot() == curr_shm) {
                allyfg::IpcResp dummy{};
                (void)ipc->wait_resp(dummy, 350);
            }
            shm = ipc->shm();
            if (shm) {
                auto& req_slot = shm->slots[curr_shm];
                req_slot.seq = k + 1;
                req_slot.gen = gen_id;
                req_slot.flags = 0; // RGBA8
                req_slot.model_id = allyfg::MODEL_XDNA_VFI;
                req_slot.in_w = req_in_w;
                req_slot.in_h = req_in_h;
                if (need_down_readback) {
                    std::memcpy(req_slot.in_pixels, down_stages[cap_cur].mapped, req_in_bytes);
                }

                if (want_npu_sr_fg) {
                    auto& sslot = shm->sr_slots[curr_shm];
                    sslot.seq = k + 1;
                    sslot.gen = gen_id;
                    sslot.flags = sr_is_1440p ? allyfg::FLAG_SR_TARGET_1440P : 0u;
                    sslot.in_w = sr_cap_w;
                    sslot.in_h = sr_cap_h;
                    std::memcpy(sslot.in_pixels, sr_in_stages[cap_cur].mapped, sr_cap_bytes);

                    allyfg::IpcReq req{allyfg::OP_SR_FG_PROCESS, curr_shm, est_real_fps, est_out_fps, cfg.multiplier, 1u};
                    if (ipc->send_req(req, sr_is_2x, sr_is_1440p)) {
                        allyfg::IpcResp resp{};
                        if (ipc->wait_resp(resp, 350)) {
                            shm = ipc->shm();
                            if (shm) {
                                const auto& cur_ss = shm->sr_slots[curr_shm];
                                if (cur_ss.ready && cur_ss.status == 0) {
                                    std::memcpy(sr_res_bufs[active_rb].mapped, cur_ss.out_res_i8, fg_sr_copy_bytes);
                                    fg_sr_has_npu = true;
                                    if (cur_ss.npu_ms > 0.0f) {
                                        est_sr_npu_ms = (est_sr_npu_ms == 0.0f) ? cur_ss.npu_ms : (est_sr_npu_ms * 0.85f + cur_ss.npu_ms * 0.15f);
                                    }
                                }
                                if (k >= 1 && stage_flow_from_slot(shm, curr_shm)) {
                                    have_flow = true;
                                    pair_slot_a = static_cast<size_t>((k - 1) % 3);
                                    pair_slot_b = curr_ring;
                                }
                            }
                        }
                    }
                } else {
                    allyfg::IpcReq req{allyfg::OP_PROCESS, curr_shm, est_real_fps, est_out_fps, cfg.multiplier, 1u};
                    if (cfg.async_npu) {
                        if (ipc->send_req(req)) {
                            allyfg::IpcResp resp{};
                            (void)ipc->wait_resp(resp, 350);
                        }
                    } else if (ipc->send_req(req)) {
                        allyfg::IpcResp resp{};
                        if (ipc->wait_resp(resp, 350)) {
                            shm = ipc->shm();
                            if (k >= 1 && stage_flow_from_slot(shm, curr_shm)) {
                                have_flow = true;
                                pair_slot_a = static_cast<size_t>((k - 1) % 3);
                                pair_slot_b = curr_ring;
                            }
                        }
                    }
                }
            }
        }

        // In NPU SR+FG mode (both async and sync), upscale the ready LR frame DIRECTLY into src_imgs[dst_ring]!
        if (want_npu_sr_fg) {
            const size_t dst_ring = async_npu_sr_fg
                ? ((k >= 1) ? static_cast<size_t>((k - 1) % 3) : 0u)
                : curr_ring;
            const size_t src_lr_idx = (async_npu_sr_fg && k >= 1) ? prev_sr_r : curr_sr_r;
            VkCommandBuffer up_cb = sr_cmd_caps[0];
            d.ResetCommandBuffer(up_cb, 0);
            d.BeginCommandBuffer(up_cb, &cbi);

            const bool direct_write = sr_to_src_ready;
            VkImageMemoryBarrier b_up_in = mk_barrier(
                direct_write ? src_imgs[dst_ring].image : sr_out_img.image,
                0, VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            d.CmdPipelineBarrier(up_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_up_in);

            d.CmdBindPipeline(up_cb, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipeline);
            VkDescriptorSet up_set = direct_write
                ? sr_to_src_desc_sets[active_rb][src_lr_idx][dst_ring]
                : sr_ring_desc_sets[active_rb][src_lr_idx];
            d.CmdBindDescriptorSets(up_cb, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipe_layout,
                                    0, 1, &up_set, 0, nullptr);
            uint32_t sr_flags = (cfg.split_screen ? 1u : 0u)
                              | (sc_is_scrgb ? 2u : 0u)
                              | (fg_sr_has_npu ? 4u : 0u)
                              | (sc_is_srgb ? 8u : 0u)
                              | ((fg_sr_has_npu && sr_is_2x) ? 16u : 0u)
                              | ((fg_sr_has_npu && sr_is_1440p) ? 32u : 0u)
                              | ((sc_is_srgb && !sr_ring_has_unorm) ? 64u : 0u);
            SrPushConstants spc{
                static_cast<float>(lr_extent.width),
                static_cast<float>(lr_extent.height),
                static_cast<float>(extent.width),
                static_cast<float>(extent.height),
                cfg.upscale_sharpness,
                sr_flags,
            };
            d.CmdPushConstants(up_cb, sr_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            d.CmdDispatch(up_cb, (extent.width + 63u) / 64u, (extent.height + 3u) / 4u, 1u);

            if (direct_write) {
                VkImageMemoryBarrier b_up_out = mk_barrier(
                    src_imgs[dst_ring].image, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                d.CmdPipelineBarrier(up_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_up_out);
            } else {
                VkImageMemoryBarrier b_up_mid[2] = {
                    mk_barrier(sr_out_img.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(src_imgs[dst_ring].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(up_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, b_up_mid);

                d.CmdBlitImage(up_cb, sr_out_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               src_imgs[dst_ring].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &full_blit, VK_FILTER_NEAREST);

                VkImageMemoryBarrier b_up_out = mk_barrier(
                    src_imgs[dst_ring].image, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                d.CmdPipelineBarrier(up_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_up_out);
            }
            d.EndCommandBuffer(up_cb);

            VkSubmitInfo sub_up{};
            sub_up.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            sub_up.commandBufferCount = 1;
            sub_up.pCommandBuffers = &up_cb;
            VkResult up_res = d.locked_queue_submit(queue, 1, &sub_up, sr_fence_caps[0]);
            if (up_res != VK_SUCCESS) {
                if (up_res != VK_ERROR_DEVICE_LOST) {
                    if (signal_present_fences(d, queue, orig_info, consumed_wait_sems, false)) mark_wait_consumed();
                    return VK_ERROR_OUT_OF_DATE_KHR;
                }
                return VK_ERROR_DEVICE_LOST;
            }
            sr_cap_submitted[0] = true;
        }

        sr_using_npu = fg_sr_has_npu;
        sr_using_omni = fg_sr_has_npu && use_fused_omni;
        if (!fg_sr_has_npu) est_sr_npu_ms = 0.0f;
        write_layer_stats(cfg, virtual_sr, true);

        // ---- Step C: Emit (mult - 1) interpolated frames + 1 real frame (with VRR/MAILBOX pacing!) ----
        uint32_t mult = std::clamp(cfg.multiplier, 2u, 4u);
        const size_t spare_imgs = (sc_images.size() > static_cast<size_t>(min_sc_images))
                                ? (sc_images.size() - static_cast<size_t>(min_sc_images))
                                : 0u;
        uint32_t n_interp = have_flow
                          ? std::min<uint32_t>(mult - 1u, static_cast<uint32_t>(std::min<size_t>(spare_imgs, 3u)))
                          : 0u;

        // Wait gently for previous burst's paced present to finish before acquiring new swapchain images
        // (typically 0.0ms wait since we pace at 96% of T_real; flushes immediately on n_interp==0 or recreate).
        {
            VkResult perr = drain_pacer(/*flush_now=*/(n_interp == 0 || need_recreate));
            if (perr < 0) {
                if (perr != VK_ERROR_DEVICE_LOST) {
                    if (signal_present_fences(d, queue, orig_info, consumed_wait_sems, false)) mark_wait_consumed();
                }
                return perr;
            }
        }

        const Clock::time_point t_burst = Clock::now();
        if (has_fg_burst_tp) {
            double dt_ns = std::chrono::duration<double, std::nano>(t_burst - last_fg_burst_tp).count();
            if (dt_ns >= 4.0e6 && dt_ns <= 100.0e6) {
                const double alpha = (dt_ns < ema_frame_ns) ? 0.45 : 0.20;
                ema_frame_ns = (1.0 - alpha) * ema_frame_ns + alpha * dt_ns;
            }
        }
        last_fg_burst_tp = t_burst;
        has_fg_burst_tp = true;

        const bool force_fifo  = (cfg.present_mode == allyfg::PresentModeCfg::Fifo && fifo_mode_allowed);
        const bool inject_fifo = force_fifo && game_used_dynamic_present_mode;
        PacedPresentItem real_paced{};
        const bool can_pace_real = deep_copy_present_pnext(orig_info->pNext, force_fifo, inject_fifo, virtual_sr, real_paced);
        const bool use_paced_burst = (n_interp > 0) && !need_recreate && can_pace_real;
        const double slot_ns = std::clamp(ema_frame_ns * 0.96 / static_cast<double>(n_interp + 1u), 2.0e6, 33.0e6);

        VkSemaphore last_chain_sem = VK_NULL_HANDLE;
        uint32_t last_chain_idx = UINT32_MAX;
        VkSemaphore direct_real_present_sem = VK_NULL_HANDLE;
        size_t direct_real_psem_slot = SIZE_MAX;
        const bool need_blit_real = present_prev_as_real || virtual_sr;
        uint32_t interp_presented = 0;

        if (n_interp > 0) {
            const bool out_is_omni2x = (flow_out_model_id == allyfg::MODEL_XDNA_OMNI_2X && flow_out_planes >= 4u);
            const bool out_is_omni   = ((flow_out_model_id == allyfg::MODEL_XDNA_OMNI
                                      || flow_out_model_id == allyfg::MODEL_XDNA_OMNI_1440P)
                                      && flow_out_planes >= 4u);
            const uint32_t fw = out_is_omni2x ? allyfg::OMNI2X_OUT_W : (out_is_omni ? allyfg::OMNI_OUT_W : allyfg::XV_OUT_W);
            const uint32_t fh = out_is_omni2x ? allyfg::OMNI2X_OUT_H : (out_is_omni ? allyfg::OMNI_OUT_H : allyfg::XV_OUT_H);
            const VkDeviceSize plane_bytes = static_cast<VkDeviceSize>(fw) * fh * 4u * sizeof(uint16_t);

            update_descriptors(pair_slot_a, pair_slot_b, flow_out_model_id);

            const bool fg_is_lin = sc_is_srgb || sc_is_scrgb;
            uint32_t pc_flags = 1u
                              | (cfg.hud_lock ? 2u : 0u)
                              | (cfg.split_screen ? 4u : 0u)
                              | (fg_is_lin ? 8u : 0u)
                              | (cfg.edge_bilateral ? 16u : 0u)
                              | (sc_is_scrgb ? 32u : 0u);

            GpuImage& fa = out_is_omni2x ? flow_a_omni2x   : (out_is_omni ? flow_a_omni   : flow_a_xv);
            GpuImage& fb = out_is_omni2x ? flow_b_omni2x   : (out_is_omni ? flow_b_omni   : flow_b_xv);
            GpuImage& fc = out_is_omni2x ? c_logits_omni2x : (out_is_omni ? c_logits_omni : c_logits_xv);
            GpuImage& fx = out_is_omni2x ? aux_omni2x      : (out_is_omni ? aux_omni      : aux_xv);

            for (uint32_t i = 0; i < n_interp; ++i) {
                uint32_t aq_idx = 0;
                VkResult aqr = d.AcquireNextImageKHR(d.device, swapchain, 100ULL * 1000 * 1000,
                                                     sem_acquire[i], VK_NULL_HANDLE, &aq_idx);
                if (aqr != VK_SUCCESS && aqr != VK_SUBOPTIMAL_KHR) {
                    if (last_chain_sem != VK_NULL_HANDLE) {
                        (void)d.locked_queue_wait_idle(queue);
                        if (last_chain_idx < sem_chain.size()) recreate_semaphore(d, sem_chain[last_chain_idx]);
                        last_chain_sem = VK_NULL_HANDLE;
                        last_chain_idx = UINT32_MAX;
                    }
                    break;
                }
                VkImage dst_sc = sc_images[aq_idx];
                VkCommandBuffer cb = cmd_interp[i];
                d.ResetCommandBuffer(cb, 0);
                d.BeginCommandBuffer(cb, &cbi);

                if (i == 0) {
                    // Upload 4 RGBA16F flow/logit/aux textures (XDNA-VFI 256x144 or XDNA-Omni 320x180 / 240x135)
                    VkImageMemoryBarrier fb_pre[4] = {
                        mk_barrier(fa.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                        mk_barrier(fb.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                        mk_barrier(fc.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                        mk_barrier(fx.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                    };
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, 0, nullptr, 4u, fb_pre);

                    VkBufferImageCopy c0{}, c1{}, c2{}, c3{};
                    c0.bufferOffset = 0;               c0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c0.imageExtent = {fw, fh, 1};
                    c1.bufferOffset = plane_bytes;     c1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c1.imageExtent = {fw, fh, 1};
                    c2.bufferOffset = plane_bytes * 2; c2.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c2.imageExtent = {fw, fh, 1};
                    c3.bufferOffset = plane_bytes * 3; c3.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c3.imageExtent = {fw, fh, 1};
                    d.CmdCopyBufferToImage(cb, flow_stage.buf, fa.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c0);
                    d.CmdCopyBufferToImage(cb, flow_stage.buf, fb.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c1);
                    d.CmdCopyBufferToImage(cb, flow_stage.buf, fc.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c2);
                    d.CmdCopyBufferToImage(cb, flow_stage.buf, fx.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c3);

                    VkImageMemoryBarrier fb_post[5] = {
                        mk_barrier(fa.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                        mk_barrier(fb.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                        mk_barrier(fc.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                        mk_barrier(out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                        mk_barrier(fx.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    };
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 5u, fb_post);
                } else {
                    VkImageMemoryBarrier ob = mk_barrier(out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &ob);
                }

                d.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                d.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &desc_set, 0, nullptr);
                PushConstants pc{
                    static_cast<float>(extent.width),
                    static_cast<float>(extent.height),
                    static_cast<float>(i + 1) / static_cast<float>(n_interp + 1),
                    pc_flags,
                };
                d.CmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                d.CmdDispatch(cb, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);

                VkImageMemoryBarrier b_to_sc[2] = {
                    mk_barrier(out_img.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(dst_sc, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, b_to_sc);

                d.CmdBlitImage(cb, out_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst_sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &full_blit, VK_FILTER_NEAREST);

                VkImageMemoryBarrier b_pres = mk_barrier(
                    dst_sc, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_pres);
                d.EndCommandBuffer(cb);

                VkSemaphore wait_sems[2] = {sem_acquire[i], last_chain_sem};
                VkPipelineStageFlags wstages[2] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
                uint32_t wcnt = last_chain_sem ? 2u : 1u;

                const size_t psem_slot = psem_cursor;
                VkSemaphore psem = next_present_sem();
                const bool is_last_direct = (!need_blit_real && i == n_interp - 1);
                const size_t direct_psem_slot = psem_cursor;
                VkSemaphore chain_out_sem = is_last_direct ? next_present_sem() : sem_chain[i];
                VkSemaphore sig_sems[2] = {psem, chain_out_sem};

                VkSubmitInfo sub{};
                sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                sub.waitSemaphoreCount = wcnt;
                sub.pWaitSemaphores = wait_sems;
                sub.pWaitDstStageMask = wstages;
                sub.commandBufferCount = 1;
                sub.pCommandBuffers = &cb;
                sub.signalSemaphoreCount = 2;
                sub.pSignalSemaphores = sig_sems;
                VkResult isub_res = d.locked_queue_submit(queue, 1, &sub, is_last_direct ? fence_present : VK_NULL_HANDLE);
                if (isub_res != VK_SUCCESS) {
                    if (isub_res != VK_ERROR_DEVICE_LOST) {
                        (void)drain_pacer(/*flush_now=*/true, /*recreate_sems=*/false);
                        (void)d.locked_queue_wait_idle(queue);
                        if (last_chain_idx < sem_chain.size() && !recreate_semaphore(d, sem_chain[last_chain_idx])) {
                            usable = false;
                        }
                        usable = false;
                        if (signal_present_fences(d, queue, orig_info, consumed_wait_sems, false)) mark_wait_consumed();
                        return VK_ERROR_OUT_OF_DATE_KHR;
                    }
                    usable = false;
                    return VK_ERROR_DEVICE_LOST;
                }
                if (is_last_direct) {
                    present_fence_submitted = true;
                    direct_real_present_sem = chain_out_sem;
                    direct_real_psem_slot = direct_psem_slot;
                    last_chain_sem = VK_NULL_HANDLE;
                    last_chain_idx = UINT32_MAX;
                } else {
                    last_chain_sem = sem_chain[i];
                    last_chain_idx = i;
                }

                if (i > 0 && use_paced_burst) {
                    // Schedule interp[1..n-1] evenly at t_burst + i * slot_ns on the paced presenter thread
                    PacedPresentItem ip{};
                    ip.queue = queue;
                    ip.img_idx = aq_idx;
                    ip.wait_sem = psem;
                    ip.psem_slot = psem_slot;
                    ip.is_real = false;
                    ip.has_mode = inject_fifo;
                    ip.mode = VK_PRESENT_MODE_FIFO_KHR;
                    ip.target_tp = t_burst + std::chrono::duration_cast<Clock::duration>(
                        std::chrono::nanoseconds(static_cast<int64_t>(slot_ns * static_cast<double>(i))));
                    ensure_pacer_started();
                    {
                        std::lock_guard<std::mutex> plk(pacer_mu);
                        pacer_queue.push_back(ip);
                    }
                    pacer_cv.notify_one();
                    interp_presented++;
                } else {
                    PresentPNextPatcher interp_pnext;
                    VkPresentInfoKHR pi{};
                    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
                    pi.pNext = interp_pnext.build(nullptr, force_fifo, false, inject_fifo);
                    pi.waitSemaphoreCount = 1;
                    pi.pWaitSemaphores = &psem;
                    pi.swapchainCount = 1;
                    pi.pSwapchains = &swapchain;
                    pi.pImageIndices = &aq_idx;
                    VkResult pr = filter_wsi_result(d.locked_queue_present(queue, &pi), false);
                    if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) {
                        fps_out_cnt++;
                        interp_presented++;
                    } else {
                        if (pr == VK_ERROR_DEVICE_LOST) {
                            return pr;
                        }
                        (void)drain_pacer(/*flush_now=*/true, /*recreate_sems=*/false);
                        (void)d.locked_queue_wait_idle(queue);
                        if (!retire_and_replace_wsi_sem(d, sem_present[psem_slot])) usable = false;
                        if (is_last_direct) {
                            if (!recreate_semaphore(d, sem_present[direct_psem_slot])) usable = false;
                            direct_real_present_sem = VK_NULL_HANDLE;
                        } else if (last_chain_idx < sem_chain.size()) {
                            if (!recreate_semaphore(d, sem_chain[last_chain_idx])) usable = false;
                        }
                        last_chain_sem = VK_NULL_HANDLE;
                        last_chain_idx = UINT32_MAX;
                        if (signal_present_fences(d, queue, orig_info, consumed_wait_sems, false)) mark_wait_consumed();
                        return pr;
                    }
                }
            }
        }

        // ---- Step D: Present Real Frame (image_idx) ----
        VkSemaphore real_wait_sem = direct_real_present_sem;
        size_t real_psem_slot = direct_real_psem_slot;
        const size_t real_src_slot = present_prev_as_real ? pair_slot_b : curr_ring;

        if (need_blit_real) {
            // Blit buffered HR real frame (async prev or upscaled current) into sc_img
            d.ResetCommandBuffer(cmd_real, 0);
            d.BeginCommandBuffer(cmd_real, &cbi);
            VkImageMemoryBarrier br_pre[2] = {
                mk_barrier(src_imgs[real_src_slot].image, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(sc_img, virtual_sr ? 0 : VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           virtual_sr ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            d.CmdPipelineBarrier(cmd_real,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, br_pre);

            d.CmdBlitImage(cmd_real, src_imgs[real_src_slot].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           sc_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &full_blit, VK_FILTER_NEAREST);

            VkImageMemoryBarrier br_post[2] = {
                mk_barrier(src_imgs[real_src_slot].image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                mk_barrier(sc_img, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
            };
            d.CmdPipelineBarrier(cmd_real, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 2, br_post);
            d.EndCommandBuffer(cmd_real);

            const size_t psem_slot = psem_cursor;
            VkSemaphore psem = next_present_sem();
            VkPipelineStageFlags wstage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo sub{};
            sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            sub.waitSemaphoreCount = last_chain_sem ? 1u : 0u;
            sub.pWaitSemaphores = last_chain_sem ? &last_chain_sem : nullptr;
            sub.pWaitDstStageMask = last_chain_sem ? &wstage : nullptr;
            sub.commandBufferCount = 1;
            sub.pCommandBuffers = &cmd_real;
            sub.signalSemaphoreCount = 1;
            sub.pSignalSemaphores = &psem;
            VkResult rsub_res = d.locked_queue_submit(queue, 1, &sub, fence_present);
            if (rsub_res == VK_SUCCESS) {
                present_fence_submitted = true;
                real_wait_sem = psem;
                real_psem_slot = psem_slot;
            } else {
                if (rsub_res == VK_ERROR_DEVICE_LOST) {
                    usable = false;
                    return VK_ERROR_DEVICE_LOST;
                }
                (void)drain_pacer(/*flush_now=*/true, /*recreate_sems=*/false);
                (void)d.locked_queue_wait_idle(queue);
                if (last_chain_idx < sem_chain.size() && !recreate_semaphore(d, sem_chain[last_chain_idx])) {
                    usable = false;
                }
                if (signal_present_fences(d, queue, orig_info, consumed_wait_sems, false)) mark_wait_consumed();
                return VK_ERROR_OUT_OF_DATE_KHR;
            }
        }

        // If cmd_cap(k) was deferred past up_cb(k-1)+cmd_interp+cmd_real (Virtual SR+FG async),
        // submit it right now BEFORE presenting real so orig_info->pWaitSemaphores is consumed
        // while frame k-1's entire compute+blit pipeline runs head-of-line ahead of frame k's render!
        // Signal cap_done_sem and wait on it in QueuePresentKHR so neither lr_imgs[image_idx] nor
        // VkSwapchainPresentFenceInfoEXT can retire before cmd_cap(k) finishes reading lr_imgs[image_idx]!
        VkSemaphore cap_done_sem = VK_NULL_HANDLE;
        size_t cap_done_psem_slot = SIZE_MAX;
        if (defer_cap_after_composite && !cap_submitted) {
            cap_done_psem_slot = psem_cursor;
            cap_done_sem = next_present_sem();
            VkResult cap_res = submit_fg_capture(cap_done_sem);
            if (cap_res != VK_SUCCESS) {
                if (cap_res != VK_ERROR_DEVICE_LOST) {
                    (void)drain_pacer(/*flush_now=*/true, /*recreate_sems=*/false);
                    (void)d.locked_queue_wait_idle(queue);
                    if (real_psem_slot < sem_present.size()) {
                        if (!recreate_semaphore(d, sem_present[real_psem_slot])) usable = false;
                    }
                    if (signal_present_fences(d, queue, orig_info, false, false)) mark_wait_consumed();
                    return VK_ERROR_OUT_OF_DATE_KHR;
                }
                return VK_ERROR_DEVICE_LOST;
            }
        }

        frame_seq++;

        if (!usable) {
            (void)drain_pacer(/*flush_now=*/true, /*recreate_sems=*/false);
            (void)d.locked_queue_wait_idle(queue);
            if (real_psem_slot < sem_present.size()) {
                (void)recreate_semaphore(d, sem_present[real_psem_slot]);
            }
            if (cap_done_psem_slot < sem_present.size()) {
                (void)recreate_semaphore(d, sem_present[cap_done_psem_slot]);
            }
            if (signal_present_fences(d, queue, orig_info, consumed_wait_sems, false)) mark_wait_consumed();
            return VK_ERROR_OUT_OF_DATE_KHR;
        }

        auto kick_fg_feeder = [&]() {
            if (!pending_feeder_kick) return;
            ensure_feeder_started();
            {
                std::lock_guard<std::mutex> lk(feeder_mu);
                feeder_job = next_job;
                feeder_has_job = true;
                feeder_has_result = false;
            }
            feeder_cv.notify_one();
        };

        if (use_paced_burst && interp_presented > 0) {
            // Schedule real frame evenly at t_burst + interp_presented * slot_ns on the paced presenter thread!
            real_paced.queue = queue;
            real_paced.img_idx = image_idx;
            real_paced.wait_sem = real_wait_sem;
            real_paced.psem_slot = real_psem_slot;
            real_paced.wait_sem2 = cap_done_sem;
            real_paced.psem_slot2 = cap_done_psem_slot;
            real_paced.is_real = true;
            real_paced.target_tp = t_burst + std::chrono::duration_cast<Clock::duration>(
                std::chrono::nanoseconds(static_cast<int64_t>(slot_ns * static_cast<double>(interp_presented))));
            ensure_pacer_started();
            {
                std::lock_guard<std::mutex> plk(pacer_mu);
                pacer_queue.push_back(real_paced);
            }
            pacer_cv.notify_one();
            kick_fg_feeder();
            return VK_SUCCESS;
        }

        VkSemaphore final_wsems[2];
        uint32_t final_wcnt = 0;
        if (real_wait_sem) final_wsems[final_wcnt++] = real_wait_sem;
        if (cap_done_sem)  final_wsems[final_wcnt++] = cap_done_sem;

        PresentPNextPatcher fg_pnext;
        VkPresentInfoKHR final_pi{};
        final_pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        final_pi.pNext = fg_pnext.build(orig_info->pNext, force_fifo, virtual_sr, inject_fifo);
        final_pi.waitSemaphoreCount = final_wcnt;
        final_pi.pWaitSemaphores = (final_wcnt > 0) ? final_wsems : nullptr;
        final_pi.swapchainCount = 1;
        final_pi.pSwapchains = &swapchain;
        final_pi.pImageIndices = &image_idx;
        VkResult raw_final = d.locked_queue_present(queue, &final_pi);
        VkResult norm_final = is_synthetic_virtual_sr_mismatch(raw_final) ? VK_SUCCESS : raw_final;
        if (norm_final < 0 && norm_final != VK_ERROR_DEVICE_LOST) {
            (void)d.locked_queue_wait_idle(queue);
            // Retire WSI wait semaphores safely until after vkDestroySwapchainKHR; downstream WSI owns present fences.
            if (real_psem_slot < sem_present.size()) {
                if (!retire_and_replace_wsi_sem(d, sem_present[real_psem_slot])) usable = false;
            }
            if (cap_done_psem_slot < sem_present.size()) {
                if (!retire_and_replace_wsi_sem(d, sem_present[cap_done_psem_slot])) usable = false;
            }
        }
        VkResult final_res = filter_wsi_result(norm_final, need_recreate, orig_info->pNext);
        if (final_res == VK_SUCCESS || final_res == VK_SUBOPTIMAL_KHR) {
            fps_out_cnt++;
            kick_fg_feeder();
        }
        return final_res;
    }
};

// =========================================================================
// Global Layer State & Hooks
// =========================================================================
struct QueueInfo {
    VkDevice device = VK_NULL_HANDLE;
    uint32_t family = UINT32_MAX;
};

struct GlobalState {
    std::mutex mu;
    std::unordered_map<void*, std::shared_ptr<InstanceData>> instances;
    std::unordered_map<void*, std::shared_ptr<DeviceData>> devices;
    std::unordered_map<VkQueue, QueueInfo> queues;
    std::unordered_map<VkSwapchainKHR, std::shared_ptr<SwapchainState>> swapchains;
    bool proc_init = false;
    ProcessIdentity proc;
};

// Immortal heap-allocated singleton: safe across dlclose / process teardown order
GlobalState& gs() {
    static GlobalState* s = new GlobalState();
    return *s;
}

inline void* dispatch_key(void* handle) {
    return *reinterpret_cast<void**>(handle);
}

std::shared_ptr<InstanceData> find_instance_for_physdev_locked(GlobalState& g, VkPhysicalDevice physicalDevice) {
    if (physicalDevice != VK_NULL_HANDLE) {
        auto it = g.instances.find(dispatch_key(physicalDevice));
        if (it != g.instances.end()) return it->second;
    }
    if (g.instances.size() == 1) {
        return g.instances.begin()->second;
    }
    return nullptr;
}

bool should_suppress_sr_suboptimal(SwapchainState& st) {
    std::shared_ptr<DeviceData> d;
    VkSurfaceKHR surf = VK_NULL_HANDLE;
    VkExtent2D lr_ext{};
    bool gs_x11 = false;
    uint32_t win_xid = 0;
    {
        std::lock_guard<std::mutex> slk(st.mu);
        if (!st.virtual_sr || !st.dev) return false;
        d = st.dev;
        surf = st.surface;
        lr_ext = st.lr_extent;
        gs_x11 = st.gamescope_x11_surface;
        win_xid = st.x11_window;
    }
    // Under Gamescope XWayland, flip:true uses Mesa Wayland WSI (which returns VK_SUCCESS on
    // AcquireNextImage), whereas flip:false falls back to Mesa X11 WSI (which returns
    // VK_SUBOPTIMAL_KHR because the 1920x1080 pixmap exceeds the 1280x720 X11 window and gets
    // cropped!). Never suppress Gamescope X11 SUBOPTIMAL — let the app recreate into flip:true
    // or enter a brief uncropped-LR cooldown if flip:false persists.
    if (gs_x11 && is_gamescope_wsi_active()) {
        if (d) d->note_sr_nonbypass_suboptimal(surf);
        st.force_recreate_nonbypass.store(true, std::memory_order_release);
        std::fprintf(stderr, "[ally-fg-vk] AcquireNextImage VK_SUBOPTIMAL_KHR on Gamescope X11 Virtual SR (xid=0x%x); recreating out of non-bypass X11 fallback\n",
                     win_xid);
        return false;
    }
    if (!d || !d->inst || !d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR || surf == VK_NULL_HANDLE) {
        return false;
    }
    VkSurfaceCapabilitiesKHR caps{};
    if (d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR(d->physdev, surf, &caps) != VK_SUCCESS) {
        return false;
    }
    bool is_wl_dyn = (caps.currentExtent.width == 0xFFFFFFFFu && caps.currentExtent.height == 0xFFFFFFFFu);
    bool same_lr   = (caps.currentExtent.width == lr_ext.width && caps.currentExtent.height == lr_ext.height);
    return !is_wl_dyn && same_lr;
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateInstance(
        const VkInstanceCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkInstance* pInstance) {
    auto* layerInfo = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(pCreateInfo->pNext));
    while (layerInfo && (layerInfo->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO
            || layerInfo->function != VK_LAYER_LINK_INFO)) {
        layerInfo = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(layerInfo->pNext));
    }
    if (!layerInfo || !layerInfo->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr nextGIPA = layerInfo->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    layerInfo->u.pLayerInfo = layerInfo->u.pLayerInfo->pNext;

    auto nextCreate = reinterpret_cast<PFN_vkCreateInstance>(nextGIPA(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = nextCreate(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    auto inst = std::make_shared<InstanceData>();
    inst->instance = *pInstance;
    inst->nextGIPA = nextGIPA;
    inst->DestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(nextGIPA(*pInstance, "vkDestroyInstance"));
    inst->CreateDevice = reinterpret_cast<PFN_vkCreateDevice>(nextGIPA(*pInstance, "vkCreateDevice"));
    inst->GetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(nextGIPA(*pInstance, "vkGetPhysicalDeviceMemoryProperties"));
    inst->GetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(nextGIPA(*pInstance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    inst->GetPhysicalDeviceSurfaceCapabilitiesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(nextGIPA(*pInstance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
    inst->DestroySurfaceKHR = reinterpret_cast<PFN_vkDestroySurfaceKHR>(nextGIPA(*pInstance, "vkDestroySurfaceKHR"));
    inst->CreateXcbSurfaceKHR = reinterpret_cast<PFN_ally_vkCreateXcbSurfaceKHR>(nextGIPA(*pInstance, "vkCreateXcbSurfaceKHR"));
    inst->CreateXlibSurfaceKHR = reinterpret_cast<PFN_ally_vkCreateXlibSurfaceKHR>(nextGIPA(*pInstance, "vkCreateXlibSurfaceKHR"));

    auto& g = gs();
    std::lock_guard<std::mutex> lk(g.mu);
    if (!g.proc_init) {
        g.proc = identify_process();
        g.proc_init = true;
    }
    inst->active = g.proc.should_hook;
    g.instances[dispatch_key(*pInstance)] = std::move(inst);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ally_vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    if (instance == VK_NULL_HANDLE) return;
    PFN_vkDestroyInstance nextDestroy = nullptr;
    std::shared_ptr<InstanceData> dead_inst;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.instances.find(dispatch_key(instance));
        if (it != g.instances.end()) {
            nextDestroy = it->second->DestroyInstance;
            dead_inst = std::move(it->second);
            g.instances.erase(it);
        }
    }
    dead_inst.reset();
    if (nextDestroy) nextDestroy(instance, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateDevice(
        VkPhysicalDevice physicalDevice,
        const VkDeviceCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkDevice* pDevice) {
    auto* linkNode = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(pCreateInfo->pNext));
    while (linkNode && (linkNode->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO
            || linkNode->function != VK_LAYER_LINK_INFO)) {
        linkNode = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(linkNode->pNext));
    }
    if (!linkNode || !linkNode->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr nextGIPA = linkNode->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr nextGDPA = linkNode->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    linkNode->u.pLayerInfo = linkNode->u.pLayerInfo->pNext;

    PFN_vkSetDeviceLoaderData setLoaderData = nullptr;
    auto* cbNode = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(pCreateInfo->pNext));
    while (cbNode) {
        if (cbNode->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO
                && cbNode->function == VK_LOADER_DATA_CALLBACK) {
            setLoaderData = cbNode->u.pfnSetDeviceLoaderData;
            break;
        }
        cbNode = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(cbNode->pNext));
    }

    // Per Vulkan spec, vkCreateDevice is an instance-level command and must be queried
    // with a valid VkInstance handle (strict layers like lsfg-vk 2.x and openfg return
    // nullptr when passed VK_NULL_HANDLE).
    VkInstance vk_inst = VK_NULL_HANDLE;
    PFN_vkCreateDevice instCreate = nullptr;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        if (auto inst = find_instance_for_physdev_locked(g, physicalDevice)) {
            vk_inst = inst->instance;
            instCreate = inst->CreateDevice;
        }
    }

    PFN_vkCreateDevice nextCreate = nullptr;
    if (vk_inst != VK_NULL_HANDLE && nextGIPA) {
        nextCreate = reinterpret_cast<PFN_vkCreateDevice>(nextGIPA(vk_inst, "vkCreateDevice"));
    }
    if (!nextCreate && instCreate) {
        nextCreate = instCreate;
    }
    if (!nextCreate && nextGIPA) {
        nextCreate = reinterpret_cast<PFN_vkCreateDevice>(nextGIPA(VK_NULL_HANDLE, "vkCreateDevice"));
    }
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = nextCreate(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    auto dev = std::make_shared<DeviceData>();
    dev->device = *pDevice;
    dev->physdev = physicalDevice;
    dev->nextGDPA = nextGDPA;
    dev->setLoaderData = setLoaderData;

#define LOAD_DEV(fn) dev->fn = reinterpret_cast<PFN_vk##fn>(nextGDPA(*pDevice, "vk" #fn))
    LOAD_DEV(DestroyDevice);
    LOAD_DEV(GetDeviceQueue);
    LOAD_DEV(GetDeviceQueue2);
    LOAD_DEV(DeviceWaitIdle);
    LOAD_DEV(QueueWaitIdle);
    LOAD_DEV(QueueSubmit);
    LOAD_DEV(QueueSubmit2);
    LOAD_DEV(QueueSubmit2KHR);
    LOAD_DEV(QueueBindSparse);
    LOAD_DEV(QueuePresentKHR);
    LOAD_DEV(CreateSwapchainKHR);
    LOAD_DEV(DestroySwapchainKHR);
    LOAD_DEV(GetSwapchainImagesKHR);
    LOAD_DEV(AcquireNextImageKHR);
    LOAD_DEV(AcquireNextImage2KHR);
    LOAD_DEV(CreateImage);
    LOAD_DEV(DestroyImage);
    LOAD_DEV(GetImageMemoryRequirements);
    LOAD_DEV(BindImageMemory);
    LOAD_DEV(CreateImageView);
    LOAD_DEV(DestroyImageView);
    LOAD_DEV(CreateBuffer);
    LOAD_DEV(DestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements);
    LOAD_DEV(BindBufferMemory);
    LOAD_DEV(AllocateMemory);
    LOAD_DEV(FreeMemory);
    LOAD_DEV(MapMemory);
    LOAD_DEV(UnmapMemory);
    LOAD_DEV(CreateSampler);
    LOAD_DEV(DestroySampler);
    LOAD_DEV(CreateDescriptorSetLayout);
    LOAD_DEV(DestroyDescriptorSetLayout);
    LOAD_DEV(CreateDescriptorPool);
    LOAD_DEV(DestroyDescriptorPool);
    LOAD_DEV(AllocateDescriptorSets);
    LOAD_DEV(UpdateDescriptorSets);
    LOAD_DEV(CreatePipelineLayout);
    LOAD_DEV(DestroyPipelineLayout);
    LOAD_DEV(CreateShaderModule);
    LOAD_DEV(DestroyShaderModule);
    LOAD_DEV(CreateComputePipelines);
    LOAD_DEV(DestroyPipeline);
    LOAD_DEV(CreateCommandPool);
    LOAD_DEV(DestroyCommandPool);
    LOAD_DEV(AllocateCommandBuffers);
    LOAD_DEV(ResetCommandBuffer);
    LOAD_DEV(BeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer);
    LOAD_DEV(CmdPipelineBarrier);
    LOAD_DEV(CmdBlitImage);
    LOAD_DEV(CmdCopyImageToBuffer);
    LOAD_DEV(CmdCopyBufferToImage);
    LOAD_DEV(CmdBindPipeline);
    LOAD_DEV(CmdBindDescriptorSets);
    LOAD_DEV(CmdPushConstants);
    LOAD_DEV(CmdDispatch);
    LOAD_DEV(CreateSemaphore);
    LOAD_DEV(DestroySemaphore);
    LOAD_DEV(CreateFence);
    LOAD_DEV(DestroyFence);
    LOAD_DEV(GetFenceStatus);
    LOAD_DEV(WaitForFences);
    LOAD_DEV(ResetFences);
#undef LOAD_DEV

    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        if (auto inst = find_instance_for_physdev_locked(g, physicalDevice)) {
            dev->inst = inst;
            dev->active = inst->active && (dev->CreateSwapchainKHR != nullptr) && (dev->QueuePresentKHR != nullptr);
            if (dev->active && dev->inst->GetPhysicalDeviceMemoryProperties) {
                dev->inst->GetPhysicalDeviceMemoryProperties(physicalDevice, &dev->memProps);
            }
            if (dev->active && dev->inst->GetPhysicalDeviceQueueFamilyProperties) {
                uint32_t qf_cnt = 0;
                dev->inst->GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qf_cnt, nullptr);
                if (qf_cnt > 0) {
                    std::vector<VkQueueFamilyProperties> qprops(qf_cnt);
                    dev->inst->GetPhysicalDeviceQueueFamilyProperties(physicalDevice, &qf_cnt, qprops.data());
                    dev->queue_family_flags.resize(qf_cnt);
                    for (uint32_t i = 0; i < qf_cnt; ++i) {
                        dev->queue_family_flags[i] = qprops[i].queueFlags;
                    }
                }
            }
        }
        g.devices[dispatch_key(*pDevice)] = std::move(dev);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ally_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    if (device == VK_NULL_HANDLE) return;
    PFN_vkDestroyDevice nextDestroy = nullptr;
    std::vector<std::shared_ptr<SwapchainState>> dead_scs;
    std::shared_ptr<DeviceData> dead_dev;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        for (auto it = g.swapchains.begin(); it != g.swapchains.end(); ) {
            if (it->second->dev && it->second->dev->device == device) {
                dead_scs.push_back(std::move(it->second));
                it = g.swapchains.erase(it);
            } else {
                ++it;
            }
        }
        for (auto qit = g.queues.begin(); qit != g.queues.end(); ) {
            if (qit->second.device == device) {
                qit = g.queues.erase(qit);
            } else {
                ++qit;
            }
        }
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) {
            nextDestroy = it->second->DestroyDevice;
            dead_dev = std::move(it->second);
            g.devices.erase(it);
        }
    }
    for (auto& sc : dead_scs) {
        std::lock_guard<std::mutex> slk(sc->mu);
        sc->destroy_gpu();
        sc->usable = false;
        sc->dev.reset();
    }
    dead_scs.clear();
    if (dead_dev) dead_dev->destroy_fanout_sems();
    dead_dev.reset();
    if (nextDestroy) nextDestroy(device, pAllocator);
}

VKAPI_ATTR void VKAPI_CALL ally_vkGetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    if (device == VK_NULL_HANDLE) return;
    std::shared_ptr<DeviceData> d;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) d = it->second;
    }
    if (d && d->GetDeviceQueue) {
        d->GetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
        if (pQueue && *pQueue) {
            auto& g = gs();
            std::lock_guard<std::mutex> lk(g.mu);
            g.queues[*pQueue] = QueueInfo{device, queueFamilyIndex};
        }
    }
}

VKAPI_ATTR void VKAPI_CALL ally_vkGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* pQueueInfo, VkQueue* pQueue) {
    if (device == VK_NULL_HANDLE) return;
    std::shared_ptr<DeviceData> d;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) d = it->second;
    }
    if (d && d->GetDeviceQueue2) {
        d->GetDeviceQueue2(device, pQueueInfo, pQueue);
        if (pQueue && *pQueue && pQueueInfo) {
            auto& g = gs();
            std::lock_guard<std::mutex> lk(g.mu);
            g.queues[*pQueue] = QueueInfo{device, pQueueInfo->queueFamilyIndex};
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkQueueSubmit(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    if (queue == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto qit = g.queues.find(queue);
        if (qit != g.queues.end() && qit->second.device != VK_NULL_HANDLE) {
            auto it = g.devices.find(dispatch_key(qit->second.device));
            if (it != g.devices.end()) d = it->second;
        }
        if (!d) {
            auto it = g.devices.find(dispatch_key(queue));
            if (it != g.devices.end()) d = it->second;
        }
    }
    if (!d || !d->QueueSubmit) return VK_ERROR_INITIALIZATION_FAILED;
    auto qm = d->get_queue_mutex(queue);
    std::lock_guard<std::mutex> qlk(*qm);
    return d->QueueSubmit(queue, submitCount, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkQueueSubmit2(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence) {
    if (queue == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto qit = g.queues.find(queue);
        if (qit != g.queues.end() && qit->second.device != VK_NULL_HANDLE) {
            auto it = g.devices.find(dispatch_key(qit->second.device));
            if (it != g.devices.end()) d = it->second;
        }
        if (!d) {
            auto it = g.devices.find(dispatch_key(queue));
            if (it != g.devices.end()) d = it->second;
        }
    }
    if (!d || !d->QueueSubmit2) return VK_ERROR_INITIALIZATION_FAILED;
    auto qm = d->get_queue_mutex(queue);
    std::lock_guard<std::mutex> qlk(*qm);
    return d->QueueSubmit2(queue, submitCount, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkQueueSubmit2KHR(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo2* pSubmits, VkFence fence) {
    if (queue == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto qit = g.queues.find(queue);
        if (qit != g.queues.end() && qit->second.device != VK_NULL_HANDLE) {
            auto it = g.devices.find(dispatch_key(qit->second.device));
            if (it != g.devices.end()) d = it->second;
        }
        if (!d) {
            auto it = g.devices.find(dispatch_key(queue));
            if (it != g.devices.end()) d = it->second;
        }
    }
    if (!d || !d->QueueSubmit2KHR) return VK_ERROR_INITIALIZATION_FAILED;
    auto qm = d->get_queue_mutex(queue);
    std::lock_guard<std::mutex> qlk(*qm);
    return d->QueueSubmit2KHR(queue, submitCount, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkQueueBindSparse(
        VkQueue queue, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence) {
    if (queue == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto qit = g.queues.find(queue);
        if (qit != g.queues.end() && qit->second.device != VK_NULL_HANDLE) {
            auto it = g.devices.find(dispatch_key(qit->second.device));
            if (it != g.devices.end()) d = it->second;
        }
        if (!d) {
            auto it = g.devices.find(dispatch_key(queue));
            if (it != g.devices.end()) d = it->second;
        }
    }
    if (!d || !d->QueueBindSparse) return VK_ERROR_INITIALIZATION_FAILED;
    auto qm = d->get_queue_mutex(queue);
    std::lock_guard<std::mutex> qlk(*qm);
    return d->QueueBindSparse(queue, bindInfoCount, pBindInfo, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkQueueWaitIdle(VkQueue queue) {
    if (queue == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    std::vector<std::shared_ptr<SwapchainState>> scs;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto qit = g.queues.find(queue);
        if (qit != g.queues.end() && qit->second.device != VK_NULL_HANDLE) {
            auto it = g.devices.find(dispatch_key(qit->second.device));
            if (it != g.devices.end()) d = it->second;
        }
        if (!d) {
            auto it = g.devices.find(dispatch_key(queue));
            if (it != g.devices.end()) d = it->second;
        }
        if (d) {
            for (const auto& kv : g.swapchains) {
                if (kv.second && kv.second->dev == d) scs.push_back(kv.second);
            }
        }
    }
    // Flush any queued paced presents targeting this queue BEFORE calling QueueWaitIdle
    for (auto& sc : scs) {
        (void)sc->drain_pacer(/*flush_now=*/true, /*recreate_sems=*/false, queue);
    }
    if (!d || !d->QueueWaitIdle) return VK_ERROR_INITIALIZATION_FAILED;
    return d->locked_queue_wait_idle(queue);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkDeviceWaitIdle(VkDevice device) {
    if (device == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    std::vector<std::shared_ptr<SwapchainState>> scs;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) d = it->second;
        if (d) {
            for (const auto& kv : g.swapchains) {
                if (kv.second && kv.second->dev == d) scs.push_back(kv.second);
            }
        }
    }
    for (auto& sc : scs) {
        (void)sc->drain_pacer(/*flush_now=*/true, /*recreate_sems=*/false);
    }
    if (!d || !d->DeviceWaitIdle) return VK_ERROR_INITIALIZATION_FAILED;
    return d->DeviceWaitIdle(device);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateSwapchainKHR(
        VkDevice device,
        const VkSwapchainCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSwapchainKHR* pSwapchain) {
    if (device == VK_NULL_HANDLE || !pCreateInfo || !pSwapchain) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    std::shared_ptr<SwapchainState> old_st;
    ProcessIdentity proc;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it == g.devices.end()) return VK_ERROR_INITIALIZATION_FAILED;
        d = it->second;
        proc = g.proc;
        // Look up oldSwapchain without marking it retired until AFTER drain_pacer() finishes flushing
        // queued paced presents (otherwise Gamescope WSI synthetic OUT_OF_DATE on an in-flight present
        // fence would look like a real rejection and trigger VUID-vkQueueSubmit-fence-00064!).
        if (pCreateInfo->oldSwapchain != VK_NULL_HANDLE) {
            auto oit = g.swapchains.find(pCreateInfo->oldSwapchain);
            if (oit != g.swapchains.end()) {
                old_st = oit->second;
            }
        }
    }
    // Flush any queued paced presents on oldSwapchain BEFORE retiring it in CreateSwapchainKHR
    if (old_st) {
        (void)old_st->drain_pacer(/*flush_now=*/true, /*recreate_sems=*/false);
        old_st->retired.store(true, std::memory_order_release);
    }

    if (!d->CreateSwapchainKHR) return VK_ERROR_INITIALIZATION_FAILED;
    if (!d->active) {
        return d->CreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
    }

    const VkExtent2D lr_ext = pCreateInfo->imageExtent;
    allyfg::Config cfg = allyfg::load_config(proc.match_keys);

    std::vector<uint32_t> other_xids;
    const uint32_t win_xid = (d->inst) ? d->inst->get_x11_window(pCreateInfo->surface, &other_xids) : 0u;
    const bool gs_x11_surface = (win_xid != 0u) && is_gamescope_wsi_active();
    const bool hdr_cs = is_gamescope_hdr_colorspace(pCreateInfo->imageColorSpace);

    const bool stereo_or_protected = (pCreateInfo->imageArrayLayers > 1u)
        || ((pCreateInfo->flags & VK_SWAPCHAIN_CREATE_PROTECTED_BIT_KHR) != 0u);
    const bool can_hook = !stereo_or_protected && (lr_ext.width >= 320u && lr_ext.height >= 240u);
    const bool want_fg = can_hook && cfg.enabled;
    const bool want_sr = can_hook && cfg.upscale_enabled;
    uint32_t min_imgs = std::max(1u, pCreateInfo->minImageCount);

    // Passive zero-mutation passthrough when both FrameGen and Upscaling are OFF:
    // leaves minImageCount, imageUsage, and presentMode 100% untouched (zero extra VRAM,
    // zero crashes on games with fixed swapchain counts), while still tracking the swapchain
    // so toggling FG or Upscaling ON live mid-game triggers a single clean recreate.
    if (!want_fg && !want_sr) {
        VkResult res = d->CreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
        if (res != VK_SUCCESS) return res;
        if (can_hook) {
            VkExtent2D max_ext{16384u, 16384u};
            if (d->inst && d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR) {
                VkSurfaceCapabilitiesKHR caps{};
                if (d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR(d->physdev, pCreateInfo->surface, &caps) == VK_SUCCESS) {
                    max_ext = caps.maxImageExtent;
                    min_imgs = std::max(std::max(1u, caps.minImageCount), pCreateInfo->minImageCount);
                }
            }
            auto st = std::make_shared<SwapchainState>(
                d, pCreateInfo->surface, *pSwapchain, pCreateInfo->imageFormat,
                pCreateInfo->imageColorSpace,
                lr_ext, lr_ext, max_ext, min_imgs,
                false, false, win_xid, gs_x11_surface,
                false, false, true,
                false, pCreateInfo->presentMode,
                std::vector<VkImage>{}, std::vector<GpuImage>{}, proc);
            auto& g = gs();
            std::lock_guard<std::mutex> lk(g.mu);
            g.swapchains[*pSwapchain] = std::move(st);
        }
        return VK_SUCCESS;
    }

    // Check whether FIFO is allowed if VkSwapchainPresentModesCreateInfoEXT restricts modes
    bool fifo_ok = true;
    {
        auto* pm_node = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
        while (pm_node) {
            if (pm_node->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT) {
                auto* pmi = reinterpret_cast<const VkSwapchainPresentModesCreateInfoEXT*>(pm_node);
                fifo_ok = false;
                for (uint32_t j = 0; j < pmi->presentModeCount; ++j) {
                    if (pmi->pPresentModes[j] == VK_PRESENT_MODE_FIFO_KHR) {
                        fifo_ok = true;
                        break;
                    }
                }
                break;
            }
            pm_node = pm_node->pNext;
        }
    }

    VkSwapchainCreateInfoKHR mod = *pCreateInfo;
    bool try_virtual_sr = false;
    bool try_fg = false;
    bool forced_fifo = false;
    bool sr_create_failed = false;
    bool sr_deferred_non_bypass = false;
    bool fg_create_failed = false;
    VkExtent2D hr_ext = lr_ext;
    VkExtent2D max_ext{16384u, 16384u};

    if (d->has_graphics_compute_queue() && d->inst && d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR) {
        VkSurfaceCapabilitiesKHR caps{};
        if (d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR(d->physdev, mod.surface, &caps) == VK_SUCCESS) {
            max_ext = caps.maxImageExtent;
            min_imgs = std::max(std::max(1u, caps.minImageCount), pCreateInfo->minImageCount);
            const VkImageUsageFlags fg_req = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            const VkImageUsageFlags sr_req = VK_IMAGE_USAGE_TRANSFER_DST_BIT;

            // Evaluate SR first so we know final hr_ext before checking FG minimum resolution (512x288)
            if (want_sr) {
                if (!d->is_sr_disabled(pCreateInfo->surface)
                    && (caps.supportedUsageFlags & sr_req) == sr_req) {
                    VkExtent2D cand_hr = compute_upscale_target(lr_ext, cfg.upscale_target, caps.maxImageExtent);
                    if (cand_hr.width > lr_ext.width && cand_hr.height > lr_ext.height) {
                        bool bypass_ok = true;
                        if (gs_x11_surface) {
                            if (d->is_sr_nonbypass_cooldown(pCreateInfo->surface)
                                || !GamescopeXcbProbe::get().can_bypass(win_xid, hdr_cs, other_xids)) {
                                bypass_ok = false;
                            }
                        }
                        if (bypass_ok) {
                            hr_ext = cand_hr;
                            mod.imageUsage |= sr_req;
                            mod.imageExtent = hr_ext;
                            try_virtual_sr = true;
                        } else {
                            sr_deferred_non_bypass = true;
                            std::fprintf(stderr, "[ally-fg-vk] Deferring Virtual SR for xid=0x%x (Gamescope XWayland bypass unavailable; keeping native %ux%u uncropped)\n",
                                         win_xid, lr_ext.width, lr_ext.height);
                        }
                    }
                } else {
                    sr_create_failed = true;
                }
            }
            const bool fg_geom_ok = (hr_ext.width >= allyfg::MAX_ENC_W && hr_ext.height >= allyfg::MAX_ENC_H);
            if (want_fg && fg_geom_ok) {
                if ((caps.supportedUsageFlags & fg_req) == fg_req) {
                    mod.imageUsage |= fg_req;
                    // Reserve extra images for 2x/3x/4x live switching, capped at 8 (matching lsfg-vk / openfg)
                    uint32_t want = mod.minImageCount + 3u;
                    uint32_t cap = (caps.maxImageCount > 0) ? std::min(caps.maxImageCount, 8u) : 8u;
                    if (want > cap) want = cap;
                    mod.minImageCount = std::max(mod.minImageCount, want);
                    if (cfg.present_mode == allyfg::PresentModeCfg::Fifo && fifo_ok) {
                        mod.presentMode = VK_PRESENT_MODE_FIFO_KHR;
                        forced_fifo = true;
                    }
                    try_fg = true;
                } else {
                    fg_create_failed = true;
                }
            }
        }
    } else {
        if (want_fg) fg_create_failed = true;
        if (want_sr) sr_create_failed = true;
    }

    VkResult res = d->CreateSwapchainKHR(device, (try_fg || try_virtual_sr) ? &mod : pCreateInfo, pAllocator, pSwapchain);
    if (res != VK_SUCCESS && try_virtual_sr) {
        // Fallback 1: retry at LR extent (oldSwapchain is already retired on failed create per Vulkan spec)
        try_virtual_sr = false;
        sr_create_failed = true;
        mod.oldSwapchain = VK_NULL_HANDLE;
        mod.imageExtent = lr_ext;
        hr_ext = lr_ext;
        if (try_fg && lr_ext.width >= allyfg::MAX_ENC_W && lr_ext.height >= allyfg::MAX_ENC_H) {
            res = d->CreateSwapchainKHR(device, &mod, pAllocator, pSwapchain);
        } else {
            try_fg = false;
            forced_fifo = false;
            VkSwapchainCreateInfoKHR orig_retry = *pCreateInfo;
            orig_retry.oldSwapchain = VK_NULL_HANDLE;
            res = d->CreateSwapchainKHR(device, &orig_retry, pAllocator, pSwapchain);
        }
    }
    if (res != VK_SUCCESS && (try_fg || try_virtual_sr)) {
        // Fallback 2: retry unmodified createInfo (with null oldSwapchain) if bumped imageCount/usage was rejected
        try_virtual_sr = false;
        try_fg = false;
        forced_fifo = false;
        if (want_fg) fg_create_failed = true;
        if (want_sr) sr_create_failed = true;
        hr_ext = lr_ext;
        VkSwapchainCreateInfoKHR orig_retry = *pCreateInfo;
        orig_retry.oldSwapchain = VK_NULL_HANDLE;
        res = d->CreateSwapchainKHR(device, &orig_retry, pAllocator, pSwapchain);
    }
    if (res != VK_SUCCESS) return res;

    auto fallback_hr_to_lr = [&](bool non_bypass_defer = false) -> VkResult {
        if (d->DestroySwapchainKHR && *pSwapchain != VK_NULL_HANDLE) {
            d->DestroySwapchainKHR(device, *pSwapchain, pAllocator);
        }
        *pSwapchain = VK_NULL_HANDLE;
        mod.oldSwapchain = VK_NULL_HANDLE;
        mod.imageExtent = lr_ext;
        hr_ext = lr_ext;
        try_virtual_sr = false;
        if (non_bypass_defer) {
            sr_deferred_non_bypass = true;
        } else {
            sr_create_failed = true;
        }
        VkResult r2 = VK_ERROR_INITIALIZATION_FAILED;
        if (try_fg && lr_ext.width >= allyfg::MAX_ENC_W && lr_ext.height >= allyfg::MAX_ENC_H) {
            r2 = d->CreateSwapchainKHR(device, &mod, pAllocator, pSwapchain);
            if (r2 != VK_SUCCESS) {
                // Fallback 2: unmodified createInfo if bumped FG imageCount/usage was rejected at LR
                try_fg = false;
                forced_fifo = false;
                fg_create_failed = true;
                VkSwapchainCreateInfoKHR orig_retry = *pCreateInfo;
                orig_retry.oldSwapchain = VK_NULL_HANDLE;
                r2 = d->CreateSwapchainKHR(device, &orig_retry, pAllocator, pSwapchain);
            }
        } else {
            try_fg = false;
            forced_fifo = false;
            VkSwapchainCreateInfoKHR orig_retry = *pCreateInfo;
            orig_retry.oldSwapchain = VK_NULL_HANDLE;
            r2 = d->CreateSwapchainKHR(device, &orig_retry, pAllocator, pSwapchain);
        }
        return r2;
    };

    // Post-create XCB re-check: catch a microsecond race where Wine dropped _WINE_ALLOW_FLIP
    // right between our pre-check and Gamescope WSI's CreateSwapchainKHR.
    if (try_virtual_sr && gs_x11_surface && !GamescopeXcbProbe::get().can_bypass(win_xid, hdr_cs, other_xids)) {
        std::fprintf(stderr, "[ally-fg-vk] Post-create Gamescope bypass lost for xid=0x%x; recreating native %ux%u uncropped\n",
                     win_xid, lr_ext.width, lr_ext.height);
        res = fallback_hr_to_lr(/*non_bypass_defer=*/true);
        if (res != VK_SUCCESS) return res;
    }

    std::vector<VkImage> imgs;
    std::vector<GpuImage> v_lr_imgs;
    if ((try_fg || try_virtual_sr) && d->GetSwapchainImagesKHR) {
        uint32_t cnt = 0;
        if (d->GetSwapchainImagesKHR(device, *pSwapchain, &cnt, nullptr) == VK_SUCCESS && cnt > 0) {
            imgs.resize(cnt);
            if (d->GetSwapchainImagesKHR(device, *pSwapchain, &cnt, imgs.data()) != VK_SUCCESS) {
                imgs.clear();
            }
        }
        if (imgs.empty()) {
            if (try_virtual_sr) {
                try_fg = false;
                forced_fifo = false;
                if (want_fg) fg_create_failed = true;
                VkResult r2 = fallback_hr_to_lr();
                if (r2 != VK_SUCCESS) return r2;
            } else {
                try_fg = false;
                forced_fifo = false;
                if (want_fg) fg_create_failed = true;
            }
        } else if (try_virtual_sr) {
            // Forward VkImageFormatListCreateInfo if game requested mutable swapchain formats (DXVK/vkd3d-proton!),
            // and also add paired *_UNORM format when sc_format is *_SRGB so sr_upscale.comp samples perceptual sRGB!
            VkImageFormatListCreateInfo orig_fmt_list{};
            const void* orig_lr_pnext = nullptr;
            std::vector<VkFormat> unorm_fmt_vec;
            auto* pn = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
            while (pn) {
                if (pn->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                    auto* src_fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(pn);
                    orig_fmt_list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
                    orig_fmt_list.pNext = nullptr;
                    orig_fmt_list.viewFormatCount = src_fl->viewFormatCount;
                    orig_fmt_list.pViewFormats = src_fl->pViewFormats;
                    orig_lr_pnext = &orig_fmt_list;
                    for (uint32_t fi = 0; fi < src_fl->viewFormatCount && src_fl->pViewFormats; ++fi) {
                        unorm_fmt_vec.push_back(src_fl->pViewFormats[fi]);
                    }
                    break;
                }
                pn = pn->pNext;
            }
            const bool is_mutable = (pCreateInfo->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0;
            VkImageCreateFlags orig_lr_flags = is_mutable
                ? (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
                : 0u;
            VkImageUsageFlags lr_usage = pCreateInfo->imageUsage
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            // When EXTENDED_USAGE is set, constrain our internal sampler view strictly to SAMPLED_BIT
            // so sRGB base formats with STORAGE_BIT on the image never violate Vulkan imageView rules.
            VkImageUsageFlags orig_lr_view_usage = is_mutable ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) : 0u;

            const VkFormat unorm_fmt = srgb_to_unorm_format(pCreateInfo->imageFormat);
            VkImageFormatListCreateInfo unorm_fmt_list{};
            VkImageCreateFlags unorm_lr_flags = orig_lr_flags | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            if (unorm_fmt != VK_FORMAT_UNDEFINED) {
                auto add_uniq = [&](VkFormat f) {
                    if (std::find(unorm_fmt_vec.begin(), unorm_fmt_vec.end(), f) == unorm_fmt_vec.end()) {
                        unorm_fmt_vec.push_back(f);
                    }
                };
                add_uniq(pCreateInfo->imageFormat);
                add_uniq(unorm_fmt);
                unorm_fmt_list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
                unorm_fmt_list.pNext = nullptr;
                unorm_fmt_list.viewFormatCount = static_cast<uint32_t>(unorm_fmt_vec.size());
                unorm_fmt_list.pViewFormats = unorm_fmt_vec.data();
            }

            v_lr_imgs.resize(imgs.size());
            bool all_ok = true;
            for (size_t i = 0; i < imgs.size(); ++i) {
                bool created = false;
                if (unorm_fmt != VK_FORMAT_UNDEFINED) {
                    created = v_lr_imgs[i].create(*d, lr_ext.width, lr_ext.height, pCreateInfo->imageFormat,
                                                  lr_usage, unorm_lr_flags, &unorm_fmt_list, orig_lr_view_usage,
                                                  pCreateInfo->imageSharingMode,
                                                  pCreateInfo->queueFamilyIndexCount,
                                                  pCreateInfo->pQueueFamilyIndices,
                                                  unorm_fmt);
                }
                if (!created) {
                    created = v_lr_imgs[i].create(*d, lr_ext.width, lr_ext.height, pCreateInfo->imageFormat,
                                                  lr_usage, orig_lr_flags, orig_lr_pnext, orig_lr_view_usage,
                                                  pCreateInfo->imageSharingMode,
                                                  pCreateInfo->queueFamilyIndexCount,
                                                  pCreateInfo->pQueueFamilyIndices);
                }
                if (!created) {
                    all_ok = false;
                    break;
                }
            }
            if (!all_ok) {
                for (auto& im : v_lr_imgs) im.destroy(*d);
                v_lr_imgs.clear();
                res = fallback_hr_to_lr();
                if (res != VK_SUCCESS) return res;
                imgs.clear();
                if (try_fg) {
                    uint32_t cnt2 = 0;
                    if (d->GetSwapchainImagesKHR(device, *pSwapchain, &cnt2, nullptr) == VK_SUCCESS && cnt2 > 0) {
                        imgs.resize(cnt2);
                        if (d->GetSwapchainImagesKHR(device, *pSwapchain, &cnt2, imgs.data()) != VK_SUCCESS) {
                            imgs.clear();
                            try_fg = false;
                            forced_fifo = false;
                            fg_create_failed = true;
                        }
                    } else {
                        try_fg = false;
                        forced_fifo = false;
                        fg_create_failed = true;
                    }
                }
            }
        }
    }

    auto st = std::make_shared<SwapchainState>(
        d, pCreateInfo->surface, *pSwapchain, mod.imageFormat,
        pCreateInfo->imageColorSpace,
        hr_ext, lr_ext, max_ext, min_imgs,
        sr_create_failed, sr_deferred_non_bypass, win_xid, gs_x11_surface,
        try_fg, fg_create_failed, fifo_ok,
        forced_fifo, pCreateInfo->presentMode,
        std::move(imgs), std::move(v_lr_imgs), proc);
    auto& g = gs();
    std::lock_guard<std::mutex> lk(g.mu);
    g.swapchains[*pSwapchain] = std::move(st);
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkGetSwapchainImagesKHR(
        VkDevice device,
        VkSwapchainKHR swapchain,
        uint32_t* pSwapchainImageCount,
        VkImage* pSwapchainImages) {
    if (device == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    std::shared_ptr<SwapchainState> st;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) d = it->second;
        auto sit = g.swapchains.find(swapchain);
        if (sit != g.swapchains.end()) st = sit->second;
    }
    if (st) {
        std::lock_guard<std::mutex> slk(st->mu);
        if (st->virtual_sr && !st->lr_imgs.empty()) {
            const uint32_t total = static_cast<uint32_t>(st->lr_imgs.size());
            if (!pSwapchainImages) {
                *pSwapchainImageCount = total;
                return VK_SUCCESS;
            }
            const uint32_t n = std::min(*pSwapchainImageCount, total);
            for (uint32_t i = 0; i < n; ++i) {
                pSwapchainImages[i] = st->lr_imgs[i].image;
            }
            *pSwapchainImageCount = n;
            return (n < total) ? VK_INCOMPLETE : VK_SUCCESS;
        }
    }
    if (d && d->GetSwapchainImagesKHR) {
        return d->GetSwapchainImagesKHR(device, swapchain, pSwapchainImageCount, pSwapchainImages);
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkAcquireNextImageKHR(
        VkDevice device,
        VkSwapchainKHR swapchain,
        uint64_t timeout,
        VkSemaphore semaphore,
        VkFence fence,
        uint32_t* pImageIndex) {
    if (device == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    std::shared_ptr<SwapchainState> st;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) d = it->second;
        auto sit = g.swapchains.find(swapchain);
        if (sit != g.swapchains.end()) st = sit->second;
    }
    if (!d || !d->AcquireNextImageKHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = d->AcquireNextImageKHR(device, swapchain, timeout, semaphore, fence, pImageIndex);
    if (st && r == VK_SUBOPTIMAL_KHR && should_suppress_sr_suboptimal(*st)) {
        return VK_SUCCESS;
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkAcquireNextImage2KHR(
        VkDevice device,
        const VkAcquireNextImageInfoKHR* pAcquireInfo,
        uint32_t* pImageIndex) {
    if (device == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    std::shared_ptr<SwapchainState> st;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) d = it->second;
        if (pAcquireInfo) {
            auto sit = g.swapchains.find(pAcquireInfo->swapchain);
            if (sit != g.swapchains.end()) st = sit->second;
        }
    }
    if (!d || !d->AcquireNextImage2KHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = d->AcquireNextImage2KHR(device, pAcquireInfo, pImageIndex);
    if (st && r == VK_SUBOPTIMAL_KHR && should_suppress_sr_suboptimal(*st)) {
        return VK_SUCCESS;
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL ally_vkDestroySwapchainKHR(
        VkDevice device,
        VkSwapchainKHR swapchain,
        const VkAllocationCallbacks* pAllocator) {
    if (device == VK_NULL_HANDLE) return;
    std::shared_ptr<DeviceData> d;
    std::shared_ptr<SwapchainState> dead;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) d = it->second;
        if (swapchain != VK_NULL_HANDLE) {
            auto sit = g.swapchains.find(swapchain);
            if (sit != g.swapchains.end()) {
                dead = std::move(sit->second);
                g.swapchains.erase(sit);
            }
        }
    }
    if (dead) {
        std::lock_guard<std::mutex> slk(dead->mu);
        // Destroy images/pools/fences first, but defer WSI present/acquire semaphores until AFTER
        // vkDestroySwapchainKHR so WSI finishes waiting on them (VUID-vkDestroySemaphore-semaphore-05149).
        dead->destroy_gpu(/*defer_wsi_sems=*/true);
        dead->usable = false;
        dead->dev.reset();
    }
    if (d && d->DestroySwapchainKHR) d->DestroySwapchainKHR(device, swapchain, pAllocator);
    if (dead && d) {
        std::lock_guard<std::mutex> slk(dead->mu);
        dead->destroy_deferred_sems(*d);
    }
    dead.reset();
}

struct MultiPresentPNextSlicer {
    VkSwapchainPresentFenceInfoEXT fence_s{};
    VkSwapchainPresentModeInfoEXT  mode_s{};
    VkPresentIdKHR                 id_s{};
    VkPresentRegionsKHR            reg_s{};
    VkDeviceGroupPresentInfoKHR    dg_s{};

    const void* build(const void* orig_pnext, uint32_t idx) {
        if (!orig_pnext) return nullptr;
        std::vector<VkBaseOutStructure*> chain;
        bool uf = false, um = false, ui = false, ur = false, ud = false;
        for (auto* p = reinterpret_cast<const VkBaseInStructure*>(orig_pnext); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT && !uf) {
                auto* src = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(p);
                if (idx < src->swapchainCount && src->pFences) {
                    fence_s = {};
                    fence_s.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT;
                    fence_s.swapchainCount = 1;
                    fence_s.pFences = &src->pFences[idx];
                    uf = true;
                    chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&fence_s));
                }
            } else if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT && !um) {
                auto* src = reinterpret_cast<const VkSwapchainPresentModeInfoEXT*>(p);
                if (idx < src->swapchainCount && src->pPresentModes) {
                    mode_s = {};
                    mode_s.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT;
                    mode_s.swapchainCount = 1;
                    mode_s.pPresentModes = &src->pPresentModes[idx];
                    um = true;
                    chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&mode_s));
                }
            } else if (p->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR && !ui) {
                auto* src = reinterpret_cast<const VkPresentIdKHR*>(p);
                if (idx < src->swapchainCount && src->pPresentIds) {
                    id_s = {};
                    id_s.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
                    id_s.swapchainCount = 1;
                    id_s.pPresentIds = &src->pPresentIds[idx];
                    ui = true;
                    chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&id_s));
                }
            } else if (p->sType == VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR && !ur) {
                auto* src = reinterpret_cast<const VkPresentRegionsKHR*>(p);
                if (idx < src->swapchainCount && src->pRegions) {
                    reg_s = {};
                    reg_s.sType = VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR;
                    reg_s.swapchainCount = 1;
                    reg_s.pRegions = &src->pRegions[idx];
                    ur = true;
                    chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&reg_s));
                }
            } else if (p->sType == VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR && !ud) {
                auto* src = reinterpret_cast<const VkDeviceGroupPresentInfoKHR*>(p);
                if (idx < src->swapchainCount && src->pDeviceMasks) {
                    dg_s = {};
                    dg_s.sType = VK_STRUCTURE_TYPE_DEVICE_GROUP_PRESENT_INFO_KHR;
                    dg_s.swapchainCount = 1;
                    dg_s.pDeviceMasks = &src->pDeviceMasks[idx];
                    dg_s.mode = src->mode;
                    ud = true;
                    chain.push_back(reinterpret_cast<VkBaseOutStructure*>(&dg_s));
                }
            }
        }
        if (chain.empty()) return nullptr;
        for (size_t k = 0; k + 1 < chain.size(); ++k) {
            chain[k]->pNext = chain[k + 1];
        }
        chain.back()->pNext = nullptr;
        return chain.front();
    }
};

VKAPI_ATTR VkResult VKAPI_CALL ally_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    if (!pPresentInfo || pPresentInfo->swapchainCount == 0) return VK_SUCCESS;
    if (queue == VK_NULL_HANDLE) return VK_ERROR_INITIALIZATION_FAILED;
    if (pPresentInfo->swapchainCount == 1) {
        std::shared_ptr<SwapchainState> st;
        uint32_t qf = UINT32_MAX;
        {
            auto& g = gs();
            std::lock_guard<std::mutex> lk(g.mu);
            auto sit = g.swapchains.find(pPresentInfo->pSwapchains[0]);
            if (sit != g.swapchains.end()) st = sit->second;
            auto qit = g.queues.find(queue);
            if (qit != g.queues.end()) qf = qit->second.family;
        }
        if (st) {
            VkResult r = st->present(queue, qf, pPresentInfo, pPresentInfo->pImageIndices[0]);
            if (pPresentInfo->pResults) pPresentInfo->pResults[0] = r;
            return r;
        }
    } else {
        // Multi-swapchain present: if any swapchain uses virtual_sr or active FG, fan out wait semaphores
        // and slice per-swapchain pNext entries so every swapchain synchronizes & signals fences properly.
        std::vector<std::shared_ptr<SwapchainState>> states(pPresentInfo->swapchainCount);
        bool any_hooked = false;
        uint32_t qf = UINT32_MAX;
        std::shared_ptr<DeviceData> d;
        {
            auto& g = gs();
            std::lock_guard<std::mutex> lk(g.mu);
            for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
                auto sit = g.swapchains.find(pPresentInfo->pSwapchains[i]);
                if (sit != g.swapchains.end()) {
                    states[i] = sit->second;
                    if (states[i]->virtual_sr || states[i]->sc_fg_ready) any_hooked = true;
                }
            }
            auto qit = g.queues.find(queue);
            if (qit != g.queues.end()) {
                qf = qit->second.family;
                auto it = g.devices.find(dispatch_key(qit->second.device));
                if (it != g.devices.end()) d = it->second;
            }
            if (!d) {
                auto it = g.devices.find(dispatch_key(queue));
                if (it != g.devices.end()) d = it->second;
            }
        }
        // Even if every swapchain started passively (FG & Upscaling OFF), poll config throttled
        // so enabling FG or Upscaling live mid-game triggers a clean recreate!
        if (!any_hooked) {
            for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
                if (states[i]) {
                    std::lock_guard<std::mutex> slk(states[i]->mu);
                    if (states[i]->cfg_watch.poll_reload_throttled(150)) {
                        states[i]->live_recreate_sent = false;
                        states[i]->recreate_retry_frames = 0;
                        states[i]->recreate_retry_count = 0;
                    }
                    const allyfg::Config c = states[i]->cfg_watch.get();
                    if (c.enabled || c.upscale_enabled) {
                        any_hooked = true;
                        break;
                    }
                }
            }
        }
        if (any_hooked) {
            std::vector<VkSemaphore> fan_sems;
            std::vector<size_t> fan_slots;
            bool fanned_out = false;
            if (pPresentInfo->waitSemaphoreCount > 0 && d && d->QueueSubmit
                && d->alloc_fanout_sems(pPresentInfo->swapchainCount, fan_sems, fan_slots)) {
                std::vector<VkPipelineStageFlags> wstages(pPresentInfo->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                VkSubmitInfo fsub{};
                fsub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                fsub.waitSemaphoreCount = pPresentInfo->waitSemaphoreCount;
                fsub.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
                fsub.pWaitDstStageMask = wstages.data();
                fsub.signalSemaphoreCount = static_cast<uint32_t>(fan_sems.size());
                fsub.pSignalSemaphores = fan_sems.data();
                VkResult fsub_res = d->locked_queue_submit(queue, 1, &fsub, VK_NULL_HANDLE);
                if (fsub_res == VK_SUCCESS) {
                    fanned_out = true;
                } else if (fsub_res == VK_ERROR_DEVICE_LOST) {
                    if (pPresentInfo->pResults) {
                        for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
                            pPresentInfo->pResults[i] = fsub_res;
                        }
                    }
                    return fsub_res;
                }
            }

            // NEVER call vkDeviceWaitIdle in QueuePresentKHR (races concurrent app queues);
            // fall back cleanly to waiting only on this present queue if fanout semaphore alloc failed.
            if (!fanned_out && pPresentInfo->waitSemaphoreCount > 0 && d && d->QueueWaitIdle) {
                (void)d->locked_queue_wait_idle(queue);
            }

            std::vector<bool> fan_failed(pPresentInfo->swapchainCount, false);
            bool any_fan_failed = false;
            VkResult worst = VK_SUCCESS;
            for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
                MultiPresentPNextSlicer slicer;
                VkPresentInfoKHR sub_pi{};
                sub_pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
                sub_pi.pNext = slicer.build(pPresentInfo->pNext, i);
                if (fanned_out) {
                    sub_pi.waitSemaphoreCount = 1u;
                    sub_pi.pWaitSemaphores = &fan_sems[i];
                } else {
                    sub_pi.waitSemaphoreCount = (i == 0) ? pPresentInfo->waitSemaphoreCount : 0u;
                    sub_pi.pWaitSemaphores = (i == 0) ? pPresentInfo->pWaitSemaphores : nullptr;
                }
                sub_pi.swapchainCount = 1;
                sub_pi.pSwapchains = &pPresentInfo->pSwapchains[i];
                sub_pi.pImageIndices = &pPresentInfo->pImageIndices[i];
                VkResult r = VK_ERROR_INITIALIZATION_FAILED;
                bool wait_consumed = false;
                if (states[i]) {
                    r = states[i]->present(queue, qf, &sub_pi, pPresentInfo->pImageIndices[i], &wait_consumed);
                } else if (d && d->QueuePresentKHR) {
                    r = d->locked_queue_present(queue, &sub_pi);
                    wait_consumed = (r >= 0);
                }
                if (pPresentInfo->pResults) pPresentInfo->pResults[i] = r;
                if (fanned_out && !wait_consumed) {
                    fan_failed[i] = true;
                    any_fan_failed = true;
                }
                if (r < 0) {
                    worst = r;
                } else if (worst == VK_SUCCESS && r != VK_SUCCESS) {
                    worst = r;
                }
            }
            if (fanned_out && d) {
                if (any_fan_failed && worst != VK_ERROR_DEVICE_LOST) {
                    (void)d->locked_queue_wait_idle(queue);
                    for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
                        if (fan_failed[i]) d->recreate_fanout_sem(fan_slots[i]);
                    }
                } else if (pPresentInfo->swapchainCount > DeviceData::FANOUT_SEM_RING / 4 && worst != VK_ERROR_DEVICE_LOST) {
                    (void)d->locked_queue_wait_idle(queue);
                }
            }
            return worst;
        }
    }
    std::shared_ptr<DeviceData> d;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto qit = g.queues.find(queue);
        if (qit != g.queues.end() && qit->second.device != VK_NULL_HANDLE) {
            auto it = g.devices.find(dispatch_key(qit->second.device));
            if (it != g.devices.end()) d = it->second;
        }
        if (!d) {
            auto it = g.devices.find(dispatch_key(queue));
            if (it != g.devices.end()) d = it->second;
        }
    }
    if (d && d->QueuePresentKHR) return d->locked_queue_present(queue, pPresentInfo);
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateXcbSurfaceKHR(
        VkInstance instance,
        const AllyVkXcbSurfaceCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSurfaceKHR* pSurface) {
    std::shared_ptr<InstanceData> inst;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.instances.find(dispatch_key(instance));
        if (it != g.instances.end()) inst = it->second;
    }
    if (!inst || !inst->CreateXcbSurfaceKHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = inst->CreateXcbSurfaceKHR(instance, pCreateInfo, pAllocator, pSurface);
    if (res == VK_SUCCESS && pCreateInfo && pSurface && *pSurface != VK_NULL_HANDLE) {
        inst->record_x11_surface(*pSurface, pCreateInfo->window);
    }
    return res;
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateXlibSurfaceKHR(
        VkInstance instance,
        const AllyVkXlibSurfaceCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSurfaceKHR* pSurface) {
    std::shared_ptr<InstanceData> inst;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.instances.find(dispatch_key(instance));
        if (it != g.instances.end()) inst = it->second;
    }
    if (!inst || !inst->CreateXlibSurfaceKHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = inst->CreateXlibSurfaceKHR(instance, pCreateInfo, pAllocator, pSurface);
    if (res == VK_SUCCESS && pCreateInfo && pSurface && *pSurface != VK_NULL_HANDLE) {
        inst->record_x11_surface(*pSurface, static_cast<uint32_t>(pCreateInfo->window));
    }
    return res;
}

VKAPI_ATTR void VKAPI_CALL ally_vkDestroySurfaceKHR(
        VkInstance instance,
        VkSurfaceKHR surface,
        const VkAllocationCallbacks* pAllocator) {
    std::shared_ptr<InstanceData> inst;
    std::vector<std::shared_ptr<DeviceData>> devs;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.instances.find(dispatch_key(instance));
        if (it != g.instances.end()) inst = it->second;
        for (const auto& kv : g.devices) {
            if (kv.second && kv.second->inst == inst) {
                devs.push_back(kv.second);
            }
        }
    }
    if (inst) {
        inst->erase_x11_surface(surface);
    }
    for (auto& d : devs) {
        d->clear_sr_disabled(surface);
    }
    if (inst && inst->DestroySurfaceKHR) {
        inst->DestroySurfaceKHR(instance, surface, pAllocator);
    }
}

PFN_vkVoidFunction lookup_device_hook(const char* pName) {
    if (std::strcmp(pName, "vkGetDeviceQueue") == 0)        return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceQueue);
    if (std::strcmp(pName, "vkGetDeviceQueue2") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceQueue2);
    if (std::strcmp(pName, "vkQueueSubmit") == 0)           return reinterpret_cast<PFN_vkVoidFunction>(ally_vkQueueSubmit);
    if (std::strcmp(pName, "vkQueueSubmit2") == 0)          return reinterpret_cast<PFN_vkVoidFunction>(ally_vkQueueSubmit2);
    if (std::strcmp(pName, "vkQueueSubmit2KHR") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(ally_vkQueueSubmit2KHR);
    if (std::strcmp(pName, "vkQueueBindSparse") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(ally_vkQueueBindSparse);
    if (std::strcmp(pName, "vkQueueWaitIdle") == 0)         return reinterpret_cast<PFN_vkVoidFunction>(ally_vkQueueWaitIdle);
    if (std::strcmp(pName, "vkDeviceWaitIdle") == 0)        return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDeviceWaitIdle);
    if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)    return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateSwapchainKHR);
    if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0)   return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroySwapchainKHR);
    if (std::strcmp(pName, "vkGetSwapchainImagesKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetSwapchainImagesKHR);
    if (std::strcmp(pName, "vkAcquireNextImageKHR") == 0)   return reinterpret_cast<PFN_vkVoidFunction>(ally_vkAcquireNextImageKHR);
    if (std::strcmp(pName, "vkAcquireNextImage2KHR") == 0)  return reinterpret_cast<PFN_vkVoidFunction>(ally_vkAcquireNextImage2KHR);
    if (std::strcmp(pName, "vkQueuePresentKHR") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(ally_vkQueuePresentKHR);
    return nullptr;
}

} // namespace

extern "C" {

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ally_vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceProcAddr);
    if (device == VK_NULL_HANDLE) return nullptr;
    if (std::strcmp(pName, "vkDestroyDevice") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroyDevice);

    PFN_vkGetDeviceProcAddr nextGDPA = nullptr;
    bool dev_active = false;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it != g.devices.end()) {
            nextGDPA = it->second->nextGDPA;
            dev_active = it->second->active;
        }
    }
    PFN_vkVoidFunction nextFn = nextGDPA ? nextGDPA(device, pName) : nullptr;
    if (!nextFn) return nullptr;
    if (dev_active) {
        if (PFN_vkVoidFunction hook = lookup_device_hook(pName)) return hook;
    }
    return nextFn;
}

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ally_vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetInstanceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)      return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateInstance);
    if (instance == VK_NULL_HANDLE) return nullptr;

    if (std::strcmp(pName, "vkCreateDevice") == 0)        return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateDevice);
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)   return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyInstance") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroyInstance);
    if (std::strcmp(pName, "vkDestroyDevice") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroyDevice);

    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    bool inst_active = false;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.instances.find(dispatch_key(instance));
        if (it != g.instances.end()) {
            nextGIPA = it->second->nextGIPA;
            inst_active = it->second->active;
        }
    }
    PFN_vkVoidFunction nextFn = nextGIPA ? nextGIPA(instance, pName) : nullptr;
    if (!nextFn) return nullptr;
    if (inst_active) {
        if (std::strcmp(pName, "vkCreateXcbSurfaceKHR") == 0) {
            return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateXcbSurfaceKHR);
        }
        if (std::strcmp(pName, "vkCreateXlibSurfaceKHR") == 0) {
            return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateXlibSurfaceKHR);
        }
        if (std::strcmp(pName, "vkDestroySurfaceKHR") == 0) {
            return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroySurfaceKHR);
        }
        if (PFN_vkVoidFunction hook = lookup_device_hook(pName)) return hook;
    }
    return nextFn;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion >= 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
        pVersionStruct->pfnGetInstanceProcAddr = ally_vkGetInstanceProcAddr;
        pVersionStruct->pfnGetDeviceProcAddr = ally_vkGetDeviceProcAddr;
        pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    }
    return VK_SUCCESS;
}

} // extern "C"
