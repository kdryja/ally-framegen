// libally_fg_vk.so — Zero-dependency Vulkan implicit layer for Ally FrameGen (AMD XDNA 2 NPU)
// Clean-room C++17 implementation (MIT License)

#define VK_NO_PROTOTYPES
#include "../third_party/include/vulkan/vk_layer.h"
#include "../third_party/include/vulkan/vulkan.h"

#include "../common/config.hpp"
#include "../common/ipc.hpp"
#include "dualpyr_4tap_spv.hpp"
#include "sr_upscale_spv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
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

    // Hard opt-outs: explicit disable or active LSFG-VK env
    if (const char* dis = std::getenv("DISABLE_ALLY_FG"); dis && std::string(dis) == "1") {
        id.should_hook = false;
        return id;
    }
    if (std::getenv("LSFGVK_ENV") != nullptr || std::getenv("LSFGVK_PROFILE") != nullptr
        || std::getenv("LSFG_PROCESS") != nullptr) {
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
        // are already zero-filled by the kernel (no 24.7 MB memset needed).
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
            close(sfd);
            munmap(ptr, sizeof(allyfg::ShmRegion));
            close(mfd);
            return false;
        }

        sock_fd_ = sfd;
        shm_fd_ = mfd;
        shm_ = reg;
        in_flight_ = false;
        sr_in_flight_ = false;
        in_flight_op_ = 0;
        got_first_vfi_ = false;
        got_first_sr_ = false;
        got_first_omni_ = false;
        connect_epoch_++;
        std::fprintf(stderr, "[ally-fg-vk] Connected to ally-fg-npud (%s) for '%s' (tsr=%s, omni=%s)\n",
                     spath.c_str(), app_name_.c_str(),
                     (reg->has_sr_model & allyfg::CAP_SR_TSR) ? "yes" : "no",
                     (reg->has_sr_model & allyfg::CAP_SR_OMNI) ? "yes" : "no");
        return true;
    }

    void disconnect() {
        in_flight_ = false;
        sr_in_flight_ = false;
        in_flight_op_ = 0;
        got_first_vfi_ = false;
        got_first_sr_ = false;
        got_first_omni_ = false;
        if (shm_ && shm_ != MAP_FAILED) munmap(shm_, sizeof(allyfg::ShmRegion));
        shm_ = nullptr;
        if (shm_fd_ >= 0) close(shm_fd_);
        shm_fd_ = -1;
        if (sock_fd_ >= 0) close(sock_fd_);
        sock_fd_ = -1;
    }

    allyfg::ShmRegion* shm() { return shm_; }
    uint64_t connect_epoch() const { return connect_epoch_; }
    bool has_tsr_model() const { return shm_ && (shm_->has_sr_model & allyfg::CAP_SR_TSR) != 0; }
    bool has_omni_model() const { return shm_ && (shm_->has_sr_model & allyfg::CAP_SR_OMNI) != 0; }
    bool has_sr_or_omni_model() const { return has_tsr_model() || has_omni_model(); }
    bool has_in_flight() const { return in_flight_; }
    uint32_t in_flight_slot() const { return in_flight_slot_; }
    bool has_sr_in_flight() const { return sr_in_flight_; }
    uint32_t sr_in_flight_slot() const { return sr_in_flight_slot_; }

    bool send_req(const allyfg::IpcReq& req) {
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
        } else if (req.op == allyfg::OP_SR_PROCESS) {
            sr_in_flight_ = true;
            sr_in_flight_slot_ = req.slot;
            in_flight_op_ = req.op;
        } else if (req.op == allyfg::OP_SR_FG_PROCESS) {
            in_flight_ = true;
            in_flight_slot_ = req.slot;
            in_flight_op_ = req.op;
        }
        return true;
    }

    bool wait_resp(allyfg::IpcResp& resp, int timeout_ms = 350) {
        if (sock_fd_ < 0) return false;
        const uint32_t op = in_flight_op_;
        auto needs_load_budget = [&](uint32_t lm) -> bool {
            if (op == allyfg::OP_PROCESS) {
                return !got_first_vfi_ || ((lm & allyfg::LOADED_VFI) == 0);
            } else if (op == allyfg::OP_SR_PROCESS) {
                return !got_first_sr_ || ((lm & allyfg::LOADED_TSR) == 0);
            } else if (op == allyfg::OP_SR_FG_PROCESS) {
                const bool omni_expected = has_omni_model();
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
        if (resp.status == 0) {
            if (op == allyfg::OP_PROCESS)            got_first_vfi_ = true;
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
    bool got_first_vfi_ = false;
    bool got_first_sr_ = false;
    bool got_first_omni_ = false;
    uint64_t connect_epoch_ = 0;
    bool has_tried_ = false;
    bool logged_conn_err_ = false;
    Clock::time_point last_try_{};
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
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkResetFences ResetFences = nullptr;

    VkPhysicalDeviceMemoryProperties memProps{};
    std::vector<VkQueueFlags> queue_family_flags;
    std::mutex sr_disabled_mu;
    std::unordered_set<VkSurfaceKHR> sr_disabled_surfaces;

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
    }

    // Semaphore ring for multi-swapchain virtual_sr present wait fanout (destroyed in DestroyDevice)
    std::mutex fanout_mu;
    static constexpr size_t FANOUT_SEM_RING = 32;
    std::array<VkSemaphore, FANOUT_SEM_RING> fanout_sems{};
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

    void recreate_fanout_sem(size_t slot) {
        if (slot >= FANOUT_SEM_RING || !DestroySemaphore || !CreateSemaphore) return;
        std::lock_guard<std::mutex> lk(fanout_mu);
        if (fanout_sems[slot] != VK_NULL_HANDLE) {
            DestroySemaphore(device, fanout_sems[slot], nullptr);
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
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;

    bool create(DeviceData& d, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                VkImageCreateFlags flags = 0, const void* pNext = nullptr,
                VkImageUsageFlags view_usage_override = 0,
                VkSharingMode sharing_mode = VK_SHARING_MODE_EXCLUSIVE,
                uint32_t qf_count = 0, const uint32_t* qf_indices = nullptr) {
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
        }
        return true;
    }

    void destroy(DeviceData& d) {
        if (view) d.DestroyImageView(d.device, view, nullptr);
        if (image) d.DestroyImage(d.device, image, nullptr);
        if (mem) d.FreeMemory(d.device, mem, nullptr);
        view = VK_NULL_HANDLE; image = VK_NULL_HANDLE; mem = VK_NULL_HANDLE;
    }
};

struct HostBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;

    bool create(DeviceData& d, VkDeviceSize sz, VkBufferUsageFlags usage, bool prefer_cached) {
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
        if (prefer_cached) {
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

VkExtent2D compute_upscale_target(VkExtent2D lr, allyfg::UpscaleTargetCfg tcfg, VkExtent2D max_ext) {
    const uint32_t target_h = (tcfg == allyfg::UpscaleTargetCfg::P1440) ? 1440u : 1080u;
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

    const void* build(const void* orig_pnext, bool force_fifo, bool strip_regions) {
        if (!orig_pnext || (!force_fifo && !strip_regions)) return orig_pnext;
        bool need_patch = false;
        for (auto* p = reinterpret_cast<const VkBaseInStructure*>(orig_pnext); p; p = p->pNext) {
            if (force_fifo && p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT) need_patch = true;
            if (strip_regions && p->sType == VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR) need_patch = true;
        }
        if (!need_patch) return orig_pnext;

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
        if (chain.empty()) return tail;
        for (size_t i = 0; i + 1 < chain.size(); ++i) {
            chain[i]->pNext = chain[i + 1];
        }
        chain.back()->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(tail));
        return chain.front();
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
    bool sc_fg_ready = false;
    bool fg_create_failed = false;
    bool fifo_mode_allowed = true;
    bool usable = false;
    bool fg_usable = false;
    std::atomic<bool> retired{false};
    std::string app_name;

    uint64_t gen_id = 0;
    uint64_t last_ipc_epoch = 0;
    bool gpu_init_attempted = false;
    bool gpu_ready = false;
    bool sr_init_attempted = false;
    bool sr_ready = false;
    uint32_t sr_queue_family = UINT32_MAX;
    uint32_t fg_queue_family = UINT32_MAX;

    // Virtual-swapchain SR compute resources (lightweight: allocated even when FG is OFF)
    GpuImage sr_out_img;
    std::array<GpuImage, 2> sr_cap_imgs;
    std::array<GpuImage, 3> sr_lr_ring;
    std::array<HostBuffer, 2> sr_in_stages;
    HostBuffer sr_res_buf;
    bool sr_npu_cap_ready = false;
    uint64_t sr_frame_seq = 0;
    uint32_t sr_last_img_idx = UINT32_MAX;
    bool sr_using_npu = false;
    bool sr_was_async = false;
    bool prev_want_npu_sr = false;
    float est_sr_npu_ms = 0.0f;
    VkSampler sr_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout sr_desc_layout = VK_NULL_HANDLE;
    VkDescriptorPool sr_desc_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sr_desc_sets;
    std::array<VkDescriptorSet, 3> sr_ring_desc_sets{};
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
    static constexpr size_t PSEM_RING = 32;
    std::array<VkSemaphore, PSEM_RING> sr_sem_present{};
    size_t sr_psem_cursor = 0;

    // 3-frame ring for full-res & downscaled frames (XDNA-VFI 512x288)
    std::array<GpuImage, 3> src_imgs;
    std::array<GpuImage, 3> down_imgs_xv; // 512x288
    GpuImage out_img;
    // XDNA-VFI v1 flow/aux textures (256x144, 4 planes)
    GpuImage flow_a_xv, flow_b_xv, c_logits_xv, aux_xv;
    // XDNA-Omni v1 fused SR+FG flow/aux textures (320x180, 4 planes)
    GpuImage flow_a_omni, flow_b_omni, c_logits_omni, aux_omni;
    HostBuffer down_stage;
    HostBuffer flow_stage;

    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_capture = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, 3> cmd_interp{}; // up to 4x -> 3 interpolated frames
    VkCommandBuffer cmd_real = VK_NULL_HANDLE;

    VkFence fence_capture = VK_NULL_HANDLE;
    VkFence fence_present = VK_NULL_HANDLE;
    bool present_fence_submitted = false;

    std::array<VkSemaphore, 3> sem_acquire{};
    std::array<VkSemaphore, 3> sem_chain{};
    std::array<VkSemaphore, PSEM_RING> sem_present{};
    size_t psem_cursor = 0;

    std::unique_ptr<NpuIpcClient> ipc;
    allyfg::ConfigWatcher cfg_watch;
    bool prev_enabled = true;
    bool prev_async = true;
    bool prev_sr_npu = true;
    allyfg::ModelCfg prev_model = allyfg::ModelCfg::XdnaVfi;
    bool live_recreate_sent = false;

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
                   VkExtent2D real_ext, VkExtent2D game_ext, VkExtent2D max_ext,
                   uint32_t min_imgs,
                   bool sr_failed, bool fg_ready, bool fg_failed, bool fifo_ok,
                   std::vector<VkImage> imgs, std::vector<GpuImage> v_lr_imgs,
                   const ProcessIdentity& proc)
        : dev(std::move(d)), surface(surf), swapchain(sc), sc_images(std::move(imgs)), lr_imgs(std::move(v_lr_imgs)),
          sc_format(fmt), extent(real_ext), lr_extent(game_ext), max_image_extent(max_ext),
          min_sc_images(std::max(1u, min_imgs)),
          virtual_sr(!lr_imgs.empty()), sr_create_failed(sr_failed),
          sc_fg_ready(fg_ready), fg_create_failed(fg_failed), fifo_mode_allowed(fifo_ok),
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
        prev_model = cfg_watch.get().model;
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
        f << "{\"ts\":" << ts
          << ",\"pid\":" << getpid()
          << ",\"app\":\"" << json_escape(app_name) << "\""
          << ",\"sr_active\":" << (sr_on ? "true" : "false")
          << ",\"fg_active\":" << (fg_on ? "true" : "false")
          << ",\"lr_w\":" << lr_extent.width
          << ",\"lr_h\":" << lr_extent.height
          << ",\"hr_w\":" << extent.width
          << ",\"hr_h\":" << extent.height
          << ",\"sr_backend\":\"" << (sr_using_npu ? "xdna_tsr_15x" : "catmull_rcas") << "\""
          << ",\"sr_npu_ms\":" << est_sr_npu_ms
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
        std::string needle = "\"pid\":" + std::to_string(getpid()) + ",";
        if (body.find(needle) != std::string::npos) {
            unlink(p.c_str());
        }
    }

    bool is_synthetic_virtual_sr_mismatch(VkResult r) const {
        if (!virtual_sr || (r != VK_ERROR_OUT_OF_DATE_KHR && r != VK_SUBOPTIMAL_KHR)) {
            return false;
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

        // Allocate NPU residual SSBO (full 6.2 MB for 720p->1080p exact 1.5x, or tiny 256B stub otherwise)
        const bool is_exact_720_1080 = (lr_extent.width == allyfg::SR_IN_W && lr_extent.height == allyfg::SR_IN_H
                                     && extent.width == allyfg::SR_GRID_W * 3u && extent.height == allyfg::SR_GRID_H * 3u);
        const VkDeviceSize res_buf_sz = is_exact_720_1080 ? allyfg::SR_OUT_BYTES : 256u;
        if (!sr_res_buf.create(d, res_buf_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false))
            return fail_sr();
        std::memset(sr_res_buf.mapped, 0, static_cast<size_t>(res_buf_sz));

        sr_npu_cap_ready = false;
        if (is_exact_720_1080) {
            const bool linear_cap = srgb || (sc_format == VK_FORMAT_R16G16B16A16_SFLOAT);
            const VkFormat cap_fmt = linear_cap ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
            bool ok = true;
            for (size_t i = 0; i < 2 && ok; ++i) {
                ok = sr_cap_imgs[i].create(d, allyfg::SR_IN_W, allyfg::SR_IN_H, cap_fmt,
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
                  && sr_in_stages[i].create(d, allyfg::SR_IN_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
            }
            for (size_t i = 0; i < 3 && ok; ++i) {
                ok = sr_lr_ring[i].create(d, lr_extent.width, lr_extent.height, sc_format,
                                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            }
            if (ok) {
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
        const uint32_t total_sets = n + (sr_npu_cap_ready ? 3u : 0u);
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
        sr_desc_sets.assign(all_sets.begin(), all_sets.begin() + n);
        if (sr_npu_cap_ready) {
            for (size_t i = 0; i < 3; ++i) sr_ring_desc_sets[i] = all_sets[n + i];
        }

        auto write_sr_set = [&](VkDescriptorSet dst_set, VkImageView lr_view) {
            VkDescriptorImageInfo di0{sr_sampler, lr_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorImageInfo di1{VK_NULL_HANDLE, sr_out_img.view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo db2{sr_res_buf.buf, 0, res_buf_sz};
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
        for (uint32_t i = 0; i < n; ++i) write_sr_set(sr_desc_sets[i], lr_imgs[i].view);
        if (sr_npu_cap_ready) {
            for (size_t i = 0; i < 3; ++i) write_sr_set(sr_ring_desc_sets[i], sr_lr_ring[i].view);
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
        auto& d = *dev;
        bool ok = true;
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
        // Convert linear scRGB (R16G16B16A16_SFLOAT) and sRGB swapchains to perceptual sRGB bytes for XDNA-VFI
        const VkFormat down_fmt = (srgb || sc_format == VK_FORMAT_R16G16B16A16_SFLOAT)
                                    ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;

        for (int i = 0; i < 3; ++i) {
            if (!src_imgs[i].create(d, extent.width, extent.height, work_fmt,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
                return fail_fg();
            if (!down_imgs_xv[i].create(d, allyfg::XV_ENC_W, allyfg::XV_ENC_H, down_fmt,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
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

        if (!down_stage.create(d, allyfg::MAX_IN_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))
            return fail_fg();
        if (!flow_stage.create(d, allyfg::MAX_OUT_F16_COUNT * sizeof(uint16_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false))
            return fail_fg();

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

        VkCommandBuffer cbs[5] = {};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 5;
        if (d.AllocateCommandBuffers(d.device, &cbai, cbs) != VK_SUCCESS) return fail_fg();
        for (VkCommandBuffer cb : cbs) {
            if (d.setLoaderData) d.setLoaderData(d.device, cb);
        }
        cmd_capture = cbs[0];
        cmd_interp[0] = cbs[1];
        cmd_interp[1] = cbs[2];
        cmd_interp[2] = cbs[3];
        cmd_real = cbs[4];

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (d.CreateFence(d.device, &fci, nullptr, &fence_capture) != VK_SUCCESS) return fail_fg();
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
        if (sr_cmd_pool)    { d.DestroyCommandPool(d.device, sr_cmd_pool, nullptr); sr_cmd_pool = VK_NULL_HANDLE; }
        if (sr_pipeline)    { d.DestroyPipeline(d.device, sr_pipeline, nullptr); sr_pipeline = VK_NULL_HANDLE; }
        if (sr_shader_mod)  { d.DestroyShaderModule(d.device, sr_shader_mod, nullptr); sr_shader_mod = VK_NULL_HANDLE; }
        if (sr_pipe_layout) { d.DestroyPipelineLayout(d.device, sr_pipe_layout, nullptr); sr_pipe_layout = VK_NULL_HANDLE; }
        if (sr_desc_pool)   { d.DestroyDescriptorPool(d.device, sr_desc_pool, nullptr); sr_desc_pool = VK_NULL_HANDLE; }
        sr_desc_sets.clear();
        sr_ring_desc_sets = {};
        if (sr_desc_layout) { d.DestroyDescriptorSetLayout(d.device, sr_desc_layout, nullptr); sr_desc_layout = VK_NULL_HANDLE; }
        if (sr_sampler)     { d.DestroySampler(d.device, sr_sampler, nullptr); sr_sampler = VK_NULL_HANDLE; }
        for (auto& s : sr_in_stages) s.destroy(d);
        sr_res_buf.destroy(d);
        for (auto& r : sr_lr_ring)   r.destroy(d);
        for (auto& c : sr_cap_imgs)  c.destroy(d);
        sr_out_img.destroy(d);
        sr_npu_cap_ready = false;
        sr_frame_seq = 0;
        sr_last_img_idx = UINT32_MAX;
        sr_was_async = false;
        prev_want_npu_sr = false;
        sr_ready = false;
        sr_init_attempted = false;
    }

    void destroy_fg_gpu(bool destroy_sems = true) {
        if (!dev) return;
        auto& d = *dev;
        if (d.WaitForFences && present_fence_submitted && fence_present) {
            (void)d.WaitForFences(d.device, 1, &fence_present, VK_TRUE, UINT64_MAX);
            present_fence_submitted = false;
        }
        if (destroy_sems) {
            for (auto& s : sem_present) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
            for (auto& s : sem_acquire) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        }
        for (auto& s : sem_chain) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        if (fence_present) { d.DestroyFence(d.device, fence_present, nullptr); fence_present = VK_NULL_HANDLE; }
        if (fence_capture) { d.DestroyFence(d.device, fence_capture, nullptr); fence_capture = VK_NULL_HANDLE; }
        if (cmd_pool)      { d.DestroyCommandPool(d.device, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
        if (pipeline)      { d.DestroyPipeline(d.device, pipeline, nullptr); pipeline = VK_NULL_HANDLE; }
        if (shader_mod)    { d.DestroyShaderModule(d.device, shader_mod, nullptr); shader_mod = VK_NULL_HANDLE; }
        if (pipe_layout)   { d.DestroyPipelineLayout(d.device, pipe_layout, nullptr); pipe_layout = VK_NULL_HANDLE; }
        if (desc_pool)     { d.DestroyDescriptorPool(d.device, desc_pool, nullptr); desc_pool = VK_NULL_HANDLE; }
        if (desc_layout)   { d.DestroyDescriptorSetLayout(d.device, desc_layout, nullptr); desc_layout = VK_NULL_HANDLE; }
        if (linear_sampler){ d.DestroySampler(d.device, linear_sampler, nullptr); linear_sampler = VK_NULL_HANDLE; }

        flow_stage.destroy(d);
        down_stage.destroy(d);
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
        for (auto& s : sr_sem_present) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        for (auto& s : sem_present)    if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        for (auto& s : sem_acquire)    if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
    }

    void destroy_gpu(bool defer_wsi_sems = false) {
        if (!dev) return;
        auto& d = *dev;
        if (sr_init_attempted) destroy_sr_gpu(!defer_wsi_sems);
        if (gpu_init_attempted) destroy_fg_gpu(!defer_wsi_sems);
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
        const bool is_omni = (out_model_id == allyfg::MODEL_XDNA_OMNI);
        VkImageView va = is_omni ? flow_a_omni.view   : flow_a_xv.view;
        VkImageView vb = is_omni ? flow_b_omni.view   : flow_b_xv.view;
        VkImageView vc = is_omni ? c_logits_omni.view : c_logits_xv.view;
        VkImageView vx = is_omni ? aux_omni.view      : aux_xv.view;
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
            VkResult raw = d.QueuePresentKHR(queue, orig_info);
            VkResult norm = is_synthetic_virtual_sr_mismatch(raw) ? VK_SUCCESS : raw;
            if (norm >= 0) mark_wait_consumed();
            return filter_wsi_result(norm, force_recreate, orig_info->pNext);
        };
        if (!usable || ((virtual_sr || sc_fg_ready) && image_idx >= sc_images.size())) {
            if (virtual_sr) {
                // Never present UNDEFINED sc_images directly when virtual_sr swapchain is unusable
                return VK_ERROR_OUT_OF_DATE_KHR;
            }
            return passthrough_orig(false);
        }

        // Poll config live (every frame: ~200ns stat())
        bool cfg_changed = cfg_watch.poll_reload();
        if (cfg_changed) {
            live_recreate_sent = false;
        }
        const allyfg::Config cfg = cfg_watch.get();

        // Update FPS counters
        fps_real_cnt++;
        auto now = Clock::now();
        double dt = std::chrono::duration<double>(now - fps_t0).count();
        if (dt >= 0.5) {
            est_real_fps = static_cast<float>(fps_real_cnt / dt);
            est_out_fps  = static_cast<float>(fps_out_cnt / dt);
            fps_real_cnt = 0;
            fps_out_cnt = 0;
            fps_t0 = now;
        }

        // Check if live Upscaling or FrameGen toggle requires a clean swapchain recreate
        const VkExtent2D desired_hr = cfg.upscale_enabled
            ? compute_upscale_target(lr_extent, cfg.upscale_target, max_image_extent)
            : lr_extent;
        const bool want_virtual = cfg.upscale_enabled && !sr_create_failed && !d.is_sr_disabled(surface)
            && (desired_hr.width > lr_extent.width && desired_hr.height > lr_extent.height);
        const bool need_sr_recreate = (want_virtual != virtual_sr)
            || (virtual_sr && (desired_hr.width != extent.width || desired_hr.height != extent.height));
        const bool need_fg_recreate = cfg.enabled && !sc_fg_ready && !fg_create_failed
            && (std::max(lr_extent.width, desired_hr.width) >= allyfg::MAX_ENC_W
             && std::max(lr_extent.height, desired_hr.height) >= allyfg::MAX_ENC_H)
            && d.queue_family_supports_graphics_compute(qf);
        const bool need_recreate = !live_recreate_sent && (need_sr_recreate || need_fg_recreate);
        if (need_recreate) {
            live_recreate_sent = true;
            std::fprintf(stderr, "[ally-fg-vk] Live config changed (sr=%s fg=%s %ux%u -> %ux%u); requesting swapchain recreate\n",
                         want_virtual ? "ON" : "OFF", cfg.enabled ? "ON" : "OFF",
                         lr_extent.width, lr_extent.height, desired_hr.width, desired_hr.height);
        }

        // Helper: submit SR compute upscale (with optional XDNA-TSR-1.5x NPU residual in async or sync mode) and present
        auto present_sr_only = [&]() -> VkResult {
            if (!init_sr_gpu(qf)) {
                fps_out_cnt++;
                d.mark_sr_disabled(surface);
                if (virtual_sr) {
                    sr_create_failed = true;
                    live_recreate_sent = true;
                    // Never present UNDEFINED sc_images when virtual_sr init failed; force clean recreate
                    return VK_ERROR_OUT_OF_DATE_KHR;
                }
                return passthrough_orig(need_recreate);
            }
            if (!wait_and_reset_fence_ref(d, sr_fences[image_idx], sr_fence_submitted, image_idx)) {
                return VK_ERROR_DEVICE_LOST;
            }
            // Also wait on the immediately preceding SR compute pass before overwriting the shared
            // sr_res_buf SSBO or sr_lr_ring[curr_r] (0.38ms shader finished ~16ms ago -> <5us wait, ZERO tearing!).
            if (sr_last_img_idx < sr_fences.size()) {
                if (!wait_and_reset_fence_ref(d, sr_fences[sr_last_img_idx], sr_fence_submitted, sr_last_img_idx)) {
                    return VK_ERROR_DEVICE_LOST;
                }
            }

            const bool srgb_sc = is_srgb_format(sc_format) || (sc_format == VK_FORMAT_R16G16B16A16_SFLOAT);
            bool has_npu_res = false;
            bool use_ring_prev = false;
            bool consumed_wait_sems = false;
            size_t ring_prev_idx = 0;

            const bool want_npu_sr = cfg.upscale_npu && sr_npu_cap_ready && !need_recreate
                                  && ipc && ipc->ensure_connected() && ipc->has_tsr_model();
            if (want_npu_sr && ipc->connect_epoch() != last_ipc_epoch) {
                last_ipc_epoch = ipc->connect_epoch();
                (void)drain_sr_caps();
                frame_seq = 0;
                has_prev_frame = false;
            }

            if (want_npu_sr && cfg.async_npu) {
                // Zero-drain double-buffered async 720p readback ring:
                //   * Submit frame sk's LR capture to GPU WITHOUT WaitForFences (zero GPU queue drain!).
                //   * Collect frame sk-2's already-finished NPU residual -> sr_res_buf (0ms NPU wait).
                //   * Retire frame sk-1's already-finished capture fence (<1us) -> fire NPU(sk-1) async.
                //   * Shade sr_lr_ring[(sk-2)%3] + sr_res_buf while GPU renders frame sk & CPU prepares sk+1!
                if (!sr_was_async) {
                    if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
                    if (ipc->has_sr_in_flight()) {
                        (void)ipc->send_sr_reset(est_real_fps, est_out_fps, false);
                    }
                    sr_was_async = true;
                }
                const uint64_t sk = sr_frame_seq;
                const size_t cap_cur  = static_cast<size_t>(sk % 2);
                const size_t cap_prev = static_cast<size_t>((sk + 1) % 2);
                const size_t lr_cur   = static_cast<size_t>(sk % 3);
                const size_t lr_disp  = (sk >= 2) ? static_cast<size_t>((sk - 2) % 3) : 0u;

                // Defensive wait if cap_cur slot wasn't already retired on the previous frame
                if (!wait_and_reset_fence(d, sr_fence_caps[cap_cur], sr_cap_submitted[cap_cur])) {
                    return VK_ERROR_DEVICE_LOST;
                }

                // Step 1: Queue frame sk's LR capture (1280x720 -> sr_cap_imgs[cap_cur] -> sr_in_stages[cap_cur] + sr_lr_ring[lr_cur])
                //         WITHOUT waiting on sr_fence_caps[cap_cur] so the Radeon GPU pipeline never drains!
                VkCommandBuffer cap_cb = sr_cmd_caps[cap_cur];
                d.ResetCommandBuffer(cap_cb, 0);
                VkCommandBufferBeginInfo cap_bi{};
                cap_bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cap_bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                d.BeginCommandBuffer(cap_cb, &cap_bi);

                VkImageMemoryBarrier bc_in[3] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(sr_cap_imgs[cap_cur].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                    mk_barrier(sr_lr_ring[lr_cur].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 3u, bc_in);

                VkImageBlit lr_blit{};
                lr_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                lr_blit.srcOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
                lr_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                lr_blit.dstOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
                d.CmdBlitImage(cap_cb, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               sr_cap_imgs[cap_cur].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &lr_blit, VK_FILTER_NEAREST);
                d.CmdBlitImage(cap_cb, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               sr_lr_ring[lr_cur].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &lr_blit, VK_FILTER_NEAREST);

                VkImageMemoryBarrier bc_mid[3] = {
                    mk_barrier(sr_cap_imgs[cap_cur].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
                    mk_barrier(sr_lr_ring[lr_cur].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                };
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     0, 0, nullptr, 0, nullptr, 3u, bc_mid);

                VkBufferImageCopy sbic{};
                sbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                sbic.imageExtent = {allyfg::SR_IN_W, allyfg::SR_IN_H, 1};
                d.CmdCopyImageToBuffer(cap_cb, sr_cap_imgs[cap_cur].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       sr_in_stages[cap_cur].buf, 1, &sbic);
                d.EndCommandBuffer(cap_cb);

                std::vector<VkPipelineStageFlags> cap_w(orig_info->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                VkSubmitInfo sub_cap{};
                sub_cap.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                sub_cap.waitSemaphoreCount = orig_info->waitSemaphoreCount;
                sub_cap.pWaitSemaphores = orig_info->pWaitSemaphores;
                sub_cap.pWaitDstStageMask = cap_w.data();
                sub_cap.commandBufferCount = 1;
                sub_cap.pCommandBuffers = &cap_cb;
                if (d.QueueSubmit(queue, 1, &sub_cap, sr_fence_caps[cap_cur]) == VK_SUCCESS) {
                    consumed_wait_sems = true;
                    mark_wait_consumed();
                    sr_cap_submitted[cap_cur] = true;
                    use_ring_prev = true;
                    ring_prev_idx = lr_disp;

                    auto* shm = ipc->shm();
                    if (shm) {
                        // Step 2: Collect frame sk-2's NPU residual (already finished while GPU rendered sk-1)
                        if (sk >= 2 && ipc->has_sr_in_flight()) {
                            allyfg::IpcResp resp{};
                            uint32_t ps = ipc->sr_in_flight_slot();
                            if (ipc->wait_resp(resp, 350)) {
                                shm = ipc->shm();
                                if (shm) {
                                    const auto& prev_s = shm->sr_slots[ps];
                                    if (prev_s.ready && prev_s.status == 0) {
                                        std::memcpy(sr_res_buf.mapped, prev_s.out_res_i8, allyfg::SR_OUT_BYTES);
                                        has_npu_res = true;
                                        if (prev_s.npu_ms > 0.0f) {
                                            est_sr_npu_ms = (est_sr_npu_ms == 0.0f) ? prev_s.npu_ms : (est_sr_npu_ms * 0.85f + prev_s.npu_ms * 0.15f);
                                        }
                                    }
                                }
                            }
                        }
                        // Step 3: Retire frame sk-1's already-finished capture fence (<1us) and fire NPU(sk-1) async
                        if (sk >= 1 && sr_cap_submitted[cap_prev]) {
                            if (!wait_and_reset_fence(d, sr_fence_caps[cap_prev], sr_cap_submitted[cap_prev])) {
                                return VK_ERROR_DEVICE_LOST;
                            }

                            shm = ipc->shm();
                            if (shm) {
                                const uint64_t fire_sk = sk - 1;
                                const uint32_t fire_slot = static_cast<uint32_t>(fire_sk % allyfg::SHM_SLOTS);
                                auto& slot = shm->sr_slots[fire_slot];
                                slot.seq = fire_sk + 1;
                                slot.gen = gen_id;
                                slot.flags = 0; // sr_cap_imgs is RGBA8
                                slot.in_w = allyfg::SR_IN_W;
                                slot.in_h = allyfg::SR_IN_H;
                                std::memcpy(slot.in_pixels, sr_in_stages[cap_prev].mapped, allyfg::SR_IN_BYTES);

                                allyfg::IpcReq req{allyfg::OP_SR_PROCESS, fire_slot, est_real_fps, est_out_fps, 1u, 1u};
                                (void)ipc->send_req(req);
                            }
                        }
                    }
                    sr_frame_seq++;
                }
            } else if (want_npu_sr) {
                // Sync low-latency path (!cfg.async_npu): capture frame sk -> wait -> sync OP_SR_PROCESS
                if (sr_was_async) {
                    if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
                }
                if (ipc->has_sr_in_flight()) {
                    allyfg::IpcResp dummy{};
                    (void)ipc->wait_resp(dummy, 350);
                }
                if (!wait_and_reset_fence(d, sr_fence_caps[0], sr_cap_submitted[0])) {
                    return VK_ERROR_DEVICE_LOST;
                }
                const uint64_t sk = sr_frame_seq;
                const uint32_t curr_sr_slot = static_cast<uint32_t>(sk % allyfg::SHM_SLOTS);

                VkCommandBuffer cap_cb = sr_cmd_caps[0];
                d.ResetCommandBuffer(cap_cb, 0);
                VkCommandBufferBeginInfo cap_bi{};
                cap_bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                cap_bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                d.BeginCommandBuffer(cap_cb, &cap_bi);

                VkImageMemoryBarrier bc_in[2] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(sr_cap_imgs[0].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2u, bc_in);

                VkImageBlit lr_blit{};
                lr_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                lr_blit.srcOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
                lr_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                lr_blit.dstOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
                d.CmdBlitImage(cap_cb, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               sr_cap_imgs[0].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &lr_blit, VK_FILTER_NEAREST);

                VkImageMemoryBarrier bc_mid[2] = {
                    mk_barrier(sr_cap_imgs[0].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
                };
                d.CmdPipelineBarrier(cap_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     0, 0, nullptr, 0, nullptr, 2u, bc_mid);

                VkBufferImageCopy sbic{};
                sbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                sbic.imageExtent = {allyfg::SR_IN_W, allyfg::SR_IN_H, 1};
                d.CmdCopyImageToBuffer(cap_cb, sr_cap_imgs[0].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       sr_in_stages[0].buf, 1, &sbic);
                d.EndCommandBuffer(cap_cb);

                std::vector<VkPipelineStageFlags> cap_w(orig_info->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                VkSubmitInfo sub_cap{};
                sub_cap.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                sub_cap.waitSemaphoreCount = orig_info->waitSemaphoreCount;
                sub_cap.pWaitSemaphores = orig_info->pWaitSemaphores;
                sub_cap.pWaitDstStageMask = cap_w.data();
                sub_cap.commandBufferCount = 1;
                sub_cap.pCommandBuffers = &cap_cb;
                if (d.QueueSubmit(queue, 1, &sub_cap, sr_fence_caps[0]) == VK_SUCCESS) {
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
                        slot.flags = 0; // sr_cap_imgs is RGBA8
                        slot.in_w = allyfg::SR_IN_W;
                        slot.in_h = allyfg::SR_IN_H;
                        std::memcpy(slot.in_pixels, sr_in_stages[0].mapped, allyfg::SR_IN_BYTES);

                        allyfg::IpcReq req{allyfg::OP_SR_PROCESS, curr_sr_slot, est_real_fps, est_out_fps, 1u, 1u};
                        if (ipc->send_req(req)) {
                            allyfg::IpcResp resp{};
                            if (ipc->wait_resp(resp, 350)) {
                                shm = ipc->shm();
                                if (shm) {
                                    const auto& cur_s = shm->sr_slots[curr_sr_slot];
                                    if (cur_s.ready && cur_s.status == 0) {
                                        std::memcpy(sr_res_buf.mapped, cur_s.out_res_i8, allyfg::SR_OUT_BYTES);
                                        has_npu_res = true;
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
                if (sr_cap_submitted[0] || sr_cap_submitted[1] || sr_was_async) {
                    if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
                }
                if (ipc && (ipc->has_sr_in_flight() || prev_want_npu_sr)) {
                    (void)ipc->send_sr_reset(est_real_fps, est_out_fps, false);
                }
                sr_frame_seq = 0;
            }
            prev_want_npu_sr = want_npu_sr;

            sr_using_npu = has_npu_res;
            write_layer_stats(cfg, virtual_sr, false);

            VkCommandBuffer cb = sr_cmd_bufs[image_idx];
            d.ResetCommandBuffer(cb, 0);
            VkCommandBufferBeginInfo cbi{};
            cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            d.BeginCommandBuffer(cb, &cbi);

            if (use_ring_prev) {
                VkImageMemoryBarrier b_in = mk_barrier(
                    sr_out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_in);
            } else {
                VkImageMemoryBarrier b_in[2] = {
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT,
                               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    mk_barrier(sr_out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                };
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, b_in);
            }

            VkDescriptorSet active_set = use_ring_prev ? sr_ring_desc_sets[ring_prev_idx] : sr_desc_sets[image_idx];
            d.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipeline);
            d.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipe_layout, 0, 1, &active_set, 0, nullptr);
            uint32_t sr_flags = (cfg.split_screen ? 1u : 0u)
                              | (is_wide_or_hdr_format(sc_format) ? 2u : 0u)
                              | (has_npu_res ? 4u : 0u)
                              | (srgb_sc ? 8u : 0u);
            SrPushConstants spc{
                static_cast<float>(lr_extent.width),
                static_cast<float>(lr_extent.height),
                static_cast<float>(extent.width),
                static_cast<float>(extent.height),
                cfg.upscale_sharpness,
                sr_flags,
            };
            d.CmdPushConstants(cb, sr_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            d.CmdDispatch(cb, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);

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
                    mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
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
                sc_images[image_idx], VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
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
            VkResult sub_res = d.QueueSubmit(queue, 1, &sub, sr_fences[image_idx]);
            if (sub_res != VK_SUCCESS) {
                if (virtual_sr) {
                    return (sub_res == VK_ERROR_DEVICE_LOST) ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DATE_KHR;
                }
                fps_out_cnt++;
                if (consumed_wait_sems) {
                    VkPresentInfoKHR pi = *orig_info;
                    pi.waitSemaphoreCount = 0;
                    pi.pWaitSemaphores = nullptr;
                    return filter_wsi_result(d.QueuePresentKHR(queue, &pi), need_recreate, orig_info->pNext);
                }
                return passthrough_orig(need_recreate);
            }
            if (!consumed_wait_sems) mark_wait_consumed();
            sr_fence_submitted[image_idx] = true;
            sr_last_img_idx = image_idx;

            PresentPNextPatcher sr_pnext;
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.pNext = sr_pnext.build(orig_info->pNext, false, virtual_sr);
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &psem;
            pi.swapchainCount = 1;
            pi.pSwapchains = &swapchain;
            pi.pImageIndices = &image_idx;
            VkResult raw_pr = d.QueuePresentKHR(queue, &pi);
            VkResult norm_pr = is_synthetic_virtual_sr_mismatch(raw_pr) ? VK_SUCCESS : raw_pr;
            if (norm_pr < 0 && norm_pr != VK_ERROR_DEVICE_LOST) {
                d.QueueWaitIdle(queue);
                if (!recreate_semaphore(d, sr_sem_present[sr_psem_slot])) usable = false;
            }
            VkResult pr = filter_wsi_result(norm_pr, need_recreate, orig_info->pNext);
            if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) {
                fps_out_cnt++;
            }
            return pr;
        };

        // FrameGen OFF, swapchain created passively without FG flags, or pending recreate:
        // avoid allocating FG buffers on a passive or dying swapchain.
        if (!cfg.enabled || !sc_fg_ready || need_recreate) {
            if (prev_enabled) {
                if (!wait_and_reset_fence(d, fence_present, present_fence_submitted)) {
                    return VK_ERROR_DEVICE_LOST;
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
            }
            if (virtual_sr) {
                return present_sr_only();
            }
            sr_using_npu = false;
            write_layer_stats(cfg, false, false);
            fps_out_cnt++;
            return passthrough_orig(need_recreate);
        }

        // Lazy init GPU + SR (if virtual_sr) + NPU daemon connection
        if (!fg_usable || (virtual_sr && !init_sr_gpu(qf)) || !init_gpu(qf) || !ipc->ensure_connected()) {
            if (ipc && (ipc->has_in_flight() || ipc->has_sr_in_flight())) {
                allyfg::IpcResp dummy{};
                (void)ipc->wait_resp(dummy, 350);
            }
            frame_seq = 0;
            has_prev_frame = false;
            if (virtual_sr) return present_sr_only();
            sr_using_npu = false;
            write_layer_stats(cfg, false, false);
            fps_out_cnt++;
            return passthrough_orig(need_recreate);
        }
        if (ipc->connect_epoch() != last_ipc_epoch) {
            last_ipc_epoch = ipc->connect_epoch();
            frame_seq = 0;
            has_prev_frame = false;
        }

        // Drain any pending async SR-only GPU captures & IPC before entering FG path
        if (sr_cap_submitted[0] || sr_cap_submitted[1] || sr_was_async) {
            if (!drain_sr_caps()) return VK_ERROR_DEVICE_LOST;
        }
        if (sr_last_img_idx < sr_fences.size()) {
            if (!wait_and_reset_fence_ref(d, sr_fences[sr_last_img_idx], sr_fence_submitted, sr_last_img_idx)) {
                return VK_ERROR_DEVICE_LOST;
            }
        }
        if (ipc->has_sr_in_flight()) {
            (void)ipc->send_sr_reset(est_real_fps, est_out_fps, false);
            sr_frame_seq = 0;
            sr_was_async = false;
        }

        if (!prev_enabled || cfg.async_npu != prev_async || cfg.model != prev_model || cfg.upscale_npu != prev_sr_npu) {
            (void)ipc->send_reset(est_real_fps, est_out_fps, cfg.multiplier, true);
            frame_seq = 0;
            has_prev_frame = false;
            prev_enabled = true;
            prev_async = cfg.async_npu;
            prev_sr_npu = cfg.upscale_npu;
            prev_model = cfg.model;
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
        const uint32_t curr_shm = static_cast<uint32_t>(k % allyfg::SHM_SLOTS);
        const VkImage sc_img = sc_images[image_idx];

        const uint32_t req_in_w = allyfg::XV_ENC_W;
        const uint32_t req_in_h = allyfg::XV_ENC_H;
        const size_t req_in_bytes = static_cast<size_t>(req_in_w) * req_in_h * 4u;
        GpuImage& curr_down = down_imgs_xv[curr_ring];

        // ---- Optional Stage 2 NPU SR inside FG+SR mode (unified single-pass OP_SR_FG_PROCESS!) ----
        // Both Async (1-frame overlapped, max base FPS) and Sync (low-latency, same-frame) modes
        // use OP_SR_FG_PROCESS -> XDNA-Omni v1 fused single-pass SR + 320x180 VFI (or safe guarded fallback).
        auto* shm = ipc->shm();
        bool have_flow = false;
        uint32_t flow_out_model_id = allyfg::MODEL_XDNA_VFI;
        uint32_t flow_out_planes = allyfg::XV_PLANES;
        size_t pair_slot_a = 0, pair_slot_b = 0;
        bool present_prev_as_real = false;
        bool fg_drained_early = false;
        bool fg_sr_has_npu = false;

        const bool want_npu_sr_fg = virtual_sr && cfg.upscale_npu && sr_npu_cap_ready
                                 && ipc->has_sr_or_omni_model() && (shm != nullptr);
        const bool async_npu_sr_fg = want_npu_sr_fg && cfg.async_npu;
        const size_t curr_sr_r = static_cast<size_t>(k % 2);
        const size_t prev_sr_r = static_cast<size_t>((k + 1) % 2);

        // ---- Step A: Capture (and upscale if spatial virtual_sr) game frame -> down_stage (+ sr_in_stage if NPU SR+FG) ----
        d.ResetCommandBuffer(cmd_capture, 0);
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        d.BeginCommandBuffer(cmd_capture, &cbi);

        VkImageBlit full_blit{};
        full_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        full_blit.srcOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
        full_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        full_blit.dstOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};

        if (want_npu_sr_fg) {
            // Fast 1-pass transfer capture for BOTH XDNA-Omni/TSR (1280x720) and XDNA-VFI (512x288) + save lr[k] in sr_lr_ring[curr_sr_r]!
            VkImageMemoryBarrier b_in[4] = {
                mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(sr_lr_ring[curr_sr_r].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                mk_barrier(sr_cap_imgs[0].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                mk_barrier(curr_down.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 4, b_in);

            VkImageBlit lr_blit{};
            lr_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            lr_blit.srcOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
            lr_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            lr_blit.dstOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
            d.CmdBlitImage(cmd_capture, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           sr_lr_ring[curr_sr_r].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &lr_blit, VK_FILTER_NEAREST);
            d.CmdBlitImage(cmd_capture, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           sr_cap_imgs[0].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &lr_blit, VK_FILTER_NEAREST);

            VkImageBlit down_blit{};
            down_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            down_blit.srcOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
            down_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            down_blit.dstOffsets[1] = {static_cast<int32_t>(req_in_w), static_cast<int32_t>(req_in_h), 1};
            d.CmdBlitImage(cmd_capture, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &down_blit, VK_FILTER_LINEAR);

            VkImageMemoryBarrier b_mid[4] = {
                mk_barrier(sr_cap_imgs[0].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(curr_down.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(sr_lr_ring[curr_sr_r].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
            };
            d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 4, b_mid);

            VkBufferImageCopy sbic{};
            sbic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            sbic.imageExtent = {allyfg::SR_IN_W, allyfg::SR_IN_H, 1};
            d.CmdCopyImageToBuffer(cmd_capture, sr_cap_imgs[0].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   sr_in_stages[0].buf, 1, &sbic);
        } else if (virtual_sr) {
            // Upscale virtual LR frame -> sr_out_img (HR) -> src_imgs[curr_ring] (HR),
            // and downscale LR frame directly -> curr_down (512x288 / 384x256) for NPU optical flow.
            VkImageMemoryBarrier b_sr_in[2] = {
                mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                           VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                mk_barrier(sr_out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
            };
            d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 2, b_sr_in);

            d.CmdBindPipeline(cmd_capture, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipeline);
            d.CmdBindDescriptorSets(cmd_capture, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipe_layout, 0, 1, &sr_desc_sets[image_idx], 0, nullptr);
            uint32_t sr_flags = (cfg.split_screen ? 1u : 0u)
                              | (is_wide_or_hdr_format(sc_format) ? 2u : 0u)
                              | (fg_sr_has_npu ? 4u : 0u)
                              | ((is_srgb_format(sc_format) || sc_format == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 0u);
            SrPushConstants spc{
                static_cast<float>(lr_extent.width),
                static_cast<float>(lr_extent.height),
                static_cast<float>(extent.width),
                static_cast<float>(extent.height),
                cfg.upscale_sharpness,
                sr_flags,
            };
            d.CmdPushConstants(cmd_capture, sr_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            d.CmdDispatch(cmd_capture, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);

            VkImageMemoryBarrier b_pre[4] = {
                mk_barrier(sr_out_img.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(src_imgs[curr_ring].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                mk_barrier(curr_down.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 4, b_pre);

            d.CmdBlitImage(cmd_capture, sr_out_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           src_imgs[curr_ring].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &full_blit, VK_FILTER_NEAREST);

            VkImageBlit down_blit{};
            down_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            down_blit.srcOffsets[1] = {static_cast<int32_t>(lr_extent.width), static_cast<int32_t>(lr_extent.height), 1};
            down_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            down_blit.dstOffsets[1] = {static_cast<int32_t>(req_in_w), static_cast<int32_t>(req_in_h), 1};
            d.CmdBlitImage(cmd_capture, lr_imgs[image_idx].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &down_blit, VK_FILTER_LINEAR);

            VkImageMemoryBarrier b_mid[3] = {
                mk_barrier(curr_down.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(src_imgs[curr_ring].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                mk_barrier(lr_imgs[image_idx].image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
            };
            d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 3, b_mid);
        } else {
            VkImageMemoryBarrier b_pre[3] = {
                mk_barrier(sc_img, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(src_imgs[curr_ring].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                mk_barrier(curr_down.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 3, b_pre);

            d.CmdBlitImage(cmd_capture, sc_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           src_imgs[curr_ring].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &full_blit, VK_FILTER_NEAREST);

            VkImageBlit down_blit{};
            down_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            down_blit.srcOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
            down_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            down_blit.dstOffsets[1] = {static_cast<int32_t>(req_in_w), static_cast<int32_t>(req_in_h), 1};
            d.CmdBlitImage(cmd_capture, sc_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &down_blit, VK_FILTER_LINEAR);

            VkImageMemoryBarrier b_mid[3] = {
                mk_barrier(curr_down.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(src_imgs[curr_ring].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                mk_barrier(sc_img, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
            };
            d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 3, b_mid);
        }

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {req_in_w, req_in_h, 1};
        d.CmdCopyImageToBuffer(cmd_capture, curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               down_stage.buf, 1, &bic);

        VkImageMemoryBarrier b_down_ro = mk_barrier(
            curr_down.image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_down_ro);

        d.EndCommandBuffer(cmd_capture);

        std::vector<VkPipelineStageFlags> wait_stages(orig_info->waitSemaphoreCount,
                                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSubmitInfo sub_cap{};
        sub_cap.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub_cap.waitSemaphoreCount = orig_info->waitSemaphoreCount;
        sub_cap.pWaitSemaphores = orig_info->pWaitSemaphores;
        sub_cap.pWaitDstStageMask = wait_stages.data();
        sub_cap.commandBufferCount = 1;
        sub_cap.pCommandBuffers = &cmd_capture;
        VkResult cap_res = d.QueueSubmit(queue, 1, &sub_cap, fence_capture);
        if (cap_res != VK_SUCCESS) {
            if (virtual_sr) {
                return (cap_res == VK_ERROR_DEVICE_LOST) ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DATE_KHR;
            }
            fps_out_cnt++;
            return passthrough_orig(need_recreate);
        }
        mark_wait_consumed();
        {
            bool cap_submitted = true;
            if (!wait_and_reset_fence(d, fence_capture, cap_submitted)) {
                return VK_ERROR_DEVICE_LOST;
            }
        }

        // Copy ready NPU flow planes into flow_stage BEFORE calling send_req() (send_req can disconnect & munmap shm!).
        auto stage_flow_from_slot = [&](const allyfg::ShmRegion* reg, uint32_t slot_idx) -> bool {
            if (!reg || slot_idx >= allyfg::SHM_SLOTS) return false;
            const auto& fslot = reg->slots[slot_idx];
            if (!fslot.ready || fslot.scene_cut || fslot.is_static || fslot.status != 0) return false;
            const bool out_is_omni = (fslot.out_model_id == allyfg::MODEL_XDNA_OMNI && fslot.out_planes >= 4u);
            const uint32_t fw = out_is_omni ? allyfg::OMNI_OUT_W : allyfg::XV_OUT_W;
            const uint32_t fh = out_is_omni ? allyfg::OMNI_OUT_H : allyfg::XV_OUT_H;
            const size_t total_f16_bytes = static_cast<size_t>(fw) * fh * 4u * sizeof(uint16_t) * allyfg::XV_PLANES;
            if (total_f16_bytes > allyfg::MAX_OUT_F16_COUNT * sizeof(uint16_t)) return false;
            std::memcpy(flow_stage.mapped, fslot.out_pack_f16, total_f16_bytes);
            flow_out_model_id = out_is_omni ? allyfg::MODEL_XDNA_OMNI : allyfg::MODEL_XDNA_VFI;
            flow_out_planes = allyfg::XV_PLANES;
            return true;
        };

        // ---- Step B: Dispatch NPU via shared memfd & collect ready flow (+ async SR residual!) ----
        if (ipc->has_in_flight() && ipc->in_flight_slot() == curr_shm) {
            // Never overwrite an in-flight SHM slot concurrently being read/written by ally-fg-npud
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
            std::memcpy(req_slot.in_pixels, down_stage.mapped, req_in_bytes);

            if (want_npu_sr_fg) {
                auto& sslot = shm->sr_slots[curr_shm];
                sslot.seq = k + 1;
                sslot.gen = gen_id;
                sslot.flags = 0;
                sslot.in_w = allyfg::SR_IN_W;
                sslot.in_h = allyfg::SR_IN_H;
                std::memcpy(sslot.in_pixels, sr_in_stages[0].mapped, allyfg::SR_IN_BYTES);

                allyfg::IpcReq req{allyfg::OP_SR_FG_PROCESS, curr_shm, est_real_fps, est_out_fps, cfg.multiplier, 1u};
                if (async_npu_sr_fg) {
                    if (ipc->has_in_flight()) {
                        allyfg::IpcResp resp{};
                        uint32_t prev_slot = ipc->in_flight_slot();
                        if (ipc->wait_resp(resp, 350)) {
                            shm = ipc->shm();
                            if (shm) {
                                const auto& ps = shm->sr_slots[prev_slot];
                                if (k >= 1 && ps.ready && ps.status == 0) {
                                    std::memcpy(sr_res_buf.mapped, ps.out_res_i8, allyfg::SR_OUT_BYTES);
                                    fg_sr_has_npu = true;
                                    if (ps.npu_ms > 0.0f) {
                                        est_sr_npu_ms = (est_sr_npu_ms == 0.0f) ? ps.npu_ms : (est_sr_npu_ms * 0.85f + ps.npu_ms * 0.15f);
                                    }
                                }
                                if (k >= 2 && stage_flow_from_slot(shm, prev_slot)) {
                                    have_flow = true;
                                    pair_slot_a = static_cast<size_t>((k - 2) % 3);
                                    pair_slot_b = static_cast<size_t>((k - 1) % 3);
                                }
                            }
                        }
                    }
                    // Fire fused XDNA-Omni v1 (SR + VFI) asynchronously while GPU composites k-1 & renders k+1!
                    (void)ipc->send_req(req);

                    if (k >= 1) {
                        present_prev_as_real = true;
                        pair_slot_b = static_cast<size_t>((k - 1) % 3);
                    }
                } else {
                    // Sync low-latency SR+FG: single-pass fused XDNA-Omni v1 immediately for current frame k!
                    if (ipc->send_req(req)) {
                        allyfg::IpcResp resp{};
                        if (ipc->wait_resp(resp, 350)) {
                            shm = ipc->shm();
                            if (shm) {
                                const auto& cur_ss = shm->sr_slots[curr_shm];
                                if (cur_ss.ready && cur_ss.status == 0) {
                                    std::memcpy(sr_res_buf.mapped, cur_ss.out_res_i8, allyfg::SR_OUT_BYTES);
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
                }
            } else {
                allyfg::IpcReq req{allyfg::OP_PROCESS, curr_shm, est_real_fps, est_out_fps, cfg.multiplier, 1u};

                if (cfg.async_npu) {
                    if (!fg_drained_early && ipc->has_in_flight()) {
                        allyfg::IpcResp resp{};
                        uint32_t prev_slot = ipc->in_flight_slot();
                        if (ipc->wait_resp(resp, 350)) {
                            shm = ipc->shm();
                            if (k >= 2 && stage_flow_from_slot(shm, prev_slot)) {
                                have_flow = true;
                                pair_slot_a = static_cast<size_t>((k - 2) % 3);
                                pair_slot_b = static_cast<size_t>((k - 1) % 3);
                            }
                        }
                    }
                    (void)ipc->send_req(req);

                    if (k >= 1) {
                        present_prev_as_real = true;
                        pair_slot_b = static_cast<size_t>((k - 1) % 3);
                    }
                } else {
                    // Sync low-latency mode: wait immediately for (k-1 -> k)
                    if (ipc->send_req(req)) {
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

        // In NPU SR+FG mode (both async and sync), upscale the ready LR frame -> src_imgs[dst_ring] right before Step C!
        if (want_npu_sr_fg) {
            const size_t dst_ring = async_npu_sr_fg
                ? ((k >= 1) ? static_cast<size_t>((k - 1) % 3) : 0u)
                : curr_ring;
            const size_t src_lr_idx = (async_npu_sr_fg && k >= 1) ? prev_sr_r : curr_sr_r;
            VkCommandBuffer up_cb = sr_cmd_caps[0];
            d.ResetCommandBuffer(up_cb, 0);
            d.BeginCommandBuffer(up_cb, &cbi);

            VkImageMemoryBarrier b_up_in = mk_barrier(
                sr_out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            d.CmdPipelineBarrier(up_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_up_in);

            d.CmdBindPipeline(up_cb, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipeline);
            d.CmdBindDescriptorSets(up_cb, VK_PIPELINE_BIND_POINT_COMPUTE, sr_pipe_layout,
                                    0, 1, &sr_ring_desc_sets[src_lr_idx], 0, nullptr);
            uint32_t sr_flags = (cfg.split_screen ? 1u : 0u)
                              | (is_wide_or_hdr_format(sc_format) ? 2u : 0u)
                              | (fg_sr_has_npu ? 4u : 0u)
                              | ((is_srgb_format(sc_format) || sc_format == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 0u);
            SrPushConstants spc{
                static_cast<float>(lr_extent.width),
                static_cast<float>(lr_extent.height),
                static_cast<float>(extent.width),
                static_cast<float>(extent.height),
                cfg.upscale_sharpness,
                sr_flags,
            };
            d.CmdPushConstants(up_cb, sr_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            d.CmdDispatch(up_cb, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);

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
            d.EndCommandBuffer(up_cb);

            VkSubmitInfo sub_up{};
            sub_up.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            sub_up.commandBufferCount = 1;
            sub_up.pCommandBuffers = &up_cb;
            VkResult up_res = d.QueueSubmit(queue, 1, &sub_up, sr_fence_caps[0]);
            if (up_res != VK_SUCCESS) {
                frame_seq++;
                return (up_res == VK_ERROR_DEVICE_LOST) ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DATE_KHR;
            }
            sr_cap_submitted[0] = true;
        }

        sr_using_npu = fg_sr_has_npu;
        write_layer_stats(cfg, virtual_sr, true);

        frame_seq++;

        // ---- Step C: Emit (mult - 1) interpolated frames + 1 real frame ----
        uint32_t mult = std::clamp(cfg.multiplier, 2u, 4u);
        const size_t spare_imgs = (sc_images.size() > static_cast<size_t>(min_sc_images))
                                ? (sc_images.size() - static_cast<size_t>(min_sc_images))
                                : 0u;
        uint32_t n_interp = have_flow
                          ? std::min<uint32_t>(mult - 1u, static_cast<uint32_t>(std::min<size_t>(spare_imgs, 3u)))
                          : 0u;

        VkSemaphore last_chain_sem = VK_NULL_HANDLE;
        uint32_t last_chain_idx = UINT32_MAX;
        VkSemaphore direct_real_present_sem = VK_NULL_HANDLE;
        size_t direct_real_psem_slot = SIZE_MAX;
        const bool need_blit_real = present_prev_as_real || virtual_sr;

        if (n_interp > 0) {
            const bool out_is_omni = (flow_out_model_id == allyfg::MODEL_XDNA_OMNI && flow_out_planes >= 4u);
            const uint32_t fw = out_is_omni ? allyfg::OMNI_OUT_W : allyfg::XV_OUT_W;
            const uint32_t fh = out_is_omni ? allyfg::OMNI_OUT_H : allyfg::XV_OUT_H;
            const VkDeviceSize plane_bytes = static_cast<VkDeviceSize>(fw) * fh * 4u * sizeof(uint16_t);

            update_descriptors(pair_slot_a, pair_slot_b, flow_out_model_id);

            uint32_t pc_flags = 1u
                              | (cfg.hud_lock ? 2u : 0u)
                              | (cfg.split_screen ? 4u : 0u)
                              | 8u
                              | (cfg.edge_bilateral ? 16u : 0u);

            GpuImage& fa = out_is_omni ? flow_a_omni   : flow_a_xv;
            GpuImage& fb = out_is_omni ? flow_b_omni   : flow_b_xv;
            GpuImage& fc = out_is_omni ? c_logits_omni : c_logits_xv;
            GpuImage& fx = out_is_omni ? aux_omni      : aux_xv;

            for (uint32_t i = 0; i < n_interp; ++i) {
                uint32_t aq_idx = 0;
                VkResult aqr = d.AcquireNextImageKHR(d.device, swapchain, 100ULL * 1000 * 1000,
                                                     sem_acquire[i], VK_NULL_HANDLE, &aq_idx);
                if (aqr != VK_SUCCESS && aqr != VK_SUBOPTIMAL_KHR) {
                    if (last_chain_sem != VK_NULL_HANDLE) {
                        d.QueueWaitIdle(queue);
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
                    // Upload 4 RGBA16F flow/logit/aux textures (XDNA-VFI 256x144 or XDNA-Omni 320x180)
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
                    dst_sc, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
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
                VkResult isub_res = d.QueueSubmit(queue, 1, &sub, is_last_direct ? fence_present : VK_NULL_HANDLE);
                if (isub_res != VK_SUCCESS) {
                    // Do NOT destroy sem_acquire[i] here: WSI acquire signal may still be pending
                    // (cleaned up after vkDestroySwapchainKHR). Mark unusable & force clean recreate.
                    d.QueueWaitIdle(queue);
                    if (last_chain_idx < sem_chain.size() && !recreate_semaphore(d, sem_chain[last_chain_idx])) {
                        usable = false;
                    }
                    usable = false;
                    return (isub_res == VK_ERROR_DEVICE_LOST) ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DATE_KHR;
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

                VkPresentInfoKHR pi{};
                pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
                pi.waitSemaphoreCount = 1;
                pi.pWaitSemaphores = &psem;
                pi.swapchainCount = 1;
                pi.pSwapchains = &swapchain;
                pi.pImageIndices = &aq_idx;
                VkResult pr = filter_wsi_result(d.QueuePresentKHR(queue, &pi), false);
                if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) {
                    fps_out_cnt++;
                } else {
                    d.QueueWaitIdle(queue);
                    if (!recreate_semaphore(d, sem_present[psem_slot])) usable = false;
                    if (is_last_direct) {
                        if (!recreate_semaphore(d, sem_present[direct_psem_slot])) usable = false;
                        direct_real_present_sem = VK_NULL_HANDLE;
                    } else if (last_chain_idx < sem_chain.size()) {
                        if (!recreate_semaphore(d, sem_chain[last_chain_idx])) usable = false;
                    }
                    last_chain_sem = VK_NULL_HANDLE;
                    last_chain_idx = UINT32_MAX;
                    if (pr == VK_ERROR_DEVICE_LOST || pr == VK_ERROR_OUT_OF_DATE_KHR) {
                        return pr;
                    }
                    break;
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
                mk_barrier(sc_img, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            d.CmdPipelineBarrier(cmd_real, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, br_pre);

            d.CmdBlitImage(cmd_real, src_imgs[real_src_slot].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           sc_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &full_blit, VK_FILTER_NEAREST);

            VkImageMemoryBarrier br_post[2] = {
                mk_barrier(src_imgs[real_src_slot].image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                mk_barrier(sc_img, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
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
            VkResult rsub_res = d.QueueSubmit(queue, 1, &sub, fence_present);
            if (rsub_res == VK_SUCCESS) {
                present_fence_submitted = true;
                real_wait_sem = psem;
                real_psem_slot = psem_slot;
            } else {
                d.QueueWaitIdle(queue);
                if (last_chain_idx < sem_chain.size() && !recreate_semaphore(d, sem_chain[last_chain_idx])) {
                    usable = false;
                }
                if (virtual_sr) {
                    return (rsub_res == VK_ERROR_DEVICE_LOST) ? VK_ERROR_DEVICE_LOST : VK_ERROR_OUT_OF_DATE_KHR;
                }
            }
        }

        PresentPNextPatcher fg_pnext;
        const bool force_fifo = (cfg.present_mode == allyfg::PresentModeCfg::Fifo && fifo_mode_allowed);
        VkPresentInfoKHR final_pi{};
        final_pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        final_pi.pNext = fg_pnext.build(orig_info->pNext, force_fifo, virtual_sr);
        final_pi.waitSemaphoreCount = real_wait_sem ? 1u : 0u;
        final_pi.pWaitSemaphores = real_wait_sem ? &real_wait_sem : nullptr;
        final_pi.swapchainCount = 1;
        final_pi.pSwapchains = &swapchain;
        final_pi.pImageIndices = &image_idx;
        VkResult raw_final = d.QueuePresentKHR(queue, &final_pi);
        VkResult norm_final = is_synthetic_virtual_sr_mismatch(raw_final) ? VK_SUCCESS : raw_final;
        if (norm_final < 0 && norm_final != VK_ERROR_DEVICE_LOST && real_psem_slot < sem_present.size()) {
            d.QueueWaitIdle(queue);
            if (!recreate_semaphore(d, sem_present[real_psem_slot])) usable = false;
        }
        VkResult final_res = filter_wsi_result(norm_final, need_recreate, orig_info->pNext);
        if (final_res == VK_SUCCESS || final_res == VK_SUBOPTIMAL_KHR) {
            fps_out_cnt++;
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
    {
        std::lock_guard<std::mutex> slk(st.mu);
        if (!st.virtual_sr || !st.dev) return false;
        d = st.dev;
        surf = st.surface;
        lr_ext = st.lr_extent;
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

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateSwapchainKHR(
        VkDevice device,
        const VkSwapchainCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSwapchainKHR* pSwapchain) {
    if (device == VK_NULL_HANDLE || !pCreateInfo || !pSwapchain) return VK_ERROR_INITIALIZATION_FAILED;
    std::shared_ptr<DeviceData> d;
    ProcessIdentity proc;
    {
        auto& g = gs();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.devices.find(dispatch_key(device));
        if (it == g.devices.end()) return VK_ERROR_INITIALIZATION_FAILED;
        d = it->second;
        proc = g.proc;
        // Mark oldSwapchain retired without destroying its virtual LR images yet;
        // games like DXVK destroy old VkImageViews right before vkDestroySwapchainKHR.
        if (pCreateInfo->oldSwapchain != VK_NULL_HANDLE) {
            auto oit = g.swapchains.find(pCreateInfo->oldSwapchain);
            if (oit != g.swapchains.end()) {
                oit->second->retired.store(true, std::memory_order_release);
            }
        }
    }

    if (!d->CreateSwapchainKHR) return VK_ERROR_INITIALIZATION_FAILED;
    if (!d->active) {
        return d->CreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
    }

    const VkExtent2D lr_ext = pCreateInfo->imageExtent;
    allyfg::Config cfg = allyfg::load_config(proc.match_keys);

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
                    min_imgs = std::max(1u, caps.minImageCount);
                }
            }
            auto st = std::make_shared<SwapchainState>(
                d, pCreateInfo->surface, *pSwapchain, pCreateInfo->imageFormat,
                lr_ext, lr_ext, max_ext, min_imgs,
                false, false, false, true,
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
    bool sr_create_failed = false;
    bool fg_create_failed = false;
    VkExtent2D hr_ext = lr_ext;
    VkExtent2D max_ext{16384u, 16384u};

    if (d->has_graphics_compute_queue() && d->inst && d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR) {
        VkSurfaceCapabilitiesKHR caps{};
        if (d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR(d->physdev, mod.surface, &caps) == VK_SUCCESS) {
            max_ext = caps.maxImageExtent;
            min_imgs = std::max(1u, caps.minImageCount);
            const VkImageUsageFlags fg_req = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            const VkImageUsageFlags sr_req = VK_IMAGE_USAGE_TRANSFER_DST_BIT;

            if (want_fg) {
                if ((caps.supportedUsageFlags & fg_req) == fg_req) {
                    mod.imageUsage |= fg_req;
                    // Reserve extra images for 2x/3x/4x live switching, capped at 8 (matching lsfg-vk / openfg)
                    uint32_t want = mod.minImageCount + 3u;
                    uint32_t cap = (caps.maxImageCount > 0) ? std::min(caps.maxImageCount, 8u) : 8u;
                    if (want > cap) want = cap;
                    mod.minImageCount = std::max(mod.minImageCount, want);
                    if (cfg.present_mode == allyfg::PresentModeCfg::Fifo && fifo_ok) {
                        mod.presentMode = VK_PRESENT_MODE_FIFO_KHR;
                    }
                    try_fg = true;
                } else {
                    fg_create_failed = true;
                }
            }
            if (want_sr) {
                if (!d->is_sr_disabled(pCreateInfo->surface)
                    && (caps.supportedUsageFlags & sr_req) == sr_req) {
                    hr_ext = compute_upscale_target(lr_ext, cfg.upscale_target, caps.maxImageExtent);
                    if (hr_ext.width > lr_ext.width && hr_ext.height > lr_ext.height) {
                        mod.imageUsage |= sr_req;
                        mod.imageExtent = hr_ext;
                        try_virtual_sr = true;
                    }
                } else {
                    sr_create_failed = true;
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
        if (try_fg) {
            res = d->CreateSwapchainKHR(device, &mod, pAllocator, pSwapchain);
        } else {
            VkSwapchainCreateInfoKHR orig_retry = *pCreateInfo;
            orig_retry.oldSwapchain = VK_NULL_HANDLE;
            res = d->CreateSwapchainKHR(device, &orig_retry, pAllocator, pSwapchain);
        }
    }
    if (res != VK_SUCCESS && (try_fg || try_virtual_sr)) {
        // Fallback 2: retry unmodified createInfo (with null oldSwapchain) if bumped imageCount/usage was rejected
        try_virtual_sr = false;
        try_fg = false;
        if (want_fg) fg_create_failed = true;
        if (want_sr) sr_create_failed = true;
        hr_ext = lr_ext;
        VkSwapchainCreateInfoKHR orig_retry = *pCreateInfo;
        orig_retry.oldSwapchain = VK_NULL_HANDLE;
        res = d->CreateSwapchainKHR(device, &orig_retry, pAllocator, pSwapchain);
    }
    if (res != VK_SUCCESS) return res;

    auto fallback_hr_to_lr = [&]() -> VkResult {
        if (d->DestroySwapchainKHR && *pSwapchain != VK_NULL_HANDLE) {
            d->DestroySwapchainKHR(device, *pSwapchain, pAllocator);
        }
        *pSwapchain = VK_NULL_HANDLE;
        mod.oldSwapchain = VK_NULL_HANDLE;
        mod.imageExtent = lr_ext;
        hr_ext = lr_ext;
        try_virtual_sr = false;
        sr_create_failed = true;
        VkResult r2;
        if (try_fg) {
            r2 = d->CreateSwapchainKHR(device, &mod, pAllocator, pSwapchain);
        } else {
            VkSwapchainCreateInfoKHR orig_retry = *pCreateInfo;
            orig_retry.oldSwapchain = VK_NULL_HANDLE;
            r2 = d->CreateSwapchainKHR(device, &orig_retry, pAllocator, pSwapchain);
        }
        return r2;
    };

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
                if (want_fg) fg_create_failed = true;
                VkResult r2 = fallback_hr_to_lr();
                if (r2 != VK_SUCCESS) return r2;
            } else {
                try_fg = false;
                if (want_fg) fg_create_failed = true;
            }
        } else if (try_virtual_sr) {
            // Forward VkImageFormatListCreateInfo if game requested mutable swapchain formats (DXVK/vkd3d-proton!)
            VkImageFormatListCreateInfo fmt_list{};
            const void* lr_pnext = nullptr;
            auto* pn = reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
            while (pn) {
                if (pn->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                    auto* src_fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(pn);
                    fmt_list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
                    fmt_list.pNext = nullptr;
                    fmt_list.viewFormatCount = src_fl->viewFormatCount;
                    fmt_list.pViewFormats = src_fl->pViewFormats;
                    lr_pnext = &fmt_list;
                    break;
                }
                pn = pn->pNext;
            }
            const bool is_mutable = (pCreateInfo->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0;
            VkImageCreateFlags lr_flags = is_mutable
                ? (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
                : 0u;
            VkImageUsageFlags lr_usage = pCreateInfo->imageUsage
                | VK_IMAGE_USAGE_SAMPLED_BIT
                | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            // When EXTENDED_USAGE is set, constrain our internal sampler view strictly to SAMPLED_BIT
            // so sRGB base formats with STORAGE_BIT on the image never violate Vulkan imageView rules.
            VkImageUsageFlags lr_view_usage = is_mutable ? VK_IMAGE_USAGE_SAMPLED_BIT : 0u;

            v_lr_imgs.resize(imgs.size());
            bool all_ok = true;
            for (size_t i = 0; i < imgs.size(); ++i) {
                if (!v_lr_imgs[i].create(*d, lr_ext.width, lr_ext.height, pCreateInfo->imageFormat,
                                         lr_usage, lr_flags, lr_pnext, lr_view_usage,
                                         pCreateInfo->imageSharingMode,
                                         pCreateInfo->queueFamilyIndexCount,
                                         pCreateInfo->pQueueFamilyIndices)) {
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
                            fg_create_failed = true;
                        }
                    } else {
                        try_fg = false;
                        fg_create_failed = true;
                    }
                }
            }
        }
    }

    auto st = std::make_shared<SwapchainState>(
        d, pCreateInfo->surface, *pSwapchain, mod.imageFormat,
        hr_ext, lr_ext, max_ext, min_imgs,
        sr_create_failed, try_fg, fg_create_failed, fifo_ok,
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
        // Multi-swapchain present: if any swapchain uses virtual_sr, fan out wait semaphores
        // and slice per-swapchain pNext entries so every swapchain synchronizes & signals fences properly.
        std::vector<std::shared_ptr<SwapchainState>> states(pPresentInfo->swapchainCount);
        bool any_virtual = false;
        uint32_t qf = UINT32_MAX;
        std::shared_ptr<DeviceData> d;
        {
            auto& g = gs();
            std::lock_guard<std::mutex> lk(g.mu);
            for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
                auto sit = g.swapchains.find(pPresentInfo->pSwapchains[i]);
                if (sit != g.swapchains.end()) {
                    states[i] = sit->second;
                    if (states[i]->virtual_sr) any_virtual = true;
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
        if (any_virtual) {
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
                VkResult fsub_res = d->QueueSubmit(queue, 1, &fsub, VK_NULL_HANDLE);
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

            if (!fanned_out && pPresentInfo->waitSemaphoreCount > 0 && d && d->DeviceWaitIdle) {
                // Ensure cross-queue render work has completed before swapchains i >= 1 read images without wait sems
                d->DeviceWaitIdle(d->device);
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
                    r = d->QueuePresentKHR(queue, &sub_pi);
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
                if (any_fan_failed) {
                    if (d->QueueWaitIdle) d->QueueWaitIdle(queue);
                    for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
                        if (fan_failed[i]) d->recreate_fanout_sem(fan_slots[i]);
                    }
                } else if (pPresentInfo->swapchainCount > DeviceData::FANOUT_SEM_RING / 4 && d->QueueWaitIdle) {
                    d->QueueWaitIdle(queue);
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
    if (d && d->QueuePresentKHR) return d->QueuePresentKHR(queue, pPresentInfo);
    return VK_ERROR_INITIALIZATION_FAILED;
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
