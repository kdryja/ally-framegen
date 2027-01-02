// ally-fg-npud — Host AMD XDNA 2 NPU daemon for XDNA Omni on Linux
// Supports:
//   - XDNA-Omni Quality v3: single-pass fused 720p->1080p temporal SR + 320x180 16-ch VFI
//   - XDNA-Omni Performance: single-pass fused 540p->1080p temporal SR + 240x135 16-ch VFI
//   - XDNA-Omni 1440p:      single-pass fused 720p->1440p temporal SR + 320x180 16-ch VFI
//   - XDNA-TSR v3:          standalone 720p->1080p temporal neural SR
//   - XDNA-VFI v2:          standalone 512x288->256x144 native-16:9 VFI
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
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <poll.h>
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

struct FileSig {
    dev_t dev = 0;
    ino_t ino = 0;
    off_t size = 0;
    time_t mtime_s = 0;
    long mtime_ns = 0;
    bool valid = false;

    bool operator==(const FileSig& o) const {
        return valid && o.valid && dev == o.dev && ino == o.ino
            && size == o.size && mtime_s == o.mtime_s && mtime_ns == o.mtime_ns;
    }
    bool operator!=(const FileSig& o) const { return !(*this == o); }
};

inline FileSig stat_file_sig(const std::string& p) {
    struct stat st{};
    FileSig sig{};
    if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        sig.dev = st.st_dev;
        sig.ino = st.st_ino;
        sig.size = st.st_size;
        sig.mtime_s = st.st_mtim.tv_sec;
        sig.mtime_ns = st.st_mtim.tv_nsec;
        sig.valid = true;
    }
    return sig;
}

struct StreamKey {
    uint64_t client = 0;
    uint64_t gen = 0;
    bool operator==(const StreamKey& o) const { return client == o.client && gen == o.gen; }
    bool operator!=(const StreamKey& o) const { return !(*this == o); }
};

// =========================================================================
// Gamescope XWayland Touch Alignment Guard (pure libxcb + libxcb-xinput via dlopen)
//
// Zero libX11 / Zero sigsetjmp / Zero exit(1) risk if a nested Xwayland server restarts!
// When Virtual SR presents an HR swapchain (e.g. 1920x1080) onto a lower-res Gamescope
// XWayland surface (on GAMESCOPE_XWAYLAND_SERVER_ID >= 1 ONLY — never :0 Steam UI),
// saves the pre-existing XInput2 "Coordinate Transformation Matrix" on xwayland-touch*,
// scales touch 1:1 back to LR, retries lazily if xwayland-touch* spawns late, and
// unconditionally restores the saved CTM on stop, client exit, or daemon shutdown.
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

        auto it = entries_.find(conn_id);
        uint32_t old_disp = (it != entries_.end()) ? it->second.display_num : 0u;
        if (it != entries_.end() && it->second.display_num == display_num
            && it->second.applied
            && std::fabs(it->second.sx - sx) < 1e-4f && std::fabs(it->second.sy - sy) < 1e-4f) {
            return;
        }
        entries_[conn_id] = TouchEntry{display_num, sx, sy, lr_w, lr_h, hr_w, hr_h, false};
        if (old_disp != 0 && old_disp != display_num) {
            reconcile_display(old_disp);
        }
        reconcile_display(display_num);
    }

    void tick_retry() {
        auto now = Clock::now();
        if (last_retry_.time_since_epoch().count() != 0
            && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_retry_).count() < 2000) {
            return;
        }
        bool any_pending = false;
        for (const auto& kv : entries_) {
            if (!kv.second.applied) { any_pending = true; break; }
        }
        if (!any_pending) return;
        last_retry_ = now;
        std::vector<uint32_t> disps;
        for (const auto& kv : entries_) {
            if (!kv.second.applied
                && std::find(disps.begin(), disps.end(), kv.second.display_num) == disps.end()) {
                disps.push_back(kv.second.display_num);
            }
        }
        for (uint32_t d : disps) reconcile_display(d);
    }

    void restore_if_owner(uint64_t conn_id) {
        if (conn_id == 0) {
            restore_all();
            return;
        }
        auto it = entries_.find(conn_id);
        if (it == entries_.end()) return;
        uint32_t dnum = it->second.display_num;
        entries_.erase(it);
        reconcile_display(dnum);
    }

    void restore_all() {
        entries_.clear();
        std::vector<uint32_t> disps;
        disps.reserve(saved_ctms_.size());
        for (const auto& kv : saved_ctms_) disps.push_back(kv.first);
        for (uint32_t dnum : disps) {
            restore_display_saved(dnum);
        }
        saved_ctms_.clear();
        active_display_scale_.clear();
    }

private:
    struct TouchEntry {
        uint32_t display_num = 0;
        float sx = 1.0f;
        float sy = 1.0f;
        uint32_t lr_w = 0, lr_h = 0, hr_w = 0, hr_h = 0;
        bool applied = false;
    };

    // Exact ABI structs matching Linux /usr/include/xcb/{xcb,xproto,xinput}.h
    struct XcbCookie { unsigned int sequence; };
    struct XcbScreen {
        uint32_t root;
        uint32_t default_colormap;
        uint32_t white_pixel;
        uint32_t black_pixel;
        uint32_t current_input_masks;
        uint16_t width_in_pixels;
        uint16_t height_in_pixels;
        uint16_t width_in_millimeters;
        uint16_t height_in_millimeters;
        uint16_t min_installed_maps;
        uint16_t max_installed_maps;
        uint32_t root_visual;
        uint8_t  backing_stores;
        uint8_t  save_unders;
        uint8_t  root_depth;
        uint8_t  allowed_depths_len;
    };
    struct XcbScreenIter { XcbScreen* data; int rem; int index; };
    struct XcbInternAtomReply {
        uint8_t  response_type, pad0;
        uint16_t sequence;
        uint32_t length, atom;
    };
    struct XcbGetPropReply {
        uint8_t  response_type, format;
        uint16_t sequence;
        uint32_t length, type, bytes_after, value_len;
        uint8_t  pad0[12];
    };
    struct XcbXiQueryVerReply {
        uint8_t  response_type, pad0;
        uint16_t sequence;
        uint32_t length;
        uint16_t major_version, minor_version;
        uint8_t  pad1[20];
    };
    struct XcbXiQueryDevReply {
        uint8_t  response_type, pad0;
        uint16_t sequence;
        uint32_t length;
        uint16_t num_infos;
        uint8_t  pad1[22];
    };
    struct XcbXiDevInfo {
        uint16_t deviceid;
        uint16_t type;
        uint16_t attachment;
        uint16_t num_classes;
        uint16_t name_len;
        uint8_t  enabled;
        uint8_t  pad0;
    };
    struct XcbXiDevInfoIter { XcbXiDevInfo* data; int rem; int index; };
    struct XcbXiGetPropReply {
        uint8_t  response_type, pad0;
        uint16_t sequence;
        uint32_t length;
        uint32_t type;
        uint32_t bytes_after;
        uint32_t num_items;
        uint8_t  format;
        uint8_t  pad1[11];
    };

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

    bool ensure_libs() {
        if (libs_attempted_) return libs_ok_;
        libs_attempted_ = true;
        xcb_dl_ = dlopen("libxcb.so.1", RTLD_LAZY | RTLD_LOCAL);
        xi_dl_  = dlopen("libxcb-xinput.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (!xcb_dl_ || !xi_dl_) return false;

        fn_connect_          = reinterpret_cast<void*(*)(const char*, int*)>(dlsym(xcb_dl_, "xcb_connect"));
        fn_disconnect_       = reinterpret_cast<void(*)(void*)>(dlsym(xcb_dl_, "xcb_disconnect"));
        fn_has_error_        = reinterpret_cast<int(*)(void*)>(dlsym(xcb_dl_, "xcb_connection_has_error"));
        fn_flush_            = reinterpret_cast<int(*)(void*)>(dlsym(xcb_dl_, "xcb_flush"));
        fn_get_setup_        = reinterpret_cast<const void*(*)(void*)>(dlsym(xcb_dl_, "xcb_get_setup"));
        fn_roots_iter_       = reinterpret_cast<XcbScreenIter(*)(const void*)>(dlsym(xcb_dl_, "xcb_setup_roots_iterator"));
        fn_intern_atom_      = reinterpret_cast<XcbCookie(*)(void*, uint8_t, uint16_t, const char*)>(dlsym(xcb_dl_, "xcb_intern_atom"));
        fn_intern_atom_rep_  = reinterpret_cast<XcbInternAtomReply*(*)(void*, XcbCookie, void**)>(dlsym(xcb_dl_, "xcb_intern_atom_reply"));
        fn_get_prop_         = reinterpret_cast<XcbCookie(*)(void*, uint8_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>(dlsym(xcb_dl_, "xcb_get_property"));
        fn_get_prop_rep_     = reinterpret_cast<XcbGetPropReply*(*)(void*, XcbCookie, void**)>(dlsym(xcb_dl_, "xcb_get_property_reply"));
        fn_get_prop_val_     = reinterpret_cast<void*(*)(const XcbGetPropReply*)>(dlsym(xcb_dl_, "xcb_get_property_value"));
        fn_get_prop_val_len_ = reinterpret_cast<int(*)(const XcbGetPropReply*)>(dlsym(xcb_dl_, "xcb_get_property_value_length"));
        fn_req_check_        = reinterpret_cast<void*(*)(void*, XcbCookie)>(dlsym(xcb_dl_, "xcb_request_check"));

        fn_xi_qver_          = reinterpret_cast<XcbCookie(*)(void*, uint16_t, uint16_t)>(dlsym(xi_dl_, "xcb_input_xi_query_version"));
        fn_xi_qver_rep_      = reinterpret_cast<XcbXiQueryVerReply*(*)(void*, XcbCookie, void**)>(dlsym(xi_dl_, "xcb_input_xi_query_version_reply"));
        fn_xi_qdev_          = reinterpret_cast<XcbCookie(*)(void*, uint16_t)>(dlsym(xi_dl_, "xcb_input_xi_query_device"));
        fn_xi_qdev_rep_      = reinterpret_cast<XcbXiQueryDevReply*(*)(void*, XcbCookie, void**)>(dlsym(xi_dl_, "xcb_input_xi_query_device_reply"));
        fn_xi_dev_iter_      = reinterpret_cast<XcbXiDevInfoIter(*)(const XcbXiQueryDevReply*)>(dlsym(xi_dl_, "xcb_input_xi_query_device_infos_iterator"));
        fn_xi_dev_next_      = reinterpret_cast<void(*)(XcbXiDevInfoIter*)>(dlsym(xi_dl_, "xcb_input_xi_device_info_next"));
        fn_xi_dev_name_      = reinterpret_cast<char*(*)(const XcbXiDevInfo*)>(dlsym(xi_dl_, "xcb_input_xi_device_info_name"));
        fn_xi_dev_name_len_  = reinterpret_cast<int(*)(const XcbXiDevInfo*)>(dlsym(xi_dl_, "xcb_input_xi_device_info_name_length"));
        fn_xi_get_prop_      = reinterpret_cast<XcbCookie(*)(void*, uint16_t, uint8_t, uint32_t, uint32_t, uint32_t, uint32_t)>(dlsym(xi_dl_, "xcb_input_xi_get_property"));
        fn_xi_get_prop_rep_  = reinterpret_cast<XcbXiGetPropReply*(*)(void*, XcbCookie, void**)>(dlsym(xi_dl_, "xcb_input_xi_get_property_reply"));
        fn_xi_get_prop_it_   = reinterpret_cast<void*(*)(const XcbXiGetPropReply*)>(dlsym(xi_dl_, "xcb_input_xi_get_property_items"));
        fn_xi_chg_prop_chk_  = reinterpret_cast<XcbCookie(*)(void*, uint16_t, uint8_t, uint8_t, uint32_t, uint32_t, uint32_t, const void*)>(dlsym(xi_dl_, "xcb_input_xi_change_property_checked"));

        libs_ok_ = fn_connect_ && fn_disconnect_ && fn_has_error_ && fn_flush_
                && fn_get_setup_ && fn_roots_iter_ && fn_intern_atom_ && fn_intern_atom_rep_
                && fn_get_prop_ && fn_get_prop_rep_ && fn_get_prop_val_ && fn_get_prop_val_len_
                && fn_req_check_
                && fn_xi_qver_ && fn_xi_qver_rep_ && fn_xi_qdev_ && fn_xi_qdev_rep_
                && fn_xi_dev_iter_ && fn_xi_dev_next_ && fn_xi_dev_name_ && fn_xi_dev_name_len_
                && fn_xi_get_prop_ && fn_xi_get_prop_rep_ && fn_xi_get_prop_it_ && fn_xi_chg_prop_chk_;
        return libs_ok_;
    }

    void* open_gamescope_display(uint32_t display_num, uint32_t& out_ctm_atom, uint32_t& out_flt_atom) {
        out_ctm_atom = 0;
        out_flt_atom = 0;
        if (display_num < 1 || display_num > 64 || !ensure_libs()) return nullptr;
        char sock_path[64];
        std::snprintf(sock_path, sizeof(sock_path), "/tmp/.X11-unix/X%u", display_num);
        if (access(sock_path, R_OK | W_OK) != 0) return nullptr;

        char dname[32];
        std::snprintf(dname, sizeof(dname), ":%u", display_num);
        void* conn = fn_connect_(dname, nullptr);
        if (!conn || fn_has_error_(conn) != 0) {
            if (conn) fn_disconnect_(conn);
            return nullptr;
        }
        const void* setup = fn_get_setup_(conn);
        XcbScreenIter sit = setup ? fn_roots_iter_(setup) : XcbScreenIter{nullptr, 0, 0};
        if (!sit.data || sit.rem <= 0) {
            fn_disconnect_(conn);
            return nullptr;
        }
        const uint32_t root = sit.data->root;

        // Pipeline Gamescope atom + CTM/FLOAT atoms + XIQueryVersion(2, 2) in one round-trip
        static constexpr char kGsAtom[]  = "GAMESCOPE_XWAYLAND_SERVER_ID";
        static constexpr char kCtmAtom[] = "Coordinate Transformation Matrix";
        static constexpr char kFltAtom[] = "FLOAT";
        XcbCookie c_gs  = fn_intern_atom_(conn, 1, sizeof(kGsAtom) - 1, kGsAtom);
        XcbCookie c_ctm = fn_intern_atom_(conn, 0, sizeof(kCtmAtom) - 1, kCtmAtom);
        XcbCookie c_flt = fn_intern_atom_(conn, 0, sizeof(kFltAtom) - 1, kFltAtom);
        XcbCookie c_xiv = fn_xi_qver_(conn, 2, 2);

        ReplyPtr<XcbInternAtomReply> r_gs(fn_intern_atom_rep_(conn, c_gs, nullptr));
        ReplyPtr<XcbInternAtomReply> r_ctm(fn_intern_atom_rep_(conn, c_ctm, nullptr));
        ReplyPtr<XcbInternAtomReply> r_flt(fn_intern_atom_rep_(conn, c_flt, nullptr));
        ReplyPtr<XcbXiQueryVerReply> r_xiv(fn_xi_qver_rep_(conn, c_xiv, nullptr));

        if (!r_gs || r_gs->atom == 0 || !r_ctm || r_ctm->atom == 0 || !r_flt || r_flt->atom == 0
            || !r_xiv || r_xiv->major_version < 2) {
            fn_disconnect_(conn);
            return nullptr;
        }

        // Verify GAMESCOPE_XWAYLAND_SERVER_ID >= 1 (never touch :0 Steam UI or desktop Xorg!)
        ReplyPtr<XcbGetPropReply> r_prop(fn_get_prop_rep_(
            conn, fn_get_prop_(conn, 0, root, r_gs->atom, 6u /*XCB_ATOM_CARDINAL*/, 0, 1), nullptr));
        uint32_t srv_id = 0;
        if (!r_prop || r_prop->type != 6u || r_prop->format != 32 || fn_get_prop_val_len_(r_prop.ptr) < 4) {
            fn_disconnect_(conn);
            return nullptr;
        }
        std::memcpy(&srv_id, fn_get_prop_val_(r_prop.ptr), sizeof(srv_id));
        if (srv_id < 1u) {
            fn_disconnect_(conn);
            return nullptr;
        }
        out_ctm_atom = r_ctm->atom;
        out_flt_atom = r_flt->atom;
        return conn;
    }

    bool apply_display_scale(uint32_t display_num, float sx, float sy) {
        uint32_t ctm_atom = 0, flt_atom = 0;
        void* conn = open_gamescope_display(display_num, ctm_atom, flt_atom);
        if (!conn) return false;

        bool any_ok = false;
        std::vector<XcbCookie> cookies;
        ReplyPtr<XcbXiQueryDevReply> r_devs(fn_xi_qdev_rep_(conn, fn_xi_qdev_(conn, 0 /*XCB_INPUT_DEVICE_ALL*/), nullptr));
        if (r_devs) {
            auto& saved_map = saved_ctms_[display_num];
            for (XcbXiDevInfoIter it = fn_xi_dev_iter_(r_devs.ptr); it.rem > 0; fn_xi_dev_next_(&it)) {
                const XcbXiDevInfo* info = it.data;
                if (!info) continue;
                const char* nm = fn_xi_dev_name_(info);
                const int nlen = fn_xi_dev_name_len_(info);
                if (nm && nlen >= 14 && std::memcmp(nm, "xwayland-touch", 14) == 0) {
                    if (saved_map.find(info->deviceid) == saved_map.end()) {
                        ReplyPtr<XcbXiGetPropReply> rp(fn_xi_get_prop_rep_(
                            conn, fn_xi_get_prop_(conn, info->deviceid, 0, ctm_atom, flt_atom, 0, 9), nullptr));
                        // rp == nullptr means an X11 error / broken conn (not missing property); never poison saved_map!
                        if (!rp) continue;
                        std::array<float, 9> orig{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
                        if (rp->type == flt_atom && rp->format == 32 && rp->num_items == 9) {
                            const void* items = fn_xi_get_prop_it_(rp.ptr);
                            if (items) std::memcpy(orig.data(), items, sizeof(orig));
                        }
                        saved_map[info->deviceid] = orig;
                    }
                    // Compose diag(sx, sy, 1) * orig so pre-existing panel rotation/reflection CTMs are preserved
                    const auto& orig = saved_map[info->deviceid];
                    const float mat[9] = {
                        orig[0] * sx, orig[1] * sx, orig[2] * sx,
                        orig[3] * sy, orig[4] * sy, orig[5] * sy,
                        orig[6],      orig[7],      orig[8],
                    };
                    cookies.push_back(fn_xi_chg_prop_chk_(conn, info->deviceid, 0 /*REPLACE*/, 32, ctm_atom, flt_atom, 9, mat));
                }
            }
            if (!cookies.empty()) {
                fn_flush_(conn);
                for (const XcbCookie& ck : cookies) {
                    void* xerr = fn_req_check_(conn, ck);
                    if (xerr) {
                        std::free(xerr);
                    } else {
                        any_ok = true;
                    }
                }
                if (fn_has_error_(conn) != 0) any_ok = false;
            }
        }
        fn_disconnect_(conn);
        return any_ok;
    }

    void restore_display_saved(uint32_t display_num) {
        auto sit = saved_ctms_.find(display_num);
        if (sit == saved_ctms_.end() || sit->second.empty()) return;
        uint32_t ctm_atom = 0, flt_atom = 0;
        void* conn = open_gamescope_display(display_num, ctm_atom, flt_atom);
        if (!conn) return;

        bool any_ok = false;
        std::vector<XcbCookie> cookies;
        ReplyPtr<XcbXiQueryDevReply> r_devs(fn_xi_qdev_rep_(conn, fn_xi_qdev_(conn, 0), nullptr));
        if (r_devs) {
            for (XcbXiDevInfoIter it = fn_xi_dev_iter_(r_devs.ptr); it.rem > 0; fn_xi_dev_next_(&it)) {
                const XcbXiDevInfo* info = it.data;
                if (!info) continue;
                const char* nm = fn_xi_dev_name_(info);
                const int nlen = fn_xi_dev_name_len_(info);
                if (nm && nlen >= 14 && std::memcmp(nm, "xwayland-touch", 14) == 0) {
                    auto dit = sit->second.find(info->deviceid);
                    if (dit == sit->second.end()) continue; // never overwrite devices we didn't scale!
                    cookies.push_back(fn_xi_chg_prop_chk_(conn, info->deviceid, 0 /*REPLACE*/, 32, ctm_atom, flt_atom, 9, dit->second.data()));
                }
            }
            if (!cookies.empty()) {
                fn_flush_(conn);
                for (const XcbCookie& ck : cookies) {
                    void* xerr = fn_req_check_(conn, ck);
                    if (xerr) {
                        std::free(xerr);
                    } else {
                        any_ok = true;
                    }
                }
                if (fn_has_error_(conn) != 0) any_ok = false;
            }
        }
        fn_disconnect_(conn);
        if (any_ok) {
            std::fprintf(stderr, "[ally-fg-npud] Restored Gamescope touch CTM on :%u\n", display_num);
            std::fflush(stderr);
        }
    }

    void reconcile_display(uint32_t display_num) {
        uint64_t best_conn = 0;
        TouchEntry* best = nullptr;
        for (auto& kv : entries_) {
            if (kv.second.display_num == display_num && kv.first >= best_conn) {
                best_conn = kv.first;
                best = &kv.second;
            }
        }
        if (!best) {
            restore_display_saved(display_num);
            saved_ctms_.erase(display_num);
            active_display_scale_.erase(display_num);
            return;
        }
        auto mark_all_applied = [&]() {
            for (auto& kv : entries_) {
                if (kv.second.display_num == display_num) kv.second.applied = true;
            }
        };
        auto ait = active_display_scale_.find(display_num);
        if (ait != active_display_scale_.end()
            && std::fabs(ait->second.first - best->sx) < 1e-4f
            && std::fabs(ait->second.second - best->sy) < 1e-4f) {
            mark_all_applied();
            return;
        }
        if (apply_display_scale(display_num, best->sx, best->sy)) {
            mark_all_applied();
            active_display_scale_[display_num] = {best->sx, best->sy};
            std::fprintf(stderr, "[ally-fg-npud] Aligned Gamescope touch on :%u for Virtual SR %ux%u -> %ux%u (CTM %.4f x %.4f)\n",
                         display_num, best->lr_w, best->lr_h, best->hr_w, best->hr_h, best->sx, best->sy);
            std::fflush(stderr);
        } else {
            best->applied = false;
        }
    }

    bool libs_attempted_ = false;
    bool libs_ok_ = false;
    void* xcb_dl_ = nullptr;
    void* xi_dl_ = nullptr;
    Clock::time_point last_retry_{};

    void* (*fn_connect_)(const char*, int*) = nullptr;
    void  (*fn_disconnect_)(void*) = nullptr;
    int   (*fn_has_error_)(void*) = nullptr;
    int   (*fn_flush_)(void*) = nullptr;
    const void* (*fn_get_setup_)(void*) = nullptr;
    XcbScreenIter (*fn_roots_iter_)(const void*) = nullptr;
    XcbCookie (*fn_intern_atom_)(void*, uint8_t, uint16_t, const char*) = nullptr;
    XcbInternAtomReply* (*fn_intern_atom_rep_)(void*, XcbCookie, void**) = nullptr;
    XcbCookie (*fn_get_prop_)(void*, uint8_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) = nullptr;
    XcbGetPropReply* (*fn_get_prop_rep_)(void*, XcbCookie, void**) = nullptr;
    void* (*fn_get_prop_val_)(const XcbGetPropReply*) = nullptr;
    int   (*fn_get_prop_val_len_)(const XcbGetPropReply*) = nullptr;
    void* (*fn_req_check_)(void*, XcbCookie) = nullptr;

    XcbCookie (*fn_xi_qver_)(void*, uint16_t, uint16_t) = nullptr;
    XcbXiQueryVerReply* (*fn_xi_qver_rep_)(void*, XcbCookie, void**) = nullptr;
    XcbCookie (*fn_xi_qdev_)(void*, uint16_t) = nullptr;
    XcbXiQueryDevReply* (*fn_xi_qdev_rep_)(void*, XcbCookie, void**) = nullptr;
    XcbXiDevInfoIter (*fn_xi_dev_iter_)(const XcbXiQueryDevReply*) = nullptr;
    void  (*fn_xi_dev_next_)(XcbXiDevInfoIter*) = nullptr;
    char* (*fn_xi_dev_name_)(const XcbXiDevInfo*) = nullptr;
    int   (*fn_xi_dev_name_len_)(const XcbXiDevInfo*) = nullptr;
    XcbCookie (*fn_xi_get_prop_)(void*, uint16_t, uint8_t, uint32_t, uint32_t, uint32_t, uint32_t) = nullptr;
    XcbXiGetPropReply* (*fn_xi_get_prop_rep_)(void*, XcbCookie, void**) = nullptr;
    void* (*fn_xi_get_prop_it_)(const XcbXiGetPropReply*) = nullptr;
    XcbCookie (*fn_xi_chg_prop_chk_)(void*, uint16_t, uint8_t, uint8_t, uint32_t, uint32_t, uint32_t, const void*) = nullptr;

    std::unordered_map<uint64_t, TouchEntry> entries_;
    std::unordered_map<uint32_t, std::unordered_map<uint16_t, std::array<float, 9>>> saved_ctms_;
    std::unordered_map<uint32_t, std::pair<float, float>> active_display_scale_;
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
// Persistent 4-thread pool (0% idle CPU, zero stall on sleeping workers, zero UAF)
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
            total_chunks_ = 0;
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
        std::function<void(int)> bound(std::ref(fn));
        {
            std::lock_guard<std::mutex> lk(mu_);
            next_chunk_.store(0, std::memory_order_relaxed);
            total_chunks_ = n_chunks;
            worker_exc_ = nullptr;
            fn_ = &bound;
        }
        // RAII cleanup guarantees fn_ is cleared and in_flight_ reaches 0 BEFORE bound leaves scope,
        // even if fn(c) throws on main thread or a worker thread!
        struct CleanupGuard {
            CpuPool* self;
            ~CleanupGuard() {
                {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    self->fn_ = nullptr;
                    self->total_chunks_ = 0;
                }
                int fspins = 0;
                while (self->in_flight_.load(std::memory_order_acquire) > 0) {
                    if (fspins < 64) {
                        ++fspins;
                        __builtin_ia32_pause();
                    } else {
                        std::this_thread::yield();
                    }
                }
            }
        } guard{this};

        cv_.notify_all();
        std::exception_ptr main_exc = nullptr;
        for (;;) {
            int c = next_chunk_.fetch_add(1, std::memory_order_relaxed);
            if (c >= n_chunks) break;
            try {
                fn(c);
            } catch (...) {
                if (!main_exc) main_exc = std::current_exception();
                next_chunk_.store(n_chunks, std::memory_order_relaxed);
                break;
            }
        }
        // Once main exits its chunk loop, every chunk < n_chunks has either completed on main
        // or was claimed by a worker counted in in_flight_ (or aborted on exception). Clearing fn_
        // under mu_ prevents sleeping workers from starting, and waiting for in_flight_ == 0 waits
        // for all active chunks to finish cleanly without deadlocking on worker exceptions!
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = nullptr;
            total_chunks_ = 0;
        }
        int fspins = 0;
        while (in_flight_.load(std::memory_order_acquire) > 0) {
            if (fspins < 64) {
                ++fspins;
                __builtin_ia32_pause();
            } else {
                std::this_thread::yield();
            }
        }
        if (main_exc) std::rethrow_exception(main_exc);
        std::exception_ptr wexc = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            wexc = worker_exc_;
            worker_exc_ = nullptr;
        }
        if (wexc) std::rethrow_exception(wexc);
    }

private:
    void worker_loop() {
        for (;;) {
            std::function<void(int)>* task = nullptr;
            int total = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return shutdown_ || (fn_ != nullptr && next_chunk_.load(std::memory_order_relaxed) < total_chunks_);
                });
                if (shutdown_) return;
                task = fn_;
                total = total_chunks_;
                in_flight_.fetch_add(1, std::memory_order_acq_rel);
            }
            for (;;) {
                int c = next_chunk_.fetch_add(1, std::memory_order_relaxed);
                if (c >= total) break;
                try {
                    (*task)(c);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!worker_exc_) worker_exc_ = std::current_exception();
                    next_chunk_.store(total, std::memory_order_relaxed);
                    break;
                }
            }
            in_flight_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    int n_threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
    std::function<void(int)>* fn_ = nullptr;
    std::exception_ptr worker_exc_ = nullptr;
    int total_chunks_ = 0;
    bool shutdown_ = false;
    std::atomic<int> next_chunk_{0};
    std::atomic<int> in_flight_{0};
};

// =========================================================================
// Unified Soft-Binned + 4x4 Block-Diff Scene-Cut & Frozen-Frame Detector
// Used consistently across ALL 5 models (Omni Quality, Omni Perf, Omni 1440p, TSR, VFI).
//   * Soft linear histogram binning eliminates +/-1 LSB flicker false cuts at 16k boundaries
//   * 4x4 spatial block diffs catch dark-palette cuts AND prevent small moving cursors/HUD
//     animations from falsely triggering frozen-frame static pause
//   * FLAG_SKIP_STATIC disables ONLY is_static (NEVER suppresses scene cuts!)
// =========================================================================
struct CutStaticResult {
    float mean_diff = 0.0f;
    bool  is_cut = false;
    bool  is_static = false;
};

inline CutStaticResult detect_cut_and_static(
    const int8_t* prev_buf, const int8_t* curr_buf,
    size_t plane_stride, uint32_t active_w, uint32_t active_h,
    bool check_static, bool skip_static,
    uint32_t frozen_streak_min, uint32_t& streak
) {
    CutStaticResult res{};
    constexpr float inv256 = 1.0f / 256.0f;
    float h_prev[3][16] = {};
    float h_curr[3][16] = {};
    float blk_sad[16] = {};
    uint32_t blk_cnt[16] = {};
    float total_sad = 0.0f;
    uint32_t total_cnt = 0;

    const uint32_t step_y = std::max(1u, active_h / 48u);
    const uint32_t step_x = std::max(1u, active_w / 64u);
    for (uint32_t y = 0; y < active_h; y += step_y) {
        const uint32_t by = std::min(3u, (y * 4u) / active_h);
        const size_t row = static_cast<size_t>(y) * active_w;
        for (uint32_t x = 0; x < active_w; x += step_x) {
            const uint32_t bx = std::min(3u, (x * 4u) / active_w);
            const uint32_t bi = by * 4u + bx;
            const size_t p = row + x;
            float pix_sad = 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t idx = static_cast<size_t>(ch) * plane_stride + p;
                const int a = static_cast<int>(prev_buf[idx]) + 128; // [0..255]
                const int b = static_cast<int>(curr_buf[idx]) + 128;
                pix_sad += static_cast<float>(std::abs(b - a)) * inv256;

                // Soft-binning: split weight smoothly across adjacent 16-wide bins
                const int ba = std::min(14, a >> 4);
                const float fa = static_cast<float>(a - (ba << 4)) * (1.0f / 16.0f);
                const float fa_c = std::clamp(fa, 0.0f, 1.0f);
                h_prev[ch][ba]     += (1.0f - fa_c);
                h_prev[ch][ba + 1] += fa_c;

                const int bb = std::min(14, b >> 4);
                const float fb = static_cast<float>(b - (bb << 4)) * (1.0f / 16.0f);
                const float fb_c = std::clamp(fb, 0.0f, 1.0f);
                h_curr[ch][bb]     += (1.0f - fb_c);
                h_curr[ch][bb + 1] += fb_c;
            }
            total_sad += pix_sad;
            blk_sad[bi] += pix_sad;
            blk_cnt[bi]++;
            total_cnt++;
        }
    }

    res.mean_diff = total_sad / static_cast<float>(std::max(1u, total_cnt * 3u));
    const float inv_cnt = 1.0f / static_cast<float>(std::max(1u, total_cnt));
    float hist_sum = 0.0f;
    for (int ch = 0; ch < 3; ++ch) {
        for (int b = 0; b < 16; ++b) {
            hist_sum += std::fabs(h_curr[ch][b] - h_prev[ch][b]) * inv_cnt;
        }
    }
    const float rgb_hist_l1 = hist_sum / 3.0f;
    float max_block_diff = 0.0f;
    for (int bi = 0; bi < 16; ++bi) {
        if (blk_cnt[bi] > 0) {
            float bd = blk_sad[bi] / static_cast<float>(blk_cnt[bi] * 3u);
            if (bd > max_block_diff) max_block_diff = bd;
        }
    }

    res.is_cut = (res.mean_diff > 0.16f)
              || (res.mean_diff > 0.035f && rgb_hist_l1 > 0.28f)
              || (res.mean_diff > 0.025f && rgb_hist_l1 > 0.42f)
              || (res.mean_diff > 0.08f  && max_block_diff > 0.22f);

    constexpr float FROZEN_DIFF_THR = 0.00015f;
    constexpr float FROZEN_BLK_THR  = 0.0040f;
    if (res.is_cut) {
        streak = 0;
        res.is_static = false;
    } else if (check_static && !skip_static && res.mean_diff < FROZEN_DIFF_THR && max_block_diff < FROZEN_BLK_THR) {
        if (streak < frozen_streak_min) streak++;
        res.is_static = (streak >= frozen_streak_min);
    } else {
        streak = 0;
        res.is_static = false;
    }
    return res;
}

// =========================================================================
// AMD XDNA 2 NPU Engine (XDNA-Omni Quality v3 / Perf / 1440p + TSR v3 + VFI v2)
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
          // XDNA-VFI v2 buffers (3-frame signed INT8 ring + reusable raw flow output)
          xv_m1_(3 * allyfg::XV_ENC_H * allyfg::XV_ENC_W, 0),
          xv_0_(3 * allyfg::XV_ENC_H * allyfg::XV_ENC_W, 0),
          xv_1_(3 * allyfg::XV_ENC_H * allyfg::XV_ENC_W, 0),
          raw_flow_(16 * allyfg::OMNI_OUT_HW, 0) {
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
    void set_loaded_models_callback(std::function<void(uint32_t)> cb) { on_loaded_changed_ = std::move(cb); }
    void notify_loaded_models() const {
        if (!on_loaded_changed_) return;
        const uint32_t mask = (load_busy_depth_ > 0)
            ? (concurrent_sr_vfi_unsupported_ ? allyfg::LOADED_NO_CONCURRENT_SR_VFI : 0u)
            : loaded_models_mask();
        on_loaded_changed_(mask);
    }

    // Temporarily clears all LOADED_* session bits across all clients while tearing down or
    // compiling/loading an Ort::Session so any concurrent client waiting on wait_resp() uses 15s!
    struct LoadBusyGuard {
        const NpuEngine* eng;
        explicit LoadBusyGuard(const NpuEngine* e) : eng(e) {
            if (eng) {
                eng->load_busy_depth_++;
                eng->notify_loaded_models();
            }
        }
        ~LoadBusyGuard() {
            if (eng) {
                if (eng->load_busy_depth_ > 0) eng->load_busy_depth_--;
                eng->notify_loaded_models();
            }
        }
    };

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
        const std::string mpath = xdna_model_path();
        const FileSig sig = stat_file_sig(mpath);
        if (!sig.valid) {
            if (xv_loaded_) unload_xdna();
            throw std::runtime_error("XDNA-VFI v2 ONNX model not installed");
        }
        if (xv_loaded_ && sig == xv_sig_) return;
        if (xv_loaded_) {
            std::fprintf(stderr, "[ally-fg-npud] XDNA-VFI ONNX changed on disk; reloading\n");
            unload_xdna();
        }
        auto t0 = Clock::now();
        ensure_env();

        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_vfi_v2_o2_%016llx",
                      static_cast<unsigned long long>(hash_file_fnv1a(mpath)));
        Ort::SessionOptions so = make_vaip_session_options(key_buf, "2");

        // Arm LoadBusyGuard BEFORE tearing down conflicting sessions so no client sees a stale loaded bit
        LoadBusyGuard busy_guard(this);
        unload_omni();
        unload_omni_2x();
        unload_omni_1440p();
        if (concurrent_sr_vfi_unsupported_ && sr_loaded_) {
            unload_sr();
        }

        std::unique_ptr<Ort::Session> local_sess;
        try {
            local_sess = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        } catch (const std::exception&) {
            if (sr_loaded_) {
                unload_sr();
                local_sess = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
                concurrent_sr_vfi_unsupported_ = true;
            } else {
                throw;
            }
        }

        if (local_sess->GetInputCount() != 3 || local_sess->GetOutputCount() != 1) {
            throw std::runtime_error("Unexpected XDNA-VFI v2 input/output count (expected 3 inputs, 1 output)");
        }
        for (size_t i = 0; i < 3; ++i) {
            validate_i8_tensor(local_sess->GetInputTypeInfo(i), 3, allyfg::XV_ENC_H, allyfg::XV_ENC_W, "XDNA-VFI input");
        }
        validate_i8_tensor(local_sess->GetOutputTypeInfo(0), 16, allyfg::XV_OUT_H, allyfg::XV_OUT_W, "XDNA-VFI output");

        sess_xdna_ = std::move(local_sess);
        xv_sig_ = sig;
        xv_loaded_ = true;
        active_model_ = allyfg::MODEL_XDNA_VFI;
        reset_vfi_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-VFI v2 (512x288->256x144 XINT8) on AMD XDNA 2 NPU in %.1f ms\n", ms);
        std::fflush(stderr);
    }

    void ensure_sr_loaded() {
        const std::string mpath = sr_model_path();
        const FileSig sig = stat_file_sig(mpath);
        if (!sig.valid) {
            if (sr_loaded_) unload_sr();
            throw std::runtime_error("XDNA-TSR v3 ONNX model not installed");
        }
        if (sr_loaded_ && sig == sr_sig_) return;
        if (sr_loaded_) {
            std::fprintf(stderr, "[ally-fg-npud] XDNA-TSR ONNX changed on disk; reloading\n");
            unload_sr();
        }
        auto t0 = Clock::now();
        ensure_env();

        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_tsr15_o3_%016llx",
                      static_cast<unsigned long long>(hash_file_fnv1a(mpath)));
        Ort::SessionOptions so = make_vaip_session_options(key_buf, "3");

        LoadBusyGuard busy_guard(this);
        unload_omni();
        unload_omni_2x();
        unload_omni_1440p();
        if (concurrent_sr_vfi_unsupported_ && xv_loaded_) {
            unload_xdna();
        }

        std::unique_ptr<Ort::Session> local_sess;
        try {
            local_sess = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        } catch (const std::exception&) {
            if (xv_loaded_) {
                unload_xdna();
                local_sess = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
                concurrent_sr_vfi_unsupported_ = true;
            } else {
                throw;
            }
        }

        if (local_sess->GetInputCount() != 3 || local_sess->GetOutputCount() != 2) {
            throw std::runtime_error("Unexpected XDNA-TSR v3 input/output count (expected 3 inputs, 2 outputs)");
        }
        auto ti = local_sess->GetInputTypeInfo(0);
        auto shp = ti.GetTensorTypeAndShapeInfo().GetShape();
        const uint32_t in_h = (shp.size() == 4 && shp[2] > 0) ? static_cast<uint32_t>(shp[2]) : allyfg::SR_GRID_H;
        const uint32_t in_w = (shp.size() == 4 && shp[3] > 0) ? static_cast<uint32_t>(shp[3]) : allyfg::SR_GRID_W;
        if (in_w != allyfg::SR_GRID_W || in_h < allyfg::SR_GRID_H || in_h > 512u) {
            throw std::runtime_error("Unexpected XDNA-TSR v3 input dimensions");
        }
        validate_i8_tensor(local_sess->GetInputTypeInfo(0), 12, in_h, in_w, "XDNA-TSR in_curr");
        validate_i8_tensor(local_sess->GetInputTypeInfo(1), 12, in_h, in_w, "XDNA-TSR in_prev");
        validate_i8_tensor(local_sess->GetInputTypeInfo(2), allyfg::SR_STATE_CH, in_h, in_w, "XDNA-TSR in_state");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(0), allyfg::SR_RES_CH, in_h, in_w, "XDNA-TSR out_res");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(1), allyfg::SR_STATE_CH, in_h, in_w, "XDNA-TSR out_state");

        const size_t grid_hw = static_cast<size_t>(in_h) * in_w;
        resize_shared_sr_buffers(grid_hw, (in_h > allyfg::SR_GRID_H) ? (allyfg::SR_RES_CH * grid_hw) : 0u);
        sr_in_w_ = in_w;
        sr_in_h_ = in_h;
        sess_sr_ = std::move(local_sess);
        sr_sig_ = sig;
        sr_loaded_ = true;
        reset_sr_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-TSR v3 (640x%u -> 1920x1080 XINT8) on AMD XDNA 2 NPU in %.1f ms\n",
                     sr_in_h_, ms);
        std::fflush(stderr);
    }

    void ensure_omni_loaded() {
        const std::string mpath = omni_model_path();
        const FileSig sig = stat_file_sig(mpath);
        if (!sig.valid) {
            if (omni_loaded_) unload_omni();
            throw std::runtime_error("XDNA-Omni Quality v3 ONNX model not installed");
        }
        if (omni_loaded_ && sig == omni_sig_) return;
        if (omni_loaded_) {
            std::fprintf(stderr, "[ally-fg-npud] XDNA-Omni Quality ONNX changed on disk; reloading\n");
            unload_omni();
        }
        auto t0 = Clock::now();
        ensure_env();

        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_omni_v1_o3_%016llx",
                      static_cast<unsigned long long>(hash_file_fnv1a(mpath)));
        Ort::SessionOptions so = make_vaip_session_options(key_buf, "3");

        LoadBusyGuard busy_guard(this);
        unload_sr();
        unload_xdna();
        unload_omni_2x();
        unload_omni_1440p();

        auto local_sess = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        if (local_sess->GetInputCount() != 3 || local_sess->GetOutputCount() != 3) {
            throw std::runtime_error("Unexpected XDNA-Omni Quality input/output count (expected 3 inputs, 3 outputs)");
        }
        validate_i8_tensor(local_sess->GetInputTypeInfo(0), 12, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni in_curr");
        validate_i8_tensor(local_sess->GetInputTypeInfo(1), 12, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni in_prev");
        validate_i8_tensor(local_sess->GetInputTypeInfo(2), allyfg::SR_STATE_CH, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni in_state");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(0), allyfg::SR_RES_CH, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni out_res");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(1), allyfg::SR_STATE_CH, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni out_state");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(2), 16, allyfg::OMNI_OUT_H, allyfg::OMNI_OUT_W, "XDNA-Omni out_flow");

        const size_t grid_hw = static_cast<size_t>(allyfg::SR_GRID_H) * allyfg::SR_GRID_W;
        resize_shared_sr_buffers(grid_hw, 0u);
        sess_omni_ = std::move(local_sess);
        omni_sig_ = sig;
        omni_loaded_ = true;
        reset_sr_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-Omni Quality v3 (fused 720p->1080p SR + 320x180 VFI XINT8) on AMD XDNA 2 NPU in %.1f ms\n", ms);
        std::fflush(stderr);
    }

    void ensure_omni_2x_loaded() {
        const std::string mpath = omni_2x_model_path();
        const FileSig sig = stat_file_sig(mpath);
        if (!sig.valid) {
            if (omni_2x_loaded_) unload_omni_2x();
            throw std::runtime_error("XDNA-Omni Performance ONNX model not installed");
        }
        if (omni_2x_loaded_ && sig == omni2x_sig_) return;
        if (omni_2x_loaded_) {
            std::fprintf(stderr, "[ally-fg-npud] XDNA-Omni Performance ONNX changed on disk; reloading\n");
            unload_omni_2x();
        }
        auto t0 = Clock::now();
        ensure_env();

        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_omni_2x_o3_%016llx",
                      static_cast<unsigned long long>(hash_file_fnv1a(mpath)));
        Ort::SessionOptions so = make_vaip_session_options(key_buf, "3");

        LoadBusyGuard busy_guard(this);
        unload_sr();
        unload_xdna();
        unload_omni();
        unload_omni_1440p();

        auto local_sess = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        if (local_sess->GetInputCount() != 3 || local_sess->GetOutputCount() != 3) {
            throw std::runtime_error("Unexpected XDNA-Omni Performance input/output count (expected 3 inputs, 3 outputs)");
        }
        validate_i8_tensor(local_sess->GetInputTypeInfo(0), 12, allyfg::SR2X_PAD_H, allyfg::SR2X_GRID_W, "XDNA-Omni-2x in_curr");
        validate_i8_tensor(local_sess->GetInputTypeInfo(1), 12, allyfg::SR2X_PAD_H, allyfg::SR2X_GRID_W, "XDNA-Omni-2x in_prev");
        validate_i8_tensor(local_sess->GetInputTypeInfo(2), allyfg::SR_STATE_CH, allyfg::SR2X_PAD_H, allyfg::SR2X_GRID_W, "XDNA-Omni-2x in_state");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(0), allyfg::SR2X_RES_CH, allyfg::SR2X_PAD_H, allyfg::SR2X_GRID_W, "XDNA-Omni-2x out_res");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(1), allyfg::SR_STATE_CH, allyfg::SR2X_PAD_H, allyfg::SR2X_GRID_W, "XDNA-Omni-2x out_state");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(2), 16, allyfg::OMNI2X_PAD_H, allyfg::OMNI2X_OUT_W, "XDNA-Omni-2x out_flow");

        const size_t grid_hw = static_cast<size_t>(allyfg::SR2X_PAD_H) * allyfg::SR2X_GRID_W;
        resize_shared_sr_buffers(grid_hw, static_cast<size_t>(allyfg::SR2X_RES_CH) * grid_hw);
        sess_omni_2x_ = std::move(local_sess);
        omni2x_sig_ = sig;
        omni_2x_loaded_ = true;
        reset_sr_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-Omni Performance (fused 540p->1080p SR + 240x135 VFI XINT8) on AMD XDNA 2 NPU in %.1f ms\n", ms);
        std::fflush(stderr);
    }

    void ensure_omni_1440p_loaded() {
        const std::string mpath = omni_1440p_model_path();
        const FileSig sig = stat_file_sig(mpath);
        if (!sig.valid) {
            if (omni_1440p_loaded_) unload_omni_1440p();
            throw std::runtime_error("XDNA-Omni 1440p ONNX model not installed");
        }
        if (omni_1440p_loaded_ && sig == omni1440_sig_) return;
        if (omni_1440p_loaded_) {
            std::fprintf(stderr, "[ally-fg-npud] XDNA-Omni 1440p ONNX changed on disk; reloading\n");
            unload_omni_1440p();
        }
        auto t0 = Clock::now();
        ensure_env();

        char key_buf[64];
        std::snprintf(key_buf, sizeof(key_buf), "xdna_omni_1440p_o3_%016llx",
                      static_cast<unsigned long long>(hash_file_fnv1a(mpath)));
        Ort::SessionOptions so = make_vaip_session_options(key_buf, "3");

        LoadBusyGuard busy_guard(this);
        unload_sr();
        unload_xdna();
        unload_omni();
        unload_omni_2x();

        auto local_sess = std::make_unique<Ort::Session>(*env_, mpath.c_str(), so);
        if (local_sess->GetInputCount() != 3 || local_sess->GetOutputCount() != 3) {
            throw std::runtime_error("Unexpected XDNA-Omni 1440p input/output count (expected 3 inputs, 3 outputs)");
        }
        validate_i8_tensor(local_sess->GetInputTypeInfo(0), 12, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni-1440p in_curr");
        validate_i8_tensor(local_sess->GetInputTypeInfo(1), 12, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni-1440p in_prev");
        validate_i8_tensor(local_sess->GetInputTypeInfo(2), allyfg::SR_STATE_CH, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni-1440p in_state");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(0), allyfg::SR1440_RES_CH, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni-1440p out_res");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(1), allyfg::SR_STATE_CH, allyfg::SR_GRID_H, allyfg::SR_GRID_W, "XDNA-Omni-1440p out_state");
        validate_i8_tensor(local_sess->GetOutputTypeInfo(2), 16, allyfg::OMNI_OUT_H, allyfg::OMNI_OUT_W, "XDNA-Omni-1440p out_flow");

        const size_t grid_hw = static_cast<size_t>(allyfg::SR_GRID_H) * allyfg::SR_GRID_W;
        resize_shared_sr_buffers(grid_hw, 0u);
        sess_omni_1440p_ = std::move(local_sess);
        omni1440_sig_ = sig;
        omni_1440p_loaded_ = true;
        reset_sr_ring();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "[ally-fg-npud] Loaded XDNA-Omni 1440p (fused 720p->1440p SR + 320x180 VFI XINT8) on AMD XDNA 2 NPU in %.1f ms\n", ms);
        std::fflush(stderr);
    }

    void unload_omni_1440p() {
        if (!omni_1440p_loaded_) return;
        omni_1440p_loaded_ = false;
        omni1440_sig_ = FileSig{};
        notify_loaded_models();
        sess_omni_1440p_.reset();
        reset_sr_ring();
    }

    void unload_omni_2x() {
        if (!omni_2x_loaded_) return;
        omni_2x_loaded_ = false;
        omni2x_sig_ = FileSig{};
        notify_loaded_models();
        sess_omni_2x_.reset();
        reset_sr_ring();
    }

    void unload_omni() {
        if (!omni_loaded_) return;
        omni_loaded_ = false;
        omni_sig_ = FileSig{};
        notify_loaded_models();
        sess_omni_.reset();
        reset_sr_ring();
    }

    void unload_sr() {
        if (!sr_loaded_) return;
        sr_loaded_ = false;
        sr_sig_ = FileSig{};
        notify_loaded_models();
        sess_sr_.reset();
        reset_sr_ring();
    }

    void unload_xdna() {
        if (!xv_loaded_) return;
        xv_loaded_ = false;
        xv_sig_ = FileSig{};
        notify_loaded_models();
        sess_xdna_.reset();
        reset_vfi_ring();
    }

    void unload() {
        const bool was_loaded = is_loaded();
        // Clear ALL loaded flags and publish ONCE BEFORE tearing down any XRT/VAIP sessions
        // so no client ever sees a transient LOADED_* bit mid-unload!
        omni_1440p_loaded_ = false;
        omni1440_sig_ = FileSig{};
        omni_2x_loaded_ = false;
        omni2x_sig_ = FileSig{};
        omni_loaded_ = false;
        omni_sig_ = FileSig{};
        sr_loaded_ = false;
        sr_sig_ = FileSig{};
        xv_loaded_ = false;
        xv_sig_ = FileSig{};
        concurrent_sr_vfi_unsupported_ = false;
        notify_loaded_models();
        sess_omni_1440p_.reset();
        sess_omni_2x_.reset();
        sess_omni_.reset();
        sess_sr_.reset();
        sess_xdna_.reset();
        reset_ring();
        if (was_loaded) {
            std::fprintf(stderr, "[ally-fg-npud] Unloaded NPU sessions (idle)\n");
            std::fflush(stderr);
        }
    }

    void reset_vfi_ring() {
        xv_primed_ = 0;
        xv_static_streak_ = 0;
        xv_stream_key_ = StreamKey{};
        xv_prev_seq_ = 0;
        xv_owner_ = 0;
    }

    void reset_vfi_ring_if_owner(uint64_t client_key) {
        if (xv_owner_ == 0 || xv_owner_ == client_key) reset_vfi_ring();
    }

    // Reset FG pairing state without wiping live SR temporal history (for OP_RESET when FG toggles off/on)
    void reset_fg_pairing_if_owner(uint64_t client_key) {
        reset_vfi_ring_if_owner(client_key);
        if (sr_owner_ == 0 || sr_owner_ == client_key) {
            sr_had_fg_prev_ = false;
            sr_prev_fg_gen_ = 0;
            sr_prev_fg_seq_ = 0;
            sr_static_streak_ = 0;
        }
    }

    void reset_sr_ring() {
        sr_primed_ = false;
        sr_static_streak_ = 0;
        sr_stream_key_ = StreamKey{};
        sr_prev_seq_ = 0;
        sr_had_fg_prev_ = false;
        sr_prev_fg_gen_ = 0;
        sr_prev_fg_seq_ = 0;
        sr_owner_ = 0;
        std::fill(sr_state_.begin(), sr_state_.end(), static_cast<int8_t>(0));
    }

    void reset_sr_ring_if_owner(uint64_t client_key) {
        if (sr_owner_ == 0 || sr_owner_ == client_key) reset_sr_ring();
    }

    void reset_ring() {
        reset_vfi_ring();
        reset_sr_ring();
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
        sr_owner_ = client_key;

        auto t_total = Clock::now();
        const StreamKey sk{client_key, sr_slot.gen};
        const bool bgra = (sr_slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const bool skip_static = fg_slot && ((fg_slot->flags & allyfg::FLAG_SKIP_STATIC) != 0);
        constexpr uint32_t GW = allyfg::SR_GRID_W; // 640
        constexpr uint32_t GH = allyfg::SR_GRID_H; // 360
        constexpr size_t plane = static_cast<size_t>(GW) * GH;

        // 1. 16-chunk S2D(2) 1280x720 RGBA8 -> INT8 [12, 360, 640]
        s2d_pack_rgba_to_i8(sr_slot.in_pixels, allyfg::SR_IN_W, GH, GW, GH, bgra, sr_curr_.data());

        // 2. Unified soft-binned + 4x4 block scene-cut & frozen-frame check
        bool reset_state = (!sr_primed_ || sk != sr_stream_key_ || sr_slot.seq <= sr_prev_seq_);
        bool is_cut = false;
        bool is_st = false;
        if (!reset_state) {
            CutStaticResult cs = detect_cut_and_static(
                sr_prev_.data(), sr_curr_.data(), plane, GW, GH,
                fg_slot != nullptr, skip_static, 30u, sr_static_streak_);
            if (fg_slot) fg_slot->mean_diff = cs.mean_diff;
            if (cs.is_cut) {
                is_cut = true;
                reset_state = true;
                sr_slot.scene_cut = 1u;
                if (fg_slot) fg_slot->scene_cut = 1u;
            } else if (cs.is_static && fg_slot) {
                is_st = true;
                fg_slot->is_static = 1u;
            }
        } else {
            if (fg_slot) fg_slot->mean_diff = 0.0f;
            sr_static_streak_ = 0;
        }

        if (reset_state) {
            std::memcpy(sr_prev_.data(), sr_curr_.data(), sr_curr_.size());
            std::fill(sr_state_.begin(), sr_state_.end(), static_cast<int8_t>(0));
        }

        // 3. Zero-copy fused XDNA-Omni 1440p NPU pass -> writes directly into sr_slot.out_res_i8, sr_next_state_, raw_flow_!
        const char* in_n[]  = {"in_curr", "in_prev", "in_state"};
        const char* out_n[] = {"out_res", "out_state", "out_flow"};
        int64_t shp12[]  = {1, 12, static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp8[]   = {1, static_cast<int64_t>(allyfg::SR_STATE_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp_r[]  = {1, static_cast<int64_t>(allyfg::SR1440_RES_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp_fl[] = {1, 16, static_cast<int64_t>(allyfg::OMNI_OUT_H), static_cast<int64_t>(allyfg::OMNI_OUT_W)};
        constexpr size_t OHW = allyfg::OMNI_OUT_HW;

        std::array<Ort::Value, 3> ins = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_curr_.data(), sr_curr_.size(), shp12, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_prev_.data(), sr_prev_.size(), shp12, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_state_.data(), sr_state_.size(), shp8, 4),
        };
        std::array<Ort::Value, 3> outs = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_slot.out_res_i8, allyfg::SR1440_OUT_BYTES, shp_r, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_next_state_.data(), sr_next_state_.size(), shp8, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, raw_flow_.data(), 16 * OHW, shp_fl, 4),
        };

        auto t_npu = Clock::now();
        sess_omni_1440p_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, outs.data(), 3);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();
        sr_slot.ready = 1u;

        // 4. Pack 320x180 4-plane RGBA16F flow/logits/aux when FG stream is continuous
        if (fg_slot) {
            const bool fg_continuous = !reset_state && sr_had_fg_prev_
                                    && fg_slot->gen == sr_prev_fg_gen_
                                    && fg_slot->seq > sr_prev_fg_seq_;
            if (fg_continuous && !is_st) {
                pack_flow_f16_planes(raw_flow_.data(), OHW, OHW, fg_slot->out_pack_f16);
                fg_slot->pair_a = sr_prev_fg_seq_;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            } else if (is_cut || is_st) {
                fg_slot->pair_a = sr_had_fg_prev_ ? sr_prev_fg_seq_ : 0u;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            }
        }

        // Unconditional state rotation (even on is_st so temporal state never drifts stale!)
        std::swap(sr_prev_, sr_curr_);
        std::swap(sr_state_, sr_next_state_);
        sr_primed_ = true;
        sr_stream_key_ = sk;
        sr_prev_seq_ = sr_slot.seq;
        if (fg_slot) {
            sr_had_fg_prev_ = true;
            sr_prev_fg_gen_ = fg_slot->gen;
            sr_prev_fg_seq_ = fg_slot->seq;
        } else {
            sr_had_fg_prev_ = false;
            sr_prev_fg_seq_ = 0;
        }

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
    // XDNA-Omni Performance: Single-Pass 540p->1080p SR + optional 240x135 VFI Flow!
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
        sr_owner_ = client_key;

        auto t_total = Clock::now();
        const StreamKey sk{client_key, sr_slot.gen};
        const bool bgra = (sr_slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const bool skip_static = fg_slot && ((fg_slot->flags & allyfg::FLAG_SKIP_STATIC) != 0);
        constexpr uint32_t GW = allyfg::SR2X_GRID_W; // 480
        constexpr uint32_t GH = allyfg::SR2X_GRID_H; // 270 active rows
        constexpr uint32_t PH = allyfg::SR2X_PAD_H;  // 272 padded NPU rows
        constexpr size_t pad_plane = static_cast<size_t>(GW) * PH;
        constexpr size_t act_plane = static_cast<size_t>(GW) * GH;

        // 1. 16-chunk S2D(2) 960x540 RGBA8 -> INT8 [12, 272, 480] with bottom-row replicate pad
        s2d_pack_rgba_to_i8(sr_slot.in_pixels, allyfg::SR2X_IN_W, GH, GW, PH, bgra, sr_curr_.data());

        // 2. Unified soft-binned + 4x4 block scene-cut & frozen-frame check over active 480x270 rows
        bool reset_state = (!sr_primed_ || sk != sr_stream_key_ || sr_slot.seq <= sr_prev_seq_);
        bool is_cut = false;
        bool is_st = false;
        if (!reset_state) {
            CutStaticResult cs = detect_cut_and_static(
                sr_prev_.data(), sr_curr_.data(), pad_plane, GW, GH,
                fg_slot != nullptr, skip_static, 30u, sr_static_streak_);
            if (fg_slot) fg_slot->mean_diff = cs.mean_diff;
            if (cs.is_cut) {
                is_cut = true;
                reset_state = true;
                sr_slot.scene_cut = 1u;
                if (fg_slot) fg_slot->scene_cut = 1u;
            } else if (cs.is_static && fg_slot) {
                is_st = true;
                fg_slot->is_static = 1u;
            }
        } else {
            if (fg_slot) fg_slot->mean_diff = 0.0f;
            sr_static_streak_ = 0;
        }

        if (reset_state) {
            std::memcpy(sr_prev_.data(), sr_curr_.data(), sr_curr_.size());
            std::fill(sr_state_.begin(), sr_state_.end(), static_cast<int8_t>(0));
        }

        // 3. Zero-copy fused XDNA-Omni Performance NPU pass
        const char* in_n[]  = {"in_curr", "in_prev", "in_state"};
        const char* out_n[] = {"out_res", "out_state", "out_flow"};
        int64_t shp12[]  = {1, 12, static_cast<int64_t>(PH), static_cast<int64_t>(GW)};
        int64_t shp8[]   = {1, static_cast<int64_t>(allyfg::SR_STATE_CH), static_cast<int64_t>(PH), static_cast<int64_t>(GW)};
        int64_t shp_r[]  = {1, static_cast<int64_t>(allyfg::SR2X_RES_CH), static_cast<int64_t>(PH), static_cast<int64_t>(GW)};
        int64_t shp_fl[] = {1, 16, static_cast<int64_t>(allyfg::OMNI2X_PAD_H), static_cast<int64_t>(allyfg::OMNI2X_OUT_W)};
        constexpr size_t SRC_FHW = static_cast<size_t>(allyfg::OMNI2X_PAD_H) * allyfg::OMNI2X_OUT_W; // 136 * 240
        constexpr size_t DST_FHW = allyfg::OMNI2X_OUT_HW;                                            // 135 * 240

        std::array<Ort::Value, 3> ins = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_curr_.data(), sr_curr_.size(), shp12, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_prev_.data(), sr_prev_.size(), shp12, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_state_.data(), sr_state_.size(), shp8, 4),
        };
        std::array<Ort::Value, 3> outs = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_pad_res_.data(), sr_pad_res_.size(), shp_r, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_next_state_.data(), sr_next_state_.size(), shp8, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, raw_flow_.data(), 16 * SRC_FHW, shp_fl, 4),
        };

        auto t_npu = Clock::now();
        sess_omni_2x_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, outs.data(), 3);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();

        // 4. Crop top 270 active rows per channel of SR residual (48*270*480 == SR_OUT_BYTES)
        const int8_t* raw_res = sr_pad_res_.data();
        for (uint32_t ch = 0; ch < allyfg::SR2X_RES_CH; ++ch) {
            std::memcpy(sr_slot.out_res_i8 + static_cast<size_t>(ch) * act_plane,
                        raw_res + static_cast<size_t>(ch) * pad_plane,
                        act_plane);
        }
        sr_slot.ready = 1u;

        // 5. Pack top 135 active rows (240x135) of 4-plane RGBA16F flow/logits/aux when FG stream is continuous
        if (fg_slot) {
            const bool fg_continuous = !reset_state && sr_had_fg_prev_
                                    && fg_slot->gen == sr_prev_fg_gen_
                                    && fg_slot->seq > sr_prev_fg_seq_;
            if (fg_continuous && !is_st) {
                pack_flow_f16_planes(raw_flow_.data(), SRC_FHW, DST_FHW, fg_slot->out_pack_f16);
                fg_slot->pair_a = sr_prev_fg_seq_;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            } else if (is_cut || is_st) {
                fg_slot->pair_a = sr_had_fg_prev_ ? sr_prev_fg_seq_ : 0u;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            }
        }

        // Unconditional state rotation (even on is_st!)
        std::swap(sr_prev_, sr_curr_);
        std::swap(sr_state_, sr_next_state_);
        sr_primed_ = true;
        sr_stream_key_ = sk;
        sr_prev_seq_ = sr_slot.seq;
        if (fg_slot) {
            sr_had_fg_prev_ = true;
            sr_prev_fg_gen_ = fg_slot->gen;
            sr_prev_fg_seq_ = fg_slot->seq;
        } else {
            sr_had_fg_prev_ = false;
            sr_prev_fg_seq_ = 0;
        }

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
    // XDNA-Omni Quality v3: Single-Pass Fused 720p->1080p SR + optional 320x180 VFI Flow!
    // Serves BOTH OP_SR_PROCESS (fg_slot == nullptr) AND OP_SR_FG_PROCESS!
    // ---------------------------------------------------------------------
    void process_omni_slot(allyfg::SrShmSlot& sr_slot, allyfg::ShmSlot* fg_slot, uint64_t client_key = 0) {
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
            fg_slot->out_model_id = allyfg::MODEL_XDNA_OMNI;
            fg_slot->out_w = allyfg::OMNI_OUT_W;
            fg_slot->out_h = allyfg::OMNI_OUT_H;
            fg_slot->out_planes = allyfg::OMNI_PLANES;
            fg_slot->npu_ms = 0.0f;
            fg_slot->cpu_glue_ms = 0.0f;
        }

        if (!has_omni_model() || sr_slot.in_w != allyfg::SR_IN_W || sr_slot.in_h != allyfg::SR_IN_H) {
            sr_slot.status = 1;
            if (fg_slot) fg_slot->status = 1;
            return;
        }

        ensure_omni_loaded();
        active_model_ = allyfg::MODEL_XDNA_OMNI;
        sr_owner_ = client_key;

        auto t_total = Clock::now();
        const StreamKey sk{client_key, sr_slot.gen};
        const bool bgra = (sr_slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const bool skip_static = fg_slot && ((fg_slot->flags & allyfg::FLAG_SKIP_STATIC) != 0);
        constexpr uint32_t GW = allyfg::SR_GRID_W; // 640
        constexpr uint32_t GH = allyfg::SR_GRID_H; // 360
        constexpr size_t plane = static_cast<size_t>(GW) * GH;

        // 1. 16-chunk S2D(2) 1280x720 RGBA8 -> INT8 [12, 360, 640]
        s2d_pack_rgba_to_i8(sr_slot.in_pixels, allyfg::SR_IN_W, GH, GW, GH, bgra, sr_curr_.data());

        // 2. Unified soft-binned + 4x4 block scene-cut & frozen-frame check
        bool reset_state = (!sr_primed_ || sk != sr_stream_key_ || sr_slot.seq <= sr_prev_seq_);
        bool is_cut = false;
        bool is_st = false;
        if (!reset_state) {
            CutStaticResult cs = detect_cut_and_static(
                sr_prev_.data(), sr_curr_.data(), plane, GW, GH,
                fg_slot != nullptr, skip_static, 30u, sr_static_streak_);
            if (fg_slot) fg_slot->mean_diff = cs.mean_diff;
            if (cs.is_cut) {
                is_cut = true;
                reset_state = true;
                sr_slot.scene_cut = 1u;
                if (fg_slot) fg_slot->scene_cut = 1u;
            } else if (cs.is_static && fg_slot) {
                is_st = true;
                fg_slot->is_static = 1u;
            }
        } else {
            if (fg_slot) fg_slot->mean_diff = 0.0f;
            sr_static_streak_ = 0;
        }

        if (reset_state) {
            std::memcpy(sr_prev_.data(), sr_curr_.data(), sr_curr_.size());
            std::fill(sr_state_.begin(), sr_state_.end(), static_cast<int8_t>(0));
        }

        // 3. Zero-copy fused XDNA-Omni Quality v3 NPU pass
        const char* in_n[]  = {"in_curr", "in_prev", "in_state"};
        const char* out_n[] = {"out_res", "out_state", "out_flow"};
        int64_t shp12[]  = {1, 12, static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp8[]   = {1, static_cast<int64_t>(allyfg::SR_STATE_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp_r[]  = {1, static_cast<int64_t>(allyfg::SR_RES_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp_fl[] = {1, 16, static_cast<int64_t>(allyfg::OMNI_OUT_H), static_cast<int64_t>(allyfg::OMNI_OUT_W)};
        constexpr size_t OHW = allyfg::OMNI_OUT_HW;

        std::array<Ort::Value, 3> ins = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_curr_.data(), sr_curr_.size(), shp12, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_prev_.data(), sr_prev_.size(), shp12, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_state_.data(), sr_state_.size(), shp8, 4),
        };
        std::array<Ort::Value, 3> outs = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_slot.out_res_i8, allyfg::SR_OUT_BYTES, shp_r, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_next_state_.data(), sr_next_state_.size(), shp8, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, raw_flow_.data(), 16 * OHW, shp_fl, 4),
        };

        auto t_npu = Clock::now();
        sess_omni_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, outs.data(), 3);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();
        sr_slot.ready = 1u;

        // 4. Pack 320x180 4-plane RGBA16F flow/logits/aux when FG stream is continuous
        if (fg_slot) {
            const bool fg_continuous = !reset_state && sr_had_fg_prev_
                                    && fg_slot->gen == sr_prev_fg_gen_
                                    && fg_slot->seq > sr_prev_fg_seq_;
            if (fg_continuous && !is_st) {
                pack_flow_f16_planes(raw_flow_.data(), OHW, OHW, fg_slot->out_pack_f16);
                fg_slot->pair_a = sr_prev_fg_seq_;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            } else if (is_cut || is_st) {
                fg_slot->pair_a = sr_had_fg_prev_ ? sr_prev_fg_seq_ : 0u;
                fg_slot->pair_b = fg_slot->seq;
                fg_slot->ready = 1u;
            }
        }

        // Unconditional state rotation (even on is_st!)
        std::swap(sr_prev_, sr_curr_);
        std::swap(sr_state_, sr_next_state_);
        sr_primed_ = true;
        sr_stream_key_ = sk;
        sr_prev_seq_ = sr_slot.seq;
        if (fg_slot) {
            sr_had_fg_prev_ = true;
            sr_prev_fg_gen_ = fg_slot->gen;
            sr_prev_fg_seq_ = fg_slot->seq;
        } else {
            sr_had_fg_prev_ = false;
            sr_prev_fg_seq_ = 0;
        }

        double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total).count();
        float cpu_ms = static_cast<float>(std::max(0.0, tot_ms - npu_ms));
        sr_slot.npu_ms = static_cast<float>(npu_ms);
        sr_slot.cpu_glue_ms = cpu_ms;
        if (fg_slot) {
            fg_slot->npu_ms = static_cast<float>(npu_ms);
            fg_slot->cpu_glue_ms = cpu_ms;
        }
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
        active_model_ = allyfg::MODEL_XDNA_TSR;
        sr_owner_ = client_key;

        auto t_total = Clock::now();
        const StreamKey sk{client_key, slot.gen};
        const bool bgra = (slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const uint32_t GW = sr_in_w_; // 640
        const uint32_t GH = sr_in_h_; // 360 or 384
        const size_t plane = static_cast<size_t>(GW) * GH;

        // 1. 16-chunk S2D(2) RGBA8 -> INT8 [12, GH, 640]
        s2d_pack_rgba_to_i8(slot.in_pixels, allyfg::SR_IN_W, allyfg::SR_GRID_H, GW, GH, bgra, sr_curr_.data());

        // 2. Unified soft-binned + 4x4 block scene-cut detector (resets recurrent state cleanly on cuts!)
        bool reset_state = (!sr_primed_ || sk != sr_stream_key_ || slot.seq <= sr_prev_seq_);
        if (!reset_state) {
            CutStaticResult cs = detect_cut_and_static(
                sr_prev_.data(), sr_curr_.data(), plane, GW, allyfg::SR_GRID_H,
                false, true, 30u, sr_static_streak_);
            if (cs.is_cut) {
                reset_state = true;
                slot.scene_cut = 1u;
            }
        }
        if (reset_state) {
            std::memcpy(sr_prev_.data(), sr_curr_.data(), sr_curr_.size());
            std::fill(sr_state_.begin(), sr_state_.end(), static_cast<int8_t>(0));
        }

        // 3. Zero-copy XDNA-TSR v3 INT8 inference
        const char* in_n[]  = {"in_curr", "in_prev", "in_state"};
        const char* out_n[] = {"out_res", "out_state"};
        int64_t shp12[] = {1, 12, static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp8[]  = {1, static_cast<int64_t>(allyfg::SR_STATE_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        int64_t shp_r[] = {1, static_cast<int64_t>(allyfg::SR_RES_CH), static_cast<int64_t>(GH), static_cast<int64_t>(GW)};
        const bool direct_out = (GH == allyfg::SR_GRID_H);
        int8_t* res_dst = direct_out ? slot.out_res_i8 : sr_pad_res_.data();
        const size_t res_bytes = direct_out ? allyfg::SR_OUT_BYTES : sr_pad_res_.size();

        std::array<Ort::Value, 3> ins = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_curr_.data(), sr_curr_.size(), shp12, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_prev_.data(), sr_prev_.size(), shp12, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_state_.data(), sr_state_.size(), shp8, 4),
        };
        std::array<Ort::Value, 2> outs = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, res_dst, res_bytes, shp_r, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, sr_next_state_.data(), sr_next_state_.size(), shp8, 4),
        };

        auto t_npu = Clock::now();
        sess_sr_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, outs.data(), 2);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();

        if (!direct_out) {
            const size_t dst_plane = static_cast<size_t>(allyfg::SR_GRID_H) * allyfg::SR_GRID_W;
            const int8_t* raw_res = sr_pad_res_.data();
            for (uint32_t ch = 0; ch < allyfg::SR_RES_CH; ++ch) {
                std::memcpy(slot.out_res_i8 + ch * dst_plane, raw_res + ch * plane, dst_plane);
            }
        }

        std::swap(sr_prev_, sr_curr_);
        std::swap(sr_state_, sr_next_state_);
        sr_primed_ = true;
        sr_stream_key_ = sk;
        sr_prev_seq_ = slot.seq;
        sr_had_fg_prev_ = false;
        sr_prev_fg_seq_ = 0;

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

    static uint64_t hash_file_fnv1a(const std::string& p) {
        uint64_t h = 14695981039346656037ULL;
        std::ifstream mf(p, std::ios::binary);
        char buf[65536];
        while (mf) {
            mf.read(buf, sizeof(buf));
            std::streamsize n = mf.gcount();
            for (std::streamsize i = 0; i < n; ++i) {
                h ^= static_cast<uint8_t>(buf[i]);
                h *= 1099511628211ULL;
            }
        }
        return h;
    }

    Ort::SessionOptions make_vaip_session_options(const char* cache_key, const char* opt_level) {
        std::string cache_dir = base_dir_ + "/cache";
        mkdir(cache_dir.c_str(), 0755);

        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(1);
        so.SetInterOpNumThreads(1);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        so.AddConfigEntry("session.inter_op.allow_spinning", "0");

        std::unordered_map<std::string, std::string> opts;
        opts["cache_dir"] = cache_dir;
        opts["cache_key"] = cache_key;
        opts["enable_cache_file_io_in_mem"] = "0";
        opts["target"] = "X2";
        opts["opt_level"] = opt_level;
        if (file_exists(xclbin_path())) {
            opts["xclbin"] = xclbin_path();
        }
        so.AppendExecutionProvider_V2(*env_, npu_devs_, opts);
        return so;
    }

    static void validate_i8_tensor(const Ort::TypeInfo& ti, int64_t exp_c, int64_t exp_h, int64_t exp_w, const char* label) {
        auto info = ti.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) {
            throw std::runtime_error(std::string("Unexpected element type for ") + label + " (expected INT8)");
        }
        auto shp = info.GetShape();
        if (shp.size() != 4 || (shp[0] != 1 && shp[0] != -1) || shp[1] != exp_c || shp[2] != exp_h || shp[3] != exp_w) {
            throw std::runtime_error(std::string("Unexpected tensor shape for ") + label);
        }
    }

    void resize_shared_sr_buffers(size_t grid_hw, size_t pad_res_bytes) {
        sr_curr_.assign(12 * grid_hw, 0);
        sr_prev_.assign(12 * grid_hw, 0);
        sr_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        sr_next_state_.assign(allyfg::SR_STATE_CH * grid_hw, 0);
        if (pad_res_bytes > 0) {
            sr_pad_res_.assign(pad_res_bytes, 0);
        } else {
            sr_pad_res_.clear();
            sr_pad_res_.shrink_to_fit();
        }
    }

    void s2d_pack_rgba_to_i8(const uint8_t* px, uint32_t in_w, uint32_t active_gh,
                             uint32_t grid_w, uint32_t pad_gh, bool bgra, int8_t* dst) {
        const size_t plane = static_cast<size_t>(grid_w) * pad_gh;
        const int8_t* lut = u8_to_i8_lut_.data();
        constexpr int N_CHUNKS = 16;
        pool_.parallel_for(N_CHUNKS, [&](int chunk) {
            const uint32_t y0 = (active_gh * static_cast<uint32_t>(chunk)) / N_CHUNKS;
            const uint32_t y1 = (active_gh * static_cast<uint32_t>(chunk + 1)) / N_CHUNKS;
            for (uint32_t by = y0; by < y1; ++by) {
                const uint8_t* row0 = px + static_cast<size_t>(by * 2u) * in_w * 4u;
                const uint8_t* row1 = row0 + static_cast<size_t>(in_w) * 4u;
                const size_t dst_row = static_cast<size_t>(by) * grid_w;
                int8_t* c0  = dst + 0  * plane + dst_row;
                int8_t* c1  = dst + 1  * plane + dst_row;
                int8_t* c2  = dst + 2  * plane + dst_row;
                int8_t* c3  = dst + 3  * plane + dst_row;
                int8_t* c4  = dst + 4  * plane + dst_row;
                int8_t* c5  = dst + 5  * plane + dst_row;
                int8_t* c6  = dst + 6  * plane + dst_row;
                int8_t* c7  = dst + 7  * plane + dst_row;
                int8_t* c8  = dst + 8  * plane + dst_row;
                int8_t* c9  = dst + 9  * plane + dst_row;
                int8_t* c10 = dst + 10 * plane + dst_row;
                int8_t* c11 = dst + 11 * plane + dst_row;
                if (bgra) {
                    for (uint32_t bx = 0; bx < grid_w; ++bx) {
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
                    for (uint32_t bx = 0; bx < grid_w; ++bx) {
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
        // Replicate bottom LR row into any padded S2D rows (matches F.pad(..., mode="replicate") + s2d_2x)
        if (pad_gh > active_gh) {
            for (uint32_t sub = 0; sub < 6u; ++sub) {
                const int8_t* src_bot = dst + (6u + sub) * plane + static_cast<size_t>(active_gh - 1u) * grid_w;
                for (uint32_t by = active_gh; by < pad_gh; ++by) {
                    std::memcpy(dst + sub * plane + static_cast<size_t>(by) * grid_w, src_bot, grid_w);
                    std::memcpy(dst + (6u + sub) * plane + static_cast<size_t>(by) * grid_w, src_bot, grid_w);
                }
            }
        }
    }

    // 4-loop L1D-safe parallel RGBA16F flow/logit/aux packer (5 streams per pass instead of 20)
    void pack_flow_f16_planes(const int8_t* raw, size_t src_hw, size_t dst_hw, uint16_t* dst_pack) {
        uint16_t* pack_a   = dst_pack;
        uint16_t* pack_b   = pack_a   + dst_hw * 4;
        uint16_t* pack_c   = pack_b   + dst_hw * 4;
        uint16_t* pack_aux = pack_c   + dst_hw * 4;

        const uint16_t* lf = lut_flow_f16_.data()  + 128;
        const uint16_t* ll = lut_logit_f16_.data() + 128;
        const uint16_t* la = lut_acc_f16_.data()   + 128;
        const uint16_t* ls = lut_sig6_f16_.data()  + 128;

        constexpr int N_CHUNKS = 16;
        pool_.parallel_for(N_CHUNKS, [&](int chunk) {
            const size_t i0 = (dst_hw * static_cast<size_t>(chunk)) / N_CHUNKS;
            const size_t i1 = (dst_hw * static_cast<size_t>(chunk + 1)) / N_CHUNKS;

            const int8_t* r0 = raw +  0 * src_hw;
            const int8_t* r1 = raw +  1 * src_hw;
            const int8_t* r2 = raw +  2 * src_hw;
            const int8_t* r3 = raw +  3 * src_hw;
            for (size_t i = i0; i < i1; ++i) {
                const size_t d = i * 4;
                pack_a[d + 0] = lf[r0[i]];
                pack_a[d + 1] = lf[r1[i]];
                pack_a[d + 2] = lf[r2[i]];
                pack_a[d + 3] = lf[r3[i]];
            }

            const int8_t* r4 = raw +  4 * src_hw;
            const int8_t* r5 = raw +  5 * src_hw;
            const int8_t* r6 = raw +  6 * src_hw;
            const int8_t* r7 = raw +  7 * src_hw;
            for (size_t i = i0; i < i1; ++i) {
                const size_t d = i * 4;
                pack_b[d + 0] = lf[r4[i]];
                pack_b[d + 1] = lf[r5[i]];
                pack_b[d + 2] = lf[r6[i]];
                pack_b[d + 3] = lf[r7[i]];
            }

            const int8_t* r8  = raw +  8 * src_hw;
            const int8_t* r9  = raw +  9 * src_hw;
            const int8_t* r10 = raw + 10 * src_hw;
            const int8_t* r11 = raw + 11 * src_hw;
            for (size_t i = i0; i < i1; ++i) {
                const size_t d = i * 4;
                pack_c[d + 0] = ll[r8[i]];
                pack_c[d + 1] = ll[r9[i]];
                pack_c[d + 2] = ll[r10[i]];
                pack_c[d + 3] = ll[r11[i]];
            }

            const int8_t* r12 = raw + 12 * src_hw;
            const int8_t* r13 = raw + 13 * src_hw;
            const int8_t* r14 = raw + 14 * src_hw;
            const int8_t* r15 = raw + 15 * src_hw;
            for (size_t i = i0; i < i1; ++i) {
                const size_t d = i * 4;
                pack_aux[d + 0] = la[r12[i]];
                pack_aux[d + 1] = la[r13[i]];
                pack_aux[d + 2] = ls[r14[i]];
                pack_aux[d + 3] = ls[r15[i]];
            }
        });
    }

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
    // XDNA-VFI v2 Single-Pass XINT8 Path (512x288 -> 256x144)
    // ---------------------------------------------------------------------
    void pixels_to_planar_i8(const uint8_t* px, uint32_t src_w, uint32_t src_h, bool bgra, std::vector<int8_t>& dst) {
        constexpr uint32_t DW = allyfg::XV_ENC_W;
        constexpr uint32_t DH = allyfg::XV_ENC_H;
        constexpr size_t plane = static_cast<size_t>(DW) * DH;
        int8_t* r = dst.data();
        int8_t* g = r + plane;
        int8_t* b = g + plane;
        const int8_t* lut = u8_to_i8_lut_.data();
        constexpr int N_CHUNKS = 16;

        if (src_w == DW && src_h == DH) {
            pool_.parallel_for(N_CHUNKS, [&](int chunk) {
                const size_t i0 = (plane * static_cast<size_t>(chunk)) / N_CHUNKS;
                const size_t i1 = (plane * static_cast<size_t>(chunk + 1)) / N_CHUNKS;
                if (bgra) {
                    for (size_t i = i0; i < i1; ++i) {
                        const size_t p = i * 4;
                        b[i] = lut[px[p + 0]];
                        g[i] = lut[px[p + 1]];
                        r[i] = lut[px[p + 2]];
                    }
                } else {
                    for (size_t i = i0; i < i1; ++i) {
                        const size_t p = i * 4;
                        r[i] = lut[px[p + 0]];
                        g[i] = lut[px[p + 1]];
                        b[i] = lut[px[p + 2]];
                    }
                }
            });
        } else {
            const uint32_t sw = std::max(1u, src_w);
            const uint32_t sh = std::max(1u, src_h);
            pool_.parallel_for(N_CHUNKS, [&](int chunk) {
                const uint32_t y0 = (DH * static_cast<uint32_t>(chunk)) / N_CHUNKS;
                const uint32_t y1 = (DH * static_cast<uint32_t>(chunk + 1)) / N_CHUNKS;
                for (uint32_t y = y0; y < y1; ++y) {
                    const uint32_t sy = static_cast<uint32_t>((static_cast<uint64_t>(y) * sh) / DH);
                    for (uint32_t x = 0; x < DW; ++x) {
                        const uint32_t sx = static_cast<uint32_t>((static_cast<uint64_t>(x) * sw) / DW);
                        const size_t si = (static_cast<size_t>(sy) * sw + sx) * 4;
                        const size_t di = static_cast<size_t>(y) * DW + x;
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
            });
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
        xv_owner_ = client_key;

        const StreamKey sk{client_key, slot.gen};
        if (sk != xv_stream_key_) {
            xv_primed_ = 0;
            xv_static_streak_ = 0;
            xv_stream_key_ = sk;
            xv_prev_seq_ = 0;
        } else if (xv_primed_ >= 1 && slot.seq < xv_prev_seq_) {
            xv_primed_ = 0;
            xv_static_streak_ = 0;
            xv_prev_seq_ = 0;
        } else if (xv_primed_ >= 1 && slot.seq == xv_prev_seq_) {
            return;
        }

        const bool is_bgra = (slot.flags & allyfg::FLAG_INPUT_BGRA) != 0;
        const bool skip_static = (slot.flags & allyfg::FLAG_SKIP_STATIC) != 0;

        auto t_total = Clock::now();
        pixels_to_planar_i8(slot.in_pixels, in_w, in_h, is_bgra, xv_1_);

        // Unified soft-binned + 4x4 block scene-cut & frozen-frame check (FLAG_SKIP_STATIC never suppresses cuts!)
        if (xv_primed_ >= 1) {
            constexpr size_t plane = static_cast<size_t>(allyfg::XV_ENC_W) * allyfg::XV_ENC_H;
            CutStaticResult cs = detect_cut_and_static(
                xv_0_.data(), xv_1_.data(), plane, allyfg::XV_ENC_W, allyfg::XV_ENC_H,
                true, skip_static, 20u, xv_static_streak_);
            slot.mean_diff = cs.mean_diff;
            slot.scene_cut = cs.is_cut ? 1u : 0u;
            slot.is_static = cs.is_static ? 1u : 0u;
            if (cs.is_static) {
                slot.pair_a = xv_prev_seq_;
                slot.pair_b = slot.seq;
                slot.npu_ms = 0.0f;
                slot.cpu_glue_ms = static_cast<float>(std::chrono::duration<double, std::milli>(Clock::now() - t_total).count());
                slot.ready = 1u;
                // Rotate ring unconditionally so resume after static never uses stale history or stale pair_a!
                std::swap(xv_m1_, xv_0_);
                std::swap(xv_0_, xv_1_);
                xv_primed_ = 2;
                xv_stream_key_ = sk;
                xv_prev_seq_ = slot.seq;
                return;
            }
        } else {
            slot.mean_diff = 0.0f;
            xv_static_streak_ = 0;
        }

        if (xv_primed_ == 0 || slot.scene_cut) {
            const bool was_cut = (xv_primed_ >= 1 && slot.scene_cut);
            const uint64_t prev_id = xv_prev_seq_;
            std::swap(xv_0_, xv_1_);
            xv_stream_key_ = sk;
            xv_prev_seq_ = slot.seq;
            xv_primed_ = 1;
            if (was_cut) {
                slot.pair_a = prev_id;
                slot.pair_b = slot.seq;
                slot.npu_ms = 0.0f;
                slot.cpu_glue_ms = static_cast<float>(std::chrono::duration<double, std::milli>(Clock::now() - t_total).count());
                slot.ready = 1u;
            }
            return;
        }

        // Zero-copy single fused XDNA-VFI v2 NPU call!
        auto& m1_vec = (xv_primed_ >= 2) ? xv_m1_ : xv_0_;
        int64_t sh[4] = {1, 3, allyfg::XV_ENC_H, allyfg::XV_ENC_W};
        int64_t sho[4] = {1, 16, allyfg::XV_OUT_H, allyfg::XV_OUT_W};
        constexpr size_t OHW = allyfg::XV_OUT_HW;
        const char* in_n[] = {"img_m1", "img_0", "img_1"};
        const char* out_n[] = {"output"};

        std::array<Ort::Value, 3> ins = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, m1_vec.data(), m1_vec.size(), sh, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, xv_0_.data(), xv_0_.size(), sh, 4),
            Ort::Value::CreateTensor<int8_t>(mem_info_, xv_1_.data(), xv_1_.size(), sh, 4),
        };
        std::array<Ort::Value, 1> outs = {
            Ort::Value::CreateTensor<int8_t>(mem_info_, raw_flow_.data(), 16 * OHW, sho, 4),
        };

        auto t_npu = Clock::now();
        sess_xdna_->Run(Ort::RunOptions{nullptr}, in_n, ins.data(), 3, out_n, outs.data(), 1);
        double npu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_npu).count();

        // L1D-safe 4-loop parallel RGBA16F flow/logit/aux packing
        pack_flow_f16_planes(raw_flow_.data(), OHW, OHW, slot.out_pack_f16);

        double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_total).count();
        slot.npu_ms = static_cast<float>(npu_ms);
        slot.cpu_glue_ms = static_cast<float>(std::max(0.0, tot_ms - npu_ms));
        slot.pair_a = xv_prev_seq_;
        slot.pair_b = slot.seq;
        slot.ready = 1u;

        // O(1) 3-frame ring rotation: xv_m1_ <- xv_0_ <- xv_1_
        std::swap(xv_m1_, xv_0_);
        std::swap(xv_0_, xv_1_);
        xv_primed_ = 2;
        xv_stream_key_ = sk;
        xv_prev_seq_ = slot.seq;
    }

    std::string base_dir_;
    std::string model_dir_;
    std::string runtime_dir_;
    std::string ep_lib_path_;
    CpuPool pool_;
    std::unique_ptr<Ort::Env> env_;
    std::vector<Ort::ConstEpDevice> npu_devs_;
    Ort::MemoryInfo mem_info_;

    // XDNA-VFI v2 session, 3-frame INT8 ring & reusable raw flow output
    std::unique_ptr<Ort::Session> sess_xdna_;
    bool xv_loaded_ = false;
    FileSig xv_sig_{};
    bool concurrent_sr_vfi_unsupported_ = false;
    std::vector<int8_t> xv_m1_, xv_0_, xv_1_;
    std::vector<int8_t> raw_flow_;

    // Mutually exclusive SR/Omni sessions sharing ONE ping-pong buffer set (~25 MB RAM saved)
    std::unique_ptr<Ort::Session> sess_sr_;
    bool sr_loaded_ = false;
    FileSig sr_sig_{};
    uint32_t sr_in_w_ = allyfg::SR_GRID_W;
    uint32_t sr_in_h_ = allyfg::SR_GRID_H;

    std::unique_ptr<Ort::Session> sess_omni_;
    bool omni_loaded_ = false;
    FileSig omni_sig_{};

    std::unique_ptr<Ort::Session> sess_omni_2x_;
    bool omni_2x_loaded_ = false;
    FileSig omni2x_sig_{};

    std::unique_ptr<Ort::Session> sess_omni_1440p_;
    bool omni_1440p_loaded_ = false;
    FileSig omni1440_sig_{};

    std::vector<int8_t> sr_curr_, sr_prev_, sr_state_, sr_next_state_, sr_pad_res_;
    bool sr_primed_ = false;
    uint32_t sr_static_streak_ = 0;
    StreamKey sr_stream_key_{};
    uint64_t sr_prev_seq_ = 0;
    bool sr_had_fg_prev_ = false;
    uint64_t sr_prev_fg_gen_ = 0;
    uint64_t sr_prev_fg_seq_ = 0;
    uint64_t sr_owner_ = 0;

    std::array<int8_t, 256> u8_to_i8_lut_{};
    std::array<uint16_t, 256> lut_flow_f16_{};
    std::array<uint16_t, 256> lut_logit_f16_{};
    std::array<uint16_t, 256> lut_acc_f16_{};
    std::array<uint16_t, 256> lut_sig6_f16_{};

    uint32_t active_model_ = allyfg::MODEL_XDNA_VFI;
    uint8_t  xv_primed_ = 0;
    uint32_t xv_static_streak_ = 0;
    StreamKey xv_stream_key_{};
    uint64_t xv_prev_seq_ = 0;
    uint64_t xv_owner_ = 0;
    mutable uint32_t load_busy_depth_ = 0;
    std::function<void(uint32_t)> on_loaded_changed_;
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
// Socket & Filesystem helpers (strict wall-clock deadlines; non-blocking safe)
// =========================================================================
void mkdir_p(const std::string& dir, mode_t mode) {
    if (dir.empty()) return;
    std::string cur;
    size_t pos = 0;
    if (dir[0] == '/') {
        cur = "/";
        pos = 1;
    }
    while (pos <= dir.size()) {
        size_t next = dir.find('/', pos);
        std::string part = (next == std::string::npos) ? dir.substr(pos) : dir.substr(pos, next - pos);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            mkdir(cur.c_str(), mode);
        }
        if (next == std::string::npos) break;
        pos = next + 1;
    }
}

std::string parent_dir_of(const std::string& path) {
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return {};
    return path.substr(0, slash);
}

bool read_exact_deadline(int fd, void* dst, size_t n, int timeout_ms = 300) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, MSG_DONTWAIT);
        if (r > 0) {
            got += static_cast<size_t>(r);
            continue;
        }
        if (r == 0) return false;
        if (errno == EINTR) {
            if (g_stop.load(std::memory_order_relaxed)) return false;
            continue;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;
        auto now = Clock::now();
        if (now >= deadline) return false;
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = poll(&pfd, 1, std::max(1, rem_ms));
        if (pr < 0) {
            if (errno == EINTR && !g_stop.load(std::memory_order_relaxed)) continue;
            return false;
        }
        if (pr == 0) return false;
        if (pfd.revents & (POLLERR | POLLNVAL)) return false;
    }
    return true;
}

bool write_exact_deadline(int fd, const void* src, size_t n, int timeout_ms = 300) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    while (sent < n) {
        ssize_t r = send(fd, p + sent, n - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (r > 0) {
            sent += static_cast<size_t>(r);
            continue;
        }
        if (r == 0) return false;
        if (errno == EINTR) {
            if (g_stop.load(std::memory_order_relaxed)) return false;
            continue;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;
        auto now = Clock::now();
        if (now >= deadline) return false;
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{fd, POLLOUT, 0};
        int pr = poll(&pfd, 1, std::max(1, rem_ms));
        if (pr < 0) {
            if (errno == EINTR && !g_stop.load(std::memory_order_relaxed)) continue;
            return false;
        }
        if (pr == 0) return false;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
    }
    return true;
}

int recv_memfd_deadline(int sock_fd, int timeout_ms = 300) {
    char buf = 0;
    alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 8)] = {};
    struct iovec iov{};
    struct msghdr msg{};
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);

    ssize_t r = -1;
    for (;;) {
        std::memset(cbuf, 0, sizeof(cbuf));
        iov.iov_base = &buf;
        iov.iov_len = 1;
        msg = {};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);

        r = recvmsg(sock_fd, &msg, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
        if (r >= 0) break;
        if (errno == EINTR) {
            if (g_stop.load(std::memory_order_relaxed)) return -1;
            continue;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK) return -1;
        auto now = Clock::now();
        if (now >= deadline) return -1;
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{sock_fd, POLLIN, 0};
        int pr = poll(&pfd, 1, std::max(1, rem_ms));
        if (pr < 0) {
            if (errno == EINTR && !g_stop.load(std::memory_order_relaxed)) continue;
            return -1;
        }
        if (pr == 0) return -1;
        if (pfd.revents & (POLLERR | POLLNVAL)) return -1;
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
                                 "Set LimitMEMLOCK=infinity in /etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf "
                                 "(or '* soft/hard memlock unlimited' in /etc/security/limits.d/90-ally-fg-memlock.conf) and reboot.\n",
                                 static_cast<unsigned long long>(memlock_bytes));
                }
            }
        }
    }

    auto format_npu_error = [&](const std::exception& e) -> std::string {
        if (!memlock_too_low) return e.what();
        char buf[384];
        if (memlock_bytes >= (1024ULL * 1024ULL)) {
            std::snprintf(buf, sizeof(buf),
                          "RLIMIT_MEMLOCK too low (%llu MB, need >=64 MB) - set LimitMEMLOCK=infinity in "
                          "/etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf and reboot. Detail: ",
                          static_cast<unsigned long long>(memlock_bytes / (1024ULL * 1024ULL)));
        } else {
            std::snprintf(buf, sizeof(buf),
                          "RLIMIT_MEMLOCK too low (%llu KB, need >=64 MB) - set LimitMEMLOCK=infinity in "
                          "/etc/systemd/system/user@.service.d/90-ally-fg-memlock.conf and reboot. Detail: ",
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
                throw std::runtime_error("XDNA-VFI v2 ONNX model not installed");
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
                throw std::runtime_error("XDNA-TSR v3 ONNX model not installed");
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
                throw std::runtime_error("XDNA-Omni Quality v3 ONNX model not installed");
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
            sr_slot->seq = fg_slot->seq = 1; engine.process_omni_slot(*sr_slot, fg_slot.get());
            sr_slot->seq = fg_slot->seq = 2; engine.process_omni_slot(*sr_slot, fg_slot.get());
            double sum_npu = 0, sum_cpu = 0;
            for (int k = 0; k < 20; ++k) {
                sr_slot->in_pixels[0] = static_cast<uint8_t>(k);
                sr_slot->seq = fg_slot->seq = 3 + k;
                engine.process_omni_slot(*sr_slot, fg_slot.get());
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
                throw std::runtime_error("XDNA-Omni Performance ONNX model not installed");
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

    mkdir_p(parent_dir_of(sock_path), 0700);
    mkdir_p(parent_dir_of(stats_path), 0700);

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
    int listen_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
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
    std::fprintf(stderr, "[ally-fg-npud] Listening on %s (models: %s, xdna_vfi=%s, xdna_tsr=%s, xdna_omni=%s, xdna_omni2x=%s, xdna_omni1440p=%s)\n",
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
    bool stats_dirty = false;
    Clock::time_point sr_err_until{};
    Clock::time_point fg_err_until{};
    float ema_npu_ms = 0.0f;
    float ema_cpu_ms = 0.0f;
    float ema_sr_npu_ms = 0.0f;
    float ema_sr_cpu_ms = 0.0f;
    uint32_t last_fg_model_id = UINT32_MAX;

    auto flush_stats_now = [&]() {
        tel.npu_loaded = engine.is_loaded();
        write_stats(stats_path, tel);
        last_stats_write = Clock::now();
        stats_dirty = false;
    };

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
    engine.set_loaded_models_callback(sync_loaded_models_mask);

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
        last_fg_model_id = UINT32_MAX;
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

        // Retry lazy XWayland touch device detection if any active client's xwayland-touch* spawned late
        touch_guard.tick_retry();

        // Accept all queued clients (non-blocking listen_fd)
        if (pfds[0].revents & POLLIN) {
            for (;;) {
                int cfd = accept4(listen_fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
                if (cfd < 0) {
                    if (errno == EINTR && !g_stop.load(std::memory_order_relaxed)) continue;
                    break;
                }

                bool ok = false;
                char nak_code = 'E';
                struct ucred cred{};
                socklen_t cred_len = sizeof(cred);
                const bool cred_ok = (getsockopt(cfd, SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) == 0
                                   && cred.uid == geteuid());

                if (!cred_ok) {
                    std::fprintf(stderr, "[ally-fg-npud] Handshake rejected: peer credentials check failed (uid=%u, expected=%u)\n",
                                 cred.uid, static_cast<unsigned>(geteuid()));
                    std::fflush(stderr);
                } else if (clients.size() >= MAX_CLIENTS) {
                    std::fprintf(stderr, "[ally-fg-npud] Handshake rejected: MAX_CLIENTS (%zu) reached (pid=%d)\n",
                                 MAX_CLIENTS, cred.pid);
                    std::fflush(stderr);
                } else {
                    int shm_fd = recv_memfd_deadline(cfd, 300);
                    if (shm_fd < 0) {
                        std::fprintf(stderr, "[ally-fg-npud] Handshake rejected: failed to receive memfd from pid=%d\n", cred.pid);
                        std::fflush(stderr);
                    } else {
                        struct stat st{};
                        int seals = fcntl(shm_fd, F_GET_SEALS);
                        const bool stat_ok = (fstat(shm_fd, &st) == 0) && S_ISREG(st.st_mode);
                        const bool seal_ok = (seals >= 0) && ((seals & F_SEAL_SHRINK) != 0);
                        const bool size_ok = stat_ok && st.st_size >= static_cast<off_t>(sizeof(allyfg::ShmRegion));
                        if (!stat_ok || !seal_ok) {
                            std::fprintf(stderr, "[ally-fg-npud] Handshake rejected: invalid/unsealed memfd from pid=%d (seals=0x%x)\n",
                                         cred.pid, seals);
                            std::fflush(stderr);
                        } else if (!size_ok) {
                            nak_code = 'V';
                            tel.last_error = "IPC ABI size mismatch between Vulkan layer and daemon — restart game/daemon";
                            std::fprintf(stderr, "[ally-fg-npud] Handshake rejected: ShmRegion size mismatch from pid=%d (got %lld, need %zu)\n",
                                         cred.pid, static_cast<long long>(st.st_size), sizeof(allyfg::ShmRegion));
                            std::fflush(stderr);
                            flush_stats_now();
                        } else {
                            void* ptr = mmap(nullptr, sizeof(allyfg::ShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
                            if (ptr == MAP_FAILED) {
                                std::fprintf(stderr, "[ally-fg-npud] Handshake rejected: mmap failed for pid=%d (errno=%d)\n",
                                             cred.pid, errno);
                                std::fflush(stderr);
                            } else {
                                auto* reg = static_cast<allyfg::ShmRegion*>(ptr);
                                if (reg->magic != allyfg::IPC_MAGIC || reg->version != allyfg::IPC_VERSION) {
                                    nak_code = 'V';
                                    char vmsg[192];
                                    std::snprintf(vmsg, sizeof(vmsg),
                                                  "IPC version mismatch (layer v%u vs daemon v%u) — restart game/daemon",
                                                  reg->version, allyfg::IPC_VERSION);
                                    tel.last_error = vmsg;
                                    std::fprintf(stderr, "[ally-fg-npud] Handshake rejected: %s (pid=%d magic=0x%08x)\n",
                                                 vmsg, cred.pid, reg->magic);
                                    std::fflush(stderr);
                                    flush_stats_now();
                                } else {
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
                                    if (write_exact_deadline(cfd, &ack, 1, 300)) {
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
                                        stats_dirty = true;
                                        ok = true;
                                    } else {
                                        std::fprintf(stderr, "[ally-fg-npud] Handshake rejected: failed writing ACK to pid=%d\n", cred.pid);
                                        std::fflush(stderr);
                                    }
                                }
                                if (!ok) {
                                    munmap(ptr, sizeof(allyfg::ShmRegion));
                                }
                            }
                        }
                        if (shm_fd >= 0) close(shm_fd);
                    }
                }
                if (!ok && cfd >= 0) {
                    (void)write_exact_deadline(cfd, &nak_code, 1, 100);
                    close(cfd);
                }
            }
        }

        // Handle client requests (check POLLIN BEFORE POLLHUP so final request before close() is never dropped!)
        for (size_t i = 0; i < clients.size(); ) {
            if (i + 1 >= pfds.size()) break;
            short rev = pfds[i + 1].revents;
            if (rev == 0) { ++i; continue; }
            auto& c = clients[i];
            bool drop = false;
            if (rev & POLLIN) {
                allyfg::IpcReq req{};
                if (!read_exact_deadline(c->fd, &req, sizeof(req), 300)) {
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
                        engine.reset_fg_pairing_if_owner(c->conn_id);
                        if (c->conn_id == fg_conn_id && req.active == 0) {
                            tel.fg_active = false;
                            fg_conn_id = 0;
                        }
                        if (active_conn_id == 0 || c->conn_id == active_conn_id) {
                            tel.fg_active = req.active != 0;
                            if (tel.fg_active) fg_conn_id = c->conn_id;
                            else if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                            if (!tel.fg_active && !tel.sr_active) {
                                tel.state = "idle";
                            }
                            update_tel = true;
                        }
                    } else if (req.op == allyfg::OP_SR_RESET) {
                        engine.reset_sr_ring_if_owner(c->conn_id);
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
                        } else {
                            auto& sr_slot = c->shm->sr_slots[req.slot];
                            const bool is_1440p = (sr_slot.flags & allyfg::FLAG_SR_TARGET_1440P) != 0;
                            const bool is_2x = !is_1440p && (sr_slot.in_w == allyfg::SR2X_IN_W && sr_slot.in_h == allyfg::SR2X_IN_H);
                            const bool use_omni_sr = !is_1440p && !is_2x && engine.has_omni_model();
                            if (!is_1440p && !is_2x && !use_omni_sr
                                && engine.concurrent_sr_vfi_unsupported() && (req.mult > 1u || tel.fg_active)) {
                                sr_slot.status = 1;
                                sr_slot.ready = 0;
                                sr_slot.resp_seq = sr_slot.seq;
                                resp.status = 1;
                                if (active_conn_id == 0 || c->conn_id == active_conn_id) {
                                    tel.sr_active = false;
                                }
                            } else if (Clock::now() < sr_err_until) {
                                sr_slot.status = 2;
                                sr_slot.ready = 0;
                                sr_slot.resp_seq = sr_slot.seq;
                                resp.status = 2;
                                if (active_conn_id == 0 || c->conn_id == active_conn_id) {
                                    tel.sr_active = false;
                                }
                            } else {
                                active_conn_id = c->conn_id;
                                update_tel = true;
                                try {
                                    if (is_1440p) {
                                        engine.process_omni_1440p_slot(sr_slot, nullptr, c->conn_id);
                                    } else if (is_2x) {
                                        engine.process_omni_2x_slot(sr_slot, nullptr, c->conn_id);
                                    } else if (use_omni_sr) {
                                        engine.process_omni_slot(sr_slot, nullptr, c->conn_id);
                                    } else {
                                        engine.process_sr_slot(sr_slot, c->conn_id);
                                    }
                                    sync_loaded_models();
                                    tel.npu_loaded = engine.is_loaded();
                                    tel.has_sr_model = engine.has_sr_model() || engine.has_omni_model() || engine.has_omni_2x_model() || engine.has_omni_1440p_model();
                                    tel.model = is_1440p ? "xdna_omni_1440p"
                                              : (is_2x ? "xdna_omni_2x" : (use_omni_sr ? "xdna_omni" : "xdna_tsr"));
                                    tel.fg_active = false;
                                    if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                    tel.sr_active = sr_slot.ready != 0;
                                    if (sr_slot.status != 0) {
                                        resp.status = sr_slot.status;
                                    } else if (sr_slot.ready) {
                                        last_npu_work = Clock::now();
                                        tel.state = "active";
                                        tel.last_error.clear();
                                        if (sr_slot.npu_ms > 0.0f) {
                                            ema_sr_npu_ms = (ema_sr_npu_ms == 0.0f) ? sr_slot.npu_ms : (ema_sr_npu_ms * 0.85f + sr_slot.npu_ms * 0.15f);
                                            ema_sr_cpu_ms = (ema_sr_cpu_ms == 0.0f) ? sr_slot.cpu_glue_ms : (ema_sr_cpu_ms * 0.85f + sr_slot.cpu_glue_ms * 0.15f);
                                        }
                                    }
                                } catch (const std::exception& e) {
                                    if (is_1440p) engine.unload_omni_1440p();
                                    else if (is_2x) engine.unload_omni_2x();
                                    else if (use_omni_sr) engine.unload_omni();
                                    else engine.unload_sr();
                                    sync_loaded_models();
                                    sr_err_until = Clock::now() + std::chrono::seconds(3);
                                    resp.status = 2;
                                    sr_slot.status = 2;
                                    sr_slot.ready = 0;
                                    sr_slot.resp_seq = sr_slot.seq;
                                    tel.npu_loaded = engine.is_loaded();
                                    tel.fg_active = false;
                                    if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                    tel.sr_active = false;
                                    tel.state = "error";
                                    tel.last_error = format_npu_error(e);
                                    flush_stats_now();
                                    std::fprintf(stderr, "[ally-fg-npud] NPU SR error (unloaded SR session; falling back to spatial): %s\n", tel.last_error.c_str());
                                    std::fflush(stderr);
                                }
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
                            sr_slot.status = 2; sr_slot.ready = 0; sr_slot.resp_seq = sr_slot.seq;
                            fg_slot.status = 2; fg_slot.ready = 0; fg_slot.resp_seq = fg_slot.seq;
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
                                try {
                                    if (use_omni_1440p) {
                                        engine.process_omni_1440p_slot(sr_slot, &fg_slot, c->conn_id);
                                    } else if (use_omni_2x) {
                                        engine.process_omni_2x_slot(sr_slot, &fg_slot, c->conn_id);
                                    } else {
                                        engine.process_omni_slot(sr_slot, &fg_slot, c->conn_id);
                                    }
                                    sync_loaded_models();
                                    if (sr_slot.status != 0 || fg_slot.status != 0) {
                                        resp.status = sr_slot.status ? sr_slot.status : fg_slot.status;
                                    } else {
                                        last_npu_work = Clock::now();
                                    }
                                    const uint32_t cur_fg_m = engine.active_model_id();
                                    if (last_fg_model_id != UINT32_MAX && cur_fg_m != last_fg_model_id) {
                                        ema_npu_ms = 0.0f;
                                        ema_cpu_ms = 0.0f;
                                    }
                                    last_fg_model_id = cur_fg_m;
                                    tel.npu_loaded = engine.is_loaded();
                                    tel.has_sr_model = engine.has_sr_model() || engine.has_omni_model() || engine.has_omni_2x_model() || engine.has_omni_1440p_model();
                                    tel.model = use_omni_1440p ? "xdna_omni_1440p" : (use_omni_2x ? "xdna_omni_2x" : "xdna_omni");
                                    tel.sr_active = sr_slot.ready != 0;
                                    tel.fg_active = (fg_slot.status == 0);
                                    if (tel.fg_active) fg_conn_id = c->conn_id;
                                    else if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                    if (resp.status == 0) {
                                        tel.state = "active";
                                        tel.last_error.clear();
                                    }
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
                                    fg_slot.status = 2; fg_slot.ready = 0; fg_slot.resp_seq = fg_slot.seq;
                                    sr_slot.status = 2; sr_slot.ready = 0; sr_slot.resp_seq = sr_slot.seq;
                                    tel.npu_loaded = false;
                                    tel.fg_active = false;
                                    if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                    tel.sr_active = false;
                                    tel.state = "error";
                                    tel.last_error = format_npu_error(e);
                                    flush_stats_now();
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
                                        sr_slot.status = 2; sr_slot.ready = 0; sr_slot.resp_seq = sr_slot.seq;
                                        tel.sr_active = false;
                                        std::string msg = format_npu_error(e);
                                        std::fprintf(stderr, "[ally-fg-npud] NPU SR error in SR+FG (unloaded SR; falling back to spatial): %s\n", msg.c_str());
                                        std::fflush(stderr);
                                    }
                                } else {
                                    sr_slot.status = 1; sr_slot.ready = 0; sr_slot.resp_seq = sr_slot.seq;
                                    tel.sr_active = false;
                                }
                                try {
                                    engine.process_slot(fg_slot, c->conn_id);
                                    sync_loaded_models();
                                    if (fg_slot.status != 0) {
                                        resp.status = fg_slot.status;
                                    } else {
                                        last_npu_work = Clock::now();
                                    }
                                    const uint32_t cur_fg_m = engine.active_model_id();
                                    if (last_fg_model_id != UINT32_MAX && cur_fg_m != last_fg_model_id) {
                                        ema_npu_ms = 0.0f;
                                        ema_cpu_ms = 0.0f;
                                    }
                                    last_fg_model_id = cur_fg_m;
                                    tel.npu_loaded = engine.is_loaded();
                                    tel.model = "xdna_vfi";
                                    tel.fg_active = (fg_slot.status == 0);
                                    if (tel.fg_active) fg_conn_id = c->conn_id;
                                    else if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                    if (resp.status == 0) {
                                        tel.state = "active";
                                        tel.last_error.clear();
                                    }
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
                                    fg_slot.status = 2; fg_slot.ready = 0; fg_slot.resp_seq = fg_slot.seq;
                                    sr_slot.status = 2; sr_slot.ready = 0; sr_slot.resp_seq = sr_slot.seq;
                                    tel.npu_loaded = false;
                                    tel.fg_active = false;
                                    if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                    tel.sr_active = false;
                                    tel.state = "error";
                                    tel.last_error = format_npu_error(e);
                                    flush_stats_now();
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
                            auto& slot = c->shm->slots[req.slot];
                            slot.status = 2;
                            slot.ready = 0;
                            slot.resp_seq = slot.seq;
                            resp.status = 2;
                        } else {
                            active_conn_id = c->conn_id;
                            update_tel = true;
                            tel.sr_active = false;
                            try {
                                auto& slot = c->shm->slots[req.slot];
                                engine.process_slot(slot, c->conn_id);
                                sync_loaded_models();
                                if (slot.status == 0) {
                                    last_npu_work = Clock::now();
                                } else {
                                    resp.status = slot.status;
                                }
                                const uint32_t cur_fg_m = engine.active_model_id();
                                if (last_fg_model_id != UINT32_MAX && cur_fg_m != last_fg_model_id) {
                                    ema_npu_ms = 0.0f;
                                    ema_cpu_ms = 0.0f;
                                }
                                last_fg_model_id = cur_fg_m;
                                tel.npu_loaded = engine.is_loaded();
                                tel.model = "xdna_vfi";
                                if (resp.status == 0) {
                                    tel.state = "active";
                                    tel.last_error.clear();
                                }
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
                                auto& slot = c->shm->slots[req.slot];
                                slot.status = 2;
                                slot.ready = 0;
                                slot.resp_seq = slot.seq;
                                tel.npu_loaded = false;
                                tel.fg_active = false;
                                if (fg_conn_id == c->conn_id) fg_conn_id = 0;
                                tel.state = "error";
                                tel.last_error = format_npu_error(e);
                                flush_stats_now();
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
                        stats_dirty = true;
                    }
                    if (!write_exact_deadline(c->fd, &resp, sizeof(resp), 300)) {
                        drop = true;
                    }
                }
            }
            if (!drop && (rev & (POLLERR | POLLHUP | POLLNVAL))) {
                drop = true;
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
                if (clients.empty()) {
                    touch_guard.restore_all();
                    engine.reset_ring();
                    reset_telemetry_idle();
                    flush_stats_now();
                } else if (dropped_id == active_conn_id) {
                    reset_telemetry_idle();
                    flush_stats_now();
                } else if (dropped_id == fg_conn_id) {
                    tel.fg_active = false;
                    fg_conn_id = 0;
                    flush_stats_now();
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
            reset_telemetry_idle();
            flush_stats_now();
        }

        // Flush telemetry every 500ms ONLY while dirty or active (zero SSD writes when idle!)
        if ((stats_dirty || !clients.empty() || tel.state == "active") &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_stats_write).count() >= 500) {
            flush_stats_now();
        }
    }

    touch_guard.restore_all();
    close(listen_fd);
    unlink(sock_path.c_str());
    unlink(stats_path.c_str());
    close(lock_fd);
    return 0;
}
