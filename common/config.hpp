#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace allyfg {

enum class PresentModeCfg : uint32_t {
    Fifo = 0, // Paced VSync (like lsfg-vk)
    Game = 1, // Keep game's requested present mode
};

enum class ModelCfg : uint32_t {
    XdnaVfi = 0, // Custom single-pass XDNA-VFI v2 / XDNA-Omni (native 16:9, quadratic 3x/4x)
};

enum class UpscaleTargetCfg : uint32_t {
    Auto  = 0, // 1080p handheld (aspect-preserving)
    P1080 = 1, // Force 1080p target height
    P1440 = 2, // Force 1440p target height (docked)
};

struct Config {
    bool             enabled           = false; // Frame Generation global default (false = opt-in per game from Decky)
    uint32_t         multiplier        = 2;     // 2, 3, or 4
    bool             async_npu         = true;  // 1-frame pipelined NPU overlap (max base FPS)
    bool             hud_lock          = true;  // 1:1 thin static HUD/crosshair lock & ghost killer
    PresentModeCfg   present_mode      = PresentModeCfg::Fifo;
    ModelCfg         model             = ModelCfg::XdnaVfi;
    bool             edge_bilateral    = true;  // 4-tap joint bilateral edge-aware flow upsampling
    bool             upscale_enabled   = false; // Virtual-swapchain upscaling (independent of FrameGen!)
    bool             upscale_npu       = true;  // Use XDNA-TSR-1.5x NPU neural upscaling when available (720p->1080p)
    UpscaleTargetCfg upscale_target    = UpscaleTargetCfg::Auto;
    float            upscale_sharpness = 0.35f; // 0.0 .. 1.0 RCAS sharpening
    bool             split_screen      = false; // Left = Processed, Right = Raw/Bilinear
    bool             debug_log         = false;
};

inline std::string config_file_path() {
    if (const char* env = std::getenv("ALLY_FG_CONFIG"); env && env[0] != '\0') {
        return std::string(env);
    }
    // Prefer $HOME/.config/ally-fg/config.ini (where Decky plugin/main.py always writes),
    // falling back to $XDG_CONFIG_HOME only if $HOME's config does not exist (e.g. Flatpak/Heroic).
    std::string home_cfg;
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        home_cfg = std::string(home) + "/.config/ally-fg/config.ini";
        struct stat st{};
        if (stat(home_cfg.c_str(), &st) == 0) {
            return home_cfg;
        }
    }
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0] != '\0') {
        std::string xdg_cfg = std::string(xdg) + "/ally-fg/config.ini";
        struct stat st{};
        if (home_cfg.empty() || stat(xdg_cfg.c_str(), &st) == 0) {
            return xdg_cfg;
        }
    }
    if (!home_cfg.empty()) {
        return home_cfg;
    }
    return "/tmp/ally-fg-config.ini";
}

inline std::string trim_str(std::string s) {
    auto not_sp = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_sp));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_sp).base(), s.end());
    return s;
}

inline std::string lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool parse_bool(const std::string& v, bool fallback) {
    std::string l = lower_str(v);
    if (l == "1" || l == "true" || l == "yes" || l == "on") return true;
    if (l == "0" || l == "false" || l == "no" || l == "off") return false;
    return fallback;
}

inline bool parse_float_ascii(const std::string& v, float& out) {
    // Locale-independent ASCII float parser (immune to LC_NUMERIC comma locales like de_DE/pl_PL/fr_FR)
    const char* p = v.c_str();
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p == '\0') return false;
    bool neg = false;
    if (*p == '-') { neg = true; ++p; }
    else if (*p == '+') { ++p; }
    bool any_digit = false;
    double val = 0.0;
    while (*p >= '0' && *p <= '9') {
        any_digit = true;
        val = val * 10.0 + static_cast<double>(*p - '0');
        ++p;
    }
    if (*p == '.') {
        ++p;
        double scale = 0.1;
        while (*p >= '0' && *p <= '9') {
            any_digit = true;
            val += static_cast<double>(*p - '0') * scale;
            scale *= 0.1;
            ++p;
        }
    }
    if (!any_digit) return false;
    if (*p == 'e' || *p == 'E') {
        ++p;
        bool eneg = false;
        if (*p == '-') { eneg = true; ++p; }
        else if (*p == '+') { ++p; }
        bool any_exp = false;
        int exp_v = 0;
        while (*p >= '0' && *p <= '9') {
            any_exp = true;
            if (exp_v < 1000) exp_v = exp_v * 10 + (*p - '0');
            ++p;
        }
        if (!any_exp) return false;
        val *= std::pow(10.0, eneg ? -exp_v : exp_v);
    }
    while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p != '\0') return false;
    if (neg) val = -val;
    float f = static_cast<float>(val);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

inline void apply_kv(Config& cfg, const std::string& k, const std::string& v) {
    if (k == "enabled" || k == "default_enabled") {
        cfg.enabled = parse_bool(v, cfg.enabled);
    } else if (k == "multiplier" || k == "mult") {
        int m = std::atoi(v.c_str());
        if (m < 2) m = 2;
        if (m > 4) m = 4;
        cfg.multiplier = static_cast<uint32_t>(m);
    } else if (k == "async_npu" || k == "async") {
        cfg.async_npu = parse_bool(v, cfg.async_npu);
    } else if (k == "hud_lock") {
        cfg.hud_lock = parse_bool(v, cfg.hud_lock);
    } else if (k == "present_mode") {
        std::string l = lower_str(v);
        cfg.present_mode = (l == "game" || l == "default" || l == "passthrough")
                               ? PresentModeCfg::Game
                               : PresentModeCfg::Fifo;
    } else if (k == "model") {
        (void)v;
        cfg.model = ModelCfg::XdnaVfi;
    } else if (k == "edge_bilateral" || k == "bilateral") {
        cfg.edge_bilateral = parse_bool(v, cfg.edge_bilateral);
    } else if (k == "upscale_enabled" || k == "upscale" || k == "sr_enabled") {
        cfg.upscale_enabled = parse_bool(v, cfg.upscale_enabled);
    } else if (k == "upscale_npu" || k == "sr_npu") {
        cfg.upscale_npu = parse_bool(v, cfg.upscale_npu);
    } else if (k == "upscale_target" || k == "sr_target") {
        std::string l = lower_str(v);
        if (l == "1440" || l == "1440p" || l == "qhd") {
            cfg.upscale_target = UpscaleTargetCfg::P1440;
        } else if (l == "1080" || l == "1080p" || l == "fhd") {
            cfg.upscale_target = UpscaleTargetCfg::P1080;
        } else {
            cfg.upscale_target = UpscaleTargetCfg::Auto;
        }
    } else if (k == "upscale_sharpness" || k == "sr_sharpness") {
        float s = 0.0f;
        if (parse_float_ascii(v, s)) {
            if (s > 1.0f) s *= 0.01f; // accept either 0..1 or 0..100
            cfg.upscale_sharpness = std::clamp(s, 0.0f, 1.0f);
        }
    } else if (k == "split_screen" || k == "split") {
        // Retired from QAM UI; ignore legacy config.ini entries so upgraded users never get stuck
        // with a split bar (dev env var ALLY_FG_SPLIT=1 still works below).
        cfg.split_screen = false;
    } else if (k == "debug_log" || k == "debug") {
        cfg.debug_log = parse_bool(v, cfg.debug_log);
    }
}

// Match [global] first, then any matching [app:<id>] section (by SteamAppId, SteamGameId, shortcut id, or exe name).
inline Config load_config(const std::vector<std::string>& match_keys) {
    Config cfg;
    std::vector<std::string> keys_lower;
    keys_lower.reserve(match_keys.size());
    for (const auto& k : match_keys) {
        if (!k.empty()) keys_lower.push_back(lower_str(k));
    }

    // Two-pass parse: [global] first, then specific [app:*] overrides so section ordering never matters
    std::vector<std::pair<std::string, std::pair<std::string, std::string>>> entries;
    std::ifstream f(config_file_path());
    if (f.is_open()) {
        std::string line;
        std::string section = "global";
        while (std::getline(f, line)) {
            auto hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            auto semi = line.find(';');
            if (semi != std::string::npos) line.resize(semi);
            line = trim_str(line);
            if (line.empty()) continue;
            if (line.front() == '[' && line.back() == ']') {
                section = lower_str(trim_str(line.substr(1, line.size() - 2)));
                continue;
            }
            auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string k = lower_str(trim_str(line.substr(0, eq)));
            std::string v = trim_str(line.substr(eq + 1));
            entries.push_back({section, {k, v}});
        }
    }

    for (const auto& e : entries) {
        if (e.first == "global") {
            apply_kv(cfg, e.second.first, e.second.second);
        }
    }
    // Apply app-specific sections in explicit least-specific -> most-specific order
    // (match_keys is ordered [SteamAppId, SteamGameId, shortcut_id, exe_name], so applying
    // in reverse guarantees SteamAppId ALWAYS overrides generic exe_name regardless of INI order).
    for (size_t ki = keys_lower.size(); ki-- > 0; ) {
        const std::string& mk = keys_lower[ki];
        const std::string app_mk = "app:" + mk;
        for (const auto& e : entries) {
            if (e.first == mk || e.first == app_mk) {
                apply_kv(cfg, e.second.first, e.second.second);
            }
        }
    }

    // Explicit ALLY_FG=1 forces enabled=true; ALLY_SR=1 forces upscale_enabled=true
    if (const char* e = std::getenv("ALLY_FG"); e && std::string(e) == "1") {
        cfg.enabled = true;
    }
    if (const char* e = std::getenv("ALLY_SR"); e && std::string(e) == "1") {
        cfg.upscale_enabled = true;
    }
    if (const char* e = std::getenv("ALLY_FG_ENABLED"))      apply_kv(cfg, "enabled", e);
    if (const char* e = std::getenv("ALLY_FG_MULT"))         apply_kv(cfg, "multiplier", e);
    if (const char* e = std::getenv("ALLY_FG_ASYNC"))        apply_kv(cfg, "async_npu", e);
    if (const char* e = std::getenv("ALLY_FG_HUD_LOCK"))     apply_kv(cfg, "hud_lock", e);
    if (const char* e = std::getenv("ALLY_FG_PRESENT_MODE")) apply_kv(cfg, "present_mode", e);
    if (const char* e = std::getenv("ALLY_FG_MODEL"))        apply_kv(cfg, "model", e);
    if (const char* e = std::getenv("ALLY_FG_BILATERAL"))    apply_kv(cfg, "edge_bilateral", e);
    if (const char* e = std::getenv("ALLY_SR_ENABLED"))      apply_kv(cfg, "upscale_enabled", e);
    if (const char* e = std::getenv("ALLY_SR_NPU"))          apply_kv(cfg, "upscale_npu", e);
    if (const char* e = std::getenv("ALLY_SR_TARGET"))       apply_kv(cfg, "upscale_target", e);
    if (const char* e = std::getenv("ALLY_SR_SHARPNESS"))    apply_kv(cfg, "upscale_sharpness", e);
    if (const char* e = std::getenv("ALLY_FG_SPLIT"))        cfg.split_screen = parse_bool(e, false);
    if (const char* e = std::getenv("ALLY_FG_DEBUG"))        apply_kv(cfg, "debug_log", e);
    return cfg;
}

inline bool has_explicit_app_profile(const std::vector<std::string>& match_keys) {
    std::vector<std::string> keys_lower;
    for (const auto& k : match_keys) {
        if (!k.empty()) keys_lower.push_back(lower_str(k));
    }
    if (keys_lower.empty()) return false;
    std::ifstream f(config_file_path());
    if (!f.is_open()) return false;
    std::string line;
    while (std::getline(f, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        auto semi = line.find(';');
        if (semi != std::string::npos) line.resize(semi);
        line = trim_str(line);
        if (line.size() >= 3 && line.front() == '[' && line.back() == ']') {
            std::string sec = lower_str(trim_str(line.substr(1, line.size() - 2)));
            for (const auto& mk : keys_lower) {
                if (sec == mk || sec == ("app:" + mk)) return true;
            }
        }
    }
    return false;
}

class ConfigWatcher {
public:
    explicit ConfigWatcher(std::vector<std::string> match_keys = {})
        : match_keys_(std::move(match_keys)), path_(config_file_path()) {
        reload_now();
    }

    bool poll_reload_throttled(int interval_ms = 150) {
        auto now = std::chrono::steady_clock::now();
        if (has_polled_ && interval_ms > 0
            && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_poll_).count() < interval_ms) {
            return false;
        }
        has_polled_ = true;
        last_poll_ = now;
        return poll_reload();
    }

    bool poll_reload() {
        has_polled_ = true;
        last_poll_ = std::chrono::steady_clock::now();
        std::string cur_path = config_file_path();
        bool path_changed = (cur_path != path_);
        if (path_changed) {
            path_ = std::move(cur_path);
            has_file_ = false;
        }
        struct stat st{};
        if (stat(path_.c_str(), &st) != 0) {
            if (has_file_ || path_changed) {
                has_file_ = false;
                cfg_ = load_config(match_keys_);
                return true;
            }
            return false;
        }
        if (path_changed || !has_file_ || st.st_ino != ino_ || st.st_size != size_
            || st.st_mtim.tv_sec != mtime_sec_ || st.st_mtim.tv_nsec != mtime_nsec_) {
            has_file_ = true;
            ino_ = st.st_ino;
            size_ = st.st_size;
            mtime_sec_ = st.st_mtim.tv_sec;
            mtime_nsec_ = st.st_mtim.tv_nsec;
            cfg_ = load_config(match_keys_);
            return true;
        }
        return false;
    }

    void reload_now() {
        has_polled_ = true;
        last_poll_ = std::chrono::steady_clock::now();
        path_ = config_file_path();
        struct stat st{};
        if (stat(path_.c_str(), &st) == 0) {
            has_file_ = true;
            ino_ = st.st_ino;
            size_ = st.st_size;
            mtime_sec_ = st.st_mtim.tv_sec;
            mtime_nsec_ = st.st_mtim.tv_nsec;
        } else {
            has_file_ = false;
        }
        cfg_ = load_config(match_keys_);
    }

    const Config& get() const { return cfg_; }

private:
    std::vector<std::string> match_keys_;
    std::string path_;
    Config      cfg_;
    bool        has_file_   = false;
    ino_t       ino_        = 0;
    off_t       size_       = 0;
    time_t      mtime_sec_  = 0;
    long        mtime_nsec_ = 0;
    bool        has_polled_ = false;
    std::chrono::steady_clock::time_point last_poll_{};
};

} // namespace allyfg
