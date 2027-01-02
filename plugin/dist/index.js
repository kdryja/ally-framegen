// XDNA Omni — hand-written Decky frontend (no Node build step).
// Zero launch options required: auto-hooks Steam games and reloads per-game settings live.
const manifest = { name: "XDNA Omni" };
const API_VERSION = 2;
const internalAPIConnection = window.__DECKY_SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED_deckyLoaderAPIInit;
if (!internalAPIConnection) {
    throw new Error("[XDNA Omni] Decky loader API not initialised");
}
let api;
try {
    api = internalAPIConnection.connect(API_VERSION, manifest.name);
} catch {
    api = internalAPIConnection.connect(1, manifest.name);
}
const callable = api.callable;
const useQAMVisible = api.useQuickAccessVisible || (() => true);
const definePlugin = (fn) => (...args) => fn(...args);

const React = window.SP_REACT;
const DFL = window.DFL;
const h = React.createElement;

const getState = callable("get_state");
const setConfig = callable("set_config");
const clearGameOverride = callable("clear_game_override");
const daemonControl = callable("daemon_control");
const installRuntime = callable("install_runtime");
const runBench = callable("run_bench");

const openSections = {};
let lastState = null;

const row = (key, el) => h(DFL.PanelSectionRow, { key }, el);

const MULT_NOTCHES = [
    { notchIndex: 0, label: "2×", value: 2 },
    { notchIndex: 1, label: "3×", value: 3 },
    { notchIndex: 2, label: "4×", value: 4 },
];

function currentGame() {
    const app = DFL.Router && DFL.Router.MainRunningApp;
    if (app && app.appid) {
        return { id: String(app.appid), name: app.display_name || `App ${app.appid}` };
    }
    return { id: null, name: "" };
}

// Debounced draft slider: keeps focus intact, never snaps back, and flushes pending edits on unmount.
function useDraftSlider(send, gen, setSt, setErr, resetKey, targetIdRef, refresh) {
    const [draft, setDraft] = React.useState(null);
    const timer = React.useRef(null);
    const moves = React.useRef(0);
    const pending = React.useRef(null);
    const mounted = React.useRef(true);
    React.useEffect(() => {
        if (timer.current) {
            clearTimeout(timer.current);
            timer.current = null;
        }
        pending.current = null;
        moves.current++;
        setDraft(null);
    }, [resetKey]);
    React.useEffect(() => () => {
        mounted.current = false;
        moves.current++;
        if (timer.current) {
            clearTimeout(timer.current);
            timer.current = null;
        }
        if (pending.current) {
            const p = pending.current;
            pending.current = null;
            Promise.resolve(p.send(p.value)).catch(() => {});
        }
    }, []);
    const onChange = (value) => {
        const move = ++moves.current;
        const sendNow = send;
        gen.current++;
        setDraft(value);
        pending.current = { send: sendNow, value };
        if (timer.current) clearTimeout(timer.current);
        timer.current = setTimeout(async () => {
            timer.current = null;
            pending.current = null;
            const started = ++gen.current;
            let next = null;
            let error = null;
            try {
                next = await sendNow(value);
            } catch (e) {
                error = String(e);
            }
            if (!mounted.current || move !== moves.current) return;
            if (gen.current === started) {
                if (next && targetIdRef && (next.game_id ?? null) !== (targetIdRef.current ?? null)) {
                    setDraft(null);
                    if (refresh) refresh();
                    return;
                }
                gen.current++;
                if (next) {
                    lastState = next;
                    setSt(next);
                }
                setErr(error);
            }
            setDraft(null);
        }, 150);
    };
    return [draft, onChange];
}

function Fold({ id, title, summary, children }) {
    const [open, setOpen] = React.useState(!!openSections[id]);
    return h(DFL.PanelSection, null,
        row("fold", h(DFL.ButtonItem, {
            layout: "below",
            description: open ? null : summary,
            onClick: () => { openSections[id] = !open; setOpen(!open); },
        }, `${title} ${open ? "▴" : "▾"}`)),
        open ? children : null);
}

function statusSummary(st, game, isBenching) {
    if (!st) return "…";
    const rt = st.runtime || {};
    if (rt.installing) return rt.install_step || "Installing…";
    if (isBenching || st.benching) return "Benchmarking NPU…";
    const ls = st.layer_stats || {};
    const cfg = st.config || {};
    const d = st.daemon || {};
    const s = st.stats || {};
    if (s.state === "error" && s.error) {
        return /memlock/i.test(s.error) ? "Low memlock limit" : "NPU error (see below)";
    }
    const srTag = ls.sr_active && ls.lr_h && ls.hr_h ? `${ls.lr_h}p→${ls.hr_h}p` : null;
    const srWaitingRes = !!cfg.upscale_enabled && !ls.sr_active && !!ls.lr_w && !!ls.lr_h;
    const has2x = !!rt.has_omni_2x_model;
    const is1440Target = cfg.upscale_target === "1440p";
    const targetH = is1440Target ? 1440 : 1080;
    const gameTooHighForSr = srWaitingRes && ls.lr_h >= targetH;
    const resHint = is1440Target ? "720p/900p" : (has2x ? "720p/576p" : "720p");

    if (s.state === "active" && s.app && s.fg_active) {
        const rf = Math.round(s.real_fps || 0);
        const of = Math.round(s.out_fps || 0);
        const fgMs = s.npu_ms ? `${Number(s.npu_ms).toFixed(1)}ms` : "";
        if (srTag) {
            // Explicit layer_stats.sr_backend ALWAYS takes precedence over daemon stats.model
            const b = ls.sr_backend;
            let tag = "";
            if (b === "catmull_rcas") tag = "Spatial";
            else if (b === "xdna_omni_1440p" || (!b && s.model === "xdna_omni_1440p")) tag = "Omni 1440p";
            else if (b === "xdna_omni_2x" || (!b && s.model === "xdna_omni_2x")) tag = "Omni Perf";
            else if (b === "xdna_omni" || (!b && s.model === "xdna_omni")) tag = "Omni";
            else if (b === "xdna_tsr_15x") tag = "TSR";
            const tail = [fgMs, tag].filter(Boolean).join(" ");
            return [srTag, `${rf}→${of} FPS`, tail].filter(Boolean).join(" · ");
        }
        if (srWaitingRes) {
            return gameTooHighForSr
                ? `${rf}→${of} FPS (SR waiting: set ${resHint})`
                : `${rf}→${of} FPS (SR pending)`;
        }
        return `${rf} → ${of} FPS · ${fgMs || "idle"}`;
    }
    if (srTag) {
        const fps = Math.round(ls.out_fps || ls.real_fps || 0);
        const usingOmni1440 = ls.sr_backend === "xdna_omni_1440p";
        const usingOmniPerf = ls.sr_backend === "xdna_omni_2x";
        const usingOmni = ls.sr_backend === "xdna_omni";
        const usingTsr = ls.sr_backend === "xdna_tsr_15x";
        const srMs = ls.sr_npu_ms ? `${Number(ls.sr_npu_ms).toFixed(1)}ms` : "";
        let srMode;
        if (usingOmni1440) srMode = srMs ? ` · ${srMs} Omni 1440p` : " · Omni 1440p";
        else if (usingOmniPerf) srMode = srMs ? ` · ${srMs} Omni Perf` : " · Omni Perf";
        else if (usingOmni) srMode = srMs ? ` · ${srMs} Omni` : " · Omni";
        else if (usingTsr) srMode = srMs ? ` · ${srMs} TSR` : " · NPU TSR";
        else srMode = !d.running ? " · Spatial (daemon off)" : " · Spatial";
        return fps > 0 ? `${srTag} · ${fps} FPS${srMode}` : `${srTag}${srMode}`;
    }
    // Report hardware / runtime / daemon blockers BEFORE waiting-for-resolution hints
    if (rt.npu_status === "permission") return "NPU permission denied";
    if (!rt.has_npu_dev) {
        if (rt.npu_status === "blacklisted") return "amdxdna driver blacklisted";
        if (rt.npu_status === "kernel_missing") return "Kernel missing amdxdna (need ≥6.14)";
        if (rt.npu_status === "iommu_disabled") return "IOMMU disabled (amd_iommu=off)";
        if (rt.npu_status === "firmware_missing") return "Missing amdnpu firmware";
        if (rt.npu_status === "driver_missing") return "amdxdna driver not loaded";
        if (rt.npu_status === "unsupported_xdna1") return "XDNA 1 NPU (needs XDNA 2)";
        return "No AMD XDNA 2 NPU";
    }
    if (!rt.ready) return "NPU runtime not installed";
    if (!d.running) return "Daemon stopped";
    if (srWaitingRes) {
        return gameTooHighForSr
            ? `Waiting: game is ${ls.lr_w}×${ls.lr_h} (set ${resHint})`
            : `SR pending (${ls.lr_w}×${ls.lr_h} — restart/recreate)`;
    }
    if (s.state === "active" && s.app) {
        return s.sr_active ? "NPU Upscaling active" : "Off (passthrough)";
    }
    if (game.id) {
        if (cfg.upscale_enabled && cfg.enabled) return "Armed (XDNA-Omni SR + FG)";
        if (cfg.upscale_enabled) return "Armed (NPU Upscaling)";
        if (cfg.enabled) return "Armed (Frame Gen)";
        return "Off";
    }
    return s.npu_loaded ? "Ready · warm" : "Ready · sleeping";
}

function applyOptimistic(prev, targetGameId, patch) {
    if (!prev) return prev;
    if (targetGameId) {
        return {
            ...prev,
            has_override: true,
            config: { ...(prev.config || {}), ...patch },
        };
    }
    const nextGlobal = { ...(prev.global_config || {}), ...patch };
    return {
        ...prev,
        global_config: nextGlobal,
        config: prev.has_override ? prev.config : { ...(prev.config || {}), ...patch },
    };
}

function Content() {
    const [st, setSt] = React.useState(lastState);
    const [benching, setBenching] = React.useState(false);
    const [err, setErr] = React.useState(null);
    const gen = React.useRef(0);
    const visible = useQAMVisible();
    const game = currentGame();
    const targetId = game.id;
    const targetIdRef = React.useRef(targetId);
    targetIdRef.current = targetId;

    const refresh = async () => {
        const started = gen.current;
        const g = currentGame();
        try {
            const next = await getState(g.id);
            if (started !== gen.current) return;
            lastState = next;
            setSt(next);
            setErr(null);
        } catch (e) {
            if (started !== gen.current) return;
            setErr(String(e));
        }
    };

    React.useEffect(() => {
        if (!visible) return;
        refresh();
        const t = setInterval(refresh, 1500);
        return () => clearInterval(t);
    }, [visible, game.id]);

    // Optimistic config writes with zero panel-wide disabling and zero popup dropdowns.
    const commitConfig = (targetGameId, patch) => {
        const started = ++gen.current;
        setSt((prev) => {
            const opt = applyOptimistic(prev, targetGameId, patch);
            if (opt) lastState = opt;
            return opt;
        });
        setConfig(patch, targetGameId, targetId).then((next) => {
            if (gen.current === started) {
                if (next && (next.game_id ?? null) !== (targetIdRef.current ?? null)) {
                    refresh();
                    return;
                }
                gen.current++;
                lastState = next;
                setSt(next);
                setErr(null);
            }
        }).catch((e) => {
            if (gen.current === started) {
                setErr(String(e));
                refresh();
            }
        });
    };

    const runAction = async (promiseFn) => {
        const started = ++gen.current;
        try {
            const next = await promiseFn();
            if (gen.current === started) {
                if (next && (next.game_id ?? null) !== (targetIdRef.current ?? null)) {
                    refresh();
                    return;
                }
                gen.current++;
                lastState = next;
                setSt(next);
                setErr(null);
            }
        } catch (e) {
            if (gen.current === started) {
                setErr(String(e));
            }
        }
    };

    const [multDraft, onMult] = useDraftSlider(
        (v) => setConfig({ multiplier: v }, targetId, targetId),
        gen, setSt, setErr, targetId, targetIdRef, refresh,
    );
    const [gMultDraft, onGMult] = useDraftSlider(
        (v) => setConfig({ multiplier: v }, null, targetIdRef.current),
        gen, setSt, setErr, "global", targetIdRef, refresh,
    );

    if (!st) {
        return h(DFL.PanelSection, null,
            row("loading", h(DFL.Field, { label: "Status", focusable: true }, err || "Loading…")));
    }

    const staleGame = (st.game_id ?? null) !== (targetId ?? null);
    const isBenching = benching || !!st.benching;
    const cfg = st.config || {};
    const gcfg = st.global_config || {};
    const rt = st.runtime || {};
    const daemon = st.daemon || {};
    const layerOk = !!(st.layer && st.layer.installed);
    const ls = st.layer_stats || {};
    const ready = !!rt.ready;
    const controlsDisabled = !ready || staleGame;
    const npuErr = (st.stats && st.stats.state === "error" && st.stats.error) ? st.stats.error : null;
    const hasBlocker = !ready || !daemon.running || rt.npu_status !== "ok";
    const isActive = !npuErr && !rt.installing && !isBenching
        && ((st.stats && st.stats.state === "active" && (st.stats.fg_active || st.stats.sr_active)) || !!ls.sr_active);
    const srWaitingRes = !!cfg.upscale_enabled && !ls.sr_active && !!ls.lr_w && !!ls.lr_h
        && !hasBlocker && !rt.installing && !isBenching;
    const activeColor = (rt.installing || isBenching)
        ? undefined
        : (err || rt.install_error || npuErr
            ? "#ff6b6b"
            : (isActive ? "#58f287" : (srWaitingRes ? "#f5c542" : undefined)));
    const showHint = !!(rt.npu_hint && !(npuErr && /memlock/i.test(npuErr) && /memlock/i.test(rt.npu_hint)));

    const hasPerf = !!rt.has_omni_2x_model;
    const has1440 = !!rt.has_omni_1440p_model;
    const is1440Target = cfg.upscale_target === "1440p";
    const targetH = is1440Target ? 1440 : 1080;
    const gameTooHighForSr = srWaitingRes && ls.lr_h >= targetH;
    const targetResLabel = is1440Target ? "1440p" : "1080p";
    const resLabel = is1440Target
        ? "720p / 900p"
        : (hasPerf ? "720p (Quality) / 576p (Performance)" : "720p");
    const srBackend = ls.sr_backend;
    const srBackendLabel = srBackend === "catmull_rcas"
        ? "Spatial (Catmull-Rom)"
        : ((srBackend === "xdna_omni_1440p" || (!srBackend && st.stats && st.stats.model === "xdna_omni_1440p" && st.stats.fg_active))
            ? "XDNA-Omni 1440p"
            : ((srBackend === "xdna_omni_2x" || (!srBackend && st.stats && st.stats.model === "xdna_omni_2x" && st.stats.fg_active))
                ? "XDNA-Omni Performance"
                : ((srBackend === "xdna_omni" || (!srBackend && st.stats && st.stats.model === "xdna_omni" && st.stats.fg_active))
                    ? "XDNA-Omni Quality"
                    : (srBackend === "xdna_tsr_15x" ? "XDNA-TSR NPU" : "Spatial (Catmull-Rom)"))));
    const srDesc = ls.sr_active && ls.lr_w && ls.hr_w
        ? `Active: ${ls.lr_w}×${ls.lr_h} → ${ls.hr_w}×${ls.hr_h} (${srBackendLabel})`
        : (srWaitingRes
            ? (gameTooHighForSr
                ? `Game is at ${ls.lr_w}×${ls.lr_h} — set game resolution below ${targetResLabel} (e.g. ${is1440Target ? "720p or 900p" : (hasPerf ? "720p or 576p" : "720p")})`
                : `Game is at ${ls.lr_w}×${ls.lr_h} — SR pending swapchain recreate / Gamescope bypass`)
            : (cfg.enabled
                ? `${resLabel} → ${targetResLabel} neural upscaling + Frame Gen`
                : `${resLabel} → ${targetResLabel} neural upscaling on NPU`));

    return h(React.Fragment, null,
        h(DFL.PanelSection, { title: game.id ? game.name : "Global Defaults" },
            row("status", h(DFL.Field, { label: "Status", focusable: true },
                h("span", { style: activeColor ? { color: activeColor } : undefined }, statusSummary(st, game, isBenching)))),
            npuErr ? row("npu_err", h("div", { style: { fontSize: "11px", color: "#ff6b6b", lineHeight: "1.35", wordBreak: "break-word" } }, npuErr)) : null,
            err ? row("err", h("div", { style: { fontSize: "11px", color: "#ff6b6b", wordBreak: "break-word" } }, err)) : null,
            rt.install_error ? row("ierr", h("div", { style: { fontSize: "11px", color: "#ff6b6b", wordBreak: "break-word" } }, rt.install_error)) : null,
            showHint ? row("npu_hint", h("div", { style: { fontSize: "11px", color: "#f5c542", lineHeight: "1.35", wordBreak: "break-word" } }, rt.npu_hint)) : null,
            !ready && !rt.installing && rt.has_npu_dev && rt.npu_status === "ok"
                ? row("install", h(DFL.ButtonItem, {
                    layout: "below",
                    onClick: () => runAction(() => installRuntime(targetId)),
                }, "Install NPU Runtime"))
                : null,
            row("sr_enabled", h(DFL.ToggleField, {
                label: "NPU Upscaling",
                description: srDesc,
                checked: !!cfg.upscale_enabled,
                disabled: staleGame || ((!ready || !layerOk) && !cfg.upscale_enabled),
                onChange: (v) => commitConfig(targetId, { upscale_enabled: v }),
            })),
            row("enabled", h(DFL.ToggleField, {
                label: game.id ? "Frame Generation" : "Auto-Enable Frame Gen",
                description: cfg.upscale_enabled && cfg.enabled
                    ? "Fused single-pass XDNA-Omni (SR + FG)"
                    : "2× / 3× / 4× optical-flow Frame Gen on NPU",
                checked: !!cfg.enabled,
                disabled: staleGame || ((!ready || !layerOk) && !cfg.enabled),
                onChange: (v) => commitConfig(targetId, { enabled: v }),
            })),
            cfg.enabled
                ? row("mult", h(DFL.SliderField, {
                    label: "Frame Multiplier",
                    value: multDraft ?? (cfg.multiplier || 2),
                    min: 2,
                    max: 4,
                    step: 1,
                    notchCount: 3,
                    notchLabels: MULT_NOTCHES,
                    notchTicksVisible: true,
                    disabled: controlsDisabled,
                    onChange: onMult,
                }))
                : null),
        h(Fold, {
            id: "adv",
            title: "Advanced",
            summary: `${is1440Target ? "1440p" : "1080p"} · ${cfg.async_npu ? "Async NPU" : "Sync"} · ${cfg.hud_lock ? "HUD Lock" : "No HUD Lock"} · ${cfg.present_mode === "game" ? "Game VSync" : "FIFO"}`,
        },
            row("target_1440p", h(DFL.ToggleField, {
                label: "1440p Upscale Target",
                description: is1440Target
                    ? (has1440
                        ? "Native 720p/900p → 1440p on NPU (docked / 1440p screens)"
                        : "1440p spatial fallback (XDNA-Omni 1440p model missing)")
                    : "1080p target (540p/576p/720p → 1080p handheld)",
                checked: is1440Target,
                disabled: staleGame || ((!ready || !layerOk) && !is1440Target),
                onChange: (v) => commitConfig(targetId, { upscale_target: v ? "1440p" : "auto" }),
            })),
            row("pipeline", h(DFL.ToggleField, {
                label: "Async NPU Pipeline",
                description: cfg.async_npu ? "Overlaps NPU with GPU for max FPS" : "Low-latency sync (lower FPS)",
                checked: !!cfg.async_npu,
                disabled: controlsDisabled,
                onChange: (v) => commitConfig(targetId, { async_npu: v }),
            })),
            row("hud", h(DFL.ToggleField, {
                label: "HUD / Crosshair Lock",
                description: "Prevents Frame Gen from warping UI elements",
                checked: !!cfg.hud_lock,
                disabled: controlsDisabled,
                onChange: (v) => commitConfig(targetId, { hud_lock: v }),
            })),
            row("present", h(DFL.ToggleField, {
                label: "Force VSync (FIFO)",
                description: cfg.present_mode === "game" ? "Game default" : "Smooth frame pacing",
                checked: cfg.present_mode !== "game",
                disabled: controlsDisabled,
                onChange: (v) => commitConfig(targetId, { present_mode: v ? "fifo" : "game" }),
            })),
            game.id && st.has_override && !staleGame
                ? row("reset_game", h(DFL.ButtonItem, {
                    layout: "below",
                    onClick: () => runAction(() => clearGameOverride(game.id)),
                }, "Reset Game to Global Defaults"))
                : null),
        game.id
            ? h(Fold, {
                id: "global",
                title: "Global Defaults",
                summary: `${gcfg.upscale_enabled ? "Upscaling" : ""}${gcfg.upscale_enabled && gcfg.enabled ? " + " : ""}${gcfg.enabled ? `FG ${gcfg.multiplier || 2}×` : (!gcfg.upscale_enabled ? "Per-game" : "")}`,
            },
                row("g_sr_enabled", h(DFL.ToggleField, {
                    label: "Default NPU Upscaling",
                    checked: !!gcfg.upscale_enabled,
                    disabled: staleGame || ((!ready || !layerOk) && !gcfg.upscale_enabled),
                    onChange: (v) => commitConfig(null, { upscale_enabled: v }),
                })),
                row("g_enabled", h(DFL.ToggleField, {
                    label: "Auto-Enable Frame Gen",
                    checked: !!gcfg.enabled,
                    disabled: staleGame || ((!ready || !layerOk) && !gcfg.enabled),
                    onChange: (v) => commitConfig(null, { enabled: v }),
                })),
                row("g_mult", h(DFL.SliderField, {
                    label: "Default Multiplier",
                    value: gMultDraft ?? (gcfg.multiplier || 2),
                    min: 2,
                    max: 4,
                    step: 1,
                    notchCount: 3,
                    notchLabels: MULT_NOTCHES,
                    notchTicksVisible: true,
                    disabled: controlsDisabled,
                    onChange: onGMult,
                })))
            : null,
        h(Fold, {
            id: "npu",
            title: "NPU & Daemon",
            summary: isBenching ? "Benchmarking…" : (daemon.running ? `Running (PID ${daemon.pid})` : "Stopped"),
        },
            row("daemon_btn", h(DFL.ButtonItem, {
                layout: "below",
                disabled: !ready || rt.installing || isBenching,
                onClick: () => runAction(() => daemonControl(daemon.running ? "stop" : "start", targetId)),
            }, daemon.running ? "Stop NPU Daemon" : "Start NPU Daemon")),
            row("autostart", h(DFL.ToggleField, {
                label: "Start Daemon with Decky",
                checked: !!daemon.autostart,
                onChange: (v) => runAction(() => daemonControl(v ? "autostart_on" : "autostart_off", targetId)),
            })),
            row("bench", h(DFL.ButtonItem, {
                layout: "below",
                disabled: isBenching || !ready || rt.installing,
                description: st.bench || null,
                onClick: async () => {
                    setBenching(true);
                    try {
                        await runAction(() => runBench(targetId));
                    } finally {
                        setBenching(false);
                    }
                },
            }, isBenching ? "Benchmarking…" : "Benchmark NPU")),
            row("reinstall", h(DFL.ButtonItem, {
                layout: "below",
                disabled: rt.installing || isBenching || rt.npu_status !== "ok",
                onClick: () => runAction(() => installRuntime(targetId)),
            }, rt.installing ? (rt.install_step || "Installing…") : "Reinstall NPU Runtime"))));
}

const Icon = () => h("svg", {
    width: "18", height: "18", viewBox: "0 0 24 24", fill: "none",
    stroke: "currentColor", strokeWidth: "2", strokeLinecap: "round", strokeLinejoin: "round",
},
    h("rect", { x: "3", y: "4", width: "13", height: "12", rx: "2" }),
    h("path", { d: "M9 20h10a2 2 0 0 0 2-2V9" }),
    h("path", { d: "M8 10h3m-1.5-1.5v3" }));

const index = definePlugin(() => ({
    name: manifest.name,
    titleView: h("div", { className: DFL.staticClasses.Title }, manifest.name),
    content: h(Content, null),
    icon: h(Icon, null),
}));

export { index as default };
