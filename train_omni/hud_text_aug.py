"""
Rich TrueType Game HUD & Small-Text Overlay Generator for XDNA-Omni Training & Validation.

Synthesizes realistic 1080p PC game HUD & UI elements using real anti-aliased TrueType fonts
(9-22 px sans, bold, mono, serif) across dark translucent inventory/tooltip cards, floating
world-space interaction prompts over 3D scenes, subtitles, hotbars with stack counts, compass
ticks, ammo/HP/stamina widgets, and crisp 1px borders/crosshairs.

Returns:
  - rgb_u8      : [H, W, 3] uint8 RGB overlay canvas
  - ui_alpha    : [H, W] float32 alpha in [0, 1] for ALL HUD elements (compositing + VFI UI lock)
  - text_mask   : [H, W] float32 mask in [0, 1] strictly around text glyphs, 1px borders, ticks,
                  and crosshairs (for targeted text-stroke sharpness loss!)
"""

import glob
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Cached font discovery & (path, size) -> ImageFont lookup per worker process
_FONT_PATHS: Optional[List[str]] = None
_FONT_GROUPS: Optional[Dict[str, List[str]]] = None
_FONT_CACHE: Dict[Tuple[str, int], ImageFont.ImageFont] = {}

_EXCLUDE_SUBSTRS = (
    "emoji",
    "symbol",
    "icon",
    "mdl2",
    "fluent",
    "dingbat",
    "wingding",
    "webding",
    "math",
    "braille",
    "opensymbol",
    "lastresort",
    "marvosym",
    "holomdl",
    "segmdl",
    "seguisym",
)

# Diverse realistic PC game vocabulary (survival/crafting like Abiotic Factor, RPG, shooter, HUD)
_ITEM_ADJ = [
    "Scrap", "Reinforced", "Tactical", "Heavy", "Compact", "Mk.II", "Mk.IV", "Thermal",
    "Quantum", "Carbon", "Titanium", "Plasma", "Arc", "Cryo", "Bio", "Nano", "Ancient",
    "Refined", "Improvised", "Modified", "Field", "Lab", "Security", "Hazmat", "Alloy",
    "Standard", "Experimental", "Hardened", "Insulated", "Precision", "Magnetic", "Solar",
]
_ITEM_NOUN = [
    "Screwdriver", "Wrench", "Battery", "Medkit", "Ration", "Wire", "Circuit", "Plate",
    "Cell", "Coil", "Fuse", "Lens", "Crystal", "Flask", "Canister", "Filter", "Sensor",
    "Relay", "Core", "Module", "Blade", "Rifle", "Pistol", "Shield", "Armor", "Helmet",
    "Backpack", "Lantern", "Scanner", "Injector", "Grenade", "Ammo", "Duct Tape", "Steel",
    "Optic", "Capacitor", "Valve", "Bolt", "Gear", "Tube", "Shard", "Keycard", "Terminal",
]
_ACTION_VERBS = [
    "Interact", "Pickup", "Dismantle", "Repair", "Reload", "Craft", "Equip", "Examine",
    "Open Door", "Use Console", "Hack Terminal", "Loot Container", "Drink Water", "Rest",
    "Charge Battery", "Store Item", "Split Stack", "Drop", "Swap Weapon", "Ping Target",
    "Revive Ally", "Deploy Turret", "Scan Area", "Toggle Light", "Track Quest",
]
_KEYBINDS = [
    "E", "F", "R", "Q", "G", "C", "V", "X", "Z", "TAB", "ESC", "ALT",
    "SHIFT", "SPACE", "LMB", "RMB", "MMB", "A", "B", "Y", "LB", "RB", "LT", "RT",
]
_SUBTITLE_LINES = [
    "Sector 3 containment power is dropping below critical levels.",
    "Check the maintenance corridor near the west elevator shaft.",
    "Warning: hostile entity detected inside the cascade laboratory.",
    "Collect 4 power cells and restore the backup generator array.",
    "Tip: hold SHIFT while sprinting to vault low cover faster.",
    "Objective updated: reach the extraction pad before 02:30.",
    "Crafting bench unlocked: new Tier 2 recipes are available.",
    "Low stamina! Eat a ration or rest near a powered workbench.",
    "Signal interference detected - switch to manual navigation.",
    "Weapon durability at 24%. Repair with Scrap Metal and Tape.",
    "Dr. Vance: Do not open the cryo chamber without clearance.",
    "Inventory nearly full (48.2 / 50.0 kg). Drop excess weight.",
    "Squadmate deployed orbital resupply beacon 145m North-West.",
    "New blueprint acquired: Insulated Hazmat Suit (Grade B).",
    "Press [TAB] to inspect active status effects and debuffs.",
    "Radiation level rising: 18.4 mSv/hr. Equip protective gear.",
]
_STAT_LABELS = [
    "Weight", "Durability", "Damage", "Armor", "Power", "Charge", "Thermal", "Weight",
    "Speed", "Range", "Accuracy", "Capacity", "Quality", "Tier", "Value", "Cooldown",
    "Stamina", "Hunger", "Thirst", "Fatigue", "Rad", "Temp", "Shield", "Crit",
]
_ZONE_NAMES = [
    "Office Sector - Level 2", "Cascade Labs (West)", "Manufacturing West",
    "Hydroplant Dam", "Security Sector B4", "Reactor Sub-Level", "Main Plaza",
    "Data Farm Alpha", "Containment Block C", "Maintenance Tunnel 09",
]

# High-contrast game UI text colors (RGB)
_TEXT_COLORS_LIGHT = [
    (245, 247, 250),  # crisp white
    (235, 238, 242),  # soft white
    (210, 218, 228),  # cool light gray
    (252, 210, 75),   # warm gold/amber
    (90, 228, 248),   # sci-fi cyan
    (105, 238, 138),  # HUD green
    (252, 110, 88),   # alert orange-red
    (205, 155, 252),  # rarity purple
    (255, 236, 150),  # pale yellow subtitle
]
_PANEL_BGS = [
    (14, 18, 24),
    (20, 24, 30),
    (12, 22, 32),
    (24, 20, 18),
    (16, 16, 18),
    (28, 34, 42),
]
_BORDER_COLS = [
    (120, 138, 158),
    (195, 205, 218),
    (75, 185, 215),
    (225, 178, 65),
    (150, 155, 162),
    (90, 195, 125),
]


def discover_fonts(extra_dirs: Optional[List[str]] = None) -> Dict[str, List[str]]:
    global _FONT_PATHS, _FONT_GROUPS
    if _FONT_GROUPS is not None and not extra_dirs:
        return _FONT_GROUPS

    search_dirs = [
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        "/workspace/fonts",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"),
    ]
    if extra_dirs:
        search_dirs = list(extra_dirs) + search_dirs

    found: List[str] = []
    seen = set()
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        for ext in ("*.ttf", "*.otf", "*.TTF", "*.OTF"):
            for p in glob.glob(os.path.join(d, "**", ext), recursive=True):
                bn = os.path.basename(p).lower()
                if any(bad in bn for bad in _EXCLUDE_SUBSTRS):
                    continue
                if p not in seen:
                    seen.add(p)
                    found.append(p)

    found.sort()
    groups: Dict[str, List[str]] = {"sans": [], "mono": [], "serif": [], "bold": [], "all": found}
    for p in found:
        bn = os.path.basename(p).lower()
        if "mono" in bn or "code" in bn or "courier" in bn or "consola" in bn:
            groups["mono"].append(p)
        elif "serif" in bn and "sans" not in bn:
            groups["serif"].append(p)
        else:
            groups["sans"].append(p)
        if "bold" in bn or "semibold" in bn or "medium" in bn:
            groups["bold"].append(p)

    for k in ("sans", "mono", "serif", "bold"):
        if not groups[k]:
            groups[k] = found

    _FONT_PATHS = found
    _FONT_GROUPS = groups
    return groups


def _get_font(path: Optional[str], size: int) -> ImageFont.ImageFont:
    key = (path or "__default__", int(size))
    f = _FONT_CACHE.get(key)
    if f is not None:
        return f
    if path:
        try:
            f = ImageFont.truetype(path, size=int(size))
            _FONT_CACHE[key] = f
            return f
        except Exception:
            pass
    try:
        f = ImageFont.load_default(size=int(size))
    except TypeError:
        f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _pick_font(rng: np.random.Generator, style: str, size: int) -> ImageFont.ImageFont:
    groups = discover_fonts()
    pool = groups.get(style) or groups["all"]
    if not pool:
        return _get_font(None, size)
    p = pool[int(rng.integers(0, len(pool)))]
    return _get_font(p, size)


def _rand_item_name(rng: np.random.Generator) -> str:
    adj = _ITEM_ADJ[int(rng.integers(0, len(_ITEM_ADJ)))]
    noun = _ITEM_NOUN[int(rng.integers(0, len(_ITEM_NOUN)))]
    return f"{adj} {noun}"


def _draw_crisp_text(
    draw_rgba: ImageDraw.ImageDraw,
    draw_tmask: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill_rgb: Tuple[int, int, int],
    alpha_u8: int = 248,
    outline_mode: str = "shadow",  # "none" | "shadow" | "outline"
    shadow_col: Tuple[int, int, int] = (8, 10, 14),
):
    x, y = int(xy[0]), int(xy[1])
    if outline_mode == "outline":
        sc = (*shadow_col, min(255, int(alpha_u8 * 0.88)))
        draw_rgba.text((x, y), text, font=font, fill=(*fill_rgb, alpha_u8), stroke_width=1, stroke_fill=sc)
        draw_tmask.text((x, y), text, font=font, fill=255, stroke_width=1, stroke_fill=255)
    elif outline_mode == "shadow":
        sc = (*shadow_col, min(255, int(alpha_u8 * 0.80)))
        draw_rgba.text((x + 1, y + 1), text, font=font, fill=sc)
        draw_rgba.text((x, y), text, font=font, fill=(*fill_rgb, alpha_u8))
        draw_tmask.text((x + 1, y + 1), text, font=font, fill=180)
        draw_tmask.text((x, y), text, font=font, fill=255)
    else:
        draw_rgba.text((x, y), text, font=font, fill=(*fill_rgb, alpha_u8))
        draw_tmask.text((x, y), text, font=font, fill=255)


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> str:
    if max_w <= 12:
        return ""
    while len(text) > 1 and draw.textlength(text, font=font) > max_w:
        text = text[:-1]
    return text.rstrip()


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 4) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _place_non_overlapping(
    used: List[Tuple[int, int, int, int]],
    candidates: List[Tuple[int, int, int, int]],
) -> Optional[Tuple[int, int, int, int]]:
    for r in candidates:
        if all(not _rects_overlap(r, u) for u in used):
            used.append(r)
            return r
    return None


def draw_rich_game_hud(
    img_h: int,
    img_w: int,
    rng: np.random.Generator,
    dense: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Render crisp TrueType PC game HUD + text elements on an [img_h, img_w] 1080p-scale crop.

    Returns:
      rgb_u8     : [H, W, 3] uint8
      ui_alpha   : [H, W] float32 in [0, 1] (all HUD elements for compositing & VFI UI lock)
      text_mask  : [H, W] float32 in [0, 1] (text glyphs + 1px borders + crosshairs/ticks, dilated 1px)
    """
    canvas = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    tmask = Image.new("L", (img_w, img_h), 0)
    dr = ImageDraw.Draw(canvas, "RGBA")
    tm = ImageDraw.Draw(tmask)
    used_rects: List[Tuple[int, int, int, int]] = []

    # Helper for bordered translucent panel
    def paint_panel(x0, y0, x1, y1, bg_rgb, bg_a, border_rgb, border_a=220, mark_border=True):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(img_w - 1, int(x1)), min(img_h - 1, int(y1))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return
        dr.rectangle([x0, y0, x1, y1], fill=(*bg_rgb, int(bg_a)))
        if border_rgb is not None:
            dr.rectangle([x0, y0, x1, y1], outline=(*border_rgb, int(border_a)), width=1)
            if mark_border:
                tm.rectangle([x0, y0, x1, y1], outline=210, width=1)

    # Choose 2-4 distinct UI components (3-4 when dense=True for validation!)
    p_card = 0.92 if dense else 0.72
    p_prompt = 0.85 if dense else 0.65
    p_sub = 0.85 if dense else 0.60
    p_hotbar = 0.75 if dense else 0.48
    p_bars = 0.80 if dense else 0.55
    p_compass = 0.65 if dense else 0.35
    p_crosshair = 0.40 if dense else 0.45

    # Track rough vertical zones to avoid piling everything in one corner
    card_on_right = bool(rng.random() < 0.55)
    card_on_top = bool(rng.random() < 0.50)

    # -------------------------------------------------------------------------
    # (A) Translucent Inventory / Tooltip / Crafting Card with Dense Small Text
    # -------------------------------------------------------------------------
    if rng.random() < p_card:
        use_light_card = bool(rng.random() < 0.10)  # occasional parchment/light RPG UI
        cw = int(rng.integers(min(150, img_w // 2), min(235, int(img_w * 0.58))))
        n_rows = int(rng.integers(3, 6))
        title_sz = int(rng.integers(12, 16))
        body_sz = int(rng.integers(9, 13))
        line_h = body_sz + 3
        ch = 10 + title_sz + 6 + n_rows * line_h + 6
        ch = min(ch, img_h - 16)

        x0 = (img_w - cw - int(rng.integers(6, 20))) if card_on_right else int(rng.integers(6, 20))
        y0 = int(rng.integers(8, 22)) if card_on_top else max(8, img_h - ch - int(rng.integers(10, 26)))
        used_rects.append((x0, y0, x0 + cw, y0 + ch))

        if use_light_card:
            bg = (228, 224, 212)
            bg_a = int(rng.integers(215, 245))
            bcol = (72, 68, 60)
            title_col = (22, 24, 28)
            body_col = (38, 42, 48)
            accent_col = (155, 55, 25)
            omode = "none"
        else:
            bg = _PANEL_BGS[int(rng.integers(0, len(_PANEL_BGS)))]
            bg_a = int(rng.integers(170, 232))
            bcol = _BORDER_COLS[int(rng.integers(0, len(_BORDER_COLS)))]
            title_col = _TEXT_COLORS_LIGHT[int(rng.integers(0, len(_TEXT_COLORS_LIGHT)))]
            body_col = _TEXT_COLORS_LIGHT[int(rng.integers(0, 3))]
            accent_col = _TEXT_COLORS_LIGHT[int(rng.integers(3, len(_TEXT_COLORS_LIGHT)))]
            omode = "shadow" if rng.random() < 0.7 else "none"

        paint_panel(x0, y0, x0 + cw, y0 + ch, bg, bg_a, bcol, border_a=225)

        f_title = _pick_font(rng, "bold" if rng.random() < 0.75 else "sans", title_sz)
        f_body = _pick_font(rng, "mono" if rng.random() < 0.35 else ("serif" if rng.random() < 0.15 else "sans"), body_sz)

        title = _rand_item_name(rng)
        if rng.random() < 0.45:
            title += f"  [T{int(rng.integers(1, 5))}]"
        title = _fit_text(dr, title, f_title, cw - 14)
        _draw_crisp_text(dr, tm, (x0 + 7, y0 + 5), title, f_title, title_col, alpha_u8=252, outline_mode=omode)

        div_y = y0 + 8 + title_sz
        dr.line([x0 + 5, div_y, x0 + cw - 5, div_y], fill=(*bcol, 190), width=1)
        tm.line([x0 + 5, div_y, x0 + cw - 5, div_y], fill=200, width=1)

        cy = div_y + 4
        for r in range(n_rows):
            if cy + body_sz > y0 + ch - 3:
                break
            kind = int(rng.integers(0, 5))
            if kind == 0:
                s1 = _STAT_LABELS[int(rng.integers(0, len(_STAT_LABELS)))]
                s2 = _STAT_LABELS[int(rng.integers(0, len(_STAT_LABELS)))]
                v1 = f"{rng.uniform(0.5, 99.5):.1f}" if rng.random() < 0.5 else f"{int(rng.integers(5, 450))}"
                v2 = f"{int(rng.integers(10, 100))}%"
                txt = f"{s1}: {v1}   {s2}: {v2}"
                col = body_col
            elif kind == 1:
                a = int(rng.integers(1, 88))
                b = a + int(rng.integers(12, 120))
                txt = f"Durability: {a}/{b} ({int(100*a/max(1,b))}%)"
                col = accent_col if rng.random() < 0.5 else body_col
            elif kind == 2:
                i1 = _ITEM_NOUN[int(rng.integers(0, len(_ITEM_NOUN)))]
                i2 = _ITEM_NOUN[int(rng.integers(0, len(_ITEM_NOUN)))]
                txt = f"Craft: {i1} x{int(rng.integers(1,9))}, {i2} x{int(rng.integers(1,6))}"
                col = body_col
            elif kind == 3:
                k1 = _KEYBINDS[int(rng.integers(0, len(_KEYBINDS)))]
                k2 = _KEYBINDS[int(rng.integers(0, len(_KEYBINDS)))]
                v1 = _ACTION_VERBS[int(rng.integers(0, 10))]
                v2 = _ACTION_VERBS[int(rng.integers(10, 20))]
                txt = f"[{k1}] {v1}   [{k2}] {v2}"
                col = accent_col
            else:
                txt = f"+{int(rng.integers(4, 35))}% Res  |  {rng.uniform(0.2, 8.5):.2f} kg  |  LV.{int(rng.integers(1, 60))}"
                col = body_col
            txt = _fit_text(dr, txt, f_body, cw - 14)
            _draw_crisp_text(dr, tm, (x0 + 7, cy), txt, f_body, col, alpha_u8=245, outline_mode=omode)
            cy += line_h

    # -------------------------------------------------------------------------
    # (B) Floating World-Space Prompt / Keybind Badge (directly over 3D scene!)
    # -------------------------------------------------------------------------
    if rng.random() < p_prompt:
        psz = int(rng.integers(10, 15))
        f_key = _pick_font(rng, "bold", max(9, psz - 1))
        f_act = _pick_font(rng, "sans" if rng.random() < 0.8 else "serif", psz)
        key = _KEYBINDS[int(rng.integers(0, len(_KEYBINDS)))]
        verb = _ACTION_VERBS[int(rng.integers(0, len(_ACTION_VERBS)))]
        if rng.random() < 0.45:
            verb = f"{verb}: {_ITEM_NOUN[int(rng.integers(0, len(_ITEM_NOUN)))]}"
        kb_w = max(18, int(dr.textlength(key, font=f_key)) + 9)
        kb_h = psz + 5
        act_w = int(dr.textlength(verb, font=f_act)) + 6
        tot_pw = min(img_w - 20, kb_w + 6 + act_w)
        cands = []
        for _ in range(8):
            px = int(rng.integers(10, max(11, img_w - tot_pw - 10)))
            py = int(rng.integers(int(img_h * 0.24), max(int(img_h * 0.25), img_h - kb_h - 14)))
            cands.append((px, py, px + tot_pw, py + kb_h))
        placed = _place_non_overlapping(used_rects, cands)
        if placed is not None:
            px, py = placed[0], placed[1]
            paint_panel(px, py, px + kb_w, py + kb_h, (22, 26, 32), 215, (235, 240, 245), border_a=240)
            _draw_crisp_text(dr, tm, (px + 4, py + 2), key, f_key, (252, 220, 88), alpha_u8=255, outline_mode="none")
            act_col = _TEXT_COLORS_LIGHT[int(rng.integers(0, 4))]
            verb_fit = _fit_text(dr, verb, f_act, img_w - (px + kb_w + 10))
            _draw_crisp_text(
                dr, tm, (px + kb_w + 6, py + 2), verb_fit, f_act, act_col, alpha_u8=255,
                outline_mode="outline" if rng.random() < 0.65 else "shadow",
            )

    # -------------------------------------------------------------------------
    # (C) Subtitle / Objective / Telemetry Lines (crisp 10-14px text!)
    # -------------------------------------------------------------------------
    if rng.random() < p_sub:
        ssz = int(rng.integers(10, 14))
        f_sub = _pick_font(rng, "sans" if rng.random() < 0.7 else "mono", ssz)
        sub_type = int(rng.integers(0, 3))
        if sub_type == 0:
            # Bottom-center 1-line subtitle with optional subtle dark strip
            line1 = _fit_text(dr, _SUBTITLE_LINES[int(rng.integers(0, len(_SUBTITLE_LINES)))], f_sub, img_w - 30)
            lw = int(dr.textlength(line1, font=f_sub)) + 10
            sx = max(10, (img_w - lw) // 2)
            sy = img_h - ssz - int(rng.integers(8, 18))
            placed = _place_non_overlapping(used_rects, [(sx - 4, sy - 3, sx + lw, sy + ssz + 4), (10, 8, 10 + lw, 8 + ssz + 7)])
            if placed is not None:
                sx, sy = placed[0] + 4, placed[1] + 3
                if rng.random() < 0.45:
                    paint_panel(placed[0], placed[1], placed[2], placed[3], (8, 10, 14), 145, None)
                _draw_crisp_text(
                    dr, tm, (sx, sy), line1, f_sub,
                    _TEXT_COLORS_LIGHT[int(rng.integers(0, 2))] if rng.random() < 0.7 else (255, 236, 150),
                    alpha_u8=252, outline_mode="outline" if rng.random() < 0.6 else "shadow",
                )
        elif sub_type == 1:
            # Top-left or top-right objective tracker (3 crisp lines)
            hdr = _ZONE_NAMES[int(rng.integers(0, len(_ZONE_NAMES)))]
            obj1 = f"> Locate {_ITEM_NOUN[int(rng.integers(0, len(_ITEM_NOUN)))]} ({int(rng.integers(0,4))}/4)"
            obj2 = f"> Reach Sector {int(rng.integers(1,9))} ({int(rng.integers(25,380))}m)"
            f_hdr = _pick_font(rng, "bold", ssz + 1)
            ow = max(int(dr.textlength(hdr, font=f_hdr)), int(dr.textlength(obj1, font=f_sub)), int(dr.textlength(obj2, font=f_sub))) + 8
            oh = 3 * (ssz + 4) + 2
            cands = [
                (10, 10, 10 + ow, 10 + oh),
                (max(10, img_w - ow - 10), 10, img_w - 10, 10 + oh),
                (10, max(10, img_h - oh - 10), 10 + ow, img_h - 10),
            ]
            placed = _place_non_overlapping(used_rects, cands)
            if placed is not None:
                ox, oy = placed[0], placed[1]
                _draw_crisp_text(dr, tm, (ox, oy), hdr, f_hdr, (252, 212, 82), alpha_u8=252, outline_mode="outline")
                _draw_crisp_text(dr, tm, (ox, oy + ssz + 4), obj1, f_sub, (242, 245, 248), alpha_u8=250, outline_mode="outline")
                _draw_crisp_text(dr, tm, (ox, oy + 2 * (ssz + 4)), obj2, f_sub, (185, 228, 245), alpha_u8=245, outline_mode="shadow")
        else:
            # Compact mono telemetry / FPS / timer / ammo corner block
            f_m = _pick_font(rng, "mono", ssz)
            l1 = f"FPS {int(rng.integers(42,121))}  {rng.uniform(7.5, 22.4):.1f}ms  {int(rng.integers(10,26))}W"
            l2 = f"AMMO {int(rng.integers(0,31)):02d}/{int(rng.integers(30,240))}  0{int(rng.integers(0,9))}:{int(rng.integers(10,59))}"
            tw = max(int(dr.textlength(l1, font=f_m)), int(dr.textlength(l2, font=f_m))) + 10
            th = 2 * (ssz + 3) + 6
            cands = [
                (10, 10, 10 + tw, 10 + th),
                (max(10, img_w - tw - 10), 10, img_w - 10, 10 + th),
                (10, max(10, img_h - th - 10), 10 + tw, img_h - 10),
                (max(10, img_w - tw - 10), max(10, img_h - th - 10), img_w - 10, img_h - 10),
            ]
            placed = _place_non_overlapping(used_rects, cands)
            if placed is not None:
                paint_panel(placed[0], placed[1], placed[2], placed[3], (10, 14, 18), 165, (80, 120, 145), border_a=180)
                _draw_crisp_text(dr, tm, (placed[0] + 4, placed[1] + 3), l1, f_m, (105, 242, 138), alpha_u8=252, outline_mode="shadow")
                _draw_crisp_text(dr, tm, (placed[0] + 4, placed[1] + ssz + 6), l2, f_m, (242, 245, 250), alpha_u8=252, outline_mode="shadow")

    # -------------------------------------------------------------------------
    # (D) Hotbar / Quick-Slot Strip with Tiny Slot Numbers & Stack Counts
    # -------------------------------------------------------------------------
    if rng.random() < p_hotbar:
        n_slots = int(rng.integers(4, 7))
        slot_sz = int(rng.integers(24, 32))
        gap = 3
        tot_w = n_slots * slot_sz + (n_slots - 1) * gap
        hx0 = max(8, min((img_w - tot_w) // 2 + int(rng.integers(-25, 26)), img_w - tot_w - 8))
        cands = [
            (hx0, img_h - slot_sz - 28, hx0 + tot_w, img_h - 28),
            (10, img_h - slot_sz - 12, 10 + tot_w, img_h - 12),
            (img_w - tot_w - 10, img_h - slot_sz - 12, img_w - 10, img_h - 12),
            (hx0, 10, hx0 + tot_w, 10 + slot_sz),
        ]
        placed = _place_non_overlapping(used_rects, cands)
        if placed is not None:
            hx, hy = placed[0], placed[1]
            f_tiny = _pick_font(rng, "mono" if rng.random() < 0.5 else "bold", int(rng.integers(9, 11)))
            active_s = int(rng.integers(0, n_slots))
            for s in range(n_slots):
                sx = hx + s * (slot_sz + gap)
                bcol = (252, 215, 78) if s == active_s else (130, 145, 160)
                paint_panel(sx, hy, sx + slot_sz, hy + slot_sz, (18, 22, 28), 185, bcol, border_a=235)
                _draw_crisp_text(dr, tm, (sx + 2, hy + 1), str(s + 1), f_tiny, (190, 200, 212), alpha_u8=240, outline_mode="none")
                if rng.random() < 0.75:
                    cnt = str(int(rng.integers(2, 99)))
                    _draw_crisp_text(dr, tm, (sx + slot_sz - 13, hy + slot_sz - 12), cnt, f_tiny, (248, 248, 248), alpha_u8=252, outline_mode="shadow")

    # -------------------------------------------------------------------------
    # (E) Health / Stamina Bars with Crisp Numeric Readout
    # -------------------------------------------------------------------------
    if rng.random() < p_bars:
        bw = int(rng.integers(84, 142))
        bh = int(rng.integers(10, 15))
        cands = [
            (12, img_h - bh - 14, 12 + bw + 4, img_h - 10),
            (max(12, img_w - bw - 16), img_h - bh - 14, img_w - 12, img_h - 10),
            (12, 12, 12 + bw + 4, 12 + bh + 4),
            (max(12, img_w - bw - 16), 12, img_w - 12, 12 + bh + 4),
        ]
        placed = _place_non_overlapping(used_rects, cands)
        if placed is not None:
            bx, by = placed[0] + 2, placed[1] + 2
            paint_panel(bx - 2, by - 2, bx + bw + 2, by + bh + 2, (16, 20, 26), 195, (215, 222, 232), border_a=225)
            frac = float(rng.uniform(0.30, 0.96))
            fill_w = max(4, int(bw * frac))
            bar_col = [(218, 48, 58), (48, 205, 112), (62, 158, 246), (235, 185, 42)][int(rng.integers(0, 4))]
            dr.rectangle([bx, by, bx + fill_w, by + bh], fill=(*bar_col, 242))
            hp_val = int(round(frac * 100))
            f_bar = _pick_font(rng, "bold", max(9, bh - 2))
            _draw_crisp_text(dr, tm, (bx + 4, by), f"HP {hp_val}/100", f_bar, (250, 250, 252), alpha_u8=255, outline_mode="outline")

    # -------------------------------------------------------------------------
    # (F) Top Compass Strip with Tiny Bearings & 1px Ticks
    # -------------------------------------------------------------------------
    if rng.random() < p_compass:
        cw = min(220, img_w - 40)
        cx0 = (img_w - cw) // 2
        cy0 = int(rng.integers(6, 14))
        placed = _place_non_overlapping(used_rects, [(cx0, cy0, cx0 + cw, cy0 + 18)])
        if placed is not None:
            paint_panel(cx0, cy0, cx0 + cw, cy0 + 18, (14, 18, 24), 140, (130, 145, 165), border_a=160)
            f_c = _pick_font(rng, "mono", 10)
            marks = ["W", "285", "300", "NW", "330", "345", "N", "015", "030", "NE"]
            off = int(rng.integers(0, 4))
            for k in range(6):
                mx = cx0 + 14 + k * ((cw - 28) // 5)
                dr.line([mx, cy0 + 1, mx, cy0 + 5], fill=(220, 228, 238, 230), width=1)
                tm.line([mx, cy0 + 1, mx, cy0 + 5], fill=230, width=1)
                _draw_crisp_text(dr, tm, (mx - 8, cy0 + 6), marks[(off + k) % len(marks)], f_c, (238, 242, 248), alpha_u8=245, outline_mode="shadow")

    # -------------------------------------------------------------------------
    # (G) Crisp 1px Center Crosshair
    # -------------------------------------------------------------------------
    if rng.random() < p_crosshair:
        cx, cy = img_w // 2 + int(rng.integers(-6, 7)), img_h // 2 + int(rng.integers(-4, 5))
        arm = int(rng.integers(5, 12))
        gap = int(rng.integers(2, 5))
        col = [(255, 255, 255), (0, 255, 125), (255, 70, 70), (255, 230, 80)][int(rng.integers(0, 4))]
        for seg in (
            [cx - arm, cy, cx - gap, cy],
            [cx + gap, cy, cx + arm, cy],
            [cx, cy - arm, cx, cy - gap],
            [cx, cy + gap, cx, cy + arm],
        ):
            dr.line(seg, fill=(*col, 245), width=1)
            tm.line(seg, fill=255, width=1)

    rgba_np = np.asarray(canvas, dtype=np.uint8)
    rgb_u8 = rgba_np[:, :, :3].copy()
    ui_alpha = rgba_np[:, :, 3].astype(np.float32) * (1.0 / 255.0)

    # Dilate text/edge stroke mask by 1px so anti-aliased glyph halo edges get full gradient supervision!
    tmask_u8 = np.asarray(tmask, dtype=np.uint8)
    tmask_dil = cv2.dilate(tmask_u8, np.ones((3, 3), np.uint8), iterations=1)
    text_mask = tmask_dil.astype(np.float32) * (1.0 / 255.0)
    return rgb_u8, ui_alpha, text_mask
