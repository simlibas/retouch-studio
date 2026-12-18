#!/usr/bin/env python3
"""Colour and light, Lightroom-style: auto fix, manual sliders, film/cinema looks,
.cube LUTs in and out (the exported .cube also works in CapCut, DaVinci Resolve and Premiere).

  python color.py in.jpg --auto
  python color.py in.jpg --look warm-film --strength 0.8 --grain 0.3
  python color.py in.jpg --exposure 0.3 --contrast 15 --temp 10 --vibrance 20 --clarity 20
  python color.py in.jpg --lut my.cube
  python color.py --look teal-orange --export-cube teal-orange.cube     (no photo needed)

Slider ranges: exposure -2..2 EV; contrast, highlights, shadows, whites, blacks,
saturation, vibrance, temp, tint, clarity, fade: -100..100; vignette, grain, sharpen: 0..1.
"""
import argparse
import json

import cv2
import numpy as np

from common import load, out_name, save

LOOKS = {
    "warm-film":   "soft warm film: gentle fade, warm highlights, slightly muted greens",
    "portrait-film": "pastel skin-friendly film: soft contrast, creamy highlights",
    "golden-hour": "late sun: warm, glowing, rich",
    "teal-orange": "cinema blockbuster: teal shadows, orange skin and highlights",
    "cool-cinema": "cool, clean, cinematic blues",
    "moody":       "dark, desaturated, green-teal shadows",
    "matte":       "lifted blacks, low contrast, editorial",
    "vivid":       "punchy natural colour for social media",
    "bw-classic":  "rich black and white",
    "bw-soft":     "gentle, airy black and white",
}


def luma(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def s_curve(x, amount):
    """amount -1..1; positive adds contrast around mid-grey."""
    k = amount * 0.9
    return np.clip(x + k * (x - 0.5) * (1 - np.abs(2 * x - 1)) * 1.6, 0, 1) if k else x


def saturate(x, amount):
    y = luma(x)[..., None]
    return np.clip(y + (x - y) * (1 + amount), 0, 1)


def vibrance(x, amount):
    y = luma(x)[..., None]
    sat = (x.max(-1, keepdims=True) - x.min(-1, keepdims=True))
    return np.clip(y + (x - y) * (1 + amount * (1 - sat) ** 2), 0, 1)


def split_tone(x, shadow_rgb, highlight_rgb, amount_s, amount_h):
    y = luma(x)[..., None]
    sh = 1 - smoothstep(0.0, 0.55, y)
    hi = smoothstep(0.45, 1.0, y)
    x = x + sh * amount_s * (np.array(shadow_rgb) - 0.5)
    x = x + hi * amount_h * (np.array(highlight_rgb) - 0.5)
    return np.clip(x, 0, 1)


def look(x, name):
    if name == "warm-film":
        x = s_curve(x, 0.15); x = x * 0.92 + 0.05
        x = split_tone(x, (0.45, 0.5, 0.55), (0.62, 0.52, 0.4), 0.25, 0.35)
        x = saturate(x, -0.1)
    elif name == "portrait-film":
        x = s_curve(x, -0.05); x = x * 0.94 + 0.045
        x = split_tone(x, (0.5, 0.48, 0.55), (0.6, 0.53, 0.46), 0.2, 0.25)
        x = saturate(x, -0.12); x = vibrance(x, 0.1)
    elif name == "golden-hour":
        x = split_tone(x, (0.55, 0.45, 0.4), (0.68, 0.55, 0.35), 0.3, 0.45)
        x = s_curve(x, 0.12); x = vibrance(x, 0.2)
    elif name == "teal-orange":
        x = split_tone(x, (0.3, 0.55, 0.62), (0.66, 0.52, 0.38), 0.55, 0.4)
        x = s_curve(x, 0.2); x = vibrance(x, 0.1)
    elif name == "cool-cinema":
        x = split_tone(x, (0.38, 0.48, 0.62), (0.48, 0.52, 0.58), 0.4, 0.25)
        x = s_curve(x, 0.18); x = saturate(x, -0.08)
    elif name == "moody":
        x = x ** 1.12; x = split_tone(x, (0.4, 0.55, 0.52), (0.55, 0.5, 0.45), 0.4, 0.2)
        x = saturate(x, -0.25); x = x * 0.95 + 0.03
    elif name == "matte":
        x = s_curve(x, -0.1); x = x * 0.86 + 0.08; x = saturate(x, -0.08)
    elif name == "vivid":
        x = s_curve(x, 0.2); x = vibrance(x, 0.35)
    elif name == "bw-classic":
        y = x[..., 0] * 0.3 + x[..., 1] * 0.59 + x[..., 2] * 0.11
        x = np.repeat(s_curve(y, 0.3)[..., None], 3, -1)
    elif name == "bw-soft":
        y = luma(x)
        x = np.repeat((s_curve(y, -0.05) * 0.9 + 0.07)[..., None], 3, -1)
    else:
        raise SystemExit(f"unknown look '{name}'. Looks: {', '.join(LOOKS)}")
    return np.clip(x, 0, 1)


def pointwise(x, p):
    """Every per-pixel adjustment. x: (...,3) float 0..1 sRGB. Safe to bake into a LUT."""
    if p.get("temp") or p.get("tint"):
        t, g = p.get("temp", 0) / 100, p.get("tint", 0) / 100
        gains = np.array([1 + 0.12 * t, 1 - 0.1 * g, 1 - 0.12 * t], np.float32)
        gains /= gains @ np.array([0.2126, 0.7152, 0.0722], np.float32)   # keep brightness
        x = np.clip(x * gains, 0, 1)
    if p.get("exposure"):
        lin = np.power(x, 2.2) * (2 ** p["exposure"])
        x = np.power(np.clip(lin, 0, 1), 1 / 2.2)
    if p.get("blacks") or p.get("whites"):
        lo = -p.get("blacks", 0) / 100 * 0.1        # -100 crushes, +100 lifts
        hi = 1 - p.get("whites", 0) / 100 * 0.1     # +100 brightens whites
        x = np.clip((x - lo) / (hi - lo), 0, 1)
    if p.get("shadows") or p.get("highlights"):
        y = luma(x)[..., None]
        sh = (1 - smoothstep(0, 0.6, y)) * p.get("shadows", 0) / 100 * 0.35
        hi = smoothstep(0.4, 1, y) * p.get("highlights", 0) / 100 * 0.35
        x = np.clip(x + sh * (1 - x) * 0.9 + hi * np.where(hi < 0, x, 1 - x), 0, 1)
    if p.get("contrast"):
        x = s_curve(x, p["contrast"] / 100)
    if p.get("fade"):
        f = p["fade"] / 100 * 0.12
        x = x * (1 - f) + f
    if p.get("look"):
        x = x * (1 - p.get("strength", 1)) + look(x, p["look"]) * p.get("strength", 1)
    if p.get("saturation"):
        x = saturate(x, p["saturation"] / 100)
    if p.get("vibrance"):
        x = vibrance(x, p["vibrance"] / 100)
    return np.clip(x, 0, 1)


def auto_params(img):
    """Gentle auto fix: white balance, levels, a touch of contrast and vibrance."""
    f = img.astype(np.float32) / 255
    y = luma(f)
    # white balance from near-neutral pixels only (white walls, grey clothes, clouds),
    # never from the whole frame: a green park or a red wall must not tint the skin
    chroma = f.max(-1) - f.min(-1)
    neutral = (chroma < 0.09) & (y > 0.25) & (y < 0.95)
    temp = tint = 0.0
    if neutral.mean() > 0.02:
        means = f[neutral].mean(0)
        r_b = np.log(means[0] / max(means[2], 1e-3))
        temp = float(np.clip(-r_b * 120, -25, 25))
        g = np.log(means[1] / max((means[0] + means[2]) / 2, 1e-3))
        tint = float(np.clip(g * 150, -15, 15))
    lo, hi = np.percentile(y, [0.5, 99.5])
    exposure = float(np.clip(np.log2(0.46 / max(np.median(y), 0.05)) * 0.5, -0.7, 0.7))
    return {"temp": temp * 0.6, "tint": tint * 0.6, "exposure": exposure,
            "blacks": float(np.clip(-lo * 250, -40, 0)), "whites": float(np.clip((1 - hi) * 200, 0, 40)),
            "contrast": 8, "vibrance": 15}


def apply_lut_file(x, path):
    size, data = None, []
    for line in open(path, encoding="utf-8", errors="ignore"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.upper().startswith("LUT_3D_SIZE"):
            size = int(s.split()[-1])
        elif s[0].isdigit() or s[0] in "-.":
            data.append([float(v) for v in s.split()[:3]])
    lut = np.array(data, np.float32).reshape(size, size, size, 3)   # [b][g][r] order in .cube
    return trilinear(x, lut)


def trilinear(x, lut):
    n = lut.shape[0] - 1
    out = np.empty_like(x)
    flat, res = x.reshape(-1, 3), out.reshape(-1, 3)
    for s in range(0, flat.shape[0], 1 << 20):
        p = np.clip(flat[s:s + (1 << 20)], 0, 1) * n
        i0 = np.floor(p).astype(np.int32)
        i1 = np.minimum(i0 + 1, n)
        d = p - i0
        r0, g0, b0 = i0.T
        r1, g1, b1 = i1.T
        dr, dg, db = d[:, :1], d[:, 1:2], d[:, 2:3]
        c = lambda b, g, r: lut[b, g, r]
        c00 = c(b0, g0, r0) * (1 - dr) + c(b0, g0, r1) * dr
        c01 = c(b1, g0, r0) * (1 - dr) + c(b1, g0, r1) * dr
        c10 = c(b0, g1, r0) * (1 - dr) + c(b0, g1, r1) * dr
        c11 = c(b1, g1, r0) * (1 - dr) + c(b1, g1, r1) * dr
        c0 = c00 * (1 - dg) + c10 * dg
        c1 = c01 * (1 - dg) + c11 * dg
        res[s:s + (1 << 20)] = c0 * (1 - db) + c1 * db
    return out


def export_cube(p, path, size=33):
    g = np.linspace(0, 1, size, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    grid = np.stack([r, gg, b], -1)
    vals = pointwise(grid, p).reshape(-1, 3)
    with open(path, "w") as f:
        f.write(f'TITLE "{p.get("look") or "retouch-studio"}"\nLUT_3D_SIZE {size}\n')
        for v in vals:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
    return path


def spatial(img, p):
    out = img
    if p.get("clarity"):
        f = out.astype(np.float32)
        blur = cv2.GaussianBlur(f, (0, 0), max(out.shape[:2]) * 0.01)
        out = np.clip(f + (f - blur) * p["clarity"] / 100 * 0.6, 0, 255).astype(np.uint8)
    if p.get("sharpen"):
        blur = cv2.GaussianBlur(out, (0, 0), max(1.0, max(out.shape[:2]) / 1500))
        out = cv2.addWeighted(out, 1 + p["sharpen"], blur, -p["sharpen"], 0)
    if p.get("vignette"):
        h, w = out.shape[:2]
        ys, xs = np.ogrid[:h, :w]
        d = np.sqrt(((xs - w / 2) / (w / 2)) ** 2 + ((ys - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
        v = 1 - p["vignette"] * 0.6 * smoothstep(0.35, 1.0, d)
        out = np.clip(out.astype(np.float32) * v[..., None], 0, 255).astype(np.uint8)
    if p.get("grain"):
        h, w = out.shape[:2]
        rng = np.random.default_rng(7)
        size = max(1.0, max(h, w) / 2000)
        n = rng.normal(0, 1, (int(h / size) + 1, int(w / size) + 1)).astype(np.float32)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        y = luma(out.astype(np.float32) / 255)
        amp = p["grain"] * 14 * (1 - np.abs(2 * y - 1) * 0.6)
        out = np.clip(out.astype(np.float32) + (n * amp)[..., None], 0, 255).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?")
    ap.add_argument("-o", "--output")
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--look", choices=LOOKS)
    ap.add_argument("--strength", type=float, default=1.0)
    for k in ("exposure", "contrast", "highlights", "shadows", "whites", "blacks", "saturation", "vibrance",
              "temp", "tint", "clarity", "fade", "vignette", "grain", "sharpen"):
        ap.add_argument(f"--{k}", type=float)
    ap.add_argument("--lut", help="apply a .cube file")
    ap.add_argument("--export-cube", help="also write the colour settings as a .cube LUT")
    ap.add_argument("--list-looks", action="store_true")
    a = ap.parse_args()
    if a.list_looks:
        print(json.dumps(LOOKS, indent=1))
        return

    p = {}
    img = icc = None
    if a.input:
        img, icc = load(a.input)
        if a.auto:
            p.update(auto_params(img))
    for k in ("exposure", "contrast", "highlights", "shadows", "whites", "blacks", "saturation", "vibrance",
              "temp", "tint", "clarity", "fade", "vignette", "grain", "sharpen"):
        v = getattr(a, k)
        if v is not None:
            p[k] = v
    if a.look:
        p["look"], p["strength"] = a.look, a.strength
    res = {"ok": True, "settings": {k: round(v, 2) if isinstance(v, float) else v for k, v in p.items()}}
    if a.export_cube:
        res["cube"] = export_cube(p, a.export_cube)
    if img is not None:
        x = img.astype(np.float32) / 255
        if a.lut:
            x = apply_lut_file(x, a.lut)
        x = pointwise(x, p)
        out = spatial((x * 255 + 0.5).astype(np.uint8), p)
        path = a.output or out_name(a.input, a.look or ("auto" if a.auto else "color"))
        res["output"] = save(out, path, icc)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
