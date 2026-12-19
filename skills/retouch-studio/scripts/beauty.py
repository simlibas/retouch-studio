#!/usr/bin/env python3
"""Portrait beauty retouch: skin smoothing, blemish removal, under-eye concealing,
eye and teeth brightening, mascara (fuller lashes), glow and highlight, and digital makeup
(lips with gloss, blush, eyeshadow, eyeliner, brows).

Every effect follows the face's own landmarks, keeps the skin's light, shadow and texture,
and never reshapes the face.

Examples
  python beauty.py in.jpg --preset natural
  python beauty.py in.jpg --preset filter                  # phone beauty-filter look, natural
  python beauty.py in.jpg --preset groom                   # men: no makeup, beard and stubble kept
  python beauty.py in.jpg --preset soft --lips coral:0.4 -o out.jpg
  python beauty.py in.jpg --preset none --mascara 0.8      # lashes only
  python beauty.py in.jpg --smooth 0.4 --undereye 0.8 --debug
"""
import argparse
import json

import cv2
import numpy as np

from common import (FACE_OVAL, Faces, L_BROW, L_BROW_LOWER, L_CHEEK, L_EYE, L_EYE_LOWER, L_EYE_UPPER, LIPS_INNER,
                    LIPS_OUTER, R_BROW, R_BROW_LOWER, R_CHEEK, R_EYE, R_EYE_LOWER, R_EYE_UPPER, blend,
                    face_box, face_size, feather, load, log, out_name, poly_mask, save, skin_mask)

COLORS = {
    # lips
    "nude": (176, 112, 100), "rose": (186, 86, 104), "coral": (226, 104, 86), "red": (178, 22, 38),
    "berry": (128, 28, 66), "plum": (104, 36, 74), "pink": (222, 110, 140),
    # blush
    "peach": (240, 150, 124), "softpink": (232, 128, 140), "bronze": (176, 108, 74),
    # eyeshadow
    "brown": (118, 80, 60), "taupe": (128, 108, 98), "smoky": (58, 52, 58), "gold": (196, 150, 82),
    "mauve": (150, 100, 120),
    # liner / brows
    "black": (22, 18, 20), "darkbrown": (58, 40, 32),
}

PRESETS = {
    # clean-up only: looks like a good day, not like an edit
    "natural": dict(smooth=0.4, blemish=True, undereye=0.6, eyes=0.35, teeth=0.3,
                    mascara=0.3, glow=0.12, sharpen=0.35),
    # the phone beauty-filter look: even glowing skin, defined lashes, tinted glossy lips
    "filter": dict(smooth=0.5, blemish=True, undereye=0.75, eyes=0.45, teeth=0.35,
                   mascara=0.7, liner=("black", 0.3), lips=("own", 0.55), gloss=0.6,
                   blush=("peach", 0.2), shadow=("taupe", 0.15), highlight=0.35, glow=0.3,
                   brows=("darkbrown", 0.2), sharpen=0.5),
    "soft": dict(smooth=0.5, blemish=True, undereye=0.7, eyes=0.4, teeth=0.3,
                 mascara=0.6, liner=("darkbrown", 0.35), lips=("rose", 0.35), gloss=0.5,
                 blush=("peach", 0.2), shadow=("brown", 0.25), highlight=0.25, glow=0.2,
                 brows=("darkbrown", 0.2), sharpen=0.45),
    "glam": dict(smooth=0.55, blemish=True, undereye=0.8, eyes=0.45, teeth=0.4,
                 mascara=0.9, liner=("black", 0.7), wing=True, lips=("berry", 0.5), gloss=0.4,
                 blush=("softpink", 0.25), shadow=("bronze", 0.4), highlight=0.4, glow=0.25,
                 brows=("darkbrown", 0.3), sharpen=0.5),
    "bold-red": dict(smooth=0.5, blemish=True, undereye=0.75, eyes=0.4, teeth=0.45,
                     mascara=0.85, liner=("black", 0.8), wing=True, lips=("red", 0.65), gloss=0.3,
                     blush=("peach", 0.12), shadow=("taupe", 0.2), highlight=0.3, glow=0.2,
                     brows=("darkbrown", 0.3), sharpen=0.5),
    # men / anyone who wants no makeup: clean-up only, beard and stubble left as they are
    "groom": dict(smooth=0.3, blemish=True, undereye=0.55, eyes=0.3, teeth=0.3,
                  sharpen=0.3, beard=True),
    "none": dict(),
}


def color(spec):
    if isinstance(spec, (tuple, list)) and len(spec) == 3:
        return tuple(int(c) for c in spec)
    s = str(spec).lower()
    if s.startswith("#") and len(s) == 7:
        return tuple(int(s[i:i + 2], 16) for i in (1, 3, 5))
    if s not in COLORS:
        raise SystemExit(f"unknown colour '{spec}'. Use #rrggbb or one of: {', '.join(COLORS)}")
    return COLORS[s]


def to_lab(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def from_lab(lab):
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def rgb_lab(c):
    return to_lab(np.uint8([[c]]))[0, 0]


# ------------------------------------------------------------------ skin

def remove_blemishes(img, mask, s):
    """Inpaint small dark spots (pimples, marks) inside the skin mask."""
    L = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0]
    k = max(5, int(s * 0.14) | 1)
    bg = cv2.medianBlur(L, k)
    diff = bg.astype(np.int16) - L.astype(np.int16)
    spots = ((diff > 13) & (mask > 0.7)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(spots, 8)
    min_area = max(4, (s * 0.012) ** 2)
    max_area = (s * 0.06) ** 2 * 3.14
    keep = np.zeros_like(spots)
    found = 0
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        round_enough = max(bw, bh) <= 2.2 * min(bw, bh) and a >= 0.45 * bw * bh   # spots, not wrinkles
        if min_area <= a <= max_area and round_enough:
            keep[lab == i] = 1
            found += 1
    if found:
        keep = cv2.dilate(keep, np.ones((3, 3), np.uint8), iterations=max(1, int(s * 0.012)))
        img = cv2.inpaint(img, keep * 255, max(2, int(s * 0.03)), cv2.INPAINT_TELEA)
    return img, found


def smooth_skin(img, mask, s, amount):
    """Three-band frequency separation that never touches the face's shape.

    form    (large scale)  light and shadow that make the nose, cheekbones, jaw: kept as is
    mid     (middle scale) blotches, redness, uneven patches: softened, but only where they are
                           faint; strong mid-band contrast (nose sides, nostrils, smile lines,
                           shadows) is structure and is kept
    texture (fine scale)   pores and skin grain: mostly kept so skin still looks like skin
    """
    f = img.astype(np.float32) / 255.0
    fine_sigma = max(0.8, s * 0.012)
    form_sigma = max(3.0, s * 0.05)
    blur_fine = cv2.GaussianBlur(f, (0, 0), fine_sigma)
    form = cv2.GaussianBlur(f, (0, 0), form_sigma)
    texture = f - blur_fine
    mid = blur_fine - form
    # how "structural" the mid band is here, from its luminance amplitude (smoothed a little)
    amp = np.abs(mid @ np.array([0.299, 0.587, 0.114], np.float32))
    amp = cv2.GaussianBlur(amp, (0, 0), fine_sigma * 2)
    t = np.clip((amp - 0.012) / 0.03, 0, 1)
    faint = 1 - t * t * (3 - 2 * t)                      # 1 = blotch, 0 = structure
    k = (0.8 * amount * faint)[..., None]
    out = form + mid * (1 - k) + texture * (1 - 0.45 * amount)
    a = mask[..., None]
    out = f + a * (out - f)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def beard_mask(img, lm, skin, s):
    """Beard, moustache and stubble on the lower face, so skin effects can leave facial hair alone.

    Hair is found against the person's own cheek skin: lower-face areas with much more fine texture
    than the cheek (relative to their brightness, so shade and sun read the same) and a more muted
    colour are hair.
    Soft-edged; 1 = hair, 0 = skin.
    """
    h, w = img.shape[:2]
    L = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    Ls = cv2.GaussianBlur(L, (0, 0), max(1.0, s * 0.02))
    hp = L - Ls
    energy = np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), max(1.5, s * 0.04)))
    ref = np.zeros((h, w), np.uint8)
    for c in (R_CHEEK, L_CHEEK):
        cv2.circle(ref, tuple(np.round(lm[c]).astype(int)), max(3, int(s * 0.15)), 1, -1)
    ref &= (skin > 0.5).astype(np.uint8)
    if ref.sum() < 20:
        return np.zeros((h, w), np.float32)
    # texture contrast relative to brightness, so a face half in shade reads the same as one in sun
    rel = energy / np.maximum(Ls, 20.0)
    ref_r = float(np.median(rel[ref > 0]))
    # lower face: from just under the nose (moustache) down; nothing above can be beard
    top = float(lm[2][1]) - s * 0.05
    zone = np.zeros((h, w), np.float32)
    zone[int(max(0, top)):] = 1
    zone = feather(zone, s * 0.08) * (skin > 0.05)
    # skin, even in shadow, is smooth; hair is grainy: short hairs and pores-with-stubble give
    # much more fine contrast than the same person's cheek
    # and hair mutes the skin's colour (dark hairs over skin read greyer), which shadow and smile
    # creases on bare skin do not
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    sat = cv2.GaussianBlur(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128), (0, 0), max(1.5, s * 0.04))
    ref_sat = float(np.median(sat[ref > 0]))
    muted = sat < ref_sat * 0.9
    hair = ((rel > ref_r * 1.7 + 0.004) & muted & (zone > 0.5)).astype(np.uint8)
    k = max(3, int(s * 0.06) | 1)
    hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hair, 8)
    keep = np.zeros_like(hair)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= (s * 0.15) ** 2:
            keep[lab == i] = 1
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8), iterations=max(1, int(s * 0.03)))
    return feather(keep, s * 0.05) * zone


def under_eye(img, lm, s, amount):
    """Lift dark circles toward the cheek's tone while keeping texture."""
    h, w = img.shape[:2]
    lab = to_lab(img)
    low = cv2.GaussianBlur(lab, (0, 0), s * 0.06)
    total = np.zeros((h, w), np.float32)
    for lower, cheek in ((R_EYE_LOWER, R_CHEEK), (L_EYE_LOWER, L_CHEEK)):
        P = lm[lower]
        ew = float(np.linalg.norm(P[0] - P[-1]))
        t = np.linspace(0, 1, len(P))
        bulge = np.sin(np.pi * t) ** 0.7 * 0.9 + 0.1
        top = P + np.array([0, ew * 0.08])
        bottom = P + np.stack([np.zeros_like(t), ew * 0.55 * bulge], 1)
        m = poly_mask(img.shape, np.vstack([top, bottom[::-1]]))
        # fade out toward the cheek so no edge is left at the bottom
        ys = np.arange(h, dtype=np.float32)[:, None]
        lid_y = float(P[:, 1].mean())
        fade = np.clip(1 - (ys - lid_y - ew * 0.12) / (ew * 0.45), 0, 1) ** 1.3
        m = m * fade
        soft = feather(m, ew * 0.2)
        total = np.maximum(total, soft)
        # reference tone: a disc on the cheek apple
        ref_mask = np.zeros((h, w), np.uint8)
        cv2.circle(ref_mask, tuple(np.round(lm[cheek]).astype(int)), max(3, int(ew * 0.18)), 1, -1)
        ref = lab[ref_mask > 0].mean(0)
        dL = np.clip(ref[0] - low[..., 0], 0, 40)            # only ever brighten
        dA = ref[1] - low[..., 1]
        dB = ref[2] - low[..., 2]
        a = soft * amount
        lab[..., 0] += a * dL * 0.9
        lab[..., 1] += a * dA * 0.6
        lab[..., 2] += a * dB * 0.6
    return from_lab(lab), total


def brighten_eyes(img, lm, s, amount):
    out = img.copy()
    for idx in (R_EYE, L_EYE):
        m = feather(poly_mask(img.shape, lm[idx]), s * 0.01)
        lab = to_lab(out)
        L, A = lab[..., 0], lab[..., 1]
        sclera = ((L > np.percentile(L[m > 0.5], 55)) if (m > 0.5).any() else np.zeros_like(L, bool))
        sm = m * sclera * amount
        lab[..., 0] += sm * 14
        lab[..., 1] += sm * (128 - A) * 0.5                    # take redness out of the whites
        out = from_lab(lab)
        blur = cv2.GaussianBlur(out, (0, 0), max(1.0, s * 0.012))
        sharp = cv2.addWeighted(out, 1 + 0.8 * amount, blur, -0.8 * amount, 0)
        out = blend(out, sharp, m)
    return out


def whiten_teeth(img, lm, s, amount):
    m = poly_mask(img.shape, lm[LIPS_INNER])
    if m.sum() < 20:
        return img
    lab = to_lab(img)
    L, B = lab[..., 0], lab[..., 2]
    chroma = np.hypot(lab[..., 1] - 128, B - 128)
    teeth = (L > 110) & (chroma < 40) & (m > 0.5)
    tm = feather(teeth.astype(np.float32) * m, s * 0.01) * amount
    lab[..., 2] -= tm * np.clip(B - 128, 0, None) * 0.7      # remove yellow
    lab[..., 0] += tm * 10
    return from_lab(lab)


# ------------------------------------------------------------------ makeup
# Every layer is low-opacity colour that keeps the skin's own light, shadow and texture,
# the way real makeup (and good phone beauty filters) look. Nothing is painted flat.

CHEEKBONE = {"r": 123, "l": 352}
TEMPLE = {"r": 127, "l": 356}
NOSE_BRIDGE = [168, 6, 197, 195]
CUPIDS_BOW, CHIN_TOP, CHIN_BOTTOM, LIP_BOTTOM = 0, 199, 152, 17


def _lip_mask(img, lm, s):
    outer = poly_mask(img.shape, lm[LIPS_OUTER])
    inner = poly_mask(img.shape, lm[LIPS_INNER])
    m = np.clip(outer - inner, 0, 1)
    m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=max(1, int(s * 0.006)))
    return feather(m, s * 0.014)


def lipstick(img, lm, s, col, amount, gloss=0.5):
    """col 'own' = enhance the lips' natural colour (tint), otherwise shift toward a shade."""
    m = _lip_mask(img, lm, s)
    lab = to_lab(img)
    region = m > 0.4
    if not region.any():
        return img, m
    mean = lab[region].mean(0)
    a = m * amount
    if col == "own":
        lab[..., 1] += a * (lab[..., 1] - 128) * 0.45
        lab[..., 2] += a * (lab[..., 2] - 128) * 0.25
        lab[..., 0] -= a * 4
    else:
        t = rgb_lab(color(col))
        # move the lips' average to the shade but keep every highlight, crease and line
        lab[..., 0] += a * (t[0] - mean[0]) * 0.45
        lab[..., 1] += a * (t[1] - mean[1]) * 0.9
        lab[..., 2] += a * (t[2] - mean[2]) * 0.9
    if gloss > 0:
        L = lab[..., 0]
        p80, p97 = np.percentile(L[region], [80, 97])
        hl = np.clip((L - p80) / max(p97 - p80, 1), 0, 1) * m
        hl = cv2.GaussianBlur(hl, (0, 0), max(0.6, s * 0.006))
        lab[..., 0] += hl * gloss * 18
        lab[..., 1] -= hl * gloss * (lab[..., 1] - 128) * 0.3
    return from_lab(lab), m


def _ellipse_mask(shape, center, axes, angle):
    m = np.zeros(shape[:2], np.float32)
    cv2.ellipse(m, tuple(np.round(center).astype(int)), tuple(max(1, int(v)) for v in axes),
                float(angle), 0, 360, 1.0, -1, cv2.LINE_AA)
    return m


def blush(img, lm, s, col, amount, skin):
    """Soft diffused colour on the cheekbone, swept toward the temple (not a round dot)."""
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.float32)
    for side, apple in (("r", R_CHEEK), ("l", L_CHEEK)):
        c = lm[apple] * 0.55 + lm[CHEEKBONE[side]] * 0.45
        d = lm[TEMPLE[side]] - c
        ang = np.degrees(np.arctan2(d[1], d[0]))
        m = np.maximum(m, _ellipse_mask(img.shape, c, (s * 0.36, s * 0.2), ang))
    m = feather(m, s * 0.3) * skin * amount
    lab = to_lab(img)
    t = rgb_lab(color(col))
    reg = m > 0.05
    mean = lab[reg].mean(0) if reg.any() else np.array([150, 140, 140])
    lab[..., 1] += m * (t[1] - mean[1]) * 0.55
    lab[..., 2] += m * (t[2] - mean[2]) * 0.35
    lab[..., 0] -= m * 2
    return from_lab(lab), m


def highlight(img, lm, s, amount, skin):
    """Glow where light naturally hits: cheekbone tops, nose bridge, cupid's bow, chin."""
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.float32)
    for side, eye_outer in (("r", 33), ("l", 263)):
        c = lm[CHEEKBONE[side]] * 0.6 + lm[eye_outer] * 0.4
        d = lm[TEMPLE[side]] - c
        m = np.maximum(m, _ellipse_mask(img.shape, c, (s * 0.2, s * 0.08), np.degrees(np.arctan2(d[1], d[0]))))
    bridge = lm[NOSE_BRIDGE]
    cv2.polylines(m, [np.round(bridge).astype(np.int32)], False, 0.8, max(1, int(s * 0.05)), cv2.LINE_AA)
    cv2.circle(m, tuple(np.round(lm[CUPIDS_BOW] + np.array([0, -s * 0.06])).astype(int)),
               max(1, int(s * 0.04)), 0.6, -1, cv2.LINE_AA)
    chin = lm[CHIN_BOTTOM] * 0.6 + lm[LIP_BOTTOM] * 0.4
    cv2.circle(m, tuple(np.round(chin).astype(int)), max(1, int(s * 0.08)), 0.5, -1, cv2.LINE_AA)
    m = feather(m, s * 0.1) * skin * amount
    lab = to_lab(img)
    L = lab[..., 0]
    lab[..., 0] = L + m * (255 - L) * 0.22                    # screen-like lift, never clips
    lab[..., 1] -= m * (lab[..., 1] - 128) * 0.15
    lab[..., 2] -= m * (lab[..., 2] - 132) * 0.1
    return from_lab(lab), m


def glow(img, lm, s, amount):
    """Soft bloom from the face's own highlights: the dewy 'filter' look, kept subtle."""
    face = feather(poly_mask(img.shape, lm[FACE_OVAL]), s * 0.25)
    f = img.astype(np.float32) / 255
    L = f @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = np.percentile(L[face > 0.5], [55, 98]) if (face > 0.5).any() else (0.6, 0.95)
    hl = np.clip((L - lo) / max(hi - lo, 1e-3), 0, 1)[..., None]
    bloom = cv2.GaussianBlur(f * hl, (0, 0), s * 0.09)
    k = (face * amount * 0.55)[..., None]
    out = 1 - (1 - f) * (1 - bloom * k)                        # screen blend
    warm = np.array([1.012, 1.0, 0.985], np.float32)
    out = out * (1 + (warm - 1) * k / 0.55)
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def _resample(pts, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])], 1)


def eyeshadow(img, lm, s, col, amount):
    """Sheer wash on the lid, deepest at the lash line, fading before the brow."""
    h, w = img.shape[:2]
    total = np.zeros((h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    for upper, brow_low, eye in ((R_EYE_UPPER, R_BROW_LOWER, R_EYE), (L_EYE_UPPER, L_BROW_LOWER, L_EYE)):
        lid = lm[upper]
        b = _resample(lm[brow_low], len(lid))
        top = lid + (b - lid) * 0.5
        ew = float(np.linalg.norm(lid[0] - lid[-1]))
        m = poly_mask(img.shape, np.vstack([lid, top[::-1]]))
        m = np.clip(m - poly_mask(img.shape, lm[eye]), 0, 1)
        lid_y = np.interp(xs, *np.array(sorted(zip(lid[:, 0], lid[:, 1]))).T)
        top_y = np.interp(xs, *np.array(sorted(zip(top[:, 0], top[:, 1]))).T)
        grad = np.clip((ys - top_y) / np.maximum(lid_y - top_y, 1), 0, 1) ** 1.5
        total = np.maximum(total, feather(m * (0.2 + 0.8 * grad), ew * 0.14))
    a = total * amount
    lab = to_lab(img)
    t = rgb_lab(color(col))
    reg = total > 0.2
    mean = lab[reg].mean(0) if reg.any() else t
    lab[..., 1] += a * (t[1] - mean[1]) * 0.7
    lab[..., 2] += a * (t[2] - mean[2]) * 0.7
    lab[..., 0] += a * np.minimum(t[0] - lab[..., 0], 0) * 0.35   # only ever deepen
    return from_lab(lab), total


def _upper_lid_geometry(lm, upper, eye):
    lid = _resample(lm[upper], 32)                   # outer corner -> inner corner
    ew = float(np.linalg.norm(lid[0] - lid[-1]))
    centre = lm[eye].mean(0)
    tang = np.gradient(lid, axis=0)
    nrm = np.stack([tang[:, 1], -tang[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6
    flip = np.sum((lid - centre) * nrm, 1) < 0       # point away from the eye
    nrm[flip] *= -1
    return lid, ew, nrm


def eyeliner(img, lm, s, col, amount, wing=False):
    """Thin line hugging the lash line (tightline); optional short wing. Soft, never a stripe."""
    h, w = img.shape[:2]
    sc = 4 if h * w < 6e6 else 1
    canvas = np.zeros((h * sc, w * sc), np.uint8)
    for upper, eye in ((R_EYE_UPPER, R_EYE), (L_EYE_UPPER, L_EYE)):
        lid, ew, nrm = _upper_lid_geometry(lm, upper, eye)
        lid = lid + nrm * ew * 0.008
        thick = (0.012 + 0.022 * np.linspace(1, 0, len(lid)) ** 1.5) * ew
        pts, th = lid, thick
        if wing:
            d = lid[0] - lid[4]
            d = d / (np.linalg.norm(d) + 1e-6)
            up = d * 0.92 + np.array([0, -0.4])
            up = up / (np.linalg.norm(up) + 1e-6)
            wpts = np.array([lid[0] + up * ew * t for t in (0.05, 0.1, 0.15, 0.2)])
            pts = np.vstack([wpts[::-1], lid])
            th = np.r_[np.array([0.006, 0.014, 0.022, 0.03]) * ew, thick]
        for i in range(len(pts) - 1):
            cv2.line(canvas, tuple(np.round(pts[i] * sc).astype(int)), tuple(np.round(pts[i + 1] * sc).astype(int)),
                     255, max(1, int(round(th[i] * sc))), cv2.LINE_AA)
    m = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 if sc > 1 \
        else canvas.astype(np.float32) / 255
    core = cv2.GaussianBlur(m, (0, 0), max(0.5, s * 0.0035))
    smudge = cv2.GaussianBlur(m, (0, 0), max(1.0, s * 0.02))
    mm = np.clip(core * 0.75 + smudge * 0.45, 0, 1) * amount
    lab = to_lab(img)
    t = rgb_lab(color(col))
    lab[..., 0] += mm * np.minimum(t[0] - lab[..., 0], 0) * 0.85
    lab[..., 1] += mm * (t[1] - lab[..., 1]) * 0.6
    lab[..., 2] += mm * (t[2] - lab[..., 2]) * 0.6
    return from_lab(lab), mm


def _bezier(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def mascara(img, lm, s, amount):
    """Fuller, longer lashes, the way beauty filters do it: fine tapered strands that follow the
    lid, sweep outward toward the outer corner and curl up, blended over the real lashes,
    plus darker lash roots. Lower lashes get a few short, faint strands."""
    h, w = img.shape[:2]
    sc = 4 if h * w < 6e6 else 2
    canvas = np.zeros((h * sc, w * sc), np.float32)
    rng = np.random.default_rng(7)
    up = np.array([0.0, -1.0])
    for upper, lower, eye in ((R_EYE_UPPER, R_EYE_LOWER, R_EYE), (L_EYE_UPPER, L_EYE_LOWER, L_EYE)):
        lid, ew, nrm = _upper_lid_geometry(lm, upper, eye)
        if ew < 30:                       # too small to draw lashes convincingly
            continue
        outward = lid[0] - lid[-1]
        outward /= np.linalg.norm(outward) + 1e-6
        count = int(np.clip(ew * 0.7, 20, 55))
        length_scale = 0.6 + 0.6 * amount
        for i in range(count):
            t = (i + rng.uniform(0.1, 0.9)) / count        # 0 = outer corner, 1 = inner corner
            if t > 0.93:
                continue
            k = t * (len(lid) - 1)
            j = int(k)
            f = k - j
            j2 = min(j + 1, len(lid) - 1)
            base = lid[j] * (1 - f) + lid[j2] * f
            n = nrm[j] * (1 - f) + nrm[j2] * f
            n /= np.linalg.norm(n) + 1e-6
            sweep = 0.95 * (1 - t) ** 1.6 + 0.05
            d = n + outward * sweep
            d /= np.linalg.norm(d) + 1e-6
            jit = np.radians(rng.normal(0, 6))
            d = np.array([d[0] * np.cos(jit) - d[1] * np.sin(jit), d[0] * np.sin(jit) + d[1] * np.cos(jit)])
            profile = np.exp(-((t - 0.25) / 0.32) ** 2)        # longest on the outer third
            length = ew * (0.07 + 0.1 * profile)
            length *= rng.uniform(0.8, 1.12) * length_scale
            tip_dir = d * 0.75 + up * 0.45
            tip_dir /= np.linalg.norm(tip_dir) + 1e-6
            base = base + n * ew * 0.004
            pts = _bezier(base, base + d * length * 0.55, base + tip_dir * length, 10)
            width = ew * rng.uniform(0.009, 0.014)
            alpha = rng.uniform(0.5, 0.95)
            for q in range(len(pts) - 1):
                taper = (1 - q / (len(pts) - 1)) ** 1.2
                cv2.line(canvas, tuple(np.round(pts[q] * sc).astype(int)),
                         tuple(np.round(pts[q + 1] * sc).astype(int)),
                         float(alpha * (0.5 + 0.5 * taper)), max(1, int(round(width * taper * sc))), cv2.LINE_AA)
        # lower lashes: short, sparse, faint
        low = _resample(lm[lower], 20)
        for i in range(int(count * 0.18)):
            t = rng.uniform(0.05, 0.6)                     # outer part only
            p = low[int(t * (len(low) - 1))] + np.array([0, ew * 0.01])
            d = np.array([0.0, 1.0]) + outward * (0.6 * (1 - t))
            d /= np.linalg.norm(d) + 1e-6
            length = ew * rng.uniform(0.02, 0.04) * length_scale
            q0, q1 = p * sc, (p + d * length) * sc
            cv2.line(canvas, tuple(np.round(q0).astype(int)), tuple(np.round(q1).astype(int)),
                     0.22, max(1, int(round(ew * 0.005 * sc))), cv2.LINE_AA)
        # lash roots: soft dark line along the lash line, so strands grow out of something
        cv2.polylines(canvas, [np.round(lid[1:-4] * sc).astype(np.int32)], False, 0.6,
                      max(1, int(ew * 0.02 * sc)), cv2.LINE_AA)
    m = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.GaussianBlur(m, (0, 0), max(0.35, s * 0.0015))
    a = np.clip(m * (0.45 + 0.5 * amount), 0, 1)
    lab = to_lab(img)
    lab[..., 0] += a * np.minimum(16.0 - lab[..., 0], 0) * 0.9      # darken only
    lab[..., 1] += a * (128 - lab[..., 1]) * 0.7
    lab[..., 2] += a * (128 - lab[..., 2]) * 0.7
    return from_lab(lab), a


def brows(img, lm, s, col, amount):
    """Fill and define brows using the existing hairs, not a solid shape."""
    m = np.zeros(img.shape[:2], np.float32)
    for idx in (R_BROW, L_BROW):
        m = np.maximum(m, poly_mask(img.shape, lm[idx]))
    m = feather(m, s * 0.025)
    lab = to_lab(img)
    L = lab[..., 0]
    inside = m > 0.5
    if inside.any():
        p40, p85 = np.percentile(L[inside], [40, 85])
        hair = np.clip((p85 - L) / max(p85 - p40, 1), 0, 1)
    else:
        hair = np.ones_like(L)
    a = m * (0.25 + 0.75 * hair) * amount
    t = rgb_lab(color(col))
    lab[..., 0] += a * np.minimum(t[0] - L, 0) * 0.35
    lab[..., 1] += a * (t[1] - lab[..., 1]) * 0.4
    lab[..., 2] += a * (t[2] - lab[..., 2]) * 0.4
    return from_lab(lab), m


def sharpen_features(img, lm, s, amount):
    """Crisp eyes, lashes, brows and lips against smooth skin: what makes retouching read as real."""
    m = np.zeros(img.shape[:2], np.float32)
    for idx in (R_EYE, L_EYE, R_BROW, L_BROW, LIPS_OUTER):
        m = np.maximum(m, poly_mask(img.shape, lm[idx]))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=max(1, int(s * 0.06)))
    m = feather(m, s * 0.05)
    blur = cv2.GaussianBlur(img, (0, 0), max(0.8, s * 0.007))
    sharp = cv2.addWeighted(img, 1 + amount, blur, -amount, 0)
    return blend(img, sharp, m)


# ------------------------------------------------------------------ driver

def parse_pair(v):
    if v is None:
        return None
    if ":" in v:
        c, a = v.rsplit(":", 1)
        return (c, float(a))
    return (v, 0.5)


def retouch_face(crop, lm, cfg, debug):
    s = face_size(lm)
    skin = skin_mask(lm, crop.shape)
    info = {}
    face_skin = skin                                     # makeup still places itself on the whole face
    if cfg.get("beard"):
        hair = beard_mask(crop, lm, skin, s)
        pct = float((hair * (face_skin > 0.5)).sum() / max(1.0, float((face_skin > 0.5).sum()))) * 100
        if pct > 5:
            # a face with real facial hair: stubble between the detected patches is too sparse to
            # find, so the whole lower face gets only a light touch and no spot removal
            lower = np.zeros(skin.shape, np.float32)
            lower[int(max(0, lm[2][1])):] = 1
            hair = np.maximum(hair, feather(lower, s * 0.1) * 0.7 * (skin > 0.05))
        skin = skin * (1 - hair)                         # smoothing and spot removal never touch facial hair
        debug["beard"] = hair
        info["beard_pct"] = round(pct, 1)
    if cfg.get("blemish"):
        crop, info["blemishes"] = remove_blemishes(crop, skin, s)
    if cfg.get("undereye", 0) > 0:
        crop, debug["undereye"] = under_eye(crop, lm, s, cfg["undereye"])
    if cfg.get("smooth", 0) > 0:
        crop = smooth_skin(crop, skin, s, cfg["smooth"])
        debug["skin"] = skin
    if cfg.get("eyes", 0) > 0:
        crop = brighten_eyes(crop, lm, s, cfg["eyes"])
    if cfg.get("teeth", 0) > 0:
        crop = whiten_teeth(crop, lm, s, cfg["teeth"])
    if cfg.get("shadow"):
        c, a = cfg["shadow"]
        crop, debug["shadow"] = eyeshadow(crop, lm, s, c, a)
    if cfg.get("blush"):
        c, a = cfg["blush"]
        crop, debug["blush"] = blush(crop, lm, s, c, a, face_skin)
    if cfg.get("highlight", 0) > 0:
        crop, debug["highlight"] = highlight(crop, lm, s, cfg["highlight"], face_skin)
    if cfg.get("brows"):
        c, a = cfg["brows"]
        crop, debug["brows"] = brows(crop, lm, s, c, a)
    if cfg.get("liner"):
        c, a = cfg["liner"]
        crop, debug["liner"] = eyeliner(crop, lm, s, c, a, wing=cfg.get("wing", False))
    if cfg.get("mascara", 0) > 0:
        crop, debug["mascara"] = mascara(crop, lm, s, cfg["mascara"])
    if cfg.get("lips"):
        c, a = cfg["lips"]
        crop, debug["lips"] = lipstick(crop, lm, s, c, a, gloss=cfg.get("gloss", 0.4))
    if cfg.get("glow", 0) > 0:
        crop = glow(crop, lm, s, cfg["glow"])
    if cfg.get("sharpen", 0) > 0:
        crop = sharpen_features(crop, lm, s, cfg["sharpen"])
    return crop, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--preset", default="natural", choices=PRESETS)
    ap.add_argument("--smooth", type=float, help="skin smoothing 0-1")
    ap.add_argument("--no-blemish", action="store_true", help="keep spots and marks")
    ap.add_argument("--undereye", type=float, help="dark-circle concealing 0-1")
    ap.add_argument("--eyes", type=float, help="eye brightening 0-1")
    ap.add_argument("--teeth", type=float, help="teeth whitening 0-1")
    ap.add_argument("--mascara", type=float, help="darker, fuller, longer lashes 0-1")
    ap.add_argument("--highlight", type=float, help="glow on cheekbones, nose bridge, cupid's bow 0-1")
    ap.add_argument("--glow", type=float, help="soft dewy bloom over the face 0-1")
    ap.add_argument("--gloss", type=float, help="lip shine 0-1 (with --lips)")
    ap.add_argument("--sharpen", type=float, help="crisp eyes, lashes, brows, lips 0-1")
    ap.add_argument("--wing", action=argparse.BooleanOptionalAction, help="winged eyeliner on/off")
    ap.add_argument("--keep-beard", action=argparse.BooleanOptionalAction,
                    help="leave beard, moustache and stubble untouched by smoothing (on in groom)")
    for k in ("lips", "blush", "shadow", "liner", "brows"):
        ap.add_argument(f"--{k}", help="colour:amount, e.g. rose:0.4 or #b03040:0.5 (lips also 'own'); 'off' to disable")
    ap.add_argument("--face", type=int, help="retouch only this face index (0 = largest)")
    ap.add_argument("--debug", action="store_true", help="also save a mask overlay to check placement")
    a = ap.parse_args()

    cfg = dict(PRESETS[a.preset])
    for k in ("smooth", "undereye", "eyes", "teeth", "mascara", "highlight", "glow", "gloss", "sharpen", "wing"):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    if a.no_blemish:
        cfg["blemish"] = False
    if a.keep_beard is not None:
        cfg["beard"] = a.keep_beard
    for k in ("lips", "blush", "shadow", "liner", "brows"):
        v = getattr(a, k)
        if v == "off":
            cfg.pop(k, None)
        elif v:
            cfg[k] = parse_pair(v)

    img, icc = load(a.input)
    faces = Faces(img)
    if not len(faces):
        raise SystemExit(json.dumps({"ok": False, "error": "no face found"}))
    order = sorted(range(len(faces)), key=lambda i: -face_size(faces.list[i]))
    targets = [order[a.face]] if a.face is not None else order
    out = img.copy()
    overlay = img.copy() if a.debug else None
    report = []
    for i in targets:
        lm = faces.list[i]
        x0, y0, x1, y1 = face_box(lm, img.shape)
        local = lm - np.array([x0, y0], np.float32)
        dbg = {}
        crop, info = retouch_face(out[y0:y1, x0:x1].copy(), local, cfg, dbg)
        out[y0:y1, x0:x1] = crop
        report.append({"face": order.index(i), "box": [x0, y0, x1, y1], **info})
        if a.debug:
            tints = {"skin": (0, 255, 0), "undereye": (0, 160, 255), "lips": (255, 0, 0), "blush": (255, 0, 255),
                     "shadow": (255, 200, 0), "liner": (0, 0, 0), "brows": (120, 60, 0),
                     "mascara": (0, 0, 120), "highlight": (255, 255, 0), "beard": (255, 80, 0)}
            region = overlay[y0:y1, x0:x1]
            for k, m in dbg.items():
                region[:] = blend(region, np.full_like(region, tints[k]), np.clip(m, 0, 1) * 0.45)
            for p in local:
                cv2.circle(region, tuple(np.round(p).astype(int)), 1, (255, 255, 255), -1)
    path = a.output or out_name(a.input, "retouched")
    save(out, path, icc)
    result = {"ok": True, "output": path, "faces": report, "settings": {k: v for k, v in cfg.items()}}
    if a.debug:
        result["debug"] = save(overlay, out_name(path, "masks", ".jpg"))
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
