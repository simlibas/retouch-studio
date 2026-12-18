#!/usr/bin/env python3
"""Background tools: cut out (transparent PNG), replace with a colour or another photo,
or blur it like a portrait-mode lens.

  python background.py in.jpg --remove                      -> in_cutout.png
  python background.py in.jpg --color "#f2efe9"
  python background.py in.jpg --image beach.jpg
  python background.py in.jpg --blur 0.6                    (0-1, lens strength)
  python background.py in.jpg --remove --model isnet-general-use   (objects, products)

Models (rembg, downloaded once): u2net_human_seg (people, default when a face is found),
isnet-general-use (anything), birefnet-portrait (best hair edges, ~900 MB, slow on CPU).
"""
import argparse
import json

import cv2
import numpy as np

from common import Faces, load, log, out_name, save


def subject_alpha(img, model):
    from rembg import new_session, remove
    sess = new_session(model)
    h, w = img.shape[:2]
    m = remove(img, session=sess, only_mask=True, post_process_mask=False)
    m = np.array(m).astype(np.float32) / 255.0
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    # refine edges against the photo itself (keeps hair strands)
    try:
        r = max(4, int(max(h, w) * 0.004))
        m = cv2.ximgproc.guidedFilter(img.astype(np.float32) / 255.0, m, r, 1e-4)
    except AttributeError:
        pass
    m = np.clip((m - 0.04) / 0.92, 0, 1)
    return m


def decontaminate(img, alpha, bg_estimate):
    """Remove the old background's colour from semi-transparent edge pixels."""
    a = np.clip(alpha, 0.05, 1)[..., None]
    fg = (img.astype(np.float32) - (1 - a) * bg_estimate) / a
    edge = ((alpha > 0.02) & (alpha < 0.98))[..., None]
    return np.where(edge, np.clip(fg, 0, 255), img.astype(np.float32))


def normalized_blur(img, weight, sigma):
    """Blur only background pixels so the subject's colours do not bleed into the blur."""
    wgt = weight[..., None]
    num = cv2.GaussianBlur(img.astype(np.float32) * wgt, (0, 0), sigma)
    den = cv2.GaussianBlur(wgt, (0, 0), sigma)
    den = den[..., None] if den.ndim == 2 else den
    return num / np.maximum(den, 1e-3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--remove", action="store_true", help="transparent PNG cut-out")
    g.add_argument("--color", help="new background colour, #rrggbb")
    g.add_argument("--image", help="new background photo (filled and centred)")
    g.add_argument("--blur", type=float, help="portrait-mode background blur 0-1")
    g.add_argument("--mask-only", action="store_true", help="save the subject mask (white = subject)")
    ap.add_argument("--model", help="rembg model name (see above)")
    a = ap.parse_args()

    img, icc = load(a.input)
    h, w = img.shape[:2]
    model = a.model
    if not model:
        try:
            model = "u2net_human_seg" if len(Faces(img, max_faces=1)) else "isnet-general-use"
        except Exception:
            model = "isnet-general-use"
    log(f"model: {model}")
    alpha = subject_alpha(img, model)

    bg_est = normalized_blur(img, 1 - alpha, max(h, w) * 0.01)
    if a.remove:
        fg = decontaminate(img, alpha, bg_est)
        rgba = np.dstack([fg.astype(np.uint8), (alpha * 255).astype(np.uint8)])
        path = a.output or out_name(a.input, "cutout", ".png")
        if not path.lower().endswith(".png"):
            path += ".png"
        save(rgba, path)
    elif a.mask_only:
        path = a.output or out_name(a.input, "mask", ".png")
        save((alpha * 255).astype(np.uint8), path)
    else:
        if a.color:
            c = a.color.lstrip("#")
            new_bg = np.full_like(img, [int(c[i:i + 2], 16) for i in (0, 2, 4)]).astype(np.float32)
        elif a.image:
            bg, _ = load(a.image)
            s = max(w / bg.shape[1], h / bg.shape[0])
            bg = cv2.resize(bg, (int(bg.shape[1] * s + 1), int(bg.shape[0] * s + 1)), interpolation=cv2.INTER_AREA)
            y0, x0 = (bg.shape[0] - h) // 2, (bg.shape[1] - w) // 2
            new_bg = bg[y0:y0 + h, x0:x0 + w].astype(np.float32)
        else:
            sigma = max(1.0, max(h, w) * 0.03 * max(0.05, min(a.blur, 1.0)))
            new_bg = normalized_blur(img, 1 - alpha ** 0.5, sigma)
        fg = decontaminate(img, alpha, bg_est)
        A = alpha[..., None]
        out = np.clip(fg * A + new_bg * (1 - A), 0, 255).astype(np.uint8)
        suffix = "bgblur" if a.blur is not None else "newbg"
        path = a.output or out_name(a.input, suffix)
        save(out, path, icc)
    print(json.dumps({"ok": True, "output": path, "model": model}))


if __name__ == "__main__":
    main()
