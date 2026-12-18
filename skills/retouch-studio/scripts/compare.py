#!/usr/bin/env python3
"""Before/after sheet: side by side, optionally with a zoomed crop row.

  python compare.py before.jpg after.jpg -o compare.jpg
  python compare.py before.jpg after.jpg --zoom 300,330,420,300   (x,y,w,h on the original)
"""
import argparse
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import load, out_name


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    size = max(14, img.shape[1] // 22)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    pad = size // 2
    box = d.textbbox((0, 0), text, font=font)
    d.rectangle([0, 0, box[2] + pad * 2, box[3] + pad * 2], fill=(0, 0, 0))
    d.text((pad, pad), text, fill=(255, 255, 255), font=font)
    return np.array(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("-o", "--output")
    ap.add_argument("--zoom", help="x,y,w,h region (in before-image pixels) to show enlarged underneath")
    ap.add_argument("--labels", default="Before,After")
    ap.add_argument("--width", type=int, default=1600, help="sheet width")
    a = ap.parse_args()
    b, _ = load(a.before)
    f, _ = load(a.after)
    if f.shape[:2] != b.shape[:2]:
        f = cv2.resize(f, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
    lb, la = a.labels.split(",")
    half = a.width // 2
    sc = half / b.shape[1]
    rs = lambda x: cv2.resize(x, (half, int(x.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    rows = [np.hstack([label(rs(b), lb), label(rs(f), la)])]
    if a.zoom:
        x, y, w, h = [int(v) for v in a.zoom.split(",")]
        zb, zf = b[y:y + h, x:x + w], f[y:y + h, x:x + w]
        zs = half / w
        z = lambda c: cv2.resize(c, (half, int(h * zs)), interpolation=cv2.INTER_CUBIC)
        rows.append(np.hstack([z(zb), z(zf)]))
    sheet = np.vstack(rows)
    path = a.output or out_name(a.after, "compare", ".jpg")
    Image.fromarray(sheet).save(path, quality=92)
    print(json.dumps({"ok": True, "output": path}))


if __name__ == "__main__":
    main()
