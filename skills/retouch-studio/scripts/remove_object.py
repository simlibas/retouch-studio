#!/usr/bin/env python3
"""Remove objects, people, text, wires or spots and fill the hole naturally (LaMa inpainting),
like Photoshop's content-aware fill.

Mark what to remove in any of these ways (they can be combined, and repeated):
  --box x,y,w,h            rectangle in image pixels
  --poly "x1,y1 x2,y2 ..."  polygon outline in image pixels
  --mask mask.png          white = remove (same size as the photo)

  python remove_object.py in.jpg --box 820,410,160,300 -o out.jpg
  python remove_object.py in.jpg --mask m.png --grow 12 --debug
"""
import argparse
import json

import cv2
import numpy as np

from common import feather, load, log, model_path, out_name, save

SIZE = 512


def build_mask(shape, boxes, polys, mask_files):
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for b in boxes or []:
        x, y, bw, bh = [int(float(v)) for v in b.split(",")]
        m[max(0, y):y + bh, max(0, x):x + bw] = 255
    for p in polys or []:
        pts = np.array([[float(v) for v in q.split(",")] for q in p.split()], np.int32)
        cv2.fillPoly(m, [pts], 255)
    for f in mask_files or []:
        mm = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if mm.shape != (h, w):
            mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
        m = np.maximum(m, (mm > 127).astype(np.uint8) * 255)
    return m


def inpaint_region(sess, img, mask, box):
    x0, y0, x1, y1 = box
    crop = img[y0:y1, x0:x1]
    cm = mask[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    a = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA if max(ch, cw) > SIZE else cv2.INTER_CUBIC)
    mk = cv2.resize(cm, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    mk = (mk > 0).astype(np.float32)
    inp = a.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {"image": inp, "mask": mk[None, None]})[0][0]
    out = out.transpose(1, 2, 0)
    if out.max() <= 1.5:   # some exports return 0..1
        out = out * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.resize(out, (cw, ch), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--box", action="append")
    ap.add_argument("--poly", action="append")
    ap.add_argument("--mask", action="append")
    ap.add_argument("--grow", type=int, default=None, help="grow the mark by N px to cover edges and shadows")
    ap.add_argument("--debug", action="store_true", help="save the mask overlay too")
    a = ap.parse_args()

    img, icc = load(a.input)
    h, w = img.shape[:2]
    mask = build_mask(img.shape, a.box, a.poly, a.mask)
    if not mask.any():
        raise SystemExit("nothing marked: give --box, --poly or --mask")
    grow = a.grow if a.grow is not None else max(4, int(max(h, w) * 0.006))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=grow)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(model_path("lama_fp32.onnx"), so, providers=["CPUExecutionProvider"])

    out = img.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    regions = []
    for i in range(1, n):
        x, y, bw, bh = stats[i, :4]
        # context window: ~3x the hole, at least 512 px when the photo allows, square
        side = int(max(bw, bh) * 3)
        side = max(side, min(SIZE, max(h, w)))
        side = min(side, max(h, w))
        cx, cy = x + bw / 2, y + bh / 2
        x0 = int(np.clip(cx - side / 2, 0, max(0, w - side)))
        y0 = int(np.clip(cy - side / 2, 0, max(0, h - side)))
        x1, y1 = min(w, x0 + side), min(h, y0 + side)
        comp = (labels == i).astype(np.uint8) * 255
        filled = inpaint_region(sess, out, comp, (x0, y0, x1, y1))
        alpha = feather((comp[y0:y1, x0:x1] > 0).astype(np.float32), max(2, grow // 2))
        alpha = np.maximum(alpha, (comp[y0:y1, x0:x1] > 0) * 1.0)
        region = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(region * (1 - alpha[..., None]) + filled * alpha[..., None], 0, 255).astype(np.uint8)
        regions.append([int(x0), int(y0), int(x1), int(y1)])

    path = a.output or out_name(a.input, "clean")
    save(out, path, icc)
    res = {"ok": True, "output": path, "regions": regions,
           "note": "if a large hole looks soft, remove it in two smaller passes"}
    if a.debug:
        ov = img.copy()
        ov[mask > 0] = (ov[mask > 0] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
        res["debug"] = save(ov, out_name(path, "mask", ".jpg"))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
