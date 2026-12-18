#!/usr/bin/env python3
"""AI upscaling with Real-ESRGAN (general x4v3): sharper detail than plain resizing.

  python upscale.py in.jpg               -> 4x
  python upscale.py in.jpg --scale 2     -> 2x (runs 4x, then downsizes cleanly)
  python upscale.py in.jpg --max-side 4000

  python upscale.py face.jpg --mix 0.7   -> portraits: 70% AI detail, 30% plain resize (less "painted" skin)

CPU only: roughly 40 s per input megapixel; inputs over --limit MP are refused unless --force.
"""
import argparse
import json
import time

import cv2
import numpy as np

from common import load, log, model_path, out_name, save

TILE, PAD = 128, 12


def run(img, interp):
    inp = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    h, w = img.shape[:2]
    step = TILE - 2 * PAD
    ny, nx = -(-h // step), -(-w // step)
    src = cv2.copyMakeBorder(img, PAD, PAD + ny * step - h, PAD, PAD + nx * step - w,
                             cv2.BORDER_REFLECT_101).astype(np.float32) / 255
    out = np.zeros((ny * step * 4, nx * step * 4, 3), np.float32)
    for j in range(ny):
        for i in range(nx):
            y, x = j * step, i * step
            interp.set_tensor(inp["index"], np.ascontiguousarray(src[y:y + TILE, x:x + TILE])[None])
            interp.invoke()
            o = interp.get_tensor(out_d["index"])[0]
            if o.shape[0] == 3:
                o = o.transpose(1, 2, 0)
            out[y * 4:(y + step) * 4, x * 4:(x + step) * 4] = o[PAD * 4:(TILE - PAD) * 4, PAD * 4:(TILE - PAD) * 4]
    return np.clip(out[:h * 4, :w * 4] * 255, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--scale", type=float, default=4, help="2 to 4")
    ap.add_argument("--max-side", type=int, help="cap the longest side of the result")
    ap.add_argument("--mix", type=float, default=1.0, help="AI share 0-1; 0.6-0.8 keeps skin natural")
    ap.add_argument("--limit", type=float, default=1.5, help="max input megapixels without --force")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    img, icc = load(a.input)
    h, w = img.shape[:2]
    mp = h * w / 1e6
    tiles = int(np.ceil(h / (TILE - 2 * PAD)) * np.ceil(w / (TILE - 2 * PAD)))
    if mp > a.limit and not a.force:
        raise SystemExit(json.dumps({"ok": False, "error": f"input is {mp:.1f} MP ({tiles} tiles); "
                                     "crop or shrink it first, or pass --force", "tiles": tiles}))
    from ai_edge_litert.interpreter import Interpreter
    interp = Interpreter(model_path=model_path("realesr_general_x4v3.tflite"), num_threads=2)
    interp.allocate_tensors()
    log(f"{tiles} tiles ...")
    t = time.time()
    big = run(img, interp)
    if a.mix < 1:
        plain = cv2.resize(img, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LANCZOS4)
        big = cv2.addWeighted(big, a.mix, plain, 1 - a.mix, 0)
    target = a.scale
    if a.max_side:
        target = min(target, a.max_side / max(h, w))
    if target < 4:
        big = cv2.resize(big, (int(w * target), int(h * target)), interpolation=cv2.INTER_AREA)
    path = a.output or out_name(a.input, f"x{a.scale:g}")
    save(big, path, icc)
    print(json.dumps({"ok": True, "output": path, "size": [big.shape[1], big.shape[0]],
                      "seconds": round(time.time() - t, 1)}))


if __name__ == "__main__":
    main()
