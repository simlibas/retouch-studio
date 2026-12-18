"""Shared helpers for retouch-studio: image I/O, model cache, face landmarks, masks."""
import os
import sys
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps

CACHE = os.environ.get("RETOUCH_CACHE", os.path.expanduser("~/.cache/retouch-studio"))

MODELS = {
    # Google MediaPipe Face Landmarker (478 points), Apache-2.0
    "face_landmarker.task": "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
    # Real-ESRGAN general x4v3 (BSD-3-Clause), TFLite, 128x128 -> 512x512
    "realesr_general_x4v3.tflite": "https://huggingface.co/litert-community/real-esrgan-x4v3-litert/resolve/main/realesr_general_x4v3.tflite",
    # LaMa inpainting (Apache-2.0), ONNX, fixed 512x512
    "lama_fp32.onnx": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def model_path(name):
    """Return a local path for a model, downloading it once into the cache."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    url = MODELS[name]
    tmp = path + ".part"
    for attempt in range(4):
        try:
            log(f"downloading {name} ...")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, path)
            return path
        except Exception as e:  # network hiccups through the proxy are common
            log(f"  download failed ({e}); retrying")
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"Could not download {name} from {url}")


# ---------------------------------------------------------------- image I/O

def load(path):
    """Load any photo as an RGB uint8 array, applying EXIF rotation."""
    try:
        import pillow_heif  # optional HEIC support
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    im = ImageOps.exif_transpose(Image.open(path))
    icc = im.info.get("icc_profile")
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        arr = np.array(im)
        return arr[..., :3].copy(), icc
    return np.array(im.convert("RGB")), icc


def save(arr, path, icc=None, quality=95):
    """Save RGB or RGBA uint8. JPEG gets quality 95 and 4:4:4 chroma."""
    im = Image.fromarray(arr)
    ext = os.path.splitext(path)[1].lower()
    kw = {}
    if icc:
        kw["icc_profile"] = icc
    if ext in (".jpg", ".jpeg"):
        if im.mode == "RGBA":
            im = im.convert("RGB")
        im.save(path, quality=quality, subsampling=0, **kw)
    elif ext == ".webp":
        im.save(path, quality=quality, **kw)
    else:
        im.save(path, **kw)
    return path


def out_name(inp, suffix, ext=None):
    base, e = os.path.splitext(inp)
    return f"{base}_{suffix}{ext or e}"


def feather(mask, radius):
    """Soft-edge a 0..1 float mask with a Gaussian of the given pixel radius."""
    radius = max(1, int(radius))
    k = radius * 2 + 1
    return cv2.GaussianBlur(mask.astype(np.float32), (k, k), radius / 2.0)


def blend(base, top, alpha):
    """alpha: HxW float 0..1. base/top uint8 or float RGB."""
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    out = base.astype(np.float32) * (1 - a) + top.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- faces

# MediaPipe face-mesh index sets ("left"/"right" are the subject's own sides)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
R_EYE_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
L_EYE_LOWER = [263, 249, 390, 373, 374, 380, 381, 382, 362]
R_EYE_UPPER = [33, 246, 161, 160, 159, 158, 157, 173, 133]
L_EYE_UPPER = [263, 466, 388, 387, 386, 385, 384, 398, 362]
R_BROW = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70]
L_BROW = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300]
R_BROW_LOWER = [46, 53, 52, 65, 55]
L_BROW_LOWER = [276, 283, 282, 295, 285]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
NOSTRILS = [[48, 64, 98, 97, 2, 326, 327, 294, 278, 344, 440, 275, 4, 45, 220, 115]]
R_CHEEK, L_CHEEK = 205, 425      # cheek apples
R_IRIS, L_IRIS = 468, 473        # iris centres


class Faces:
    """Detects every face once and offers per-face landmark arrays in pixels."""

    def __init__(self, rgb, max_faces=10):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=model_path("face_landmarker.task")),
            num_faces=max_faces, min_face_detection_confidence=0.4)
        h, w = rgb.shape[:2]
        # the landmarker works best around 1-2 MP; detect on a reduced copy, map back
        scale = min(1.0, 1600.0 / max(h, w))
        small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        det = vision.FaceLandmarker.create_from_options(opts)
        try:
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
        finally:
            det.close()
        self.list = [np.array([[p.x * w, p.y * h] for p in lm], np.float32) for lm in res.face_landmarks]
        self.shape = (h, w)

    def __len__(self):
        return len(self.list)


def poly_mask(shape, pts, value=1.0):
    m = np.zeros(shape[:2], np.float32)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], value, lineType=cv2.LINE_AA)
    return m


def face_size(lm):
    """Inter-ocular distance in pixels: the scale unit for every effect."""
    return float(np.linalg.norm(lm[L_IRIS] - lm[R_IRIS])) or 1.0


def face_box(lm, shape, pad=0.25):
    h, w = shape[:2]
    x0, y0 = lm.min(0)
    x1, y1 = lm.max(0)
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return (max(0, int(x0 - px)), max(0, int(y0 - py * 1.4)), min(w, int(x1 + px)), min(h, int(y1 + py)))


def skin_mask(lm, shape):
    """Face skin only: oval minus eyes, brows, lips and nostrils; soft-edged."""
    s = face_size(lm)
    m = poly_mask(shape, lm[FACE_OVAL])
    m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=max(1, int(s * 0.03)))
    holes = np.zeros(shape[:2], np.float32)
    for idx in (R_EYE, L_EYE, LIPS_OUTER):
        holes = np.maximum(holes, poly_mask(shape, lm[idx]))
    for idx in (R_BROW, L_BROW):
        holes = np.maximum(holes, poly_mask(shape, lm[idx]))
    holes = cv2.dilate(holes, np.ones((3, 3), np.uint8), iterations=max(1, int(s * 0.05)))
    m = np.clip(m - holes, 0, 1)
    return feather(m, s * 0.08)
