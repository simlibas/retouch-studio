#!/usr/bin/env bash
# Installs only what is missing, then checks every tool. Safe to run every session.
set -u
need=()
python3 -c "import cv2" 2>/dev/null || need+=(opencv-contrib-python-headless)
python3 -c "import mediapipe" 2>/dev/null || need+=(mediapipe)
python3 -c "import onnxruntime" 2>/dev/null || need+=(onnxruntime)
python3 -c "import rembg" 2>/dev/null || need+=(rembg)
python3 -c "import ai_edge_litert" 2>/dev/null || need+=(ai-edge-litert)
python3 -c "import pillow_heif" 2>/dev/null || need+=(pillow-heif)
if [ ${#need[@]} -gt 0 ]; then
  echo "installing: ${need[*]}" >&2
  pip install -q --break-system-packages "${need[@]}" 2>&1 | grep -v -i "warning" >&2 || true
fi
python3 - <<'EOF'
import importlib, json
ok = {}
for m in ["cv2", "mediapipe", "onnxruntime", "rembg", "ai_edge_litert", "pillow_heif"]:
    try:
        importlib.import_module(m); ok[m] = True
    except Exception as e:
        ok[m] = f"missing ({e.__class__.__name__})"
import cv2
ok["cv2.ximgproc (better edges)"] = hasattr(cv2, "ximgproc")
print(json.dumps(ok))
EOF
