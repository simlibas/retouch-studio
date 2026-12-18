# Third-party notices

The retouch-studio code (everything in `skills/retouch-studio/`) is MIT-licensed, see `LICENSE`.
It contains **no third-party code or model weights**. The models below are downloaded from their
publishers the first time a tool needs them, and each keeps its own licence.

## AI models (downloaded at run time)

| Model | Used for | Source | Licence |
|---|---|---|---|
| MediaPipe Face Landmarker (478 points) | finding faces, eyes, lips for retouching | Google, via `litert-community/MediaPipe-FaceLandmarker` on Hugging Face | Apache-2.0 |
| LaMa (big-lama, ONNX port) | object and person removal | Samsung AI / advimman; ONNX port `Carve/LaMa-ONNX` on Hugging Face | Apache-2.0 |
| Real-ESRGAN general-x4v3 | AI upscaling | Xintao Wang et al., via `litert-community/real-esrgan-x4v3-litert` | BSD-3-Clause |
| U²-Net human segmentation | background removal (people) | xuebinqin/U-2-Net, distributed by rembg | Apache-2.0 |
| IS-Net general use | background removal (objects) | xuebinqin/DIS, distributed by rembg | Apache-2.0 |
| BiRefNet portrait (optional) | finest hair edges | ZhengPeng7/BiRefNet, distributed by rembg | MIT |

## Python libraries (installed with pip)

opencv-contrib-python-headless (Apache-2.0), mediapipe (Apache-2.0), onnxruntime (MIT),
ai-edge-litert (Apache-2.0), rembg (MIT), numpy (BSD-3-Clause), Pillow (MIT-CMU / HPND),
pillow-heif (BSD-3-Clause).

## Example images

The faces in `examples/` are synthetic (they are not real people), from the SFHQ dataset by
David Beniaguev (https://github.com/SelfishGene/SFHQ-dataset), published under the MIT licence.
