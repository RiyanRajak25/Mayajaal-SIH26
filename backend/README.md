# MayaJaal — FastAPI & ONNX Inference Backend (`SIH26187`)

High-throughput Python inference, tracking, biometric watchlist, ANPR, geofencing, and WebSocket alert backend powering the **MayaJaal / MAATRIX** Border Surveillance Console.

> See the root [`README.md`](../README.md) for the full-stack architecture, UI console walkthrough, visual system diagrams, and team attribution.

---

## Core Architecture

- **Framework:** FastAPI (`app/main.py`) with async lifespan management (auto-loads `models/best.onnx` on boot, binds `AlertBroadcaster` to the running event loop, and cleanly halts `ContinuousFaceScanner` + ByteTrack sessions on shutdown).
- **ONNX Runtime Engine (`app/inference/onnx_engine.py`):**
  - Graph optimization level `ORT_ENABLE_ALL` with automatic per-host `.optimized.onnx` serialization.
  - `CUDAExecutionProvider` with **IO Binding** (`kNextPowerOfTwo` arena, `EXHAUSTIVE` cuDNN search) + automatic fallback to `CPUExecutionProvider`.
  - Concurrency controlled via `ResourceManager` (`BoundedSemaphore`, default `max_concurrent_inference=2`) and dynamic model caching via `ModelManager` (`RLock`, `max_models=4`).
- **Dynamic Batching:** Preprocessor/postprocessor and `/api/inference` + `/api/tracking` support `2..6` frame ONNX batching (default `batch_size=4`).
- **Staggered Stream Loop (`app/api/stream.py`):** Alternates Threat/ByteTrack/OSNet/Geofence (`frame % 4 == 0`), Vehicle/ANPR (`frame % 4 == 1`), and Face Biometrics (`frame % 4 == 2`) with zero-overhead HUD pass-through (`frame % 4 == 3`).

---

## Production ONNX Models (`backend/models/`)

| File | Architecture / Task | Input Shape | Output |
| :--- | :--- | :--- | :--- |
| `best.onnx` | Ultralytics YOLO26n Threat Detector (`9.63 MB`) | `[B, 3, 640, 640]` | 7 classes: `Blunt_Weapon`, `Explosive`, `Fire_Smoke`, `Firearm`, `Melee_Weapon`, `Person`, `Tool` |
| `vehicle_detector.onnx` | Ultralytics YOLOv8s COCO (`44.90 MB`) | `[B, 3, 640, 640]` | 80 classes (filtered to vehicles for ANPR) |
| `anpr_plate.onnx` | Ultralytics License Plate Detector (`44.78 MB`) | `[B, 3, 640, 640]` | `license_plate` boxes -> EasyOCR / TrOCR + Indian format validation |
| `face_detection_yunet.onnx` | OpenCV YuNet (`0.23 MB`) | `[1, 3, 640, 640]` | Face bounding boxes + 5 facial landmarks |
| `face_recognition_sface.onnx` | OpenCV SFace (`38.70 MB`) | `[1, 3, 112, 112]` | 128-D face embedding vectors |
| `osnet_x0_25_msmt17.onnx` | OSNet-x0.25 (`0.91 MB`) | `[16, 3, 256, 128]` | 512-D L2-normalized person Re-ID embeddings |

---

## Configuration (`.env`)

All backend settings in [`app/core/config.py`](app/core/config.py) load with prefix `SIH_`:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SIH_CORS_ORIGINS` | Local/LAN UI origins | Allowed CORS origins in `.env.example` |
| `SIH_ALLOWED_CAMERA_CIDRS` | `10.20.72.0/24` | Template subnet reference |
| `SIH_GPU_MEM_LIMIT_GB` | `0` | Per-engine CUDA VRAM arena cap in GB (`0` = unlimited) |
| `SIH_BATCH_SIZE` | `4` | Default ONNX batch inference frame count (`2..6`) |
| `SIH_DEVICE` | `auto` | Execution provider preference (`auto`, `cuda`, `cpu`) |

---

## Setup, Launch & Tests

```bash
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env

# Run API server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Verification Commands

```bash
cd backend

# Pytest suites (25 tests across Geofence, ReID, Alerts/Scanner, Facial Recognition, Auth)
python -m pytest tests/test_geofence_engine.py tests/test_reid_and_global_tracking.py tests/test_alerts_and_scanner.py tests/test_facial_recognition.py tests/test_auth.py -v

# Standalone pipeline verification scripts
PYTHONPATH=. python tests/test_onnx_batch_inference.py
PYTHONPATH=. python tests/test_rtsp_complete.py
PYTHONPATH=. python tests/test_postprocessor.py
PYTHONPATH=. python tests/test_preprocessor.py
```
