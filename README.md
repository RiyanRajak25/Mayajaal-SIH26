<div align="center">

<img src="docs/assets/hero-banner.svg" alt="MayaJaal — AI-Based Intelligent Video Analytics Platform for Border Surveillance (SIH26187)" width="100%" />

<br />

[![SIH 2026](https://img.shields.io/badge/Smart_India_Hackathon_2026-SIH26187-10B981?style=for-the-badge&logo=target&logoColor=white)](#-mission-brief--problem-statement-sih26187)
[![Team Lead](https://img.shields.io/badge/Team_Leader-RiyanRajak25-059669?style=for-the-badge&logo=github&logoColor=white)](https://github.com/RiyanRajak25)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend_Engine-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#-backend-api-surface-11-routers)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CUDA_+_CPU-005CED?style=for-the-badge&logo=onnx&logoColor=white)](#-six-model-onnx-ai-stack--measured-telemetry)
[![Next.js 15](https://img.shields.io/badge/Next.js_15-React_19_Console-0F172A?style=for-the-badge&logo=next.js&logoColor=white)](#-operator-command-console-13-routes)

<br />

[Mission Brief](#-mission-brief--problem-statement-sih26187) •
[Problem vs. Solution](#-from-passive-cctv-walls-to-actionable-intelligence) •
[Architecture](#-end-to-end-system-architecture) •
[AI Stack & Telemetry](#-six-model-onnx-ai-stack--measured-telemetry) •
[Geospatial Coverage](#-national-border-geospatial-topology-143487-km) •
[Quick Start](#-installation--quick-start) •
[Verification](#-testing--verification) •
[Team](#-team-mayajaal--contributors)

</div>

---

## 🎯 Mission Brief — Problem Statement `SIH26187`

> **Problem Statement:** *AI-Based Intelligent Video Analytics Platform for Border Surveillance using existing CCTV Infrastructure*

**MayaJaal** (with its command console identity **MAATRIX**) is a full-stack edge-deployable AI video analytics platform engineered for high-sensitivity perimeter outposts and international border sectors. Instead of requiring costly hardware rip-and-replace upgrades across remote frontiers, MayaJaal attaches directly to **existing legacy RTSP, HTTP IP Webcam, USB UVC, and Optical/Thermal CCTV infrastructure**, transforming passive multi-monitor control walls into an autonomous real-time defense mesh.

> [!IMPORTANT]
> **Core Engineering Philosophy:** Legacy border surveillance suffers from operator fatigue across dozens of unindexed camera feeds, zero cross-camera identity persistence, delayed post-incident forensic review, and lack of spatial correlation across multi-kilometer terrain. MayaJaal solves all four in a single **ONNX Runtime + FastAPI + Next.js 15** command layer.

---

## 🖼️ From Passive CCTV Walls to Actionable Intelligence

<div align="center">
  <img src="docs/assets/problem-vs-solution-showcase.png" alt="Legacy Control Room Bottleneck vs. MayaJaal Unified Command Console" width="100%" />
</div>

<details>
<summary><strong>📂 View Official SIH Architecture Flowchart, Raw UI Captures & Legacy Field References</strong></summary>

<br />

| Artifact | Purpose | Visual Capture |
| :--- | :--- | :---: |
| **System Concept Flowchart** | 4-Stage SIH26187 submission overview (*Legacy Camera Integration → Multi-Model AI Core → Geospatial & Re-ID Fusion → Operational Impact*) | <img src="docs/architecture/system-flowchart.png" alt="MayaJaal 4-Stage Flowchart" width="520" /> |
| **Live GIS Surveillance View (`/gis-map`)** | Early working capture displaying Survey of India international land borders (`14,349 km`) and recent sector alerts | <img src="docs/screenshots/gis-border-map-ui.jpeg" alt="MayaJaal GIS Border Map Capture" width="520" /> |
| **Perimeter Camera Operator (`/cameras`)** | Sector-04 BOP Alpha camera provisioning, latency diagnostics, and per-node AI model calibration | <img src="docs/screenshots/camera-operator-grid-ui.jpeg" alt="MayaJaal Camera Operator Grid Capture" width="520" /> |

<details>
<summary>Original Control-Room Motivation Captures (<code>docs/problem-statement/</code>)</summary>

| Monitor Wall Fragmentation | Operator Fatigue Across Feeds | Legacy Multi-Camera Banks |
| :---: | :---: | :---: |
| <img src="docs/problem-statement/control-room-monitor-wall.webp" width="280" /> | <img src="docs/problem-statement/control-room-screen-overload.webp" width="280" /> | <img src="docs/problem-statement/legacy-cctv-bank.jpg" width="280" /> |

</details>

</details>

---

## 🏗️ End-to-End System Architecture

<div align="center">
  <img src="docs/assets/pipeline-architecture.svg" alt="MayaJaal Staggered Real-Time ONNX Inference & Command Pipeline" width="100%" />
</div>

MayaJaal prevents GPU/CPU thrashing on commodity edge servers using two synchronized runtime mechanisms:

1. **Bounded Concurrency & Graph Caching (`ONNXEngine` + `ResourceManager`)**:
   - Enables `ORT_ENABLE_ALL` graph fusion and persists machine-specific `.optimized.onnx` graphs next to loaded weights.
   - Prefers `CUDAExecutionProvider` with ONNX **IO Binding** (`arena_extend_strategy=kNextPowerOfTwo`, `cudnn_conv_algo_search=EXHAUSTIVE`, optional `SIH_GPU_MEM_LIMIT_GB` cap) and seamlessly falls back to multi-threaded `CPUExecutionProvider`.
   - Enforces a `BoundedSemaphore(max_concurrent_inference=2)` and caps resident cached engines at `max_models=4` inside thread-safe `ModelManager`.
2. **Staggered Modulo-4 Stream Scheduler (`backend/app/api/stream.py`)**:
   - **Frame `4k + 0`:** Runs primary **YOLO26n** threat & person detection (`best.onnx`), **ByteTrack** multi-object tracking, **OSNet-x0.25** Re-ID embedding, and **Geofence** intrusion checks.
   - **Frame `4k + 1`:** Runs **YOLOv8s** vehicle localization + **ANPR** plate detector (`anpr_plate.onnx`), with stride-10 OCR verification and IoU plate propagation.
   - **Frame `4k + 2`:** Runs **YuNet + SFace** watchlist biometric matching against BOLO suspects and authorized personnel.
   - **Frame `4k + 3`:** Zero-overhead tactical HUD pass-through rendering the freshest detections, trajectories, and bounding boxes.

<details>
<summary><strong>🔀 Interactive Mermaid Dataflow Graph</strong></summary>

```mermaid
flowchart LR
    subgraph Ingest["1. Stream Ingestion (rtsp_loader.py)"]
        RTSP["RTSP/TCP CCTV"]
        HTTP["HTTP IP Webcam (/video, /videofeed)"]
        UVC["USB UVC / Uploaded MP4"]
    end

    subgraph Runtime["2. ONNX Execution Core"]
        RM["BoundedSemaphore(2) + Dynamic Batch [2..6]"]
        MM["ModelManager (RLock, Max 4 Models)"]
        RT["ONNXEngine (CUDA IO Binding / CPU Fallback)"]
        RM --> RT
        MM --> RT
    end

    subgraph AI["3. Specialized Analytics Pipelines"]
        TH["YOLO26n best.onnx (7 Threat Classes)"]
        BT["ByteTrack Kalman Tracker"]
        REID["OSNet-x0.25 (512-D Global TRC-XXXX)"]
        ANPR["YOLOv8s + anpr_plate + EasyOCR/TrOCR"]
        FR["YuNet + SFace (128-D + CLAHE)"]
        TH --> BT --> REID
    end

    subgraph Geo["4. Spatial & Alert Intelligence"]
        GF["GeofenceEngine (Ray-Cast + CCW Tripwires)"]
        AS["AlertService + WebSocket /api/alerts/ws"]
        GF --> AS
        FR --> AS
        REID --> AS
    end

    subgraph UI["5. Next.js 15 Command Console"]
        MAP["Google Maps Tactical GIS + Borders"]
        LIVE["Multi-Grid MJPEG + TacticalHUD"]
        TRIAGE["Alert Queue, QRT Dispatch & Audits"]
    end

    Ingest --> Runtime --> AI --> Geo --> UI
```

</details>

---

## 🧠 Six-Model ONNX AI Stack & Measured Telemetry

<div align="center">
  <img src="docs/assets/model-telemetry-matrix.png" alt="MayaJaal 6-Model ONNX Stack, Threat Class Matrix, Scheduler & Batch Telemetry" width="100%" />
</div>

### Complete Model Registry (`backend/models/`)

Verified directly via `onnxruntime 1.30.0` graph introspection and `backend/tests/test_onnx_batch_inference.py`:

| Model Artifact | Architecture | Binary Size | Input Tensor | Output Representation | Operational Role |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`best.onnx`** | Ultralytics **YOLO26n** | `9.63 MB` (`9,625,275 B`) | `[B, 3, 640, 640]` | `[B, C, A]` (7 custom classes) | Primary tactical detector: `Blunt_Weapon`, `Explosive`, `Fire_Smoke`, `Firearm`, `Melee_Weapon`, `Person`, `Tool`. |
| **`vehicle_detector.onnx`** | Ultralytics **YOLOv8s** | `44.90 MB` (`44,901,183 B`) | `[B, 3, 640, 640]` | `[B, 84, A]` (80 COCO classes) | Perimeter vehicle classifier filtering `car`, `motorcycle`, `bus`, and `truck` crops for ANPR. |
| **`anpr_plate.onnx`** | Ultralytics YOLOv8 | `44.78 MB` (`44,777,679 B`) | `[B, 3, 640, 640]` | `[B, 5, A]` (`license_plate`) | High-precision license plate localizer feeding EasyOCR / Microsoft TrOCR (`trocr-base-printed`) + Indian state-code regex validator. |
| **`face_detection_yunet.onnx`** | OpenCV **YuNet** | `0.23 MB` (`232,589 B`) | `[1, 3, 640, 640]` | Multi-scale bbox + 5-pt landmarks | Ultra-lightweight face & 5-landmark localization for alignment before biometric embedding. |
| **`face_recognition_sface.onnx`** | OpenCV **SFace** | `38.70 MB` (`38,696,353 B`) | `[1, 3, 112, 112]` | `[1, 128]` L2-compatible embed | 128-D facial signature extraction with CLAHE lighting normalization, temporal smoothing & calibrated confidence mapping. |
| **`osnet_x0_25_msmt17.onnx`** | Torchreid **OSNet-x0.25** | `0.91 MB` (`907,169 B`) | `[16, 3, 256, 128]` | `[16, 512]` L2-normalized vector | Cross-camera person Re-ID appearance gallery via EMA updates (falls back to 4-stripe 512-D HSV histogram if needed). |

> [!NOTE]
> **`best.onnx` Restoration Fix:** Commit `56f6fac` in the upstream AI Studio sync accidentally removed `backend/models/best.onnx` and switched default camera model assignments in `cameras.json` / `borderCameras.ts` to `vehicle_detector.onnx`. In this organized **Mayajaal-SIH26** release, `best.onnx` (`SHA256: 869AE7F4...CA48`) and all Threat Detector camera assignments have been faithfully restored and verified against `test_model_preservation`. Runtime-generated `.optimized.onnx` graph caches are excluded from git via `.gitignore` and rebuilt automatically per host architecture by `ONNXEngine`.

---

## 🌍 National Border Geospatial Topology (`14,348.7 km`)

<div align="center">
  <img src="docs/assets/border-grid-map.png" alt="Survey of India International Land Borders and 33 Operational Camera Nodes" width="100%" />
</div>

The chart above is rendered programmatically from **`frontend/public/data/india_borders.geojson`** (derived from Survey of India `OUTLINE_OF_INDIA` WGS-84 shapefiles in [`India_International_Land_Borders/`](India_International_Land_Borders/README.txt)) overlaid with all **33 configured nodes across 24 border & campus validation sectors** from [`backend/app/data/cameras.json`](backend/app/data/cameras.json):

| Border Frontier (`india_borders.geojson`) | Tracked Length | Line Segments | Tactical Surveillance Sectors (`cameras.json`) |
| :--- | :---: | :---: | :--- |
| **Bangladesh** | `4,126.0 km` | 6 | West Jaintia Hills / Dawki (Meghalaya), Barak Valley / Karimganj (Assam) |
| **China** | `3,323.6 km` | 5 | Pangong Sector & Sub-Sector North / DBO (Ladakh), Champawat (Uttarakhand) |
| **Pakistan** | `2,725.8 km` | 5 | RS Pura, Gajansoo, Akhnoor, Marh, Samba, Kathua, Poonch LoC (J&K); Jaisalmer, Barmer (Rajasthan); Sir Creek, Khavda Kutch, Lakhpat (Gujarat) |
| **Nepal** | `1,756.2 km` | 11 | East Champaran / Raxaul Checkpost (Bihar), Uttarakhand sectors |
| **Myanmar** | `1,659.4 km` | 5 | Tengnoupal / Moreh (Manipur), Champhai / Zokhawthar (Mizoram) |
| **Bhutan** | `757.7 km` | 6 | Eastern frontier corridor monitoring |
| **+ Validation Testbed** | *Local Mesh* | — | 4 RRU Campus live RTSP demo camera nodes (`Audi 1`, `Audi 2`, `Engineering`, `Cyber Security`) |

---

## 📐 Mathematical & Algorithmic Core

<details>
<summary><strong>Click to inspect the spatial geometry, tracking, and biometric formulations implemented in code</strong></summary>

1. **Bottom-Center Footpoint & Jordan Curve Polygon Intrusion (`app/pipeline/geofence_engine.py`)**:
   Each bounding box $[x_1, y_1, x_2, y_2]$ normalized to $(W, H)$ is grounded at its contact footpoint $\mathbf{p} = \left(\frac{x_1 + x_2}{2W},\ \frac{y_2}{H}\right)$. For polygon edge $(x_i, y_i) \to (x_j, y_j)$, horizontal ray-casting flips inside/outside parity whenever:
   $$(y_i > p_y) \neq (y_j > p_y) \quad \text{and} \quad p_x < \frac{(x_j - x_i)(p_y - y_i)}{(y_j - y_i) + \varepsilon} + x_i$$

2. **CCW Normal Directional Tripwires (`app/pipeline/geofence_engine.py`)**:
   Given tripwire endpoints $P_1 \to P_2$ with tangent $\mathbf{d} = (d_x, d_y) = P_2 - P_1$ and counter-clockwise normal $\mathbf{n} = (-d_y, d_x)$, successive object displacement $\Delta \mathbf{p} = \mathbf{p}_t - \mathbf{p}_{t-1}$ that properly intersects segment $P_1 P_2$ triggers `FORWARD` if $\Delta \mathbf{p} \cdot \mathbf{n} > 0$, `REVERSE` if $\Delta \mathbf{p} \cdot \mathbf{n} < 0$, or `BIDIRECTIONAL` regardless of sign.

3. **Cross-Camera Global Re-ID (`app/tracking/global_tracker.py` & `reid_service.py`)**:
   OSNet-x0.25 extracts L2-normalized 512-D embeddings matched against active `TRC-XXXX` galleries via cosine similarity gated by spatial exclusivity (simultaneously co-visible tracks cannot merge) and Exponential Moving Average (EMA) gallery updates, alongside **Haversine** great-circle GPS transit distance computations across cameras.

4. **Biometric Watchlist Verification (`app/pipeline/face_service.py`)**:
   Face crops extracted via YuNet 5-point landmarks undergo optional **CLAHE** contrast equalization prior to 128-D **SFace** extraction, compared via Cosine & L2 similarity with temporal smoothing before triggering debounced QRT suspect alerts (`ContinuousFaceScanner`, 60s default debounce across up to 8 concurrent feeds at 0.6s intervals).

</details>

---

## 🔌 Backend API Surface (`11` Routers)

All FastAPI routes are mounted in [`backend/app/main.py`](backend/app/main.py) (default `http://localhost:8000`, Swagger UI at `/docs`):

| Router Prefix | Source Module | Primary Responsibilities |
| :--- | :--- | :--- |
| **`/api`** | [`health.py`](backend/app/api/health.py) | Readiness & service health probes |
| **`/api/auth`** | [`auth.py`](backend/app/api/auth.py) | Officer roster lookup, credential login verification, cookie/session sign-out |
| **`/api/cameras`** | [`cameras.py`](backend/app/api/cameras.py) | CRUD camera registry (`cameras.json`), sector filtering & TCP RTSP/HTTP reachability ping |
| **`/api/models`** | [`models.py`](backend/app/api/models.py) | Inspect loaded ONNX sessions, load/unload `.onnx` weights on demand |
| **`/api/inference`** | [`inference.py`](backend/app/api/inference.py) | Image, video upload, RTSP batch `[2..6]` inference & runtime slot status |
| **`/api/stream`** | [`stream.py`](backend/app/api/stream.py) | Staggered modulo-4 live MJPEG feed orchestration & `DELETE /live/stop` stream lifecycle control |
| **`/api/tracking`** | [`tracking.py`](backend/app/api/tracking.py) | Stateful RTSP ByteTrack sessions, video tracking sandbox, global `TRC-XXXX` cross-camera trails |
| **`/api/anpr`** | [`anpr.py`](backend/app/api/anpr.py) | Vehicle/plate image & video recognition, live MJPEG ANPR stream & Indian BOLO vehicle watchlist |
| **`/api/faces`** | [`faces.py`](backend/app/api/faces.py) | Suspect/authorized face enrollment, cosine matching & `ContinuousFaceScanner` toggle |
| **`/api/geofences`** | [`geofences.py`](backend/app/api/geofences.py) | Exclusion polygon & directional tripwire CRUD + point/footpoint breach evaluation |
| **`/api/alerts`** | [`alerts.py`](backend/app/api/alerts.py) | Alert history ring buffer, acknowledgement, QRT dispatch, forensic JPEG snapshots & WebSocket `/api/alerts/ws` |

---

## 🖥️ Operator Command Console (`13` Routes)

Built with **Next.js 15 App Router**, **React 19**, **TypeScript**, and **Tailwind CSS**, gated by session middleware (`frontend/src/middleware.ts`):

| Route | View | Core Interactive Workflows |
| :--- | :--- | :--- |
| **`/`** | Tactical Landing | Hero showcase, live security overview, and navigation into command portal |
| **`/login`** | Officer Sign-In | Role-authenticated login wired to `/api/auth/roster` and `/api/auth/login` |
| **`/dashboard`** | Command Analytics | Multi-KPI telemetry cards, hourly detection overview chart, outpost grid & needs-attention queue |
| **`/gis-map`** | Google Maps Border GIS | 14,349 km Survey of India land border polylines, 33 camera frustums, suspect trajectory trails & toast alerts |
| **`/live`** | Live Surveillance Workspace | 1x1 / 2x2 / 3x3 sector MJPEG grids, RTSP/HTTP/webcam/sample video switcher & YOLO/ANPR/Face toggles |
| **`/alerts`** | Alert Triage & QRT Dispatch | Live WebSocket alert stream, forensic breach JPEG preview, severity filtering & QRT dispatch triggers |
| **`/cameras`** | Perimeter Camera Operator | Add/edit/delete sector nodes, TCP stream handshake diagnostics, model assignment & coordinate picker |
| **`/tracks`** | Re-ID & Trajectories | Global cross-camera `TRC-XXXX` timeline, CSV telemetry export & video ByteTrack sandbox |
| **`/geofences`** | Virtual Perimeter Zones | Interactive normalized polygon & directional tripwire editor with real-time footpoint evaluation |
| **`/anpr`** | ANPR & Vehicle BOLO | License plate optical recognition log, flagged vehicle watchlist & live ANPR stream monitor |
| **`/facial-recognition`** | Biometric Watchlist | Suspect enrollment & gallery management, similarity threshold controls & live scanner toggle |
| **`/settings`** | Engine Configuration | ONNX confidence/IoU sliders, batch & scanner interval preferences |
| **`/diagnostics`** | System Telemetry | Active loaded ONNX models, `ResourceManager` slot utilization & runtime device inspection |

---

## 📁 Repository Organization

```text
Mayajaal-SIH26/
├── backend/
│   ├── app/
│   │   ├── api/                 # 11 FastAPI modular routers (+ WebSockets & MJPEG streams)
│   │   ├── core/                # Pydantic Settings (SIH_* env), ResourceManager & runtime singletons
│   │   ├── data/                # cameras.json (33 nodes), geofences.json, alerts/, faces/
│   │   ├── inference/           # ONNXEngine (CUDA/CPU), ModelManager (RLock), InferenceService
│   │   ├── pipeline/            # Preprocessor, Postprocessor, ANPR, Face, Geofence, ReID, Alert, RTSP
│   │   ├── tracking/            # ByteTrackerWrapper, GlobalTraceManager, annotator & session store
│   │   └── main.py              # FastAPI app entrypoint & lifespan hooks
│   ├── models/                  # 6 source .onnx weights (best, vehicle, anpr_plate, yunet, sface, osnet)
│   ├── scripts/                 # ONNX export & dynamic INT8 quantization helpers
│   ├── tests/                   # Pytest suites & standalone ONNX/RTSP verification scripts
│   ├── .env.example             # Backend environment template
│   ├── requirements.txt         # Pinned FastAPI/ONNX/OpenCV/Supervision dependencies
│   ├── README.md                # Focused backend API & engine documentation
│   └── start.bat                # Windows quick launcher
├── frontend/
│   ├── public/
│   │   ├── data/                # Survey of India india_borders.geojson (14,348.7 km)
│   │   ├── faces/, images/, snapshots/, videos/
│   ├── src/
│   │   ├── app/                 # Next.js 15 App Router pages (/ + /login + 11 /(operator) routes)
│   │   ├── components/          # BorderMap, LiveWorkspace, TacticalThreatToast, AnalyticsDashboard
│   │   ├── lib/                 # api.ts client, auth/alerts/cameras stores, borderCameras.ts
│   │   └── types/               # Strict TypeScript API, camera, alert & geofence contracts
│   ├── .env.example             # Frontend env template (Backend URL & Google Maps JS API key)
│   └── package.json
├── India_International_Land_Borders/   # Original WGS-84 Survey of India GIS shapefiles (.shp/.dbf/.prj)
├── docs/
│   ├── architecture/            # Official 4-stage SIH26187 flowchart
│   ├── assets/                  # Code-generated SVGs & high-DPI analytical visualizations
│   ├── problem-statement/       # Legacy CCTV control room problem imagery
│   └── screenshots/             # Early build UI captures
├── package.json                 # Workspace wrapper scripts
├── start_backend.bat            # Root Windows backend launcher
└── README.md                    # You are here
```

---

## 🚀 Installation & Quick Start

### Prerequisites
- **Python 3.10+** (verified on Python 3.14 for ONNX/FastAPI tests; use a clean virtual environment for full pipeline packages)
- **Node.js 20+** and `npm`
- *(Optional)* **CUDA / cuDNN** libraries if accelerating ONNX Runtime on NVIDIA GPU; **EasyOCR / PyTorch / HuggingFace `transformers`** if running full live OCR (`anpr_service.py` degrades gracefully without TrOCR/EasyOCR installed)
- *(Optional)* A referrer-restricted **Google Maps JavaScript API key** for the `/gis-map` interactive map layer (`NEXT_PUBLIC_GOOGLE_MAPS_API_KEY`)

### 1. Clone the Repository
```bash
git clone https://github.com/RiyanRajak25/Mayajaal-SIH26.git
cd Mayajaal-SIH26
```

### 2. Configure & Launch Backend (`Port 8000`)
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# Copy environment template
cp .env.example .env

# Launch FastAPI server (auto-loads backend/models/best.onnx on startup)
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
> Interactive Swagger documentation will be live at **`http://localhost:8000/docs`**. On Windows you can also run `start_backend.bat` from the repository root.

### 3. Configure & Launch Tactical Frontend Console (`Port 3000`)
```bash
cd ../frontend
npm install

# Create .env.local from template and add NEXT_PUBLIC_GOOGLE_MAPS_API_KEY
cp .env.example .env.local

npm run dev
```
Open **`http://localhost:3000`** in Chrome or Edge.

---

## 🧪 Testing & Verification

Run the automated backend unit and integration suites from `backend/` (note: API integration tests exercise in-repo JSON stores under `backend/app/data/`, so reset working JSON state if running against a clean repo clone):

```bash
cd backend
# Core pytest functional suites (25 test cases)
python -m pytest tests/test_geofence_engine.py tests/test_reid_and_global_tracking.py tests/test_alerts_and_scanner.py tests/test_facial_recognition.py tests/test_auth.py -v

# Standalone ONNX Dynamic Batch (B=2,4,6), RTSP, Preprocessor & Postprocessor scripts
PYTHONPATH=. python tests/test_onnx_batch_inference.py
PYTHONPATH=. python tests/test_rtsp_complete.py
PYTHONPATH=. python tests/test_postprocessor.py
PYTHONPATH=. python tests/test_preprocessor.py
```

<details>
<summary><strong>Latest Verified Test Status & Honest Engineering Notes</strong></summary>

- **Pytest Core Suites (`25/25 PASSED`)**: Verified locally on Python `3.14.7` with `pytest 9.1.1` + `onnxruntime 1.30.0` covering Geofence ray-casting/tripwires (6/6), OSNet Re-ID & global `TRC-XXXX` tracking (5/5), Alert lifecycle & scanner telemetry (5/5 including restored `best.onnx` SHA-256 verification), YuNet+SFace facial classification (4/4), and Auth roster/login/logout (5/5).
- **Standalone Verification Scripts**: `test_onnx_batch_inference.py` (`6/6`), `test_rtsp_complete.py` (`5/5` after fixing missing `os` import in `rtsp_loader.py`), `test_postprocessor.py` (`6/6`), and `test_preprocessor.py` (`6/6`) all pass.
- **Verified Fixes Applied in This Organized Release**:
  - Removed a previously hardcoded Google Maps API key fallback from `BorderMap.tsx` and added `frontend/.env.example`.
  - Restored `backend/models/best.onnx` (`YOLO26n`) and Threat Detector assignments across `cameras.json` and `borderCameras.ts`.
  - Added missing `import os` in `backend/app/pipeline/rtsp_loader.py` (fixing `NameError` during FFmpeg low-latency stream setup).
  - Normalized NumPy array handling in `Postprocessor.decode_batch` (`backend/app/pipeline/postprocessor.py`) and corrected `modelName: "best"` in `frontend/src/app/(operator)/tracks/page.tsx`.
- **Known Legacy Artifacts**: `tests/test_cameras_security.py` targets an earlier CIDR allowlist helper (`_resolve_approved_camera_host`) that was intentionally replaced when `cameras.py` moved to open local RTSP/HTTP IP-webcam stream testing in demo environments; `tests/test_detection_integration.py` and `test_inference_service.py` are early scaffold scripts referencing `models/test_model.onnx`.

</details>

---

## 👥 Team MayaJaal — Contributors

<div align="center">
  <img src="docs/assets/team-roster.svg" alt="Team MayaJaal — SIH 2026 Engineering Squad" width="100%" />
</div>

<br />

| Role | Name | GitHub Profile | Key Contributions |
| :---: | :--- | :--- | :--- |
| 👑 **Team Leader** | **Riyan Rajak** | [`@RiyanRajak25`](https://github.com/RiyanRajak25) | SIH26187 solution architecture, team coordination, system integration, repository organization & technical documentation |
| 🛠️ **Member** | **Harshit Bisht** | [`@Harshit17x`](https://github.com/Harshit17x) | National border camera dataset (`33` nodes), Google Maps GIS topology, SSRF/config hardening & tactical UI enhancements |
| 🧠 **Member** | **Hariom** | [`@hariom-1032`](https://github.com/hariom-1032) | Multi-model ONNX pipelines (`YOLO26n`, `OSNet`, `ANPR`, `SFace`), ByteTrack global Re-ID, alert broadcaster & Next.js operator pages |
| ⚡ **Member** | **Aditi Patil** | [`@aditikp0907`](https://github.com/aditikp0907) | Core FastAPI inference backend foundation, preprocessing/postprocessing pipelines, `RTSPStream` ingestion & test harness |

---

<div align="center">

**Built for Smart India Hackathon 2026 (`SIH26187`)** • *Securing existing border CCTV networks with sovereign edge AI.*

</div>
