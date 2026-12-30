# Ìran-Àyè — Advanced System Architecture

**Name:** **Ìran-Àyè** (Yoruba: *Spatial Vision*) · repo/folder: `iran-aye`
Monocular phone video → photorealistic 3D Gaussian Splat + metric 3D mesh + interactive measurements & 2D floorplan

---

## 1. Core Engineering Challenges (Why This Is Hard)

Turning a casual 45–90 second handheld phone walk-through into an accurate, measurable 3D room is not just "run COLMAP + NeRF." Four real-world failure modes break naive pipelines, and this architecture explicitly solves each one:

| Failure Mode | Why Naive Pipelines Break | Architectural Solution |
|---|---|---|
| **Textureless walls & ceilings** | Classic SIFT fails on blank painted walls, causing broken camera tracks or split rooms. | **Learned feature matching** (`SuperPoint` + `LightGlue` via HLOC) with fallback to **3D foundation models** (`MASt3R-SfM` / `VGGT`) for dense geometric priors. |
| **Monocular scale ambiguity** | Standard SfM produces arbitrary units—you cannot measure a room in meters. | **3-tier metric scale recovery**: (1) optional ARKit/ARCore poses, (2) monocular metric depth alignment (`UniDepth v2` / `Depth Pro`), and (3) 1-click UI reference calibration (e.g., doorway height or ArUco marker). |
| **Motion blur, rolling shutter & auto-exposure** | Phone cameras shift exposure as you pan toward windows, creating "floaters" and color ghosts. | **Smart keyframe selector** (Laplacian sharpness + optical flow baseline) + **per-frame bilateral grid / appearance embedding** during splat training. |
| **Noisy measurements on splats** | 3D Gaussians are fuzzy volumetric clouds, so direct raycasting produces inaccurate distances and fails on thin edges. | **Dual representation**: train with **2D Gaussian Splatting (2DGS) / Depth-Normal Regularized 3DGS** to export both a compressed `.spz` splat (photorealism) and a **TSDF surface mesh `.glb`** (exact raycasting, collision & floorplan slicing). |

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Client["Client Layer (Browser / Mobile Web)"]
        Upload["Guided Capture & Chunked Upload UI"]
        Viewer["Hybrid 3D Viewer (Three.js + Splat Renderer + Mesh Raycaster)"]
        Tools["Measurement, Calibration & 2D Floorplan Tools"]
    end

    subgraph Control["Control Plane (CPU Server)"]
        API["FastAPI Gateway & Auth"]
        PG[("PostgreSQL (Jobs, Scans, Measurements)")]
        Queue[("Redis + Celery / Job Queue")]
        Events["SSE / WebSocket Progress Stream"]
    end

    subgraph Storage["Object Storage & CDN"]
        S3[("S3 / Cloudflare R2 (Raw Video, .spz, .glb, Floorplan SVG)")]
    end

    subgraph GPU["GPU Compute Plane (NVIDIA CUDA Worker)"]
        S1["Stage 1: Frame QC & Optical Flow Keyframing"]
        S2["Stage 2: Learned SfM (HLOC / MASt3R) + Bundle Adjustment"]
        S3_Stage["Stage 3: Gravity Alignment & Metric Depth Scale Fit"]
        S4["Stage 4: Depth-Regularized 2DGS/3DGS Training (gsplat + MCMC)"]
        S5["Stage 5: TSDF Mesh Extraction, Floorplan Slicing & .spz Compression"]
        S1 --> S2 --> S3_Stage --> S4 --> S5
    end

    Upload -->|"Presigned PUT"| S3
    Upload -->|"Create Scan Job"| API
    API --> PG
    API --> Queue
    Queue -->|"Dispatch GPU Task"| S1
    S1 -.->|"Download Video"| S3
    S5 -->|"Upload Artifacts"| S3
    GPU -->|"Stage Metrics & Preview"| Events
    Events --> Viewer
    S3 -->|"Stream .spz + .glb"| Viewer
    Viewer <--> Tools
    Tools -->|"Save Measurements"| API
```

---

## 3. Deep Dive: The 5-Stage Computer Vision Pipeline

### Stage 1 — Intelligent Video Ingestion & Keyframe Selection
Extracting every Nth frame wastes compute on standing still and includes motion-blurred turns.
- **Decode & Metadata:** `FFmpeg` extracts frames + EXIF/container metadata (focal length hint, orientation, FPS).
- **Blur Rejection:** Compute Variance of Laplacian (or Tenengrad gradient) on each frame; partition video into temporal windows and pick the sharpest frame per window.
- **Parallax / Baseline Filtering:** Compute sparse optical flow (`Lucas-Kanade` / `RAFT`) between consecutive selected keyframes. Drop frames with near-zero translation (pure rotation or stationary pauses) to ensure strong triangulation baselines.
- **Target Budget:** 120–250 high-sharpness keyframes per room (downscaled to max 1600px long edge for reconstruction).

### Stage 2 — Camera Pose Estimation & Geometry Initialization
- **Primary Path (HLOC + PyCOLMAP):**
  1. **Retrieval:** `NetVLAD` or `EigenPlaces` finds overlapping image pairs (scales $O(N)$ instead of $O(N^2)$ exhaustive matching, crucial for loop closure when walking full circle around a room).
  2. **Extraction & Matching:** `SuperPoint` (or `DISK`) local features + `LightGlue` neural matcher—dramatically outperforms SIFT on indoor drywall, wood floors, and dim lighting.
  3. **Incremental / Global SfM:** `pycolmap` (or `GLOMAP` for 5–10× faster global SfM) solves camera intrinsics (shared radial distortion model) and 6-DoF extrinsics, followed by Bundle Adjustment.
- **Low-Texture Fallback / Dense Init (`MASt3R-SfM` / `VGGT`):**
  - If COLMAP registers < 80% of frames (e.g., an empty white room), switch to a feed-forward dense 3D transformer (`MASt3R` / `VGGT`) to recover camera poses and a dense initial point cloud directly.

### Stage 3 — World Alignment & Metric Scale Recovery
SfM outputs an arbitrary coordinate frame (tilted floor, unknown units). We canonicalize it into a **gravity-aligned, Y-up metric space (1 unit = 1 meter)**:
1. **Floor & Wall Orientation (Manhattan Alignment):**
   - Run `Depth Anything V2` or `UniDepth v2` + surface normal estimator (`DSINE` / `Metric3D v2`) on keyframes.
   - Fit the dominant horizontal plane via **RANSAC** on downward-facing normals + lowest point cluster → rotate scene so floor lies on $y = 0$.
   - Align the primary wall normal to the X/Z axes so dollhouse views and 2D floorplans are straight.
2. **Metric Scale Estimation (3-Tier Hierarchy):**
   - **Tier 1 (Best, < 1% error):** Native mobile capture metadata (ARKit/ARCore camera trajectory poses logged alongside video) gives true metric scale directly.
   - **Tier 2 (Zero-effort automatic, ~3–6% error):** Predict metric depth maps with `UniDepth v2` (or Apple `Depth Pro`) on 20–30 keyframes. Compute robust median scale factor $s = \text{median}\left(\frac{D_{\text{metric}}(u,v)}{D_{\text{SfM}}(u,v)}\right)$ across triangulated 3D points using Huber/RANSAC regression.
   - **Tier 3 (User 1-Click Calibration, ~1% error):** In the web viewer, the user can optionally click two points on a known reference (e.g., a standard 2.10m door frame, 0.90m desk, or a printed ArUco tag placed in the room) to snap the global scale multiplier $s$ in real time without retraining.

### Stage 4 — Photorealistic & Geometrically Accurate Splatting
Vanilla 3DGS produces great renders but messy geometry (floating blobs and misaligned surfaces inside rooms). We use a **geometry-regularized splatting architecture** built on `gsplat` (CUDA-accelerated rasterizer):
- **Representation:** **2D Gaussian Splatting (2DGS)** (flat surfel disks) or **Depth-Normal Regularized 3DGS** with:
  - Photometric loss: $(1-\lambda)\mathcal{L}_1 + \lambda \mathcal{L}_{\text{D-SSIM}}$
  - Monocular depth & normal supervision loss (prevents walls from collapsing or floating)
  - Distortions & opacity entropy regularization (eliminates wispy indoor floaters)
- **Auto-Exposure Compensation:** Per-camera **bilateral grid** (as in Nerfstudio's `splatfacto`) models phone exposure/white-balance shifts across frames so sunny windows don't corrupt wall colors.
- **Bounded Memory with 3DGS-MCMC:** Replace naive split/clone heuristics with **MCMC (Markov Chain Monte Carlo) densification**, allowing a hard cap on Gaussian count (e.g., `max_gaussians = 600,000` for standard rooms, `1,200,000` for large spaces). Guarantees predictable VRAM and smooth web rendering.

### Stage 5 — Dual-Artifact Export & Floorplan Extraction

```mermaid
flowchart LR
    Model["Trained 2DGS / 3DGS Checkpoint"] --> Visual["Visual Asset Pipeline"]
    Model --> Geo["Metric Geometry Pipeline"]

    Visual --> Prune["Prune low-opacity & outlier floaters"]
    Prune --> Quant["Quantize SH + Positions + Scales"]
    Quant --> SPZ["scene.spz (~10-25 MB, 90% smaller than .ply)"]

    Geo --> Render["Render Multi-View Metric Depth + Normals"]
    Render --> TSDF["Open3D Scalable TSDF Volume Integration"]
    TSDF --> Mesh["Marching Cubes + Quadric Decimation -> collision.glb (~3-8 MB)"]
    TSDF --> Slice["Horizontal Slice (y = 1.0m to 1.5m) + Wall Vectorization"]
    Slice --> Floor["floorplan.svg / floorplan.json (Room Dimensions & Area)"]
```

---

## 4. Hybrid Web Viewer & Measurement Architecture

Rendering only splats makes clicking a wall corner unreliable. Rendering only a mesh looks synthetic and low-detail. The frontend fuses both inside one synchronized **Three.js** scene graph:

1. **Photorealistic Splat Layer:** Renders `scene.spz` using `@sparkjsdev/spark` (or `GaussianSplats3D` / PlayCanvas) with WebGL2/WebGPU radix-sorted depth blending.
2. **Invisible / Toggleable Metric Mesh Layer:** Loads `collision.glb` in the exact same metric coordinate space (`1 Three.js unit = 1 meter`).
   - **Raycasting & Snapping:** Pointer clicks raycast against `collision.glb` (accelerated via `three-mesh-bvh`) to return exact 3D points $(x, y, z)$ and surface normals $\vec{n}$, enabling:
     - **Point-to-Point Tape Measure** (Euclidean + horizontal/vertical deltas)
     - **Polygon Floor Area & Perimeter** (projected onto $y = 0$ floor plane)
     - **Wall-to-Wall Laser Measure** (shoot ray along clicked surface normal to opposite wall)
   - **Navigation Modes:**
     - *Dollhouse Orbit* (with automated ceiling backface-culling / Y-clipping slider so you can peer inside from above)
     - *First-Person Walkthrough* (WASD + eye-height $y = 1.6\text{m}$ + collision against `collision.glb` so you don't walk through walls)
     - *X-Ray / Mesh Compare* (split-screen wipe between photorealistic splats and metric wireframe/normals)
3. **2D Floorplan Overlay:** Synchronized minimap showing camera frustum position and room dimensions in meters/feet.

---

## 5. Data Model

```mermaid
erDiagram
    SCAN_JOB ||--o{ STAGE_RUN : "tracks"
    SCAN_JOB ||--o| SCENE_ASSET : "produces"
    SCENE_ASSET ||--o{ MEASUREMENT : "contains"
    SCENE_ASSET ||--o| CALIBRATION : "scaled_by"

    SCAN_JOB {
        uuid id PK
        string title
        string status "queued, extracting, sfm, aligning, training, exporting, ready, failed"
        int progressPct
        string videoObjectKey
        json videoMetadata "fps, resolution, duration"
        datetime createdAt
        datetime completedAt
    }
    STAGE_RUN {
        uuid id PK
        uuid scanJobId FK
        string stageName
        float durationSec
        float vramPeakGb
        json metrics "registeredFrames, psnr, ssim, numGaussians"
        string errorLog
    }
    SCENE_ASSET {
        uuid id PK
        uuid scanJobId FK
        string splatUrl ".spz"
        string meshUrl ".glb"
        string floorplanUrl ".svg"
        string thumbnailUrl
        json boundsMinMax "metric AABB"
        float estimatedFloorAreaSqm
    }
    CALIBRATION {
        uuid id PK
        uuid sceneAssetId FK
        string method "arkit, unidepth, manual_reference"
        float scaleMultiplier
        json referencePoints
    }
    MEASUREMENT {
        uuid id PK
        uuid sceneAssetId FK
        string type "distance, area, height, note"
        string label
        json points3d
        float valueMetric
    }
```

---

## 6. Recommended Tech Stack

| Layer | Technology | Rationale |
|---|---|---|
| **CV / Reconstruction** | Python 3.11, PyTorch 2.4+, CUDA 12.4 | Standard GPU ecosystem |
| **SfM / Poses** | `hloc` (SuperPoint + LightGlue) + `pycolmap` / `GLOMAP` (+ optional `MASt3R`) | Handles blank indoor walls where vanilla COLMAP fails |
| **Metric Depth** | `UniDepth v2` or `Depth Anything V2 (Metric Indoor)` | Zero-shot indoor metric scale recovery |
| **Gaussian Splatting** | `gsplat` (v1.4+) with 2DGS / MCMC & bilateral grid | 4× less VRAM and faster than original Inria codebase; Apache-2.0 licensed |
| **Mesh & Floorplan** | `Open3D` (Scalable TSDF + Marching Cubes) + `Shapely` / `OpenCV` | Clean watertight surfaces + vectorized 2D wall outlines |
| **Compression** | `spz` (Niantic open format) | 90%+ smaller than raw `.ply` with negligible visual loss |
| **API & Orchestration** | FastAPI + Celery + Redis + PostgreSQL | Clean async GPU job management + SSE progress updates |
| **Object Storage** | Cloudflare R2 / AWS S3 (MinIO locally) | Direct browser upload/download via presigned URLs |
| **3D Web Frontend** | React + TypeScript + Vite + Three.js + `three-mesh-bvh` + `@sparkjsdev/spark` | High-FPS hybrid splat + BVH-accelerated mesh raycasting |
| **GPU Deployment** | Docker (`nvidia/cuda:12.4`) → Local GPU or Modal / RunPod Serverless | Pay-per-second serverless GPUs (RTX 4090 / L40S) in production |

---

## 7. Monorepo Structure

```text
iran-aye/
├─ apps/
│  ├─ web/                      # React + Three.js hybrid 3D viewer & measurement UI
│  │  ├─ src/viewer/            # SplatLoader, MeshRaycaster, CameraRig, ClippingPlane
│  │  ├─ src/tools/             # TapeMeasure, AreaTool, CalibrationModal, Floorplan2D
│  │  └─ src/pages/             # CaptureGuide, UploadQueue, RoomViewer
│  └─ api/                      # FastAPI control plane (jobs, presigned URLs, SSE, measurements)
├─ services/
│  └─ pipeline/                 # GPU Computer Vision Worker (runnable standalone via CLI too)
│     ├─ stages/
│     │  ├─ 01_keyframes.py     # FFmpeg + Laplacian sharpness + optical flow filtering
│     │  ├─ 02_sfm.py           # HLOC (SuperPoint+LightGlue) + pycolmap/GLOMAP + MASt3R fallback
│     │  ├─ 03_metric_align.py  # UniDepth scale fit + Manhattan floor/wall RANSAC alignment
│     │  ├─ 04_train_splat.py   # gsplat 2DGS/3DGS + depth-normal reg + MCMC + bilateral grid
│     │  └─ 05_export.py        # .spz compression + TSDF .glb mesh + 2D floorplan SVG
│     ├─ eval/                  # PSNR/SSIM/LPIPS + metric tape-measure benchmark harness
│     └─ worker.py              # Celery GPU task consumer
├─ infra/
│  ├─ docker-compose.yml        # Postgres, Redis, MinIO, API, Web, GPU Worker
│  └─ Dockerfile.gpu            # CUDA 12.4 + PyTorch + gsplat + pycolmap + Open3D
└─ docs/
   └─ capture_guidelines.md     # How to film a room for best reconstruction quality
```

---

## 8. Hardware Budgets, Performance Targets & Evaluation

### Compute & VRAM Profiles
| Profile | GPU | Keyframes | Max Gaussians | Est. Pipeline Time |
|---|---|---|---|---|
| **Fast / Dev** | RTX 3060 / T4 (12–16 GB) | 100 frames (1080p→1280px) | 400k | ~6–9 min |
| **Production** | RTX 4090 / L40S (24–48 GB) | 200 frames (1600px) | 1.0M | ~2.5–4.5 min |

### Verification & Quality Benchmarks
Every pipeline run holds out **10% of keyframes** (validation split) and logs automated quality gates:
- **Photometric Fidelity:** PSNR > 26 dB, SSIM > 0.85, LPIPS < 0.20 on held-out indoor views.
- **Geometric / Metric Accuracy:** Relative distance error < 5% (automatic depth scale) and < 1.5% (after 1-click reference calibration), validated against physical tape-measure ground truth or **ScanNet++** indoor benchmarks.
- **Web Performance:** Compressed `.spz` < 25 MB, `.glb` collision mesh < 8 MB, viewer renders at ≥ 60 FPS on desktop / ≥ 30 FPS on modern mobile browsers.

---

## 9. Phased Build Roadmap

| Phase | Milestone | Deliverable |
|---|---|---|
| **Phase 1** | **Core Offline CV Pipeline (CLI)** | Input a phone `.mp4` → smart keyframes → HLOC/COLMAP poses → `gsplat` training → `.ply` / `.spz` output + PSNR/SSIM eval report. |
| **Phase 2** | **Metric Scale & Geometry Engine** | Add Manhattan floor alignment, `UniDepth v2` scale fitting, TSDF mesh extraction (`.glb`), and 2D floorplan slicer. |
| **Phase 3** | **Hybrid 3D Web Viewer** | Three.js app rendering `.spz` + invisible BVH `.glb` with Dollhouse clipping, Walkthrough mode, Tape Measure, Area tool, and 1-click Scale Calibration. |
| **Phase 4** | **Full-Stack Async Platform** | FastAPI + Celery/Redis + MinIO/R2 + Dockerized GPU worker with live SSE stage progress and persisted measurements. |
| **Phase 5** | **Advanced Research Extensions** | (Optional) **3D Semantic Segmentation** (lift SAM2 masks into 3D Gaussians so you can click *"delete sofa"* or *"measure bed"*), or **Virtual Furniture Placement** with realistic lighting. |

---

## Open Decisions Before We Start Building

1. **GPU Environment:** Do you have a local **NVIDIA GPU** (and how much VRAM), or should we target a **cloud GPU** setup (e.g., Google Colab / Kaggle / Modal / RunPod) alongside a local web viewer?
2. **Starting Point:** Do you want to start by building **Phase 1 (the Python CV pipeline CLI)** first, or scaffold the **full monorepo** (CV pipeline + FastAPI + Three.js viewer)?
3. **Capture Source:** Standard phone video (Android/iPhone `.mp4`/`.mov`) only, or do you also have an iPhone Pro with LiDAR?
