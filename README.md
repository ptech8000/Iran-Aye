# Ìran-Àyè (`iran-aye`)

**Spatial Vision** — Turn a 45–90 second handheld phone video into a photorealistic 3D Gaussian Splat (`.spz`), a metric watertight collision mesh (`.glb`), interactive 3D measurements, and a vectorized 2D floorplan (`.svg` / `.json`).

See [room_reconstruction_architecture.md](./room_reconstruction_architecture.md) for the full system design.

---

## Monorepo Layout

```text
iran-aye/
├─ apps/
│  ├─ web/                      # React + TypeScript + Three.js hybrid 3D viewer & measurement UI
│  └─ api/                      # FastAPI control plane (jobs, uploads, SSE progress, calibration, measurements)
├─ services/
│  └─ pipeline/                 # 5-stage GPU Computer Vision pipeline (CLI + Celery + Modal + Colab)
├─ infra/
│  ├─ docker-compose.yml        # Local full-stack orchestration (Postgres, Redis, MinIO, API, Web, GPU worker)
│  ├─ Dockerfile.gpu            # CUDA 12.4 + PyTorch + HLOC/pycolmap + gsplat + Open3D image
│  └─ modal_worker.py           # Serverless NVIDIA L40S/A10G GPU runner on Modal.com
├─ notebooks/
│  └─ iran_aye_colab.ipynb      # Zero-setup Google Colab / Kaggle GPU notebook
└─ docs/
   └─ capture_guidelines.md     # How to film a room with Android/iPhone for clean reconstruction
```

---

## Quick Start (Local Web Viewer + FastAPI, No GPU Required)

The repository ships with a deterministic metric demo room generator and pre-seeded **Studio Living Room** scene so you can explore the hybrid 3D viewer, BVH raycasting measurements, 1-click reference calibration, 2D floorplan minimap, and scan upload queue immediately on any CPU machine.

### 1. Start the FastAPI Backend (`apps/api`)

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ./services/pipeline
pip install -r ./apps/api/requirements.txt
uvicorn app.main:app --app-dir apps/api --reload --port 8000
```

### 2. Start the Hybrid 3D Web Viewer (`apps/web`)

```bash
cd apps/web
npm install
npm run dev
```

Open `http://localhost:5173` — the viewer automatically connects to the FastAPI backend on `http://localhost:8000`.

---

## Running Real Phone Videos on Cloud GPUs

Because Gaussian Splatting and neural feature matching require an NVIDIA CUDA GPU, three cloud-ready runners are included:

1. **Modal Serverless GPU (Recommended for API integration):**
   ```bash
   pip install modal
   modal setup
   modal deploy infra/modal_worker.py
   ```
   Set `GPU_WEBHOOK_URL` in `apps/api/.env` to the deployed Modal endpoint URL so newly uploaded phone videos dispatch automatically to an NVIDIA L40S/A10G GPU and stream live stage updates back via SSE.
2. **Google Colab / Kaggle (Free/Low-cost interactive GPU):**
   Open `notebooks/iran_aye_colab.ipynb` in Google Colab (T4 / L4 / A100 runtime), upload your phone `.mp4`/`.mov`, and download the resulting bundle (`scene.spz`, `collision.glb`, `floorplan.svg`, `metadata.json`) directly into the local Web Viewer.
3. **Docker / RunPod / Local CUDA Machine:**
   ```bash
   docker compose -f infra/docker-compose.yml up --build
   ```

---

## 5-Stage CV Pipeline CLI

Run any phone video through the standalone pipeline on a CUDA machine:

```bash
iran-aye-run --video room_walkthrough.mp4 --output ./runs/living_room --profile fast
```

Or generate a synthetic metric test scene on CPU (useful for testing viewer/export without a GPU):

```bash
iran-aye-run --demo --output ./runs/demo_room
```
