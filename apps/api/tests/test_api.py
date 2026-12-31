"""Integration tests for the Ìran-Àyè FastAPI control plane."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import DEMO_SCAN_ID


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_demo_scene_seeded(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    scans = client.get("/api/scans")
    assert scans.status_code == 200
    ids = [s["id"] for s in scans.json()]
    assert DEMO_SCAN_ID in ids

    demo = client.get(f"/api/scans/{DEMO_SCAN_ID}").json()
    assert demo["status"] == "ready"
    assert demo["scene_asset"]["mesh_url"].endswith("collision.glb")
    assert demo["scene_asset"]["splat_url"].endswith("scene.spz")
    assert demo["scene_asset"]["estimated_floor_area_sqm"] == pytest.approx(22.68, abs=0.1)


def test_floorplan_and_static_assets_accessible(client: TestClient):
    fp = client.get(f"/api/scans/{DEMO_SCAN_ID}/floorplan")
    assert fp.status_code == 200
    assert fp.json()["ceiling_height_m"] == pytest.approx(2.8, abs=0.05)

    glb = client.get(f"/storage/scans/{DEMO_SCAN_ID}/collision.glb")
    assert glb.status_code == 200
    assert glb.content[:4] == b"glTF"


def test_measurement_crud_and_calibration(client: TestClient):
    created = client.post(
        f"/api/scans/{DEMO_SCAN_ID}/measurements",
        json={
            "type": "distance",
            "label": "Sofa Width",
            "points_3d": [[-1.47, 0.4, 0.82], [0.78, 0.4, 0.82]],
            "value_metric": 2.25,
        },
    )
    assert created.status_code == 201
    mid = created.json()["id"]

    listed = client.get(f"/api/scans/{DEMO_SCAN_ID}/measurements").json()
    assert any(m["id"] == mid for m in listed)

    cal = client.post(
        f"/api/scans/{DEMO_SCAN_ID}/calibration",
        json={
            "method": "manual_reference",
            "scale_multiplier": 1.02,
            "reference_points": [[0.0, 0.0, 2.1], [0.0, 2.1, 2.1]],
            "reference_distance_m": 2.14,
        },
    )
    assert cal.status_code == 200
    assert cal.json()["scale_multiplier"] == pytest.approx(1.02)

    # Restore scale to 1.0 for clean demo state
    client.post(
        f"/api/scans/{DEMO_SCAN_ID}/calibration",
        json={"method": "synthetic_metric", "scale_multiplier": 1.0, "reference_points": []},
    )
    deleted = client.delete(f"/api/scans/{DEMO_SCAN_ID}/measurements/{mid}")
    assert deleted.status_code == 204


def test_create_scan_and_stage_webhook(client: TestClient):
    create = client.post("/api/scans", json={"title": "Bedroom Walkthrough", "profile": "fast"})
    assert create.status_code == 201
    scan_id = create.json()["id"]

    upd = client.post(
        f"/api/scans/{scan_id}/stage-update",
        json={"stage": "02_sfm", "status": "sfm", "progress_pct": 35, "metrics": {"registered_ratio": 0.96}},
    )
    assert upd.status_code == 200
    assert upd.json()["progress_pct"] == 35
    assert upd.json()["status"] == "sfm"

    client.delete(f"/api/scans/{scan_id}")


def test_import_colab_gpu_bundle_zip(client: TestClient):
    import io
    import zipfile
    from pathlib import Path
    from app.config import settings

    demo_dir = settings.storage_dir / "scans" / DEMO_SCAN_ID
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for fname in ("scene.spz", "collision.glb", "floorplan.svg", "floorplan.json"):
            zf.write(demo_dir / fname, arcname=fname)
    buf.seek(0)

    created = client.post("/api/scans", json={"title": "Colab GPU Import Test", "profile": "production"})
    assert created.status_code == 201
    scan_id = created.json()["id"]

    imp = client.post(
        f"/api/scans/{scan_id}/import-bundle",
        files={"file": ("iran_aye_bundle.zip", buf.getvalue(), "application/zip")},
    )
    assert imp.status_code == 200
    body = imp.json()
    assert body["status"] == "ready"
    assert body["scene_asset"]["splat_url"].endswith("scene.spz")
    assert body["scene_asset"]["mesh_url"].endswith("collision.glb")
    assert body["scene_asset"]["estimated_floor_area_sqm"] == pytest.approx(22.68, abs=0.1)

    client.delete(f"/api/scans/{scan_id}")
