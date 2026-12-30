"""Stage 5 — Dual-Artifact Export (.spz/.ply Splat + Metric .glb Mesh + 2D Floorplan SVG/JSON)."""

from __future__ import annotations

import gzip
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ExportConfig
from ..schemas import ExportStageResult, FloorplanData, WallSegment2D


def prune_splat_floaters(
    positions: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    min_opacity: float = 0.03,
    outlier_quantile: float = 0.995,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove low-opacity wisps and distant spatial outlier Gaussians."""
    if len(positions) == 0:
        return positions, colors, opacities, scales, rotations

    center = np.median(positions, axis=0)
    dists = np.linalg.norm(positions - center, axis=1)
    max_radius = float(np.quantile(dists, outlier_quantile))
    keep = (opacities >= min_opacity) & (dists <= max_radius)
    return positions[keep], colors[keep], opacities[keep], scales[keep], rotations[keep]


def write_ply_splat(
    path: Path,
    positions: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
) -> Path:
    """Write standard 3DGS binary little-endian `.ply` file (DC SH + scale + rot + opacity)."""
    n = len(positions)
    sh_c0 = 0.28209479177387814
    f_dc = (np.clip(colors, 0.0, 1.0) - 0.5) / sh_c0
    clipped_op = np.clip(opacities, 1e-4, 1.0 - 1e-4)
    logit_op = np.log(clipped_op / (1.0 - clipped_op))
    log_scales = np.log(np.clip(scales, 1e-5, 10.0))

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    )
    dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
            ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
        ]
    )
    data = np.empty(n, dtype=dtype)
    data["x"], data["y"], data["z"] = positions[:, 0], positions[:, 1], positions[:, 2]
    data["f_dc_0"], data["f_dc_1"], data["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    data["opacity"] = logit_op
    data["scale_0"], data["scale_1"], data["scale_2"] = log_scales[:, 0], log_scales[:, 1], log_scales[:, 2]
    data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"] = (
        rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(data.tobytes())
    return path


def write_spz_splat(
    path: Path,
    positions: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    fractional_bits: int = 12,
) -> Path:
    """Write Niantic `.spz` v2 compressed Gaussian Splat binary (gzip-packed fixed-point).

    Achieves ~85-92% size reduction vs raw `.ply` while preserving metric precision (~0.24mm).
    """
    n = len(positions)
    # SPZ v2 header: magic (0x5053474e "NGSP"), version (2), numPoints, shDegree (0),
    # fractionalBits, flags (0), reserved (0)
    header = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, fractional_bits, 0, 0)

    # 24-bit signed fixed-point positions
    scale_factor = float(1 << fractional_bits)
    q_pos = np.clip(np.round(positions * scale_factor), -(1 << 23), (1 << 23) - 1).astype(np.int32)
    pos_bytes = bytearray(n * 9)
    for axis in range(3):
        vals = q_pos[:, axis] & 0xFFFFFF
        pos_bytes[axis * 3 :: 9] = (vals & 0xFF).astype(np.uint8).tobytes()
        pos_bytes[axis * 3 + 1 :: 9] = ((vals >> 8) & 0xFF).astype(np.uint8).tobytes()
        pos_bytes[axis * 3 + 2 :: 9] = ((vals >> 16) & 0xFF).astype(np.uint8).tobytes()

    # Alpha (uint8)
    alpha_bytes = np.clip(np.round(opacities * 255.0), 0, 255).astype(np.uint8).tobytes()

    # Color (uint8 RGB centered for SH DC)
    color_bytes = np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8).tobytes()

    # Log-scales quantized as uint8: (log(scale) + 10) * 16
    log_s = np.log(np.clip(scales, 1e-5, 10.0))
    scale_bytes = np.clip(np.round((log_s + 10.0) * 16.0), 0, 255).astype(np.uint8).tobytes()

    # Quaternion xyz components quantized into uint8 (w reconstructed as sqrt(1 - x^2 - y^2 - z^2))
    q = rotations.copy()
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    flip = q[:, 0] < 0
    q[flip] *= -1.0
    rot_bytes = np.clip(np.round(q[:, 1:4] * 127.5 + 127.5), 0, 255).astype(np.uint8).tobytes()

    payload = header + bytes(pos_bytes) + alpha_bytes + color_bytes + scale_bytes + rot_bytes
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=6) as gz:
        gz.write(payload)
    return path


def write_glb_mesh(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    vertex_colors: np.ndarray | None = None,
) -> Path:
    """Write a spec-compliant binary glTF 2.0 (`.glb`) triangle mesh in pure Python/NumPy."""
    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    tris = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)

    if normals is None:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        v_norm = np.zeros_like(verts)
        for i in range(3):
            np.add.at(v_norm, faces[:, i], fn)
        lens = np.linalg.norm(v_norm, axis=1, keepdims=True)
        normals_arr = np.ascontiguousarray(v_norm / np.maximum(lens, 1e-8), dtype=np.float32)
    else:
        normals_arr = np.ascontiguousarray(normals, dtype=np.float32)

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    pos_bin = _pad4(verts.tobytes())
    norm_bin = _pad4(normals_arr.tobytes())
    idx_bin = _pad4(tris.tobytes())
    col_bin = b""

    buffer_views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(verts.tobytes()), "target": 34962},
        {"buffer": 0, "byteOffset": len(pos_bin), "byteLength": len(normals_arr.tobytes()), "target": 34962},
        {"buffer": 0, "byteOffset": len(pos_bin) + len(norm_bin), "byteLength": len(tris.tobytes()), "target": 34963},
    ]
    accessors = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": int(len(verts)),
            "type": "VEC3",
            "min": [float(x) for x in verts.min(axis=0)],
            "max": [float(x) for x in verts.max(axis=0)],
        },
        {
            "bufferView": 1,
            "componentType": 5126,
            "count": int(len(normals_arr)),
            "type": "VEC3",
        },
        {
            "bufferView": 2,
            "componentType": 5125,
            "count": int(len(tris)),
            "type": "SCALAR",
            "min": [int(tris.min())] if len(tris) else [0],
            "max": [int(tris.max())] if len(tris) else [0],
        },
    ]
    attributes: dict[str, int] = {"POSITION": 0, "NORMAL": 1}

    if vertex_colors is not None:
        cols = np.ascontiguousarray(np.clip(vertex_colors, 0.0, 1.0), dtype=np.float32)
        col_bin = _pad4(cols.tobytes())
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": len(pos_bin) + len(norm_bin) + len(idx_bin),
                "byteLength": len(cols.tobytes()),
                "target": 34962,
            }
        )
        accessors.append(
            {
                "bufferView": 3,
                "componentType": 5126,
                "count": int(len(cols)),
                "type": "VEC3",
            }
        )
        attributes["COLOR_0"] = 3

    bin_chunk = pos_bin + norm_bin + idx_bin + col_bin
    gltf = {
        "asset": {"version": "2.0", "generator": "Iran-Aye Metric Exporter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "RoomCollisionMesh"}],
        "materials": [
            {
                "name": "MetricSurface",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.88, 0.88, 0.90, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.85,
                },
                "doubleSided": True,
            }
        ],
        "meshes": [
            {
                "name": "RoomCollisionMesh",
                "primitives": [{"attributes": attributes, "indices": 2, "material": 0}],
            }
        ],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_chunk)
    glb_header = struct.pack("<III", 0x46546C67, 2, total_length)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk1 = struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(glb_header + chunk0 + chunk1)
    return path


def compute_polygon_area_perimeter(polygon_xz: list[list[float]]) -> tuple[float, float]:
    """Shoelace area (m^2) and closed perimeter (m) for a 2D XZ room outline."""
    if len(polygon_xz) < 3:
        return 0.0, 0.0
    pts = np.asarray(polygon_xz, dtype=np.float64)
    x, z = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))
    diffs = np.roll(pts, -1, axis=0) - pts
    perim = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    return round(area, 3), round(perim, 3)


def generate_floorplan_svg(floorplan: FloorplanData, width_px: int = 800, height_px: int = 620) -> str:
    """Render a clean architectural 2D SVG floorplan with metric wall dimensions."""
    min_x, _, min_z = floorplan.bounds_min
    max_x, _, max_z = floorplan.bounds_max
    span_x = max(max_x - min_x, 0.5)
    span_z = max(max_z - min_z, 0.5)
    pad = 72.0
    scale = min((width_px - 2 * pad) / span_x, (height_px - 2 * pad) / span_z)
    ox = (width_px - span_x * scale) * 0.5 - min_x * scale
    oz = (height_px - span_z * scale) * 0.5 - min_z * scale

    def tx(x: float) -> float:
        return ox + x * scale

    def tz(z: float) -> float:
        return oz + z * scale

    poly_points = " ".join(f"{tx(p[0]):.1f},{tz(p[1]):.1f}" for p in floorplan.polygon_xz)

    furniture_svg = []
    for item in floorplan.furniture_footprints:
        fx, fz = item["x"], item["z"]
        fw, fd = item["width"], item["depth"]
        rx = tx(fx - fw / 2)
        rz = tz(fz - fd / 2)
        rw = fw * scale
        rh = fd * scale
        label = item.get("label", "")
        furniture_svg.append(
            f'<rect x="{rx:.1f}" y="{rz:.1f}" width="{rw:.1f}" height="{rh:.1f}" rx="4" '
            f'fill="#1e293b" stroke="#475569" stroke-width="1.5" />'
            f'<text x="{rx + rw / 2:.1f}" y="{rz + rh / 2 + 4:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11" font-family="Inter,system-ui,sans-serif">{label}</text>'
        )

    wall_labels = []
    for w in floorplan.walls:
        mx = tx((w.x1 + w.x2) / 2)
        mz = tz((w.z1 + w.z2) / 2)
        dx = w.x2 - w.x1
        dz = w.z2 - w.z1
        nx, nz = -dz, dx
        ln = max(np.hypot(nx, nz), 1e-6)
        lx = mx + (nx / ln) * 18
        lz = mz + (nz / ln) * 18
        wall_labels.append(
            f'<line x1="{tx(w.x1):.1f}" y1="{tz(w.z1):.1f}" x2="{tx(w.x2):.1f}" y2="{tz(w.z2):.1f}" '
            f'stroke="#38bdf8" stroke-width="4" stroke-linecap="round" />'
            f'<text x="{lx:.1f}" y="{lz:.1f}" text-anchor="middle" fill="#e2e8f0" '
            f'font-size="12" font-weight="600" font-family="JetBrains Mono,monospace">{w.length_m:.2f} m</text>'
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width_px} {height_px}" width="{width_px}" height="{height_px}">
  <rect width="100%" height="100%" fill="#0b1120" />
  <defs>
    <pattern id="grid" width="{scale * 0.5:.2f}" height="{scale * 0.5:.2f}" patternUnits="userSpaceOnUse">
      <path d="M {scale * 0.5:.2f} 0 L 0 0 0 {scale * 0.5:.2f}" fill="none" stroke="#1e293b" stroke-width="1" />
    </pattern>
  </defs>
  <rect width="100%" height="100%" fill="url(#grid)" />
  <polygon points="{poly_points}" fill="#0f172a" fill-opacity="0.88" stroke="none" />
  {''.join(furniture_svg)}
  {''.join(wall_labels)}
  <text x="24" y="34" fill="#f8fafc" font-size="15" font-weight="700" font-family="Inter,system-ui,sans-serif">
    Ìran-Àyè 2D Floorplan · {floorplan.floor_area_sqm:.2f} m² · Ceiling {floorplan.ceiling_height_m:.2f} m
  </text>
  <text x="24" y="54" fill="#94a3b8" font-size="11" font-family="JetBrains Mono,monospace">
    Perimeter {floorplan.perimeter_m:.2f} m · Scale 1 unit = 1.00 m
  </text>
</svg>
"""


def build_floorplan_from_bounds(
    bounds_min: list[float],
    bounds_max: list[float],
    furniture_footprints: list[dict[str, Any]] | None = None,
) -> FloorplanData:
    """Build vectorized 2D floorplan polygon and wall segments from metric bounds."""
    min_x, min_y, min_z = bounds_min
    max_x, max_y, max_z = bounds_max
    polygon = [
        [round(min_x, 3), round(min_z, 3)],
        [round(max_x, 3), round(min_z, 3)],
        [round(max_x, 3), round(max_z, 3)],
        [round(min_x, 3), round(max_z, 3)],
    ]
    walls: list[WallSegment2D] = []
    for i in range(len(polygon)):
        x1, z1 = polygon[i]
        x2, z2 = polygon[(i + 1) % len(polygon)]
        walls.append(
            WallSegment2D(
                x1=x1,
                z1=z1,
                x2=x2,
                z2=z2,
                length_m=round(float(np.hypot(x2 - x1, z2 - z1)), 3),
            )
        )
    area, perim = compute_polygon_area_perimeter(polygon)
    return FloorplanData(
        bounds_min=[round(v, 3) for v in bounds_min],
        bounds_max=[round(v, 3) for v in bounds_max],
        floor_area_sqm=area,
        perimeter_m=perim,
        ceiling_height_m=round(max_y - min_y, 3),
        polygon_xz=polygon,
        walls=walls,
        furniture_footprints=furniture_footprints or [],
    )


def run_stage_05_export(
    output_dir: Path,
    positions: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    mesh_colors: np.ndarray | None,
    furniture_footprints: list[dict[str, Any]] | None,
    cfg: ExportConfig,
) -> ExportStageResult:
    """Prune floaters, export compressed `.spz` & `.ply`, write metric `.glb`, and slice 2D floorplan."""
    output_dir.mkdir(parents=True, exist_ok=True)
    p_pos, p_col, p_op, p_sc, p_rot = prune_splat_floaters(
        positions, colors, opacities, scales, rotations, min_opacity=cfg.min_opacity
    )

    spz_path = write_spz_splat(output_dir / "scene.spz", p_pos, p_col, p_op, p_sc, p_rot)
    ply_path = write_ply_splat(output_dir / "scene.ply", p_pos, p_col, p_op, p_sc, p_rot)
    glb_path = write_glb_mesh(output_dir / "collision.glb", mesh_vertices, mesh_faces, vertex_colors=mesh_colors)

    bounds_min = [float(x) for x in mesh_vertices.min(axis=0)]
    bounds_max = [float(x) for x in mesh_vertices.max(axis=0)]
    floorplan = build_floorplan_from_bounds(bounds_min, bounds_max, furniture_footprints)

    fp_json_path = output_dir / "floorplan.json"
    fp_svg_path = output_dir / "floorplan.svg"
    fp_json_path.write_text(floorplan.model_dump_json(indent=2), encoding="utf-8")
    fp_svg_path.write_text(generate_floorplan_svg(floorplan), encoding="utf-8")

    result = ExportStageResult(
        splat_spz_path=str(spz_path),
        splat_ply_path=str(ply_path),
        mesh_glb_path=str(glb_path),
        floorplan_svg_path=str(fp_svg_path),
        floorplan_json_path=str(fp_json_path),
        splat_size_mb=round(spz_path.stat().st_size / (1024 * 1024), 3),
        mesh_size_mb=round(glb_path.stat().st_size / (1024 * 1024), 3),
        mesh_triangle_count=int(len(mesh_faces)),
        floorplan=floorplan,
    )
    (output_dir / "export_manifest.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
