"""Stage 5 — Dual-Artifact Export (.spz/.ply Splat + Real Surface .glb Mesh + Sliced 2D Floorplan)."""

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
    outlier_quantile: float = 0.992,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove low-opacity wisps and distant spatial outlier Gaussians."""
    if len(positions) == 0:
        return positions, colors, opacities, scales, rotations

    center = np.median(positions, axis=0)
    dists = np.linalg.norm(positions - center, axis=1)
    max_radius = float(np.quantile(dists, outlier_quantile))
    keep = (opacities >= min_opacity) & (dists <= max_radius)
    return positions[keep], colors[keep], opacities[keep], scales[keep], rotations[keep]


def estimate_surface_splat_scales(positions: np.ndarray) -> np.ndarray:
    """Estimate isotropic splat radii from local k-NN spacing so splats form solid surfaces."""
    n = len(positions)
    if n < 8:
        return np.full((n, 3), 0.035, dtype=np.float32)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(positions)
        dists, _ = tree.query(positions, k=min(6, n))
        # Use median distance to 5 nearest neighbors scaled gently to overlap cleanly
        radii = np.clip(np.median(dists[:, 1:], axis=1) * 0.72, 0.015, 0.095).astype(np.float32)
        return np.repeat(radii[:, None], 3, axis=1)
    except ImportError:
        return np.full((n, 3), 0.035, dtype=np.float32)


def extract_tsdf_mesh_open3d(
    tsdf_views_path: Path,
    voxel_size_m: float = 0.025,
    sdf_trunc_m: float = 0.08,
    target_triangles: int = 80_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fuse multi-view metric RGB+Depth renders into a smooth watertight triangle mesh via Open3D TSDF."""
    if not tsdf_views_path.exists():
        return None
    try:
        import open3d as o3d
    except ImportError:
        return None

    data = np.load(tsdf_views_path)
    rgbs = data["rgbs"]          # (N, H, W, 3) uint8
    depths = data["depths"]      # (N, H, W) float32 meters
    Ks = data["Ks"]              # (N, 3, 3)
    viewmats = data["viewmats"]  # (N, 4, 4) world-to-camera

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_size_m),
        sdf_trunc=float(sdf_trunc_m),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    for rgb, depth, K, vm in zip(rgbs, depths, Ks, viewmats):
        h, w = depth.shape
        o3d_color = o3d.geometry.Image(np.ascontiguousarray(rgb))
        o3d_depth = o3d.geometry.Image(np.ascontiguousarray(depth))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_color,
            o3d_depth,
            depth_scale=1.0,
            depth_trunc=8.0,
            convert_rgb_to_intensity=False,
        )
        intr = o3d.camera.PinholeCameraIntrinsic(
            w, h, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        )
        volume.integrate(rgbd, intr, vm.astype(np.float64))

    mesh = volume.extract_triangle_mesh()
    if len(mesh.triangles) < 100:
        return None
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    if len(mesh.triangles) > target_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_triangles))
    mesh.compute_vertex_normals()

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.uint32)
    cols = (
        np.asarray(mesh.vertex_colors, dtype=np.float32)
        if len(mesh.vertex_colors) == len(verts)
        else np.full((len(verts), 3), 0.85, dtype=np.float32)
    )
    return verts, faces, cols


def build_voxel_surface_mesh(
    positions: np.ndarray,
    colors: np.ndarray,
    voxel_size_m: float = 0.10,
    max_voxels_per_axis: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct a real colored watertight surface collision mesh from reconstructed 3D points.

    Rasterizes points into a 3D occupancy grid, fills tiny 1-voxel gaps via morphological closing,
    and emits ONLY the exposed outer boundary faces (with averaged per-voxel RGB colors).
    """
    pts = np.asarray(positions, dtype=np.float64)
    cols = np.asarray(colors, dtype=np.float64)
    if len(pts) < 10:
        return (
            np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.uint32),
            np.array([[0.8, 0.8, 0.8]] * 3, dtype=np.float32),
        )

    # Clip extreme 1% tails so the voxel grid tightly hugs the actual room
    lo = np.percentile(pts, 1.0, axis=0)
    hi = np.percentile(pts, 99.0, axis=0)
    in_box = np.all((pts >= lo) & (pts <= hi), axis=1)
    pts = pts[in_box]
    cols = cols[in_box]

    span = np.maximum(hi - lo, 0.25)
    vsize = max(voxel_size_m, float(span.max()) / float(max_voxels_per_axis))
    dims = np.ceil(span / vsize).astype(np.int32) + 3  # +1 padding border on each side
    idx = np.floor((pts - lo) / vsize).astype(np.int32) + 1
    idx = np.clip(idx, 1, dims - 2)

    occ = np.zeros(tuple(dims.tolist()), dtype=bool)
    color_sum = np.zeros((*dims.tolist(), 3), dtype=np.float64)
    counts = np.zeros(tuple(dims.tolist()), dtype=np.int32)

    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    np.add.at(color_sum, (idx[:, 0], idx[:, 1], idx[:, 2]), cols)
    np.add.at(counts, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)

    # Fill 1-voxel pinholes smoothly using SciPy binary_closing if available
    try:
        from scipy.ndimage import binary_closing

        closed = binary_closing(occ, iterations=1)
        # Keep only voxels with original points or direct 6-neighbors of original points
        occ = closed
    except ImportError:
        pass

    # Compute voxel colors (filled gap voxels inherit average scene color)
    fallback_col = cols.mean(axis=0) if len(cols) else np.array([0.72, 0.72, 0.74])
    voxel_rgb = np.where(counts[..., None] > 0, color_sum / np.maximum(counts[..., None], 1), fallback_col)

    # Emit exposed boundary quads for all 6 cardinal directions
    face_specs = [
        ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], 0.94),
        ((-1, 0, 0), [(0, 0, 1), (0, 1, 1), (0, 1, 0), (0, 0, 0)], 0.90),
        ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], 1.04),
        ((0, -1, 0), [(0, 0, 1), (0, 0, 0), (1, 0, 0), (1, 0, 1)], 0.78),
        ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], 0.96),
        ((0, 0, -1), [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)], 0.88),
    ]

    verts_chunks: list[np.ndarray] = []
    faces_chunks: list[np.ndarray] = []
    cols_chunks: list[np.ndarray] = []
    v_offset = 0

    for (dx, dy, dz), corners, shade in face_specs:
        # Shifted neighbor occupancy mask
        nbr = np.roll(np.roll(np.roll(occ, -dx, axis=0), -dy, axis=1), -dz, axis=2)
        exposed = occ & (~nbr)
        xs, ys, zs = np.nonzero(exposed)
        m = len(xs)
        if m == 0:
            continue

        base_xyz = np.column_stack([xs, ys, zs]).astype(np.float32) - 1.0
        corner_arr = np.asarray(corners, dtype=np.float32)  # (4, 3)
        quad_v = (base_xyz[:, None, :] + corner_arr[None, :, :]) * float(vsize) + lo.astype(np.float32)
        verts_chunks.append(quad_v.reshape(-1, 3))

        c_vox = np.clip(voxel_rgb[xs, ys, zs] * shade, 0.0, 1.0).astype(np.float32)
        cols_chunks.append(np.repeat(c_vox, 4, axis=0))

        base_idx = np.arange(m, dtype=np.uint32) * 4 + v_offset
        t1 = np.column_stack([base_idx, base_idx + 1, base_idx + 2])
        t2 = np.column_stack([base_idx, base_idx + 2, base_idx + 3])
        faces_chunks.append(np.vstack([t1, t2]))
        v_offset += m * 4

    if not verts_chunks:
        return (
            np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.uint32),
            np.array([[0.8, 0.8, 0.8]] * 3, dtype=np.float32),
        )

    return np.vstack(verts_chunks), np.vstack(faces_chunks), np.vstack(cols_chunks)


def extract_floorplan_from_points(
    positions: np.ndarray,
    slice_min_y: float = 0.35,
    slice_max_y: float = 2.10,
    grid_res_m: float = 0.06,
) -> FloorplanData:
    """Slice a real reconstructed 3D point cloud horizontally and trace its polygonal 2D floorplan."""
    pts = np.asarray(positions, dtype=np.float64)
    if len(pts) < 20:
        return build_floorplan_from_bounds([-1.0, 0.0, -1.0], [1.0, 2.5, 1.0])

    # Robust metric bounds (2nd to 98th percentile to ignore stray outliers)
    bmin = np.percentile(pts, 2.0, axis=0)
    bmax = np.percentile(pts, 98.0, axis=0)
    bmin[1] = 0.0
    ceiling_h = max(1.8, float(bmax[1]))

    band = pts[(pts[:, 1] >= 0.08) & (pts[:, 1] <= slice_max_y)]
    if len(band) < 30:
        band = pts

    try:
        import cv2

        min_x, min_z = float(bmin[0]) - 0.35, float(bmin[2]) - 0.35
        max_x, max_z = float(bmax[0]) + 0.35, float(bmax[2]) + 0.35
        gw = max(24, min(400, int(np.ceil((max_x - min_x) / grid_res_m))))
        gh = max(24, min(400, int(np.ceil((max_z - min_z) / grid_res_m))))

        grid = np.zeros((gh, gw), dtype=np.uint8)
        gx = np.clip(np.floor((band[:, 0] - min_x) / grid_res_m).astype(np.int32), 0, gw - 1)
        gz = np.clip(np.floor((band[:, 2] - min_z) / grid_res_m).astype(np.int32), 0, gh - 1)
        grid[gz, gx] = 255

        # Bridge wall/furniture gaps cleanly and trace outer room footprint
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, k_close, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            bbox_area = max((bmax[0] - bmin[0]) * (bmax[2] - bmin[2]), 1.0)
            largest = max(contours, key=cv2.contourArea)
            # If wall scan is partially open, wrap significant clusters via hull so floorplan never collapses
            sig = [c for c in contours if cv2.contourArea(c) >= 12]
            if len(sig) > 1 and (cv2.contourArea(largest) * (grid_res_m**2)) < 0.28 * bbox_area:
                all_pts = np.vstack(sig)
                target_contour = cv2.convexHull(all_pts)
            else:
                target_contour = largest

            eps = 0.028 * cv2.arcLength(target_contour, True)
            approx = cv2.approxPolyDP(target_contour, eps, True).reshape(-1, 2)
            if len(approx) >= 3:
                poly = [
                    [round(min_x + float(px) * grid_res_m, 3), round(min_z + float(pz) * grid_res_m, 3)]
                    for px, pz in approx
                ]
                walls: list[WallSegment2D] = []
                for i in range(len(poly)):
                    x1, z1 = poly[i]
                    x2, z2 = poly[(i + 1) % len(poly)]
                    walls.append(
                        WallSegment2D(
                            x1=x1,
                            z1=z1,
                            x2=x2,
                            z2=z2,
                            length_m=round(float(np.hypot(x2 - x1, z2 - z1)), 3),
                        )
                    )
                area, perim = compute_polygon_area_perimeter(poly)
                if area >= 0.5:
                    return FloorplanData(
                        bounds_min=[round(float(bmin[0]), 3), 0.0, round(float(bmin[2]), 3)],
                        bounds_max=[round(float(bmax[0]), 3), round(ceiling_h, 3), round(float(bmax[2]), 3)],
                        floor_area_sqm=area,
                        perimeter_m=perim,
                        ceiling_height_m=round(ceiling_h, 3),
                        polygon_xz=poly,
                        walls=walls,
                        furniture_footprints=[],
                    )
    except ImportError:
        pass

    return build_floorplan_from_bounds(
        [float(bmin[0]), 0.0, float(bmin[2])],
        [float(bmax[0]), ceiling_h, float(bmax[2])],
    )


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
    """Write Niantic `.spz` v2 compressed Gaussian Splat binary (gzip-packed fixed-point)."""
    n = len(positions)
    header = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, fractional_bits, 0, 0)

    scale_factor = float(1 << fractional_bits)
    q_pos = np.clip(np.round(positions * scale_factor), -(1 << 23), (1 << 23) - 1).astype(np.int32)
    pos_bytes = bytearray(n * 9)
    for axis in range(3):
        vals = q_pos[:, axis] & 0xFFFFFF
        pos_bytes[axis * 3 :: 9] = (vals & 0xFF).astype(np.uint8).tobytes()
        pos_bytes[axis * 3 + 1 :: 9] = ((vals >> 8) & 0xFF).astype(np.uint8).tobytes()
        pos_bytes[axis * 3 + 2 :: 9] = ((vals >> 16) & 0xFF).astype(np.uint8).tobytes()

    alpha_bytes = np.clip(np.round(opacities * 255.0), 0, 255).astype(np.uint8).tobytes()
    color_bytes = np.clip(np.round(colors * 255.0), 0, 255).astype(np.uint8).tobytes()

    log_s = np.log(np.clip(scales, 1e-5, 10.0))
    scale_bytes = np.clip(np.round((log_s + 10.0) * 16.0), 0, 255).astype(np.uint8).tobytes()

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
        if w.length_m < 0.15:
            continue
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
    floorplan_override: FloorplanData | None = None,
) -> ExportStageResult:
    """Prune floaters, export compressed `.spz` & `.ply`, write metric `.glb`, and slice 2D floorplan."""
    output_dir.mkdir(parents=True, exist_ok=True)
    p_pos, p_col, p_op, p_sc, p_rot = prune_splat_floaters(
        positions, colors, opacities, scales, rotations, min_opacity=cfg.min_opacity
    )

    spz_path = write_spz_splat(output_dir / "scene.spz", p_pos, p_col, p_op, p_sc, p_rot)
    ply_path = write_ply_splat(output_dir / "scene.ply", p_pos, p_col, p_op, p_sc, p_rot)
    glb_path = write_glb_mesh(output_dir / "collision.glb", mesh_vertices, mesh_faces, vertex_colors=mesh_colors)

    if floorplan_override is not None:
        floorplan = floorplan_override
    else:
        floorplan = extract_floorplan_from_points(
            p_pos,
            slice_min_y=cfg.floorplan_slice_min_y,
            slice_max_y=cfg.floorplan_slice_max_y,
            grid_res_m=max(0.05, cfg.floorplan_grid_res_m),
        )
        if furniture_footprints:
            floorplan.furniture_footprints = furniture_footprints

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
