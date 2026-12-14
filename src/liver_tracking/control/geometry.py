"""Mesh surface targets and explicit scene-unit / camera-axis conversions."""

import hashlib
from pathlib import Path

import numpy as np

from liver_tracking.control.core import CV_FROM_AMBF, rigid, transform


def load_obj(path, raw_units_per_m=1.0):
    if not np.isfinite(raw_units_per_m) or raw_units_per_m <= 0:
        raise ValueError("Invalid scene scale")
    verts = []
    faces = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([float(x) / raw_units_per_m for x in p[1:4]])
        if p[0] == "f":
            idx = [int(x.split("/")[0]) for x in p[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for j in range(1, len(idx) - 1):
                faces.append([idx[0], idx[j], idx[j + 1]])
    v = np.asarray(verts, float)
    f = np.asarray(faces, int)
    if v.ndim != 2 or v.shape[1] != 3 or len(f) == 0 or not np.isfinite(v).all():
        raise ValueError("Mesh has no finite triangulated surface")
    return v, f, hashlib.sha256(Path(path).read_bytes()).hexdigest()


def camera_world(parent_world, camera_parent_raw, raw_units_per_m, reference="parent"):
    if raw_units_per_m <= 0:
        raise ValueError("Invalid camera unit factor")
    local = rigid(camera_parent_raw).copy()
    local[:3, 3] /= raw_units_per_m
    ambf_world = rigid(parent_world) @ local if reference == "parent" else local
    if reference not in ("parent", "world"):
        raise ValueError("Camera pose reference must be explicit")
    return rigid(ambf_world @ np.linalg.inv(CV_FROM_AMBF))


def ray_mesh_hit(origin, direction, vertices, faces):
    """Nearest forward Moller-Trumbore ray intersection, in mesh coordinates."""
    a = vertices[faces[:, 0]]
    e1 = vertices[faces[:, 1]] - a
    e2 = vertices[faces[:, 2]] - a
    h = np.cross(np.broadcast_to(direction, e2.shape), e2)
    det = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(det) > 1e-12
    inv = np.zeros_like(det)
    inv[valid] = 1 / det[valid]
    s = origin - a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv * np.einsum("j,ij->i", direction, q)
    t = inv * np.einsum("ij,ij->i", e2, q)
    good = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    if not good.any():
        return None
    index = np.where(good)[0][np.argmin(t[good])]
    return origin + t[index] * direction, int(index)


def pixel_to_surface(
    pixel, k, dist, world_from_camera, world_from_liver, vertices, faces
):
    import cv2

    point = cv2.undistortPoints(
        np.array([[pixel]], float), np.asarray(k), np.asarray(dist)
    ).reshape(2)
    d = np.r_[point, 1.0]
    camera_from_liver = np.linalg.inv(world_from_camera) @ world_from_liver
    liver_from_camera = np.linalg.inv(camera_from_liver)
    origin = liver_from_camera[:3, 3]
    direction = liver_from_camera[:3, :3] @ d
    return ray_mesh_hit(origin, direction / np.linalg.norm(direction), vertices, faces)


def project(point_world, world_from_camera, k, dist):
    import cv2

    p = transform(np.linalg.inv(world_from_camera), point_world)
    if p[2] <= 1e-8:
        return None
    uv, _ = cv2.projectPoints(
        p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(k), np.asarray(dist)
    )
    return tuple(np.rint(uv.reshape(2)).astype(int))
