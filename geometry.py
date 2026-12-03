"""OBJ input, orthographic surface buffers, and visible cross-view projections."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-12)


@dataclass
class Mesh:
    corners: np.ndarray
    uv: np.ndarray
    normal: np.ndarray
    material: str | None = None

    def frames(self):
        edge1, edge2 = self.corners[:, 1] - self.corners[:, 0], self.corners[:, 2] - self.corners[:, 0]
        uv1, uv2 = self.uv[:, 1] - self.uv[:, 0], self.uv[:, 2] - self.uv[:, 0]
        determinant = uv1[:, 0] * uv2[:, 1] - uv1[:, 1] * uv2[:, 0]
        tangent = (edge1 * uv2[:, 1:2] - edge2 * uv1[:, 1:2]) / determinant[:, None]
        bitangent = (edge1 * uv2[:, 0:1] - edge2 * uv1[:, 0:1]) / determinant[:, None]
        return unit(tangent), unit(bitangent)


def load_obj(path):
    """Read indexed OBJ triangles or convex polygons with an explicit UV on each corner."""
    points, texcoords, normals, faces = [], [], [], []
    materials = set()
    active_material = None

    def index(value, count):
        number = int(value)
        result = number - 1 if number > 0 else count + number
        if number == 0 or not 0 <= result < count:
            raise ValueError("face index is out of range")
        return result

    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        kind, *values = fields
        try:
            if kind in ("v", "vt", "vn"):
                coordinates, length = {"v": (points, 3), "vt": (texcoords, 2), "vn": (normals, 3)}[kind]
                if len(values) < length:
                    raise ValueError(f"{kind} needs {length} coordinates")
                coordinates.append([float(value) for value in values[:length]])
            elif kind == "usemtl":
                active_material = " ".join(values)
            elif kind == "f":
                vertices = []
                for value in values:
                    parts = value.split("/")
                    if len(parts) not in (2, 3) or not parts[1]:
                        raise ValueError("every face corner must have a UV index")
                    normal_index = index(parts[2], len(normals)) if len(parts) == 3 and parts[2] else -1
                    vertices.append((index(parts[0], len(points)), index(parts[1], len(texcoords)), normal_index))
                if len(vertices) < 3:
                    raise ValueError("a face requires at least three corners")
                faces.extend((vertices[0], vertices[i], vertices[i+1]) for i in range(1, len(vertices)-1))
                materials.add(active_material)
        except (ValueError, IndexError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error

    if not faces:
        raise ValueError("OBJ contains no faces with UVs")
    if len(materials) > 1:
        raise ValueError("the OBJ must use a single material and texture atlas")
    faces = np.asarray(faces, dtype=np.int32)
    corners = np.asarray(points, dtype=np.float32)[faces[:, :, 0]]
    uv = np.asarray(texcoords, dtype=np.float32)[faces[:, :, 1]]
    if not np.isfinite(corners).all() or not np.isfinite(uv).all():
        raise ValueError("the mesh contains non-finite coordinates")
    if np.any((uv < -1e-5) | (uv > 1 + 1e-5)):
        raise ValueError("UVs must lie in [0, 1] in a single atlas")
    uv = np.clip(uv, 0, 1)
    uv[:, :, 1] = 1 - uv[:, :, 1]
    edge1, edge2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    face_normals = np.cross(edge1, edge2)
    if np.any(np.linalg.norm(face_normals, axis=1) == 0):
        raise ValueError("the mesh contains zero-area triangles")
    uv_edges = uv[:, 1:] - uv[:, :1]
    uv_area = uv_edges[:, 0, 0] * uv_edges[:, 1, 1] - uv_edges[:, 0, 1] * uv_edges[:, 1, 0]
    if np.any(np.abs(uv_area) < 1e-12):
        raise ValueError("the mesh contains triangles with degenerate UVs")
    normal = np.repeat(unit(face_normals)[:, None, :], 3, axis=1)
    has_normal = faces[:, :, 2] >= 0
    if has_normal.any():
        normal[has_normal] = unit(np.asarray(normals, dtype=np.float32)[faces[:, :, 2][has_normal]])
    if not np.isfinite(normal).all() or np.any(np.linalg.norm(normal, axis=-1) < 0.9):
        raise ValueError("OBJ normals must be finite nonzero vectors")
    return Mesh(corners, uv, normal, materials.pop())


@njit(cache=True)
def rasterize(vertices, size):
    face = np.full((size, size), -1, dtype=np.int32)
    depth = np.full((size, size), -np.inf, dtype=np.float32)
    weight = np.zeros((size, size, 3), dtype=np.float32)
    for triangle, points in enumerate(vertices):
        a, b, c = points
        bx, by = b[0] - a[0], b[1] - a[1]
        cx, cy = c[0] - a[0], c[1] - a[1]
        area = bx * cy - by * cx
        if abs(area) < 1e-9:
            continue
        x1 = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        x2 = min(size - 1, int(np.floor(max(a[0], b[0], c[0]))))
        y1 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y2 = min(size - 1, int(np.floor(max(a[1], b[1], c[1]))))
        for y in range(y1, y2 + 1):
            for x in range(x1, x2 + 1):
                dx, dy = x - a[0], y - a[1]
                v = (dx * cy - dy * cx) / area
                w = (bx * dy - by * dx) / area
                u = 1.0 - v - w
                if min(u, v, w) < -1e-6:
                    continue
                z = a[2] * u + b[2] * v + c[2] * w
                if z > depth[y, x]:
                    depth[y, x] = z
                    face[y, x] = triangle
                    weight[y, x, 0] = u
                    weight[y, x, 1] = v
                    weight[y, x, 2] = w
    return face, depth, weight


class Orbit:
    def __init__(self, mesh, views):
        self.mesh = mesh
        corners = mesh.corners
        midpoint = 0.5 * (corners.min(axis=(0, 1)) + corners.max(axis=(0, 1)))
        radius = np.linalg.norm(corners - midpoint, axis=-1).max()
        self.corners = (corners - midpoint) / radius
        angles = (np.arange(views) + 0.125) * (2 * np.pi / views)
        elevations = np.radians(np.resize([16.0, 27.0, 10.0, 21.0], views))
        forward = np.column_stack((
            np.sin(angles) * np.cos(elevations), np.sin(elevations), np.cos(angles) * np.cos(elevations)
        ))
        right = unit(np.cross([0, 1, 0], forward))
        up = np.cross(forward, right)
        self.axes = np.stack((right, up, forward), axis=2).astype(np.float32)
        self.width = 2.18

    def project(self, points, view, size):
        projected = points @ self.axes[view]
        projected[..., 0] = (0.5 + projected[..., 0] / self.width) * size - 0.5
        projected[..., 1] = (0.5 - projected[..., 1] / self.width) * size - 0.5
        return projected

    def sample(self, view, size):
        projection = self.project(self.corners, view, size)
        face, depth, weights = rasterize(projection, size)
        return projection, face, depth, weights

    @staticmethod
    def interpolate(values, face, weights):
        return (values[face] * weights[..., None]).sum(axis=-2)

    def buffers(self, size):
        data = {key: [] for key in ("uv", "position", "normal", "tangent", "bitangent", "view", "mask", "depth", "face", "control_normal")}
        tangent, bitangent = self.mesh.frames()
        for view in range(len(self.axes)):
            _, face, depth, weights = self.sample(view, size)
            mask = face >= 0
            position = self.interpolate(self.corners, face, weights)
            uv = self.interpolate(self.mesh.uv, face, weights)
            normal = unit(self.interpolate(self.mesh.normal, face, weights))
            t = tangent[face]
            t = unit(t - (normal * t).sum(axis=-1, keepdims=True) * normal)
            b = np.cross(normal, t)
            b *= np.where((b * bitangent[face]).sum(axis=-1, keepdims=True) < 0, -1, 1)
            toward = np.broadcast_to(self.axes[view, :, 2], normal.shape)
            control_normal = (normal @ self.axes[view]) * 0.5 + 0.5
            control_normal[~mask] = (0.5, 0.5, 1.0)
            for key, value in zip(data, (uv, position, normal, t, b, toward, mask, depth, face, control_normal)):
                data[key].append(value)
        return {key: np.stack(value) for key, value in data.items()}

    def noise_samples(self, latent_size):
        sub = 4
        size = latent_size * sub
        uv_edges = self.mesh.uv[:, 1:] - self.mesh.uv[:, :1]
        uv_area = np.abs(uv_edges[:, 0, 0] * uv_edges[:, 1, 1] - uv_edges[:, 0, 1] * uv_edges[:, 1, 0])
        estimates, areas = [], []
        for view in range(len(self.axes)):
            projection, face, _, weights = self.sample(view, size)
            uv = self.interpolate(self.mesh.uv, face, weights)
            edges = projection[:, 1:, :2] - projection[:, :1, :2]
            screen_area = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0])
            area = uv_area[face] / np.maximum(screen_area[face], 1e-9)
            area[face < 0] = 0
            estimates.append(uv.reshape(latent_size, sub, latent_size, sub, 2).transpose(0, 2, 1, 3, 4).reshape(latent_size, latent_size, sub**2, 2))
            areas.append(area.reshape(latent_size, sub, latent_size, sub).transpose(0, 2, 1, 3).reshape(latent_size, latent_size, sub**2))
        return np.stack(estimates), np.stack(areas)

    def correspondences(self, buffers, size):
        views, full_size, _ = buffers["depth"].shape
        matches = np.full((views, size, size, views, 2), -1, dtype=np.float32)
        for source in range(views):
            _, source_face, _, weights = self.sample(source, size)
            points = self.interpolate(self.corners, source_face, weights)
            for target in range(views):
                if source == target:
                    continue
                p = self.project(points, target, full_size)
                x, y = np.rint(p[..., :2]).astype(np.int32).transpose(2, 0, 1)
                in_frame = (x >= 0) & (x < full_size) & (y >= 0) & (y < full_size)
                x, y = np.clip(x, 0, full_size - 1), np.clip(y, 0, full_size - 1)
                target_face = buffers["face"][target, y, x]
                target_depth = buffers["depth"][target, y, x]
                depth_close = abs(p[..., 2] - target_depth) <= 1.25 * self.width / full_size
                visible = (source_face >= 0) & in_frame & (target_face >= 0)
                visible &= (source_face == target_face) | depth_close
                coords = (p[visible, :2] + 0.5) * (size / full_size) - 0.5
                matches[source, :, :, target][visible] = np.clip(coords, 0, size - 1)
        return matches
