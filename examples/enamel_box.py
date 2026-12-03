"""Build an original bevelled enclosure and its clean, editable material atlas."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ATLAS = 1024
PAINT = (47, 83, 88)
FACE_AXES = (
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
)


def panel(half, center, radius, finish, *, hidden=()):
    half = np.asarray(half)
    faces = []
    for index, (normal, right, up) in enumerate(FACE_AXES):
        normal, right, up = map(np.asarray, (normal, right, up))
        w, h = np.abs(right) @ half, np.abs(up) @ half

        def bevel_axis(extent):
            edge = np.linspace(0, radius, 7)
            return np.r_[-extent + edge, extent - edge[::-1]]

        x, y = np.meshgrid(bevel_axis(w), bevel_axis(h))
        surface = x[..., None] * right + y[..., None] * up + normal * (np.abs(normal) @ half)
        core = np.clip(surface, -half + radius, half - radius)
        normals = surface - core
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        positions = core + radius * normals + center
        uv = np.stack((x / (2 * w) + 0.5, 0.5 - y / (2 * h)), axis=-1)
        density = 65 if index in hidden else 290
        dimensions = max(14, round(2 * w * density)), max(14, round(2 * h * density))
        faces.append((positions, normals, uv, dimensions, finish))
    return faces


def assemble():
    # A rear mounting box, removable front lid, maker plate and four domed screws.
    body = panel((0.57, 0.69, 0.235), (0, 0, -0.075), 0.058, "body", hidden=(0,))
    lid = panel((0.614, 0.733, 0.086), (0, 0, 0.189), 0.065, "painted lid", hidden=(2,))
    badge = panel((0.165, 0.062, 0.010), (0, 0.10, 0.282), 0.007, "badge")
    screws = []
    for x in (-0.45, 0.45):
        for y in (-0.575, 0.575):
            screws.extend(panel((0.035, 0.035, 0.019), (x, y, 0.279), 0.014, "screw"))
            screws.extend(panel((0.023, 0.003, 0.002), (x, y, 0.298), 0.0018, "slot"))
    return body + lid + badge + screws


def pack(surfaces):
    row_end, x, y = 0, 0, 0
    for index in sorted(range(len(surfaces)), key=lambda i: -surfaces[i][3][1]):
        w, h = surfaces[index][3]
        w, h = w + 6, h + 6
        if x + w > ATLAS:
            x, y = 0, row_end
        if y + h > ATLAS:
            raise ValueError("enclosure UV atlas exceeds its texture size")
        yield index, (x, y, w, h)
        x, row_end = x + w, max(row_end, y + h)


def build(output):
    faces = assemble()
    base = Image.new("RGB", (ATLAS, ATLAS), PAINT)
    roughness = Image.new("L", base.size, 118)
    metallic = Image.new("L", base.size, 0)
    atlas_dr = [ImageDraw.Draw(channel) for channel in (base, roughness, metallic)]
    finishes = {
        "body": ((43, 76, 81), 118, 0),
        "painted lid": (PAINT, 111, 0),
        "badge": ((96, 111, 110), 119, 150),
        "screw": ((132, 137, 136), 100, 220),
        "slot": ((45, 49, 49), 150, 170),
    }
    lines = ["o Enamel_Junction_Box"]
    vertex_offset = 1
    for index, (x, y, w, h) in pack(faces):
        positions, normals, uv, _, finish = faces[index]
        rows, columns = positions.shape[:2]
        for draw, fill in zip(atlas_dr, finishes[finish]):
            draw.rectangle((x, y, x + w - 1, y + h - 1), fill=fill)
        uvs = (uv * [w - 7, h - 7] + [x + 3.5, y + 3.5]) / ATLAS
        for (px, py, pz), (nx, ny, nz), (u, v) in zip(
            positions.reshape(-1, 3), normals.reshape(-1, 3), uvs.reshape(-1, 2)
        ):
            lines.extend((f"v {px:.7f} {py:.7f} {pz:.7f}",
                          f"vn {nx:.7f} {ny:.7f} {nz:.7f}", f"vt {u:.8f} {1 - v:.8f}"))
        for row in range(rows - 1):
            for column in range(columns - 1):
                a = vertex_offset + row * columns + column
                indices = (a, a + 1, a + columns + 1, a + columns)
                lines.append("f " + " ".join(f"{item}/{item}/{item}" for item in indices))
        vertex_offset += rows * columns
    output.mkdir(parents=True, exist_ok=False)
    (output / "enclosure.obj").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for texture, name in zip((base, roughness, metallic), ("clean_color", "clean_roughness", "metallic")):
        texture.save(output / f"{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
