"""Build an original postwar street-front house inspired by the Fulda region."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


SIZE = 1536
MATERIAL = {
    "plaster": ((205, 187, 153), 192, 0),
    "stone": ((140, 104, 82), 195, 0),
    "sill": ((168, 147, 118), 170, 0),
    "oak": ((87, 61, 42), 142, 0),
    "paint": ((209, 205, 185), 131, 0),
    "glass": ((67, 82, 83), 74, 0),
    "tile": ((134, 72, 51), 178, 0),
    "tile-edge": ((106, 56, 44), 182, 0),
    "zinc": ((99, 110, 110), 146, 118),
    "sign": ((79, 88, 76), 157, 0),
    "paving": ((131, 125, 113), 200, 0),
}


def design():
    faces = []

    def face(points, material):
        faces.append((np.asarray(points, np.float32), material))

    def box(x, y, z, w, h, d, material, caps=range(6)):
        lo = (x - w / 2, y, z - d / 2)
        hi = (x + w / 2, y + h, z + d / 2)
        a, b, c = lo
        p, q, r = hi
        corners = (((a,b,r),(p,b,r),(p,q,r),(a,q,r)),
                   ((p,b,c),(a,b,c),(a,q,c),(p,q,c)),
                   ((p,b,r),(p,b,c),(p,q,c),(p,q,r)),
                   ((a,b,c),(a,b,r),(a,q,r),(a,q,c)),
                   ((a,q,r),(p,q,r),(p,q,c),(a,q,c)),
                   ((a,b,c),(p,b,c),(p,b,r),(a,b,r)))
        for side in caps:
            face(corners[side], material)

    width, depth, eave, rise = 10.4, 8.4, 8.85, 2.80
    box(0, 0.25, 0, width, eave - 0.25, depth, "plaster", range(4))
    box(0, 0, 0, width + 0.13, 0.42, depth + 0.12, "stone")
    box(0, -0.12, 0.4, width + 0.55, 0.12, depth + 1.2, "paving")
    for side in (-1, 1):
        x = side * width / 2
        gable = [(x, eave, depth / 2), (x, eave, -depth / 2), (x, eave + rise, 0)]
        face(gable if side > 0 else gable[::-1], "plaster")
        for course in range(11):
            z0 = side * (depth / 2 + 0.30) * course / 11
            z1 = side * (depth / 2 + 0.30) * (course + 1) / 11
            y0 = eave + rise - abs(z0) * rise / (depth / 2) + 0.14
            y1 = eave + rise - abs(z1) * rise / (depth / 2) + 0.10
            x0, x1 = -width / 2 - 0.22, width / 2 + 0.22
            strip = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z1),(x0,y1,z1)]
            face(strip[::-1] if side > 0 else strip, "tile")
            lip = [(x0,y1,z1),(x1,y1,z1),(x1,y1+0.04,z1),(x0,y1+0.04,z1)]
            face(lip if side > 0 else lip[::-1], "tile-edge")
        box(0, eave - 0.12, side * (depth / 2 + 0.21), width + 0.51, 0.11, 0.19, "zinc")
    box(2.45, 10.06, -0.80, 0.66, 1.66, 0.62, "stone")
    box(2.45, 11.72, -0.80, 0.78, 0.13, 0.74, "sill")

    def front_window(x, bottom, z, w, h, side=1, crossbar=False):
        caps = (0,) if side > 0 else (1,)
        box(x, bottom - .10, z, w + .24, h + .20, .13, "sill", caps)
        box(x, bottom, z + side * .09, w, h, .09, "paint", caps)
        box(x, bottom + .075, z + side * .15, w - .15, h - .15, .05, "glass", caps)
        if crossbar:
            box(x, bottom + .08, z + side * .19, .045, h - .16, .035, "paint", caps)
        box(x, bottom - .10, z + side * .075, w + .28, .095, .30, "sill")

    for side in (-1, 1):
        z = side * depth / 2
        for bottom in (3.83, 6.43):
            for x in (-3.78, -1.27, 1.27, 3.78):
                front_window(x, bottom, z, 1.27, 1.55, side, True)
        for x in (-4.88, 4.88):
            box(x, .38, z + side * .11, .088, 8.32, .09, "zinc")
    for x in (-2.83, .35):
        front_window(x, .70, depth / 2, 2.74, 1.98, crossbar=True)
    box(3.54, .33, depth / 2 + .11, 1.34, 2.62, .16, "oak")
    box(3.54, 1.36, depth / 2 + .21, .90, 1.29, .04, "glass", (0,))
    box(3.54, .06, depth / 2 + .27, 1.61, .24, .48, "sill")
    box(-1.24, 2.87, depth / 2 + .10, 6.10, .38, .14, "sign")
    box(-1.24, 2.72, depth / 2 + .35, 6.22, .12, .67, "zinc")
    for x in (-2.8, 2.6):
        front_window(x, .86, -depth / 2, 1.58, 1.74, -1)
    for side in (-1, 1):
        x = side * (width / 2 + .075)
        for bottom in (3.86, 6.40):
            for z in (-2.12, 2.12):
                box(x, bottom, z, .15, 1.51, 1.31, "sill")
                box(x + side * .09, bottom + .09, z, .053, 1.33, 1.12, "glass")
                box(x + side * .13, bottom + .09, z, .028, 1.33, .055, "paint")
                box(x + side * .08, bottom - .06, z, .28, .09, 1.45, "sill")
    return faces


def build(output):
    charts = []
    for points, finish in design():
        axis = points[1] - points[0]
        axis /= np.linalg.norm(axis)
        normal = np.cross(axis, points[2] - points[0])
        normal /= np.linalg.norm(normal)
        local = points @ np.stack((axis, np.cross(normal, axis)), axis=1)
        span = np.ptp(local, axis=0)
        uv = (local - local.min(axis=0)) / span
        shape = np.maximum(8, np.rint(32 * span).astype(int)) + 8
        charts.append((points, normal, uv, shape, MATERIAL[finish]))

    shelves, packed = [], []
    top = 0
    for chart in sorted(charts, key=lambda item: -item[3][1]):
        w, h = chart[3]
        for row, (y, x) in enumerate(shelves):
            if x + w <= SIZE:
                shelves[row] = (y, x + w)
                break
        else:
            x, y = 0, top
            shelves.append((y, w))
            top += h
        if top > SIZE or w > SIZE:
            raise ValueError("Facade charts do not fit in the atlas.")
        packed.append((x, y, chart))

    maps = [Image.new(mode, (SIZE, SIZE), fill) for mode, fill in
            zip(("RGB", "L", "L"), MATERIAL["plaster"])]
    draws = [ImageDraw.Draw(page) for page in maps]
    output.mkdir(parents=True, exist_ok=False)
    offset = 1
    with (output / "house.obj").open("w", encoding="ascii") as obj:
        obj.write("o Fulda_Region_Street_House\n")
        for x, y, (points, normal, uv, shape, values) in packed:
            w, h = shape
            for draw, value in zip(draws, values):
                draw.rectangle((x, y, x+w-1, y+h-1), fill=value)
            local_uv = (uv * (shape - 9) + (x + 4.5, y + 4.5)) / SIZE
            local_uv[:, 1] = 1 - local_uv[:, 1]
            np.savetxt(obj, points, fmt="v %.7g %.7g %.7g")
            np.savetxt(obj, local_uv, fmt="vt %.9g %.9g")
            np.savetxt(obj, np.tile(normal, (len(points), 1)), fmt="vn %.7g %.7g %.7g")
            obj.write("f " + " ".join(f"{i}/{i}/{i}" for i in range(offset, offset + len(points))) + "\n")
            offset += len(points)
    for texture, name in zip(maps, ("color", "roughness", "metallic")):
        texture.save(output / f"{name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
