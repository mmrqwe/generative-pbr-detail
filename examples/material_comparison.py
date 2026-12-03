"""Lay out two views of a material enhancement run for visual comparison."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, *names):
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def read_panels(directory):
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    count = report["settings"]["views"]
    size = report["settings"]["size"]
    side = math.isqrt(count)
    if side * side != count or count < 2 or size < 1:
        raise ValueError("report must describe a square grid of at least two views")
    for name in ("input_grid.png", "target_grid.png"):
        with Image.open(directory / name) as grid:
            if grid.size != (side * size, side * size):
                raise ValueError(f"{name} does not match the grid dimensions in report.json")

    # Match the layout written by detail.comparison.
    margin, band = 4, 25
    with Image.open(directory / "comparison.png") as comparison:
        if comparison.size != (count * (size + margin) + margin, 4 * (size + band) + margin):
            raise ValueError("comparison.png does not match the view dimensions in report.json")
        stages = []
        for stage in range(4):
            y = stage * (size + band) + band - 2
            starts = [margin + view * (size + margin) for view in range(count)]
            stages.append([comparison.crop((x, y, x + size, y + size)) for x in starts])
    target_label = "Diffusion target" if report.get("targets") == "stable diffusion" else "Target image"
    return stages, target_label


def select_views(inputs, recovered):
    scores = []
    for original, enhanced in zip(inputs, recovered):
        source = np.asarray(original.convert("RGB"), dtype=np.float32)
        edges = np.concatenate((source[0], source[-1], source[:, 0], source[:, -1]))
        background = np.median(edges, axis=0)
        border_variation = np.percentile(np.max(np.abs(edges - background), axis=1), 90)
        foreground = np.max(np.abs(source - background), axis=2) > max(12, border_variation + 8)
        change = np.abs(np.asarray(enhanced.convert("RGB"), dtype=np.float32) - source).mean(axis=2)
        scores.append(float(np.mean(foreground * (1 + change / 64))))
    selected = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
    return sorted(selected)


def compose(directory, title, views, closeup):
    stages, target_label = read_panels(directory)
    count = len(stages[0])
    size = stages[0][0].width
    views = views if views is not None else select_views(stages[0], stages[2])
    if any(view < 0 or view >= count for view in views) or views[0] == views[1]:
        raise ValueError(f"choose two distinct view indices from 0 through {count - 1}")
    if closeup is not None:
        x, y, extent = closeup
        if min(x, y) < 0 or extent < 1 or x + extent > size or y + extent > size:
            raise ValueError(f"close-up must be a positive square within the {size}×{size} view")
        crop = (x, y, x + extent, y + extent)

    margin, rail, gap = 44, 80, 12
    tile = min(384, max(240, size))
    left = margin + rail
    width = left + 4 * tile + 3 * gap + margin
    top = 164
    detail_size = min(tile, 210)
    height = top + 2 * tile + gap + margin
    if closeup is not None:
        height += detail_size + gap + 14
    figure = Image.new("RGB", (width, height), "#f7f6f2")
    draw = ImageDraw.Draw(figure)
    ink, secondary, rule = "#26302e", "#58706a", "#d9ded7"
    title_font = font(39, "georgia.ttf", "DejaVuSerif.ttf")
    label_font = font(18, "segoeuib.ttf", "DejaVuSans-Bold.ttf")
    body_font = font(16, "segoeui.ttf", "DejaVuSans.ttf")
    draw.text((margin, 33), title, font=title_font, fill=ink)
    draw.text((margin, 91), f"{count} conditioning views · {size} × {size} px per view",
              font=body_font, fill=secondary)
    draw.line((margin, 123, width - margin, 123), fill=rule)

    labels = ("Input material", target_label, "Recovered PBR", "Relit PBR")
    for stage, label in enumerate(labels):
        x = left + stage * (tile + gap)
        draw.text((x, 135), label, font=label_font, fill=ink)
    for row, view in enumerate(views):
        y = top + row * (tile + gap)
        draw.text((margin, y + 4), f"View {view}", font=body_font, fill=secondary)
        for stage, panels in enumerate(stages):
            panel = panels[view].resize((tile, tile), Image.Resampling.LANCZOS)
            figure.paste(panel, (left + stage * (tile + gap), y))
    if closeup is not None:
        y = top + 2 * (tile + gap) + 14
        draw.line((margin, y - 13, width - margin, y - 13), fill=rule)
        draw.text((margin, y + 4), "Detail", font=label_font, fill=ink)
        draw.text((margin, y + 28), f"View {views[0]}", font=body_font, fill=secondary)
        for stage, panels in enumerate(stages):
            x = left + stage * (tile + gap) + (tile - detail_size) // 2
            panel = panels[views[0]].crop(crop).resize((detail_size, detail_size), Image.Resampling.LANCZOS)
            figure.paste(panel, (x, y))
    destination = directory / "overview.png"
    figure.save(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="completed material enhancement result directory")
    parser.add_argument("--title", default="Material detail enhancement")
    parser.add_argument("--views", type=int, nargs=2, metavar=("FIRST", "SECOND"), help="two zero-based view indices")
    parser.add_argument("--closeup", type=int, nargs=3, metavar=("X", "Y", "SIZE"),
                        help="square crop in source pixels of the first displayed view")
    args = parser.parse_args()
    try:
        destination = compose(args.result, args.title, args.views, args.closeup)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(destination.resolve())


if __name__ == "__main__":
    main()
