"""Check ImageGen view silhouettes and correct small framing changes."""

import math

import numpy as np
from numba import njit
from PIL import Image, ImageFilter


@njit(cache=True)
def _subject(binary, expected):
    height, width = binary.shape
    visited = np.zeros(binary.shape, np.uint8)
    queue = np.empty(height * width, np.int32)
    subject = np.zeros(binary.shape, np.bool_)
    best_score = 0
    for row in range(height):
        for col in range(width):
            if not binary[row, col] or visited[row, col]:
                continue
            queue[0] = row * width + col
            visited[row, col] = 1
            head, tail, overlap = 0, 1, 0
            while head < tail:
                index = queue[head]
                head += 1
                y, x = index // width, index % width
                overlap += int(expected[y, x])
                for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= yy < height and 0 <= xx < width and binary[yy, xx] and not visited[yy, xx]:
                        visited[yy, xx] = 1
                        queue[tail] = yy * width + xx
                        tail += 1
            score = tail + 2 * overlap
            if score > best_score:
                best_score = score
                subject[:] = False
                for index in queue[:tail]:
                    subject[index // width, index % width] = True
    return subject


def _silhouette(rgb, expected):
    height, width = expected.shape
    border_width = max(2, round(min(height, width) * 0.08))
    border = np.ones(expected.shape, dtype=bool)
    border[border_width:-border_width, border_width:-border_width] = False
    border &= ~expected
    if border.sum() < 20:
        return None, None

    y, x = np.mgrid[:height, :width].astype(np.float32)
    coordinates = np.stack((np.ones_like(x), x / max(width - 1, 1) - 0.5, y / max(height - 1, 1) - 0.5), axis=-1)
    exterior = coordinates[border]
    pixels = rgb[border]
    inliers = np.ones(len(pixels), dtype=bool)
    for _ in range(3):
        colors = np.linalg.lstsq(exterior[inliers], pixels[inliers], rcond=None)[0]
        residual = np.linalg.norm(pixels - exterior @ colors, axis=-1) / math.sqrt(3)
        inliers = residual <= np.quantile(residual, 0.8)
    noise = float(np.quantile(residual[inliers], 0.95))
    threshold = max(0.035, 3.5 * noise)
    if threshold > 0.20:
        return None, None

    background = np.clip(colors[0], 0, 1)
    distance = np.linalg.norm(rgb - coordinates @ colors, axis=-1) / math.sqrt(3)
    candidate = Image.fromarray(np.where(distance > threshold, 255, 0).astype(np.uint8))
    candidate = candidate.filter(ImageFilter.MedianFilter(3))
    subject = _subject(np.asarray(candidate) > 0, expected)
    ratio = subject.sum() / expected.sum()
    if not 0.35 <= ratio <= 2.50:
        return None, background
    return subject, background


def _iou(left, right):
    return np.count_nonzero(left & right) / np.count_nonzero(left | right)


def _bounds(mask):
    y, x = np.nonzero(mask)
    lower = np.array([x.min(), y.min()], dtype=np.float32)
    upper = np.array([x.max() + 1, y.max() + 1], dtype=np.float32)
    return (lower + upper) * 0.5, upper - lower


def _inverse_affine(size, scale, x, y):
    width, height = size
    return (1 / scale, 0, width * 0.5 * (1 - 1 / scale) - x / scale,
            0, 1 / scale, height * 0.5 * (1 - 1 / scale) - y / scale)


def _best_transform(subject, expected, baseline):
    height, width = expected.shape
    canvas_center = np.array([width * 0.5, height * 0.5])
    expected_center, expected_size = _bounds(expected)
    subject_center, subject_size = _bounds(subject)
    estimate = math.sqrt(np.prod(expected_size / subject_size))
    source = Image.fromarray(subject.astype(np.uint8) * 255)
    step = max(1, round(min(height, width) / 192))
    best = (baseline, 1.0, 0.0, 0.0)
    for scale in sorted(set(np.clip([1.0, estimate - 0.03, estimate - 0.015, estimate,
                                     estimate + 0.015, estimate + 0.03], 0.60, 1.60))):
        x, y = expected_center - (canvas_center + (subject_center - canvas_center) * scale)
        for dy in (0, -step, step, -2 * step, 2 * step):
            for dx in (0, -step, step, -2 * step, 2 * step):
                transform = _inverse_affine(source.size, scale, x + dx, y + dy)
                warped = source.transform(source.size, Image.Transform.AFFINE, transform, Image.Resampling.NEAREST)
                score = _iou(np.asarray(warped) > 0, expected)
                if score > best[0]:
                    best = (score, float(scale), float(x + dx), float(y + dy))
    return best


def _warp(rgb, scale, x, y, background):
    height, width = rgb.shape[:2]
    size = (width, height)
    transform = _inverse_affine(size, scale, x, y)
    channels = []
    for channel in range(3):
        source = Image.fromarray(np.ascontiguousarray(rgb[..., channel], dtype=np.float32))
        corrected = source.transform(size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC,
                                     fillcolor=float(background[channel]))
        channels.append(np.asarray(corrected))
    return np.stack(channels, axis=-1).clip(0, 1)


def align_views(targets, masks, *, apply=False):
    """Measure per-view silhouette agreement, with optional bounded registration."""
    targets = np.asarray(targets, dtype=np.float32)
    masks = np.asarray(masks, dtype=bool)
    if targets.shape != (*masks.shape, 3) or masks.ndim != 3 or not np.isfinite(targets).all():
        raise ValueError("One finite RGB image and one corresponding geometry mask are required per view.")
    output = targets
    views = []
    height, width = masks.shape[1:]
    for index, (rgb, expected) in enumerate(zip(targets, masks)):
        subject, background = _silhouette(rgb, expected) if expected.any() else (None, None)
        if subject is None:
            views.append({"view": index, "status": "unverified", "iou": None, "best_iou": None})
            continue
        baseline = _iou(subject, expected)
        if baseline >= 0.92:
            views.append({"view": index, "status": "aligned", "iou": baseline, "best_iou": baseline})
            continue
        best, scale, x, y = _best_transform(subject, expected, baseline)
        small = abs(scale - 1.0) <= 0.055 and abs(x) <= 0.045 * width and abs(y) <= 0.045 * height
        correctable = bool(small and best >= 0.92 and best - baseline >= 0.02)
        status = "review"
        if correctable and apply:
            if output is targets:
                output = targets.copy()
            output[index] = _warp(rgb, scale, x, y, background)
            status = "corrected"
        views.append({"view": index, "status": status, "iou": baseline, "best_iou": best,
                      "scale": scale, "translation_px": [x, y], "correctable": correctable})
    usable = bool(views) and all(view["status"] in ("aligned", "corrected") for view in views)
    return output, {"usable": usable, "views": views}
