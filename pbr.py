"""Render and optimize PBR textures on a fixed rasterized surface."""

import math

import numpy as np
import torch
from torch.nn import functional as F


_CHANNELS = {"albedo": 3, "normal": 3, "roughness": 1, "metallic": 1}
_BACKGROUND = 0.55
_LIGHTS = {
    "studio": (
        ((0.45, 0.78, 0.51), (2.4, 2.3, 2.2), 0.24),
        ((-0.72, 0.45, -0.52), (1.5, 1.6, 1.8), 0.28),
        ((0.58, -0.25, -0.77), (0.75, 0.72, 0.68), 0.32),
        ((-0.25, -0.35, 0.90), (0.56, 0.59, 0.66), 0.35),
    ),
    "relit": (
        ((-0.82, 0.2, 0.53), (3.3, 2.2, 1.5), 0.18),
        ((0.62, 0.64, -0.45), (0.62, 0.91, 1.65), 0.31),
    ),
}


def _to_tensor(array, device):
    return torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32, device=device)


def _textures(maps, device):
    result = {key: _to_tensor(maps[key], device) for key in _CHANNELS}
    height, width = result["albedo"].shape[:2]
    for key, channels in _CHANNELS.items():
        if result[key].shape != (height, width, channels):
            raise ValueError(f"{key} must have shape {(height, width, channels)}")
    return result


def _sample(maps, uv):
    atlas = torch.cat([maps[key] for key in _CHANNELS], dim=-1)
    atlas = atlas.permute(2, 0, 1).unsqueeze(0)
    grid = (uv * 2.0 - 1.0).reshape(1, -1, 1, 2)
    samples = F.grid_sample(atlas, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return samples[0, :, :, 0].T.split(tuple(_CHANNELS.values()), dim=-1)


def _dot(left, right):
    return (left * right).sum(dim=-1, keepdim=True)


def _lighting(light, device):
    if light not in _LIGHTS:
        raise ValueError(f"Unknown lighting setup: {light}")
    return [
        (F.normalize(_to_tensor(direction, device), dim=0), _to_tensor(color, device), spread)
        for direction, color, spread in _LIGHTS[light]
    ]


def _surface(g, index, active, device):
    return tuple(
        _to_tensor(g[key][index][active], device)
        for key in ("uv", "normal", "tangent", "bitangent", "view")
    )


def _shade(maps, surface, lamps):
    uv, geom_normal, tangent, bitangent, view = surface
    base, normal_map, roughness, metallic = _sample(maps, uv)
    x, y, z = normal_map.split(1, dim=-1)
    normal = F.normalize(x * tangent + y * bitangent + z * geom_normal, dim=-1)
    roughness = roughness.clamp(0.045, 1.0)
    ndotv = _dot(normal, view).clamp(1e-4, 1.0)
    f0 = 0.04 * (1.0 - metallic) + base * metallic
    diffuse = base * (1.0 - metallic)
    # Soft, unoccluded environment fill and a small reflected ambient term.
    color = diffuse * (0.34 + 0.09 * normal[:, 1:2]) + f0 * (0.16 + 0.09 * (1.0 - roughness))
    for direction, radiance, spread in lamps:
        halfway = F.normalize(direction + view, dim=-1)
        ndotl = _dot(normal, direction).clamp(0.0, 1.0)
        ndoth = _dot(normal, halfway).clamp(0.0, 1.0)
        vdoth = _dot(view, halfway).clamp(0.0, 1.0)

        # Broaden the GGX lobe to approximate a finite studio light source.
        alpha_sq = (roughness.pow(4) + spread**4).clamp(max=1.0)
        distribution = alpha_sq / (math.pi * (ndoth.square() * (alpha_sq - 1.0) + 1.0).square())
        fresnel = f0 + (1.0 - f0) * (1.0 - vdoth).pow(5)
        smith_l = ndotv * (alpha_sq + (1.0 - alpha_sq) * ndotl.square()).sqrt()
        smith_v = ndotl * (alpha_sq + (1.0 - alpha_sq) * ndotv.square()).sqrt()
        visibility = 0.5 / (smith_l + smith_v).clamp_min(1e-5)
        specular = distribution * visibility * fresnel
        color = color + radiance * ndotl * (diffuse * (1.0 - fresnel) / math.pi + specular)

    # Reinhard display mapping leaves a gradient for bright highlights.
    ldr = color / (1.0 + color)
    return torch.where(ldr <= 0.0031308, 12.92 * ldr, 1.055 * ldr.clamp_min(0.0031308).pow(1 / 2.4) - 0.055)


@torch.no_grad()
def render(g, maps, *, light="studio", device="cpu"):
    """Render sRGB views with shape (views, height, width, 3)."""
    textures = _textures(maps, device)
    lamps = _lighting(light, device)
    masks = np.asarray(g["mask"], dtype=bool)
    result = np.full((*masks.shape, 3), _BACKGROUND, dtype=np.float32)
    for index, mask in enumerate(masks):
        if mask.any():
            surface = _surface(g, index, mask, device)
            result[index][mask] = _shade(textures, surface, lamps).clamp(0, 1).cpu().numpy()
    return result


def _interior(mask):
    radius = max(1, round(min(mask.shape) / 128))
    outside = torch.from_numpy(~mask).float()[None, None]
    outside = F.pad(outside, (radius,) * 4, value=1)
    interior = F.max_pool2d(outside, 2 * radius + 1, stride=1)[0, 0].numpy() == 0
    return interior if interior.any() else mask


def _coverage(uv_list, height, width, device):
    covered = torch.zeros((height, width), dtype=torch.bool, device=device)
    for uv in uv_list:
        u = (uv[:, 0] * width - 0.5).clamp(0, width - 1)
        v = (uv[:, 1] * height - 0.5).clamp(0, height - 1)
        x0, x1 = u.floor().long(), u.ceil().long()
        y0, y1 = v.floor().long(), v.ceil().long()
        covered[y0, x0] = True
        covered[y0, x1] = True
        covered[y1, x0] = True
        covered[y1, x1] = True
    return covered.unsqueeze(-1)


def _relative_l2(prediction, target, weights):
    squared = (prediction - target).square().mean(dim=-1, keepdim=True)
    return (weights * squared).sum() / weights.sum().clamp_min(1e-6)


def _robust_l2(prediction, target, weights):
    scale = 0.055
    squared = (prediction - target).square().mean(dim=-1, keepdim=True)
    # Pseudo-Huber loss with L2 curvature for small residuals.
    penalty = 2 * squared / (1 + (1 + squared / scale**2).sqrt())
    return (weights * penalty).sum() / weights.sum().clamp_min(1e-6)


def _highlight_weight(target, reference, luminance, luma_coefficients):
    increase = _dot(target - reference, luma_coefficients)
    bright = ((luminance - 0.58) / 0.22).clamp(0, 1)
    brighter_than_reference = ((increase - 0.09) / 0.24).clamp(0, 1)
    color_range = target.amax(dim=-1, keepdim=True) - target.amin(dim=-1, keepdim=True)
    near_neutral = (1 - color_range / 0.18).clamp(0, 1)
    return 1 - 0.95 * bright * brighter_than_reference * near_neutral


def _limit_normal(value, reference):
    angle = math.radians(12)
    direction = F.normalize(value, dim=-1)
    dot = _dot(direction, reference)
    tangent = F.normalize(direction - reference * dot, dim=-1)
    bound = reference * math.cos(angle) + tangent * math.sin(angle)
    return torch.where(dot < math.cos(angle), bound, direction)


def fit(g, initial, targets, *, steps, device, lr=0.025, seed=0, constrained=False):
    """Fit PBR maps to sRGB views. Constrained fitting tolerates generated glare."""
    if steps < 0 or lr <= 0:
        raise ValueError("steps must be nonnegative and lr must be positive")
    masks = np.asarray(g["mask"], dtype=bool)
    targets = np.asarray(targets, dtype=np.float32)
    if targets.shape != (*masks.shape, 3) or not np.isfinite(targets).all():
        raise ValueError("targets must contain one finite RGB image per camera")

    source = _textures(initial, device)
    lamps = _lighting("studio", device)
    luma_coefficients = _to_tensor((0.2126, 0.7152, 0.0722), device)
    samples = []
    for index, mask in enumerate(masks):
        if not mask.any():
            continue
        active = _interior(mask)
        surface = _surface(g, index, active, device)
        _, normal, _, _, view = surface
        target = _to_tensor(targets[index][active], device).clamp(0.0, 1.0)
        luminance = _dot(target, luma_coefficients)
        facing = _dot(normal, view).clamp(0.0, 1.0)
        front = facing[:, 0] > 0
        if not front.any():
            continue
        weights = facing / (luminance + 0.12).square()
        loss_weights = weights
        if constrained:
            reference = _shade(source, surface, lamps)
            loss_weights = weights * facing * _highlight_weight(target, reference, luminance, luma_coefficients)
        samples.append((tuple(value[front] for value in surface), target[front], weights[front], loss_weights[front]))
    if not samples:
        raise ValueError("no front-facing surface is visible in the input views")

    params = {key: source[key].clone().requires_grad_(True) for key in ("albedo", "normal", "roughness")}
    maps = {**params, "metallic": source["metallic"]}
    loss_fn = _robust_l2 if constrained else _relative_l2
    normal_anchor, roughness_anchor = (0.10, 0.035) if constrained else (0.003, 0.002)
    if constrained:
        normal_reference = F.normalize(source["normal"], dim=-1)
        min_roughness = (source["roughness"] - 0.15).clamp(0, 1)
        max_roughness = (source["roughness"] + 0.30).clamp(0, 1)
    optimizer = torch.optim.Adam([
        {"params": [params["albedo"], params["roughness"]], "lr": lr},
        {"params": [params["normal"]], "lr": lr * (0.1 if constrained else 0.2)},
    ])
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def score():
        losses = [_relative_l2(_shade(maps, surface, lamps), target, weights) for surface, target, weights, _ in samples]
        return torch.stack(losses).mean().item()

    history = [score()]
    for step in range(steps):
        if step % len(samples) == 0:
            order = rng.permutation(len(samples))
        surface, target, weights, loss_weights = samples[order[step % len(samples)]]
        optimizer.zero_grad(set_to_none=True)
        prediction = _shade(maps, surface, lamps)
        loss = loss_fn(prediction, target, loss_weights)
        anchor = (
            0.001 * (params["albedo"] - source["albedo"]).square().mean()
            + roughness_anchor * (params["roughness"] - source["roughness"]).square().mean()
            + normal_anchor * (params["normal"] - source["normal"]).square().mean()
        )
        (loss + anchor).backward()
        optimizer.step()
        with torch.no_grad():
            params["albedo"].clamp_(0.0, 1.0)
            if constrained:
                params["roughness"].clamp_(min_roughness, max_roughness)
                params["normal"].copy_(_limit_normal(params["normal"], normal_reference))
            else:
                params["roughness"].clamp_(0.0, 1.0)
                params["normal"][..., :2].clamp_(-1.0, 1.0)
                params["normal"][..., 2:].clamp_(0.02, 1.0)
            history.append(_relative_l2(prediction, target, weights).item() if constrained else loss.item())

    if steps:
        with torch.no_grad():
            height, width = source["albedo"].shape[:2]
            observed = _coverage([surface[0] for surface, _, _, _ in samples], height, width, device)
            params["normal"].copy_(F.normalize(params["normal"], dim=-1))
            for key, value in params.items():
                value.copy_(torch.where(observed, value, source[key]))
        history.append(score())
    return {key: value.detach().cpu().numpy().copy() for key, value in maps.items()}, history
