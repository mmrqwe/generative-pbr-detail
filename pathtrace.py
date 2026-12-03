"""Mitsuba 3 path tracing and path replay gradients for fixed PBR geometry."""

from pathlib import Path
from tempfile import TemporaryDirectory

import drjit as dr
import mitsuba as mi
import numpy as np


def _bitmap(array):
    return mi.load_dict({
        "type": "bitmap", "bitmap": mi.Bitmap(np.ascontiguousarray(array, dtype=np.float32)),
        "raw": True, "filter_type": "bilinear", "wrap_mode": "clamp",
    })


def _write_obj(path, points, normal, uv):
    with path.open("w", encoding="ascii") as output:
        np.savetxt(output, points.reshape(-1, 3), fmt="v %.9g %.9g %.9g")
        np.savetxt(output, normal.reshape(-1, 3), fmt="vn %.9g %.9g %.9g")
        np.savetxt(output, uv.reshape(-1, 2), fmt="vt %.9g %.9g")
        indices = np.arange(1, points.size // 3 + 1).reshape(-1, 3)
        np.savetxt(output, np.repeat(indices, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")


def _studio_map():
    theta = (np.arange(128) + 0.5) * (np.pi / 128)
    phi = (np.arange(256) + 0.5) * (2 * np.pi / 256)
    x, z = np.sin(theta[:, None]) * np.sin(phi), -np.sin(theta[:, None]) * np.cos(phi)
    y = np.broadcast_to(np.cos(theta[:, None]), x.shape)
    direction = np.stack((x, y, z), axis=-1)
    values = np.full(direction.shape, 0.28, np.float32)
    for position, color, spread in (
        ((0.45, 0.78, 0.51), (5.8, 5.5, 5.0), 24),
        ((-0.72, 0.45, -0.52), (3.8, 4.4, 5.4), 17),
        ((0.58, -0.25, -0.77), (1.5, 1.4, 1.2), 12),
    ):
        cosine = direction @ (np.asarray(position) / np.linalg.norm(position))
        values += np.exp(spread * (cosine - 1.0))[..., None] * np.asarray(color)
    return mi.Bitmap(values)


def _tonemap(image):
    linear = dr.maximum(image, 0.0)
    display = linear / (1.0 + linear)
    return dr.select(display <= 0.0031308, 12.92 * display,
                     1.055 * dr.maximum(display, 0.0031308) ** (1.0 / 2.4) - 0.055)


def _interior(mask):
    height, width = mask.shape
    radius = max(1, round(min(height, width) / 128))
    padded = np.pad(mask, radius)
    result = mask.copy()
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            result &= padded[dy:dy + height, dx:dx + width]
    return result if result.any() else mask


def _flip_normal_y(value):
    channel = dr.arange(mi.UInt32, dr.width(value.array)) % 3
    return mi.TensorXf(dr.select(channel == 1, 1.0 - value.array, value.array), value.shape)


class PathTracer:
    """Use identical orthographic cameras for differentiation and conditioning."""

    def __init__(self, mesh, orbit, buffers, *, device="cuda", spp=32,
                 environment=None, relight_environment=None):
        if device not in ("cuda", "cpu") or spp < 1:
            raise ValueError("Path tracing requires a CUDA or CPU device and positive samples per pixel.")
        variant = "cuda_ad_rgb" if device == "cuda" else "llvm_ad_rgb"
        if not dr.has_backend(dr.JitBackend.CUDA if device == "cuda" else dr.JitBackend.LLVM):
            raise RuntimeError(f"Mitsuba's {variant} backend is unavailable on this machine.")
        mi.set_variant(variant)
        self.variant = variant
        self.mesh, self.orbit, self.buffers = mesh, orbit, buffers
        self.spp, self.environment, self.relight_environment = spp, environment, relight_environment
        self.scenes = {}

    def _camera(self, axes, size):
        transform = mi.ScalarTransform4f.look_at(
            origin=(axes[:, 2] * 3.0).tolist(), target=[0, 0, 0], up=axes[:, 1].tolist(),
        ) @ mi.ScalarTransform4f.scale([self.orbit.width * 0.5, self.orbit.width * 0.5, 1.0])
        return mi.load_dict({
            "type": "orthographic", "to_world": transform, "near_clip": 0.01, "far_clip": 10.0,
            "sampler": {"type": "independent", "sample_count": self.spp},
            "film": {"type": "hdrfilm", "width": size, "height": size, "pixel_format": "rgb",
                     "rfilter": {"type": "box"}},
        })

    def _build(self, maps, light):
        if light not in ("studio", "relit"):
            raise ValueError(f"Unknown lighting setup: {light}")
        source = self.relight_environment if light == "relit" and self.relight_environment else self.environment
        env_data = {"filename": str(Path(source).resolve())} if source else {"bitmap": _studio_map()}
        rotation = 100 if light == "relit" and not self.relight_environment else 0
        environment = {"type": "envmap", "to_world": mi.ScalarTransform4f.rotate([0, 1, 0], rotation), **env_data}
        scene_dict = {
            "type": "scene", "environment": environment,
            "integrator": {"type": "prb", "max_depth": 4, "rr_depth": 5},
        }
        size = self.buffers["mask"].shape[-1]
        cameras = [self._camera(axes, size) for axes in self.orbit.axes]
        scene_dict.update({f"camera_{i:02d}": sensor for i, sensor in enumerate(cameras)})
        base = _bitmap(maps["albedo"])
        roughness = _bitmap(maps["roughness"])
        metallic = _bitmap(maps["metallic"])
        tangent, bitangent = self.mesh.frames()
        handedness = np.sum(np.cross(self.mesh.normal.mean(axis=1), tangent) * bitangent, axis=-1) < 0
        with TemporaryDirectory(prefix="detail-prb-") as directory:
            for name, faces, sign in (("positive", ~handedness, 1), ("negative", handedness, -1)):
                if not faces.any():
                    continue
                path = Path(directory) / f"{name}.obj"
                _write_obj(path, self.orbit.corners[faces], self.mesh.normal[faces], self.mesh.uv[faces])
                scene_dict[name] = {
                    "type": "obj", "filename": str(path), "flip_tex_coords": False,
                    "bsdf": {
                        "type": "normalmap", "normalmap": _bitmap(maps["normal"] * (0.5, sign * 0.5, 0.5) + 0.5),
                        "bsdf": {"type": "principled", "base_color": base, "roughness": roughness, "metallic": metallic},
                    },
                }
            scene = mi.load_dict(scene_dict)
        return scene, mi.traverse(scene), cameras

    def _get_scene(self, maps, light):
        if light not in self.scenes:
            self.scenes[light] = self._build(maps, light)
        return self.scenes[light]

    @staticmethod
    def _material(params, maps):
        names = {"base_color.data": "albedo", "roughness.data": "roughness", "metallic.data": "metallic"}
        assigned = set()
        for key in params.keys():
            name = next((name for suffix, name in names.items() if key.endswith(suffix)), None)
            if name:
                params[key] = maps[name]
                assigned.add(name)
            elif key.endswith("normalmap.data"):
                params[key] = _flip_normal_y(maps["normal"]) if key.startswith("negative.") else maps["normal"]
                assigned.add("normal")
        if assigned != {"albedo", "roughness", "normal", "metallic"}:
            raise RuntimeError(f"Mitsuba did not expose all four texture parameters: {sorted(assigned)}")
        params.update()

    @staticmethod
    def _tensors(maps):
        result = {key: mi.TensorXf(np.ascontiguousarray(value, dtype=np.float32)) for key, value in maps.items()}
        result["normal"] = result["normal"] * 0.5 + 0.5
        return result

    def render(self, maps, *, light="studio", spp=None, seed=0):
        """Path-trace RGB views and composite the supplied camera masks on gray."""
        samples = self.spp if spp is None else spp
        if samples < 1:
            raise ValueError("Render samples per pixel must be positive.")
        scene, params, cameras = self._get_scene(maps, light)
        pixels = self.buffers["mask"].shape[1] * self.buffers["mask"].shape[2]
        chunk = min(samples, max(1, 12_000_000 // pixels))
        images = []
        with dr.suspend_grad():
            self._material(params, self._tensors(maps))
            for index, camera in enumerate(cameras):
                if chunk == samples:
                    frame = mi.render(scene, sensor=camera, spp=samples, seed=seed + index)
                else:
                    frame = 0
                    for batch, start in enumerate(range(0, samples, chunk)):
                        count = min(chunk, samples - start)
                        value = mi.render(scene, sensor=camera, spp=count, seed=seed + index + batch * len(cameras))
                        frame += value * (count / samples)
                        dr.eval(frame)
                images.append(_tonemap(frame).numpy())
        return np.where(self.buffers["mask"][..., None], np.stack(images), np.float32(0.55))

    def fit(self, initial, targets, *, steps, seed=0, spp=None, lr=0.001):
        """Recover texture parameters using Path Replay Backpropagation and Adam."""
        spp = self.spp if spp is None else spp
        if steps < 0 or spp < 1 or not np.isfinite(lr) or lr <= 0:
            raise ValueError("Fit requires nonnegative steps, positive samples per pixel and positive learning rate.")
        masks = self.buffers["mask"]
        targets = np.asarray(targets, dtype=np.float32)
        if targets.shape != (*masks.shape, 3) or not np.isfinite(targets).all():
            raise ValueError("targets must contain one finite RGB image per camera")
        scene, params, cameras = self._get_scene(initial, "studio")
        source = self._tensors(initial)
        samples = []
        for i, mask in enumerate(masks):
            target = targets[i].clip(0.0, 1.0)
            luminance = target @ np.array((0.2126, 0.7152, 0.0722), np.float32)
            cosine = (self.buffers["normal"][i] * self.buffers["view"][i]).sum(axis=-1).clip(0, 1)
            weights = cosine * _interior(mask) / np.square(luminance + 0.12)
            if weights.sum() > 0:
                weights = np.repeat((weights / (3.0 * weights.sum()))[..., None], 3, axis=-1)
                samples.append((cameras[i], mi.TensorXf(target), mi.TensorXf(weights)))
        if not samples:
            raise ValueError("No front-facing surface is visible in the input views.")

        optimum = mi.ad.Adam(lr=lr, params={key: source[key] for key in ("albedo", "roughness", "normal")},
                             mask_updates=True)
        optimum.set_learning_rate({"normal": lr * 0.05})  # Normal tensors are stored in [0, 1].

        def update():
            self._material(params, {**optimum, "metallic": source["metallic"]})

        def loss_for(sample, sample_seed, *, differentiable):
            camera, target, weights = sample
            if differentiable:
                value = mi.render(scene, params=params, sensor=camera, spp=spp, spp_grad=spp, seed=sample_seed)
            else:
                value = mi.render(scene, sensor=camera, spp=self.spp, seed=sample_seed)
            return dr.sum(dr.square(_tonemap(value) - target) * weights)

        def score():
            with dr.suspend_grad():
                return float(np.mean([float(loss_for(sample, seed + i, differentiable=False).array[0])
                                      for i, sample in enumerate(samples)]))

        update()
        history = [score()]
        rng = np.random.default_rng(seed)
        for step in range(steps):
            if step % len(samples) == 0:
                order = rng.permutation(len(samples))
            sample = samples[order[step % len(samples)]]
            value = loss_for(sample, int(rng.integers(1, 2**31)), differentiable=True)
            dr.backward(value)
            optimum.step()
            for key in optimum.keys():
                optimum[key] = dr.clip(optimum[key], 0.0, 1.0)
            update()
            history.append(float(value.array[0]))
        if steps:
            history.append(score())

        normals = optimum["normal"].numpy() * 2 - 1
        changed = np.any(np.abs(normals - initial["normal"]) > 1e-6, axis=-1, keepdims=True)
        normals = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
        return {"albedo": optimum["albedo"].numpy(), "normal": np.where(changed, normals, initial["normal"]),
                "roughness": optimum["roughness"].numpy(), "metallic": initial["metallic"].copy()}, history
