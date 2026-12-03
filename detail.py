"""Turn prompt-guided multi-view edits into an editable PBR material."""

import argparse
import json
import math
import struct
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from diffusion import DEFAULT_MODEL, DEFAULT_NORMAL, DEFAULT_TILE, pack_views, unpack_views
from geometry import Orbit, load_obj, unit


ROOT = Path(__file__).resolve().parent
DEMO_PROMPT = (
    "A studio photograph of the same antique pale jade-green glazed ceramic vase, "
    "fine dark crackle lines in the celadon glaze, subtle tan wear and tiny chips along "
    "the raised ridges and rim, preserve the original shape, neutral gray background"
)
NEGATIVE_PROMPT = "changed silhouette, different object, extra objects, lettering, logo, patterned background"


def srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - 0.055)


def image(array):
    return Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))


def read_image(path, mode, size=None):
    with Image.open(path) as original:
        result = original.convert(mode)
        if size is not None and result.size != size:
            result = result.resize(size, Image.Resampling.BILINEAR)
        return np.asarray(result, dtype=np.float32) / 255


def load_maps(args):
    size = args.texture_size
    dimensions = (size, size)
    defaults = (0.46, 0.63, 0.52) if args.command == "demo" else (0.55, 0.55, 0.55)
    albedo = read_image(args.albedo, "RGB", dimensions) if args.albedo else np.broadcast_to(
        np.asarray(defaults, dtype=np.float32), (*dimensions, 3)
    ).copy()
    normal = unit(2 * read_image(args.normal, "RGB", dimensions) - 1) if args.normal else np.broadcast_to(
        np.asarray((0, 0, 1), dtype=np.float32), (*dimensions, 3)
    ).copy()
    roughness = read_image(args.roughness, "L", dimensions) if args.roughness else np.full(dimensions, 0.45, np.float32)
    metallic = read_image(args.metallic, "L", dimensions) if args.metallic else np.zeros(dimensions, np.float32)
    return {"albedo": srgb_to_linear(albedo), "normal": normal, "roughness": roughness[..., None], "metallic": metallic[..., None]}


def write_demo_obj(path):
    # The profile runs from the lower outside wall over the rolled lip to the inside floor.
    profile = np.array([
        (0.045, -0.88), (0.28, -0.88), (0.34, -0.87), (0.37, -0.84), (0.37, -0.79),
        (0.34, -0.76), (0.39, -0.71), (0.47, -0.63), (0.52, -0.54), (0.56, -0.42),
        (0.59, -0.27), (0.60, -0.11), (0.59, 0.04), (0.55, 0.18), (0.49, 0.30),
        (0.41, 0.40), (0.33, 0.47), (0.28, 0.56), (0.26, 0.67), (0.26, 0.75),
        (0.29, 0.80), (0.31, 0.82), (0.32, 0.86), (0.30, 0.89), (0.26, 0.89),
        (0.23, 0.86), (0.22, 0.80), (0.21, 0.66), (0.23, 0.53), (0.30, 0.41),
        (0.41, 0.30), (0.48, 0.14), (0.53, -0.10), (0.52, -0.37), (0.43, -0.59),
        (0.30, -0.69), (0.16, -0.72), (0.045, -0.72),
    ])
    segments = 96
    angle = np.linspace(0, 2 * np.pi, segments + 1)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    distance /= distance[-1]
    normals = unit(np.stack((np.gradient(profile[:, 1]), -np.gradient(profile[:, 0])), axis=1))
    lines = ["o Celadon_Vase"]
    for ring, (radius, y) in enumerate(profile):
        for column, a in enumerate(angle):
            c, s = math.cos(a), math.sin(a)
            lines.extend((
                f"v {radius*c:.8f} {y:.8f} {radius*s:.8f}",
                f"vt {0.02 + 0.90*column/segments:.8f} {0.98 - 0.96*distance[ring]:.8f}",
                f"vn {normals[ring, 0]*c:.8f} {normals[ring, 1]:.8f} {normals[ring, 0]*s:.8f}",
            ))
    width = segments + 1
    for ring in range(len(profile) - 1):
        for column in range(segments):
            a = ring * width + column + 1
            ids = (a, a+width, a+width+1, a+1)
            lines.append("f " + " ".join(f"{i}/{i}/{i}" for i in ids))
    # The disk caps use spare UV space outside the wall strip.
    for ring, y, sign, uv_y in ((0, -0.88, -1, 0.1), (len(profile)-1, -0.72, 1, 0.25)):
        center = len(profile) * width + 1 + (segments+2) * (sign == 1)
        for i, a in enumerate(np.r_[0, angle]):
            radius = 0 if i == 0 else profile[ring, 0]
            c, s = math.cos(a), math.sin(a)
            lines.extend((f"v {radius*c:.8f} {y:.8f} {radius*s:.8f}",
                          f"vt {0.96 + (0.025*c if i else 0):.8f} {uv_y + (0.025*s if i else 0):.8f}",
                          f"vn 0 {sign} 0"))
        for column in range(segments):
            a, b = center+1+column, center+2+column
            ids = (center, a, b) if sign < 0 else (center, b, a)
            lines.append("f " + " ".join(f"{i}/{i}/{i}" for i in ids))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fixture_material(initial, seed):
    """Install a known texture change for testing the inverse stage."""
    height, width = initial["albedo"].shape[:2]
    y, x = np.mgrid[:height, :width].astype(np.float32) / max(height, width)
    rng = np.random.default_rng(seed)
    distances = np.full((2, height, width), np.inf, np.float32)
    for cx, cy in rng.uniform(-0.1, 1.1, (110, 2)):
        dx = x - cx + 0.005 * np.sin(63 * y + cx)
        dy = y - cy + 0.006 * np.cos(56 * x + cy)
        candidate = dx**2 + dy**2
        distances[1] = np.minimum(distances[1], np.maximum(distances[0], candidate))
        distances[0] = np.minimum(distances[0], candidate)
    gap = np.sqrt(distances[1]) - np.sqrt(distances[0])
    crack = 0.70 * np.exp(-np.square(gap / 0.004))
    flecks = 0.18 * np.maximum(np.sin(183 * x + 31 * y) * np.cos(123 * y) - 0.35, 0)
    base = initial["albedo"]
    aged = np.clip(base * (1 - crack[..., None]) + flecks[..., None] * (0.34, 0.19, 0.06), 0, 1)
    gy, gx = np.gradient(crack)
    normal = unit(np.stack((gx * 0.9, -gy * 0.9, np.ones_like(crack)), axis=-1))
    return {**initial, "albedo": aged.astype(np.float32), "normal": normal,
            "roughness": np.clip(initial["roughness"] + (0.2 * crack + flecks)[..., None], 0, 1)}


def comparison(path, rows):
    views, size = rows[0][1].shape[:2]
    pad, band = 4, 25
    canvas = Image.new("RGB", (views * (size + pad) + pad, len(rows) * (size + band) + pad), "#161a1e")
    draw = ImageDraw.Draw(canvas)
    for index, (label, group) in enumerate(rows):
        y = index * (size + band)
        draw.text((pad + 2, y + 6), label, fill="#f2f3f4")
        for view, pixels in enumerate(group):
            canvas.paste(image(pixels), (pad + view * (size + pad), y + band - 2))
    canvas.save(path)


def export_material(path, mesh, maps):
    rgb = image(linear_to_srgb(maps["albedo"]))
    normal = image(maps["normal"] * 0.5 + 0.5)
    roughness = image(maps["roughness"][..., 0])
    metallic = image(maps["metallic"][..., 0])
    orm = Image.merge("RGB", (Image.new("L", roughness.size, 255), roughness, metallic))
    for texture, name in ((rgb, "base_color"), (normal, "normal"), (roughness, "roughness"),
                          (metallic, "metallic")):
        texture.save(path / f"{name}.png")

    data = bytearray()
    views, accessors = [], []

    def append_buffer(payload, target=None):
        offset = len(data)
        data.extend(payload)
        data.extend(b"\x00" * (-len(data) % 4))
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(payload)}
        if target is not None:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    position = mesh.corners.reshape(-1, 3)
    vertex_normal = mesh.normal.reshape(-1, 3)
    tangent, bitangent = mesh.frames()
    tangent = np.repeat(tangent, 3, axis=0)
    tangent = unit(tangent - (tangent * vertex_normal).sum(axis=-1, keepdims=True) * vertex_normal)
    sign = np.sign((np.cross(vertex_normal, tangent) * np.repeat(bitangent, 3, axis=0)).sum(axis=-1))
    tangent = np.column_stack((tangent, np.where(sign < 0, -1, 1)))
    attributes = {
        "POSITION": position, "NORMAL": vertex_normal, "TANGENT": tangent, "TEXCOORD_0": mesh.uv.reshape(-1, 2)
    }
    for name, array in attributes.items():
        buffer = append_buffer(array.astype("<f4").tobytes(), 34962)
        accessor = {"bufferView": buffer, "componentType": 5126, "count": len(array), "type": f"VEC{array.shape[1]}"}
        if name == "POSITION":
            accessor.update(min=position.min(axis=0).tolist(), max=position.max(axis=0).tolist())
        accessors.append(accessor)

    embedded_images = []
    for texture, name in ((rgb, "Base Color"), (normal, "Tangent Normal"), (orm, "Roughness / Metallic")):
        with BytesIO() as buffer:
            texture.save(buffer, format="PNG")
            embedded_images.append({"name": name, "mimeType": "image/png", "bufferView": append_buffer(buffer.getvalue())})

    document = {
        "asset": {"version": "2.0", "generator": "Generative Detail"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {name: i for i, name in enumerate(attributes)}, "material": 0}]}],
        "materials": [{
            "name": mesh.material or "Enhanced PBR",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 2}},
            "normalTexture": {"index": 1},
        }],
        "samplers": [{"wrapS": 33071, "wrapT": 33071}],
        "textures": [{"source": i, "sampler": 0} for i in range(3)],
        "images": embedded_images, "buffers": [{"byteLength": len(data)}], "bufferViews": views, "accessors": accessors,
    }
    header = json.dumps(document, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    header += b" " * (-len(header) % 4)
    with (path / "enhanced.glb").open("wb") as output:
        output.write(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(data)))
        output.write(struct.pack("<I4s", len(header), b"JSON"))
        output.write(header)
        output.write(struct.pack("<I4s", len(data), b"BIN\0"))
        output.write(data)


def model_path(override, default, weight):
    if override:
        return override
    local = ROOT / ".models" / default.split("/")[-1]
    return str(local) if (local / weight).is_file() else default


def imagegen_prompt(description, count):
    side = math.isqrt(count)
    return (
        f"Edit the supplied {side} by {side} grid of orthographic renders in place.\n"
        f"Material edit: {description.strip()}\n"
        "Keep every view's exact framing, scale, geometry, silhouette, hardware and lighting. "
        "Keep the neutral gray background and the equal, borderless grid. Change only the surface "
        "material, and repeat each distinct mark at the same physical location whenever visible "
        "in multiple views. Keep unaffected surfaces clean. Preserve the original shading and "
        "avoid introducing highlights, cast shadows, text, logos or perspective changes.\n"
    )


def process(args):
    import torch

    from pbr import fit, render

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch cannot see CUDA. Install its CUDA build or choose --device cpu.")
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    if args.command == "run":
        mesh = load_obj(args.mesh)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.command == "demo":
        args.mesh = args.out / "input.obj"
        write_demo_obj(args.mesh)
        mesh = load_obj(args.mesh)
    initial = load_maps(args)
    print(f"Rendering {args.views} views at {args.size}x{args.size} on {device}.", flush=True)
    orbit = Orbit(mesh, args.views)
    buffers = orbit.buffers(args.size)
    if np.any(~buffers["mask"].any(axis=(1, 2))):
        raise ValueError("at least one camera sees no geometry")
    path_tracer = None
    if args.renderer == "mitsuba":
        from pathtrace import PathTracer

        path_tracer = PathTracer(mesh, orbit, buffers, device=device, spp=args.render_spp,
                                 environment=args.environment, relight_environment=args.relight_environment)

    def render_maps(maps, light="studio"):
        if path_tracer is not None:
            return path_tracer.render(maps, light=light)
        return render(buffers, maps, device=device, light=light)

    before = render_maps(initial)
    image(pack_views(before)).save(args.out / "input_grid.png")
    image(pack_views(buffers["control_normal"])).save(args.out / "normal_grid.png")

    if args.prepare_only or (args.generator != "local" and not (args.target_grid or args.fixture)):
        if args.generator == "imagegen":
            (args.out / "imagegen_prompt.txt").write_text(imagegen_prompt(args.prompt, args.views), encoding="utf-8")
        print(f"Conditioning grids written to {args.out.resolve()}. Supply an edited grid with --target-grid.", flush=True)
        return
    registration = None
    if args.target_grid:
        side = math.isqrt(args.views) * args.size
        grid = read_image(args.target_grid, "RGB")
        if args.generator == "imagegen" and grid.shape[0] == grid.shape[1] and grid.shape[0] != side:
            resized = image(grid).resize((side, side), Image.Resampling.LANCZOS)
            grid = np.asarray(resized, dtype=np.float32) / 255
        if grid.shape != (side, side, 3):
            raise ValueError(f"edited grid must measure {side}x{side} pixels")
        targets = unpack_views(grid, args.views)
        source = "ImageGen" if args.generator == "imagegen" else "external grid"
        if args.generator == "imagegen":
            from alignment import align_views

            targets, registration = align_views(targets, buffers["mask"], apply=True)
            (args.out / "registration.json").write_text(json.dumps(registration, indent=2) + "\n", encoding="utf-8")
            if not registration["usable"]:
                raise ValueError("ImageGen grid needs review. See registration.json and regenerate displaced views.")
    elif args.fixture:
        targets = render_maps(fixture_material(initial, args.seed))
        source = "synthetic fixture"
    else:
        from diffusion import edit

        if path_tracer is not None:
            import drjit

            drjit.flush_malloc_cache()
        sizes = [args.size // factor for factor in (8, 16, 32, 64)]
        samples = orbit.noise_samples(sizes[0])
        matches = {size: orbit.correspondences(buffers, size) for size in sizes} if args.bias else {}
        print("Generating the multi-view edit with Stable Diffusion and two ControlNets.", flush=True)
        models = {
            "model": model_path(args.model, DEFAULT_MODEL, "unet/diffusion_pytorch_model.fp16.safetensors"),
            "tile_model": model_path(args.tile_model, DEFAULT_TILE, "diffusion_pytorch_model.safetensors"),
            "normal_model": model_path(args.normal_model, DEFAULT_NORMAL, "diffusion_pytorch_model.fp16.safetensors"),
        }
        targets = edit(
            before, buffers["control_normal"], samples, matches, prompt=args.prompt, negative_prompt=args.negative_prompt,
            seed=args.seed, steps=args.diffusion_steps, strength=args.strength, guidance=args.guidance, tile_scale=args.tile_scale,
            normal_scale=args.normal_scale, bias=args.bias, device=device, **models,
        )
        source = "stable diffusion"
        if device == "cuda":
            torch.cuda.empty_cache()
    image(pack_views(targets)).save(args.out / "target_grid.png")
    print(f"Fitting base color, tangent normals and roughness for {args.fit_steps} updates.", flush=True)
    if path_tracer is not None:
        result, history = path_tracer.fit(initial, targets, steps=args.fit_steps, seed=args.seed, spp=args.fit_spp)
    else:
        result, history = fit(buffers, initial, targets, steps=args.fit_steps, device=device, seed=args.seed,
                              constrained=args.target_grid is not None)
    recovered = render_maps(result)
    relit = render_maps(result, light="relit")
    export_material(args.out, mesh, result)
    comparison(args.out / "comparison.png",
               [("Input", before), ("Target", targets), ("Recovered PBR", recovered), ("Recovered PBR under different lighting", relit)])
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    report = {"settings": settings, "device": device, "targets": source, "triangles": len(mesh.corners),
              "initial_loss": float(history[0]), "final_loss": float(history[-1]), "optimization_loss": list(map(float, history))}
    if source == "stable diffusion":
        report["models"] = models
    if registration is not None:
        report["registration"] = registration
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Complete. Loss {history[0]:.5f} -> {history[-1]:.5f}. Output: {args.out.resolve()}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="process the built-in ceramic vase")
    run = commands.add_parser("run", help="process your UV-unwrapped OBJ")
    run.add_argument("mesh", type=Path)
    for command in (demo, run):
        is_demo = command is demo
        command.add_argument("--out", type=Path, required=True, help="new output directory")
        command.add_argument("--prompt", default=DEMO_PROMPT if is_demo else "", help="desired material details")
        command.add_argument("--negative-prompt", default=NEGATIVE_PROMPT)
        command.add_argument("--albedo", type=Path, help="sRGB base-color image")
        command.add_argument("--normal", type=Path, help="OpenGL tangent-space +Y normal image")
        command.add_argument("--roughness", type=Path)
        command.add_argument("--metallic", type=Path)
        command.add_argument("--texture-size", type=int, default=512)
        command.add_argument("--views", type=int, choices=(4, 9, 16), default=9)
        command.add_argument("--size", type=int, default=320, help="pixels per side of each rendered view, multiple of 64")
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        command.add_argument("--generator", choices=("imagegen", "local", "external"), default="imagegen",
                             help="ImageGen handoff (default), explicit local SD 1.5, or a pixel-aligned external grid")
        command.add_argument("--renderer", choices=("local", "mitsuba"), default="mitsuba")
        command.add_argument("--environment", type=Path, help="HDR or EXR lighting for Mitsuba")
        command.add_argument("--relight-environment", type=Path, help="second HDR or EXR for Mitsuba relighting")
        command.add_argument("--render-spp", type=int, default=128, help="Mitsuba samples per pixel for images")
        command.add_argument("--fit-spp", type=int, default=128, help="Mitsuba samples per pixel in forward/backward fitting")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--diffusion-steps", type=int, default=25)
        command.add_argument("--fit-steps", type=int, default=500)
        command.add_argument("--strength", type=float, default=0.50)
        command.add_argument("--guidance", type=float, default=9.0)
        command.add_argument("--tile-scale", type=float, default=0.40)
        command.add_argument("--normal-scale", type=float, default=0.75)
        command.add_argument("--bias", type=float, default=1.5, help="attention boost on projected correspondences")
        command.add_argument("--model")
        command.add_argument("--tile-model")
        command.add_argument("--normal-model")
        stages = command.add_mutually_exclusive_group()
        stages.add_argument("--prepare-only", action="store_true", help="write RGB and normal grids")
        stages.add_argument("--target-grid", type=Path, help="use a supplied edited grid with the same tile layout")
        stages.add_argument("--fixture", action="store_true", help="use deterministically generated test targets")
    args = parser.parse_args()
    if args.size < 64 or args.size % 64:
        parser.error("--size must be a positive multiple of 64")
    if args.texture_size < 8 or args.fit_steps < 1:
        parser.error("--texture-size must be at least 8 and --fit-steps at least 1")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if min(args.render_spp, args.fit_spp) < 1:
        parser.error("Mitsuba sample counts must be positive")
    if args.renderer != "mitsuba" and (args.environment or args.relight_environment):
        parser.error("environment files require --renderer mitsuba")
    if not (0 < args.strength <= 1) or args.diffusion_steps < 2 or int(args.diffusion_steps * args.strength) < 1:
        parser.error("choose a strength in (0, 1] and enough diffusion steps for at least one denoising step")
    if not all(math.isfinite(value) and value >= 0 for value in (args.guidance, args.tile_scale, args.normal_scale, args.bias)):
        parser.error("guidance, ControlNet scales and bias must be finite and non-negative")
    if args.generator == "local" and args.target_grid:
        parser.error("use --generator imagegen or external when supplying --target-grid")
    if not (args.prepare_only or args.target_grid or args.fixture) and args.generator != "external" and not args.prompt.strip():
        parser.error("--prompt is required for diffusion editing")
    return args


if __name__ == "__main__":
    try:
        process(parse_args())
    except (ValueError, OSError, RuntimeError) as error:
        sys.exit(f"Error: {error}")
