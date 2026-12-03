"""Stable Diffusion 1.5 multiview editing with geometry-aware attention."""

from math import isqrt, sqrt
from pathlib import Path

import numpy as np


DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_TILE = "ControlNet-1-1-preview/control_v11f1e_sd15_tile"
DEFAULT_NORMAL = "lllyasviel/control_v11p_sd15_normalbae"
_REVISIONS = {
    DEFAULT_MODEL: "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    DEFAULT_TILE: "4db89880533c858b379a07cfb438995c5c8d7734",
    DEFAULT_NORMAL: "cb7296e6587a219068e9d65864e38729cd862aa8",
}


def pack_views(views):
    """Pack V x H x W x C views into one square arrangement in row order."""
    count, height, width, channels = views.shape
    side = isqrt(count)
    if not count or side * side != count:
        raise ValueError("The view count must be a nonzero square.")
    tiles = views.reshape(side, side, height, width, channels)
    return tiles.transpose(0, 2, 1, 3, 4).reshape(side * height, side * width, channels)


def unpack_views(image, count):
    """Undo pack_views for a grid containing count views."""
    height, width, channels = image.shape
    side = isqrt(count)
    if not count or side * side != count or height % side or width % side:
        raise ValueError("Image dimensions must match the square view grid.")
    height, width = height // side, width // side
    tiles = image.reshape(side, height, side, width, channels)
    return tiles.transpose(0, 2, 1, 3, 4).reshape(count, height, width, channels)


def uv_noise(uv, areas, seed, resolution=1024):
    """Project one Gaussian UV field into all views using subpixel UV areas."""
    if uv.ndim != 5 or uv.shape[-1] != 2 or uv.shape[:-1] != areas.shape:
        raise ValueError("UV samples must have shape (views, height, width, samples, 2).")
    generator = np.random.default_rng(seed)
    texture = generator.standard_normal((resolution * resolution, 4), dtype=np.float32)
    valid = np.isfinite(areas) & (areas > 0)
    valid &= (np.isfinite(uv) & (uv >= 0) & (uv <= 1)).all(axis=-1)
    areas = np.where(valid, areas, 0).astype(np.float32)
    safe_uv = np.where(valid[..., None], uv, 0)
    xy = np.minimum((safe_uv * resolution).astype(np.int32), resolution - 1)
    texel = xy[..., 1] * resolution + xy[..., 0]

    # Repeated samples of one texel share exactly the same noise value. Include
    # their covariance in the normalization instead of estimating it from area.
    total_area = areas.sum(axis=-1)
    subpixel_weights = areas / np.maximum(total_area[..., None], 1e-20)
    accumulated = np.zeros((*total_area.shape, 4), dtype=np.float32)
    variance = np.zeros_like(total_area)
    for index in range(areas.shape[-1]):
        weight = subpixel_weights[..., index]
        accumulated += texture[texel[..., index]] * weight[..., None]
        same_texel = texel[..., :index] == texel[..., index, None]
        correlated = (same_texel * subpixel_weights[..., :index]).sum(axis=-1)
        variance += weight * (weight + 2 * correlated)

    projected = accumulated / np.sqrt(np.maximum(variance[..., None], 1e-20))
    coverage = np.clip(total_area * resolution**2 - 1, 0, 1)
    mix = (coverage**2 * (3 - 2 * coverage)).astype(np.float32)[..., None]
    independent = generator.standard_normal(accumulated.shape, dtype=np.float32)
    return projected * mix + independent * np.sqrt(1 - mix**2)


def _projected_keys(correspondences):
    count, size, width, target_count, channels = correspondences.shape
    if width != size or target_count != count or channels != 2:
        raise ValueError("Correspondences must have shape (views, size, size, views, 2).")
    # Queries and keys follow the raster order of the entire packed image.
    points = pack_views(correspondences.reshape(count, size, size, count * 2))
    points = points.reshape(-1, count, 2).transpose(1, 0, 2)
    finite = np.isfinite(points).all(axis=-1)
    valid = finite & (points >= 0).all(axis=-1) & (points <= size - 1).all(axis=-1)
    side = isqrt(count)
    key_y, key_x = np.indices((side * size, side * size))
    key_view = (key_y // size * side + key_x // size).reshape(-1)
    valid &= key_view[None] != np.arange(count)[:, None]
    # An out-of-range sentinel keeps invalid entries out of any neighborhood.
    safe_points = np.where(valid[..., None], points, -size - 16)
    return np.ascontiguousarray(np.floor(safe_points + 0.5).astype(np.int32))


def _matching_keys(points, size, start, end, radius):
    """Select visible keys that project into the neighborhood of each query."""
    count = points.shape[0]
    side = isqrt(count)
    if isinstance(points, np.ndarray):
        rows = np.arange(start, end)
        absolute = np.abs
    else:
        import torch

        rows = torch.arange(start, end, device=points.device)
        absolute = torch.abs
    query_y = rows // (side * size)
    query_x = rows % (side * size)
    query_view = query_y // size * side + query_x // size
    x_match = absolute(points[:, :, 0][query_view] - (query_x % size)[:, None]) <= radius
    y_match = absolute(points[:, :, 1][query_view] - (query_y % size)[:, None]) <= radius
    return x_match & y_match


def correspondence_bias(correspondences, start, end, radius=0, bias=1.0):
    """Return bias scores for a group of packed queries. Requires only NumPy."""
    points = _projected_keys(correspondences)
    matches = _matching_keys(points, correspondences.shape[1], start, end, radius)
    return matches.astype(np.float32) * bias


class _ProjectedAttention:
    def __init__(self, correspondences, strength):
        self.strength = strength
        self.layers = {}
        self.device_points = {}
        for size, radius in zip(sorted(correspondences, reverse=True), (4, 2, 1, 0)):
            points = _projected_keys(correspondences[size])
            self.layers[points.shape[1]] = (size, radius, points)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None):
        import torch
        import torch.nn.functional as F

        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_shape = hidden_states.shape
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.flatten(2).transpose(1, 2)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        batch, count, _ = hidden_states.shape

        query, key, value = (
            projection(hidden_states).reshape(batch, count, attn.heads, -1).transpose(1, 2)
            for projection in (attn.to_q, attn.to_k, attn.to_v)
        )
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)
        size, radius, points = self.layers[count]
        cache_key = (count, query.device)
        if cache_key not in self.device_points:
            self.device_points[cache_key] = torch.from_numpy(points).to(query.device)
        points = self.device_points[cache_key]

        # Keep the dense score bias bounded to a group of queries. Each group
        # still attends to all keys and receives the same softmax as a full mask.
        scale = attn.scale
        chunk = min(128, max(8, 1048576 // count))
        output = torch.empty_like(query)
        for start in range(0, count, chunk):
            end = min(start + chunk, count)
            weight = _matching_keys(points, size, start, end, radius).to(query.dtype)
            weight.mul_(self.strength * scale)
            output[:, :, start:end] = F.scaled_dot_product_attention(
                query[:, :, start:end], key, value, attn_mask=weight[None, None], scale=scale,
            )

        output = output.transpose(1, 2).reshape(batch, count, -1)
        output = attn.to_out[1](attn.to_out[0](output))
        if len(input_shape) == 4:
            output = output.transpose(1, 2).reshape(input_shape)
        if attn.residual_connection:
            output = output + residual
        return output / attn.rescale_output_factor


def _checkpoint_options(name, dtype, fp16_file, fp16):
    options = {"torch_dtype": dtype, "use_safetensors": True}
    path = Path(name)
    if path.is_dir():
        if fp16_file and (path / fp16_file).is_file():
            options["variant"] = "fp16"
    elif name in _REVISIONS:
        options["revision"] = _REVISIONS[name]
        if fp16_file and fp16:
            options["variant"] = "fp16"
    return options


def edit(rgb, normals, uv_samples, correspondences, *, prompt, negative_prompt="",
         seed=0, steps=30, strength=0.4, guidance=14.5, tile_scale=0.4,
         normal_scale=0.7, bias=1.5, model=DEFAULT_MODEL, tile_model=DEFAULT_TILE,
         normal_model=DEFAULT_NORMAL, device="cuda"):
    """Edit a grid of rendered views with two ControlNets and shared UV geometry."""
    import torch
    from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetImg2ImgPipeline

    count, height, width, channels = rgb.shape
    if count not in (4, 9, 16) or height != width or height % 64 or height == 0 or channels != 3:
        raise ValueError("Expected 4, 9, or 16 square RGB views with size divisible by 64.")
    if normals.shape != rgb.shape:
        raise ValueError("Normal images must match the RGB views.")
    if not 0 < strength <= 1 or steps * strength < 1:
        raise ValueError("Strength must be in (0, 1] with at least one denoising step.")

    sizes = {height // factor for factor in (8, 16, 32, 64)}
    if bias > 0:
        for size in sizes:
            if size not in correspondences or correspondences[size].shape != (count, size, size, count, 2):
                raise ValueError(f"Missing or malformed {size}x{size} view correspondences.")

    uv, areas = uv_samples
    if uv.shape[:3] != (count, height // 8, width // 8):
        raise ValueError("UV subpixels must match the per-view latent dimensions.")
    noise = pack_views(uv_noise(uv, areas, seed))
    rgb_grid = np.ascontiguousarray(pack_views(rgb)[None], dtype=np.float32)
    normal_grid = np.ascontiguousarray(pack_views(normals)[None], dtype=np.float32)

    device = torch.device(device)
    fp16 = device.type == "cuda"
    if fp16 and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled build of PyTorch.")
    if fp16 and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.float16 if fp16 else torch.float32
    controls = [
        ControlNetModel.from_pretrained(tile_model, **_checkpoint_options(tile_model, dtype, None, fp16)),
        ControlNetModel.from_pretrained(normal_model, **_checkpoint_options(
            normal_model, dtype, "diffusion_pytorch_model.fp16.safetensors", fp16,
        )),
    ]
    pipeline = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        model, controlnet=controls, **_checkpoint_options(
            model, dtype, "unet/diffusion_pytorch_model.fp16.safetensors", fp16,
        ),
    )
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    if bias > 0:
        processor = _ProjectedAttention({size: correspondences[size] for size in sizes}, bias)
        pipeline.unet.set_attn_processor({
            name: processor if name.endswith(".attn1.processor") else original
            for name, original in pipeline.unet.attn_processors.items()
        })
    if fp16:
        pipeline.enable_model_cpu_offload(device=device)
    else:
        pipeline.to(device)
    pipeline.enable_vae_tiling()
    pipeline.enable_vae_slicing()

    with torch.inference_mode():
        # Encode and decode the views independently, as in Appendix A.3.
        # Convolution across adjacent canvas tiles would mix unrelated pixels.
        source = pipeline.image_processor.preprocess(rgb).to(device=device, dtype=dtype)
        latent_views = pipeline.vae.encode(source).latent_dist.mode() * pipeline.vae.config.scaling_factor
        _, channels, latent_h, latent_w = latent_views.shape
        side = isqrt(count)
        latent = latent_views.reshape(side, side, channels, latent_h, latent_w)
        latent = latent.permute(2, 0, 3, 1, 4).reshape(1, channels, side * latent_h, side * latent_w)
        pipeline.scheduler.set_timesteps(steps, device=device)
        timesteps, _ = pipeline.get_timesteps(steps, strength, device)
        noise = torch.from_numpy(noise.transpose(2, 0, 1)[None]).to(device=device, dtype=dtype)
        noisy_latent = pipeline.scheduler.add_noise(latent, noise, timesteps[:1])
        result = pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=rgb_grid,
            control_image=[rgb_grid, normal_grid],
            num_inference_steps=steps,
            strength=strength,
            guidance_scale=guidance,
            controlnet_conditioning_scale=[tile_scale, normal_scale],
            generator=torch.Generator(device=device).manual_seed(seed),
            latents=noisy_latent,
            output_type="latent",
        )
        latent = result.images.reshape(channels, side, latent_h, side, latent_w)
        latent_views = latent.permute(1, 3, 0, 2, 4).reshape(count, channels, latent_h, latent_w)
        decoded = pipeline.vae.decode(latent_views / pipeline.vae.config.scaling_factor).sample
        decoded, flagged = pipeline.run_safety_checker(decoded, device, dtype)
        if flagged is not None and any(flagged):
            raise RuntimeError("The diffusion safety checker did not return a usable image.")
        images = pipeline.image_processor.postprocess(decoded, output_type="np")
        pipeline.maybe_free_model_hooks()
    return images.astype(np.float32, copy=False)
