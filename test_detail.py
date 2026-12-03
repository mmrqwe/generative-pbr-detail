import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from alignment import align_views
from diffusion import correspondence_bias, pack_views, unpack_views, uv_noise
from geometry import Orbit, load_obj


class DetailTests(unittest.TestCase):
    def test_projection_excludes_hidden_surfaces(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "layers.obj"
            path.write_text(
                "v -1 -1 0.5\nv 1 -1 0.5\nv 1 1 0.5\nv -1 1 0.5\n"
                "v -1 -1 -0.5\nv 1 -1 -0.5\nv 1 1 -0.5\nv -1 1 -0.5\n"
                "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
                "f 1/1 2/2 3/3 4/4\nf -1/4 -2/3 -3/2 -4/1\n",
                encoding="utf-8",
            )
            orbit = Orbit(load_obj(path), 4)
            orbit.axes = np.stack((np.eye(3), np.eye(3), np.diag([-1, 1, -1]))).astype(np.float32)
            data = orbit.buffers(64)
            matches = orbit.correspondences(data, 8)
            np.testing.assert_allclose(matches[0, 4, 4, 1], [4, 4], atol=1e-6)
            np.testing.assert_array_equal(matches[0, :, :, 2], -1)
            np.testing.assert_array_equal(matches[0, :, :, 0], -1)
            uv, area = orbit.noise_samples(8)
            self.assertEqual(uv.shape, (3, 8, 8, 16, 2))
            self.assertTrue(np.all(area[0, 4, 4] > 0))
            self.assertLess(data["uv"][0, 16, 32, 1], data["uv"][0, 48, 32, 1])

    def test_noise_uses_shared_surface_and_independent_background(self):
        uv = np.full((4, 2, 2, 16, 2), 0.25, np.float32)
        areas = np.ones(uv.shape[:-1], np.float32) / 1024
        areas[:, 0, 0] = 0
        noise = uv_noise(uv, areas, 19)
        np.testing.assert_array_equal(noise[0, 1, 1], noise[3, 1, 1])
        self.assertFalse(np.array_equal(noise[0, 0, 0], noise[3, 0, 0]))
        np.testing.assert_array_equal(unpack_views(pack_views(noise), 4), noise)

    def test_attention_only_biases_correspondences(self):
        matches = np.full((4, 4, 4, 4, 2), -1, np.float32)
        matches[0, 1, 2, 1] = (2, 1)
        bias = correspondence_bias(matches, start=14, end=15, radius=0, bias=1.5)
        self.assertEqual(bias.shape, (1, 64))
        self.assertEqual(bias[0, 10], 1.5)
        self.assertEqual(np.count_nonzero(bias), 1)

    def test_fixture_recovers_and_exports_material(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "fixture"
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("detail.py")), "demo", "--fixture",
                 "--device", "cpu", "--renderer", "local", "--views", "4", "--size", "64", "--texture-size", "64",
                 "--fit-steps", "80", "--out", str(output)],
                check=True,
            )
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertLess(report["final_loss"], report["initial_loss"] * 0.65)
            for name in ("base_color", "normal", "roughness", "metallic"):
                with Image.open(output / f"{name}.png") as texture:
                    self.assertEqual(texture.size, (64, 64))
            container = (output / "enhanced.glb").read_bytes()
            self.assertEqual(struct.unpack_from("<4sII", container), (b"glTF", 2, len(container)))
            header_length = struct.unpack_from("<I", container, 12)[0]
            model = json.loads(container[20:20 + header_length])
            self.assertEqual(model["accessors"][0]["count"], 3 * report["triangles"])
            self.assertEqual(len(model["images"]), 3)

    def test_imagegen_is_the_default_handoff(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "request"
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("detail.py")), "demo",
                 "--device", "cpu", "--renderer", "local", "--views", "4", "--size", "64",
                 "--texture-size", "64", "--prompt", "Add small chips in the glaze", "--out", str(output)],
                check=True,
            )
            self.assertTrue((output / "normal_grid.png").is_file())
            self.assertIn("small chips", (output / "imagegen_prompt.txt").read_text(encoding="utf-8"))
            self.assertFalse((output / "target_grid.png").exists())

    def test_imagegen_alignment_retains_an_aligned_grid_and_rejects_large_drift(self):
        mask = np.zeros((1, 128, 128), bool)
        mask[0, 30:105, 38:87] = True
        grid = np.full((1, 128, 128, 3), 0.55, np.float32)
        grid[mask] = (0.15, 0.3, 0.31)
        aligned, report = align_views(grid, mask, apply=True)
        self.assertTrue(report["usable"])
        np.testing.assert_array_equal(aligned, grid)
        moved = np.roll(grid, 18, axis=2)
        retained, report = align_views(moved, mask, apply=True)
        self.assertFalse(report["usable"])
        np.testing.assert_array_equal(retained, moved)


if __name__ == "__main__":
    unittest.main()
