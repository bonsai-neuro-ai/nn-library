"""Tests for nn_lib.datasets.vanhateren (raw image loading). Uses fake raw files in a temp dir."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nn_lib.datasets.vanhateren import NATIVE_SHAPE, VanHateren


def write_fake_images(tmpdir: str, n_files: int, mode: str = "iml", seed: int = 0) -> np.ndarray:
    """Write n_files random big-endian uint16 raw images; return them as a (n, H, W) array."""
    image_dir = Path(tmpdir) / f"vanhateren_{mode}"
    image_dir.mkdir(exist_ok=True)
    raws = np.random.default_rng(seed).integers(0, 4096, size=(n_files, *NATIVE_SHAPE))
    raws = raws.astype(np.uint16)
    for i, raw in enumerate(raws):
        (image_dir / f"imk{i:05d}.{mode}").write_bytes(raw.astype(">u2").tobytes())
    return raws


class TestVanHateren(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_loads_native_images(self):
        for mode in ["iml", "imc"]:
            raws = write_fake_images(self.tmpdir, 2, mode=mode)
            ds = VanHateren(self.tmpdir, mode=mode)
            self.assertEqual(len(ds), 2)
            self.assertEqual(ds.px_per_degree, 60)
            for i in range(2):
                img = ds[i]
                self.assertEqual(img.shape, NATIVE_SHAPE)
                self.assertEqual(img.dtype, np.float32)
                np.testing.assert_allclose(img, raws[i] / 4095.0, rtol=1e-6)

    def test_missing_directory_raises(self):
        with self.assertRaises(ValueError):
            VanHateren(self.tmpdir, mode="iml")


if __name__ == "__main__":
    unittest.main()
