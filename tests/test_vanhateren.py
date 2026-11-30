"""Tests for nn_lib.datasets.vanhateren (Gaussian anti-aliasing + sub-pixel sampling).

All tests use synthetic native images (white noise, smooth ramps), so no dataset files are needed.
A few tests write fake raw files to a temporary directory to exercise the file-reading path.
"""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import correlate1d, gaussian_filter, map_coordinates

from nn_lib.datasets.vanhateren import (
    NATIVE_SHAPE,
    VanHateren,
    gaussian_filter_fft,
    gaussian_weights_batch,
    linear_weights_batch,
)


def make_dataset(tmpdir: str, n_files: int = 0, seed: int = 0, **kwargs) -> VanHateren:
    """Create a VanHateren dataset in tmpdir, optionally with fake raw .iml files."""
    image_dir = Path(tmpdir) / "vanhateren_iml"
    image_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n_files):
        raw = rng.integers(0, 4096, size=NATIVE_SHAPE, dtype=np.uint16)
        (image_dir / f"imk{i:05d}.iml").write_bytes(raw.byteswap().tobytes())
    return VanHateren(tmpdir, mode="iml", **kwargs)


def reference_blur(native: np.ndarray, sigma: float) -> np.ndarray:
    """Independent reference for the factor-2 integer-grid anti-aliasing blur.

    Output u is centered at native 2u + 0.5, so it uses the even-length kernel g[k] = G(k - 0.5),
    k = -(r-1)..r, applied with scipy's correlate1d (reflect mode) and then decimated.
    """
    r = int(np.ceil(4 * sigma))
    k = np.arange(-(r - 1), r + 1)
    g = np.exp(-((k - 0.5) ** 2) / (2 * sigma**2))
    g /= g.sum()
    # correlate1d centers a length-2r kernel at index r; origin=-1 shifts it so that tap index j
    # multiplies in[i + j - (r - 1)], i.e. tap k = j - (r - 1) multiplies in[i + k].
    out = native.astype(np.float64)
    for axis in (0, 1):
        out = correlate1d(out, g, axis=axis, mode="reflect", origin=-1)
    return out[::2, ::2]


def reference_gaussian_weights(u0s, n_out, sigma, factor=2):
    """Dense float64 reference for gaussian_weights_batch (its original implementation)."""
    u0s = np.atleast_1d(np.asarray(u0s, dtype=np.float64))
    r = int(np.ceil(4 * sigma))
    half = (factor - 1) / 2
    start = int(np.floor(factor * u0s.min() + half)) - r
    stop = int(np.ceil(factor * (u0s.max() + n_out - 1) + half)) + r + 1
    centers = factor * (u0s[:, None] + np.arange(n_out)[None, :]) + half
    d = (start + np.arange(stop - start))[None, None, :] - centers[..., None]
    W = np.exp(-(d**2) / (2 * sigma**2))
    W[np.abs(d) > r] = 0.0
    W /= W.sum(axis=-1, keepdims=True)
    return start, W


def reference_lcn(img: np.ndarray, window: float, eps: float, clip) -> np.ndarray:
    """The original VanHateren LCN + clip code, verbatim."""
    local_mean = gaussian_filter(img, sigma=window / 2, mode="reflect")
    local_sqr_mean = gaussian_filter(img**2, sigma=window / 2, mode="reflect")
    local_var = np.clip(local_sqr_mean - local_mean**2, eps, None)
    img = (img - local_mean) / np.sqrt(local_var)
    if clip[0] is not None or clip[1] is not None:
        img = np.clip(img, *clip)
    return img


class TestVanHaterenResampling(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmp.name
        self.rng = np.random.default_rng(1234)
        # A smaller-than-real image keeps the tests fast; sizes deliberately non-square.
        self.noise = self.rng.standard_normal((96, 130)).astype(np.float32)

    def tearDown(self):
        self._tmp.cleanup()

    # ---------------------------------------------------------------- weight helpers

    def test_weight_rows_are_normalized(self):
        for sigma in [0.85, 1.0, 1.7]:
            u0s = self.rng.uniform(5, 20, size=7)
            _, W = gaussian_weights_batch(u0s, 11, sigma)
            np.testing.assert_allclose(W.sum(-1), 1.0, atol=1e-6)
            _, L = linear_weights_batch(u0s, 11, 40)
            np.testing.assert_allclose(L.sum(-1), 1.0, atol=1e-6)

    def test_gaussian_weights_match_dense_reference(self):
        for sigma in [0.6, 1.0, 1.27, 2.3]:
            for factor in [1, 2, 3]:
                u0s = np.concatenate([self.rng.uniform(3, 9, size=10), [4.0, 4.25, 4.5]])
                start, W = gaussian_weights_batch(u0s, 7, sigma, factor)
                ref_start, ref_W = reference_gaussian_weights(u0s, 7, sigma, factor)
                self.assertEqual(start, ref_start)
                self.assertEqual(W.dtype, np.float32)
                np.testing.assert_allclose(W, ref_W, atol=1e-6)

    def test_gaussian_filter_fft_matches_scipy(self):
        # includes a kernel radius larger than the image, and a leading batch axis
        for shape, sigma in [((40, 57), 0.7), ((96, 130), 4.0), ((20, 30), 8.0), ((3, 32, 24), 2.5)]:
            x = self.rng.random(shape).astype(np.float32)
            sig = (0,) * (x.ndim - 2) + (sigma, sigma)
            ref = gaussian_filter(x.astype(np.float64), sig, mode="reflect")
            out = gaussian_filter_fft(x, sigma)
            self.assertEqual(out.dtype, np.float32)
            np.testing.assert_allclose(out, ref, atol=1e-6)

    def test_prepared_arrays_are_float32(self):
        ds = make_dataset(self.tmpdir, local_contrast_window=4)
        p = ds.prepare_native(self.noise.astype(np.float64))
        for a in (p.native_padded, p.blurred, p.local_mean, p.local_std, p.image()):
            self.assertEqual(a.dtype, np.float32)
        self.assertEqual(p.sample_frames([1.3, 1.5], [2.0, 2.1], 5, 6).dtype, np.float32)

    def test_linear_weights_match_map_coordinates(self):
        field = self.rng.standard_normal((30, 40)).astype(np.float32)
        y0, x0 = 3.37, 10.81
        ly, Ly = linear_weights_batch([y0], 9, 30)
        lx, Lx = linear_weights_batch([x0], 13, 40)
        ours = Ly[0] @ field[ly : ly + Ly.shape[2], lx : lx + Lx.shape[2]] @ Lx[0].T
        yy, xx = np.meshgrid(y0 + np.arange(9), x0 + np.arange(13), indexing="ij")
        ref = map_coordinates(field.astype(np.float64), [yy, xx], order=1)
        np.testing.assert_allclose(ours, ref, atol=1e-5)

    # ---------------------------------------------------------------- spec test 1

    def test_integer_grid_consistency(self):
        """prepare(i).sample(0, 0, H, W) == __getitem__(i), with and without LCN."""
        for window, clip in [(None, (None, None)), (8, (-3, 3)), (3.5, (None, None))]:
            ds = make_dataset(self.tmpdir, n_files=1, local_contrast_window=window, clip=clip)
            img = ds[0]
            prepared = ds.prepare(0)
            self.assertEqual(img.shape, prepared.shape)
            self.assertEqual(img.dtype, np.float32)
            np.testing.assert_allclose(prepared.sample(0, 0, *img.shape), img, atol=2e-4)

    def test_integer_grid_consistency_synthetic(self):
        for window in [None, 6]:
            for crop in [0, 3]:
                ds = make_dataset(self.tmpdir, local_contrast_window=window, crop_border=crop)
                p = ds.prepare_native(self.noise)
                np.testing.assert_allclose(p.sample(0, 0, *p.shape), p.image(), atol=2e-4)

    # ---------------------------------------------------------------- spec test 2

    def test_matches_scipy_gaussian_filter(self):
        """At offset 1/4 output px, sample centers are odd native integers: compare to scipy."""
        for sigma in [1.0, 1.5]:
            ds = make_dataset(self.tmpdir, crop_border=0, antialias_sigma=sigma)
            p = ds.prepare_native(self.noise)
            H, W = p.shape
            ref = gaussian_filter(self.noise.astype(np.float64), sigma, truncate=4)[1::2, 1::2]
            m = 4  # stay away from borders, where padding conventions differ
            ours = p.sample(m + 0.25, m + 0.25, H - 2 * m - 1, W - 2 * m - 1)
            np.testing.assert_allclose(ours, ref[m : H - m - 1, m : W - m - 1], atol=1e-5)

    def test_integer_grid_matches_reference_blur(self):
        ds = make_dataset(self.tmpdir, crop_border=0)
        p = ds.prepare_native(self.noise)
        np.testing.assert_allclose(p.image(), reference_blur(self.noise, 1.0), atol=1e-5)

    # ---------------------------------------------------------------- spec test 3

    def test_shift_by_one_output_pixel(self):
        ds = make_dataset(self.tmpdir, local_contrast_window=4)
        p = ds.prepare_native(self.noise)
        for _ in range(5):
            x0, y0 = self.rng.uniform(0, 20, size=2)
            a = p.sample(x0, y0, 15, 17)
            b = p.sample(x0 + 1, y0, 15, 17)
            c = p.sample(x0, y0 + 1, 15, 17)
            np.testing.assert_allclose(a[:, 1:], b[:, :-1], atol=1e-5)
            np.testing.assert_allclose(a[1:, :], c[:-1, :], atol=1e-5)

    def test_half_output_pixel_equals_one_native_pixel(self):
        """sample(x0 + 0.5) on raw == sample(x0) on raw shifted left by one native column."""
        ds = make_dataset(self.tmpdir, crop_border=0)
        shifted_x = np.concatenate([self.noise[:, 1:], self.noise[:, -1:]], axis=1)
        shifted_y = np.concatenate([self.noise[1:, :], self.noise[-1:, :]], axis=0)
        p, px, py = (ds.prepare_native(a) for a in (self.noise, shifted_x, shifted_y))
        for _ in range(5):
            x0, y0 = self.rng.uniform(4, 20, size=2)
            np.testing.assert_allclose(
                p.sample(x0 + 0.5, y0, 12, 14), px.sample(x0, y0, 12, 14), atol=1e-5
            )
            np.testing.assert_allclose(
                p.sample(x0, y0 + 0.5, 12, 14), py.sample(x0, y0, 12, 14), atol=1e-5
            )

    # ---------------------------------------------------------------- spec test 4

    def test_offset_independent_gain(self):
        """Analytic power gain |sum_k w_k exp(-i w k)|^2 of each weight row is offset-independent.

        Frequencies span the output passband: output-Nyquist (0.5 cyc/output px) is
        0.25 cyc/native px. Relative variation is measured against the gain at that frequency
        averaged over offsets.

        With r = ceil(4σ) truncation and σ = 1, the measured worst case is ~6.4e-4 (power) at
        output Nyquist, dominated by truncating the kernel tails rather than by aliasing (with a
        6σ truncation it drops to ~1e-4). Compare ~1.0 for bilinear interpolation below.
        """
        sigma = 1.0
        offsets = np.linspace(0, 1, 41)
        omegas = 2 * np.pi * np.linspace(0, 0.25, 64)  # radians per native px
        _, W = gaussian_weights_batch(offsets, 1, sigma)  # (T, 1, K), one row per offset
        k = np.arange(W.shape[2])
        response = W[:, 0, :].astype(np.float64) @ np.exp(-1j * np.outer(k, omegas))  # (T, F)
        power = np.abs(response) ** 2
        mean_power = power.mean(axis=0)
        rel = np.abs(power - mean_power) / mean_power
        self.assertLess(rel.max(), 1e-3)

        # Contrast: bilinear interpolation (2-tap [1-f, f]) is grossly offset-dependent.
        f = offsets[:, None]
        bilinear = np.abs((1 - f) + f * np.exp(-1j * 2 * omegas[None, :])) ** 2
        self.assertGreater(bilinear.max(0)[-1] - bilinear.min(0)[-1], 0.9)

    # ---------------------------------------------------------------- spec test 5

    def test_affine_image_reproduced_exactly(self):
        """A linear ramp is reproduced at any sub-pixel offset (Gaussian is symmetric)."""
        a, b, c = 0.013, -0.007, 0.4
        yy, xx = np.meshgrid(np.arange(96), np.arange(130), indexing="ij")
        ramp = (a * yy + b * xx + c).astype(np.float32)
        ds = make_dataset(self.tmpdir)  # default crop removes reflect-padding influence
        p = ds.prepare_native(ramp)
        H, W = p.shape
        crop = ds.crop_border
        for _ in range(10):
            x0 = self.rng.uniform(0, W - 20)
            y0 = self.rng.uniform(0, H - 15)
            out = p.sample(x0, y0, 15, 20)
            ny = 2 * (y0 + crop + np.arange(15)) + 0.5
            nx = 2 * (x0 + crop + np.arange(20)) + 0.5
            expected = a * ny[:, None] + b * nx[None, :] + c
            np.testing.assert_allclose(out, expected, atol=1e-5)

    # ---------------------------------------------------------------- spec test 6

    def test_lcn_at_offset_zero_matches_reference(self):
        """Integer-grid output == blur -> original LCN code -> clip -> crop on the full image."""
        native = self.noise * 0.1 + 0.5
        for window, clip in [(8, (-3, 3)), (4, (None, None)), (2, (-1, None))]:
            ds = make_dataset(self.tmpdir, local_contrast_window=window, clip=clip)
            p = ds.prepare_native(native)
            ref = reference_lcn(reference_blur(native, 1.0), window, ds.zscore_epsilon, clip)
            c = ds.crop_border
            self.assertEqual(c, int(np.ceil(2 * window)))
            np.testing.assert_allclose(p.image(), ref[c:-c, c:-c], atol=1e-4)
            np.testing.assert_allclose(p.sample(0, 0, *p.shape), ref[c:-c, c:-c], atol=2e-4)

    def test_lcn_subpixel_uses_interpolated_fields(self):
        native = self.noise * 0.1 + 0.5
        ds = make_dataset(self.tmpdir, local_contrast_window=4, crop_border=0)
        p = ds.prepare_native(native)
        no_lcn = make_dataset(self.tmpdir, crop_border=0).prepare_native(native)
        x0, y0 = 7.3, 5.6
        yy, xx = np.meshgrid(y0 + np.arange(10), x0 + np.arange(12), indexing="ij")
        m = map_coordinates(p.local_mean.astype(np.float64), [yy, xx], order=1)
        s = map_coordinates(p.local_std.astype(np.float64), [yy, xx], order=1)
        expected = (no_lcn.sample(x0, y0, 10, 12) - m) / s
        np.testing.assert_allclose(p.sample(x0, y0, 10, 12), expected, atol=1e-4)

    # ---------------------------------------------------------------- spec test 7

    def test_crop_honours_crop_border(self):
        for window in [None, 8]:
            full = make_dataset(self.tmpdir, local_contrast_window=window, crop_border=0)
            full_img = full.prepare_native(self.noise).image()
            for crop in [1, 5, 12]:
                ds = make_dataset(self.tmpdir, local_contrast_window=window, crop_border=crop)
                img = ds.prepare_native(self.noise).image()
                self.assertEqual(img.shape, (48 - 2 * crop, 65 - 2 * crop))
                np.testing.assert_array_equal(img, full_img[crop:-crop, crop:-crop])

    def test_getitem_shapes_and_default_crop(self):
        ds = make_dataset(self.tmpdir, n_files=2, local_contrast_window=8)
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.crop_border, 16)
        self.assertEqual(ds[1].shape, (512 - 32, 768 - 32))
        ds = make_dataset(self.tmpdir, crop_border=12)  # window=None with crop>0 works
        self.assertEqual(ds[0].shape, (512 - 24, 768 - 24))
        ds = make_dataset(self.tmpdir)
        self.assertEqual(ds.crop_border, 2)
        self.assertEqual(ds[0].shape, (508, 764))
        self.assertFalse(np.any(np.isnan(ds[0])))

    def test_crop_too_large_raises(self):
        ds = make_dataset(self.tmpdir, crop_border=40)
        with self.assertRaises(ValueError):
            ds.prepare_native(self.noise)

    # ---------------------------------------------------------------- spec test 8

    def test_out_of_bounds_raises(self):
        ds = make_dataset(self.tmpdir, local_contrast_window=4, crop_border=5)
        p = ds.prepare_native(self.noise)
        H, W = p.shape
        # Into the cropped border is allowed...
        p.sample(-5, -5, 10, 10)
        p.sample(W + 5 - 10, H + 5 - 10, 10, 10)
        # ...but not past the uncropped grid.
        for x0, y0 in [(-5.01, 0), (0, -5.01), (W + 5 - 10 + 0.01, 0), (0, H + 5 - 10 + 0.01)]:
            with self.assertRaises(ValueError):
                p.sample(x0, y0, 10, 10)
        with self.assertRaises(ValueError):
            p.sample_frames([0, 1, -6], [0, 0, 0], 4, 4)
        with self.assertRaises(ValueError):
            p.sample(np.nan, 0, 4, 4)

    # ---------------------------------------------------------------- misc

    def test_batched_equals_per_frame(self):
        ds = make_dataset(self.tmpdir, local_contrast_window=6, clip=(-2, 2))
        p = ds.prepare_native(self.noise)
        T = 9
        xs = 10 + np.cumsum(self.rng.normal(0, 0.3, T))
        ys = 8 + np.cumsum(self.rng.normal(0, 0.3, T))
        frames = p.sample_frames(xs, ys, 7, 11)
        self.assertEqual(frames.shape, (T, 7, 11))
        self.assertEqual(frames.dtype, np.float32)
        for t in range(T):
            np.testing.assert_allclose(frames[t], p.sample(xs[t], ys[t], 7, 11), atol=1e-5)

    def test_other_downsample_factor(self):
        ds = make_dataset(self.tmpdir, downsample=3, crop_border=2, local_contrast_window=3)
        p = ds.prepare_native(self.noise)
        self.assertEqual(p.full_shape, (32, 43))
        np.testing.assert_allclose(p.sample(0, 0, *p.shape), p.image(), atol=2e-4)
        a, b = p.sample(3.2, 4.1, 6, 7), p.sample(4.2, 4.1, 6, 7)
        np.testing.assert_allclose(a[:, 1:], b[:, :-1], atol=1e-5)

    def test_small_sigma_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            make_dataset(self.tmpdir, antialias_sigma=0.6)
        self.assertTrue(any("antialias_sigma" in str(w.message) for w in caught))
        with self.assertRaises(ValueError):
            make_dataset(self.tmpdir, antialias_sigma=0.0)


if __name__ == "__main__":
    unittest.main()
