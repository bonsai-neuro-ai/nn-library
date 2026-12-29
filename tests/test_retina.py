"""Tests for nn_lib.models.retina (Gaussian anti-aliasing + sub-pixel sampling + LCN).

All tests use synthetic native images (white noise, smooth ramps), so no dataset files are needed.
"""

import json
import unittest
import warnings

import numpy as np
from scipy.ndimage import correlate1d, gaussian_filter, map_coordinates

from nn_lib.models.retina import (
    Retina,
    gaussian_filter_fft,
    gaussian_weights_batch,
    linear_weights_batch,
)

# Shape of a raw Van Hateren image (kept local so these tests don't depend on the dataset module).
VH_SHAPE = (1024, 1536)

# Unless a test is about other resolutions, images are 60 px/deg (as Van Hateren) and the output is
# 30 px/deg, i.e. a factor of 2.
IN, OUT = 60, 30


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
    """The original (pre-anti-aliasing) VanHateren LCN + clip code, verbatim."""
    local_mean = gaussian_filter(img, sigma=window / 2, mode="reflect")
    local_sqr_mean = gaussian_filter(img**2, sigma=window / 2, mode="reflect")
    local_var = np.clip(local_sqr_mean - local_mean**2, eps, None)
    img = (img - local_mean) / np.sqrt(local_var)
    if clip[0] is not None or clip[1] is not None:
        img = np.clip(img, *clip)
    return img


class TestRetina(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1234)
        # A smaller-than-real image keeps the tests fast; sizes deliberately non-square.
        self.noise = self.rng.standard_normal((96, 130)).astype(np.float32)

    # ---------------------------------------------------------------- weight helpers

    def test_weight_rows_are_normalized(self):
        for sigma in [0.85, 1.0, 1.7]:
            u0s = self.rng.uniform(5, 20, size=7)
            _, W = gaussian_weights_batch(u0s, 11, sigma, 2)
            np.testing.assert_allclose(W.sum(-1), 1.0, atol=1e-6)
            _, L = linear_weights_batch(u0s, 11, 40)
            np.testing.assert_allclose(L.sum(-1), 1.0, atol=1e-6)

    def test_gaussian_weights_match_dense_reference(self):
        for sigma in [0.6, 1.0, 1.27, 2.3]:
            for factor in [1, 2, 3, 1.246, 56 / 30, 8 / 3]:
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
        retina = Retina(OUT, local_contrast_window=4)
        p = retina.prepare(self.noise.astype(np.float64), IN)
        for a in (p.padded, p.blurred, p.local_mean, p.local_std, p.image()):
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
        """prepare(x).sample(0, 0, H, W) == retina(x) on a full-size image, with and without LCN."""
        native = self.rng.random(VH_SHAPE).astype(np.float32)
        for window, clip in [(None, (None, None)), (8, (-3, 3)), (3.5, (None, None))]:
            retina = Retina(OUT, local_contrast_window=window, clip=clip)
            img = retina(native, IN)
            prepared = retina.prepare(native, IN)
            self.assertEqual(img.shape, prepared.shape)
            self.assertEqual(img.dtype, np.float32)
            np.testing.assert_allclose(prepared.sample(0, 0, *img.shape), img, atol=2e-4)

    def test_integer_grid_consistency_synthetic(self):
        for window in [None, 6]:
            for crop in [0, 3]:
                retina = Retina(OUT, local_contrast_window=window, crop_border=crop)
                p = retina.prepare(self.noise, IN)
                np.testing.assert_allclose(p.sample(0, 0, *p.shape), p.image(), atol=2e-4)

    # ---------------------------------------------------------------- spec test 2

    def test_matches_scipy_gaussian_filter(self):
        """At offset 1/4 output px, sample centers are odd native integers: compare to scipy."""
        for sigma in [1.0, 1.5]:
            retina = Retina(OUT, crop_border=0, antialias_sigma=sigma / 2)
            p = retina.prepare(self.noise, IN)
            H, W = p.shape
            ref = gaussian_filter(self.noise.astype(np.float64), sigma, truncate=4)[1::2, 1::2]
            m = 4  # stay away from borders, where padding conventions differ
            ours = p.sample(m + 0.25, m + 0.25, H - 2 * m - 1, W - 2 * m - 1)
            np.testing.assert_allclose(ours, ref[m : H - m - 1, m : W - m - 1], atol=1e-5)

    def test_integer_grid_matches_reference_blur(self):
        retina = Retina(OUT, crop_border=0)
        p = retina.prepare(self.noise, IN)
        np.testing.assert_allclose(p.image(), reference_blur(self.noise, 1.0), atol=1e-5)

    # ---------------------------------------------------------------- spec test 3

    def test_shift_by_one_output_pixel(self):
        retina = Retina(OUT, local_contrast_window=4)
        p = retina.prepare(self.noise, IN)
        for _ in range(5):
            x0, y0 = self.rng.uniform(0, 20, size=2)
            a = p.sample(x0, y0, 15, 17)
            b = p.sample(x0 + 1, y0, 15, 17)
            c = p.sample(x0, y0 + 1, 15, 17)
            np.testing.assert_allclose(a[:, 1:], b[:, :-1], atol=1e-5)
            np.testing.assert_allclose(a[1:, :], c[:-1, :], atol=1e-5)

    def test_half_output_pixel_equals_one_native_pixel(self):
        """sample(x0 + 0.5) on raw == sample(x0) on raw shifted left by one native column."""
        retina = Retina(OUT, crop_border=0)
        shifted_x = np.concatenate([self.noise[:, 1:], self.noise[:, -1:]], axis=1)
        shifted_y = np.concatenate([self.noise[1:, :], self.noise[-1:, :]], axis=0)
        p, px, py = (retina.prepare(a, IN) for a in (self.noise, shifted_x, shifted_y))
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
        _, W = gaussian_weights_batch(offsets, 1, sigma, 2)  # (T, 1, K), one row per offset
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
        retina = Retina(OUT)  # default crop removes reflect-padding influence
        p = retina.prepare(ramp, IN)
        H, W = p.shape
        crop = retina.crop_border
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
            retina = Retina(OUT, local_contrast_window=window, clip=clip)
            p = retina.prepare(native, IN)
            ref = reference_lcn(reference_blur(native, 1.0), window, retina.zscore_epsilon, clip)
            c = retina.crop_border
            self.assertEqual(c, int(np.ceil(2 * window)))
            np.testing.assert_allclose(p.image(), ref[c:-c, c:-c], atol=1e-4)
            np.testing.assert_allclose(p.sample(0, 0, *p.shape), ref[c:-c, c:-c], atol=2e-4)

    def test_lcn_subpixel_uses_interpolated_fields(self):
        native = self.noise * 0.1 + 0.5
        retina = Retina(OUT, local_contrast_window=4, crop_border=0)
        p = retina.prepare(native, IN)
        no_lcn = Retina(OUT, crop_border=0).prepare(native, IN)
        x0, y0 = 7.3, 5.6
        yy, xx = np.meshgrid(y0 + np.arange(10), x0 + np.arange(12), indexing="ij")
        m = map_coordinates(p.local_mean.astype(np.float64), [yy, xx], order=1)
        s = map_coordinates(p.local_std.astype(np.float64), [yy, xx], order=1)
        expected = (no_lcn.sample(x0, y0, 10, 12) - m) / s
        np.testing.assert_allclose(p.sample(x0, y0, 10, 12), expected, atol=1e-4)

    # ---------------------------------------------------------------- spec test 7

    def test_crop_honours_crop_border(self):
        for window in [None, 8]:
            full = Retina(OUT, local_contrast_window=window, crop_border=0)
            full_img = full.prepare(self.noise, IN).image()
            for crop in [1, 5, 12]:
                retina = Retina(OUT, local_contrast_window=window, crop_border=crop)
                img = retina.prepare(self.noise, IN).image()
                self.assertEqual(img.shape, (48 - 2 * crop, 65 - 2 * crop))
                np.testing.assert_array_equal(img, full_img[crop:-crop, crop:-crop])

    def test_output_shapes_and_default_crop(self):
        native = self.rng.random(VH_SHAPE).astype(np.float32)
        retina = Retina(OUT, local_contrast_window=8)
        self.assertEqual(retina.crop_border, 16)
        self.assertEqual(retina(native, IN).shape, (512 - 32, 768 - 32))
        retina = Retina(OUT, crop_border=12)  # window=None with crop>0 works
        self.assertEqual(retina(native, IN).shape, (512 - 24, 768 - 24))
        retina = Retina(OUT)
        self.assertEqual(retina.crop_border, 2)
        self.assertEqual(retina(native, IN).shape, (508, 764))
        self.assertFalse(np.any(np.isnan(retina(native, IN))))

    def test_crop_too_large_raises(self):
        retina = Retina(OUT, crop_border=40)
        with self.assertRaises(ValueError):
            retina.prepare(self.noise, IN)

    # ---------------------------------------------------------------- spec test 8

    def test_out_of_bounds_raises(self):
        retina = Retina(OUT, local_contrast_window=4, crop_border=5)
        p = retina.prepare(self.noise, IN)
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
        retina = Retina(OUT, local_contrast_window=6, clip=(-2, 2))
        p = retina.prepare(self.noise, IN)
        T = 9
        xs = 10 + np.cumsum(self.rng.normal(0, 0.3, T))
        ys = 8 + np.cumsum(self.rng.normal(0, 0.3, T))
        frames = p.sample_frames(xs, ys, 7, 11)
        self.assertEqual(frames.shape, (T, 7, 11))
        self.assertEqual(frames.dtype, np.float32)
        for t in range(T):
            np.testing.assert_allclose(frames[t], p.sample(xs[t], ys[t], 7, 11), atol=1e-5)

    def test_other_factors(self):
        for factor in [1, 3, 1.246, 56 / 30, 8 / 3]:
            for window in [None, 3]:
                retina = Retina(
                    OUT, antialias_sigma=1.0, crop_border=2, local_contrast_window=window
                )
                p = retina.prepare(self.noise, factor * OUT)
                self.assertEqual(p.full_shape, (int(96 / factor), int(130 / factor)))
                np.testing.assert_allclose(p.sample(0, 0, *p.shape), p.image(), atol=2e-4)
                a, b = p.sample(3.2, 4.1, 6, 7), p.sample(4.2, 4.1, 6, 7)
                np.testing.assert_allclose(a[:, 1:], b[:, :-1], atol=1e-5)

    def test_near_integer_factor_uses_fast_path(self):
        p = Retina(px_per_degree=0.1).prepare(self.noise, 0.1 + 0.2)  # 0.3000...04 / 0.1
        self.assertIsInstance(p.factor, int)
        self.assertEqual(p.factor, 3)

    def test_output_size_ignores_float_error(self):
        """66 px at 33 px/deg is 60 px at 30 px/deg, but 66 / (33 / 30) is 59.99..."""
        p = Retina(OUT, antialias_sigma=1.0, crop_border=0).prepare(np.ones((66, 33)), 33)
        self.assertEqual(p.shape, (60, 30))

    def test_fast_and_general_paths_agree(self):
        """A factor just outside the integer tolerance takes the general path.

        The tolerance allows for taps right at the truncation radius (relative weight exp(-8)),
        which may be in one kernel and not in the other.
        """
        for factor in [1, 2, 3]:
            for window in [None, 4]:
                retina = Retina(OUT, antialias_sigma=1.0, local_contrast_window=window)
                fast = retina.prepare(self.noise, factor * OUT)
                general = retina.prepare(self.noise, factor * (1 + 1e-8) * OUT)
                self.assertIsInstance(fast.factor, int)
                self.assertNotIsInstance(general.factor, int)
                # the general grid may be one row/column smaller, so stay away from that edge
                h, w = fast.shape[0] - 5, fast.shape[1] - 5
                np.testing.assert_allclose(general.image()[:h, :w], fast.image()[:h, :w], atol=1e-3)
                np.testing.assert_allclose(
                    general.sample(1.3, 2.6, 9, 11), fast.sample(1.3, 2.6, 9, 11), atol=1e-3
                )

    def test_matches_v0_7_4(self):
        """Factor 2 gives the same output as v0.7.4's Retina(downsample=2, antialias_sigma=1.0)."""
        yy, xx = np.meshgrid(np.arange(24), np.arange(30), indexing="ij")
        image = np.sin(0.3 * xx + 0.1 * yy**1.5) + 0.01 * xx
        retina = Retina(
            OUT, antialias_sigma=0.5, local_contrast_window=2, crop_border=4, clip=(-1.5, 1.5)
        )
        p = retina.prepare(image, IN)
        expected_image = [
            [-0.785222, -0.402852, -0.022515, 0.365498],
            [-0.207413, 0.206266, 0.631405, 0.920985],
            [0.536659, 0.902709, 0.874323, 0.477305],
            [0.943916, 0.582501, 0.09651, -0.392862],
        ]
        expected_sample = [
            [-0.458805, -0.827252, -0.694729, -0.362243],
            [-0.885088, -0.731785, -0.344752, 0.036609],
            [-0.687975, -0.255204, 0.179352, 0.616239],
        ]
        np.testing.assert_allclose(p.image()[:, :4], expected_image, atol=1e-5)
        np.testing.assert_allclose(p.sample(1.3, -2.6, 3, 4), expected_sample, atol=1e-5)

    # ---------------------------------------------------------------- matching visual scale

    @staticmethod
    def grating(px_per_degree, cyc_per_deg, degrees=8):
        """Oblique cosine grating, `degrees` wide, defined in degrees from the top-left edge."""
        deg = (np.arange(round(degrees * px_per_degree)) + 0.5) / px_per_degree
        phase = 2 * np.pi * cyc_per_deg * (0.8 * deg[None, :] + 0.6 * deg[:, None])
        return 0.5 + 0.5 * np.cos(phase + 0.3)

    def test_scale_invariance(self):
        """The same grating at 60, 56 and 80 px/deg gives the same output, with and without LCN."""
        for window in [None, 8]:
            retina = Retina(OUT, local_contrast_window=window)
            for cyc_per_deg in [2, 5.6, 11.2]:
                ref = retina.prepare(self.grating(60, cyc_per_deg), 60)
                for ppd in [56, 80]:
                    p = retina.prepare(self.grating(ppd, cyc_per_deg), ppd)
                    self.assertEqual(p.shape, ref.shape)
                    np.testing.assert_allclose(p.image(), ref.image(), atol=5e-4)
                    np.testing.assert_allclose(
                        p.sample(20.3, 31.7, 16, 16), ref.sample(20.3, 31.7, 16, 16), atol=5e-4
                    )

    def test_to_output(self):
        """A dot at a known input position lands at to_output(position)."""
        shape, (row, col) = (101, 134), (43, 70)  # not multiples of the non-integer factors
        image = np.zeros(shape)
        image[row, col] = 1.0
        for ppd in [30, 56, 60, 80]:
            for crop in [0, 5]:
                p = Retina(OUT, antialias_sigma=1.0, crop_border=crop).prepare(image, ppd)
                out = p.image().astype(np.float64)
                centroid = [
                    (out.sum(1) * np.arange(out.shape[0])).sum() / out.sum(),
                    (out.sum(0) * np.arange(out.shape[1])).sum() / out.sum(),
                ]
                np.testing.assert_allclose(p.to_output([row, col]), centroid, atol=1e-2)
                # a tile centered on the dot is symmetric and peaks at its center
                x, y = p.to_output(col), p.to_output(row)
                tile = p.sample(x - 2, y - 2, 5, 5)
                np.testing.assert_allclose(tile, tile[::-1, ::-1], atol=1e-6)
                self.assertEqual(tile.argmax(), 12)

    def test_upsampling_raises(self):
        with self.assertRaises(ValueError):
            Retina(OUT).prepare(self.noise, 29)

    def test_small_sigma_warns(self):
        """The warning is about sigma in input px, so it depends on the image."""
        retina = Retina(OUT, antialias_sigma=0.5)
        with self.assertWarnsRegex(UserWarning, "antialias_sigma"):
            retina.prepare(self.noise, 37.4)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            retina.prepare(self.noise, 56)
            retina.prepare(self.noise, IN)

    def test_invalid_settings_raise(self):
        with self.assertRaises(ValueError):
            Retina(OUT, antialias_sigma=0.0)
        with self.assertRaises(ValueError):
            Retina(px_per_degree=0)

    def test_dict_round_trip(self):
        for kwargs in [
            {},
            dict(local_contrast_window=6, zscore_epsilon=1e-4, clip=(-2, None), crop_border=3),
            dict(antialias_sigma=0.7, clip=(0.0, 1.0)),
        ]:
            retina = Retina(OUT, **kwargs)
            d = retina.to_dict()
            for restored in [Retina.from_dict(d), Retina.from_dict(json.loads(json.dumps(d)))]:
                self.assertEqual(restored.to_dict(), d)
                self.assertEqual(restored.crop_border, retina.crop_border)
                self.assertIsInstance(restored.clip, tuple)
                np.testing.assert_array_equal(restored(self.noise, IN), retina(self.noise, IN))


if __name__ == "__main__":
    unittest.main()
