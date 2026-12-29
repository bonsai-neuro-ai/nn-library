"""Retina/LGN-style image preprocessing: Gaussian anti-aliasing, support for
sub-pixel sampling, and local contrast normalization (LCN), applied to any image.

`Retina` is the interface between images, which have some resolution in pixels per
degree of visual angle, and models, which operate on pixels. It is defined by its
*output* resolution, and is told the resolution of each image it is given,
so one output px covers the same visual angle whatever the source of the image.
Everything downstream of the `Retina` can work in output px.

`Retina.prepare(image, px_per_degree)` returns a `PreparedImage` that can be sampled
on the integer output grid (`image()`) or at sub-pixel positions, e.g. along an
eye-movement trajectory (`sample` / `sample_frames`). Gaze positions are inputs,
not settings, so the same retina can view any image along any trajectory.

Pipeline (per image), where factor = input px per degree / output px per degree:

    float image at its own resolution (60 px/deg for Van Hateren)
    → Gaussian anti-aliasing blur (σ in output px) + ×factor downsampling  # "output" grid
    → optional local contrast normalization (LCN) with smooth local mean/std fields
    → optional clipping
    → crop `crop_border` output px from each side

The factor may be any real number >= 1.

Some care was taken here to ensure that image statistics are not subpixel
position-dependent. Specifically, the anti-aliasing Gaussian blur doubles as the
interpolator: an output sample at any fractional position is the Gaussian-weighted
sum of input pixels around that position's center. This means there is no separate
interpolation step, and the effective blur size does not depend on the sub-pixel
offset (unlike bilinear interpolation, which low-passes by an offset-dependent amount)

Coordinate conventions:
* Input pixel n has its center at input coordinate n.
* Uncropped output pixel u has its center at input coordinate `factor * u + (factor - 1) / 2`,
  which aligns the top-left *edges* of the two grids (for factor 2: output u sits between
  input 2u and 2u+1, as with a 2×2 box average).
* If the image size is not a multiple of the factor, the output grid stops short of the
  bottom/right edge, so the center of the output grid is not the center of the image. Use
  `PreparedImage.to_output` to convert positions, such as gaze, from input px.
* All *public* sampling coordinates are in the **cropped output frame**: index i of the array
  returned by `PreparedImage.image()` is uncropped output pixel u = i + crop_border. Fractional
  values are allowed; shifting a tile by δ output px moves every sample center by factor·δ
  input px.
"""

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np
import scipy.fft as scipy_fft

# Below this σ (in input px), the truncated + renormalized Gaussian no longer has an
# offset-independent frequency response to within ~1e-3, so sub-pixel sampling is not "exact".
MIN_RECOMMENDED_SIGMA = 0.85


def gaussian_radius(sigma: float) -> int:
    """Truncation radius (in input px) of the anti-aliasing Gaussian: ceil(4σ)."""
    return int(math.ceil(4 * sigma))


def gaussian_weights_batch(
    u0s: Sequence[float] | np.ndarray, n_out: int, sigma: float, factor: float
) -> tuple[int, np.ndarray]:
    """1-D anti-aliasing + resampling weights for a batch of tiles.

    For each tile t, output samples are at (uncropped) output coordinates u0s[t] +
    0..n_out-1. Sample j of tile t takes a Gaussian-weighted average of input pixels
    around its center factor * (u0s[t] + j) + (factor - 1) / 2. The Gaussian is
    truncated at radius ceil(4σ) and each row of weights is normalized to sum to 1.

    All tiles share one window of input pixels, so the weights for the whole batch
    can be applied to a single input slice with a batched matmul.

    Args:
        u0s: (T,) output coordinates (floats) of the first sample of each tile.
        n_out: number of output samples per tile.
        sigma: Gaussian standard deviation in input pixels.
        factor: input pixels per output pixel; any real number >= 1.

    Returns:
        start: input index of the first pixel in the shared window (may be negative or
            run past the image; callers must check bounds).
        W: float32 array of shape (T, n_out, K) where K is the window length, such that
            output[t, j] = sum_k W[t, j, k] * input[start + k].
    """
    u0s = np.atleast_1d(np.asarray(u0s, dtype=np.float64))
    T = len(u0s)
    r = gaussian_radius(sigma)
    half = (factor - 1) / 2
    start = int(np.floor(factor * u0s.min() + half)) - r
    stop = int(np.ceil(factor * (u0s.max() + n_out - 1) + half)) + r + 1

    # With an integer factor, the samples of a tile are a whole number of input px
    # apart, so they all share the kernel of sample 0, shifted. Otherwise each sample
    # has its own sub-pixel phase and needs its own kernel. Either way, compute
    # kernels of L = 2r + 1 taps (instead of dense rows of K taps) and scatter them
    # into place.
    j = np.arange(n_out)
    shared = float(factor).is_integer()
    base = factor * (u0s[:, None] + (j[:1] if shared else j)) + half  # (T, 1 or n_out) centers
    lo = np.ceil(base - r).astype(np.int64)  # first input px within radius r of each center
    taps = np.arange(2 * r + 1)
    d = lo[..., None] + taps - base[..., None]  # (T, 1 or n_out, L), all >= -r
    g = np.exp(-(d**2) / (2 * sigma**2))
    g[d > r] = 0.0
    g /= g.sum(axis=-1, keepdims=True)

    first = lo + int(factor) * j if shared else lo  # (T, n_out)
    W = np.zeros((T, n_out, stop - start), dtype=np.float32)
    W[np.arange(T)[:, None, None], j[:, None], (first - start)[..., None] + taps] = g
    return start, W


def linear_weights_batch(
    u0s: Sequence[float] | np.ndarray, n_out: int, size: int
) -> tuple[int, np.ndarray]:
    """1-D linear-interpolation weights for a batch of tiles on a grid of length `size`.

    Same layout as `gaussian_weights_batch`, but on the output grid itself (used to interpolate the
    smooth LCN mean/std fields). Positions must lie in [0, size - 1]; at integer positions the
    weights are exactly one-hot.

    Returns:
        start: index of the first grid point in the shared window.
        W: float32 array (T, n_out, K) with output[t, j] = sum_k W[t, j, k] * field[start + k].
    """
    u0s = np.atleast_1d(np.asarray(u0s, dtype=np.float64))
    if size < 2:
        raise ValueError("Linear interpolation needs a grid with at least 2 points.")
    pos = u0s[:, None] + np.arange(n_out)[None, :]  # (T, n_out)
    i0 = np.clip(np.floor(pos), 0, size - 2).astype(np.int64)
    frac = pos - i0
    start = int(i0.min())
    K = int(i0.max()) + 2 - start
    T = len(u0s)
    W = np.zeros((T, n_out, K), dtype=np.float32)
    t_idx, j_idx = np.arange(T)[:, None], np.arange(n_out)[None, :]
    W[t_idx, j_idx, i0 - start] = 1.0 - frac
    W[t_idx, j_idx, i0 - start + 1] += frac
    return start, W


def _decimate_axis(padded: np.ndarray, axis: int, pad: int, n_out: int, sigma: float, factor: int):
    """Blur + decimate one axis on the integer output grid (fast path for integer
    factors).

    Every integer-grid output sample uses the same kernel, so this is a strided 1-D
    correlation rather than a dense matmul. `padded` is the input image padded by
    `pad` px on both sides of `axis`. Mathematically identical to
    `gaussian_weights_batch([0], n_out, ...)` applied along `axis`.
    """
    start, W = gaussian_weights_batch([0.0], 1, sigma, factor)
    taps = W[0, 0]
    x = np.asarray(padded, dtype=np.float32)
    last = axis in (-1, x.ndim - 1)
    x = np.moveaxis(x, axis, 0)
    # Polyphase split: phase p holds input px p, p + factor, ... along the axis, so the input for
    # tap index i is the run phases[i % factor][i // factor : ... + n_out]. Along the last
    # (contiguous) axis, strided reads are slow, so each phase is copied once up front; along
    # other axes the strided views already read whole contiguous rows.
    phases = [x[p::factor] for p in range(factor)]
    if last:
        phases = [np.ascontiguousarray(ph.T).T for ph in phases]
    out = np.zeros((n_out,) + x.shape[1:], dtype=np.float32)
    if last:
        out = np.ascontiguousarray(out.T).T  # match the phases' memory layout
    tmp = np.empty_like(out)
    for k, w in enumerate(taps):
        if w == 0.0:
            continue
        q, p = divmod(pad + start + k, factor)
        np.multiply(phases[p][q : q + n_out], w, out=tmp)
        out += tmp
    return np.moveaxis(out, 0, axis)


def _sample_tiles(padded, pad: int, xs, ys, h: int, w: int, sigma: float, factor: float):
    """Anti-aliased (T, h, w) tiles at any (uncropped) output positions, by dense matmuls.

    `padded` is the input image padded by `pad` = `gaussian_radius(sigma)` px on every side.
    """
    ly, Wy = gaussian_weights_batch(ys, h, sigma, factor)
    lx, Wx = gaussian_weights_batch(xs, w, sigma, factor)
    py, px = ly + pad, lx + pad
    Hp, Wp = padded.shape
    # Guaranteed for tiles within the output grid (pad == truncation radius); keep as a safety net
    # because negative numpy slice starts would silently wrap around.
    assert py >= 0 and px >= 0 and py + Wy.shape[2] <= Hp and px + Wx.shape[2] <= Wp
    window = padded[py : py + Wy.shape[2], px : px + Wx.shape[2]]
    return Wy @ window @ Wx.transpose(0, 2, 1)  # (T, h, Ky) @ (Ky, Kx) @ (T, Kx, w)


@lru_cache(maxsize=16)
def _gaussian_transfer(shape: tuple[int, int], sigma: float, radius: int) -> np.ndarray:
    """rfft2 of a separable, truncated, normalized Gaussian kernel, zero-phase on a `shape` grid."""
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    k /= k.sum()
    factors = []
    for n, fft in zip(shape, (np.fft.fft, np.fft.rfft)):
        kk = np.zeros(n)
        kk[: radius + 1] = k[radius:]
        kk[n - radius :] = k[:radius]
        factors.append(fft(kk))
    K = (factors[0][:, None] * factors[1][None, :]).astype(np.complex64)
    K.flags.writeable = False  # shared between threads via the cache
    return K


def gaussian_filter_fft(images: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Equivalent to `scipy.ndimage.gaussian_filter(img, sigma, mode="reflect", truncate=...)`
    applied to each image in a (..., H, W) float32 stack, but via FFT.

    The cost does not depend on sigma, so for LCN windows of a few px and up this is several
    times faster than direct convolution. Results agree with scipy to float32 precision.
    """
    images = np.asarray(images, dtype=np.float32)
    radius = int(truncate * float(sigma) + 0.5)  # scipy's truncation radius
    lead = [(0, 0)] * (images.ndim - 2)
    padded = np.pad(images, lead + [(radius, radius)] * 2, mode="symmetric")
    H, W = images.shape[-2:]
    # Padding by the kernel radius means the circular convolution never wraps into the output.
    shape = tuple(scipy_fft.next_fast_len(n, real=True) for n in padded.shape[-2:])
    K = _gaussian_transfer(shape, float(sigma), radius)
    F = scipy_fft.rfft2(padded, s=shape)
    F *= K
    out = scipy_fft.irfft2(F, s=shape)
    return np.ascontiguousarray(out[..., radius : radius + H, radius : radius + W])


@dataclass
class PreparedImage:
    """A single image, preprocessed and ready for (sub-pixel) sampling.

    Holds only numpy arrays and scalars (no file handles), so it is cheap to cache,
    pickle, or send to a DataLoader worker. Create one with `Retina.prepare(image,
    px_per_degree)`.

    All public coordinates are in the cropped output frame, i.e. the same frame as
    the array returned by `image()` / `Retina.__call__`. Tiles may extend into the
    cropped-away border (useful for eye-movement trajectories near the edge),
    but every sample must stay within the uncropped output grid; otherwise a
    ValueError is raised. Use `to_output` to convert positions in the input image to
    this frame.

    Attributes:
        padded: input float32 image, reflect-padded by `pad` px on every side.
        pad: padding width in input px (= Gaussian truncation radius).
        blurred: (H_out, W_out) uncropped anti-aliased image on the integer output grid.
        local_mean, local_std: (H_out, W_out) LCN fields, or None if LCN is disabled.
        sigma: anti-aliasing σ in input px.
        factor: input px per output px; an int if it is a whole number.
        crop: crop_border, in output px.
        clip: (low, high) clipping bounds applied last (either may be None).
    """

    padded: np.ndarray
    pad: int
    blurred: np.ndarray
    local_mean: np.ndarray | None
    local_std: np.ndarray | None
    sigma: float
    factor: float
    crop: int
    clip: tuple[float | None, float | None]

    @property
    def full_shape(self) -> tuple[int, int]:
        """Shape of the uncropped output grid."""
        return self.blurred.shape

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the cropped output image; equals `image().shape`."""
        H, W = self.full_shape
        return H - 2 * self.crop, W - 2 * self.crop

    def to_output(self, coord):
        """Convert input-image px coordinates (scalar or array; same for x and y) to this frame.

        Input px n has its center at coordinate n, so the center of an image N px wide is at
        (N - 1) / 2.
        """
        return (np.asarray(coord) - (self.factor - 1) / 2) / self.factor - self.crop

    def _finish(self, out: np.ndarray, m: np.ndarray | None, s: np.ndarray | None):
        """Apply LCN (given interpolated mean/std) and clipping."""
        if m is not None:
            out = (out - m) / s
        if self.clip[0] is not None or self.clip[1] is not None:
            out = np.clip(out, *self.clip)
        return out.astype(np.float32, copy=False)

    def image(self) -> np.ndarray:
        """The preprocessed, cropped image on the integer output grid (= `Retina.__call__`).

        Uses the precomputed integer-grid blur, so it is much faster than `sample(0, 0, *shape)`,
        but agrees with it up to float32 rounding.
        """
        c = self.crop
        H, W = self.full_shape
        sl = (slice(c, H - c), slice(c, W - c))
        m = self.local_mean[sl] if self.local_mean is not None else None
        s = self.local_std[sl] if self.local_std is not None else None
        out = self._finish(self.blurred[sl], m, s)
        assert not np.any(np.isnan(out)), "Image should not contain NaN values"
        return out

    def _check_bounds(self, starts: np.ndarray, n: int, size: int, name: str):
        """Raise if any tile [start, start + n - 1] (uncropped coords) leaves [0, size - 1]."""
        if not np.all(np.isfinite(starts)):
            raise ValueError(f"Non-finite {name} tile position.")
        lo, hi = starts.min(), starts.max() + n - 1
        if lo < 0 or hi > size - 1:
            c = self.crop
            raise ValueError(
                f"{name} tile out of bounds: samples span [{lo - c:.3f}, {hi - c:.3f}] in cropped "
                f"coordinates, but the valid range is [{-c}, {size - 1 - c}] (the uncropped grid)."
            )

    def sample(self, x0: float, y0: float, h: int, w: int) -> np.ndarray:
        """Sample an (h, w) tile whose top-left sample is at (x0, y0) in cropped output coords.

        x is the column (second axis), y is the row (first axis). x0, y0 may be fractional.
        """
        return self.sample_frames([x0], [y0], h, w)[0]

    def sample_frames(self, xs, ys, h: int, w: int) -> np.ndarray:
        """Sample a batch of (h, w) tiles at sub-pixel positions, e.g. one per eye-movement frame.

        Args:
            xs, ys: length-T sequences of the top-left sample position of each tile, in cropped
                output coordinates (floats). x is the column, y is the row.
            h, w: tile height and width in output pixels.

        Returns:
            float32 array of shape (T, h, w).

        All T tiles share one input window, so this is two batched matmuls. Cost grows with the
        spread of the trajectory, so it is intended for tiles that are close to one another.
        """
        xs = np.atleast_1d(np.asarray(xs, dtype=np.float64)) + self.crop
        ys = np.atleast_1d(np.asarray(ys, dtype=np.float64)) + self.crop
        if xs.shape != ys.shape or xs.ndim != 1:
            raise ValueError("xs and ys must be 1-D sequences of the same length.")
        H, W = self.full_shape
        self._check_bounds(ys, h, H, "y")
        self._check_bounds(xs, w, W, "x")

        out = _sample_tiles(self.padded, self.pad, xs, ys, h, w, self.sigma, self.factor)

        m = s = None
        if self.local_mean is not None:
            # Bilinear interpolation of the smooth LCN fields at the same positions
            my, Ly = linear_weights_batch(ys, h, H)
            mx, Lx = linear_weights_batch(xs, w, W)
            sl = (slice(my, my + Ly.shape[2]), slice(mx, mx + Lx.shape[2]))
            LxT = Lx.transpose(0, 2, 1)
            m = Ly @ self.local_mean[sl] @ LxT
            s = Ly @ self.local_std[sl] @ LxT
        return self._finish(out, m, s)


class Retina:
    """Retina/LGN-style front end that turns images of any resolution into model inputs for a
    V1-like model.

    TODO this class does not do temporal filtering, only some approximate spatial whitening.

    Each image is blurred with an isotropic Gaussian anti-aliasing filter and downsampled to
    `px_per_degree` (for a 1024×1536 Van Hateren image at 60 px/deg and an output of 30 px/deg:
    512×768), optionally local-contrast normalized, clipped, and cropped.
    `retina(image, px_per_degree)` returns that image on the integer output grid. For sub-pixel
    sampling (e.g. simulating fixational eye movements), use `retina.prepare(image, px_per_degree)`
    and the returned `PreparedImage`'s `sample` / `sample_frames` methods. See the module docstring
    for the coordinate conventions.

    The input can be any 2-D float array with at least the output resolution, so the same retina can
    be applied to natural images and synthetic stimuli.

    Args:
        px_per_degree: *Output* resolution, in pixels per degree of visual angle. The resolution of
            the input is a property of each image, so it is an argument of `prepare`.
        antialias_sigma: Standard deviation of the anti-aliasing Gaussian, in *output* pixels, so
            that the blur covers the same visual angle for every image. The default 0.5 strongly
            suppresses aliasing while keeping most of the passband. `prepare` warns if this comes to
            less than ~0.85 *input* px, because the response then starts to depend on the sub-pixel
            offset.
        local_contrast_window: If set, apply local contrast normalization with a Gaussian blur
            'sigma' set to half this window size (in output px). This approximately z-scores each
            pixel based on local statistics per image. LCN is applied after the anti-aliasing
            blur. If None (default), return blurred values unchanged (for Van Hateren, roughly in
            [0, 1]).
        zscore_epsilon: When doing local contrast normalization, this is the minimum variance to use
            when dividing by the local standard deviation. This prevents amplifying noise. Has no
            effect if local_contrast_window is None.
        clip: optional tuple specifying (low, hi) values to clip to after all other processing
            is done. This can mitigate outliers created by z-scoring**. If local_contrast_window is
            None so z-scoring is not applied, clipping to [0, 1] is reasonable. If
            local_contrast_window is set and z-scoring is applied, clipping to [-5, +5] is
            reasonable.
        crop_border: Number of output pixels to crop from each side of the image. If None
            (default), crop ceil(2 * local_contrast_window) px when LCN is on (so the kept pixels
            are free of LCN reflect-padding artifacts), else ceil(4 * antialias_sigma) px (so the
            kept pixels are free of anti-aliasing reflect-padding artifacts). Pass 0 to disable
            cropping.

        **Note: setting a large local_contrast_window can lead to extreme outliers after z-scoring,
        which can cause some issues. Example: a local region is zoomed in on overlapping tree
        branches where all pixels except one are dark. The local mean is dark and the local variance
        is small, so the one bright pixel of light poking through the tree gets dramatically
        amplified. Outliers like this get more extreme as the local_contrast_window increases.

    Example (a 12×12 px glimpse jittered by a sub-pixel eye-movement trajectory):

        >>> dataset = VanHateren("/data/datasets/vanhateren")
        >>> retina = Retina(px_per_degree=30, local_contrast_window=8, clip=(-5, 5))
        >>> img = retina.prepare(dataset[0], dataset.px_per_degree)  # cache if reused
        >>> H, W = img.shape
        >>> xs = 100 + np.cumsum(np.random.randn(32) * 0.1)
        >>> ys = 200 + np.cumsum(np.random.randn(32) * 0.1)
        >>> frames = img.sample_frames(xs, ys, 12, 12)   # (32, 12, 12)
    """

    def __init__(
        self,
        px_per_degree: float,
        antialias_sigma: float = 0.5,
        local_contrast_window: float | None = None,
        zscore_epsilon: float = 1e-3,
        clip: tuple[float | None, float | None] = (None, None),
        crop_border: int | None = None,
    ):
        if px_per_degree <= 0:
            raise ValueError("px_per_degree must be positive.")
        if antialias_sigma <= 0:
            raise ValueError("antialias_sigma must be positive.")
        self.px_per_degree = px_per_degree
        self.antialias_sigma = antialias_sigma
        self.window = local_contrast_window
        self.zscore_epsilon = zscore_epsilon
        self.clip = clip
        self._crop_border = crop_border

    @property
    def crop_border(self) -> int:
        """Effective crop (in output px), resolving the None default. See class docstring."""
        if self._crop_border is not None:
            if self._crop_border < 0:
                raise ValueError("crop_border must be >= 0.")
            return int(self._crop_border)
        if self.window is not None:
            return int(math.ceil(2 * self.window))
        return gaussian_radius(self.antialias_sigma)

    @crop_border.setter
    def crop_border(self, value: int | None):
        self._crop_border = value

    def to_dict(self) -> dict:
        """Constructor arguments as a JSON/YAML-friendly dict; `Retina.from_dict` inverts it.

        `crop_border` is stored as given (None means "use the default for the other settings").
        """
        return {
            "px_per_degree": float(self.px_per_degree),
            "antialias_sigma": float(self.antialias_sigma),
            "local_contrast_window": None if self.window is None else float(self.window),
            "zscore_epsilon": float(self.zscore_epsilon),
            "clip": [None if c is None else float(c) for c in self.clip],
            "crop_border": None if self._crop_border is None else int(self._crop_border),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Retina":
        """Build a Retina from the output of `to_dict` (also accepts it after a JSON round trip)."""
        d = dict(d)
        if d.get("clip") is not None:
            d["clip"] = tuple(d["clip"])
        return cls(**d)

    def prepare(self, image: np.ndarray, px_per_degree: float) -> PreparedImage:
        """Preprocess a float image (any 2-D array) for (sub-pixel) sampling.

        `px_per_degree` is the resolution of `image`, which must be at least that of the output. The
        result is cacheable.
        """
        image = np.asarray(image, dtype=np.float32)
        if image.ndim != 2:
            raise ValueError("Expected a 2-D image.")
        f = px_per_degree / self.px_per_degree
        if abs(f - round(f)) < 1e-9:
            f = round(f)  # don't let float division keep a whole factor off the fast path
        if f < 1:
            raise ValueError(
                f"Image resolution ({px_per_degree} px/deg) is below the output resolution "
                f"({self.px_per_degree} px/deg); upsampling is not supported."
            )
        sigma = self.antialias_sigma * f  # in input px
        if sigma < MIN_RECOMMENDED_SIGMA:
            warnings.warn(
                f"antialias_sigma={self.antialias_sigma} output px is {sigma:.3g} input px, which "
                f"is < {MIN_RECOMMENDED_SIGMA}: the effective blur will vary noticeably with the "
                "sub-pixel sampling offset."
            )
        # The 1e-9 keeps float error from losing the last row/column when f divides the size.
        H_out, W_out = (int(n / f + 1e-9) for n in image.shape)
        crop = self.crop_border
        if H_out - 2 * crop < 1 or W_out - 2 * crop < 1:
            raise ValueError(f"crop_border={crop} leaves no pixels of a {H_out}×{W_out} image.")

        # Reflect-pad by the Gaussian radius so every sample on the uncropped output grid has its
        # full kernel support. np.pad's "symmetric" is scipy.ndimage's "reflect" (c b a | a b c).
        pad = gaussian_radius(sigma)
        padded = np.pad(image, pad, mode="symmetric")

        # Integer-grid blur (all float32), via the fast strided path if the factor allows it.
        if isinstance(f, int):
            blurred = _decimate_axis(padded, 0, pad, H_out, sigma, f)
            blurred = _decimate_axis(blurred, 1, pad, W_out, sigma, f)
        else:
            blurred = _sample_tiles(padded, pad, [0.0], [0.0], H_out, W_out, sigma, f)[0]

        local_mean = local_std = None
        if self.window is not None:
            # LCN on the anti-aliased image, in float32. Variance is shift-invariant, so subtract
            # the global mean first: this keeps E[x²] - E[x]² from cancelling catastrophically in
            # float32.
            c = np.float32(blurred.mean())
            centered = blurred - c
            m, sq = gaussian_filter_fft(np.stack([centered, centered * centered]), self.window / 2)
            var = np.maximum(sq - m * m, np.float32(self.zscore_epsilon))
            local_mean = m + c
            local_std = np.sqrt(var)

        return PreparedImage(
            padded=padded,
            pad=pad,
            blurred=blurred,
            local_mean=local_mean,
            local_std=local_std,
            sigma=sigma,
            factor=f,
            crop=crop,
            clip=tuple(self.clip),
        )

    def __call__(self, image: np.ndarray, px_per_degree: float) -> np.ndarray:
        """Preprocessed, cropped float32 image on the integer output grid.

        Equal (up to float rounding) to `p.sample(0, 0, *p.shape)` for
        `p = self.prepare(image, px_per_degree)`.
        """
        return self.prepare(image, px_per_degree).image()
