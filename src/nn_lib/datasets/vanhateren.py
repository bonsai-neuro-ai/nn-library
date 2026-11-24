"""Van Hateren natural images with Gaussian anti-aliasing and sub-pixel sampling.

Preprocessing pipeline (per image):

    raw uint16 (1024, 1536) → float32 / 4095                       # "native" image, 1 arcmin/px
    → Gaussian anti-aliasing blur (σ in native px) + ×2 decimation  # "output" grid, 2 arcmin/px
    → optional local contrast normalization (LCN) with smooth local mean/std fields
    → optional clipping
    → crop `crop_border` output px from each side

The anti-aliasing Gaussian doubles as the interpolator: an output sample at any fractional
position is the Gaussian-weighted sum of native pixels around that position's center. This means
there is no separate interpolation step, and the effective blur does not depend on the
sub-pixel offset (unlike bilinear interpolation, which low-passes by an offset-dependent amount).

Coordinate conventions (factor = `downsample`, 2 by default):

* Native pixel n has its center at native coordinate n.
* Uncropped output pixel u has its center at native coordinate `factor * u + (factor - 1) / 2`
  (for factor 2: output u sits between native 2u and 2u+1, as with the old 2×2 box average).
* All *public* sampling coordinates are in the **cropped output frame**: index i of the array
  returned by `__getitem__` is uncropped output pixel u = i + crop_border. Fractional values are
  allowed; shifting a tile by δ output px moves every sample center by factor·δ native px.
"""

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

# Raw Van Hateren images are stored as big-endian uint16 with this shape.
NATIVE_SHAPE = (1024, 1536)

# Below this σ (in native px), the truncated + renormalized Gaussian no longer has an
# offset-independent frequency response to within ~1e-3, so sub-pixel sampling is not "exact".
MIN_RECOMMENDED_SIGMA = 0.85


def gaussian_radius(sigma: float) -> int:
    """Truncation radius (in native px) of the anti-aliasing Gaussian: ceil(4σ)."""
    return int(math.ceil(4 * sigma))


def gaussian_weights_batch(
    u0s: Sequence[float] | np.ndarray, n_out: int, sigma: float, factor: int = 2
) -> tuple[int, np.ndarray]:
    """1-D anti-aliasing + resampling weights for a batch of tiles.

    For each tile t, output samples are at (uncropped) output coordinates u0s[t] + 0..n_out-1.
    Sample j of tile t takes a Gaussian-weighted average of native pixels around its center
    factor * (u0s[t] + j) + (factor - 1) / 2. The Gaussian is truncated at radius ceil(4σ) and each
    row of weights is normalized to sum to 1.

    All tiles share one window of native pixels, so the weights for the whole batch can be
    applied to a single native slice with a batched matmul.

    Args:
        u0s: (T,) output coordinates (floats) of the first sample of each tile.
        n_out: number of output samples per tile.
        sigma: Gaussian standard deviation in native pixels.
        factor: downsampling factor from native to output pixels.

    Returns:
        native_start: native index of the first pixel in the shared window (may be negative or
            run past the image; callers must check bounds).
        W: float32 array of shape (T, n_out, K) where K is the window length, such that
            output[t, j] = sum_k W[t, j, k] * native[native_start + k].
    """
    u0s = np.atleast_1d(np.asarray(u0s, dtype=np.float64))
    r = gaussian_radius(sigma)
    half = (factor - 1) / 2
    start = int(np.floor(factor * u0s.min() + half)) - r
    stop = int(np.ceil(factor * (u0s.max() + n_out - 1) + half)) + r + 1
    centers = factor * (u0s[:, None] + np.arange(n_out)[None, :]) + half  # (T, n_out)
    d = (start + np.arange(stop - start))[None, None, :] - centers[..., None]  # (T, n_out, K)
    W = np.exp(-(d**2) / (2 * sigma**2))
    W[np.abs(d) > r] = 0.0
    W /= W.sum(axis=-1, keepdims=True)
    return start, W.astype(np.float32)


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
    W = np.zeros((T, n_out, K), dtype=np.float64)
    t_idx, j_idx = np.meshgrid(np.arange(T), np.arange(n_out), indexing="ij")
    W[t_idx, j_idx, i0 - start] = 1.0 - frac
    W[t_idx, j_idx, i0 - start + 1] += frac
    return start, W.astype(np.float32)


def _decimate_axis(padded: np.ndarray, axis: int, pad: int, n_out: int, sigma: float, factor: int):
    """Blur + decimate one axis on the integer output grid (fast strided path).

    Every integer-grid output sample uses the same kernel, so this is a strided 1-D correlation
    rather than a dense matmul. `padded` is the native image padded by `pad` px on both sides
    of `axis`. Mathematically identical to `gaussian_weights_batch([0], n_out, ...)` applied
    along `axis`.
    """
    start, W = gaussian_weights_batch([0.0], 1, sigma, factor)
    taps = W[0, 0].astype(np.float64)
    moved = np.moveaxis(padded, axis, 0)
    out = np.zeros((n_out,) + moved.shape[1:], dtype=np.float64)
    for k, w in enumerate(taps):
        if w == 0.0:
            continue
        i = pad + start + k
        out += w * moved[i : i + factor * (n_out - 1) + 1 : factor]
    return np.moveaxis(out, 0, axis)


@dataclass
class PreparedImage:
    """A single Van Hateren image, preprocessed and ready for (sub-pixel) sampling.

    Holds only numpy arrays and scalars (no file handles), so it is cheap to cache, pickle, or send
    to a DataLoader worker. Create one with `VanHateren.prepare(index)` or
    `VanHateren.prepare_native(array)`.

    All public coordinates are in the cropped output frame, i.e. the same frame as the array
    returned by `image()` / `VanHateren.__getitem__`. Tiles may extend into the cropped-away
    border (useful for eye-movement trajectories near the edge), but every sample must stay
    within the uncropped output grid; otherwise a ValueError is raised.

    Attributes:
        native_padded: native float32 image, reflect-padded by `pad` px on every side.
        pad: native padding width (= Gaussian truncation radius).
        blurred: (H_out, W_out) uncropped anti-aliased image on the integer output grid.
        local_mean, local_std: (H_out, W_out) LCN fields, or None if LCN is disabled.
        sigma: anti-aliasing σ in native px.
        factor: downsampling factor.
        crop: crop_border, in output px.
        clip: (low, high) clipping bounds applied last (either may be None).
    """

    native_padded: np.ndarray
    pad: int
    blurred: np.ndarray
    local_mean: np.ndarray | None
    local_std: np.ndarray | None
    sigma: float
    factor: int
    crop: int
    clip: tuple[float | None, float | None]

    @property
    def full_shape(self) -> tuple[int, int]:
        """Shape of the uncropped output grid."""
        return self.blurred.shape

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the cropped output image; equals `VanHateren.__getitem__(index).shape`."""
        H, W = self.full_shape
        return H - 2 * self.crop, W - 2 * self.crop

    def _finish(self, out: np.ndarray, m: np.ndarray | None, s: np.ndarray | None):
        """Apply LCN (given interpolated mean/std) and clipping."""
        if m is not None:
            out = (out - m) / s
        if self.clip[0] is not None or self.clip[1] is not None:
            out = np.clip(out, *self.clip)
        return out.astype(np.float32, copy=False)

    def image(self) -> np.ndarray:
        """The preprocessed, cropped image on the integer output grid (what `__getitem__` returns).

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

        All T tiles share one native window, so this is two batched matmuls. Cost grows with the
        spread of the trajectory, so it is intended for tiles that are close to one another.
        """
        xs = np.atleast_1d(np.asarray(xs, dtype=np.float64)) + self.crop
        ys = np.atleast_1d(np.asarray(ys, dtype=np.float64)) + self.crop
        if xs.shape != ys.shape or xs.ndim != 1:
            raise ValueError("xs and ys must be 1-D sequences of the same length.")
        H, W = self.full_shape
        self._check_bounds(ys, h, H, "y")
        self._check_bounds(xs, w, W, "x")

        # Anti-aliased samples: (T, h, Ky) @ (Ky, Kx) @ (T, Kx, w)
        ly, Wy = gaussian_weights_batch(ys, h, self.sigma, self.factor)
        lx, Wx = gaussian_weights_batch(xs, w, self.sigma, self.factor)
        py, px = ly + self.pad, lx + self.pad
        Hp, Wp = self.native_padded.shape
        # Guaranteed by the output-grid bounds check above (pad == truncation radius); keep as a
        # safety net because negative numpy slice starts would silently wrap around.
        assert py >= 0 and px >= 0 and py + Wy.shape[2] <= Hp and px + Wx.shape[2] <= Wp
        tile = self.native_padded[py : py + Wy.shape[2], px : px + Wx.shape[2]]
        out = Wy @ tile @ Wx.transpose(0, 2, 1)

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


class VanHateren(Dataset):
    """Dataset for the Van Hateren natural image dataset.

    Download instructions: see https://gist.github.com/wrongu/d87432950155a2a27e9c1cb85596f5e9

    Each raw 1024×1536 image (1 arcmin/px) is blurred with an isotropic Gaussian anti-aliasing
    filter and decimated by `downsample` (default 2 → 512×768 at 2 arcmin/px), optionally
    local-contrast normalized, clipped, and cropped. `dataset[i]` returns that image on the integer
    output grid. For sub-pixel sampling (e.g. simulating fixational eye movements), use
    `dataset.prepare(i)` and the returned `PreparedImage`'s `sample` / `sample_frames` methods.
    See the module docstring for the coordinate conventions.

    Args:
        root_dir: Root directory containing the Van Hateren images.
        mode: Which set of images to load, either "iml" (linearized) or "imc" (calibrated).
        local_contrast_window: If set, apply local contrast normalization with a Gaussian blur
            'sigma' set to half this window size (in output px). This approximately z-scores each
            pixel based on local statistics per image. LCN is applied after the anti-aliasing
            blur. If None (default), return raw values, which are approximately in [0, 1] but may
            be outside that range.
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
            are free of LCN reflect-padding artifacts), else ceil(r / downsample) px where
            r = ceil(4 * antialias_sigma) (so the kept pixels are free of anti-aliasing
            reflect-padding artifacts). Pass 0 to disable cropping.
        antialias_sigma: Standard deviation of the anti-aliasing Gaussian, in *native* pixels
            (1 arcmin). The default 1.0 strongly suppresses aliasing while keeping most of the
            passband; values below ~0.85 trigger a warning because the response then starts to
            depend on the sub-pixel offset.
        downsample: Integer decimation factor from native to output pixels (default 2).

        **Note: setting a large local_contrast_window can lead to extreme outliers after z-scoring,
        which can cause some issues. Example: a local region is zoomed in on overlapping tree
        branches where all pixels except one are dark. The local mean is dark and the local variance
        is small, so the one bright pixel of light poking through the tree gets dramatically
        amplified. Outliers like this get more extreme as the local_contrast_window increases.

    Example (a 12×12 px glimpse jittered by a sub-pixel eye-movement trajectory):

        >>> ds = VanHateren("/data/datasets/vanhateren", local_contrast_window=8, clip=(-5, 5))
        >>> img = ds.prepare(0)                       # cache this if you sample it repeatedly
        >>> H, W = img.shape                          # == ds[0].shape
        >>> xs = 100 + np.cumsum(np.random.randn(32) * 0.1)
        >>> ys = 200 + np.cumsum(np.random.randn(32) * 0.1)
        >>> frames = img.sample_frames(xs, ys, 12, 12)   # (32, 12, 12)
    """

    def __init__(
        self,
        root_dir: str | Path,
        mode: Literal["iml", "imc"] = "iml",
        local_contrast_window: float | None = None,
        zscore_epsilon: float = 1e-3,
        clip: tuple[float | None, float | None] = (None, None),
        crop_border: int | None = None,
        antialias_sigma: float = 1.0,
        downsample: int = 2,
    ):
        self.image_dir = Path(root_dir) / f"vanhateren_{mode}"
        if not self.image_dir.is_dir():
            raise ValueError(f"Directory {self.image_dir} does not exist.")
        self.filenames = list(sorted(self.image_dir.glob("*." + mode)))
        self.window = local_contrast_window
        self.zscore_epsilon = zscore_epsilon
        self.clip = clip
        if antialias_sigma <= 0:
            raise ValueError("antialias_sigma must be positive.")
        if antialias_sigma < MIN_RECOMMENDED_SIGMA:
            warnings.warn(
                f"antialias_sigma={antialias_sigma} < {MIN_RECOMMENDED_SIGMA}: the effective blur "
                "will vary noticeably with the sub-pixel sampling offset."
            )
        self.antialias_sigma = antialias_sigma
        if int(downsample) != downsample or downsample < 1:
            raise ValueError("downsample must be a positive integer.")
        self.downsample = int(downsample)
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
        return int(math.ceil(gaussian_radius(self.antialias_sigma) / self.downsample))

    @crop_border.setter
    def crop_border(self, value: int | None):
        self._crop_border = value

    def load_native(self, index: int) -> np.ndarray:
        """Read raw image `index` as a float32 (1024, 1536) array, scaled so values are ~[0, 1]."""
        with open(self.filenames[index], "rb") as fin:
            img = np.frombuffer(fin.read(), dtype="uint16").byteswap().reshape(NATIVE_SHAPE)
        # original paper + dataset github say the 'effective' bit depth is 12, so we divide
        # by 2^12 here with the understanding that this only 'effectively' or 'mostly' puts
        # values in the [0, 1] range.
        return img.astype(np.float32) / 4095.0

    def prepare_native(self, native: np.ndarray) -> PreparedImage:
        """Preprocess a native-resolution float image (any 2-D array) with this dataset's settings.

        This is the file-independent core of `prepare`, and is handy for testing with synthetic
        images. Rows/columns beyond a multiple of `downsample` are dropped.
        """
        native = np.asarray(native, dtype=np.float32)
        if native.ndim != 2:
            raise ValueError("Expected a 2-D native image.")
        f, sigma = self.downsample, self.antialias_sigma
        H_out, W_out = native.shape[0] // f, native.shape[1] // f
        native = native[: H_out * f, : W_out * f]
        crop = self.crop_border
        if H_out - 2 * crop < 1 or W_out - 2 * crop < 1:
            raise ValueError(f"crop_border={crop} leaves no pixels of a {H_out}×{W_out} image.")

        # Reflect-pad by the Gaussian radius so every sample on the uncropped output grid has its
        # full kernel support. np.pad's "symmetric" is scipy.ndimage's "reflect" (c b a | a b c).
        pad = gaussian_radius(sigma)
        padded = np.pad(native, pad, mode="symmetric")

        # Integer-grid blur via the fast strided path: rows, then columns.
        blurred = _decimate_axis(padded, 0, pad, H_out, sigma, f)
        blurred = _decimate_axis(blurred, 1, pad, W_out, sigma, f).astype(np.float32)

        local_mean = local_std = None
        if self.window is not None:
            # Same LCN as before, but on the anti-aliased image
            lcn_sigma = self.window / 2
            b64 = blurred.astype(np.float64)
            m = gaussian_filter(b64, sigma=lcn_sigma, mode="reflect")
            sq = gaussian_filter(b64**2, sigma=lcn_sigma, mode="reflect")
            var = np.clip(sq - m**2, self.zscore_epsilon, None)
            local_mean = m.astype(np.float32)
            local_std = np.sqrt(var).astype(np.float32)

        return PreparedImage(
            native_padded=padded,
            pad=pad,
            blurred=blurred,
            local_mean=local_mean,
            local_std=local_std,
            sigma=sigma,
            factor=f,
            crop=crop,
            clip=tuple(self.clip),
        )

    def prepare(self, index: int) -> PreparedImage:
        """Load and preprocess image `index` for sub-pixel sampling. The result is cacheable."""
        return self.prepare_native(self.load_native(index))

    def __getitem__(self, index) -> np.ndarray:
        """Preprocessed image `index` on the integer output grid, cropped.

        Returns a float32 array of shape (1024 // downsample - 2 * crop_border,
        1536 // downsample - 2 * crop_border). Equal (up to float rounding) to
        `self.prepare(index).sample(0, 0, *shape)`.
        """
        return self.prepare(index).image()

    def __len__(self):
        """Number of images in the dataset."""
        return len(self.filenames)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    dataset = VanHateren("/data/datasets/vanhateren", mode="imc", crop_border=0)
    idx = np.random.randint(len(dataset))
    plt.subplot(2, 2, 1)
    plt.imshow(dataset[idx][100:200, 100:200], cmap="gray", vmin=0, vmax=1)
    plt.axis("off")

    dataset.window = 1
    plt.subplot(2, 2, 2)
    plt.imshow(dataset[idx][100:200, 100:200], cmap="gray", vmin=-3, vmax=3)
    plt.axis("off")

    dataset.window = 4
    plt.subplot(2, 2, 3)
    plt.imshow(dataset[idx][100:200, 100:200], cmap="gray", vmin=-3, vmax=3)
    plt.axis("off")

    dataset.window = 16
    plt.subplot(2, 2, 4)
    plt.imshow(dataset[idx][100:200, 100:200], cmap="gray", vmin=-3, vmax=3)
    plt.axis("off")

    plt.show()

    dataset = VanHateren(
        "/data/datasets/vanhateren",
        local_contrast_window=8,
        mode="imc",
        clip=(-3, 3),
        crop_border=32,
    )
    n_images_statistics = 25
    epsilons = np.logspace(-5, 0, 6)
    quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    statistics = np.zeros((len(epsilons), len(quantiles) + 2))
    for i, eps in enumerate(epsilons):
        dataset.zscore_epsilon = eps
        px_values = []
        for j in range(n_images_statistics):
            img = dataset[j]
            px_values.append(img.flatten()[::10])
            statistics[i, -2] = min(statistics[i, -2], np.min(img.flatten()))
            statistics[i, -1] = max(statistics[i, -1], np.max(img.flatten()))
        px_values = np.concatenate(px_values)
        statistics[i, :-2] = np.quantile(px_values, quantiles)

    plt.figure()
    plt.plot(epsilons, statistics, marker=".")
    plt.xscale("log")
    plt.xlabel("epsilon")
    plt.ylabel("px value")
    plt.legend([rf"{q} quantile" for q in quantiles] + ["min", "max"])
    plt.show()
