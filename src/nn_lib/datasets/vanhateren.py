"""Van Hateren natural images, loaded at native resolution (1 arcmin/px = 60 px/deg).

This module only reads images. Retina/LGN-style preprocessing (anti-aliasing, decimation, local
contrast normalization, sub-pixel sampling for eye movements) lives in `nn_lib.models.retina`, so
the same front end can be applied to other images such as synthetic stimuli.
"""

from pathlib import Path
from typing import Literal

import numpy as np
from torch.utils.data import Dataset

# Raw Van Hateren images are stored as big-endian uint16 with this shape.
NATIVE_SHAPE = (1024, 1536)


class VanHateren(Dataset):
    """Dataset for the Van Hateren natural image dataset.

    Download instructions: see https://gist.github.com/wrongu/d87432950155a2a27e9c1cb85596f5e9

    `dataset[i]` returns raw image i as a float32 (1024, 1536) array at 1 arcmin/px, scaled so
    values are approximately in [0, 1]. Pass it through a `nn_lib.models.retina.Retina` to get
    model inputs, along with `VanHateren.px_per_degree`, the resolution of the images.

    Args:
        root_dir: Root directory containing the Van Hateren images.
        mode: Which set of images to load, either "iml" (linearized) or "imc" (calibrated).
    """

    px_per_degree = 60

    def __init__(self, root_dir: str | Path, mode: Literal["iml", "imc"] = "iml"):
        self.image_dir = Path(root_dir) / f"vanhateren_{mode}"
        if not self.image_dir.is_dir():
            raise ValueError(f"Directory {self.image_dir} does not exist.")
        self.filenames = list(sorted(self.image_dir.glob("*." + mode)))

    def __getitem__(self, index) -> np.ndarray:
        """Read raw image `index` as a float32 (1024, 1536) array, scaled so values are ~[0, 1]."""
        # Big-endian uint16; astype does the byte swap and float conversion in one pass.
        img = np.fromfile(self.filenames[index], dtype=">u2").reshape(NATIVE_SHAPE)
        img = img.astype(np.float32)
        # original paper + dataset github say the 'effective' bit depth is 12, so we divide
        # by 2^12 here with the understanding that this only 'effectively' or 'mostly' puts
        # values in the [0, 1] range.
        img /= np.float32(4095.0)
        return img

    def __len__(self):
        """Number of images in the dataset."""
        return len(self.filenames)
