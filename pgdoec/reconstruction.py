import numpy as np
from .calibration import complex_pair
def _mean_center(images):
    values = np.stack(
        [images[..., y, x] for y in range(63, 66) for x in range(63, 66) if (y, x) != (64, 64)]
    )
    images[..., 64, 64] = values.mean(axis=0)
    return images
def reconstruct(kspace):
    pair = complex_pair(kspace, "K-space")
    axes = (-2, -1)
    phase = 1 - 2 * (np.indices((128, 128)).sum(axis=0) % 2)
    images = np.fft.fftshift(np.fft.fft2(pair, axes=axes, norm="ortho"), axes=axes)
    return _mean_center(images * phase)
def rss(images):
    pair = complex_pair(images, "Coil images")
    return _mean_center(np.linalg.norm(pair, axis=0))
