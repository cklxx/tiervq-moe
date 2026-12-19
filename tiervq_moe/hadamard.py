"""Orthonormal Block Fast Walsh-Hadamard Transform (FWHT).

Applying a block-wise orthonormal Hadamard transform ``H`` along the input
dimension of a weight matrix ``W`` (``W_rot = W @ H^T`` offline) converts heavy-tailed
weight rows into nearly isotropic spherical Gaussian vectors, enabling a single
tiny universal Gaussian VQ codebook (2 KB for 1.00-bit 8D-VQ) to be shared across
all layers and all 384 experts with zero per-expert codebook overhead.

At inference time, because ``H`` is symmetric and orthogonal (``H^T H = I``):
    ``x @ W^T = (x @ H^T) @ (W @ H^T)^T``
So only a single O(d log B) 1D FWHT is needed on the activation vector ``x`` per
layer (for ``w1`` and ``w3``) and once on the SwiGLU hidden state ``h`` (for ``w2``).
"""

import math
import torch


def fwht_lastdim(x: torch.Tensor, block_size: int = 256) -> torch.Tensor:
    """Apply orthonormal block Fast Walsh-Hadamard Transform along the last dimension.

    Args:
        x: Input tensor whose last dimension is divisible by ``block_size`` (a power of 2).
        block_size: Hadamard block size (default: 256; note 5120 = 20*256 and 2304 = 9*256).

    Returns:
        Transformed tensor of the exact same shape and dtype as ``x``.
        The transform is self-inverse (``fwht_lastdim(fwht_lastdim(x)) == x``)
        and preserves L2 norms (``||fwht_lastdim(x)||_2 == ||x||_2``).
    """
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    if x.shape[-1] % block_size != 0:
        raise ValueError(
            f"Last dimension ({x.shape[-1]}) must be divisible by block_size ({block_size})"
        )

    orig_shape = x.shape
    orig_dtype = x.dtype
    y = x.float().reshape(-1, orig_shape[-1] // block_size, block_size)

    h = 1
    while h < block_size:
        y = y.view(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2)
        h *= 2

    y = y.reshape(orig_shape) * (1.0 / math.sqrt(block_size))
    return y.to(orig_dtype)


def fwht_2d(w: torch.Tensor, block_size: int = 256) -> torch.Tensor:
    """Apply 2D orthonormal block FWHT along both dimensions of a 2D weight matrix."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(w.shape)}")
    return fwht_lastdim(fwht_lastdim(w, block_size).t().contiguous(), block_size).t().contiguous()
