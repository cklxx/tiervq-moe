"""Universal Spherical Gaussian Vector Quantization (VQ) Codebooks.

After orthonormal block-256 Hadamard rotation and per-group RMS normalization,
expert weights follow an isotropic standard normal distribution N(0, I_d).
Consequently, a single data-free codebook trained once via Lloyd's algorithm on
synthetic N(0, I_d) samples works universally across every layer, every expert,
and every MoE model — occupying only 2 KB (for 1.00-bit 8D-VQ) to 16 KB (for
1.50-bit 8D-VQ) in total, fitting comfortably inside L1 / shared GPU cache.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, Optional
import torch


@dataclass(frozen=True)
class CodebookSpec:
    """Specification of a universal Gaussian VQ codebook preset."""

    key: str
    dim: int
    n_codes: int
    pack_mode: str  # "u8" (8b), "p6" (6b), "p10" (10b), "p12" (12b)
    bits_per_weight: float

    @property
    def lut_bytes_fp16(self) -> int:
        return self.n_codes * self.dim * 2


CODEBOOK_PRESETS: Dict[str, CodebookSpec] = {
    "8d_256": CodebookSpec("8d_256", dim=8, n_codes=256, pack_mode="u8", bits_per_weight=1.00),
    "8d_1024": CodebookSpec("8d_1024", dim=8, n_codes=1024, pack_mode="p10", bits_per_weight=1.25),
    "4d_64": CodebookSpec("4d_64", dim=4, n_codes=64, pack_mode="p6", bits_per_weight=1.50),
    "8d_4096": CodebookSpec("8d_4096", dim=8, n_codes=4096, pack_mode="p12", bits_per_weight=1.50),
    "4d_256": CodebookSpec("4d_256", dim=4, n_codes=256, pack_mode="u8", bits_per_weight=2.00),
}


@torch.no_grad()
def train_gaussian_vq(
    dim: int,
    n_codes: int,
    n_samples: int = 200_000,
    iters: int = 40,
    seed: int = 0,
    device: Optional[str] = None,
    chunk_size: int = 65_536,
) -> torch.Tensor:
    """Train a universal spherical Gaussian VQ codebook via Lloyd k-means.

    Args:
        dim: Vector dimension (e.g., 8 for 8D-VQ, 4 for 4D-VQ).
        n_codes: Number of centroids (e.g., 256 for 1.00 bpw in 8D, 4096 for 1.50 bpw in 8D).
        n_samples: Number of synthetic i.i.d. N(0, I_dim) training samples.
        iters: Number of Lloyd iterations.
        seed: Random seed for full reproducibility.
        device: Compute device ('cuda', 'mps', 'cpu'). Auto-detects if None.
        chunk_size: Batch size for distance computation to bound memory usage.

    Returns:
        Float32 codebook tensor of shape ``[n_codes, dim]`` on CPU.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    dev = torch.device(device)

    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((n_samples, dim), device=dev, generator=gen)
    centroids = x[:n_codes].clone()

    for _ in range(iters):
        c_norm2 = centroids.pow(2).sum(dim=1)
        c_t = centroids.t().contiguous()
        c_new = torch.zeros_like(centroids)
        counts = torch.zeros(n_codes, device=dev)

        for start in range(0, n_samples, chunk_size):
            sub = x[start : start + chunk_size]
            scores = 2.0 * (sub @ c_t) - c_norm2[None, :]
            idx = scores.argmax(dim=1)
            c_new.index_add_(0, idx, sub)
            counts.index_add_(0, idx, torch.ones(sub.size(0), device=dev))

        empty = counts < 1
        if empty.any():
            n_empty = int(empty.sum().item())
            repl = torch.randint(0, n_samples, (n_empty,), device=dev, generator=gen)
            c_new[empty] = x[repl]
            counts[empty] = 1.0

        centroids = c_new / counts[:, None]

    return centroids.cpu()


def build_standard_codebooks(
    keys: Iterable[str] = ("8d_256", "8d_1024", "4d_64", "8d_4096", "4d_256"),
    n_samples: int = 200_000,
    iters: int = 40,
    seed: int = 0,
    device: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Generate the standard TierVQ-MoE universal Gaussian codebook bundle."""
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        spec = CODEBOOK_PRESETS[k]
        out[k] = train_gaussian_vq(
            dim=spec.dim,
            n_codes=spec.n_codes,
            n_samples=n_samples,
            iters=iters,
            seed=seed,
            device=device,
        )
    return out
