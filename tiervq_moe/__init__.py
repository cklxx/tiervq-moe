"""TierVQ-MoE: Dual-Tier Hot-LRU + 1-Bit RMS-VQ Cold-Tier MoE Compression.

Core components:
- ``fwht_lastdim``: Orthonormal block-256 Fast Walsh-Hadamard Transform.
- ``CodebookSpec`` / ``train_gaussian_vq``: Universal spherical Gaussian VQ codebooks.
- ``encode_matrix_vq`` / ``decode_matrix_vq``: Hadamard VQ with Zero-Cost RMS Variance-Preserving Scaling.
- ``TieredMoELayer`` / ``LazyLRUCache``: Zero-skip, zero-stall Hot-LRU + RAM-resident Cold-VQ MoE execution.
- ``ZeroByteDistillAdapter`` / ``topk_logit_kl_loss``: Zero-byte End-to-End Logit-KL Self-Distillation primitives.
"""

from .hadamard import fwht_lastdim, fwht_2d
from .codebook import CODEBOOK_PRESETS, CodebookSpec, train_gaussian_vq, build_standard_codebooks
from .quantizer import (
    QuantizedMatrixVQ,
    QuantizedExpertVQ,
    encode_matrix_vq,
    decode_matrix_vq,
    pack_indices,
    unpack_indices,
    estimate_memory_footprint_gb,
)
from .tiered_moe import LazyLRUCache, ColdVQExpertBank, TieredMoERouterStats, TieredMoELayer
from .distill import SharedExpertLoRA, ZeroByteScalarSet, topk_logit_kl_loss

__all__ = [
    "fwht_lastdim",
    "fwht_2d",
    "CODEBOOK_PRESETS",
    "CodebookSpec",
    "train_gaussian_vq",
    "build_standard_codebooks",
    "QuantizedMatrixVQ",
    "QuantizedExpertVQ",
    "encode_matrix_vq",
    "decode_matrix_vq",
    "pack_indices",
    "unpack_indices",
    "estimate_memory_footprint_gb",
    "LazyLRUCache",
    "ColdVQExpertBank",
    "TieredMoERouterStats",
    "TieredMoELayer",
    "SharedExpertLoRA",
    "ZeroByteScalarSet",
    "topk_logit_kl_loss",
]

__version__ = "0.1.0"
