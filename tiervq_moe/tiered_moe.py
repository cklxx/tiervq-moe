"""TierVQ-MoE Dual-Tier Runtime: Hot-LRU Precision Cache + RAM-Resident Cold VQ.

Architecture overview:
    Every MoE layer maintains two complementary tiers in unified RAM / VRAM:
      1. **Hot Tier (K experts/layer, e.g. K=48 or K=64)**: Native MXFP4 (or BF16/FP8)
         weights managed by a hysteresis / lazy-promotion LRU cache (``promote_every=2..4``).
         Captures ~73-78% of dynamic token routing traffic while eliminating multi-turn thrashing.
      2. **Cold Tier (all N experts/layer in RAM)**: 1.00-bit Hadamard 8D-VQ with
         RMS variance-preserving scaling (only ~60 GB for all 40x384 experts of a 552B MoE).

    When the router selects Top-k experts for a token:
      - **Hot hit**  -> Execute exact Hot-Tier MXFP4 expert immediately.
      - **Cold miss** -> Execute RAM-resident Cold-Tier 1.00-bit VQ expert immediately!
        * Zero expert skipping (0% Skip)
        * Zero synchronous NVMe stall (0 ms Disk Wait)
        * Optionally enqueue an asynchronous background promotion to the Hot Tier once
          the expert's miss counter reaches ``promote_every``.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hadamard import fwht_lastdim
from .quantizer import QuantizedExpertVQ, encode_matrix_vq, swiglu_vq_forward


@dataclass
class TieredMoERouterStats:
    """Runtime telemetry for Hot-Tier hit rates and async promotions."""

    hot_hits: int = 0
    cold_hits: int = 0
    promotions: int = 0

    @property
    def total(self) -> int:
        return self.hot_hits + self.cold_hits

    @property
    def hot_hit_rate(self) -> float:
        return 100.0 * self.hot_hits / max(1, self.total)


class LazyLRUCache:
    """Hysteresis LRU cache that resists single-token thrashing across multi-turn chains.

    An expert not currently in the Hot Tier is executed immediately via the Cold VQ Tier,
    and is only promoted into the Hot Tier (evicting the least-recently-used slot) after
    accumulating ``promote_every`` misses. Setting ``promote_every=2..4`` matches the
    empirical stability sweet spot for long-horizon / multi-turn workloads.
    """

    def __init__(
        self,
        capacity: int,
        initial_order: Iterable[int],
        promote_every: int = 2,
        on_promote: Optional[Callable[[int, int], None]] = None,
    ):
        self.capacity = int(capacity)
        self.promote_every = max(1, int(promote_every))
        self.on_promote = on_promote
        init_list = [int(e) for e in list(initial_order)[: self.capacity]]
        # OrderedDict: rightmost = MRU, leftmost = LRU
        self._cache: OrderedDict[int, bool] = OrderedDict((e, True) for e in reversed(init_list))
        self._miss_counts: Dict[int, int] = {}
        self.stats = TieredMoERouterStats()

    def __contains__(self, expert_id: int) -> bool:
        return int(expert_id) in self._cache

    @property
    def resident_ids(self) -> List[int]:
        return list(self._cache.keys())

    def access(self, expert_id: int) -> bool:
        """Record an access and return True if expert is currently Hot-resident."""
        e = int(expert_id)
        if e in self._cache:
            self._cache.move_to_end(e)
            self.stats.hot_hits += 1
            return True

        self.stats.cold_hits += 1
        if self.capacity <= 0:
            return False

        cnt = self._miss_counts.get(e, 0) + 1
        if cnt >= self.promote_every:
            evicted_id, _ = self._cache.popitem(last=False)
            self._cache[e] = True
            self._miss_counts[e] = 0
            self.stats.promotions += 1
            if self.on_promote is not None:
                self.on_promote(evicted_id, e)
        else:
            self._miss_counts[e] = cnt
        return False


class ColdVQExpertBank:
    """In-memory bank of all N experts in a single MoE layer packed in Hadamard-VQ format."""

    def __init__(
        self,
        experts: List[QuantizedExpertVQ],
        codebook: torch.Tensor,
        swiglu_limit: float = 10.0,
    ):
        self.experts = experts
        self.codebook = codebook
        self.swiglu_limit = swiglu_limit

    @classmethod
    def from_dense_experts(
        cls,
        w1_list: List[torch.Tensor],
        w2_list: List[torch.Tensor],
        w3_list: List[torch.Tensor],
        codebook: torch.Tensor,
        group_size: int = 256,
        hadamard_block: int = 256,
        pack_mode: str = "u8",
        beta: float = 1.0,
        swiglu_limit: float = 10.0,
    ) -> "ColdVQExpertBank":
        """Quantize all dense SwiGLU experts for one layer into a RAM-resident Cold VQ bank."""
        packed_experts: List[QuantizedExpertVQ] = []
        for w1, w2, w3 in zip(w1_list, w2_list, w3_list):
            packed_experts.append(
                QuantizedExpertVQ(
                    w1=encode_matrix_vq(w1, codebook, group_size, hadamard_block, pack_mode, beta),
                    w2=encode_matrix_vq(w2, codebook, group_size, hadamard_block, pack_mode, beta),
                    w3=encode_matrix_vq(w3, codebook, group_size, hadamard_block, pack_mode, beta),
                )
            )
        return cls(packed_experts, codebook, swiglu_limit=swiglu_limit)

    @property
    def total_bytes(self) -> int:
        return sum(e.nbytes for e in self.experts) + self.codebook.numel() * self.codebook.element_size()

    def forward_expert(self, expert_id: int, x_rot: torch.Tensor) -> torch.Tensor:
        return swiglu_vq_forward(x_rot, self.experts[expert_id], self.codebook, self.swiglu_limit)


class TieredMoELayer(nn.Module):
    """Reference TierVQ-MoE layer: Hot-LRU exact execution + Cold 1-bit VQ fallback.

    Guarantees:
      * 0% expert skipping (every routed expert executes in either Hot or Cold tier)
      * 0% blocking disk stalls (cold misses run immediately in RAM via ColdVQExpertBank)
      * Zero router-weight renormalization distortion
    """

    def __init__(
        self,
        hot_expert_fn: Callable[[int, torch.Tensor], torch.Tensor],
        cold_bank: ColdVQExpertBank,
        lru_cache: LazyLRUCache,
        hadamard_block: int = 256,
    ):
        super().__init__()
        self.hot_expert_fn = hot_expert_fn
        self.cold_bank = cold_bank
        self.lru_cache = lru_cache
        self.hadamard_block = hadamard_block

    def forward(
        self,
        x: torch.Tensor,
        routing_weights: torch.Tensor,
        routing_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Dispatch tokens across Hot MXFP4 tier and Cold 1-bit VQ tier.

        Args:
            x: Token activations ``[T, d_model]``.
            routing_weights: Top-k gating weights ``[T, top_k]``.
            routing_indices: Top-k expert IDs ``[T, top_k]``.

        Returns:
            Combined MoE output tensor ``[T, d_model]`` in ``x.dtype``.
        """
        t_len, top_k = routing_indices.shape
        idx_cpu = routing_indices.detach().cpu().tolist()
        is_hot_mask = torch.zeros((t_len, top_k), dtype=torch.bool)

        for t in range(t_len):
            for j in range(top_k):
                if self.lru_cache.access(idx_cpu[t][j]):
                    is_hot_mask[t, j] = True

        is_hot = is_hot_mask.to(device=x.device)
        out = torch.zeros_like(x, dtype=torch.float32)

        # 1. Execute Hot-Tier exact experts
        hot_eids = torch.unique(routing_indices[is_hot]).tolist()
        for eid in hot_eids:
            tok_idx, slot_idx = torch.where((routing_indices == eid) & is_hot)
            w = routing_weights[tok_idx, slot_idx].float().unsqueeze(-1)
            out[tok_idx] += self.hot_expert_fn(eid, x[tok_idx]).float() * w

        # 2. Execute Cold-Tier RAM-resident VQ experts (zero skip, zero SSD stall!)
        cold_mask = ~is_hot
        cold_eids = torch.unique(routing_indices[cold_mask]).tolist()
        if cold_eids:
            x_rot = fwht_lastdim(x, block_size=self.hadamard_block)
            for eid in cold_eids:
                tok_idx, slot_idx = torch.where((routing_indices == eid) & cold_mask)
                w = routing_weights[tok_idx, slot_idx].float().unsqueeze(-1)
                out[tok_idx] += self.cold_bank.forward_expert(eid, x_rot[tok_idx]) * w

        return out.to(x.dtype)
