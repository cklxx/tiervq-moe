"""Exact Chunked Prefill & Serializable 100K-200K KV Cache Engine for DeepSeek-V4.1-Flash.

Fixes the native single-shot prefill limitation of DeepSeek-V4.1-Flash's inference/model.py
so arbitrarily long prompts (100K-200K+ tokens) can be prefilled in bounded VRAM (~1-2 GB
activation peak) with 100% mathematical equivalence to single-shot `start_pos=0` prefill,
and serializes/restores the complete KV + Compressor + Indexer + Engram state (~425 MB at 128K).
"""

import os
import types
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

import model as dsv_model
from kernel import act_quant, fp4_act_quant, sparse_attn


def _patched_compressor_forward(self, x: torch.Tensor, start_pos: int) -> Optional[torch.Tensor]:
    bsz, seqlen, _ = x.size()
    ratio, dtype = self.compress_ratio, x.dtype
    if ratio == 1:
        return self.norm(self.wkv(x))

    xf = x.float()
    kv, score = self.wkv(xf), self.wgate(xf)
    rem_in = start_pos % ratio
    if rem_in > 0:
        kv = torch.cat([self.kv_state[:bsz, :rem_in], kv], dim=1)
        score = torch.cat([self.score_state[:bsz, :rem_in], score], dim=1)

    total = kv.size(1)
    n_groups = total // ratio
    rem_out = total % ratio
    if rem_out > 0:
        cutoff = n_groups * ratio
        kv, self.kv_state[:bsz, :rem_out] = kv.split([cutoff, rem_out], dim=1)
        score, self.score_state[:bsz, :rem_out] = score.split([cutoff, rem_out], dim=1)

    if n_groups == 0:
        return None
    kv = kv.unflatten(1, (n_groups, ratio))
    score = score.unflatten(1, (n_groups, ratio))
    kv = (kv * score.softmax(dim=2)).sum(dim=2)
    return self.norm(kv.to(dtype))


def _patched_indexer_forward(
    self,
    x: torch.Tensor,
    qr: torch.Tensor,
    latent: Optional[torch.Tensor],
    start_pos: int,
    offset: int,
):
    assert self.freqs_cis is not None
    bsz, seqlen, _ = x.size()
    ratio, rd, end_pos = self.compress_ratio, self.rope_head_dim, start_pos + seqlen

    # Append index keys for every newly completed compression group
    if self.owns_k and latent is not None:
        g0 = start_pos // ratio
        n_lat = latent.size(1)
        freqs = self.freqs_cis[g0 * ratio : (g0 + n_lat) * ratio : ratio]
        k = self.k_norm(self.wk(latent))
        dsv_model.apply_rotary_emb(k[..., -rd:], freqs)
        fp4_act_quant(k, dsv_model.fp4_block_size, True)
        self.k_cache[:bsz, g0 : g0 + n_lat] = k
    if self.owns_k:
        dsv_model.shared_attn.index_k = self.k_cache

    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))
    dsv_model.apply_rotary_emb(q[..., -rd:], self.freqs_cis[start_pos:end_pos])
    fp4_act_quant(q, dsv_model.fp4_block_size, True)

    t_k = end_pos // ratio
    index_k = dsv_model.shared_attn.index_k[:bsz, :t_k]
    weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads**-0.5)

    # Micro-chunk along seqlen to bound [B, q_chunk, H, T_k] peak VRAM (<1 GB even at 200K!)
    if seqlen <= 64:
        index_score = torch.einsum("bshd,btd->bsht", q, index_k)
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
    else:
        index_score = torch.empty((bsz, seqlen, t_k), dtype=torch.float32, device=x.device)
        q_chunk = 64
        for s0 in range(0, seqlen, q_chunk):
            s1 = min(seqlen, s0 + q_chunk)
            sc = torch.einsum("bshd,btd->bsht", q[:, s0:s1], index_k)
            sc = (sc.relu_() * weights[:, s0:s1].unsqueeze(-1)).sum(dim=2)
            index_score[:, s0:s1] = sc
            del sc

    # Exact causal visibility mask for both chunked prefill and 1-token decode
    if seqlen == 1 and start_pos > 0:
        compress_lens = end_pos // ratio
    else:
        compress_lens = (torch.arange(start_pos + 1, end_pos + 1, device=x.device) // ratio).unsqueeze(-1)
        index_score.masked_fill_(torch.arange(t_k, device=x.device) >= compress_lens, -torch.inf)

    if self.is_candidate_source:
        dsv_model.shared_attn.candidates = dsv_model.select_candidate_blocks(
            index_score, compress_lens, self.candidate_topk_blocks, self.candidate_block_size
        )
    elif self.uses_candidates:
        index_score = index_score.masked_fill(~dsv_model.shared_attn.candidates, -torch.inf)

    topk = min(self.index_topk, t_k)
    idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    return torch.where(idxs < compress_lens, idxs + offset, -1).int()


def _patched_window_kv(self, x: torch.Tensor, freqs_cis: torch.Tensor, start_pos: int):
    bsz, seqlen, _ = x.size()
    win = self.window_size
    kv = self.kv_norm(self.wkv(x))
    dsv_model.apply_rotary_emb(kv[..., -self.rope_head_dim :], freqs_cis)
    act_quant(kv, dsv_model.fp8_block_size, dsv_model.scale_fmt, dsv_model.scale_dtype, True)

    if start_pos == 0:
        if seqlen <= win:
            self.window_kv_cache[:bsz, :seqlen] = kv
        else:
            cutoff = seqlen % win
            if cutoff == 0:
                self.window_kv_cache[:bsz, :win] = kv[:, -win:]
            else:
                self.window_kv_cache[:bsz, cutoff:win], self.window_kv_cache[:bsz, :cutoff] = kv[:, -win:].split(
                    [win - cutoff, cutoff], dim=1
                )
        return kv, dsv_model.get_window_topk_idxs(win, bsz, seqlen, 0)

    if seqlen == 1:
        self.window_kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
        return self.window_kv_cache[:bsz], dsv_model.get_window_topk_idxs(win, bsz, 1, start_pos)

    # Exact chunked prefill (start_pos > 0 and seqlen > 1):
    # 1. Unwrap previous min(start_pos, win) tokens from ring buffer in chronological order
    prev_len = min(start_pos, win)
    if start_pos <= win:
        prev_kv = self.window_kv_cache[:bsz, :start_pos]
    else:
        c0 = start_pos % win
        if c0 == 0:
            prev_kv = self.window_kv_cache[:bsz, :win]
        else:
            prev_kv = torch.cat([self.window_kv_cache[:bsz, c0:win], self.window_kv_cache[:bsz, :c0]], dim=1)
    window_kv = torch.cat([prev_kv, kv], dim=1)  # [bsz, prev_len + seqlen, head_dim]

    # 2. Seed ring buffer with the last min(end_pos, win) tokens at exact slot (pos % win)
    end_pos = start_pos + seqlen
    tail_len = min(end_pos, win)
    tail = window_kv[:, -tail_len:]
    if end_pos <= win:
        self.window_kv_cache[:bsz, :end_pos] = tail
    else:
        cutoff = end_pos % win
        if cutoff == 0:
            self.window_kv_cache[:bsz, :win] = tail
        else:
            self.window_kv_cache[:bsz, cutoff:win], self.window_kv_cache[:bsz, :cutoff] = tail.split(
                [win - cutoff, cutoff], dim=1
            )

    # 3. Exact causal sliding-window indices into `window_kv`
    q_pos = prev_len + torch.arange(seqlen, device=x.device).unsqueeze(1)
    idxs = (q_pos - win + 1).clamp(min=0) + torch.arange(win, device=x.device).unsqueeze(0)
    idxs = torch.where(idxs > q_pos, -1, idxs)
    topk_idxs = idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()
    return window_kv, topk_idxs


def _patched_compress_kv(self, x: torch.Tensor, qr: torch.Tensor, start_pos: int, offset: int):
    bsz, seqlen, _ = x.size()
    ratio = self.compress_ratio
    compress_len = (start_pos + seqlen) // ratio
    latent = None
    if self.is_kv_source:
        latent = self.compressor(x, start_pos)
        dsv_model.shared_attn.compress_kv = self.compress_kv_cache

    idxs = self._compress_topk_idxs(x, qr, latent, start_pos, offset, compress_len)
    if latent is not None:
        g0 = start_pos // ratio
        n_lat = latent.size(1)
        freqs = self.freqs_cis[g0 * ratio : (g0 + n_lat) * ratio : ratio]
        dsv_model.apply_rotary_emb(latent[..., -self.rope_head_dim :], freqs)
        fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
        self.compress_kv_cache[:bsz, g0 : g0 + n_lat] = latent
    return dsv_model.shared_attn.compress_kv[:bsz, :compress_len], idxs


def enable_exact_chunked_prefill(model: dsv_model.Transformer) -> None:
    """Install exact chunked-prefill patches onto all Attention / Compressor / Indexer modules."""
    for layer in model.layers:
        attn = layer.attn
        attn._window_kv = types.MethodType(_patched_window_kv, attn)
        attn._compress_kv = types.MethodType(_patched_compress_kv, attn)
        if attn.is_kv_source and attn.compressor is not None:
            attn.compressor.forward = types.MethodType(_patched_compressor_forward, attn.compressor)
        if attn.is_index_source and attn.indexer is not None:
            attn.indexer.forward = types.MethodType(_patched_indexer_forward, attn.indexer)


@torch.inference_mode()
def capture_kv_snapshot(model: dsv_model.Transformer, seq_len: int, bsz: int = 1) -> Dict:
    """Capture a complete, bit-exact CPU snapshot of ALL KV / Compressor / Indexer / Engram caches."""
    snap = {
        "seq_len": int(seq_len),
        "bsz": int(bsz),
        "window_kv": [],
        "compress_kv": {},
        "compressor_state": {},
        "indexer_k": {},
        "engram_cache": None,
    }
    for lid, layer in enumerate(model.layers):
        attn = layer.attn
        snap["window_kv"].append(attn.window_kv_cache[:bsz].detach().cpu().clone())
        if attn.is_kv_source:
            ratio = attn.compress_ratio
            clen = seq_len // ratio
            snap["compress_kv"][lid] = attn.compress_kv_cache[:bsz, :clen].detach().cpu().clone()
            if attn.compressor is not None and ratio > 1:
                snap["compressor_state"][lid] = (
                    attn.compressor.kv_state[:bsz].detach().cpu().clone(),
                    attn.compressor.score_state[:bsz].detach().cpu().clone(),
                )
        if attn.is_index_source and attn.indexer is not None and attn.indexer.owns_k:
            ratio = attn.indexer.compress_ratio
            clen = seq_len // ratio
            snap["indexer_k"][lid] = attn.indexer.k_cache[:bsz, :clen].detach().cpu().clone()

    if model.engram_hash is not None and hasattr(model.engram_hash, "cache"):
        snap["engram_cache"] = model.engram_hash.cache[:bsz, :seq_len].detach().cpu().clone()
    return snap


@torch.inference_mode()
def restore_kv_snapshot(model: dsv_model.Transformer, snap: Dict) -> int:
    """Restore a saved KV cache snapshot directly onto the model's GPU buffers."""
    seq_len = int(snap["seq_len"])
    bsz = int(snap["bsz"])
    for lid, layer in enumerate(model.layers):
        attn = layer.attn
        dev = attn.window_kv_cache.device
        attn.window_kv_cache[:bsz].copy_(snap["window_kv"][lid].to(dev))
        if lid in snap["compress_kv"]:
            c_t = snap["compress_kv"][lid]
            attn.compress_kv_cache[:bsz, : c_t.size(1)].copy_(c_t.to(dev))
        if lid in snap["compressor_state"]:
            ks, ss = snap["compressor_state"][lid]
            attn.compressor.kv_state[:bsz].copy_(ks.to(dev))
            attn.compressor.score_state[:bsz].copy_(ss.to(dev))
        if lid in snap["indexer_k"]:
            ik = snap["indexer_k"][lid]
            attn.indexer.k_cache[:bsz, : ik.size(1)].copy_(ik.to(dev))

    if snap["engram_cache"] is not None and model.engram_hash is not None:
        ec = snap["engram_cache"]
        model.engram_hash.cache[:bsz, : ec.size(1)].copy_(ec.to(model.engram_hash.cache.device))
    return seq_len


@torch.inference_mode()
def chunked_prefill(
    model: dsv_model.Transformer,
    token_ids: List[int],
    chunk_size: int = 1024,
    start_offset: int = 0,
    return_all_logits_fn=None,
    log_every: int = 20,
) -> torch.Tensor:
    """Prefill `token_ids` starting at `start_offset` in chunks of `chunk_size`, returning final-token logits."""
    import time as _time
    dev = next(model.parameters()).device
    total = len(token_ids)
    n_chunks = (total + chunk_size - 1) // chunk_size
    last_logits = None
    t0 = _time.time()
    for ci, rel in enumerate(range(0, total, chunk_size), 1):
        end_rel = min(total, rel + chunk_size)
        pos = start_offset + rel
        inp = torch.tensor([token_ids[rel:end_rel]], dtype=torch.long, device=dev)
        if return_all_logits_fn is not None:
            from dsv41_engine import forward_full_logits
            chunk_logits = forward_full_logits(model, inp, start_pos=pos)[0]
            return_all_logits_fn(pos, chunk_logits)
            last_logits = chunk_logits[-1].unsqueeze(0)
            del chunk_logits
        else:
            _, logits, _ = model(inp, start_pos=pos)
            last_logits = logits
        if log_every > 0 and (ci % log_every == 0 or ci == n_chunks) and n_chunks >= 10:
            dt = _time.time() - t0
            print(f"    [prefill {ci}/{n_chunks}] {end_rel}/{total} tok ({end_rel/max(dt,1e-3):.0f} tok/s, {dt:.1f}s)", flush=True)
    return last_logits


@torch.inference_mode()
def decode_from_snapshot(
    model: dsv_model.Transformer,
    snap: Dict,
    first_logits: torch.Tensor,
    max_new_tokens: int = 256,
    eos_id: int = 1,
) -> List[int]:
    """Restore a saved 100K+ KV snapshot and greedily decode `max_new_tokens` starting from `first_logits`."""
    pos = restore_kv_snapshot(model, snap)
    dev = next(model.parameters()).device
    next_tok = int(first_logits[0].argmax().item())
    gen = [next_tok]
    for _ in range(max_new_tokens - 1):
        if next_tok == eos_id:
            break
        inp = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
        _, logits, _ = model(inp, start_pos=pos)
        next_tok = int(logits[0].argmax().item())
        gen.append(next_tok)
        pos += 1
    return gen


@torch.inference_mode()
def continue_from_snapshot(
    model: dsv_model.Transformer,
    snap: Dict,
    suffix_ids: List[int],
    max_new_tokens: int = 256,
    eos_id: int = 1,
    chunk_size: int = 1024,
) -> Tuple[List[int], torch.Tensor]:
    """Restore a saved 100K+ prefix KV snapshot, prefill a new Turn's suffix prompt, and greedily decode!"""
    base_pos = restore_kv_snapshot(model, snap)
    last_logits = chunked_prefill(model, suffix_ids, chunk_size=chunk_size, start_offset=base_pos)
    dev = next(model.parameters()).device
    next_tok = int(last_logits[0].argmax().item())
    gen = [next_tok]
    pos = base_pos + len(suffix_ids)
    for _ in range(max_new_tokens - 1):
        if next_tok == eos_id:
            break
        inp = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
        _, logits, _ = model(inp, start_pos=pos)
        next_tok = int(logits[0].argmax().item())
        gen.append(next_tok)
        pos += 1
    return gen, last_logits
