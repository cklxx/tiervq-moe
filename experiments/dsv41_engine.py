import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from common_config import (
    MODEL_DIR as _CFG_MODEL_DIR,
    WORK_DIR as _CFG_WORK_DIR,
    GSM8K_DIR as _CFG_GSM8K_DIR,
    CKPT_DIR as _CFG_CKPT_DIR,
    EVAL_STEP4_DIR as _CFG_EVAL4,
    EVAL_STEP5_DIR as _CFG_EVAL5,
    EVAL_STEP6_DIR as _CFG_EVAL6,
    CODEBOOKS_PATH as _CFG_CB,
    ROUTING_STATS_PATH as _CFG_RSTATS,
    WIKITEXT_CAL_PATH as _CFG_WIKI_CAL,
    WIKITEXT_VAL_PATH as _CFG_WIKI_VAL,
    MMLU_1000_PATH as _CFG_MMLU,
    GSM8K_TRAIN_PATH as _CFG_GSM_TR,
    GSM8K_VAL_PATH as _CFG_GSM_VAL,
)

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import safe_open
from transformers import AutoTokenizer

MODEL_DIR = _CFG_MODEL_DIR
INFER_DIR = os.path.join(MODEL_DIR, "inference")
if INFER_DIR not in sys.path:
    sys.path.insert(0, INFER_DIR)

import model as dsv_model
from kernel import act_quant, fp4_gemm

FP4_TABLE_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_fp4_gpu(w_fp4: torch.Tensor, scale_e8m0: torch.Tensor, fp4_table_gpu: torch.Tensor) -> torch.Tensor:
    w_u8 = w_fp4.view(torch.uint8)
    s = scale_e8m0.float()
    out_dim, half_in = w_u8.shape
    low = (w_u8 & 0x0F).long()
    high = ((w_u8 >> 4) & 0x0F).long()
    vals = torch.stack([fp4_table_gpu[low], fp4_table_gpu[high]], dim=-1).reshape(out_dim, half_in * 2)
    return vals * s.repeat_interleave(32, dim=-1)


def dequant_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_bs = weight.size(0) // scale.size(0)
    in_bs = weight.size(1) // scale.size(1)
    w = (
        weight.unflatten(0, (-1, out_bs)).unflatten(-1, (-1, in_bs)).float()
        * scale[:, None, :, None].float()
    )
    return w.flatten(2, 3).flatten(0, 1).bfloat16()


class CpuMmapEngramEmbedding(nn.Module):
    """Exact Engram lookup directly from CPU-mmap safetensors tensor (zero GPU VRAM)."""

    def __init__(self, weight_cpu: torch.Tensor, scale_cpu: torch.Tensor, block_size: int = 32):
        super().__init__()
        self.weight_cpu = weight_cpu
        self.scale_cpu = scale_cpu
        self.block_size = block_size

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        dev = indices.device
        idx_cpu = indices.cpu()
        vals = F.embedding(idx_cpu, self.weight_cpu)
        scales = F.embedding(idx_cpu, self.scale_cpu)
        vals = vals.float().unflatten(-1, (-1, self.block_size)) * scales.float().unsqueeze(-1)
        return vals.flatten(-2).to(torch.bfloat16).to(dev, non_blocking=True)


def _run_fp4_expert_on_device(x_sub, w_sub, w1_w, w1_s, w2_w, w2_s, w3_w, w3_s, swiglu_limit=10.0):
    x_q, x_s = act_quant(x_sub, 32, "ue8m0", torch.float8_e8m0fnu)
    gate = fp4_gemm(x_q, x_s, w1_w, w1_s, torch.float8_e8m0fnu, act_block_size=32).float()
    up = fp4_gemm(x_q, x_s, w3_w, w3_s, torch.float8_e8m0fnu, act_block_size=32).float()
    if swiglu_limit > 0:
        up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)
        gate = torch.clamp(gate, max=swiglu_limit)
    h = (F.silu(gate) * up * w_sub).to(x_sub.dtype)
    h_q, h_s = act_quant(h, 32, "ue8m0", torch.float8_e8m0fnu)
    return fp4_gemm(h_q, h_s, w2_w, w2_s, torch.float8_e8m0fnu, act_block_size=32).float()


class LayerExpertBank:
    """Holds all 384 MXFP4 experts for one layer across GPU0/GPU1/CPU with priority GPU placement."""

    def __init__(self, layer_id: int, w1_w, w1_s, w2_w, w2_s, w3_w, w3_s, dev0="cuda:0", dev1=None, gpu0_cap=80, gpu1_cap=112, priority_order=None):
        self.layer_id = layer_id
        self.dev0 = torch.device(dev0)
        self.dev1 = torch.device(dev1) if dev1 is not None else None
        self.w1_w_cpu = w1_w
        self.w1_s_cpu = w1_s
        self.w2_w_cpu = w2_w
        self.w2_s_cpu = w2_s
        self.w3_w_cpu = w3_w
        self.w3_s_cpu = w3_s

        order = list(range(384)) if priority_order is None else [int(x) for x in priority_order]
        self.n_gpu0 = min(gpu0_cap, 384)
        self.n_gpu1 = min(gpu1_cap, 384 - self.n_gpu0) if self.dev1 is not None else 0
        self.g0_ids = order[: self.n_gpu0]
        self.g1_ids = order[self.n_gpu0 : self.n_gpu0 + self.n_gpu1]
        self.g0_slot = {e: i for i, e in enumerate(self.g0_ids)}
        self.g1_slot = {e: i for i, e in enumerate(self.g1_ids)}

        idx0 = torch.tensor(self.g0_ids, dtype=torch.long, device="cpu")
        self.w1_w_g0 = w1_w.view(torch.uint8)[idx0].view(torch.float4_e2m1fn_x2).to(self.dev0) if self.n_gpu0 > 0 else None
        self.w1_s_g0 = w1_s[idx0].to(self.dev0) if self.n_gpu0 > 0 else None
        self.w2_w_g0 = w2_w.view(torch.uint8)[idx0].view(torch.float4_e2m1fn_x2).to(self.dev0) if self.n_gpu0 > 0 else None
        self.w2_s_g0 = w2_s[idx0].to(self.dev0) if self.n_gpu0 > 0 else None
        self.w3_w_g0 = w3_w.view(torch.uint8)[idx0].view(torch.float4_e2m1fn_x2).to(self.dev0) if self.n_gpu0 > 0 else None
        self.w3_s_g0 = w3_s[idx0].to(self.dev0) if self.n_gpu0 > 0 else None

        if self.n_gpu1 > 0:
            idx1 = torch.tensor(self.g1_ids, dtype=torch.long, device="cpu")
            self.w1_w_g1 = w1_w.view(torch.uint8)[idx1].view(torch.float4_e2m1fn_x2).to(self.dev1)
            self.w1_s_g1 = w1_s[idx1].to(self.dev1)
            self.w2_w_g1 = w2_w.view(torch.uint8)[idx1].view(torch.float4_e2m1fn_x2).to(self.dev1)
            self.w2_s_g1 = w2_s[idx1].to(self.dev1)
            self.w3_w_g1 = w3_w.view(torch.uint8)[idx1].view(torch.float4_e2m1fn_x2).to(self.dev1)
            self.w3_s_g1 = w3_s[idx1].to(self.dev1)
        else:
            self.w1_w_g1 = None

        self._buf_w1_w = torch.empty((2304, 2560), dtype=torch.float4_e2m1fn_x2, device=self.dev0)
        self._buf_w1_s = torch.empty((2304, 160), dtype=torch.float8_e8m0fnu, device=self.dev0)
        self._buf_w2_w = torch.empty((5120, 1152), dtype=torch.float4_e2m1fn_x2, device=self.dev0)
        self._buf_w2_s = torch.empty((5120, 72), dtype=torch.float8_e8m0fnu, device=self.dev0)
        self._buf_w3_w = torch.empty((2304, 2560), dtype=torch.float4_e2m1fn_x2, device=self.dev0)
        self._buf_w3_s = torch.empty((2304, 160), dtype=torch.float8_e8m0fnu, device=self.dev0)

    def get_expert_fp4_on_dev0(self, eid: int):
        s0 = self.g0_slot.get(eid)
        if s0 is not None:
            return (
                self.w1_w_g0[s0], self.w1_s_g0[s0],
                self.w2_w_g0[s0], self.w2_s_g0[s0],
                self.w3_w_g0[s0], self.w3_s_g0[s0],
            )
        s1 = self.g1_slot.get(eid)
        if s1 is not None:
            self._buf_w1_w.copy_(self.w1_w_g1[s1], non_blocking=False)
            self._buf_w1_s.copy_(self.w1_s_g1[s1], non_blocking=False)
            self._buf_w2_w.copy_(self.w2_w_g1[s1], non_blocking=False)
            self._buf_w2_s.copy_(self.w2_s_g1[s1], non_blocking=False)
            self._buf_w3_w.copy_(self.w3_w_g1[s1], non_blocking=False)
            self._buf_w3_s.copy_(self.w3_s_g1[s1], non_blocking=False)
        else:
            self._buf_w1_w.copy_(self.w1_w_cpu[eid], non_blocking=False)
            self._buf_w1_s.copy_(self.w1_s_cpu[eid], non_blocking=False)
            self._buf_w2_w.copy_(self.w2_w_cpu[eid], non_blocking=False)
            self._buf_w2_s.copy_(self.w2_s_cpu[eid], non_blocking=False)
            self._buf_w3_w.copy_(self.w3_w_cpu[eid], non_blocking=False)
            self._buf_w3_s.copy_(self.w3_s_cpu[eid], non_blocking=False)
        return (
            self._buf_w1_w, self._buf_w1_s,
            self._buf_w2_w, self._buf_w2_s,
            self._buf_w3_w, self._buf_w3_s,
        )

    def run_exact_expert(self, eid: int, x_sub: torch.Tensor, w_sub: torch.Tensor, swiglu_limit: float = 10.0) -> torch.Tensor:
        s0 = self.g0_slot.get(eid)
        if s0 is not None:
            return _run_fp4_expert_on_device(
                x_sub, w_sub,
                self.w1_w_g0[s0], self.w1_s_g0[s0],
                self.w2_w_g0[s0], self.w2_s_g0[s0],
                self.w3_w_g0[s0], self.w3_s_g0[s0],
                swiglu_limit,
            )
        s1 = self.g1_slot.get(eid)
        if s1 is not None:
            with torch.cuda.device(self.dev1):
                out1 = _run_fp4_expert_on_device(
                    x_sub.to(self.dev1), w_sub.to(self.dev1),
                    self.w1_w_g1[s1], self.w1_s_g1[s1],
                    self.w2_w_g1[s1], self.w2_s_g1[s1],
                    self.w3_w_g1[s1], self.w3_s_g1[s1],
                    swiglu_limit,
                )
            return out1.to(self.dev0)
        w1_w, w1_s, w2_w, w2_s, w3_w, w3_s = self.get_expert_fp4_on_dev0(eid)
        return _run_fp4_expert_on_device(x_sub, w_sub, w1_w, w1_s, w2_w, w2_s, w3_w, w3_s, swiglu_limit)


class PluggableMoE(nn.Module):
    """Drop-in replacement for dsv_model.MoE using LayerExpertBank + pluggable compression hook."""

    def __init__(self, orig_moe: dsv_model.MoE, bank: LayerExpertBank, swiglu_limit: float = 10.0):
        super().__init__()
        self.layer_id = orig_moe.layer_id
        self.dim = orig_moe.dim
        self.n_routed_experts = orig_moe.n_routed_experts
        self.n_activated_experts = orig_moe.n_activated_experts
        self.gate = orig_moe.gate
        self.shared_experts = orig_moe.shared_experts
        self.bank = bank
        self.swiglu_limit = swiglu_limit
        self.custom_forward: Optional[Callable] = None
        self.recorder: Optional[Callable] = None

    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        shape = x.size()
        x2d = x.view(-1, self.dim)
        weights, indices = self.gate(x2d, None if image_mask is None else image_mask.flatten())

        if self.recorder is not None:
            self.recorder(self.layer_id, x2d, weights, indices)

        if self.custom_forward is not None:
            y = self.custom_forward(self, x2d, weights, indices)
        else:
            y = torch.zeros_like(x2d, dtype=torch.float32)
            uniq = torch.unique(indices).tolist()
            for eid in uniq:
                idx, top = torch.where(indices == eid)
                y[idx] += self.bank.run_exact_expert(eid, x2d[idx], weights[idx, top, None], self.swiglu_limit)

        y += self.shared_experts(x2d)
        return y.type_as(x).view(shape)


def load_dsv41_engine(
    model_dir: str = MODEL_DIR,
    max_batch_size: int = 8,
    max_seq_len: int = 8192,
    gpu0_experts_per_layer: int = 80,
    gpu1_experts_per_layer: int = 112,
    use_engram: bool = True,
    dev0: str = "cuda:0",
    dev1: Optional[str] = "cuda:1",
    expert_priority_orders: Optional[List[List[int]]] = None,
):
    t_start = time.time()
    torch.cuda.set_device(dev0)
    torch.set_default_dtype(torch.bfloat16)

    with open(os.path.join(model_dir, "inference", "config.json")) as f:
        cfg = json.load(f)
    cfg["vision_n_layers"] = 0
    cfg["n_mtp_layers"] = 0
    cfg["dspark_block_size"] = 0
    cfg["max_batch_size"] = max_batch_size
    cfg["max_seq_len"] = max_seq_len
    cfg["temperature"] = 0.0
    if not use_engram:
        cfg["engram_layer_ids"] = []
        cfg["engram_num_embeddings"] = []

    args = dsv_model.ModelArgs(**cfg)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    with torch.device("meta"):
        model = dsv_model.Transformer(args, tokenizer=tokenizer)
    model.engram_hash = None

    for layer in model.layers:
        layer.ffn.experts = nn.ModuleList([])

    engram_handles = []
    if use_engram:
        for lid, sh in [(1, "model-00047-of-00048.safetensors"), (14, "model-00048-of-00048.safetensors")]:
            h = safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu")
            engram_handles.append(h)
            w_cpu = h.get_tensor(f"layers.{lid}.engram.embed.weight")
            s_cpu = h.get_tensor(f"layers.{lid}.engram.embed.scale")
            model.layers[lid].engram.embed = CpuMmapEngramEmbedding(w_cpu, s_cpu, block_size=32)

    dsv_model.precompute_freqs_cis.cache_clear()
    model.to_empty(device=dev0)
    if use_engram and model.engram_layout is not None:
        model.engram_hash = dsv_model.NgramHashState(args, model.engram_layout, tokenizer).to(dev0)

    for layer in model.layers:
        attn = layer.attn
        attn.window_kv_cache = torch.zeros(args.max_batch_size, args.window_size, attn.head_dim, device=dev0, dtype=torch.bfloat16)
        if attn.is_kv_source:
            attn.compress_kv_cache = torch.zeros(args.max_batch_size, args.max_seq_len // attn.compress_ratio, attn.head_dim, device=dev0, dtype=torch.bfloat16)
            if attn.compressor is not None and attn.compressor.compress_ratio > 1:
                c = attn.compressor
                c.kv_state = torch.zeros(args.max_batch_size, c.compress_ratio, c.head_dim, device=dev0, dtype=torch.float32)
                c.score_state = torch.full((args.max_batch_size, c.compress_ratio, c.head_dim), -torch.inf, device=dev0, dtype=torch.float32)
        if attn.is_index_source and attn.indexer is not None:
            ix = attn.indexer
            if ix.owns_k:
                ix.k_cache = torch.zeros(args.max_batch_size, args.max_seq_len // ix.compress_ratio, ix.index_head_dim, device=dev0, dtype=torch.bfloat16)
        if attn.compress_ratio:
            orig_sl, r_theta = args.original_seq_len, args.compress_rope_theta
        else:
            orig_sl, r_theta = 0, args.rope_theta
        attn.freqs_cis = dsv_model.precompute_freqs_cis(
            attn.rope_head_dim, args.max_seq_len, orig_sl, r_theta, args.rope_factor, args.beta_fast, args.beta_slow
        ).to(dev0)
        if attn.is_index_source and attn.indexer is not None:
            attn.indexer.freqs_cis = attn.freqs_cis

    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]

    shard_to_keys: Dict[str, List[str]] = {}
    for k, sh in wm.items():
        if k.startswith("vision.") or k.startswith("aligner.") or k.startswith("mtp.") or k.startswith("image_"):
            continue
        if ".ffn.experts." in k or ".engram.embed." in k:
            continue
        shard_to_keys.setdefault(sh, []).append(k)

    param_map = dict(model.named_parameters())
    loaded_keys = set()
    for sh, keys in sorted(shard_to_keys.items()):
        with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as f:
            for k in keys:
                if k.endswith("wo_a.scale"):
                    continue
                if k.endswith("wo_a.weight"):
                    w = f.get_tensor(k)
                    s = f.get_tensor(k.replace("weight", "scale"))
                    param_map[k].data.copy_(dequant_wo_a(w, s).to(dev0))
                    loaded_keys.add(k)
                    continue
                if k not in param_map:
                    continue
                param_map[k].data.copy_(f.get_tensor(k).to(dev0))
                loaded_keys.add(k)

    missing = set(param_map.keys()) - loaded_keys
    assert not missing, f"UNINITIALIZED PARAMS: {sorted(missing)[:20]}"

    for mod in model.modules():
        if isinstance(mod, dsv_model.Linear) and mod.scale is not None:
            mod.weight.scale = mod.scale

    print(f"[dsv41_engine] Loaded ALL {len(loaded_keys)} non-expert params (0 missing!) on {dev0} in {time.time()-t_start:.1f}s (VRAM0: {torch.cuda.memory_allocated(dev0)/1e9:.2f} GB)", flush=True)

    t_exp = time.time()
    layer_shards = {lid: wm[f"layers.{lid}.ffn.experts.0.w1.weight"] for lid in range(40)}

    def load_one_layer_experts(lid: int):
        sh = layer_shards[lid]
        w1_w = torch.empty((384, 2304, 2560), dtype=torch.float4_e2m1fn_x2, device="cpu")
        w1_s = torch.empty((384, 2304, 160), dtype=torch.float8_e8m0fnu, device="cpu")
        w2_w = torch.empty((384, 5120, 1152), dtype=torch.float4_e2m1fn_x2, device="cpu")
        w2_s = torch.empty((384, 5120, 72), dtype=torch.float8_e8m0fnu, device="cpu")
        w3_w = torch.empty((384, 2304, 2560), dtype=torch.float4_e2m1fn_x2, device="cpu")
        w3_s = torch.empty((384, 2304, 160), dtype=torch.float8_e8m0fnu, device="cpu")
        with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as f:
            for e in range(384):
                p = f"layers.{lid}.ffn.experts.{e}."
                w1_w[e] = f.get_tensor(p + "w1.weight").view(torch.float4_e2m1fn_x2)
                w1_s[e] = f.get_tensor(p + "w1.scale")
                w2_w[e] = f.get_tensor(p + "w2.weight").view(torch.float4_e2m1fn_x2)
                w2_s[e] = f.get_tensor(p + "w2.scale")
                w3_w[e] = f.get_tensor(p + "w3.weight").view(torch.float4_e2m1fn_x2)
                w3_s[e] = f.get_tensor(p + "w3.scale")
        return lid, w1_w, w1_s, w2_w, w2_s, w3_w, w3_s

    banks: List[LayerExpertBank] = [None] * 40
    with ThreadPoolExecutor(max_workers=12) as ex:
        for lid, w1_w, w1_s, w2_w, w2_s, w3_w, w3_s in ex.map(load_one_layer_experts, range(40)):
            banks[lid] = LayerExpertBank(
                lid, w1_w, w1_s, w2_w, w2_s, w3_w, w3_s,
                dev0=dev0, dev1=dev1,
                gpu0_cap=gpu0_experts_per_layer,
                gpu1_cap=gpu1_experts_per_layer,
                priority_order=None if expert_priority_orders is None else expert_priority_orders[lid],
            )
            model.layers[lid].ffn = PluggableMoE(model.layers[lid].ffn, banks[lid], args.swiglu_limit)
            if (lid + 1) % 10 == 0:
                v0 = torch.cuda.memory_allocated(dev0) / 1e9
                v1 = torch.cuda.memory_allocated(dev1) / 1e9 if dev1 else 0.0
                print(f"[dsv41_engine] Loaded layers 0..{lid} ({time.time()-t_exp:.1f}s) | VRAM0={v0:.1f}GB VRAM1={v1:.1f}GB", flush=True)

    model._engram_handles = engram_handles
    model._banks = banks
    model.eval()
    torch.set_default_device(dev0)
    return model, tokenizer, args


def reset_kv_cache(model: dsv_model.Transformer):
    for layer in model.layers:
        attn = layer.attn
        attn.window_kv_cache.zero_()
        if attn.is_kv_source:
            attn.compress_kv_cache.zero_()
            if attn.compressor is not None and attn.compressor.compress_ratio > 1:
                attn.compressor.kv_state.zero_()
                attn.compressor.score_state.fill_(-torch.inf)
        if attn.is_index_source and attn.indexer is not None and attn.indexer.owns_k:
            attn.indexer.k_cache.zero_()
    if model.engram_hash is not None and hasattr(model.engram_hash, "cache"):
        model.engram_hash.cache.fill_(model.engram_hash.DEAD)


@torch.inference_mode()
def forward_full_logits(model: dsv_model.Transformer, input_ids: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
    """Returns [B, S, vocab] fp32 logits for all positions in input_ids."""
    engram_hashes = model.engram_hash(input_ids, start_pos, None) if model.engram_hash is not None else None
    h = model.embed(input_ids)
    h = h.unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
    pre_mix = dsv_model.make_identity_pre_mix(h, model.hc_mult)
    for layer in model.layers:
        if layer.engram is not None:
            h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], None)
        h, pre_mix = layer(h, start_pos, pre_mix, None)
    h = layer.hc_pre(h, pre_mix)
    return model.head(model.norm(h), full_logits=True)


@torch.inference_mode()
def generate_greedy(model: dsv_model.Transformer, prompt_ids: List[int], max_new_tokens: int = 64, eos_id: int = 1) -> List[int]:
    reset_kv_cache(model)
    dev = next(model.parameters()).device
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    _, logits, _ = model(inp, start_pos=0)  # logits: [B, vocab]
    next_tok = logits[0].argmax().item()
    gen = [next_tok]
    pos = len(prompt_ids)
    for _ in range(max_new_tokens - 1):
        if next_tok == eos_id:
            break
        inp = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
        _, logits, _ = model(inp, start_pos=pos)
        next_tok = logits[0].argmax().item()
        gen.append(next_tok)
        pos += 1
    return gen


if __name__ == "__main__":
    model, tok, args = load_dsv41_engine(max_batch_size=4, max_seq_len=2048, gpu0_experts_per_layer=80, gpu1_experts_per_layer=112)
    prompts = [
        "The capital of France is",
        "Question: What is 17 * 24? Let us solve step by step.\nAnswer:",
    ]
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=True)
        t0 = time.time()
        out = generate_greedy(model, ids, max_new_tokens=32, eos_id=tok.eos_token_id or 1)
        dt = time.time() - t0
        print(f"\nPROMPT: {p!r}\nOUTPUT ({len(out)} tok in {dt:.2f}s = {len(out)/dt:.1f} tok/s): {tok.decode(out)!r}", flush=True)
