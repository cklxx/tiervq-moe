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

import gc
import json
import math
import os
import sys
import time
from collections import OrderedDict
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from dsv41_engine import (
    load_dsv41_engine,
    reset_kv_cache,
    forward_full_logits,
    dequant_fp4_gpu,
    FP4_TABLE_CPU,
)
from step4a_baselines_and_lowrank import build_eval_sets, evaluate_model

DEVICE = "cuda:0"
DEV1 = "cuda:1"
OUT_DIR = _CFG_EVAL4
CKPT_DIR = _CFG_CKPT_DIR
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)


def fwht_lastdim(x: torch.Tensor, B: int = 256) -> torch.Tensor:
    orig = x.shape
    y = x.reshape(-1, orig[-1] // B, B)
    h = 1
    while h < B:
        y = y.view(-1, B // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2)
        h *= 2
    return y.reshape(orig) * (1.0 / math.sqrt(B))


def encode_matrix_vq(W: torch.Tensor, codebook_bf16: torch.Tensor, c_norm2_f32: torch.Tensor, group_size: int = 256):
    X = fwht_lastdim(W.float(), 256)
    out_d, in_d = X.shape
    K, dim = codebook_bf16.shape
    G = X.reshape(-1, group_size)
    rms_g = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
    Gn = (G / rms_g).reshape(-1, dim).bfloat16()

    n_vec = Gn.size(0)
    idx_dtype = torch.uint8 if K <= 256 else torch.int16
    idx = torch.empty(n_vec, dtype=idx_dtype, device=W.device)
    cb_t = codebook_bf16.t().contiguous()
    chunk = 131072
    for i in range(0, n_vec, chunk):
        sub = Gn[i : i + chunk]
        scores = (2.0 * (sub @ cb_t).float()) - c_norm2_f32[None, :]
        idx[i : i + chunk] = scores.argmax(dim=1).to(idx_dtype)

    Q_g = codebook_bf16[idx.long()].float().reshape(-1, group_size)
    qq = (Q_g * Q_g).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    s_ls = ((G * Q_g).sum(dim=-1, keepdim=True) / qq).reshape(out_d, in_d // group_size).bfloat16()
    s_rms = (G.pow(2).sum(dim=-1, keepdim=True).sqrt() / qq.sqrt()).reshape(out_d, in_d // group_size).bfloat16()
    return idx.reshape(out_d, in_d // dim), s_ls, s_rms


def decode_matrix_vq(idx: torch.Tensor, s_ls: torch.Tensor, s_rms: torch.Tensor, codebook_bf16: torch.Tensor, group_size: int = 256, beta: float = 0.0) -> torch.Tensor:
    out_d, n_v = idx.shape
    dim = codebook_bf16.shape[1]
    in_d = n_v * dim
    W_q = codebook_bf16[idx.long()].reshape(out_d, in_d // group_size, group_size)
    if beta == 0.0:
        sc = s_ls
    elif beta == 1.0:
        sc = s_rms
    else:
        sc = (s_ls.float().clamp(min=1e-8).pow(1.0 - beta) * s_rms.float().clamp(min=1e-8).pow(beta)).bfloat16()
    return (W_q * sc.unsqueeze(-1)).reshape(out_d, in_d)


def pack_12bit(idx_i16: torch.Tensor) -> torch.Tensor:
    orig = idx_i16.shape
    u = idx_i16.to(torch.int32).reshape(-1, 2)
    a, b = u[:, 0], u[:, 1]
    b0 = (a & 0xFF).to(torch.uint8)
    b1 = (((a >> 8) & 0x0F) | ((b & 0x0F) << 4)).to(torch.uint8)
    b2 = ((b >> 4) & 0xFF).to(torch.uint8)
    return torch.stack([b0, b1, b2], dim=-1).reshape(*orig[:-1], orig[-1] * 3 // 2)


def unpack_12bit(packed: torch.Tensor) -> torch.Tensor:
    orig = packed.shape
    p = packed.reshape(-1, 3).to(torch.int32)
    a = p[:, 0] | ((p[:, 1] & 0x0F) << 8)
    b = ((p[:, 1] >> 4) & 0x0F) | (p[:, 2] << 4)
    return torch.stack([a, b], dim=-1).reshape(*orig[:-1], orig[-1] * 2 // 3)


def pack_10bit(idx_i16: torch.Tensor) -> torch.Tensor:
    orig = idx_i16.shape
    u = idx_i16.to(torch.int32).reshape(-1, 4)
    a, b, c, d = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    b0 = (a & 0xFF).to(torch.uint8)
    b1 = (((a >> 8) & 0x03) | ((b & 0x3F) << 2)).to(torch.uint8)
    b2 = (((b >> 6) & 0x0F) | ((c & 0x0F) << 4)).to(torch.uint8)
    b3 = (((c >> 4) & 0x3F) | ((d & 0x03) << 6)).to(torch.uint8)
    b4 = ((d >> 2) & 0xFF).to(torch.uint8)
    return torch.stack([b0, b1, b2, b3, b4], dim=-1).reshape(*orig[:-1], orig[-1] * 5 // 4)


def unpack_10bit(packed: torch.Tensor) -> torch.Tensor:
    orig = packed.shape
    p = packed.reshape(-1, 5).to(torch.int32)
    a = p[:, 0] | ((p[:, 1] & 0x03) << 8)
    b = ((p[:, 1] >> 2) & 0x3F) | ((p[:, 2] & 0x0F) << 6)
    c = ((p[:, 2] >> 4) & 0x0F) | ((p[:, 3] & 0x3F) << 4)
    d = ((p[:, 3] >> 6) & 0x03) | (p[:, 4] << 2)
    return torch.stack([a, b, c, d], dim=-1).reshape(*orig[:-1], orig[-1] * 4 // 5)


def pack_6bit(idx_u8: torch.Tensor) -> torch.Tensor:
    """Pack 4 x 6-bit indices [..., 4*M] -> [..., 3*M] uint8 (exact 1.50 bpw for 4D-64 VQ!)."""
    orig = idx_u8.shape
    u = idx_u8.to(torch.int32).reshape(-1, 4)
    a, b, c, d = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    b0 = (a | ((b & 0x03) << 6)).to(torch.uint8)
    b1 = (((b >> 2) & 0x0F) | ((c & 0x0F) << 4)).to(torch.uint8)
    b2 = (((c >> 4) & 0x03) | (d << 2)).to(torch.uint8)
    return torch.stack([b0, b1, b2], dim=-1).reshape(*orig[:-1], orig[-1] * 3 // 4)


def unpack_6bit(packed: torch.Tensor) -> torch.Tensor:
    orig = packed.shape
    p = packed.reshape(-1, 3).to(torch.int32)
    a = p[:, 0] & 0x3F
    b = ((p[:, 0] >> 6) & 0x03) | ((p[:, 1] & 0x0F) << 2)
    c = ((p[:, 1] >> 4) & 0x0F) | ((p[:, 2] & 0x03) << 4)
    d = (p[:, 2] >> 2) & 0x3F
    return torch.stack([a, b, c, d], dim=-1).reshape(*orig[:-1], orig[-1] * 4 // 3)


class CompressedVQBank:
    """Holds all 40 layers x 384 experts quantized with a VQ codebook, 100% resident across GPU0 + GPU1!"""

    def __init__(self, name: str, cb_key: str, pack_mode: str, group_size: int = 256, g0_layers: int = 0):
        self.name = name
        self.cb_key = cb_key
        self.pack_mode = pack_mode  # "u8", "p6", "p10", "p12"
        self.group_size = group_size
        self.g0_layers = g0_layers  # layers 0..g0_layers-1 on cuda:0, rest on cuda:1 (both fast GPU!)
        cbs = torch.load(_CFG_CB, map_location="cpu")
        self.cb0 = cbs[cb_key].to(DEVICE).bfloat16().contiguous()
        self.cb1 = cbs[cb_key].to(DEV1).bfloat16().contiguous()
        self.c_norm2 = self.cb0.float().pow(2).sum(dim=1).contiguous()
        self.dim = self.cb0.shape[1]
        self.layers = [None] * 40
        self.layer_devs = [DEVICE if l < g0_layers else DEV1 for l in range(40)]
        self.total_bytes = 0

    def quantize_all_layers(self, model, fp4_table):
        t0 = time.time()
        for lid in range(40):
            bank = model._banks[lid]
            n1 = 5120 // self.dim
            n2 = 2304 // self.dim
            if self.pack_mode == "u8":
                c1, c2 = n1, n2
            elif self.pack_mode == "p6":
                c1, c2 = n1 * 3 // 4, n2 * 3 // 4
            elif self.pack_mode == "p10":
                c1, c2 = n1 * 5 // 4, n2 * 5 // 4
            elif self.pack_mode == "p12":
                c1, c2 = n1 * 3 // 2, n2 * 3 // 2
            else:
                raise ValueError(self.pack_mode)

            dev = self.layer_devs[lid]
            q1 = torch.empty((384, 2304, c1), dtype=torch.uint8, device=dev)
            q2 = torch.empty((384, 5120, c2), dtype=torch.uint8, device=dev)
            q3 = torch.empty((384, 2304, c1), dtype=torch.uint8, device=dev)
            s1_ls = torch.empty((384, 2304, 5120 // self.group_size), dtype=torch.bfloat16, device=dev)
            s1_rm = torch.empty_like(s1_ls)
            s2_ls = torch.empty((384, 5120, 2304 // self.group_size), dtype=torch.bfloat16, device=dev)
            s2_rm = torch.empty_like(s2_ls)
            s3_ls = torch.empty_like(s1_ls)
            s3_rm = torch.empty_like(s1_ls)

            for e in range(384):
                w1_w, w1_s, w2_w, w2_s, w3_w, w3_s = bank.get_expert_fp4_on_dev0(e)
                W1 = dequant_fp4_gpu(w1_w, w1_s, fp4_table)
                W2 = dequant_fp4_gpu(w2_w, w2_s, fp4_table)
                W3 = dequant_fp4_gpu(w3_w, w3_s, fp4_table)
                i1, sl1, sr1 = encode_matrix_vq(W1, self.cb0, self.c_norm2, self.group_size)
                i2, sl2, sr2 = encode_matrix_vq(W2, self.cb0, self.c_norm2, self.group_size)
                i3, sl3, sr3 = encode_matrix_vq(W3, self.cb0, self.c_norm2, self.group_size)
                if self.pack_mode == "p6":
                    i1, i2, i3 = pack_6bit(i1), pack_6bit(i2), pack_6bit(i3)
                elif self.pack_mode == "p10":
                    i1, i2, i3 = pack_10bit(i1), pack_10bit(i2), pack_10bit(i3)
                elif self.pack_mode == "p12":
                    i1, i2, i3 = pack_12bit(i1), pack_12bit(i2), pack_12bit(i3)
                q1[e].copy_(i1, non_blocking=False)
                q2[e].copy_(i2, non_blocking=False)
                q3[e].copy_(i3, non_blocking=False)
                s1_ls[e].copy_(sl1); s1_rm[e].copy_(sr1)
                s2_ls[e].copy_(sl2); s2_rm[e].copy_(sr2)
                s3_ls[e].copy_(sl3); s3_rm[e].copy_(sr3)

            self.layers[lid] = (q1, s1_ls, s1_rm, q2, s2_ls, s2_rm, q3, s3_ls, s3_rm)
            self.total_bytes += q1.numel() + q2.numel() + q3.numel() + (s1_ls.numel() + s2_ls.numel() + s3_ls.numel()) * 2
            if (lid + 1) % 10 == 0:
                print(f"  [{self.name}] Quantized layers 0..{lid} ({time.time()-t0:.1f}s) | VRAM0={torch.cuda.memory_allocated(DEVICE)/1e9:.1f}G VRAM1={torch.cuda.memory_allocated(DEV1)/1e9:.1f}G", flush=True)
        print(f"  [{self.name}] DONE all 40 layers in {time.time()-t0:.1f}s | Packed experts={self.total_bytes/1e9:.2f}GB (+10.24G core = {self.total_bytes/1e9+10.24:.2f}GB)", flush=True)

    def run_expert(self, lid: int, eid: int, x_rot: torch.Tensor, w_sub: torch.Tensor, swiglu_limit: float = 10.0, beta: float = 0.0) -> torch.Tensor:
        q1, s1_ls, s1_rm, q2, s2_ls, s2_rm, q3, s3_ls, s3_rm = self.layers[lid]
        dev = self.layer_devs[lid]
        cb = self.cb0 if dev == DEVICE else self.cb1
        with torch.cuda.device(dev):
            xr = x_rot if dev == DEVICE else x_rot.to(dev)
            ws = w_sub if dev == DEVICE else w_sub.to(dev)
            i1, i3, i2 = q1[eid], q3[eid], q2[eid]
            if self.pack_mode == "p6":
                i1, i3, i2 = unpack_6bit(i1), unpack_6bit(i3), unpack_6bit(i2)
            elif self.pack_mode == "p10":
                i1, i3, i2 = unpack_10bit(i1), unpack_10bit(i3), unpack_10bit(i2)
            elif self.pack_mode == "p12":
                i1, i3, i2 = unpack_12bit(i1), unpack_12bit(i3), unpack_12bit(i2)
            W1 = decode_matrix_vq(i1, s1_ls[eid], s1_rm[eid], cb, self.group_size, beta)
            W3 = decode_matrix_vq(i3, s3_ls[eid], s3_rm[eid], cb, self.group_size, beta)
            gate = F.linear(xr, W1).float().clamp(max=swiglu_limit)
            up = F.linear(xr, W3).float().clamp(min=-swiglu_limit, max=swiglu_limit)
            h = (F.silu(gate) * up * ws).to(xr.dtype)
            h_rot = fwht_lastdim(h.float(), 256).to(xr.dtype)
            W2 = decode_matrix_vq(i2, s2_ls[eid], s2_rm[eid], cb, self.group_size, beta)
            out = F.linear(h_rot, W2).float()
        return out if dev == DEVICE else out.to(DEVICE)


def set_uniform_vq_policy(model, vq_bank: CompressedVQBank, beta: float = 0.0):
    for lid, layer in enumerate(model.layers):
        def make_fn(l_id, b_val):
            def fn(moe, x2d, weights, indices):
                x_rot = fwht_lastdim(x2d.float(), 256).to(x2d.dtype)
                y = torch.zeros_like(x2d, dtype=torch.float32)
                uniq = torch.unique(indices).tolist()
                for eid in uniq:
                    idx, top = torch.where(indices == eid)
                    y[idx] += vq_bank.run_expert(l_id, eid, x_rot[idx], weights[idx, top, None], moe.swiglu_limit, b_val)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, beta)


def set_tiered_static_policy(model, hot_sets: list, cold_vq: CompressedVQBank, beta: float = 0.0):
    for lid, layer in enumerate(model.layers):
        hot = hot_sets[lid]
        def make_fn(l_id, hot_s, b_val):
            def fn(moe, x2d, weights, indices):
                x_rot = None
                y = torch.zeros_like(x2d, dtype=torch.float32)
                uniq = torch.unique(indices).tolist()
                for eid in uniq:
                    idx, top = torch.where(indices == eid)
                    if eid in hot_s:
                        y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], weights[idx, top, None], moe.swiglu_limit)
                    else:
                        if x_rot is None:
                            x_rot = fwht_lastdim(x2d.float(), 256).to(x2d.dtype)
                        y[idx] += cold_vq.run_expert(l_id, eid, x_rot[idx], weights[idx, top, None], moe.swiglu_limit, b_val)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, hot, beta)


def set_tiered_lru_policy(model, init_orders: list, K: int, cold_vq: CompressedVQBank, promote_every: int = 2, beta: float = 0.0):
    states = []
    for lid, layer in enumerate(model.layers):
        cache = OrderedDict((int(e), True) for e in reversed(init_orders[lid][:K]))
        st = {"cache": cache, "mc": {}, "hits": 0, "total": 0}
        states.append(st)
        def make_fn(l_id, st_ref, b_val):
            def fn(moe, x2d, weights, indices):
                cache_d = st_ref["cache"]
                mc = st_ref["mc"]
                idx_np = indices.detach().cpu().numpy()
                T = idx_np.shape[0]
                is_hot_np = np.zeros_like(idx_np, dtype=bool)
                for t in range(T):
                    for j in range(6):
                        e = int(idx_np[t, j])
                        st_ref["total"] += 1
                        if e in cache_d:
                            is_hot_np[t, j] = True
                            cache_d.move_to_end(e)
                            st_ref["hits"] += 1
                        else:
                            mc[e] = mc.get(e, 0) + 1
                            if mc[e] >= promote_every:
                                cache_d.popitem(last=False)
                                cache_d[e] = True
                                mc[e] = 0
                is_hot = torch.from_numpy(is_hot_np).to(indices.device)
                y = torch.zeros_like(x2d, dtype=torch.float32)
                hot_eids = torch.unique(indices[is_hot]).tolist()
                for eid in hot_eids:
                    idx, top = torch.where((indices == eid) & is_hot)
                    y[idx] += moe.bank.run_exact_expert(eid, x2d[idx], weights[idx, top, None], moe.swiglu_limit)
                cold_mask = ~is_hot
                cold_eids = torch.unique(indices[cold_mask]).tolist()
                if cold_eids:
                    x_rot = fwht_lastdim(x2d.float(), 256).to(x2d.dtype)
                    for eid in cold_eids:
                        idx, top = torch.where((indices == eid) & cold_mask)
                        y[idx] += cold_vq.run_expert(l_id, eid, x_rot[idx], weights[idx, top, None], moe.swiglu_limit, b_val)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, st, beta)
    return states


def free_gpu_mxfp4_cache(model):
    """Frees gpu0/gpu1 MXFP4 copies (keeping CPU master intact!) so full 170GB VRAM holds VQ banks."""
    for bank in model._banks:
        bank.n_gpu0 = 0
        bank.n_gpu1 = 0
        bank.g0_slot.clear()
        bank.g1_slot.clear()
        bank.w1_w_g0 = bank.w1_s_g0 = bank.w2_w_g0 = bank.w2_s_g0 = bank.w3_w_g0 = bank.w3_s_g0 = None
        bank.w1_w_g1 = bank.w1_s_g1 = bank.w2_w_g1 = bank.w2_s_g1 = bank.w3_w_g1 = bank.w3_s_g1 = None
    gc.collect()
    torch.cuda.empty_cache()


def main():
    rstats = torch.load(_CFG_RSTATS, map_location="cpu")
    cal_counts = rstats["cal_counts"]
    orders = [cal_counts[l].argsort(descending=True).tolist() for l in range(40)]
    tcache = torch.load(os.path.join(OUT_DIR, "teacher_cache.pt"), map_location="cpu")

    # Stage 1: Hold Hot-64 MXFP4 on GPU0 (48GB + 12.7GB core = 61GB) and 1.00-bit VQ on GPU1 (76GB) -> 100% VRAM!
    model, tok, args = load_dsv41_engine(
        max_batch_size=16, max_seq_len=1024,
        gpu0_experts_per_layer=64, gpu1_experts_per_layer=0,
        use_engram=True, dev0=DEVICE, dev1=None,
        expert_priority_orders=orders,
    )
    fp4_table = FP4_TABLE_CPU.to(DEVICE)
    ppl_chunks, mmlu_items, abcd_sp, abcd_no = build_eval_sets(tok)

    all_results = []
    def record(res):
        all_results.append(res)
        with open(os.path.join(OUT_DIR, "step4b_results.json"), "w") as f:
            json.dump(all_results, f, indent=2)

    # ==================== GROUP 1: 1.00-bit 8D-VQ (72.2GB -> 82.4GB total, 100% on GPU1!) ====================
    vq_1b = CompressedVQBank("VQ8D_1.00b", "8d_256", "u8", group_size=256, g0_layers=0)
    vq_1b.quantize_all_layers(model, fp4_table)

    for beta in [0.0, 0.5, 1.0]:
        set_uniform_vq_policy(model, vq_1b, beta=beta)
        record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name=f"6_Uniform_VQ8D_1.00b_b{beta:.1f} (82GB)")[0])

    best_b1 = min([0.0, 0.5, 1.0], key=lambda b: next(r["ppl"] for r in all_results if f"1.00b_b{b:.1f}" in r["name"]))
    print(f">>> Best scale beta for 1.00b VQ: beta={best_b1}", flush=True)

    # TIERED HOT MXFP4 + COLD 1.00-bit 8D-VQ (106GB & 115GB)
    hot48 = [set(o[:48]) for o in orders]
    hot64 = [set(o[:64]) for o in orders]

    set_tiered_static_policy(model, hot48, vq_1b, beta=best_b1)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="9a_Tiered_Static48_MXFP4_Cold1b (106GB)")[0])

    st_t48 = set_tiered_lru_policy(model, orders, K=48, cold_vq=vq_1b, promote_every=2, beta=best_b1)
    r_t48 = evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="9b_Tiered_LRU48_MXFP4_Cold1b (106GB)")[0]
    r_t48["hot_hit_rate"] = round(100.0 * sum(s["hits"] for s in st_t48) / max(1, sum(s["total"] for s in st_t48)), 2)
    print(f"    -> Tiered LRU48 hit_rate = {r_t48['hot_hit_rate']}%", flush=True)
    record(r_t48)

    set_tiered_static_policy(model, hot64, vq_1b, beta=best_b1)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="9c_Tiered_Static64_MXFP4_Cold1b (115GB)")[0])

    st_t64 = set_tiered_lru_policy(model, orders, K=64, cold_vq=vq_1b, promote_every=2, beta=best_b1)
    r_t64 = evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="9d_Tiered_LRU64_MXFP4_Cold1b (115GB)")[0]
    r_t64["hot_hit_rate"] = round(100.0 * sum(s["hits"] for s in st_t64) / max(1, sum(s["total"] for s in st_t64)), 2)
    print(f"    -> Tiered LRU64 hit_rate = {r_t64['hot_hit_rate']}%", flush=True)
    record(r_t64)

    # Save 1.00-bit VQ to CPU disk for Step 6 long-horizon tiered test, then free GPU0+GPU1!
    torch.save({"layers": [tuple(t.cpu() for t in l) for l in vq_1b.layers], "cb_key": "8d_256", "pack_mode": "u8", "group_size": 256, "best_beta": best_b1}, os.path.join(CKPT_DIR, "vq8d_1p00b.pt"))
    del vq_1b
    free_gpu_mxfp4_cache(model)  # Now GPU0 has ~80GB free + GPU1 has 95GB free = 175GB VRAM!!

    # ==================== GROUP 2: 1.25-bit 8D-VQ (89.2GB -> 99.4GB total, 100% GPU0+GPU1!) ====================
    vq_125 = CompressedVQBank("VQ8D_1.25b", "8d_1024", "p10", group_size=256, g0_layers=16)
    vq_125.quantize_all_layers(model, fp4_table)
    for beta in sorted({0.0, best_b1}):
        set_uniform_vq_policy(model, vq_125, beta=beta)
        record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name=f"7_Uniform_VQ8D_1.25b_b{beta:.1f} (99GB)")[0])
    del vq_125; gc.collect(); torch.cuda.empty_cache()

    # ==================== GROUP 3: 1.50-bit 4D-VQ (512B LUT, AMD-friendly!) & 8D-VQ (116GB total!) ====================
    vq_4d15 = CompressedVQBank("VQ4D_1.50b", "4d_64", "p6", group_size=256, g0_layers=16)
    vq_4d15.quantize_all_layers(model, fp4_table)
    for beta in sorted({0.0, best_b1}):
        set_uniform_vq_policy(model, vq_4d15, beta=beta)
        record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name=f"8a_Uniform_VQ4D_1.50b_b{beta:.1f} (116GB)")[0])
    del vq_4d15; gc.collect(); torch.cuda.empty_cache()

    vq_8d15 = CompressedVQBank("VQ8D_1.50b", "8d_4096", "p12", group_size=256, g0_layers=16)
    vq_8d15.quantize_all_layers(model, fp4_table)
    for beta in sorted({0.0, best_b1}):
        set_uniform_vq_policy(model, vq_8d15, beta=beta)
        record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name=f"8b_Uniform_VQ8D_1.50b_b{beta:.1f} (116GB)")[0])
    # Save packed 1.50-bit 8D-VQ checkpoint for Step 5 Self-Distillation & Step 6 Long-Horizon!
    torch.save({"layers": [tuple(t.cpu() for t in l) for l in vq_8d15.layers], "cb_key": "8d_4096", "pack_mode": "p12", "group_size": 256}, os.path.join(CKPT_DIR, "vq8d_1p50b.pt"))
    print("Saved $TIERVQ_WORK_DIR/ckpts/vq8d_1p50b.pt!", flush=True)
    del vq_8d15; gc.collect(); torch.cuda.empty_cache()

    # ==================== GROUP 4: 2.00-bit 4D-VQ (150GB reference, 100% GPU0+GPU1!) ====================
    vq_4d20 = CompressedVQBank("VQ4D_2.00b", "4d_256", "u8", group_size=256, g0_layers=18)
    vq_4d20.quantize_all_layers(model, fp4_table)
    for beta in sorted({0.0, best_b1}):
        set_uniform_vq_policy(model, vq_4d20, beta=beta)
        record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name=f"10_Uniform_VQ4D_2.00b_b{beta:.1f} (150GB)")[0])

    print("\n=== STEP 4B COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
