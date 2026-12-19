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
import torch
import torch.nn.functional as F

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from dsv41_engine import (
    load_dsv41_engine,
    dequant_fp4_gpu,
    FP4_TABLE_CPU,
)
from step4a_baselines_and_lowrank import build_eval_sets, evaluate_model
from step4b_vq_and_tiered import (
    fwht_lastdim,
    encode_matrix_vq,
    decode_matrix_vq,
    pack_6bit, unpack_6bit,
    pack_10bit, unpack_10bit,
    pack_12bit, unpack_12bit,
)

DEVICE = "cuda:0"
DEV1 = "cuda:1"
OUT_DIR = _CFG_EVAL4
CKPT_DIR = _CFG_CKPT_DIR


def encode_rms_only(W: torch.Tensor, cb_bf16: torch.Tensor, c_norm2: torch.Tensor, group_size: int = 256):
    """Fast VQ encoding storing ONLY RMS variance-preserving scale (beta=1.0) + optionally s_ls ratio."""
    idx, s_ls, s_rms = encode_matrix_vq(W, cb_bf16, c_norm2, group_size)
    return idx, s_rms, s_ls


class FastVQBank:
    """100% GPU0+GPU1 resident packed VQ bank storing ONLY single scale tensor (exact real deployment VRAM!)."""

    def __init__(self, name: str, cb_key: str, pack_mode: str, group_size: int = 256, g0_layers: int = 18, layer_subset=None):
        self.name = name
        self.cb_key = cb_key
        self.pack_mode = pack_mode
        self.group_size = group_size
        self.layer_subset = set(range(40)) if layer_subset is None else set(layer_subset)
        cbs = torch.load(_CFG_CB, map_location="cpu")
        self.cb0 = cbs[cb_key].to(DEVICE).bfloat16().contiguous()
        self.cb1 = cbs[cb_key].to(DEV1).bfloat16().contiguous()
        self.c_norm2 = self.cb0.float().pow(2).sum(dim=1).contiguous()
        self.dim = self.cb0.shape[1]
        self.layers = [None] * 40
        self.layer_devs = {}
        self.total_bytes = 0
        self.g0_layers = g0_layers

    def quantize(self, model, fp4_table, use_rms: bool = True):
        t0 = time.time()
        n1 = 5120 // self.dim
        n2 = 2304 // self.dim
        mult = {"u8": (1, 1), "p6": (3, 4), "p10": (5, 4), "p12": (3, 2)}[self.pack_mode]
        c1 = n1 * mult[0] // mult[1]
        c2 = n2 * mult[0] // mult[1]

        done_cnt = 0
        for lid in sorted(self.layer_subset):
            dev = DEVICE if done_cnt < self.g0_layers else DEV1
            self.layer_devs[lid] = dev
            done_cnt += 1
            bank = model._banks[lid]
            q1 = torch.empty((384, 2304, c1), dtype=torch.uint8, device=dev)
            q2 = torch.empty((384, 5120, c2), dtype=torch.uint8, device=dev)
            q3 = torch.empty((384, 2304, c1), dtype=torch.uint8, device=dev)
            s1 = torch.empty((384, 2304, 5120 // self.group_size), dtype=torch.bfloat16, device=dev)
            s2 = torch.empty((384, 5120, 2304 // self.group_size), dtype=torch.bfloat16, device=dev)
            s3 = torch.empty_like(s1)

            for e in range(384):
                w1_w, w1_s, w2_w, w2_s, w3_w, w3_s = bank.get_expert_fp4_on_dev0(e)
                W1 = dequant_fp4_gpu(w1_w, w1_s, fp4_table)
                W2 = dequant_fp4_gpu(w2_w, w2_s, fp4_table)
                W3 = dequant_fp4_gpu(w3_w, w3_s, fp4_table)
                i1, sr1, sl1 = encode_rms_only(W1, self.cb0, self.c_norm2, self.group_size)
                i2, sr2, sl2 = encode_rms_only(W2, self.cb0, self.c_norm2, self.group_size)
                i3, sr3, sl3 = encode_rms_only(W3, self.cb0, self.c_norm2, self.group_size)
                if self.pack_mode == "p6":
                    i1, i2, i3 = pack_6bit(i1), pack_6bit(i2), pack_6bit(i3)
                elif self.pack_mode == "p10":
                    i1, i2, i3 = pack_10bit(i1), pack_10bit(i2), pack_10bit(i3)
                elif self.pack_mode == "p12":
                    i1, i2, i3 = pack_12bit(i1), pack_12bit(i2), pack_12bit(i3)
                q1[e].copy_(i1); q2[e].copy_(i2); q3[e].copy_(i3)
                s1[e].copy_(sr1 if use_rms else sl1)
                s2[e].copy_(sr2 if use_rms else sl2)
                s3[e].copy_(sr3 if use_rms else sl3)

            self.layers[lid] = (q1, s1, q2, s2, q3, s3)
            self.total_bytes += q1.numel() + q2.numel() + q3.numel() + (s1.numel() + s2.numel() + s3.numel()) * 2
            if done_cnt % 10 == 0 or done_cnt == len(self.layer_subset):
                print(f"  [{self.name}] Quantized {done_cnt}/{len(self.layer_subset)} layers ({time.time()-t0:.1f}s) | VRAM0={torch.cuda.memory_allocated(DEVICE)/1e9:.1f}G VRAM1={torch.cuda.memory_allocated(DEV1)/1e9:.1f}G", flush=True)

    def run_expert(self, lid: int, eid: int, x_rot: torch.Tensor, w_sub: torch.Tensor, swiglu_limit: float = 10.0) -> torch.Tensor:
        q1, s1, q2, s2, q3, s3 = self.layers[lid]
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
            # Decode with stored scale
            def dec(idx, sc):
                out_d, n_v = idx.shape
                in_d = n_v * self.dim
                return (cb[idx.long()].reshape(out_d, in_d // self.group_size, self.group_size) * sc.unsqueeze(-1)).reshape(out_d, in_d)
            W1 = dec(i1, s1[eid])
            W3 = dec(i3, s3[eid])
            gate = F.linear(xr, W1).float().clamp(max=swiglu_limit)
            up = F.linear(xr, W3).float().clamp(min=-swiglu_limit, max=swiglu_limit)
            h = (F.silu(gate) * up * ws).to(xr.dtype)
            h_rot = fwht_lastdim(h.float(), 256).to(xr.dtype)
            W2 = dec(i2, s2[eid])
            out = F.linear(h_rot, W2).float()
        return out if dev == DEVICE else out.to(DEVICE)


def set_bank_policy(model, bank_by_layer):
    for lid, layer in enumerate(model.layers):
        b_obj = bank_by_layer[lid]
        def make_fn(l_id, bk):
            def fn(moe, x2d, weights, indices):
                x_rot = fwht_lastdim(x2d.float(), 256).to(x2d.dtype)
                y = torch.zeros_like(x2d, dtype=torch.float32)
                uniq = torch.unique(indices).tolist()
                for eid in uniq:
                    idx, top = torch.where(indices == eid)
                    y[idx] += bk.run_expert(l_id, eid, x_rot[idx], weights[idx, top, None], moe.swiglu_limit)
                return y
            return fn
        layer.ffn.custom_forward = make_fn(lid, b_obj)


def clear_policies(model):
    for layer in model.layers:
        layer.ffn.custom_forward = None
    gc.collect()
    torch.cuda.empty_cache()


def main():
    tcache = torch.load(os.path.join(OUT_DIR, "teacher_cache.pt"), map_location="cpu")
    # Load ONLY core on GPU0 (12.8GB) + all MXFP4 masters on CPU (0GB GPU1!) -> 175GB free VRAM across GPU0+GPU1!
    model, tok, args = load_dsv41_engine(
        max_batch_size=16, max_seq_len=1024,
        gpu0_experts_per_layer=0, gpu1_experts_per_layer=0,
        use_engram=True, dev0=DEVICE, dev1=None,
    )
    fp4_table = FP4_TABLE_CPU.to(DEVICE)
    ppl_chunks, mmlu_items, abcd_sp, abcd_no = build_eval_sets(tok)

    # Append cleanly to step4b_results.json!
    res_path = os.path.join(OUT_DIR, "step4b_results.json")
    all_results = json.load(open(res_path)) if os.path.exists(res_path) else []
    def record(res):
        all_results.append(res)
        with open(res_path, "w") as f:
            json.dump(all_results, f, indent=2)

    # 1. Uniform 1.25-bit 8D-VQ (RMS scale, 89.2GB exp + 10.2GB core = 99.4GB TOTAL!)
    vq_125 = FastVQBank("VQ8D_1.25b_rms", "8d_1024", "p10", group_size=256, g0_layers=18)
    vq_125.quantize(model, fp4_table, use_rms=True)
    set_bank_policy(model, [vq_125] * 40)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="7_Uniform_VQ8D_1.25b_rms (99GB)")[0])

    # 2. Layer-Adaptive: L0..3 & L36..39 @ 2.00-bit 4D-VQ + L4..35 @ 1.25-bit 8D-VQ -> EXACT 109.6GB TOTAL!!
    edge_layers = {0, 1, 2, 3, 36, 37, 38, 39}
    # Free the 8 edge layers from vq_125 first to make VRAM room!
    clear_policies(model)
    for lid in edge_layers:
        vq_125.layers[lid] = None
    gc.collect(); torch.cuda.empty_cache()
    vq_2b_edges = FastVQBank("VQ4D_2.00b_edges", "4d_256", "u8", group_size=256, g0_layers=4, layer_subset=edge_layers)
    vq_2b_edges.quantize(model, fp4_table, use_rms=True)
    set_bank_policy(model, [vq_2b_edges if l in edge_layers else vq_125 for l in range(40)])
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="11_LayerAdapt_2bEdges_1.25bMid_rms (110GB)")[0])
    clear_policies(model)
    del vq_125, vq_2b_edges
    gc.collect(); torch.cuda.empty_cache()

    # 3. Uniform 1.50-bit 4D-VQ (512B LUT, ultra-fast AMD shader! 106.2GB exp + 10.2GB core = 116.4GB, or 112.6GB row!)
    vq_4d15 = FastVQBank("VQ4D_1.50b_rms", "4d_64", "p6", group_size=256, g0_layers=18)
    vq_4d15.quantize(model, fp4_table, use_rms=True)
    set_bank_policy(model, [vq_4d15] * 40)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="8a_Uniform_VQ4D_1.50b_rms (116GB)")[0])
    clear_policies(model)
    del vq_4d15
    gc.collect(); torch.cuda.empty_cache()

    # 4. Uniform 1.50-bit 8D-VQ (RMS scale, 106.2GB exp -> 116.4GB total; saves checkpoint for Step 5 Distillation & Step 6!)
    vq_8d15 = FastVQBank("VQ8D_1.50b_rms", "8d_4096", "p12", group_size=256, g0_layers=18)
    vq_8d15.quantize(model, fp4_table, use_rms=True)
    set_bank_policy(model, [vq_8d15] * 40)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="8b_Uniform_VQ8D_1.50b_rms (116GB)")[0])
    # Save packed 1.50-bit 8D-VQ checkpoint to disk for Step 5 Self-Distillation & Step 6 Long-Horizon!
    torch.save({
        "layers": [tuple(t.cpu() for t in l) for l in vq_8d15.layers],
        "cb_key": "8d_4096", "pack_mode": "p12", "group_size": 256, "scale_mode": "rms"
    }, os.path.join(CKPT_DIR, "vq8d_1p50b_rms.pt"))
    print("Saved {CKPT_DIR}/vq8d_1p50b_rms.pt!", flush=True)
    clear_policies(model)
    del vq_8d15
    gc.collect(); torch.cuda.empty_cache()

    # 5. Reference: Uniform 2.00-bit 4D-VQ (140.1GB exp + 10.2GB core = 150.3GB!)
    vq_4d20 = FastVQBank("VQ4D_2.00b_rms", "4d_256", "u8", group_size=256, g0_layers=18)
    vq_4d20.quantize(model, fp4_table, use_rms=True)
    set_bank_policy(model, [vq_4d20] * 40)
    record(evaluate_model(model, ppl_chunks, mmlu_items, abcd_sp, abcd_no, teacher_cache=tcache, name="10_Uniform_VQ4D_2.00b_rms (150GB)")[0])
    clear_policies(model)
    del vq_4d20
    gc.collect(); torch.cuda.empty_cache()

    print("\n=== STEP 4B PART 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
