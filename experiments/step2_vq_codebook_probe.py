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

import json, math, os, time
import torch
import torch.nn.functional as F
from safetensors.torch import safe_open

MODEL_DIR = _CFG_MODEL_DIR
DEVICE = "cuda:0"
FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32, device=DEVICE,
)

def dequant_fp4(w_i8, s_e8m0):
    w_u8 = w_i8.to(DEVICE).view(torch.uint8)
    s = s_e8m0.to(DEVICE).float()
    out_dim, half_in = w_u8.shape
    low = (w_u8 & 0x0F).long()
    high = ((w_u8 >> 4) & 0x0F).long()
    vals = torch.stack([FP4_TABLE[low], FP4_TABLE[high]], dim=-1).reshape(out_dim, half_in * 2)
    return vals * s.repeat_interleave(32, dim=-1)

def fwht_lastdim(x, B=256):
    orig = x.shape
    y = x.reshape(-1, orig[-1] // B, B).clone()
    h = 1
    while h < B:
        y = y.view(-1, B // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return y.reshape(orig) * (1.0 / math.sqrt(B))

def fwht_2d(W, B=256):
    # Apply Hadamard on both input and output dims (when divisible by B, pad/block otherwise!)
    # 5120 = 20 * 256, 2304 = 9 * 256! BOTH are exact multiples of 256!!
    return fwht_lastdim(fwht_lastdim(W, B).t().contiguous(), B).t().contiguous()

# Pre-train universal Gaussian VQ codebooks for 2D, 4D, and 8D (shared across ALL layers — zero per-expert codebook cost!)
def train_gaussian_vq(dim, n_codes, n_samples=200000, iters=40, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    X = torch.randn((n_samples, dim), device=DEVICE, generator=g)
    # K-means++ / random init + Lloyd iterations
    C = X[:n_codes].clone()
    for it in range(iters):
        # Assign in chunks
        d2 = torch.cdist(X, C)  # [N, K]
        idx = d2.argmin(dim=1)
        C_new = torch.zeros_like(C)
        cnt = torch.zeros(n_codes, device=DEVICE)
        C_new.index_add_(0, idx, X)
        cnt.index_add_(0, idx, torch.ones(n_samples, device=DEVICE))
        empty = cnt < 1
        if empty.any():
            C_new[empty] = X[torch.randint(0, n_samples, (empty.sum().item(),), device=DEVICE, generator=g)]
            cnt[empty] = 1.0
        C = C_new / cnt[:, None]
    # Normalize variance to 1
    return C

def quant_vq(W, codebook, group_size=128, hadamard_2d=True):
    X = fwht_2d(W) if hadamard_2d else fwht_lastdim(W)
    orig = X.shape
    dim = codebook.shape[1]
    # Group RMS normalization
    G = X.reshape(-1, group_size)
    sigma = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
    Gn = (G / sigma).reshape(-1, dim)  # [N_vec, dim]
    # Nearest centroid in chunks to save memory
    c_norm2 = codebook.pow(2).sum(dim=1)  # [K]
    out_q = torch.empty_like(Gn)
    chunk = 65536
    for i in range(0, Gn.size(0), chunk):
        sub = Gn[i:i+chunk]
        # argmin ||x - c||^2 = argmax (2 x.c - ||c||^2)
        scores = 2.0 * (sub @ codebook.t()) - c_norm2[None, :]
        idx = scores.argmax(dim=1)
        out_q[i:i+chunk] = codebook[idx]
    Q_g = out_q.reshape(-1, group_size)
    # Optimal least-squares group scale
    s = (G * Q_g).sum(dim=-1, keepdim=True) / (Q_g * Q_g).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    Q = (Q_g * s).reshape(orig)
    return fwht_2d(Q) if hadamard_2d else fwht_lastdim(Q)

def quant_scalar(W, mode, group_size=128, hadamard_2d=True):
    X = fwht_2d(W) if hadamard_2d else fwht_lastdim(W)
    orig = X.shape
    G = X.reshape(-1, group_size)
    if mode == "1bit":
        q = torch.where(G >= 0, 1.0, -1.0)
        s = (G * q).sum(dim=-1, keepdim=True) / group_size
    elif mode == "1.58bit":
        t = 0.612 * G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
        q = torch.zeros_like(G)
        q = torch.where(G > t, 1.0, q)
        q = torch.where(G < -t, -1.0, q)
        s = (G * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1.0)
    elif mode == "2bit_lm":
        sigma = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
        Gn = G / sigma
        q = torch.where(Gn.abs() < 0.9816, 0.4528, 1.5104) * torch.where(Gn >= 0, 1.0, -1.0)
        s = (G * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    Q = (q * s).reshape(orig)
    return fwht_2d(Q) if hadamard_2d else fwht_lastdim(Q)

def swiglu(x, w1, w2, w3, limit=10.0):
    g = F.linear(x, w1).clamp(max=limit)
    u = F.linear(x, w3).clamp(min=-limit, max=limit)
    return F.linear(F.silu(g) * u, w2)

print("Training universal Gaussian VQ codebooks (shared across whole model)...", flush=True)
t0 = time.time()
cb_2d_8  = train_gaussian_vq(2, 8,  iters=30)   # 3 bits / 2D = 1.50 bpw
cb_4d_32 = train_gaussian_vq(4, 32, iters=35)   # 5 bits / 4D = 1.25 bpw
cb_4d_64 = train_gaussian_vq(4, 64, iters=35)   # 6 bits / 4D = 1.50 bpw
cb_4d_128= train_gaussian_vq(4, 128, iters=35)  # 7 bits / 4D = 1.75 bpw
cb_4d_256= train_gaussian_vq(4, 256, iters=35)  # 8 bits / 4D = 2.00 bpw
cb_8d_256= train_gaussian_vq(8, 256, iters=40)  # 8 bits / 8D = 1.00 bpw!
cb_8d_1024=train_gaussian_vq(8, 1024,iters=40)  # 10 bits / 8D = 1.25 bpw!
cb_8d_4096=train_gaussian_vq(8, 4096,iters=40)  # 12 bits / 8D = 1.50 bpw!
torch.save({
    "2d_8": cb_2d_8.cpu(), "4d_32": cb_4d_32.cpu(), "4d_64": cb_4d_64.cpu(),
    "4d_128": cb_4d_128.cpu(), "4d_256": cb_4d_256.cpu(),
    "8d_256": cb_8d_256.cpu(), "8d_1024": cb_8d_1024.cpu(), "8d_4096": cb_8d_4096.cpu(),
}, _CFG_CB)
print(f"Trained & saved codebooks in {time.time()-t0:.1f}s", flush=True)

# Evaluate on 4 experts from Layer 20!
with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
    wm = json.load(f)["weight_map"]
sh = wm["layers.20.ffn.experts.0.w1.weight"]
f_st = safe_open(os.path.join(MODEL_DIR, sh), framework="pt", device="cpu")

torch.manual_seed(0)
x = torch.randn(256, 5120, device=DEVICE)

methods = [
    ("1bit_had2d_g128",    1.00 + 16/128, lambda W: quant_scalar(W, "1bit", 128, True)),
    ("vq_8d_1.00b_g256",   1.00 + 16/256, lambda W: quant_vq(W, cb_8d_256, 256, True)),
    ("vq_4d_1.25b_g256",   1.25 + 16/256, lambda W: quant_vq(W, cb_4d_32, 256, True)),
    ("vq_8d_1.25b_g256",   1.25 + 16/256, lambda W: quant_vq(W, cb_8d_1024, 256, True)),
    ("vq_2d_1.50b_g256",   1.50 + 16/256, lambda W: quant_vq(W, cb_2d_8, 256, True)),
    ("vq_4d_1.50b_g256",   1.50 + 16/256, lambda W: quant_vq(W, cb_4d_64, 256, True)),
    ("vq_8d_1.50b_g256",   1.50 + 16/256, lambda W: quant_vq(W, cb_8d_4096, 256, True)),
    ("vq_8d_1.50b_row",    1.50 + 16/2304,lambda W: quant_vq(W, cb_8d_4096, W.shape[1], True)),
    ("1.58b_had2d_g256",   1.60 + 16/256, lambda W: quant_scalar(W, "1.58bit", 256, True)),
    ("vq_4d_1.75b_g256",   1.75 + 16/256, lambda W: quant_vq(W, cb_4d_128, 256, True)),
    ("2bit_lm_had2d_g256", 2.00 + 16/256, lambda W: quant_scalar(W, "2bit_lm", 256, True)),
    ("vq_4d_2.00b_g256",   2.00 + 16/256, lambda W: quant_vq(W, cb_4d_256, 256, True)),
]

print(f"\n{'Method':22s} | {'Eff bpw':>7s} | {'All-384 GB':>10s} | {'Total(+10G)':>11s} | {'W1 RelL2':>8s} | {'SwiGLU RelL2':>12s} | {'CosSim':>7s}")
print("-" * 92)
for name, bpw, fn in methods:
    w_errs, y_errs, coss = [], [], []
    for e in [0, 17, 53, 111]:
        p = f"layers.20.ffn.experts.{e}."
        W1 = dequant_fp4(f_st.get_tensor(p+"w1.weight"), f_st.get_tensor(p+"w1.scale"))
        W2 = dequant_fp4(f_st.get_tensor(p+"w2.weight"), f_st.get_tensor(p+"w2.scale"))
        W3 = dequant_fp4(f_st.get_tensor(p+"w3.weight"), f_st.get_tensor(p+"w3.scale"))
        y_ref = swiglu(x, W1, W2, W3)
        q1, q2, q3 = fn(W1), fn(W2), fn(W3)
        yq = swiglu(x, q1, q2, q3)
        w_errs.append(((W1 - q1).norm() / W1.norm()).item())
        y_errs.append(((y_ref - yq).norm() / y_ref.norm()).item())
        coss.append(F.cosine_similarity(y_ref.flatten(), yq.flatten(), dim=0).item())
    gb_exp = 543.58 * bpw / 8.0
    print(f"{name:22s} | {bpw:7.3f} | {gb_exp:9.1f}G | {gb_exp+10.2:10.1f}G | {sum(w_errs)/4:8.4f} | {sum(y_errs)/4:12.4f} | {sum(coss)/4:7.4f}", flush=True)
