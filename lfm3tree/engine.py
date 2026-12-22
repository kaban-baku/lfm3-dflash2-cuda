"""LFM3-1.7B + DFlash2 "draft tree" speculative decoding on one NVIDIA GPU (greedy).

One decoding cycle:
  1. draft:  the DFlash2 drafter fills a 16-row block (anchor + 15 masks) and returns the top-16 candidates per row
             and the selector's path scores (a 16 x 16 lattice);
  2. tree:   on the CPU, a best-first search over the lattice keeps the 15 most likely candidates as a connected tree;
  3. verify: the target checks the anchor and all 15 nodes in ONE forward pass. Each node attends only to the context
             and its own ancestors; the short convolutions gather each node's 6 ancestors;
  4. commit: the accepted path (plus the target's bonus token) is written to the KV caches and conv states, and the
             target's hidden states on that path are injected into the drafter.
Steps 1, 3 and 4 are CUDA graphs (one set per attention-length bucket); the host only sends one small int64 buffer
per step and reads back the lattice and 16 argmax ids.

The target weights are the exact 4-bit values of LFM3-1.7B-QAD-Q4_0.gguf (own Q4_0 tensor-core kernel, q4mm.py).
The drafter is the BF16 DFlash2 checkpoint rounded to Q4_0 here (it only changes which tokens are proposed, never
the output: every emitted token is the target's own greedy choice).

Written from Liquid AI's model cards / config files / blog and llama.cpp's (MIT) LFM3 and DFlash2 graphs.
"""
import heapq
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .tokenizer import LFM3Tokenizer

dev = "cuda"
DT = torch.bfloat16
R = 16    # rows of a draft block (anchor + 15 masks)
RV = 16   # rows of a verify (anchor + 15 tree nodes)
WINDOW = 256  # sliding-window length of the target's sliding-attention layers
TOP_K_MAX = 64  # largest top_k the sampler supports
CLOSE_THINK = "\n</think>\n\n"  # what the chat template puts after a thinking block
SPLIT = 1024  # key split length of the long-context verify / draft attention
EA = torch.ops.aten._efficient_attention_forward  # memory-efficient attention (bias, bottom-right causal, window, LSE)


# ---------------------------------------------------------------- attention helpers (GQA: 16 query heads, 4 KV heads)
def gqa_attn(q, K, V, m):
    """q [T,16,128]; K/V [L,4,128]; m bool [T,L]. Small rows x short cache."""
    T = q.shape[0]; L = K.shape[0]
    qg = q.view(T, 4, 4, 128).permute(1, 2, 0, 3).reshape(4, 4 * T, 128)  # [kv, 4T, d]
    s = torch.bmm(qg, K.permute(1, 2, 0)).float() * (128 ** -0.5)
    s = s.view(4, 4, T, L).masked_fill(~m[None, None], float("-inf"))
    p = torch.softmax(s, -1).to(q.dtype).view(4, 4 * T, L)
    o = torch.bmm(p, V.permute(1, 0, 2))
    return o.view(4, 4, T, 128).permute(2, 0, 1, 3).reshape(T, 16, 128)


def causal_br(q, K, V, window=None):
    """Prefill chunk: q [T,16,128] are the LAST T positions of K/V [L,4,128]; bottom-right causal (+ sliding window of
    `window` keys including self). Batch = KV head, heads = the 4 query heads of its group (stride-0 K/V)."""
    T = q.shape[0]; L = K.shape[0]
    qb = q.view(T, 4, 4, 128).permute(1, 0, 2, 3)
    Kb = K.permute(1, 0, 2)[:, :, None].expand(4, L, 4, 128); Vb = V.permute(1, 0, 2)[:, :, None].expand(4, L, 4, 128)
    o = EA(qb, Kb, Vb, None, None, None, None, None, 0.0, 2, False, scale=128 ** -0.5, window_size=window)[0]
    return o.permute(1, 0, 2, 3).reshape(T, 16, 128)


def split_attn(q, K, V, m):
    """Few rows over a long cache (flash-decoding): each SPLIT-key slice is one batch entry of memory-efficient
    attention; the partial outputs are merged with their log-sum-exp. q [T,16,128]; K/V [L,4,128]; m bool [T,L]."""
    T = q.shape[0]; L = K.shape[0]; S = L // SPLIT; M = 4 * T
    bias = torch.zeros(T, L, device=q.device, dtype=q.dtype).masked_fill_(~m, float("-inf")).repeat(4, 1)  # row g*T+t
    qb = q.view(T, 4, 4, 128).permute(1, 2, 0, 3).reshape(4, M, 128).permute(1, 0, 2)[None].expand(S, M, 4, 128)
    bb = bias.view(M, S, SPLIT).permute(1, 0, 2)[:, None].expand(S, 4, M, SPLIT)
    o, lse = EA(qb, K.view(S, SPLIT, 4, 128), V.view(S, SPLIT, 4, 128), bb, None, None, None, None, 0.0, 0, True, scale=128 ** -0.5)[:2]
    lse = lse[:, :, :M].float()  # [S, 4, M]; a fully masked slice gives -inf (weight 0)
    w = torch.softmax(lse, 0).permute(0, 2, 1)[..., None]
    out = torch.where(w > 0, o.float() * w, 0.0).sum(0)
    return out.to(q.dtype).permute(1, 0, 2).reshape(4, 4, T, 128).permute(2, 0, 1, 3).reshape(T, 16, 128)


def rms(x, w, eps=1e-5):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


# ---------------------------------------------------------------- weights
class Lin:
    """y = x @ W.T. W is a BF16 tensor or an exact Q4_0 tuple ("q4", q uint8 [N,K] in 0..15, d float [N,K/32])."""
    def __init__(self, W):
        if isinstance(W, tuple):
            _, q, d = W; q = q.to(dev).to(torch.int32); d = d.to(dev).float()
            if q.shape[0] % 8 == 0:
                from .q4mm import Q4Lin
                self.k = Q4Lin(q, d); return
            W = ((q.float() - 8) * d.repeat_interleave(32, 1)).to(DT)
        self.k = None; self.W = W.contiguous()

    def __call__(self, x):
        return self.k(x) if self.k is not None else x @ self.W.T


def load_gguf(path):
    """LFM3 QAD-Q4_0 GGUF -> dict with HF names. Q4_0 matrices stay exact as ("q4", q, d); the rest becomes BF16."""
    import gguf
    r = gguf.GGUFReader(path); w = {}
    m = {"attn_norm": "operator_norm", "post_attention_norm": "post_operator_norm", "ffn_norm": "ffn_norm",
         "post_ffw_norm": "post_ffn_norm", "shortconv.in_proj": "conv.in_proj", "shortconv.out_proj": "conv.out_proj",
         "shortconv.conv": "conv.conv", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
         "attn_gate": "self_attn.gate_proj", "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
         "attn_k_norm": "self_attn.k_norm", "ffn_gate": "feed_forward.w1", "ffn_up": "feed_forward.w3", "ffn_down": "feed_forward.w2"}
    for t in r.tensors:
        nm = t.name
        if nm == "token_embd.weight": key = "embed_tokens.weight"
        elif nm == "output_norm.weight": key = "embedding_norm.weight"
        elif nm.startswith("blk."):
            _, l, rest = nm.split(".", 2); key = f"layers.{l}.{m[rest.rsplit('.', 1)[0]]}.weight"
        else: continue
        if t.tensor_type.name == "Q4_0":
            raw = np.asarray(t.data).reshape(-1, 18)  # per block: f16 scale, 16 bytes of nibbles
            dsc = raw[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
            qs = raw[:, 2:]; q = np.concatenate([qs & 15, qs >> 4], 1)  # elements 0-15 low nibbles, 16-31 high
            N, K = int(t.shape[1]), int(t.shape[0])
            w[key] = ("q4", torch.from_numpy(q.reshape(N, K).astype(np.uint8)), torch.from_numpy(dsc.reshape(N, K // 32)))
        else:
            arr = gguf.quants.dequantize(t.data, t.tensor_type)
            w[key] = torch.from_numpy(np.array(arr, dtype=np.float32)).to(DT).to(dev)
    return w


def q40(W):
    """Round-to-nearest Q4_0 (group 32, w = d * (q - 8)) of a BF16 matrix, in row chunks to keep VRAM low."""
    N, K = W.shape; qs, ds = [], []
    for r0 in range(0, N, 4096):
        g = W[r0:r0 + 4096].float().view(-1, K // 32, 32)
        mx = g.gather(-1, g.abs().argmax(-1, keepdim=True))  # signed value of the largest magnitude
        d = mx / -8; inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
        qs.append((g * inv + 8.5).floor().clamp(0, 15).to(torch.uint8).view(-1, K)); ds.append(d.view(-1, K // 32))
    return ("q4", torch.cat(qs), torch.cat(ds))


def cat_w(ws):
    if isinstance(ws[0], tuple): return ("q4", torch.cat([x[1] for x in ws], 0), torch.cat([x[2] for x in ws], 0))
    return torch.cat(ws, 0)


# ---------------------------------------------------------------- target (LFM3-1.7B)
class Target:
    def __init__(self, gguf_path, hf_dir, taps, lmax):
        cfg = json.load(open(os.path.join(hf_dir, "config.json")))
        w = load_gguf(gguf_path)
        self.types = cfg["layer_types"]; self.hd = 128; self.D = 2048
        self.embed = w["embed_tokens.weight"]; self.head = Lin(self.embed)  # tied LM head (Q6_K in the GGUF -> BF16)
        self.fnorm = w["embedding_norm.weight"]
        self.L = []
        for l, lt in enumerate(self.types):
            p = f"layers.{l}."; d = {"type": lt}
            for n in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"]:
                d[n] = w[p + n + ".weight"]
            d["w13"] = Lin(cat_w([w[p + "feed_forward.w1.weight"], w[p + "feed_forward.w3.weight"]]))
            d["w2"] = Lin(w[p + "feed_forward.w2.weight"])
            if lt == "conv":
                d["inp"] = Lin(w[p + "conv.in_proj.weight"]); d["out"] = Lin(w[p + "conv.out_proj.weight"])
                cw = w[p + "conv.conv.weight"]; d["cw"] = (cw[:, 0, :] if cw.dim() == 3 else cw).float().contiguous()  # [D, 7]
            else:
                d["qkvg"] = Lin(cat_w([w[p + "self_attn." + n + "_proj.weight"] for n in ["q", "k", "v", "gate"]]))
                d["o"] = Lin(w[p + "self_attn.o_proj.weight"])
                d["qn"], d["kn"] = w[p + "self_attn.q_norm.weight"], w[p + "self_attn.k_norm.weight"]
                rp = cfg["rope_parameters"][lt]
                ang = int(rp.get("partial_rotary_factor", 1.0) * self.hd) // 2
                inv = 1.0 / (rp["rope_theta"] ** (torch.arange(0, 2 * ang, 2, dtype=torch.float32) / self.hd))
                d["inv"] = torch.cat([inv, torch.zeros(self.hd // 2 - ang)]).to(dev)  # NEOX RoPE, partial for full layers
                d["K"] = torch.zeros(lmax, 4, self.hd, device=dev, dtype=DT); d["V"] = torch.zeros(lmax, 4, self.hd, device=dev, dtype=DT)
            self.L.append(d)
        self.taps = taps
        self.conv_state = torch.zeros(sum(t == "conv" for t in self.types), 6, self.D, device=dev, dtype=DT)
        del w

    def forward(self, tok, pos, slots, cidx, mf, ms, Lb, need_logits=True, prefill=False, win=None):
        """Rows tok/pos [T] write their K/V into cache slots [T] and attend over cache[:Lb] with masks mf/ms [T, Lb]
        (full / sliding layers). cidx [T, 6] indexes cat(conv_state[6], rows[T]) for each row's 6 previous inputs.
        prefill: rows are the last T positions (causal + window inside the attention kernel). win: (key slots,
        mask) of the 256 + RV keys the sliding layers need during verify."""
        from .fused import ext
        fe = ext(); T = tok.shape[0]; D = self.D
        x = self.embed[tok].contiguous()
        h = torch.empty_like(x); fe.rms1(x, self.L[0]["operator_norm"], h)
        kv_new, bx_new, taps = [], [], []
        ci = 0; nl = len(self.L)
        for l, d in enumerate(self.L):
            if d["type"] == "conv":
                y = d["inp"](h).contiguous()
                bx = torch.empty(T, D, device=dev, dtype=DT); z = torch.empty(T, D, device=dev, dtype=DT)
                fe.conv7(y, self.conv_state[ci], cidx.contiguous(), d["cw"], bx, z)
                o = d["out"](z); bx_new.append(bx); ci += 1
            else:
                y = d["qkvg"](h).contiguous()
                q = torch.empty(T, 16, 128, device=dev, dtype=DT); k = torch.empty(T, 4, 128, device=dev, dtype=DT)
                v = torch.empty(T, 4, 128, device=dev, dtype=DT); g = torch.empty(T, 16, device=dev, dtype=DT)
                fe.qk_prep(y, d["qn"], d["kn"], d["inv"], pos.contiguous(), q, k, v, g)
                d["K"].index_copy_(0, slots, k); d["V"].index_copy_(0, slots, v)
                sl = d["type"] == "sliding_attention"
                if prefill: a = causal_br(q, d["K"][:Lb], d["V"][:Lb], WINDOW if sl else None)
                elif sl and win is not None: a = gqa_attn(q, d["K"][win[0]], d["V"][win[0]], win[1])
                elif Lb >= 4096: a = split_attn(q, d["K"][:Lb], d["V"][:Lb], ms if sl else mf)
                else: a = gqa_attn(q, d["K"][:Lb], d["V"][:Lb], ms if sl else mf)
                o = d["o"]((a * g[..., None]).reshape(T, -1)); kv_new.append((k, v))
            hf = torch.empty_like(x); fe.add_rms2(x, o.contiguous(), d["post_operator_norm"], d["ffn_norm"], hf)
            mm = d["w2"](fe.silu_mul(d["w13"](hf).contiguous()))
            nw = self.L[l + 1]["operator_norm"] if l + 1 < nl else self.fnorm
            h = torch.empty_like(x); fe.add_rms2(x, mm.contiguous(), d["post_ffn_norm"], nw, h)
            if l in self.taps: taps.append(x.clone())
        logits = self.head(h).float() if need_logits else None
        return logits, torch.cat(taps, -1), kv_new, bx_new


# ---------------------------------------------------------------- drafter (LFM3-1.7B-DFlash2)
class Drafter:
    def __init__(self, drafter_dir, embed, lmax):
        cfg = json.load(open(os.path.join(drafter_dir, "config.json"))); self.cfg = cfg
        f = safe_open(os.path.join(drafter_dir, "model.safetensors"), "pt", device=dev)
        w = {k: f.get_tensor(k).to(DT) for k in f.keys()}
        Q = lambda W: Lin(q40(W))
        self.embed = embed; self.head = Q(embed)  # the drafter's own Q4_0 copy of the tied LM head
        self.fc = Q(w["fc.weight"]); self.hn = w["hidden_norm.weight"]; self.norm = w["norm.weight"]
        self.sel_h = Lin(w["candidate_selector.hidden_projection.weight"])
        self.P = w["candidate_selector.predecessor_codebook"]; self.S = w["candidate_selector.successor_codebook"]
        self.G = cfg["conv_group_size"]
        self.inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, 128, 2, device=dev, dtype=torch.float32) / 128))
        self.L = []
        for l in range(cfg["num_hidden_layers"]):
            p = f"layers.{l}."; d = {}
            d["in_n"], d["post_n"] = w[p + "input_layernorm.weight"], w[p + "post_attention_layernorm.weight"]
            d["qn"], d["kn"] = w[p + "self_attn.q_layernorm.weight"], w[p + "self_attn.k_layernorm.weight"]
            d["qkv"] = Q(torch.cat([w[p + "self_attn.q_proj.weight"], w[p + "self_attn.k_proj.weight"], w[p + "self_attn.v_proj.weight"]], 0))
            d["kv"] = Q(torch.cat([w[p + "self_attn.k_proj.weight"], w[p + "self_attn.v_proj.weight"]], 0))
            d["o"] = Q(w[p + "self_attn.out_proj.weight"])
            d["akp"] = Lin(w[p + "attention_conv.kernel_projection.weight"]); d["abase"] = w[p + "attention_conv.base_kernel"]
            d["mkp"] = Lin(w[p + "mlp_conv.kernel_projection.weight"]); d["mbase"] = w[p + "mlp_conv.base_kernel"]
            d["w13"] = Q(torch.cat([w[p + "mlp.w1.weight"], w[p + "mlp.w3.weight"]], 0)); d["w2"] = Q(w[p + "mlp.w2.weight"])
            d["K"] = torch.zeros(lmax, 4, 128, device=dev, dtype=DT); d["V"] = torch.zeros(lmax, 4, 128, device=dev, dtype=DT)
            self.L.append(d)
        del w

    def rope(self, x, pos):  # interleaved pairs
        ang = pos.float()[:, None] * self.inv[None]; c, s = ang.cos()[:, None], ang.sin()[:, None]
        xf = x.float(); a, b = xf[..., 0::2], xf[..., 1::2]
        return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2).to(x.dtype)

    def inject(self, taps, pos):  # target hidden states [T, 5 * 2048] at positions pos [T] -> drafter K/V
        h = rms(self.fc(taps), self.hn)
        for d in self.L:
            y = d["kv"](h); k = rms(y[:, :512].view(-1, 4, 128), d["kn"]); v = y[:, 512:].view(-1, 4, 128)
            d["K"][pos] = self.rope(k, pos); d["V"][pos] = v

    def conv(self, x, dyn, base, side):  # dynamic 2-tap convolution along the block
        T, D = x.shape; ng = D // self.G
        wt = dyn.view(T, 2, 2, ng)[:, side].repeat_interleave(self.G, -1) + base[side][None]
        prev = torch.cat([torch.zeros(1, D, device=dev, dtype=x.dtype), x[:-1]], 0)
        return wt[:, 0] * x + wt[:, 1] * prev

    def block(self, toks, pos, cmask, Lb):
        """toks/pos [R]; cmask [R, Lb]. Returns the top-16 candidates per row [R, 16] and path scores [R, 16, 16]
        (score of candidate j at row r given candidate p at row r-1; row 1 is conditioned on the anchor)."""
        x = self.embed[toks]
        for d in self.L:
            nn_ = rms(x, d["in_n"]); dyn = d["akp"](nn_); nn_ = self.conv(nn_, dyn, d["abase"], 0)
            y = d["qkv"](nn_)
            q = self.rope(rms(y[:, :2048].view(R, 16, 128), d["qn"]), pos)
            k = self.rope(rms(y[:, 2048:2560].view(R, 4, 128), d["kn"]), pos); v = y[:, 2560:].view(R, 4, 128)
            d["K"].index_copy_(0, pos, k); d["V"].index_copy_(0, pos, v)
            a = (split_attn if Lb >= 4096 else gqa_attn)(q, d["K"][:Lb], d["V"][:Lb], cmask)
            x = x + self.conv(d["o"](a.reshape(R, -1)), dyn, d["abase"], 1)
            hn = rms(x, d["post_n"]); dyn2 = d["mkp"](hn); hn = self.conv(hn, dyn2, d["mbase"], 0)
            a1, a3 = d["w13"](hn).chunk(2, -1)
            x = x + self.conv(d["w2"](F.silu(a1) * a3), dyn2, d["mbase"], 1)
        hf = rms(x, self.norm)
        top = self.head(hf).float().topk(16, -1); cand, unary = top.indices, top.values
        gate = self.sel_h(hf).float()
        prev = torch.cat([cand[:1], toks[:1, None].expand(1, 16), cand[1:-1]], 0)  # predecessor candidates of each row
        cond = self.P[prev].float() * gate[:, None, :]
        scores = torch.einsum("rpk,rjk->rpj", cond, self.S[cand].float()) + unary[:, None, :]
        return cand, scores


def build_tree(cand, scores, nodes):
    """Best-first draft tree over the lattice (numpy cand [R,16], scores [R,16,16]): the `nodes` candidates with the
    highest path log-probability, which always form a connected tree. Returns tokens, parent index (-1 = anchor),
    depth."""
    lsm = scores - scores.max(-1, keepdims=True); lsm = lsm - np.log(np.exp(lsm).sum(-1, keepdims=True))
    toks, par, dep = [], [], []
    heap = [(-lsm[1, 0, j], 1, j, -1) for j in range(16)]; heapq.heapify(heap)
    while heap and len(toks) < nodes:
        nlp, p, j, pa = heapq.heappop(heap)
        i = len(toks); toks.append(int(cand[p, j])); par.append(pa); dep.append(p)
        if p + 1 < R:
            row = lsm[p + 1, j]
            for jj in np.argsort(-row)[:6]:  # children beyond the best few never win a 15-node budget
                heapq.heappush(heap, (nlp - row[jj], p + 1, int(jj), i))
    return toks, par, dep


def find_loop(seq, min_span=150, max_period=300):
    """Period p if seq ends with the same p tokens repeated over at least min_span tokens (and at least 3 times)."""
    L = len(seq)
    for p in range(1, min(max_period, L // 3) + 1):
        if seq[-1] != seq[-1 - p]: continue
        reps = max(3, -(-min_span // p))
        if L >= p * reps and seq[L - p * (reps - 1):] == seq[L - p * reps:L - p]: return p
    return 0


def _flat(x):
    """Tensors of a nested tuple / list, in order."""
    if torch.is_tensor(x): return [x]
    return [t for y in x for t in _flat(y)]


# ---------------------------------------------------------------- engine
class Engine:
    def __init__(self, gguf_path, hf_dir, drafter_dir, nodes=15, max_context=32768, prefill_chunk=2048):
        assert nodes <= RV - 1
        self.lmax = max_context
        self.buckets = [b for b in (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072) if b <= max_context]
        self.tok = LFM3Tokenizer(hf_dir)
        taps = json.load(open(os.path.join(drafter_dir, "config.json")))["target_layer_ids"]
        self.t = Target(gguf_path, hf_dir, taps, max_context)
        self.d = Drafter(drafter_dir, self.t.embed, max_context)
        self.nodes = nodes; self.chunk = prefill_chunk
        self.mask_id = self.tok.token_to_id("<|pad|>"); self.eos = self.tok.eos_token_id
        o = {}; off = 0
        for name, size in [("tok", RV), ("dep", RV), ("anc", RV * RV), ("ci", RV * 6), ("path", RV), ("last", 1),
                           ("anchor", 1), ("n", 1), ("nold", 1)]:
            o[name] = (off, off + size); off += size
        self.o = o
        self.hb = torch.zeros(off, dtype=torch.long).pin_memory(); self.db = torch.zeros(off, dtype=torch.long, device=dev)
        self.ar = torch.arange(RV, device=dev); self.arw = torch.arange(WINDOW + RV, device=dev)
        self.ar16 = torch.arange(R, device=dev); self.kp = torch.arange(max_context, device=dev)
        self.G = {}; self.prefill_s = 0.0; self.prompt_n = 0
        # sampling state (read inside the verify graph): tokens seen so far (repetition penalty), [temperature,
        # penalty], and fresh uniform noise per cycle. temperature 0 = greedy.
        nv = self.t.embed.shape[0]
        self.seen = torch.zeros(nv, device=dev); self.sp = torch.tensor([0.0, 1.0], device=dev)
        self.noise = torch.rand(RV, TOP_K_MAX, device=dev); self.kt = torch.tensor(TOP_K_MAX, device=dev)
        self.ark = torch.arange(TOP_K_MAX, device=dev)
        torch.cuda.empty_cache()

    def v(self, name, t=None):
        a, b = self.o[name]; return (t if t is not None else self.db)[a:b]

    def bucket(self, n):
        for b in self.buckets:
            if n + max(RV, R) + 1 <= b: return b
        raise ValueError("context full")

    # graph bodies -------------------------------------------------------------------------------------------------
    def _verify(self, Lb, sample=False):
        n = self.v("n"); pos = n + self.v("dep"); kp = self.kp[:Lb]
        ctx = kp[None] < n; rel = kp - n; inw = (rel >= 0) & (rel < RV)
        am = self.v("anc").view(RV, RV) != 0
        tree = am[:, rel.clamp(0, RV - 1)] & inw[None]  # tree rows sit in cache slots n .. n+RV-1
        mf = ctx | tree; ms = (ctx & (kp[None] > pos[:, None] - WINDOW)) | tree
        kw = n - WINDOW + self.arw  # the sliding layers only read cache[n-256, n+RV)
        rw = kw - n; tw = am[:, rw.clamp(0, RV - 1)] & ((rw >= 0) & (rw < RV))[None]
        msw = ((kw >= 0) & (kw < n) & (kw[None] > pos[:, None] - WINDOW)) | tw
        logits, taps, kv, bx = self.t.forward(self.v("tok"), pos, n + self.ar, self.v("ci").view(RV, 6), mf, ms, Lb,
                                              win=(kw.clamp(min=0), msw))
        self.ver_state = (taps, kv, bx)
        top = logits.topk(2, -1).values; self.margin = top[:, 0] - top[:, 1]
        if not sample: return logits.argmax(-1)
        # repetition penalty (HF style): every token in the context or on the row's own path in the tree
        tok = self.v("tok"); pen = self.seen[None].expand(RV, -1).clone()
        pen.scatter_reduce_(1, tok[None].expand(RV, RV), am.float(), reduce="amax")
        rp = self.sp[1]; lg = torch.where(pen > 0, torch.where(logits > 0, logits / rp, logits * rp), logits)
        greedy = lg.argmax(-1)
        tv, ti = lg.topk(TOP_K_MAX, -1)  # top-k (the k actually used is masked below), then Gumbel-max sampling
        tv = torch.where(self.ark < self.kt, tv, torch.full_like(tv, -float("inf")))
        g = tv / self.sp[0].clamp(min=1e-6) - torch.log(-torch.log(self.noise.clamp(1e-10, 1 - 1e-7)))
        samp = ti.gather(1, g.argmax(-1, keepdim=True))[:, 0]
        return torch.where(self.sp[0] > 0, samp, greedy)

    def _commit(self):
        taps, kv, bx = self.ver_state
        path = self.v("path"); last = self.v("last"); cpos = self.v("nold") + self.ar
        ci = self.v("ci").view(RV, 6); ai = cj = 0
        for d in self.t.L:
            if d["type"] == "conv":
                seq = torch.cat([self.t.conv_state[cj], bx[cj]], 0)
                hist = torch.cat([seq[ci[last][0]], bx[cj][last]], 0)  # the last accepted row's 6 ancestors + itself
                self.t.conv_state[cj].copy_(hist[1:]); cj += 1
            else:
                kk, vv = kv[ai]
                d["K"].index_copy_(0, cpos, kk[path]); d["V"].index_copy_(0, cpos, vv[path]); ai += 1
        self.d.inject(taps[path], cpos)
        self.seen.index_fill_(0, self.v("tok")[path], 1.0)

    def _draft(self, Lb):
        n = self.v("n")
        tok = torch.where(self.ar16 == 0, self.v("anchor"), torch.full_like(self.ar16, self.mask_id))
        m = (self.kp[:Lb][None] < n + R).expand(R, Lb)
        return self.d.block(tok, n + self.ar16, m, Lb)

    def capture(self):
        """Capture the verify / commit / draft CUDA graphs for every attention-length bucket (shared memory pool)."""
        pool = torch.cuda.graph_pool_handle()
        self.db.zero_(); self.db[self.o["anc"][0]:self.o["anc"][1]].view(RV, RV).fill_diagonal_(1)
        for Lb in self.buckets:
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2): self._verify(Lb, True); self._verify(Lb); self._commit(); self._draft(Lb)
            torch.cuda.current_stream().wait_stream(s)
            G = {"gv": torch.cuda.CUDAGraph(), "gs": torch.cuda.CUDAGraph(), "gc": torch.cuda.CUDAGraph(), "gd": torch.cuda.CUDAGraph()}
            with torch.cuda.graph(G["gv"], pool=pool): G["ov"] = self._verify(Lb); G["om"] = self.margin
            vs = self.ver_state  # the commit graph reads these buffers, so the sampling graph copies its state into them
            with torch.cuda.graph(G["gs"], pool=pool):
                G["os"] = self._verify(Lb, True)
                for dst, src in zip(_flat(vs), _flat(self.ver_state)): dst.copy_(src)
            self.ver_state = vs
            with torch.cuda.graph(G["gc"], pool=pool): self._commit()
            with torch.cuda.graph(G["gd"], pool=pool): G["od"] = self._draft(Lb)
            self.G[Lb] = G
        self.reset()

    def reset(self):
        for d in self.t.L:
            if "K" in d: d["K"].zero_(); d["V"].zero_()
        for d in self.d.L: d["K"].zero_(); d["V"].zero_()
        self.t.conv_state.zero_()

    def send(self):
        self.db.copy_(self.hb, non_blocking=True)

    # prompt -------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, ids, chunk=None, nll=False, nll_from=0):
        """Run ids (positions 0..) through the target in chunks: K/V go to their positions, conv states roll, the
        tapped hidden states go to the drafter. nll=True returns the summed negative log-likelihood of the
        predictions made at positions >= nll_from, and their count."""
        t = self.t; chunk = chunk or self.chunk; tot = 0.0; cnt = 0
        for c0 in range(0, len(ids), chunk):
            cid = ids[c0:c0 + chunk]; T = len(cid)
            tok = torch.tensor(cid, device=dev); pos = torch.arange(c0, c0 + T, device=dev); Lb = c0 + T
            ci = torch.tensor([[6 + j for j in range(i - 6, i)] for i in range(T)], device=dev).view(T, 6)
            logits, taps, kv, bx = t.forward(tok, pos, pos, ci, None, None, Lb, need_logits=nll, prefill=True)
            for j in range(len(bx)):
                t.conv_state[j].copy_(torch.cat([t.conv_state[j], bx[j]], 0)[-6:])
            self.d.inject(taps, pos)
            if nll:
                tgt = ids[c0 + 1:c0 + T + 1]; k = len(tgt); s = max(0, nll_from - c0)
                lp = torch.log_softmax(logits[:k].float(), -1).gather(1, torch.tensor(tgt, device=dev)[:, None])[:, 0]
                tot += -lp[s:].sum().item(); cnt += max(0, k - s)
            del logits, taps, kv, bx
        return tot, cnt

    def encode(self, prompt):
        msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        return self.tok.encode_chat(msgs)

    # decoding -----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def set_sampling(self, temperature=0.0, top_k=50, repetition_penalty=1.0, seed=None):
        """temperature 0 = greedy. LFM3's model card recommends temperature 0.1, top_k 50, repetition_penalty 1.1."""
        assert 1 <= top_k <= TOP_K_MAX, f"top_k must be 1..{TOP_K_MAX}"
        self.sp.copy_(torch.tensor([float(temperature), float(repetition_penalty)])); self.kt.fill_(int(top_k))
        self.sampling = temperature > 0
        self.vg, self.vo = ("gs", "os") if self.sampling or repetition_penalty != 1.0 else ("gv", "ov")
        if seed is not None: torch.cuda.manual_seed(seed)

    def generate(self, prompt, max_new, ids=None, stream=None, use_drafter=True, think_budget=None, loop_guard=False,
                 temperature=0.0, top_k=50, repetition_penalty=1.0, seed=None):
        """Greedy decoding with the draft tree. Returns (token ids, cycles, decode seconds); self.prefill_s and
        self.prompt_n describe the prompt; self.finish is "stop", "length", "loop" or "context".
        stream(new_ids) is called after every cycle.
        think_budget: close the thinking (insert CLOSE_THINK) after this many thinking tokens.
        loop_guard: if the thinking falls into a repetition loop, close it at once; if the answer loops, stop.
        temperature / top_k / repetition_penalty: sampling (temperature 0 = greedy). Each tree node samples from the
        target's own distribution and the draft is accepted only where it matches, so the output follows the
        target's sampling distribution exactly; the drafter only changes the speed."""
        ids = ids if ids is not None else self.encode(prompt)
        if len(ids) + max_new + 2 * RV + 2 >= self.lmax: raise ValueError(f"prompt + max_new exceeds the context ({self.lmax})")
        self.reset(); self.set_sampling(temperature, top_k, repetition_penalty, seed)
        self.seen.zero_(); self.seen[torch.tensor(ids, device=dev)] = 1.0
        torch.cuda.synchronize(); tp = time.time()
        self.prefill(ids[:-1])
        torch.cuda.synchronize(); self.prefill_s = time.time() - tp; self.prompt_n = len(ids)
        n = len(ids) - 1; anchor = ids[-1]; out = []; cycles = 0
        hb = self.hb; V = lambda name: self.v(name, hb)
        anc = np.zeros((RV, RV), np.int64); ci = np.zeros((RV, 6), np.int64)
        V("anchor")[0] = anchor; V("n")[0] = n; self.send()
        G = self.G[self.bucket(n)]
        if use_drafter: G["gd"].replay(); cand, scores = G["od"][0].cpu().numpy(), G["od"][1].cpu().numpy()
        think_id, end_think = self.tok.token_to_id("<think>"), self.tok.token_to_id("</think>")
        thinking = ids[-1] == think_id; think_n = 0; self.finish = "length"; self.forced_close = None
        close = self.tok.encode(CLOSE_THINK)
        torch.cuda.synchronize(); t0 = time.time()
        while len(out) < max_new:
            tree_t, tree_p, tree_d = build_tree(cand, scores, self.nodes) if use_drafter else ([], [], [])
            k = len(tree_t); rows_tok = [anchor] + tree_t + [anchor] * (RV - 1 - k)
            parent = [-1] + [p + 1 if p >= 0 else 0 for p in tree_p] + [0] * (RV - 1 - k)
            depth = [0] + tree_d + [0] * (RV - 1 - k)
            anc[:] = 0; ci[:] = 0
            for i in range(RV):
                if i > k: anc[i, i] = 1; ci[i] = range(6); continue  # padding rows
                path = []; j = i
                while j >= 0:
                    anc[i, j] = 1
                    if j != i and len(path) < 6: path.append(6 + j)  # conv input of an ancestor row
                    j = parent[j] if j > 0 else -1
                st = 5
                while len(path) < 6: path.append(st); st -= 1  # older inputs come from the conv state
                ci[i] = path[::-1]
            V("tok")[:] = torch.from_numpy(np.array(rows_tok)); V("dep")[:] = torch.from_numpy(np.array(depth))
            V("anc")[:] = torch.from_numpy(anc.ravel()); V("ci")[:] = torch.from_numpy(ci.ravel()); V("n")[0] = n
            G = self.G[self.bucket(n)]
            if self.sampling: self.noise.uniform_()
            self.send(); G[self.vg].replay(); am = G[self.vo].tolist()
            ch = {}
            for i in range(1, k + 1): ch.setdefault(parent[i], {})[rows_tok[i]] = i
            path = [0]; cur = 0
            while am[cur] in ch.get(cur, {}):  # follow the target's own greedy choices through the tree
                cur = ch[cur][am[cur]]; path.append(cur)
            bonus = am[cur]
            new = [rows_tok[i] for i in path[1:]] + [bonus]
            out += new; cycles += 1
            V("path")[:] = torch.tensor(path + [path[-1]] * (RV - len(path))); V("last")[0] = cur
            V("nold")[0] = n; n += len(path); anchor = bonus; V("n")[0] = n; V("anchor")[0] = anchor
            self.send(); G["gc"].replay()
            if self.eos in new: out = out[:out.index(self.eos) + 1]
            if stream: stream(new if self.eos not in new else new[:new.index(self.eos)])
            if self.eos in new: self.finish = "stop"; break
            if n + 2 * RV + 2 >= self.lmax: self.finish = "context"; break
            if thinking:
                if end_think in new: thinking = False
                else:
                    think_n += len(new)
                    why = "budget" if think_budget is not None and think_n >= think_budget else \
                          "loop" if loop_guard and find_loop(out[-1200:]) else None
                    if why:  # close the thinking: feed CLOSE_THINK as accepted tokens, then go on
                        if n + len(close) + 2 * RV + 2 >= self.lmax: self.finish = "context"; break
                        am = self._chain([anchor] + close, n)
                        n += len(close) + 1; anchor = am[len(close)]
                        new = close + [anchor]; out += new; thinking = False; self.forced_close = (why, len(out))
                        if stream: stream(new if anchor != self.eos else close)
                        if anchor == self.eos: self.finish = "stop"; break
                        V("anchor")[0] = anchor; V("n")[0] = n; self.send()
            elif loop_guard and find_loop(out[-600:]):
                self.finish = "loop"; break
            G = self.G[self.bucket(n)]
            if use_drafter: G["gd"].replay(); cand, scores = G["od"][0].cpu().numpy(), G["od"][1].cpu().numpy()
        torch.cuda.synchronize(); dt = time.time() - t0
        return out[:max_new], cycles, dt

    def _chain(self, rows, n):
        """Verify and commit a plain chain of rows (len <= RV) at positions n..; returns the target's argmax per row."""
        k = len(rows); V = lambda nm: self.v(nm, self.hb)
        anc = np.tril(np.ones((RV, RV), np.int64)); ci = np.array([[6 + j for j in range(i - 6, i)] for i in range(RV)])
        V("tok")[:] = torch.tensor(rows + [rows[-1]] * (RV - k)); V("dep")[:] = torch.arange(RV)
        V("anc")[:] = torch.from_numpy(anc.ravel()); V("ci")[:] = torch.from_numpy(ci.ravel()); V("n")[0] = n
        G = self.G[self.bucket(n)]
        if getattr(self, "sampling", False): self.noise.uniform_()
        self.send(); G[self.vg].replay(); am = G[self.vo].tolist(); self.last_margin = G["om"].tolist()
        V("path")[:] = torch.arange(RV); V("last")[0] = k - 1; V("nold")[0] = n; V("n")[0] = n + k
        self.send(); G["gc"].replay()
        return am

    @torch.no_grad()
    def teacher_forced(self, prompt, ref_ids):
        """Feed a reference continuation in RV-token chains and compare the target's argmax at every position.
        Returns (agree, total, margins at disagreements)."""
        ids = self.encode(prompt); self.reset(); self.set_sampling(0.0); self.prefill(ids[:-1])
        seq = [ids[-1]] + ref_ids; n = len(ids) - 1
        agree = tot = 0; bad = []
        for c0 in range(0, len(seq) - 1, RV):
            rows = seq[c0:c0 + RV]; k = len(rows)
            if n + 2 * RV + 1 >= self.lmax: break
            am = self._chain(rows, n); mg = self.last_margin
            for i in range(k):
                if c0 + i + 1 < len(seq):
                    tot += 1
                    if am[i] == seq[c0 + i + 1]: agree += 1
                    else: bad.append(mg[i])
            n += k
        return agree, tot, bad
