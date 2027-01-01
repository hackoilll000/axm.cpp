#!/usr/bin/env python3
"""
Deterministic synthetic GGUF v3 generator & pure-Python F32 reference engine
for AXM.cpp Phase 1 hard verification gate (stdlib only, no numpy required).

Generates:
  - tests/tiny_llama.gguf   (2-layer Llama, mixed F32/F16/Q4_0/Q4_1/Q8_0/Q4_K/Q6_K, BPE + UTF-8)
  - tests/tiny_spm.gguf     (SentencePiece/Unigram vocab with scores & U+2581 spaces)
  - tests/tiny_qwen3.gguf   (1-layer Qwen3 with Neox RoPE, QKV bias, QK-Norm)
  - tests/tiny_gemma2.gguf  (1-layer Gemma2 with sqrt(dim), +1.0 RMSNorm, GeGLU, softcapping, tied embd)
  - tests/tiny_refs.json    (Exact F32 reference logits, greedy token IDs, and test metadata)
"""
import json
import math
import os
import random
import struct

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3

T_UINT8 = 0
T_INT32 = 5
T_FLOAT32 = 6
T_STRING = 8
T_ARRAY = 9
T_UINT64 = 10

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q4_1 = 3
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14


def f32_to_f16_bits(x: float) -> int:
    """Exact IEEE-754 float32 -> float16 uint16 round-to-nearest-even."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    sign = (bits >> 16) & 0x8000
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        return sign | (0x7E00 if mant else 0x7C00)
    e16 = exp - 112
    if e16 >= 31:
        return sign | 0x7C00
    if e16 <= 0:
        if e16 < -10:
            return sign
        m = mant | 0x800000
        shift = 14 - e16
        return sign | ((m + (1 << (shift - 1))) >> shift)
    h = sign | (e16 << 10) | (mant >> 13)
    rem = mant & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (h & 1)):
        h += 1
    return h & 0xFFFF


def f16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


# ---- Quant encoders + exact F32 reference dequantizers ----

def encode_f32(vals):
    raw = struct.pack("<" + "f" * len(vals), *vals)
    ref = list(struct.unpack("<" + "f" * len(vals), raw))
    return raw, ref


def encode_f16(vals):
    hs = [f32_to_f16_bits(v) for v in vals]
    raw = struct.pack("<" + "H" * len(hs), *hs)
    ref = [f16_bits_to_f32(h) for h in hs]
    return raw, ref


def encode_q4_0(vals):
    assert len(vals) % 32 == 0
    raw = bytearray()
    ref = [0.0] * len(vals)
    for b in range(len(vals) // 32):
        blk = vals[b * 32 : (b + 1) * 32]
        amax = max(abs(v) for v in blk)
        d = amax / -8.0 if amax > 0 else 0.0
        dh = f32_to_f16_bits(d)
        df = f16_bits_to_f32(dh)
        inv = (1.0 / df) if df != 0.0 else 0.0
        qs = [0] * 32
        for i in range(32):
            q = int(round(blk[i] * inv)) + 8
            q = max(0, min(15, q))
            qs[i] = q
            ref[b * 32 + i] = df * (q - 8)
        raw.extend(struct.pack("<H", dh))
        for j in range(16):
            raw.append((qs[j] & 0xF) | ((qs[j + 16] & 0xF) << 4))
    return bytes(raw), ref


def encode_q4_1(vals):
    assert len(vals) % 32 == 0
    raw = bytearray()
    ref = [0.0] * len(vals)
    for b in range(len(vals) // 32):
        blk = vals[b * 32 : (b + 1) * 32]
        vmin = min(blk)
        vmax = max(blk)
        d = (vmax - vmin) / 15.0 if vmax > vmin else 0.0
        dh = f32_to_f16_bits(d)
        mh = f32_to_f16_bits(vmin)
        df = f16_bits_to_f32(dh)
        mf = f16_bits_to_f32(mh)
        inv = (1.0 / df) if df != 0.0 else 0.0
        qs = [0] * 32
        for i in range(32):
            q = int(round((blk[i] - mf) * inv))
            q = max(0, min(15, q))
            qs[i] = q
            ref[b * 32 + i] = df * q + mf
        raw.extend(struct.pack("<HH", dh, mh))
        for j in range(16):
            raw.append((qs[j] & 0xF) | ((qs[j + 16] & 0xF) << 4))
    return bytes(raw), ref


def encode_q8_0(vals):
    assert len(vals) % 32 == 0
    raw = bytearray()
    ref = [0.0] * len(vals)
    for b in range(len(vals) // 32):
        blk = vals[b * 32 : (b + 1) * 32]
        amax = max(abs(v) for v in blk)
        d = amax / 127.0 if amax > 0 else 0.0
        dh = f32_to_f16_bits(d)
        df = f16_bits_to_f32(dh)
        inv = (1.0 / df) if df != 0.0 else 0.0
        raw.extend(struct.pack("<H", dh))
        for i in range(32):
            q = int(round(blk[i] * inv))
            q = max(-127, min(127, q))
            raw.append(q & 0xFF)
            ref[b * 32 + i] = df * q
    return bytes(raw), ref


def pack_q4k_scales(sc, mn):
    """Pack 8x6-bit scales and 8x6-bit mins into GGML Q4_K 12-byte format."""
    scales = bytearray(12)
    for j in range(8):
        if j < 4:
            scales[j] = sc[j] & 63
            scales[j + 4] = mn[j] & 63
        else:
            scales[j + 4] = (sc[j] & 0xF) | ((mn[j] & 0xF) << 4)
            scales[j - 4] |= ((sc[j] >> 4) & 3) << 6
            scales[j] |= ((mn[j] >> 4) & 3) << 6
    return bytes(scales)


def get_scale_min_k4(j, scales):
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return (
        (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
        (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
    )


def encode_q4_k(vals, rng):
    """Deterministic valid Q4_K super-blocks (144B / 256 weights) covering full 6-bit scale/min range."""
    assert len(vals) % 256 == 0
    raw = bytearray()
    ref = [0.0] * len(vals)
    for b in range(len(vals) // 256):
        blk = vals[b * 256 : (b + 1) * 256]
        # Simple positive d and dmin derived deterministically from block statistics
        max_abs = max(abs(v) for v in blk) + 1e-6
        d_val = max_abs / 300.0
        dmin_val = max_abs / 400.0
        dh = f32_to_f16_bits(d_val)
        dmh = f32_to_f16_bits(dmin_val)
        df = f16_bits_to_f32(dh)
        dmf = f16_bits_to_f32(dmh)
        sc = []
        mn = []
        for s in range(8):
            sub = blk[s * 32 : (s + 1) * 32]
            smin = min(0.0, min(sub))
            smax = max(sub)
            m_q = int(round((-smin) / dmf)) if dmf > 0 else 0
            m_q = max(1, min(63, m_q))
            m_eff = dmf * m_q
            d_q = int(round((smax + m_eff) / (15.0 * df))) if df > 0 else 0
            d_q = max(1, min(63, d_q))
            # Force high bits (>15) on sub-blocks 4..7 to exercise packed 6-bit unpacking
            if s >= 4 and (rng.random() < 0.5):
                d_q = max(18, min(63, d_q))
                m_q = max(18, min(63, m_q))
            sc.append(d_q)
            mn.append(m_q)
        sc_bytes = pack_q4k_scales(sc, mn)
        qs = bytearray(128)
        for g in range(4):
            sc0, mn0 = get_scale_min_k4(2 * g, sc_bytes)
            sc1, mn1 = get_scale_min_k4(2 * g + 1, sc_bytes)
            d1, m1 = df * sc0, dmf * mn0
            d2, m2 = df * sc1, dmf * mn1
            for l in range(32):
                v0 = blk[g * 64 + l]
                v1 = blk[g * 64 + 32 + l]
                q0 = max(0, min(15, int(round((v0 + m1) / d1))))
                q1 = max(0, min(15, int(round((v1 + m2) / d2))))
                qs[g * 32 + l] = (q0 & 0xF) | ((q1 & 0xF) << 4)
                ref[b * 256 + g * 64 + l] = d1 * q0 - m1
                ref[b * 256 + g * 64 + 32 + l] = d2 * q1 - m2
        raw.extend(struct.pack("<HH", dh, dmh))
        raw.extend(sc_bytes)
        raw.extend(qs)
    return bytes(raw), ref


def encode_q6_k(vals):
    """Deterministic valid Q6_K super-blocks (210B / 256 weights) matching GGML layout exactly."""
    assert len(vals) % 256 == 0
    raw = bytearray()
    ref = [0.0] * len(vals)
    for b in range(len(vals) // 256):
        blk = vals[b * 256 : (b + 1) * 256]
        amax = max(abs(v) for v in blk) + 1e-6
        d_val = amax / (31.0 * 32.0)
        dh = f32_to_f16_bits(d_val)
        df = f16_bits_to_f32(dh)
        scales = [0] * 16
        qs_all = [0] * 256
        for s in range(16):
            sub = blk[s * 16 : (s + 1) * 16]
            smax = max(abs(v) for v in sub)
            sc_q = int(round(smax / (31.0 * df))) if df > 0 else 1
            sc_q = max(-127, min(127, sc_q))
            if sc_q == 0:
                sc_q = 1
            if s % 3 == 1:
                sc_q = -sc_q  # exercise signed i8 scale path
            scales[s] = sc_q
            eff = df * sc_q
            for k in range(16):
                q = int(round(sub[k] / eff)) + 32
                q = max(0, min(63, q))
                qs_all[s * 16 + k] = q
                ref[b * 256 + s * 16 + k] = eff * (q - 32)
        ql = bytearray(128)
        qh = bytearray(64)
        for chunk in range(2):
            y_off = chunk * 128
            ql_off = chunk * 64
            qh_off = chunk * 32
            for l in range(32):
                q1 = qs_all[y_off + l]
                q2 = qs_all[y_off + l + 32]
                q3 = qs_all[y_off + l + 64]
                q4 = qs_all[y_off + l + 96]
                ql[ql_off + l] = (q1 & 0xF) | ((q3 & 0xF) << 4)
                ql[ql_off + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4)
                qh[qh_off + l] = (
                    ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6)
                )
        raw.extend(ql)
        raw.extend(qh)
        raw.extend(bytes((s & 0xFF) for s in scales))
        raw.extend(struct.pack("<H", dh))
    return bytes(raw), ref


def encode_tensor(vals, gtype, rng):
    if gtype == GGML_F32:
        return encode_f32(vals)
    if gtype == GGML_F16:
        return encode_f16(vals)
    if gtype == GGML_Q4_0:
        return encode_q4_0(vals)
    if gtype == GGML_Q4_1:
        return encode_q4_1(vals)
    if gtype == GGML_Q8_0:
        return encode_q8_0(vals)
    if gtype == GGML_Q4_K:
        return encode_q4_k(vals, rng)
    if gtype == GGML_Q6_K:
        return encode_q6_k(vals)
    raise ValueError(f"Unsupported type {gtype}")


# ---- GGUF v3 binary writer ----

def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: str, kvs: list, tensors: list, alignment: int = 32):
    out = bytearray()
    out.extend(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs)))
    for key, vtype, val in kvs:
        out.extend(pack_str(key))
        out.extend(struct.pack("<I", vtype))
        if vtype == T_UINT8:
            out.extend(struct.pack("<B", val))
        elif vtype == T_INT32:
            out.extend(struct.pack("<i", val))
        elif vtype == T_FLOAT32:
            out.extend(struct.pack("<f", val))
        elif vtype == T_UINT64:
            out.extend(struct.pack("<Q", val))
        elif vtype == T_STRING:
            out.extend(pack_str(val))
        elif vtype == T_ARRAY:
            elem_type, items = val
            out.extend(struct.pack("<IQ", elem_type, len(items)))
            for it in items:
                if elem_type == T_STRING:
                    out.extend(pack_str(it))
                elif elem_type == T_FLOAT32:
                    out.extend(struct.pack("<f", it))
                elif elem_type == T_INT32:
                    out.extend(struct.pack("<i", it))
                else:
                    raise ValueError(f"Unsupported array elem type {elem_type}")
        else:
            raise ValueError(f"Unsupported vtype {vtype}")

    # Tensor info table
    cur_off = 0
    aligned_blobs = []
    for name, dims, gtype, blob in tensors:
        pad = (-cur_off) % alignment
        cur_off += pad
        if pad:
            aligned_blobs.append(b"\x00" * pad)
        out.extend(pack_str(name))
        out.extend(struct.pack("<I", len(dims)))
        for d in dims:
            out.extend(struct.pack("<Q", d))
        out.extend(struct.pack("<IQ", gtype, cur_off))
        aligned_blobs.append(blob)
        cur_off += len(blob)

    # Align data section start
    pad_hdr = (-len(out)) % alignment
    if pad_hdr:
        out.extend(b"\x00" * pad_hdr)
    for b in aligned_blobs:
        out.extend(b)

    with open(path, "wb") as f:
        f.write(out)


# ---- Pure Python F32 reference transformer ----

def rmsnorm(x, w, eps, offset=0.0):
    ss = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ss + eps)
    return [x[i] * inv * (w[i] + offset) for i in range(len(x))]


def matvec(w, rows, cols, x):
    out = [0.0] * rows
    for r in range(rows):
        base = r * cols
        acc = 0.0
        for c in range(cols):
            acc += w[base + c] * x[c]
        out[r] = acc
    return out


def rope(x, n_heads, head_dim, pos, freq_base, neox=False):
    out = list(x)
    half = head_dim // 2
    for h in range(n_heads):
        base = h * head_dim
        for i in range(half):
            freq = 1.0 / (freq_base ** ((2 * i) / head_dim))
            angle = pos * freq
            c = math.cos(angle)
            s = math.sin(angle)
            if neox:
                x0, x1 = out[base + i], out[base + i + half]
                out[base + i] = x0 * c - x1 * s
                out[base + i + half] = x0 * s + x1 * c
            else:
                x0, x1 = out[base + 2 * i], out[base + 2 * i + 1]
                out[base + 2 * i] = x0 * c - x1 * s
                out[base + 2 * i + 1] = x0 * s + x1 * c
    return out


def softmax(xs):
    m = max(xs)
    es = [math.exp(v - m) for v in xs]
    s = sum(es)
    return [e / s for e in es]


def ref_forward_seq(cfg, weights, prompt_ids, n_gen):
    dim = cfg["dim"]
    hd = cfg["hidden_dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    n_kv = cfg["n_kv_heads"]
    head_dim = dim // n_heads
    eps = cfg["rms_eps"]
    freq_base = cfg["rope_freq_base"]
    neox = cfg["rope_neox"]
    norm_off = cfg["norm_offset"]
    embed_scale = math.sqrt(dim) if cfg["embed_sqrt"] else 1.0
    use_geglu = cfg["use_geglu"]
    attn_cap = cfg["attn_softcap"]
    final_cap = cfg["final_softcap"]
    kv_mul = n_heads // n_kv

    k_cache = [[] for _ in range(n_layers)]
    v_cache = [[] for _ in range(n_layers)]

    def step(tok, pos):
        emb = weights["token_embd.weight"][tok * dim : (tok + 1) * dim]
        x = [v * embed_scale for v in emb]
        for l in range(n_layers):
            p = f"blk.{l}."
            xb = rmsnorm(x, weights[p + "attn_norm.weight"], eps, norm_off)
            q = matvec(weights[p + "attn_q.weight"], dim, dim, xb)
            k = matvec(weights[p + "attn_k.weight"], n_kv * head_dim, dim, xb)
            v = matvec(weights[p + "attn_v.weight"], n_kv * head_dim, dim, xb)
            if p + "attn_q.bias" in weights:
                q = [q[i] + weights[p + "attn_q.bias"][i] for i in range(len(q))]
                k = [k[i] + weights[p + "attn_k.bias"][i] for i in range(len(k))]
                v = [v[i] + weights[p + "attn_v.bias"][i] for i in range(len(v))]
            if p + "attn_q_norm.weight" in weights:
                qn = weights[p + "attn_q_norm.weight"]
                kn = weights[p + "attn_k_norm.weight"]
                for h in range(n_heads):
                    q[h * head_dim : (h + 1) * head_dim] = rmsnorm(q[h * head_dim : (h + 1) * head_dim], qn, eps, norm_off)
                for h in range(n_kv):
                    k[h * head_dim : (h + 1) * head_dim] = rmsnorm(k[h * head_dim : (h + 1) * head_dim], kn, eps, norm_off)
            q = rope(q, n_heads, head_dim, pos, freq_base, neox)
            k = rope(k, n_kv, head_dim, pos, freq_base, neox)
            k_cache[l].append(k)
            v_cache[l].append(v)

            att_out = [0.0] * dim
            scale = 1.0 / math.sqrt(head_dim)
            for h in range(n_heads):
                kvh = h // kv_mul
                qh = q[h * head_dim : (h + 1) * head_dim]
                scores = []
                for t in range(pos + 1):
                    kh = k_cache[l][t][kvh * head_dim : (kvh + 1) * head_dim]
                    sc = sum(qh[d] * kh[d] for d in range(head_dim)) * scale
                    if attn_cap > 0.0:
                        sc = math.tanh(sc / attn_cap) * attn_cap
                    scores.append(sc)
                probs = softmax(scores)
                for d in range(head_dim):
                    att_out[h * head_dim + d] = sum(probs[t] * v_cache[l][t][kvh * head_dim + d] for t in range(pos + 1))

            o = matvec(weights[p + "attn_output.weight"], dim, dim, att_out)
            if p + "post_attention_norm.weight" in weights:
                o = rmsnorm(o, weights[p + "post_attention_norm.weight"], eps, norm_off)
            x = [x[i] + o[i] for i in range(dim)]

            xb = rmsnorm(x, weights[p + "ffn_norm.weight"], eps, norm_off)
            if p + "ffn_gate_inp.weight" in weights:
                ne = cfg["expert_count"]
                k_used = cfg["expert_used_count"]
                mhd = cfg["moe_hidden_dim"]
                r_logits = matvec(weights[p + "ffn_gate_inp.weight"], ne, dim, xb)
                probs_e = softmax(r_logits)
                selected = []
                for _ in range(k_used):
                    best_e = -1
                    best_p = -1.0
                    for e in range(ne):
                        if e in [se for se, _ in selected]:
                            continue
                        if probs_e[e] > best_p:
                            best_p = probs_e[e]
                            best_e = e
                    selected.append((best_e, best_p))
                tsum = sum(wp for _, wp in selected)
                selected = [(e, wp / tsum) for e, wp in selected]
                down = [0.0] * dim
                ge_w = weights[p + "ffn_gate_exps.weight"]
                ue_w = weights[p + "ffn_up_exps.weight"]
                de_w = weights[p + "ffn_down_exps.weight"]
                for e, w_e in selected:
                    ge_s = ge_w[e * mhd * dim : (e + 1) * mhd * dim]
                    ue_s = ue_w[e * mhd * dim : (e + 1) * mhd * dim]
                    de_s = de_w[e * dim * mhd : (e + 1) * dim * mhd]
                    gate = matvec(ge_s, mhd, dim, xb)
                    up = matvec(ue_s, mhd, dim, xb)
                    hb = [(gate[i] / (1.0 + math.exp(-gate[i]))) * up[i] for i in range(mhd)]
                    eo = matvec(de_s, dim, mhd, hb)
                    for d in range(dim):
                        down[d] += w_e * eo[d]
            else:
                gate = matvec(weights[p + "ffn_gate.weight"], hd, dim, xb)
                up = matvec(weights[p + "ffn_up.weight"], hd, dim, xb)
                if use_geglu:
                    c0 = 0.7978845608
                    hb = [0.5 * gate[i] * (1.0 + math.tanh(c0 * (gate[i] + 0.044715 * gate[i] ** 3))) * up[i] for i in range(hd)]
                else:
                    hb = [(gate[i] / (1.0 + math.exp(-gate[i]))) * up[i] for i in range(hd)]
                down = matvec(weights[p + "ffn_down.weight"], dim, hd, hb)
            if p + "post_ffw_norm.weight" in weights:
                down = rmsnorm(down, weights[p + "post_ffw_norm.weight"], eps, norm_off)
            x = [x[i] + down[i] for i in range(dim)]

        xb = rmsnorm(x, weights["output_norm.weight"], eps, norm_off)
        out_w = weights.get("output.weight", weights["token_embd.weight"])
        logits = matvec(out_w, cfg["vocab_size"], dim, xb)
        if final_cap > 0.0:
            logits = [math.tanh(v / final_cap) * final_cap for v in logits]
        return logits

    logits = None
    pos = 0
    for tid in prompt_ids:
        logits = step(tid, pos)
        pos += 1
    first_logits = list(logits)
    gen_ids = []
    for s in range(n_gen):
        nxt = max(range(len(logits)), key=lambda i: logits[i])
        gen_ids.append(nxt)
        if nxt == cfg["eos_id"]:
            break
        if s + 1 < n_gen:
            logits = step(nxt, pos)
            pos += 1
    return first_logits, gen_ids


def build_bpe_vocab():
    tokens = ["<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>"]
    ttypes = [3, 3, 3]
    # Single ASCII characters covering prompts & tests
    for ch in " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~\n":
        tokens.append(ch)
        ttypes.append(1)
    # Multi-byte UTF-8 single-char tokens for direct round-trip parity
    for s in ["He", "ll", "lo", "Hel", "llo", "Hello", "wo", "wor", "ld", "world", "hi", "é", "中", "文", "🚀"]:
        tokens.append(s)
        ttypes.append(1)
    # Byte fallback tokens for every byte 0..255 so ANY arbitrary UTF-8 sequence round-trips
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        ttypes.append(6)
    merges = ["H e", "l l", "l o", "He l", "ll o", "w o", "wo r", "l d", "wor ld", "h i"]
    return tokens, ttypes, merges


def build_spm_vocab():
    tokens = ["<unk>", "<s>", "</s>"]
    scores = [0.0, 0.0, 0.0]
    ttypes = [2, 3, 3]
    sp_pieces = [
        ("▁", -1.0),
        ("▁Hello", -0.2),
        ("▁world", -0.2),
        ("Hello", -0.5),
        ("world", -0.5),
        ("café", -0.3),
        ("中文", -0.3),
        ("!", -1.0),
    ]
    for p, sc in sp_pieces:
        tokens.append(p)
        scores.append(sc)
        ttypes.append(1)
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.?-!:\n":
        if ch not in tokens:
            tokens.append(ch)
            scores.append(-5.0)
            ttypes.append(1)
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        scores.append(-20.0)
        ttypes.append(6)
    return tokens, scores, ttypes


def rand_vec(rng, n, scale=0.18):
    return [rng.uniform(-scale, scale) for _ in range(n)]


def build_model_gguf(out_path, arch, n_layers, dim, hd, n_heads, n_kv, quant_map, seed, extra_opts):
    rng = random.Random(seed)
    tokens, ttypes, merges = build_bpe_vocab()
    vocab_size = len(tokens)
    head_dim = dim // n_heads
    kv_dim = n_kv * head_dim

    kvs = [
        ("general.architecture", T_STRING, arch),
        ("general.name", T_STRING, f"axmcpp-tiny-{arch}"),
        ("general.alignment", T_UINT32 if False else T_INT32, 32),
        (f"{arch}.context_length", T_INT32, 64),
        (f"{arch}.embedding_length", T_INT32, dim),
        (f"{arch}.block_count", T_INT32, n_layers),
        (f"{arch}.feed_forward_length", T_INT32, hd),
        (f"{arch}.attention.head_count", T_INT32, n_heads),
        (f"{arch}.attention.head_count_kv", T_INT32, n_kv),
        (f"{arch}.attention.layer_norm_rms_epsilon", T_FLOAT32, 1e-5),
        (f"{arch}.rope.freq_base", T_FLOAT32, 10000.0),
        (f"{arch}.rope.dimension_count", T_INT32, head_dim),
        ("tokenizer.ggml.model", T_STRING, "gpt2"),
        ("tokenizer.ggml.tokens", T_ARRAY, (T_STRING, tokens)),
        ("tokenizer.ggml.token_type", T_ARRAY, (T_INT32, ttypes)),
        ("tokenizer.ggml.merges", T_ARRAY, (T_STRING, merges)),
        ("tokenizer.ggml.bos_token_id", T_INT32, 0),
        ("tokenizer.ggml.eos_token_id", T_INT32, 1),
    ]
    if extra_opts.get("attn_softcap", 0.0) > 0.0:
        kvs.append((f"{arch}.attn_logit_softcapping", T_FLOAT32, extra_opts["attn_softcap"]))
    if extra_opts.get("final_softcap", 0.0) > 0.0:
        kvs.append((f"{arch}.final_logit_softcapping", T_FLOAT32, extra_opts["final_softcap"]))
    if extra_opts.get("expert_count", 0) > 0:
        kvs.append((f"{arch}.expert_count", T_INT32, extra_opts["expert_count"]))
        kvs.append((f"{arch}.expert_used_count", T_INT32, extra_opts["expert_used_count"]))
        kvs.append((f"{arch}.expert_feed_forward_length", T_INT32, extra_opts["moe_hidden_dim"]))

    tensors = []
    weights = {}

    def add_t(name, dims, raw_vals, gtype):
        blob, ref = encode_tensor(raw_vals, gtype, rng)
        tensors.append((name, dims, gtype, blob))
        weights[name] = ref

    # token_embd.weight: [dim, vocab_size]
    add_t("token_embd.weight", [dim, vocab_size], rand_vec(rng, vocab_size * dim, 0.25), quant_map["embd"])
    for l in range(n_layers):
        p = f"blk.{l}."
        add_t(p + "attn_norm.weight", [dim], [1.0 + rng.uniform(-0.1, 0.1) if not extra_opts.get("gemma") else rng.uniform(-0.1, 0.1) for _ in range(dim)], GGML_F32)
        add_t(p + "attn_q.weight", [dim, dim], rand_vec(rng, dim * dim, 0.12), quant_map["wq"])
        add_t(p + "attn_k.weight", [dim, kv_dim], rand_vec(rng, kv_dim * dim, 0.12), quant_map["wk"])
        add_t(p + "attn_v.weight", [dim, kv_dim], rand_vec(rng, kv_dim * dim, 0.12), quant_map["wv"])
        add_t(p + "attn_output.weight", [dim, dim], rand_vec(rng, dim * dim, 0.12), quant_map["wo"])
        if extra_opts.get("qkv_bias"):
            add_t(p + "attn_q.bias", [dim], rand_vec(rng, dim, 0.05), GGML_F32)
            add_t(p + "attn_k.bias", [kv_dim], rand_vec(rng, kv_dim, 0.05), GGML_F32)
            add_t(p + "attn_v.bias", [kv_dim], rand_vec(rng, kv_dim, 0.05), GGML_F32)
        if extra_opts.get("qk_norm"):
            add_t(p + "attn_q_norm.weight", [head_dim], [1.0 + rng.uniform(-0.1, 0.1) for _ in range(head_dim)], GGML_F32)
            add_t(p + "attn_k_norm.weight", [head_dim], [1.0 + rng.uniform(-0.1, 0.1) for _ in range(head_dim)], GGML_F32)
        if extra_opts.get("post_norms"):
            add_t(p + "post_attention_norm.weight", [dim], [rng.uniform(-0.1, 0.1) for _ in range(dim)], GGML_F32)
        add_t(p + "ffn_norm.weight", [dim], [1.0 + rng.uniform(-0.1, 0.1) if not extra_opts.get("gemma") else rng.uniform(-0.1, 0.1) for _ in range(dim)], GGML_F32)
        if extra_opts.get("expert_count", 0) > 0:
            ne = extra_opts["expert_count"]
            mhd = extra_opts["moe_hidden_dim"]
            add_t(p + "ffn_gate_inp.weight", [dim, ne], rand_vec(rng, ne * dim, 0.20), GGML_F32)
            add_t(p + "ffn_gate_exps.weight", [dim, mhd, ne], rand_vec(rng, ne * mhd * dim, 0.10), quant_map["wgate"])
            add_t(p + "ffn_up_exps.weight", [dim, mhd, ne], rand_vec(rng, ne * mhd * dim, 0.10), quant_map["wup"])
            add_t(p + "ffn_down_exps.weight", [mhd, dim, ne], rand_vec(rng, ne * dim * mhd, 0.10), quant_map["wdown"])
        else:
            add_t(p + "ffn_gate.weight", [dim, hd], rand_vec(rng, hd * dim, 0.10), quant_map["wgate"])
            add_t(p + "ffn_up.weight", [dim, hd], rand_vec(rng, hd * dim, 0.10), quant_map["wup"])
            add_t(p + "ffn_down.weight", [hd, dim], rand_vec(rng, dim * hd, 0.10), quant_map["wdown"])
        if extra_opts.get("post_norms"):
            add_t(p + "post_ffw_norm.weight", [dim], [rng.uniform(-0.1, 0.1) for _ in range(dim)], GGML_F32)

    add_t("output_norm.weight", [dim], [1.0 + rng.uniform(-0.1, 0.1) if not extra_opts.get("gemma") else rng.uniform(-0.1, 0.1) for _ in range(dim)], GGML_F32)
    if not extra_opts.get("tied"):
        add_t("output.weight", [dim, vocab_size], rand_vec(rng, vocab_size * dim, 0.15), quant_map["output"])

    write_gguf(out_path, kvs, tensors, alignment=32)

    hi_id = tokens.index("hi")
    prompt_ids = [0, hi_id]
    cfg = {
        "dim": dim,
        "hidden_dim": hd,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "vocab_size": vocab_size,
        "rms_eps": 1e-5,
        "rope_freq_base": 10000.0,
        "rope_neox": arch in ("qwen2", "qwen3", "qwen2moe", "qwen3moe", "gemma", "gemma2", "gemma3"),
        "norm_offset": 1.0 if extra_opts.get("gemma") else 0.0,
        "embed_sqrt": bool(extra_opts.get("gemma")),
        "use_geglu": bool(extra_opts.get("gemma")),
        "attn_softcap": extra_opts.get("attn_softcap", 0.0),
        "final_softcap": extra_opts.get("final_softcap", 0.0),
        "expert_count": extra_opts.get("expert_count", 0),
        "expert_used_count": extra_opts.get("expert_used_count", 0),
        "moe_hidden_dim": extra_opts.get("moe_hidden_dim", 0),
        "eos_id": 1,
    }
    first_logits, gen_ids = ref_forward_seq(cfg, weights, prompt_ids, n_gen=6)
    dq_refs = {}
    for kn in [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ]:
        if kn in weights:
            dq_refs[kn] = weights[kn]
    return {
        "model": out_path,
        "arch": arch,
        "prompt": "hi",
        "prompt_ids": prompt_ids,
        "first_logits": first_logits,
        "gen_ids": gen_ids,
        "dequant_refs": dq_refs,
    }


def main():
    os.makedirs("tests", exist_ok=True)
    # 1. Mixed-quant Llama 2-layer model exercising ALL 7 GGML quant formats!
    llama_ref = build_model_gguf(
        "tests/tiny_llama.gguf",
        arch="llama",
        n_layers=2,
        dim=256,
        hd=256,
        n_heads=8,
        n_kv=4,
        quant_map={
            "embd": GGML_Q6_K,
            "wq": GGML_Q4_K,
            "wk": GGML_Q4_0,
            "wv": GGML_Q4_1,
            "wo": GGML_Q8_0,
            "wgate": GGML_Q4_K,
            "wup": GGML_F16,
            "wdown": GGML_F32,
            "output": GGML_Q6_K,
        },
        seed=42,
        extra_opts={},
    )

    # 2. Qwen3 1-layer model (Neox RoPE + QKV biases + QK-Norm)
    qwen3_ref = build_model_gguf(
        "tests/tiny_qwen3.gguf",
        arch="qwen3",
        n_layers=1,
        dim=256,
        hd=256,
        n_heads=8,
        n_kv=4,
        quant_map={
            "embd": GGML_F16,
            "wq": GGML_Q8_0,
            "wk": GGML_Q8_0,
            "wv": GGML_Q8_0,
            "wo": GGML_Q8_0,
            "wgate": GGML_Q4_K,
            "wup": GGML_Q4_K,
            "wdown": GGML_Q6_K,
            "output": GGML_Q6_K,
        },
        seed=123,
        extra_opts={"qkv_bias": True, "qk_norm": True},
    )

    # 3. Gemma2 1-layer model (sqrt(dim) embd + +1.0 RMSNorm + GeGLU + softcapping + post-norms + tied embd)
    gemma2_ref = build_model_gguf(
        "tests/tiny_gemma2.gguf",
        arch="gemma2",
        n_layers=1,
        dim=256,
        hd=256,
        n_heads=8,
        n_kv=4,
        quant_map={
            "embd": GGML_Q8_0,
            "wq": GGML_Q4_0,
            "wk": GGML_Q4_0,
            "wv": GGML_Q4_0,
            "wo": GGML_Q4_0,
            "wgate": GGML_Q4_K,
            "wup": GGML_Q4_K,
            "wdown": GGML_Q6_K,
            "output": GGML_Q8_0,
        },
        seed=777,
        extra_opts={"gemma": True, "tied": True, "post_norms": True, "attn_softcap": 5.0, "final_softcap": 10.0},
    )

    # 4. Tiny SentencePiece/Unigram GGUF for tokenizer DP parity test
    sp_toks, sp_scores, sp_types = build_spm_vocab()
    sp_kvs = [
        ("general.architecture", T_STRING, "llama"),
        ("general.name", T_STRING, "axmcpp-tiny-spm"),
        ("llama.context_length", T_INT32, 32),
        ("llama.embedding_length", T_INT32, 32),
        ("llama.block_count", T_INT32, 0),
        ("llama.feed_forward_length", T_INT32, 32),
        ("llama.attention.head_count", T_INT32, 4),
        ("tokenizer.ggml.model", T_STRING, "llama"),
        ("tokenizer.ggml.tokens", T_ARRAY, (T_STRING, sp_toks)),
        ("tokenizer.ggml.scores", T_ARRAY, (T_FLOAT32, sp_scores)),
        ("tokenizer.ggml.token_type", T_ARRAY, (T_INT32, sp_types)),
        ("tokenizer.ggml.bos_token_id", T_INT32, 1),
        ("tokenizer.ggml.eos_token_id", T_INT32, 2),
    ]
    write_gguf("tests/tiny_spm.gguf", sp_kvs, [], alignment=32)

    # 5. Tiny Qwen3-MoE 1-layer model (4 experts, top-2 active routing)
    moe_ref = build_model_gguf(
        "tests/tiny_moe.gguf",
        arch="qwen3moe",
        n_layers=1,
        dim=256,
        hd=64,
        n_heads=8,
        n_kv=4,
        quant_map={
            "embd": GGML_F16,
            "wq": GGML_Q8_0,
            "wk": GGML_Q8_0,
            "wv": GGML_Q8_0,
            "wo": GGML_Q8_0,
            "wgate": GGML_Q8_0,
            "wup": GGML_Q8_0,
            "wdown": GGML_Q8_0,
            "output": GGML_F16,
        },
        seed=2026,
        extra_opts={"qk_norm": True, "expert_count": 4, "expert_used_count": 2, "moe_hidden_dim": 64},
    )

    refs = {"llama": llama_ref, "qwen3": qwen3_ref, "gemma2": gemma2_ref, "moe": moe_ref}
    with open("tests/tiny_refs.json", "w") as f:
        json.dump(refs, f)
    print("Generated synthetic GGUF v3 fixtures & F32 references in tests/")


if __name__ == "__main__":
    main()
