// One full transformer forward pass for a single token at position `pos`,
// using a KV cache so earlier tokens are never recomputed.
#pragma once
#include <cmath>
#include <cstring>
#include <vector>
#include "model.h"
#include "ops.h"

// Optional recording of intermediate values (names match python/reference.py).
// Values are appended per token position, so the final shape is (seq_len, features).
struct Dumps {
    std::vector<float> embed, l0_attn_norm, l0_q_proj, l0_k_proj, l0_v_proj,
        l0_attn_out, l0_mlp_out, l0_out, last_layer_out, final_norm, logits;
};

struct RunState {
    int max_len;
    std::vector<float> x, xn, q, k, v, att, tmp, gate, up, scores, logits;
    std::vector<float> key_cache, val_cache;  // [layer][position][kv_dim]

    RunState(const FileHeader &c, int max_len_) : max_len(max_len_) {
        int q_dim = c.n_heads * c.head_dim, kv_dim = c.n_kv_heads * c.head_dim;
        x.resize(c.dim); xn.resize(c.dim); tmp.resize(c.dim);
        q.resize(q_dim); att.resize(q_dim);
        k.resize(kv_dim); v.resize(kv_dim);
        gate.resize(c.hidden_dim); up.resize(c.hidden_dim);
        scores.resize(max_len);
        logits.resize(c.vocab_size);
        key_cache.assign((size_t)c.n_layers * max_len * kv_dim, 0.f);
        val_cache.assign((size_t)c.n_layers * max_len * kv_dim, 0.f);
    }
};

static inline void append(std::vector<float> &dst, const std::vector<float> &src, size_t n) {
    dst.insert(dst.end(), src.begin(), src.begin() + n);
}

// Returns a pointer to the logits (vocab_size scores) for the next token.
inline const float *forward(const Model &m, RunState &s, int token, int pos, Dumps *d = nullptr) {
    const FileHeader &c = m.cfg;
    const int dim = c.dim, hd = c.head_dim, nh = c.n_heads, nkv = c.n_kv_heads, hid = c.hidden_dim;
    const int q_dim = nh * hd, kv_dim = nkv * hd, group = nh / nkv;
    const float inv_sqrt_hd = 1.f / std::sqrt((float)hd);

    embed_lookup(s.x.data(), m.tok_embed, token, dim);
    if (d) append(d->embed, s.x, dim);

    for (int l = 0; l < c.n_layers; l++) {
        const LayerWeights &L = m.layers[l];

        // ---- attention block ----
        rmsnorm(s.xn.data(), s.x.data(), L.attn_norm, dim, c.rms_eps);
        matvec(s.q.data(), L.wq, s.xn.data(), q_dim, dim);
        matvec(s.k.data(), L.wk, s.xn.data(), kv_dim, dim);
        matvec(s.v.data(), L.wv, s.xn.data(), kv_dim, dim);
        if (d && l == 0) {
            append(d->l0_attn_norm, s.xn, dim);
            append(d->l0_q_proj, s.q, q_dim);  // before RoPE, like the HF hook
            append(d->l0_k_proj, s.k, kv_dim);
            append(d->l0_v_proj, s.v, kv_dim);
        }

        rope(s.q.data(), nh, hd, pos, c.rope_theta);   // q and k get rotated, v does not
        rope(s.k.data(), nkv, hd, pos, c.rope_theta);

        // store this position's k and v in the cache
        size_t slot = ((size_t)l * s.max_len + pos) * kv_dim;
        std::memcpy(&s.key_cache[slot], s.k.data(), sizeof(float) * kv_dim);
        std::memcpy(&s.val_cache[slot], s.v.data(), sizeof(float) * kv_dim);

        const float *kc = &s.key_cache[(size_t)l * s.max_len * kv_dim];
        const float *vc = &s.val_cache[(size_t)l * s.max_len * kv_dim];

        for (int h = 0; h < nh; h++) {
            const float *qh = s.q.data() + (size_t)h * hd;
            const int kvh = h / group;  // grouped-query attention: several q heads share one k/v head
            for (int t = 0; t <= pos; t++) {  // only positions up to and including the current one (causal)
                const float *kt = kc + (size_t)t * kv_dim + (size_t)kvh * hd;
                float dot = 0.f;
                for (int i = 0; i < hd; i++) dot += qh[i] * kt[i];
                s.scores[t] = dot * inv_sqrt_hd;
            }
            softmax(s.scores.data(), pos + 1);
            float *out = s.att.data() + (size_t)h * hd;
            for (int i = 0; i < hd; i++) out[i] = 0.f;
            for (int t = 0; t <= pos; t++) {
                const float *vt = vc + (size_t)t * kv_dim + (size_t)kvh * hd;
                const float w = s.scores[t];
                for (int i = 0; i < hd; i++) out[i] += w * vt[i];
            }
        }

        matvec(s.tmp.data(), L.wo, s.att.data(), dim, q_dim);
        if (d && l == 0) append(d->l0_attn_out, s.tmp, dim);
        for (int i = 0; i < dim; i++) s.x[i] += s.tmp[i];  // residual 1

        // ---- MLP block (SwiGLU) ----
        rmsnorm(s.xn.data(), s.x.data(), L.ffn_norm, dim, c.rms_eps);
        matvec(s.gate.data(), L.w_gate, s.xn.data(), hid, dim);
        matvec(s.up.data(), L.w_up, s.xn.data(), hid, dim);
        for (int i = 0; i < hid; i++) s.gate[i] = silu(s.gate[i]) * s.up[i];
        matvec(s.tmp.data(), L.w_down, s.gate.data(), dim, hid);
        if (d && l == 0) append(d->l0_mlp_out, s.tmp, dim);
        for (int i = 0; i < dim; i++) s.x[i] += s.tmp[i];  // residual 2

        if (d && l == 0) append(d->l0_out, s.x, dim);
        if (d && l == c.n_layers - 1) append(d->last_layer_out, s.x, dim);
    }

    rmsnorm(s.xn.data(), s.x.data(), m.final_norm, dim, c.rms_eps);
    if (d) append(d->final_norm, s.xn, dim);
    matvec(s.logits.data(), m.lm_head, s.xn.data(), c.vocab_size, dim);
    if (d) append(d->logits, s.logits, c.vocab_size);
    return s.logits.data();
}