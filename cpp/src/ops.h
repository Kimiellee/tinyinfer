
#include <cmath>

// Copy row `token` of the embedding table into out.  table: [vocab, dim]
inline void embed_lookup(float *out, const float *table, int token, int dim) {
    std::memcpy(out, table + (size_t)token * dim, sizeof(float) * dim);
}

void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float scale = 1.0f / std::sqrt((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

void matvec(float* out, const float* W, const float* x, int out_dim, int in_dim) {
    for (int r = 0; r < out_dim; r++) {
        const float* row = W + (size_t)r * in_dim;
        float acc = 0.0f;
        for (int c = 0; c < in_dim; c++) acc += row[c] * x[c];
        out[r] = acc;
    }
}

// RoPE, Hugging Face "rotate_half" convention: element i is paired with element i + head_dim/2
// (NOT with i+1). Rotates every head of `vec` in place by an angle that depends on `pos`.
inline void rope(float *vec, int n_heads, int head_dim, int pos, float theta) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + (size_t)h * head_dim;
        for (int i = 0; i < half; i++) {
            double freq = std::pow((double)theta, -2.0 * i / head_dim);
            double ang = pos * freq;
            float cs = (float)std::cos(ang), sn = (float)std::sin(ang);
            float x1 = v[i], x2 = v[i + half];
            v[i] = x1 * cs - x2 * sn;
            v[i + half] = x2 * cs + x1 * sn;
        }
    }
}

// In-place softmax over n values (subtract the max first for numerical stability).
inline void softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.f;
    for (int i = 0; i < n; i++) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

inline float silu(float z) { return z / (1.f + std::exp(-z)); }

inline int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

