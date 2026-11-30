static int load_lora_if_exists(void);
static void save_lora_now(void);
// sage-train.c v2.0 — real LoRA trainer (replaces dummy)
#include <unistd.h>
#include <signal.h>
// Reads: --manifest --output
// Base:  ~/Downloads/model.safetensors (SmolLM2-135M)
// Compiles: tcc sage-train.c -lm -o sage-train

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#define H 576
#define NL 30
#define QH 9
#define KH 3
#define HD 64
#define FFN 1536
#define VOC 49152
#define LORA_R 32
#define SCALE 2.0f
#define EPS 1e-5f
#define SEQ 64
static char g_const[4096] = {0};
#define MODEL "/home/mayuu/Downloads/model.safetensors"
#define LORA_OUT "/home/mayuu/.local/share/pc-truth-training/grobe.lora"

static float *emb, *ln1[NL], *wq[NL], *wk[NL], *wv[NL], *wo[NL];
static float *ln2[NL], *wg[NL], *wu[NL], *wd[NL], *fnorm;
static float *Aq[NL], *Bq[NL], *Av[NL], *Bv[NL];
static float *mAq[NL], *vAq[NL], *mBq[NL], *vBq[NL];
static float *mAv[NL], *vAv[NL], *mBv[NL], *vBv[NL];
static int g_step = 0;
static char *g_json = NULL;
static long g_data = 0;

#define mv_bwd matvec_bwd

static long find_off(const char *name, long *sz_out) {
    char pat[300];
    snprintf(pat, sizeof pat, "\"%s\":", name);
    const char *p = strstr(g_json, pat);
    if (!p) return -1;
    p = strstr(p, "\"data_offsets\":[");
    if (!p) return -1;
    p += 16;
    long a = atol(p);
    while (*p && *p != ',') p++;
    if (!*p) return -1;
    long b = atol(p + 1);
    *sz_out = b - a;
    return a;
}

static float *load_bf16(const char *name, long expected) {
    long sz;
    long off = find_off(name, &sz);
    if (off < 0) { fprintf(stderr, "missing: %s\n", name); return NULL; }
    if (expected > 0 && sz != expected * 2) {
        fprintf(stderr, "size mismatch %s: %ld vs %ld\n", name, sz, expected * 2);
        return NULL;
    }
    FILE *f = fopen(MODEL, "rb");
    if (!f) return NULL;
    fseek(f, g_data + off, SEEK_SET);
    long n = sz / 2;
    uint16_t *raw = malloc(n * 2);
    fread(raw, 2, n, f);
    fclose(f);
    float *out = malloc(n * 4);
    for (long i = 0; i < n; i++) {
        uint32_t u = ((uint32_t)raw[i]) << 16;
        memcpy(&out[i], &u, 4);
    }
    free(raw);
    return out;
}

static int load_model(void) {
    FILE *f = fopen(MODEL, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", MODEL); return 0; }
    uint64_t hsz;
    if (fread(&hsz, 8, 1, f) != 1) { fclose(f); return 0; }
    g_json = malloc(hsz + 1);
    if (fread(g_json, 1, hsz, f) != hsz) { fclose(f); return 0; }
    g_json[hsz] = 0;
    fclose(f);
    g_data = 8 + hsz;
    while (g_data % 8) g_data++;

    system("namek-rt-detect 2>/dev/null");

    printf("[sage-train] loading SmolLM2 from %s\n", MODEL);
    emb = load_bf16("model.embed_tokens.weight", VOC * H);
    if (!emb) return 0;
    fnorm = load_bf16("model.norm.weight", H);
    if (!fnorm) return 0;

    for (int i = 0; i < NL; i++) {
        char p[128];
        snprintf(p, sizeof p, "model.layers.%d.input_layernorm.weight", i);
        ln1[i] = load_bf16(p, H);
        snprintf(p, sizeof p, "model.layers.%d.post_attention_layernorm.weight", i);
        ln2[i] = load_bf16(p, H);
        snprintf(p, sizeof p, "model.layers.%d.self_attn.q_proj.weight", i);
        wq[i] = load_bf16(p, H * H);
        snprintf(p, sizeof p, "model.layers.%d.self_attn.k_proj.weight", i);
        wk[i] = load_bf16(p, KH * HD * H);
        snprintf(p, sizeof p, "model.layers.%d.self_attn.v_proj.weight", i);
        wv[i] = load_bf16(p, KH * HD * H);
        snprintf(p, sizeof p, "model.layers.%d.self_attn.o_proj.weight", i);
        wo[i] = load_bf16(p, H * H);
        snprintf(p, sizeof p, "model.layers.%d.mlp.gate_proj.weight", i);
        wg[i] = load_bf16(p, FFN * H);
        snprintf(p, sizeof p, "model.layers.%d.mlp.up_proj.weight", i);
        wu[i] = load_bf16(p, FFN * H);
        snprintf(p, sizeof p, "model.layers.%d.mlp.down_proj.weight", i);
        wd[i] = load_bf16(p, H * FFN);
        if (!ln1[i] || !ln2[i] || !wq[i] || !wk[i] || !wv[i] || !wo[i] ||
            !wg[i] || !wu[i] || !wd[i]) {
            fprintf(stderr, "layer %d load failed\n", i);
            return 0;
        }
    }
    printf("[sage-train] loaded %d layers, embed %dx%d\n", NL, VOC, H);
    return 1;
}


static void rmsnorm(float *out, const float *x, const float *g, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = ss / n + EPS;
    float r = 1.0f / sqrtf(ss);
    for (int i = 0; i < n; i++) out[i] = x[i] * r * g[i];
}

static void matvec(float *out, const float *W, const float *x, int rows, int cols) {
    #pragma omp parallel for
    for (int r = 0; r < rows; r++) {
        float s = 0;
        const float *row = W + (long)r * cols;
        for (int c = 0; c < cols; c++) s += row[c] * x[c];
        out[r] = s;
    }
}

static void rope_apply(float *x, int n_heads, int pos) {
    int half = HD / 2;
    for (int h = 0; h < n_heads; h++) {
        float *xh = x + h * HD;
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(10000.0f, 2.0f * i / HD);
            float th = pos * freq;
            float c = cosf(th), s = sinf(th);
            float a = xh[i], b = xh[i + half];
            xh[i] = a * c - b * s;
            xh[i + half] = a * s + b * c;
        }
    }
}

static void attention(float *out, float *q, float *k, float *v, int n_tok) {
    memset(out, 0, sizeof(float) * n_tok * QH * HD);
    int gqa = QH / KH;
    float inv_sqrt = 1.0f / sqrtf(HD);
    for (int h = 0; h < QH; h++) {
        int kh = h / gqa;
        for (int t = 0; t < n_tok; t++) {
            float scores[SEQ];
            float mx = -1e9f;
            for (int s = 0; s <= t; s++) {
                float dot = 0;
                const float *qt = q + t * QH * HD + h * HD;
                const float *ks = k + s * KH * HD + kh * HD;
                for (int i = 0; i < HD; i++) dot += qt[i] * ks[i];
                dot *= inv_sqrt;
                scores[s] = dot;
                if (dot > mx) mx = dot;
            }
            float sum = 0;
            for (int s = 0; s <= t; s++) {
                scores[s] = expf(scores[s] - mx);
                sum += scores[s];
            }
            for (int s = 0; s <= t; s++) scores[s] /= sum;
            float *ot = out + t * QH * HD + h * HD;
            for (int s = 0; s <= t; s++) {
                const float *vs = v + s * KH * HD + kh * HD;
                for (int i = 0; i < HD; i++) ot[i] += scores[s] * vs[i];
            }
        }
    }
}

static void forward(float *logits, const int *ids, int n_tok) {
    float *X = calloc(n_tok * H, sizeof(float));
    float *xn = malloc(n_tok * H * sizeof(float));
    float *q = malloc(n_tok * QH * HD * sizeof(float));
    float *k = malloc(n_tok * KH * HD * sizeof(float));
    float *v = malloc(n_tok * KH * HD * sizeof(float));
    float *attn = malloc(n_tok * QH * HD * sizeof(float));
    float *proj = malloc(n_tok * H * sizeof(float));
    float *gate = malloc(n_tok * FFN * sizeof(float));
    float *up = malloc(n_tok * FFN * sizeof(float));
    float *down = malloc(n_tok * H * sizeof(float));

    for (int t = 0; t < n_tok; t++)
        memcpy(X + t * H, emb + (long)ids[t] * H, H * sizeof(float));

    for (int L = 0; L < NL; L++) {
        for (int t = 0; t < n_tok; t++)
            rmsnorm(xn + t * H, X + t * H, ln1[L], H);
        for (int t = 0; t < n_tok; t++) {
            matvec(q + t * QH * HD, wq[L], xn + t * H, QH * HD, H);
            matvec(k + t * KH * HD, wk[L], xn + t * H, KH * HD, H);
            matvec(v + t * KH * HD, wv[L], xn + t * H, KH * HD, H);
            rope_apply(q + t * QH * HD, QH, t);
            rope_apply(k + t * KH * HD, KH, t);
        }
        attention(attn, q, k, v, n_tok);
        for (int t = 0; t < n_tok; t++) {
            matvec(proj + t * H, wo[L], attn + t * QH * HD, H, QH * HD);
            for (int i = 0; i < H; i++) X[t * H + i] += proj[t * H + i];
        }
        for (int t = 0; t < n_tok; t++)
            rmsnorm(xn + t * H, X + t * H, ln2[L], H);
        for (int t = 0; t < n_tok; t++) {
            matvec(gate + t * FFN, wg[L], xn + t * H, FFN, H);
            matvec(up + t * FFN, wu[L], xn + t * H, FFN, H);
            for (int i = 0; i < FFN; i++) {
                float g = gate[t * FFN + i];
                gate[t * FFN + i] = (g / (1.0f + expf(-g))) * up[t * FFN + i];
            }
            matvec(down + t * H, wd[L], gate + t * FFN, H, FFN);
            for (int i = 0; i < H; i++) X[t * H + i] += down[t * H + i];
        }
    }

    float *fn = malloc(H * sizeof(float));
    rmsnorm(fn, X + (n_tok - 1) * H, fnorm, H);
    matvec(logits, emb, fn, VOC, H);

    free(X); free(xn); free(q); free(k); free(v);
    free(attn); free(proj); free(gate); free(up); free(down); free(fn);
}

int forward_test_main(int argc, char **argv) {
    const char *manifest = NULL, *output = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--manifest") && i + 1 < argc) manifest = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) output = argv[++i];
    }
    if (!manifest || !output) {
        fprintf(stderr, "usage: %s --manifest <file> --output <lora.bin>\n", argv[0]);
        return 1;
    }
    if (!load_model()) return 1;

    /* TEST: forward on 4 byte-tokens */
    int ids[4] = { 84, 104, 101, 32 };  /* "The " */
    printf("[sage-train] test: forward on 4 tokens (bytes for 'The ')\n");
    float *logits = malloc(VOC * sizeof(float));
    clock_t t0 = clock();
    forward(logits, ids, 4);
    clock_t t1 = clock();
    double secs = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("[sage-train] forward took %.2fs (%.0f tok/s)\n", secs, 4.0 / secs);

    int top[5] = {-1,-1,-1,-1,-1};
    float tops[5] = {-1e9f,-1e9f,-1e9f,-1e9f,-1e9f};
    for (int i = 0; i < VOC; i++) {
        for (int j = 0; j < 5; j++) {
            if (logits[i] > tops[j]) {
                for (int kk = 4; kk > j; kk--) { top[kk] = top[kk-1]; tops[kk] = tops[kk-1]; }
                top[j] = i; tops[j] = logits[i];
                break;
            }
        }
    }
    printf("[sage-train] top-5 next tokens:\n");
    for (int i = 0; i < 5; i++) {
        printf("  id=%d  score=%.3f", top[i], tops[i]);
        if (top[i] >= 32 && top[i] < 127) printf("  char='%c'", top[i]);
        printf("\n");
    }
    free(logits);
    return 0;
}

__attribute__((unused)) static void matvec_bwd(float *dW, float *dx, const float *W,
                                               const float *x, const float *dy,
                                               int rows, int cols) {
    if (dW) for (int r = 0; r < rows; r++) {
        float g = dy[r];
        if (g == 0.0f) continue;
        float *row = dW + (long)r * cols;
        for (int c = 0; c < cols; c++) row[c] += g * x[c];
    }
    if (!dx) return;
    for (int c = 0; c < cols; c++) {
        float s = 0;
        for (int r = 0; r < rows; r++) s += W[(long)r * cols + c] * dy[r];
        dx[c] += s;
    }
}

__attribute__((unused)) static void rmsnorm_bwd(float *dx, float *dg, const float *x,
                                                const float *g, const float *dout, int n) {
    float ss = 0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float rms = sqrtf(ss / n + EPS);
    float inv = 1.0f / rms;
    for (int i = 0; i < n; i++) dg[i] += dout[i] * x[i] * inv;
    float dot = 0;
    for (int i = 0; i < n; i++) dot += dout[i] * g[i] * x[i];
    float coef = dot / (n * rms * rms * rms);
    for (int i = 0; i < n; i++) dx[i] += dout[i] * g[i] * inv - x[i] * coef;
}

__attribute__((unused)) static void silu_bwd(float *dx, const float *x,
                                             const float *dy, int n) {
    for (int i = 0; i < n; i++) {
        float sig = 1.0f / (1.0f + expf(-x[i]));
        float d = sig + x[i] * sig * (1.0f - sig);
        dx[i] += dy[i] * d;
    }
}

__attribute__((unused)) static float ce_bwd(float *dl, const float *logits,
                                            int target, int V) {
    float mx = logits[0];
    for (int i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    float sum = 0;
    for (int i = 0; i < V; i++) sum += expf(logits[i] - mx);
    float logZ = mx + logf(sum);
    float loss = logZ - logits[target];
    for (int i = 0; i < V; i++) {
        dl[i] = expf(logits[i] - logZ);
        if (i == target) dl[i] -= 1.0f;
    }
    return loss;
}

/* ===== LoRA state (q_proj + v_proj per layer) ===== */
static float *LqA[NL], *LqB[NL], *LvA[NL], *LvB[NL];
static float *gLqA[NL], *gLqB[NL], *gLvA[NL], *gLvB[NL];
static float *mLqA[NL], *vLqA[NL], *mLqB[NL], *vLqB[NL];
static float *mLvA[NL], *vLvA[NL], *mLvB[NL], *vLvB[NL];
static int g_tadam = 0;

static void lora_init(void) {
    srand(42);
    for (int L = 0; L < NL; L++) {
        LqA[L] = calloc(LORA_R*H, sizeof(float));
        LqB[L] = calloc(QH*HD*LORA_R, sizeof(float));
        LvA[L] = calloc(LORA_R*H, sizeof(float));
        LvB[L] = calloc(KH*HD*LORA_R, sizeof(float));
        gLqA[L] = calloc(LORA_R*H, sizeof(float));
        gLqB[L] = calloc(QH*HD*LORA_R, sizeof(float));
        gLvA[L] = calloc(LORA_R*H, sizeof(float));
        gLvB[L] = calloc(KH*HD*LORA_R, sizeof(float));
        mLqA[L] = calloc(LORA_R*H, sizeof(float));
        vLqA[L] = calloc(LORA_R*H, sizeof(float));
        mLqB[L] = calloc(QH*HD*LORA_R, sizeof(float));
        vLqB[L] = calloc(QH*HD*LORA_R, sizeof(float));
        mLvA[L] = calloc(LORA_R*H, sizeof(float));
        vLvA[L] = calloc(LORA_R*H, sizeof(float));
        mLvB[L] = calloc(KH*HD*LORA_R, sizeof(float));
        vLvB[L] = calloc(KH*HD*LORA_R, sizeof(float));
        for (int i = 0; i < LORA_R*H; i++) {
            LqA[L][i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
            LvA[L][i] = ((float)rand()/RAND_MAX - 0.5f) * 0.02f;
        }
    }
    printf("[sage-train] lora init: q+v x %d layers, rank %d\n", NL, LORA_R);
}

static void lora_grad_zero(void) {
    for (int L = 0; L < NL; L++) {
        memset(gLqA[L], 0, LORA_R*H*sizeof(float));
        memset(gLqB[L], 0, QH*HD*LORA_R*sizeof(float));
        memset(gLvA[L], 0, LORA_R*H*sizeof(float));
        memset(gLvB[L], 0, KH*HD*LORA_R*sizeof(float));
    }
}

__attribute__((unused)) static void lora_apply(float *o, const float *W,
                                               const float *A, const float *B,
                                               const float *x, int din, int dout) {
    matvec(o, W, x, dout, din);
    if (!A || !B) return;
    float tmp[LORA_R];
    for (int r = 0; r < LORA_R; r++) {
        float s = 0;
        for (int i = 0; i < din; i++) s += A[r*din + i] * x[i];
        tmp[r] = s;
    }
    for (int i = 0; i < dout; i++) {
        float s = 0;
        for (int r = 0; r < LORA_R; r++) s += B[i*LORA_R + r] * tmp[r];
        o[i] += SCALE * s;
    }
}

__attribute__((unused)) static void lora_bwd(float *gA, float *gB, float *dx,
                                             const float *A, const float *B,
                                             const float *x, const float *dy,
                                             int din, int dout) {
    if (!A || !B) return;
    float tmp[LORA_R];
    for (int r = 0; r < LORA_R; r++) {
        float s = 0;
        for (int i = 0; i < din; i++) s += A[r*din + i] * x[i];
        tmp[r] = s;
    }
    for (int i = 0; i < dout; i++)
        for (int r = 0; r < LORA_R; r++)
            gB[i*LORA_R + r] += dy[i] * tmp[r] * SCALE;
    if (!dx) return;
    float dtmp[LORA_R];
    for (int r = 0; r < LORA_R; r++) {
        float s = 0;
        for (int i = 0; i < dout; i++) s += B[i*LORA_R + r] * dy[i] * SCALE;
        dtmp[r] = s;
    }
    for (int r = 0; r < LORA_R; r++)
        for (int i = 0; i < din; i++) gA[r*din + i] += dtmp[r] * x[i];
    for (int i = 0; i < din; i++) {
        float s = 0;
        for (int r = 0; r < LORA_R; r++) s += A[r*din + i] * dtmp[r];
        dx[i] += s;
    }
}
__attribute__((unused)) static void adamw(float *g, float *w, float *m, float *v,
                                          float lr, int n) {
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float c1 = 1.0f - powf(b1, g_tadam);
    float c2 = 1.0f - powf(b2, g_tadam);
    for (int i = 0; i < n; i++) {
        m[i] = b1*m[i] + (1-b1)*g[i];
        v[i] = b2*v[i] + (1-b2)*g[i]*g[i];
        w[i] -= lr * (m[i]/c1) / (sqrtf(v[i]/c2) + eps);
    }
}
__attribute__((unused)) static void rope_bwd(float *x, int n_heads, int pos) {
    int half = HD / 2;
    for (int h = 0; h < n_heads; h++) {
        float *xh = x + h * HD;
        for (int i = 0; i < half; i++) {
            float freq = 1.0f / powf(10000.0f, 2.0f * i / HD);
            float th = pos * freq;
            float c = cosf(th), s = sinf(th);
            float a = xh[i], b = xh[i + half];
            xh[i] = a * c + b * s;
            xh[i + half] = -a * s + b * c;
        }
    }
}
__attribute__((unused)) static void attn_bwd(float *dQ, float *dK, float *dV,
                                             const float *dO, const float *P,
                                             const float *Q, const float *K,
                                             const float *V, int n_tok) {
    float inv = 1.0f / sqrtf(HD);
    int gqa = QH / KH;
    for (int h = 0; h < QH; h++) {
        int kh = h / gqa;
        for (int t = 0; t < n_tok; t++) {
            float dP[SEQ];
            memset(dP, 0, SEQ*sizeof(float));
            for (int s = 0; s <= t; s++) {
                for (int i = 0; i < HD; i++)
                    dP[s] += dO[t*QH*HD+h*HD+i] * V[s*KH*HD+kh*HD+i];
                for (int i = 0; i < HD; i++)
                    dV[s*KH*HD+kh*HD+i] += P[h*SEQ*SEQ+t*SEQ+s] * dO[t*QH*HD+h*HD+i];
            }
            float dsum = 0;
            for (int s = 0; s <= t; s++) dsum += P[h*SEQ*SEQ+t*SEQ+s] * dP[s];
            for (int s = 0; s <= t; s++) {
                float dS = P[h*SEQ*SEQ+t*SEQ+s] * (dP[s] - dsum) * inv;
                for (int i = 0; i < HD; i++) {
                    dQ[t*QH*HD+h*HD+i] += dS * K[s*KH*HD+kh*HD+i];
                    dK[s*KH*HD+kh*HD+i] += dS * Q[t*QH*HD+h*HD+i];
                }
            }
        }
    }
}
typedef struct {
    float *X[NL+1];
    float *xn1[NL], *xn2[NL];
    float *q[NL], *k[NL], *v[NL], *P[NL], *O[NL];
    float *proj[NL];
    float *gate[NL], *up[NL], *si[NL], *dn[NL];
} Acts;

static void acts_free(Acts *a) {
    for (int L = 0; L < NL; L++) {
        free(a->xn1[L]); free(a->xn2[L]);
        free(a->q[L]); free(a->k[L]); free(a->v[L]);
        free(a->P[L]); free(a->O[L]); free(a->proj[L]);
        free(a->gate[L]); free(a->up[L]); free(a->si[L]); free(a->dn[L]);
        if (L > 0 && a->X[L]) free(a->X[L]);
    }
    if (a->X[NL]) free(a->X[NL]);
    if (a->X[0]) free(a->X[0]);
}

__attribute__((unused)) static void forward_all(Acts *a, float *logits,
                                                 const int *ids, int n_tok) {
    a->X[0] = malloc(n_tok*H*sizeof(float));
    for (int t = 0; t < n_tok; t++)
        memcpy(a->X[0] + t*H, emb + (long)ids[t]*H, H*sizeof(float));
    for (int L = 0; L < NL; L++) {
        a->xn1[L] = malloc(n_tok*H*sizeof(float));
        a->xn2[L] = malloc(n_tok*H*sizeof(float));
        a->q[L] = malloc(n_tok*QH*HD*sizeof(float));
        a->k[L] = malloc(n_tok*KH*HD*sizeof(float));
        a->v[L] = malloc(n_tok*KH*HD*sizeof(float));
        a->P[L] = malloc(QH*SEQ*SEQ*sizeof(float));
        a->O[L] = malloc(n_tok*QH*HD*sizeof(float));
        a->proj[L] = malloc(n_tok*H*sizeof(float));
        a->gate[L] = malloc(n_tok*FFN*sizeof(float));
        a->up[L] = malloc(n_tok*FFN*sizeof(float));
        a->si[L] = malloc(n_tok*FFN*sizeof(float));
        a->dn[L] = malloc(n_tok*H*sizeof(float));
        a->X[L+1] = malloc(n_tok*H*sizeof(float));
        float *Xin = a->X[L], *Xout = a->X[L+1];
        for (int t = 0; t < n_tok; t++)
            rmsnorm(a->xn1[L] + t*H, Xin + t*H, ln1[L], H);
        for (int t = 0; t < n_tok; t++) {
            lora_apply(a->q[L] + t*QH*HD, wq[L], LqA[L], LqB[L], a->xn1[L]+t*H, H, QH*HD);
            matvec(a->k[L] + t*KH*HD, wk[L], a->xn1[L]+t*H, KH*HD, H);
            lora_apply(a->v[L] + t*KH*HD, wv[L], LvA[L], LvB[L], a->xn1[L]+t*H, H, KH*HD);
            rope_apply(a->q[L] + t*QH*HD, QH, t);
            rope_apply(a->k[L] + t*KH*HD, KH, t);
        }
        attention(a->O[L], a->q[L], a->k[L], a->v[L], n_tok);
        for (int t = 0; t < n_tok; t++) {
            matvec(a->proj[L] + t*H, wo[L], a->O[L]+t*QH*HD, H, QH*HD);
            for (int i = 0; i < H; i++) Xout[t*H+i] = Xin[t*H+i] + a->proj[L][t*H+i];
        }
        for (int t = 0; t < n_tok; t++)
            rmsnorm(a->xn2[L] + t*H, Xout + t*H, ln2[L], H);
        for (int t = 0; t < n_tok; t++) {
            matvec(a->gate[L] + t*FFN, wg[L], a->xn2[L]+t*H, FFN, H);
            matvec(a->up[L] + t*FFN, wu[L], a->xn2[L]+t*H, FFN, H);
            for (int i = 0; i < FFN; i++)
                a->si[L][t*FFN+i] = (a->gate[L][t*FFN+i] / (1.0f + expf(-a->gate[L][t*FFN+i]))) * a->up[L][t*FFN+i];
            matvec(a->dn[L] + t*H, wd[L], a->si[L]+t*FFN, H, FFN);
            for (int i = 0; i < H; i++) Xout[t*H+i] += a->dn[L][t*H+i];
        }
    }
    float fn[H];
    rmsnorm(fn, a->X[NL] + (n_tok-1)*H, fnorm, H);
    matvec(logits, emb, fn, VOC, H);
}
__attribute__((unused)) static void backward_all(Acts *a, const float *dlogits,
                                                  const int *ids, int n_tok,
                                                  float lr) {
    float *dfn = calloc(H, sizeof(float));
    float *fn = malloc(H*sizeof(float));
    rmsnorm(fn, a->X[NL] + (n_tok-1)*H, fnorm, H);
    for (int v = 0; v < VOC; v++) {
        float d = dlogits[v]; if (d == 0.0f) continue;
        for (int i = 0; i < H; i++) dfn[i] += d * emb[(long)v*H+i];
    }
    float *dXlast = calloc(n_tok*H, sizeof(float));
    float *dFnorm = calloc(H, sizeof(float));
    rmsnorm_bwd(dXlast + (n_tok-1)*H, dFnorm, a->X[NL] + (n_tok-1)*H, fnorm, dfn, H);
    for (int i = 0; i < H; i++) fnorm[i] -= lr * dFnorm[i];
    free(dfn); free(fn); free(dFnorm);
    for (int L = NL-1; L >= 0; L--) {
        float *Xin = a->X[L], *Xout = a->X[L+1];
        float *dXout = dXlast;
        float *dDn = calloc(n_tok*H, sizeof(float));
        float *dSi = calloc(n_tok*FFN, sizeof(float));
        for (int t = 0; t < n_tok; t++) {
            for (int i = 0; i < H; i++) dDn[t*H+i] = dXout[t*H+i];
            mv_bwd(NULL, dSi + t*FFN, wd[L], a->si[L]+t*FFN, dDn+t*H, H, FFN);
        }
        float *dGp = calloc(n_tok*FFN, sizeof(float));
        float *dUp = calloc(n_tok*FFN, sizeof(float));
        for (int t = 0; t < n_tok; t++)
            for (int i = 0; i < FFN; i++) {
                float gp = a->gate[L][t*FFN+i];
                float sig = 1.0f/(1.0f + expf(-gp));
                dUp[t*FFN+i] = dSi[t*FFN+i] * (gp * sig);
                dGp[t*FFN+i] = dSi[t*FFN+i] * a->up[L][t*FFN+i] * (sig + gp*sig*(1.0f-sig));
            }
        float *dXn2 = calloc(n_tok*H, sizeof(float));
        for (int t = 0; t < n_tok; t++) {
            mv_bwd(NULL, dXn2 + t*H, wg[L], a->xn2[L]+t*H, dGp+t*FFN, FFN, H);
            mv_bwd(NULL, dXn2 + t*H, wu[L], a->xn2[L]+t*H, dUp+t*FFN, FFN, H);
        }
        float *dLn2 = calloc(H, sizeof(float));
        for (int t = 0; t < n_tok; t++)
            rmsnorm_bwd(dXout + t*H, dLn2, Xout + t*H, ln2[L], dXn2 + t*H, H);
        for (int i = 0; i < H; i++) ln2[L][i] -= lr * dLn2[i];
        free(dDn); free(dSi); free(dGp); free(dUp); free(dXn2); free(dLn2);
        float *dProj = calloc(n_tok*H, sizeof(float));
        for (int t = 0; t < n_tok; t++)
            for (int i = 0; i < H; i++) dProj[t*H+i] = dXout[t*H+i];
        float *dO = calloc(n_tok*QH*HD, sizeof(float));
        for (int t = 0; t < n_tok; t++)
            mv_bwd(NULL, dO + t*QH*HD, wo[L], a->O[L]+t*QH*HD, dProj+t*H, H, QH*HD);
        float *dQ = calloc(n_tok*QH*HD, sizeof(float));
        float *dK = calloc(n_tok*KH*HD, sizeof(float));
        float *dV = calloc(n_tok*KH*HD, sizeof(float));
        attn_bwd(dQ, dK, dV, dO, a->P[L], a->q[L], a->k[L], a->v[L], n_tok);
        for (int t = 0; t < n_tok; t++) {
            rope_bwd(dQ + t*QH*HD, QH, t);
            rope_bwd(dK + t*KH*HD, KH, t);
        }
        float *dXn1 = calloc(n_tok*H, sizeof(float));
        for (int t = 0; t < n_tok; t++) {
            lora_bwd(gLqA[L], gLqB[L], dXn1 + t*H, LqA[L], LqB[L],
                     a->xn1[L]+t*H, dQ+t*QH*HD, H, QH*HD);
            mv_bwd(NULL, dXn1 + t*H, wk[L], a->xn1[L]+t*H, dK+t*KH*HD, KH*HD, H);
            lora_bwd(gLvA[L], gLvB[L], dXn1 + t*H, LvA[L], LvB[L],
                     a->xn1[L]+t*H, dV+t*KH*HD, H, KH*HD);
        }
        free(dProj); free(dO); free(dQ); free(dK); free(dV);
        float *dLn1 = calloc(H, sizeof(float));
        for (int t = 0; t < n_tok; t++)
            rmsnorm_bwd(dXout + t*H, dLn1, Xin + t*H, ln1[L], dXn1 + t*H, H);
        for (int i = 0; i < H; i++) ln1[L][i] -= lr * dLn1[i];
        free(dLn1); free(dXn1);
        if (L == 0) {
            for (int t = 0; t < n_tok; t++)
                for (int i = 0; i < H; i++)
                    emb[(long)ids[t]*H+i] -= lr * dXout[t*H+i];
        } else {
            for (int t = 0; t < n_tok; t++)
                for (int i = 0; i < H; i++) dXlast[t*H+i] = dXout[t*H+i];
        }
    }
    free(dXlast);
    for (int L = 0; L < NL; L++) {
        adamw(gLqA[L], LqA[L], mLqA[L], vLqA[L], lr, LORA_R*H);
        adamw(gLqB[L], LqB[L], mLqB[L], vLqB[L], lr, QH*HD*LORA_R);
        adamw(gLvA[L], LvA[L], mLvA[L], vLvA[L], lr, LORA_R*H);
        adamw(gLvB[L], LvB[L], mLvB[L], vLvB[L], lr, KH*HD*LORA_R);
    }
    lora_grad_zero();
}

int _old_main(int argc, char **argv) {
    const char *manifest = NULL, *output = NULL;
    int steps = 10;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--manifest") && i+1 < argc) manifest = argv[++i];
        else if (!strcmp(argv[i], "--output") && i+1 < argc) output = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i+1 < argc) steps = atoi(argv[++i]);
    }
    if (!output) {
        fprintf(stderr, "usage: %s --output <lora.bin> [--steps N] [--manifest <ignored>]\n", argv[0]);
        return 1;
    }
    if (!load_model()) return 1;
    lora_init();
    load_lora_if_exists();

    int ids[4] = { 84, 104, 101, 32 };
    int target = 116;
    float *logits = malloc(VOC * sizeof(float));
    float *dl = malloc(VOC * sizeof(float));
    float lr = 0.0001f;
    Acts a;

    printf("[sage-train] training %d steps, lr %.4f\n", steps, lr);
    for (int step = 0; step < steps; step++) {
        g_tadam++;
        memset(&a, 0, sizeof a);
        forward_all(&a, logits, ids, 4);
        float loss = ce_bwd(dl, logits, target, VOC);
        printf("[sage-train] step %3d loss %.4f\n", step, loss);
        fflush(stdout);
        backward_all(&a, dl, ids, 4, lr);
        acts_free(&a);
    }

    FILE *f = fopen(output, "wb");
    if (f) {
        fwrite("MXLORA\x01", 1, 7, f);
        int n = NL;
        fwrite(&n, sizeof(int), 1, f);
        n = LORA_R;
        fwrite(&n, sizeof(int), 1, f);
        for (int L = 0; L < NL; L++) {
            fwrite(LqA[L], sizeof(float), LORA_R*H, f);
            fwrite(LqB[L], sizeof(float), QH*HD*LORA_R, f);
            fwrite(LvA[L], sizeof(float), LORA_R*H, f);
            fwrite(LvB[L], sizeof(float), KH*HD*LORA_R, f);
        }
        fclose(f);
        printf("[sage-train] saved %s\n", output);
    }
    free(logits); free(dl);
    return 0;
}
#include <dirent.h>
#include <sys/stat.h>

/* ===== byte-level BPE tokenizer ===== */
#define VOC_MAX 50000
#define VHASH 100003
static char *vocab_str[VOC_MAX];
static int vocab_sz = 0;
static int vhash_head[VHASH];
static int vhash_next[VOC_MAX];
static const char *b2u[256];
static char b2u_buf[256][8];

static void b2u_init(void) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int pr = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (pr) { b2u_buf[b][0] = (char)b; b2u_buf[b][1] = 0; }
        else {
            int cp = 256 + n++;
            if (cp < 0x80) { b2u_buf[b][0] = cp; b2u_buf[b][1] = 0; }
            else if (cp < 0x800) {
                b2u_buf[b][0] = (char)(0xC0 | (cp >> 6));
                b2u_buf[b][1] = (char)(0x80 | (cp & 0x3F));
                b2u_buf[b][2] = 0;
            } else {
                b2u_buf[b][0] = (char)(0xE0 | (cp >> 12));
                b2u_buf[b][1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                b2u_buf[b][2] = (char)(0x80 | (cp & 0x3F));
                b2u_buf[b][3] = 0;
            }
        }
        b2u[b] = b2u_buf[b];
    }
}

static unsigned v_hash(const char *s) {
    unsigned h = 2166136261u;
    while (*s) { h ^= (unsigned char)*s++; h *= 16777619u; }
    return h % VHASH;
}

static void vocab_build_hash(void) {
    for (int i = 0; i < VHASH; i++) vhash_head[i] = -1;
    for (int i = 0; i < vocab_sz; i++) {
        if (!vocab_str[i]) continue;
        unsigned h = v_hash(vocab_str[i]);
        vhash_next[i] = vhash_head[h];
        vhash_head[h] = i;
    }
}

static int vocab_lookup(const char *s) {
    unsigned h = v_hash(s);
    for (int i = vhash_head[h]; i >= 0; i = vhash_next[i])
        if (!strcmp(vocab_str[i], s)) return i;
    return -1;
}

static void vocab_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "no vocab: %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = malloc(sz + 1); fread(buf, 1, sz, f); fclose(f); buf[sz] = 0;
    char *p = strchr(buf, '{'); if (!p) { fprintf(stderr, "bad vocab\n"); exit(1); }
    p++;
    while (*p && *p != '}') {
        while (*p == ' ' || *p == '\n' || *p == ',' || *p == '\t') p++;
        if (*p != '"') break;
        p++;
        char key[512]; int k = 0;
        while (*p && *p != '"' && k < 511) {
            if (*p == '\\' && p[1]) {
                char e = p[1];
                if (e == '"') { key[k++] = '"'; p += 2; }
                else if (e == '\\') { key[k++] = '\\'; p += 2; }
                else if (e == 'n') { key[k++] = '\n'; p += 2; }
                else if (e == 'r') { key[k++] = '\r'; p += 2; }
                else if (e == 't') { key[k++] = '\t'; p += 2; }
                else if (e == 'u') { key[k++] = '?'; p += 6; }
                else p += 2;
            } else key[k++] = *p++;
        }
        key[k] = 0;
        if (*p == '"') p++;
        while (*p == ':' || *p == ' ') p++;
        int id = 0;
        while (*p >= '0' && *p <= '9') { id = id * 10 + (*p - '0'); p++; }
        if (id >= 0 && id < VOC_MAX) { vocab_str[id] = strdup(key); if (id >= vocab_sz) vocab_sz = id + 1; }
    }
    free(buf);
    vocab_build_hash();
    printf("[sage-train] vocab %d tokens\n", vocab_sz);
}

static int byte_encode(const char *text, int *out, int max) {
    int n = 0;
    for (size_t i = 0; text[i] && n < max; i++) {
        int id = vocab_lookup(b2u[(unsigned char)text[i]]);
        out[n++] = (id < 0) ? 0 : id;
    }
    return n;
}

#define MAX_SHARDS 200000
static char *shard_paths[MAX_SHARDS];
static int shard_count = 0;
static volatile int stop_now = 0;
static void on_stop(int s) { (void)s; stop_now = 1; }

static int cmp_shard(const void *a, const void *b) {
    return strcmp(*(char**)a, *(char**)b);
}

static int shard_list(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    while ((e = readdir(d)) && shard_count < MAX_SHARDS) {
        if (e->d_name[0] == '.') continue;
        size_t l = strlen(e->d_name);
        if (l < 5 || strcmp(e->d_name + l - 4, ".txt")) continue;
        char *p = malloc(strlen(dir) + l + 2);
        sprintf(p, "%s/%s", dir, e->d_name);
        shard_paths[shard_count++] = p;
    }
    closedir(d);
    qsort(shard_paths, shard_count, sizeof(char*), cmp_shard);
    return shard_count;
}

typedef struct { int shard_idx; long byte_off; long global_step; } Ckpt;

static void ckpt_save(const char *path, Ckpt *c) {
    char tmp[1024]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    fprintf(f, "shard=%d\noff=%ld\nstep=%ld\n", c->shard_idx, c->byte_off, c->global_step);
    fclose(f); rename(tmp, path);
}

static int ckpt_load(const char *path, Ckpt *c) {
    FILE *f = fopen(path, "r"); if (!f) return 0;
    char line[128];
    c->shard_idx = 0; c->byte_off = 0; c->global_step = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "shard=", 6)) c->shard_idx = atoi(line + 6);
        else if (!strncmp(line, "off=", 4)) c->byte_off = atol(line + 4);
        else if (!strncmp(line, "step=", 5)) c->global_step = atol(line + 5);
    }
    fclose(f);
    return 1;
}

static void save_lora_now(void) {
    FILE *f = fopen(LORA_OUT, "wb");
    if (!f) return;
    fwrite("MXLORA\x01",1,7,f);
    int n = NL; fwrite(&n,4,1,f); n = LORA_R; fwrite(&n,4,1,f);
    for (int L = 0; L < NL; L++) {
        fwrite(LqA[L],4,LORA_R*H,f);
        fwrite(LqB[L],4,QH*HD*LORA_R,f);
        fwrite(LvA[L],4,LORA_R*H,f);
        fwrite(LvB[L],4,KH*HD*LORA_R,f);
    } fclose(f);
}
static int load_lora_if_exists(void) {
    FILE *f = fopen(LORA_OUT, "rb"); if (!f) return 0;
    char m[7]; if (fread(m,1,7,f)!=7||memcmp(m,"MXLORA\x01",7)){fclose(f);return 0;}
    int n,r; if(fread(&n,4,1,f)!=1||fread(&r,4,1,f)!=1){fclose(f);return 0;}
    if(n!=NL||r!=LORA_R){fclose(f);return 0;}
    for(int L=0;L<NL;L++){
        fread(LqA[L],4,LORA_R*H,f);
        fread(LqB[L],4,QH*HD*LORA_R,f);
        fread(LvA[L],4,LORA_R*H,f);
        fread(LvB[L],4,KH*HD*LORA_R,f);
    } fclose(f);
    fprintf(stderr,"[sage-train] LoRA loaded from %s\n",LORA_OUT); return 1;
}
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *sd = "/home/mayuu/.local/share/pc-truth-training/shards/gold";
    const char *ck = "/home/mayuu/.local/share/pc-truth-training/train.ckpt";
    const char *sp = "/home/mayuu/.local/share/pc-truth-training/stop";
    int max_steps = -1, per_shard = 100, seq = 32;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shards") && i+1 < argc) sd = argv[++i];
        else if (!strcmp(argv[i], "--ckpt") && i+1 < argc) ck = argv[++i];
        else if (!strcmp(argv[i], "--stop") && i+1 < argc) sp = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i+1 < argc) max_steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--per-shard") && i+1 < argc) per_shard = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seq") && i+1 < argc) seq = atoi(argv[++i]);
    }
    signal(SIGTERM, on_stop); signal(SIGINT, on_stop); signal(SIGUSR1, on_stop);

    if (!load_model()) return 1;
    lora_init();
    load_lora_if_exists();
    b2u_init();
    vocab_load("/home/mayuu/Downloads/vocab.json");
    { FILE *cf = fopen("/home/mayuu/.local/share/pc-truth-training/config/constitution.train.txt", "r");
      if (cf) { size_t cn = fread(g_const, 1, 200, cf); g_const[cn] = 0; fclose(cf);
                fprintf(stderr, "[sage-train] constitution primer: %zu chars\n", cn); } }

    int n = shard_list(sd);
    if (n == 0) { fprintf(stderr, "no shards in %s\n", sd); return 1; }
    printf("[sage-train] %d shards, seq=%d per_shard=%d\n", n, seq, per_shard);

    Ckpt c = {0, 0, 0}; ckpt_load(ck, &c);
    printf("[sage-train] resume shard %d off %ld step %ld\n", c.shard_idx, c.byte_off, c.global_step);

    float lr = 0.0001f;
    int *ids = malloc(seq * sizeof(int));
    int *tok = malloc(seq * 64 * sizeof(int));
    float *logits = malloc(VOC * sizeof(float));
    float *dlf = malloc(VOC * sizeof(float));
    char *line = malloc(65536);

    for (int si = c.shard_idx; si < n && !stop_now; si++) {
        if (max_steps > 0 && c.global_step >= max_steps) break;
        FILE *f = fopen(shard_paths[si], "r");
        if (!f) continue;
        if (si == c.shard_idx && c.byte_off > 0) fseek(f, c.byte_off, SEEK_SET);
        long cur = (si == c.shard_idx) ? c.byte_off : 0;
        int steps_this = 0;
        while (fgets(line, 65536, f) && !stop_now && steps_this < per_shard) {
            long pos = ftell(f);
            char combined[65536]; snprintf(combined, sizeof combined, "%s\n%s", g_const, line);
            int nt = byte_encode(combined, tok, seq * 64);
            for (int p = 0; p + seq + 1 <= nt && !stop_now && steps_this < per_shard; p += seq) {
                for (int i = 0; i < seq; i++) ids[i] = tok[p + i];
                int target = tok[p + seq];
                Acts a; memset(&a, 0, sizeof a);
                forward_all(&a, logits, ids, seq);
                float loss = ce_bwd(dlf, logits, target, VOC);
                g_tadam++;
                backward_all(&a, dlf, ids, seq, lr);
                acts_free(&a);
                c.global_step++;
                steps_this++;
                if (c.global_step % 10 == 0) {
                    printf("[sage-train] step %ld shard %d loss %.4f\n", c.global_step, si, loss);
                    save_lora_now();
                    fflush(stdout);
                    c.shard_idx = si; c.byte_off = cur; ckpt_save(ck, &c);
                }
                if (access(sp, F_OK) == 0) { stop_now = 1; break; }
                if (max_steps > 0 && c.global_step >= max_steps) break;
            }
            cur = pos;
        }
        fclose(f);
        c.shard_idx = si + 1; c.byte_off = 0; ckpt_save(ck, &c);
    }
    ckpt_save(ck, &c);
    printf("[sage-train] done step %ld\n", c.global_step);
    return 0;
}
