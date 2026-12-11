// The q8_k activation tier for Q4_K: correctness against the dequantized
// reference, then the GEMM shape that the 1.5B prefill actually runs.
//
//   1. Does the int16 scale-folded kernel read the block exactly? The oracle
//      is dequant_row(Q4_K) dotted with the dequantized activation under f64,
//      so it checks the nibble order, the sub-block scale extraction and the
//      dmin term, not just a second copy of the same formula.
//   2. How fast is it against dot_q4_K_q8_sx_x32 on the 8960x1536 x 505-row
//      shape that dominates the 1.5B prefill?
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <functional>
#include <immintrin.h>
#include <random>
#include <thread>
#include <vector>

#include "krk/backend.hpp"
#include "krk/quant.hpp"

using namespace krk;

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch())
        .count();
}

static void fill_q4k(std::vector<uint8_t> &w, int nblocks);

// The shapes the 1.5B prefill issues, through the real Backend::gemm_group.
// This is the only way to price the grouping, the pool and the per-call
// barriers together: the kernel probe above is single-column-block.
static int bench_group() {
    Backend *be = make_cpu_backend();
    set_vec_dot_int8(true);
    const i64 rows = 505;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    struct Shape {
        const char *name;
        i64 n_out;
        i64 n_in;
        int n_mat;
    } shapes[] = {
        {"qkv   3 x 1536x1536", 1536, 1536, 3},
        {"o     1 x 1536x1536", 1536, 1536, 1},
        {"kv    1 x 256x1536", 256, 1536, 1},
        {"qkv4  4 x 1536x1536", 1536, 1536, 4},
        {"gate  2 x 8960x1536", 8960, 1536, 2},
        {"down  1 x 1536x8960", 1536, 8960, 1},
    };
    for (const Shape &s : shapes) {
        const int nb = static_cast<int>(s.n_in / 256);
        std::vector<std::vector<uint8_t>> w(s.n_mat);
        std::vector<const void *> wp(s.n_mat);
        std::vector<void *> op(s.n_mat);
        std::vector<std::vector<float>> out(s.n_mat);
        for (int m = 0; m < s.n_mat; m++) {
            w[m].resize(static_cast<size_t>(s.n_out) * nb * 144);
            fill_q4k(w[m], static_cast<int>(s.n_out) * nb);
            wp[m] = w[m].data();
            out[m].assign(static_cast<size_t>(rows) * s.n_out, 0.0f);
            op[m] = out[m].data();
        }
        std::vector<float> X(static_cast<size_t>(rows) * s.n_in);
        for (auto &v : X) v = dist(rng);
        std::vector<i64> no(s.n_mat, s.n_out);
        double best = 1e9;
        for (int rep = 0; rep < 3; rep++) {
            const double t0 = now_s();
            be->gemm_group(op.data(), X.data(), wp.data(), DType::Q4_K,
                           no.data(), s.n_in, s.n_mat, rows);
            const double t1 = now_s();
            best = std::min(best, t1 - t0);
        }
        const double flops = 2.0 * rows * s.n_out * s.n_in * s.n_mat;
        std::printf("%s : %.2f ms  %.1f GMAC/s\n", s.name, best * 1e3,
                    flops / best / 1e9);
    }

    // The per-matrix entry, which is what the engine uses for projections it
    // does not group. Same weights, same rows, one matrix per call.
    {
        const i64 n_out = 8960, n_in = 1536;
        const int nb = static_cast<int>(n_in / 256);
        std::vector<uint8_t> w(static_cast<size_t>(n_out) * nb * 144);
        fill_q4k(w, static_cast<int>(n_out) * nb);
        std::vector<float> out(static_cast<size_t>(rows) * n_out);
        std::vector<float> X(static_cast<size_t>(rows) * n_in);
        for (auto &v : X) v = dist(rng);
        double best = 1e9;
        for (int rep = 0; rep < 3; rep++) {
            const double t0 = now_s();
            be->gemm(out.data(), X.data(), w.data(), DType::Q4_K, n_out, n_in,
                     rows);
            const double t1 = now_s();
            best = std::min(best, t1 - t0);
        }
        const double flops = 2.0 * rows * n_out * n_in;
        std::printf("gemm() gate 1 x 8960x1536 : %.2f ms  %.1f GMAC/s\n",
                    best * 1e3, flops / best / 1e9);
    }
    delete be;
    return 0;
}

static void fill_q4k(std::vector<uint8_t> &w, int nblocks) {
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int b = 0; b < nblocks; b++) {
        uint8_t *p = w.data() + static_cast<size_t>(b) * 144;
        // Valid f16 d/dmin (both small positives), then arbitrary but valid
        // 6-bit packed scales and quants. The kernel must agree with
        // dequant_row() on whatever these bytes mean.
        p[0] = 0x00; p[1] = 0x22;   // ~1.5e-5
        p[2] = 0x00; p[3] = 0x1E;   // ~1.2e-5
        for (int i = 4; i < 144; i++)
            p[i] = static_cast<uint8_t>(byte(rng));
    }
}

// Q6_K: ql[128], qh[64], scales[16] int8, d f16 at 208. Only d needs a valid
// value; the scales are signed bytes by definition and the quants are 6-bit.
static void fill_q6k(std::vector<uint8_t> &w, int nblocks) {
    std::mt19937 rng(4321);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int b = 0; b < nblocks; b++) {
        uint8_t *p = w.data() + static_cast<size_t>(b) * 210;
        for (int i = 0; i < 208; i++) p[i] = static_cast<uint8_t>(byte(rng));
        p[208] = 0x00; p[209] = 0x22;   // d ~1.5e-5
    }
}

// Q4_K x8 / q8_Kx4 oracle: repack 8 weight rows, quantize 4 activation rows,
// run the ported AVX2 kernel, compare every (row, column) against
// dequant_row(Q4_K) dotted with the dequantized x4 activation under f64.
static int bench_q4kx8() {
    const int n_in = 1536;
    const int nblocks = n_in / 256;
    const int cols = 8;
    const int rows = 4;

    std::vector<uint8_t> w(static_cast<size_t>(cols) * nblocks * 144);
    fill_q4k(w, cols * nblocks);
    if (std::getenv("KRK_BENCH_Q4KX8_NOMIN")) {
        for (int c = 0; c < cols; c++)
            for (int b = 0; b < nblocks; b++) {
                uint8_t *p = w.data() + (static_cast<size_t>(c) * nblocks + b) * 144;
                p[2] = 0;
                p[3] = 0;
            }
    }
    if (std::getenv("KRK_BENCH_Q4KX8_SAME")) {
        for (int c = 1; c < cols; c++)
            std::memcpy(w.data() + static_cast<size_t>(c) * nblocks * 144,
                        w.data(), static_cast<size_t>(nblocks) * 144);
    }
    std::vector<uint8_t> wr(static_cast<size_t>(nblocks) * 1152);
    repack_q4_K_x8(w.data(), cols, n_in, wr.data());

    std::mt19937 rng(77);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> xf(static_cast<size_t>(rows) * n_in);
    for (auto &v : xf) v = dist(rng);
    const f32 *xr[4] = {xf.data(), xf.data() + n_in, xf.data() + 2 * n_in,
                        xf.data() + 3 * n_in};
    // Four x4 blocks: the kernel reads 16 rows for nr=16; rows 4..15 are zero.
    std::vector<uint8_t> a4(static_cast<size_t>(4 * nblocks) * 1168, 0);
    quantize_q8_Kx4(xf.data(), n_in, a4.data());

    std::vector<float> out(16 * cols, 0.0f);
    gemm_q4_Kx8_q8_Kx4(n_in, out.data(), cols, wr.data(), a4.data(), 16, cols);

    std::vector<float> wf(static_cast<size_t>(cols) * n_in);
    for (int c = 0; c < cols; c++)
        dequant_row(DType::Q4_K,
                    w.data() + static_cast<size_t>(c) * nblocks * 144,
                    wf.data() + static_cast<size_t>(c) * n_in, n_in);

    double worst = 0.0;
    int wi = -1, wj = -1;
    double wref = 0, wgot = 0;
    for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
            double ref = 0.0;
            for (int blk = 0; blk < nblocks; blk++) {
                const uint8_t *base = a4.data() + static_cast<size_t>(blk) * 1168;
                const float d = reinterpret_cast<const float *>(base)[r];
                const int8_t *aq = reinterpret_cast<const int8_t *>(base + 16);
                for (int i = 0; i < 256; i++) {
                    const int pos = blk * 256 + i;
                    const int q = aq[32 * (i / 8) + r * 8 + (i % 8)];
                    ref += static_cast<double>(wf[c * n_in + pos]) *
                           static_cast<double>(d) * q;
                }
            }
            const double got = out[r * cols + c];
            const double rel =
                std::fabs(got - ref) / std::max(1e-30, std::fabs(ref));
            if (rel > worst) {
                worst = rel;
                wi = r;
                wj = c;
                wref = ref;
                wgot = got;
            }
        }
    }
    std::printf("q4kx8 correctness: worst relative %.3g at r%d c%d ref=%.9g got=%.9g\n",
                worst, wi, wj, wref, wgot);
    // The 4-row tail loop and the 16-row main loop must agree per row, or a
    // token's bits would depend on the chunk size it happened to land in.
    {
        std::vector<float> out4(4 * cols, -1.0f);
        gemm_q4_Kx8_q8_Kx4(n_in, out4.data(), cols, wr.data(), a4.data(), 4, cols);
        int diff = 0;
        double md = 0.0;
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < cols; c++) {
                const double d = std::fabs(static_cast<double>(out4[r * cols + c]) -
                                           static_cast<double>(out[r * cols + c]));
                if (d != 0.0) diff++;
                if (d > md) md = d;
            }
        std::printf("q4kx8 4-row vs 16-row: %d/%d differ max|d|=%.3g\n", diff,
                    4 * cols, md);
        if (diff) {
            std::printf("FAIL: the 4-row path is not bit-identical\n");
            return 1;
        }
    }
    // Cost of the per-call x4 activation build at the 505-row prefill shape.
    {
        std::vector<float> big(static_cast<size_t>(512) * n_in);
        for (auto &v : big) v = dist(rng);
        std::vector<uint8_t> o4(static_cast<size_t>(128 * nblocks) * 1168);
        double best = 1e9;
        for (int rep = 0; rep < 5; rep++) {
            const double t0 = now_s();
            for (int g = 0; g < 128; g++)
                quantize_q8_Kx4(
                    big.data() + static_cast<size_t>(g) * 4 * n_in, n_in,
                    o4.data() + static_cast<size_t>(g) * nblocks * 1168);
            const double t1 = now_s();
            best = std::min(best, t1 - t0);
        }
        std::printf("x4 build 512x1536: %.3f ms\n", best * 1e3);
    }
    if (worst > 2e-5) {
        std::printf("FAIL: q4_Kx8 kernel does not reproduce the dequantized dot\n");
        return 1;
    }
    return 0;
}

// Q6_K oracle: the int16 scale fold against dequant_row dotted with the
// dequantized activation under f64.
static int bench_q6k() {
    const int n_in = 1536;
    const int nblocks = n_in / 256;
    const int rows = 8;
    std::vector<uint8_t> w(static_cast<size_t>(nblocks) * 210);
    fill_q6k(w, nblocks);

    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> xf(static_cast<size_t>(rows) * n_in);
    for (auto &v : xf) v = dist(rng);
    std::vector<int8_t> xq(static_cast<size_t>(rows) * n_in);
    std::vector<float> dx(static_cast<size_t>(rows) * nblocks);
    std::vector<int16_t> bs(static_cast<size_t>(rows) * nblocks * 16);
    for (int r = 0; r < rows; r++)
        quantize_q8_row_k16(xf.data() + static_cast<size_t>(r) * n_in, n_in,
                            xq.data() + static_cast<size_t>(r) * n_in,
                            dx.data() + static_cast<size_t>(r) * nblocks,
                            bs.data() + static_cast<size_t>(r) * nblocks * 16);

    std::vector<float> got(static_cast<size_t>(rows) * 3, 0.0f);
    dot_q6_K_q8_k_x8(w.data(), xq.data(), dx.data(), bs.data(), n_in, n_in,
                     nblocks, nblocks * 16, got.data() + 1, 3);

    std::vector<float> wf(n_in);
    dequant_row(DType::Q6_K, w.data(), wf.data(), n_in);
    double worst = 0.0;
    for (int r = 0; r < rows; r++) {
        double ref = 0.0;
        for (int i = 0; i < n_in; i++) {
            const int blk = i / 256;
            ref += static_cast<double>(wf[i]) *
                   (static_cast<double>(dx[static_cast<size_t>(r) * nblocks + blk]) *
                    static_cast<double>(xq[static_cast<size_t>(r) * n_in + i]));
        }
        const double g = got[r * 3 + 1];
        const double rel = std::fabs(g - ref) / std::max(1e-30, std::fabs(ref));
        if (rel > worst) worst = rel;
        std::printf("  q6 r%d ref=%.9g got=%.9g rel=%.3g\n", r, ref, g, rel);
    }
    std::printf("q6k_k correctness: worst relative %.3g\n", worst);
    if (worst > 2e-5) {
        std::printf("FAIL: Q6_K kernel does not reproduce the dequantized dot\n");
        return 1;
    }
    // The xR tile above is what prefill uses. The single-row kernel is a
    // DIFFERENT body, and it is what the tied output head and every decode
    // step use -- it was never in this oracle. qwen2-1.5B generates " the"
    // where llama generates " Paris" with a stable prefill hash, which is
    // exactly this shape: correct hidden state, wrong head row.
    {
        double w1 = 0.0;
        for (int r = 0; r < rows; r++) {
            const f32 g1 = dot_q6_K_q8_k_1(
                w.data(), xq.data() + static_cast<size_t>(r) * n_in,
                dx.data() + static_cast<size_t>(r) * nblocks,
                bs.data() + static_cast<size_t>(r) * nblocks * 16, n_in);
            double ref = 0.0;
            for (int i = 0; i < n_in; i++) {
                const int blk = i / 256;
                ref += static_cast<double>(wf[i]) *
                       (static_cast<double>(
                            dx[static_cast<size_t>(r) * nblocks + blk]) *
                        static_cast<double>(
                            xq[static_cast<size_t>(r) * n_in + i]));
            }
            const double rel =
                std::fabs(g1 - ref) / std::max(1e-30, std::fabs(ref));
            w1 = std::max(w1, rel);
            std::printf("  q6_1 r%d ref=%.9g got=%.9g rel=%.3g\n", r, ref, g1,
                        rel);
        }
        std::printf("q6k_1 correctness: worst relative %.3g\n", w1);
        if (w1 > 2e-5) {
            std::printf("FAIL: dot_q6_K_q8_k_1 does not match the reference\n");
            return 1;
        }
    }
    return 0;
}

// ---- one 16-row tile, component budget ----------------------------------
// The expert GEMM calls dot_q4_K_q8_k_x16 once per output row with 16
// activation rows, so this tile IS the kernel for a routed group. Each variant
// below removes exactly one suspect; the difference is that part's budget:
//   * the eight scalar get_scale_min_k4 unpacks per 256-value block;
//   * the per-row min-term chain (madd, two hadds, cvt, f32 add).
static inline void gsm_k4_ref(int j, const uint8_t *q, uint8_t *a, uint8_t *b) {
    if (j < 4) {
        *a = q[j] & 63;
        *b = q[j + 4] & 63;
    } else {
        *a = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *b = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

template <bool DO_UNPACK, bool DO_MIN>
static __attribute__((target("avx2,fma"))) void tile_variant(
    const uint8_t *w, const int8_t *xq, const float *dx, const int16_t *bs,
    int n, float *out) {
    const __m256i kLo = _mm256_set1_epi8(0x0F);
    __m256 sum[16];
    float sub[16];
    for (int r = 0; r < 16; r++) {
        sum[r] = _mm256_setzero_ps();
        sub[r] = 0.0f;
    }
    const int nb_total = n / 256;
    for (int nb = 0; nb < nb_total; nb++, w += 144) {
        const float d = fp16_to_fp32(static_cast<uint16_t>(w[0] | (w[1] << 8)));
        const float dmin =
            fp16_to_fp32(static_cast<uint16_t>(w[2] | (w[3] << 8)));
        const uint8_t *sc = w + 4;
        const uint8_t *qs = w + 16;
        __m256i ss[8];
        uint8_t m8[8];
        for (int s = 0; s < 8; s++) {
            uint8_t a, b;
            if (DO_UNPACK) {
                gsm_k4_ref(s, sc, &a, &b);
            } else {
                a = 16;
                b = 8;
            }
            ss[s] = _mm256_set1_epi16(static_cast<short>(a));
            m8[s] = b;
        }
        const __m128i mins = _mm256_castsi256_si128(
            _mm256_cvtepu8_epi16(_mm_loadl_epi64(
                reinterpret_cast<const __m128i *>(m8))));
        __m256i qv[8];
        for (int g = 0; g < 4; g++) {
            const __m256i qb = _mm256_loadu_si256(
                reinterpret_cast<const __m256i *>(qs + 32 * g));
            qv[2 * g] = _mm256_and_si256(qb, kLo);
            qv[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(qb, 4), kLo);
        }
        for (int r = 0; r < 16; r++) {
            const int8_t *xr = xq + static_cast<long long>(r) * n + nb * 256;
            __m256i a = _mm256_setzero_si256();
            for (int s = 0; s < 8; s++) {
                const __m256i xv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(xr + 32 * s));
                a = _mm256_add_epi32(
                    a, _mm256_madd_epi16(_mm256_maddubs_epi16(qv[s], xv),
                                         ss[s]));
            }
            const float dxr =
                dx[static_cast<long long>(r) * nb_total + nb];
            sum[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a),
                                     _mm256_set1_ps(d * dxr), sum[r]);
            if (DO_MIN) {
                const __m128i bsv = _mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(
                        bs + static_cast<long long>(r) * nb_total * 8 + nb * 8));
                __m128i mi = _mm_madd_epi16(bsv, mins);
                mi = _mm_hadd_epi32(mi, mi);
                mi = _mm_hadd_epi32(mi, mi);
                sub[r] += dmin * dxr * static_cast<float>(_mm_cvtsi128_si32(mi));
            }
        }
    }
    for (int r = 0; r < 16; r++) {
        __m128 lo = _mm256_castps256_ps128(sum[r]);
        __m128 hi = _mm256_extractf128_ps(sum[r], 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        out[r] = _mm_cvtss_f32(lo) - sub[r];
    }
}

static int bench_tile() {
    const int n_in = 2048; // the GLM-4.7 expert matrix inner dimension
    const int nblocks = n_in / 256;
    std::vector<uint8_t> w(static_cast<size_t>(nblocks) * 144);
    fill_q4k(w, nblocks);
    std::mt19937 rng(3);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> xf(static_cast<size_t>(16) * n_in);
    for (auto &v : xf) v = dist(rng);
    std::vector<int8_t> xq(static_cast<size_t>(16) * n_in);
    std::vector<float> dx(static_cast<size_t>(16) * nblocks);
    std::vector<int16_t> bs(static_cast<size_t>(16) * nblocks * 8);
    for (int r = 0; r < 16; r++)
        quantize_q8_row_k(xf.data() + static_cast<size_t>(r) * n_in, n_in,
                          xq.data() + static_cast<size_t>(r) * n_in,
                          dx.data() + static_cast<size_t>(r) * nblocks,
                          bs.data() + static_cast<size_t>(r) * nblocks * 8);
    std::vector<float> out(16);
    const int iters = 300000;
    float sink = 0.0f;
    auto run = [&](const char *name, const std::function<void()> &fn) {
        const double t0 = now_s();
        for (int i = 0; i < iters; i++) fn();
        const double dt = now_s() - t0;
        sink += out[0];
        std::printf("  %-20s %8.2f ns/tile  %6.1f GMAC/s/tile\n", name,
                    dt / iters * 1e9,
                    16.0 * n_in / (dt / iters) / 1e9);
    };
    // Wider-dot question: ROWS=8/16/32 with 32 activation rows available. The
    // register budget is the thing under test: sum[ROWS] + qv[8] + ss[8] must
    // fit 16 YMM registers, and it does not at ROWS=16, so if wider helped the
    // per-MAC time would fall from x8 to x32. It is reported per MAC, not per
    // call, because the tiles cover different row counts.
    std::vector<int8_t> xq32(static_cast<size_t>(32) * n_in);
    std::vector<float> dx32(static_cast<size_t>(32) * nblocks);
    std::vector<int16_t> bs32(static_cast<size_t>(32) * nblocks * 8);
    for (int r = 0; r < 32; r++) {
        const f32 *src = xf.data() + static_cast<size_t>(r % 16) * n_in;
        quantize_q8_row_k(src, n_in, xq32.data() + static_cast<size_t>(r) * n_in,
                          dx32.data() + static_cast<size_t>(r) * nblocks,
                          bs32.data() + static_cast<size_t>(r) * nblocks * 8);
    }
    auto run_rows = [&](int tr, const std::function<void()> &fn) {
        const double t0 = now_s();
        for (int i = 0; i < iters; i++) fn();
        const double dt = now_s() - t0;
        sink += out[0];
        std::printf("  x%-2d rows            %8.2f ns/call %6.1f GMAC/s/tile\n",
                    tr, dt / iters * 1e9,
                    static_cast<double>(tr) * n_in / (dt / iters) / 1e9);
    };
    std::printf("one 16-row Q4_K tile, n=%d, %d blocks (sink %.3g)\n", n_in,
                nblocks, sink);
    run("shipped x16", [&] {
        dot_q4_K_q8_k_x16(w.data(), xq.data(), dx.data(), bs.data(), n_in,
                          n_in, nblocks, nblocks * 8, out.data(), 1);
    });
    run_rows(8, [&] {
        dot_q4_K_q8_k_x8(w.data(), xq32.data(), dx32.data(), bs32.data(), n_in,
                         n_in, nblocks, nblocks * 8, out.data(), 1);
    });
    run_rows(16, [&] {
        dot_q4_K_q8_k_x16(w.data(), xq32.data(), dx32.data(), bs32.data(), n_in,
                          n_in, nblocks, nblocks * 8, out.data(), 1);
    });
    run_rows(32, [&] {
        dot_q4_K_q8_k_x32(w.data(), xq32.data(), dx32.data(), bs32.data(), n_in,
                          n_in, nblocks, nblocks * 8, out.data(), 1);
    });
    // Q6_K, same 2048-wide tile. In-model q6k_rN runs at 225.7 GMAC/s against
    // q4k's 422.7 after krows=8 and the unpack count were ruled out; qv[8] is
    // built once per block and reused for every row, so if the per-MAC rate is
    // flat across widths the limit is the row loop (qv[8]+scv[8]+scv16+sum[ROWS]
    // against 16 YMM), not the unpack.
    std::vector<uint8_t> w6(static_cast<size_t>(nblocks) * 210);
    fill_q6k(w6, nblocks);
    std::vector<int8_t> xq16(static_cast<size_t>(32) * n_in);
    std::vector<float> dx16(static_cast<size_t>(32) * nblocks);
    std::vector<int16_t> bs16(static_cast<size_t>(32) * nblocks * 16);
    for (int r = 0; r < 32; r++) {
        const f32 *src = xf.data() + static_cast<size_t>(r % 16) * n_in;
        quantize_q8_row_k16(src, n_in, xq16.data() + static_cast<size_t>(r) * n_in,
                            dx16.data() + static_cast<size_t>(r) * nblocks,
                            bs16.data() + static_cast<size_t>(r) * nblocks * 16);
    }
    auto run_q6 = [&](int tr, const std::function<void()> &fn) {
        const double t0 = now_s();
        for (int i = 0; i < iters; i++) fn();
        const double dt = now_s() - t0;
        sink += out[0];
        std::printf("  q6k x%-2d rows        %8.2f ns/call %6.1f GMAC/s/tile\n",
                    tr, dt / iters * 1e9,
                    static_cast<double>(tr) * n_in / (dt / iters) / 1e9);
    };
    run_q6(8, [&] {
        dot_q6_K_q8_k_x8(w6.data(), xq16.data(), dx16.data(), bs16.data(), n_in,
                         n_in, nblocks, nblocks * 16, out.data(), 1);
    });
    run_q6(16, [&] {
        dot_q6_K_q8_k_x16(w6.data(), xq16.data(), dx16.data(), bs16.data(), n_in,
                          n_in, nblocks, nblocks * 16, out.data(), 1);
    });
    run_q6(32, [&] {
        dot_q6_K_q8_k_x32(w6.data(), xq16.data(), dx16.data(), bs16.data(), n_in,
                          n_in, nblocks, nblocks * 16, out.data(), 1);
    });
    run("local full", [&] {
        tile_variant<true, true>(w.data(), xq.data(), dx.data(), bs.data(),
                                 n_in, out.data());
    });
    run("no min chain", [&] {
        tile_variant<true, false>(w.data(), xq.data(), dx.data(), bs.data(),
                                  n_in, out.data());
    });
    run("no scale unpack", [&] {
        tile_variant<false, true>(w.data(), xq.data(), dx.data(), bs.data(),
                                  n_in, out.data());
    });
    run("neither", [&] {
        tile_variant<false, false>(w.data(), xq.data(), dx.data(), bs.data(),
                                   n_in, out.data());
    });
    return 0;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (std::getenv("KRK_BENCH_TILE")) return bench_tile();
    if (std::getenv("KRK_BENCH_GROUP")) return bench_group();
    if (std::getenv("KRK_BENCH_Q6K")) return bench_q6k();
    if (std::getenv("KRK_BENCH_Q4KX8")) return bench_q4kx8();
    const int n_in = 1536;             // 1.5B hidden
    const int nblocks = n_in / 256;
    const int rows = 8;

    std::vector<uint8_t> w(static_cast<size_t>(nblocks) * 144);
    fill_q4k(w, nblocks);

    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> xf(static_cast<size_t>(rows) * n_in);
    for (auto &v : xf) v = dist(rng);

    std::vector<int8_t> xq(static_cast<size_t>(rows) * n_in);
    std::vector<float> dxk(static_cast<size_t>(rows) * nblocks);
    std::vector<int16_t> bs(static_cast<size_t>(rows) * nblocks * 8);
    for (int r = 0; r < rows; r++)
        quantize_q8_row_k(xf.data() + static_cast<size_t>(r) * n_in, n_in,
                          xq.data() + static_cast<size_t>(r) * n_in,
                          dxk.data() + static_cast<size_t>(r) * nblocks,
                          bs.data() + static_cast<size_t>(r) * nblocks * 8);

    std::vector<float> got(static_cast<size_t>(rows) * 3, 0.0f);
    dot_q4_K_q8_k_x8(w.data(), xq.data(), dxk.data(), bs.data(), n_in, n_in,
                     nblocks, nblocks * 8, got.data() + 1, 3);

    std::vector<float> wf(n_in);
    dequant_row(DType::Q4_K, w.data(), wf.data(), n_in);
    double worst = 0.0, worst_ref = 0.0;
    for (int r = 0; r < rows; r++) {
        double ref = 0.0;
        for (int i = 0; i < n_in; i++) {
            const int blk = i / 256;
            ref += static_cast<double>(wf[i]) *
                   (static_cast<double>(dxk[static_cast<size_t>(r) * nblocks + blk]) *
                    static_cast<double>(xq[static_cast<size_t>(r) * n_in + i]));
        }
        const double g = got[r * 3 + 1];
        const double rel = std::fabs(g - ref) / std::max(1e-30, std::fabs(ref));
        if (rel > worst) worst = rel;
        worst_ref = std::max(worst_ref, std::fabs(ref));
        std::printf("  r%d ref=%.9g got=%.9g rel=%.3g\n", r, ref, g, rel);
    }
    std::printf("q4k_k correctness: worst relative %.3g (scales up to %.3g)\n",
                worst, worst_ref);
    if (worst > 2e-5) {
        std::printf("FAIL: kernel does not reproduce the dequantized dot\n");
        return 1;
    }
    if (std::getenv("KRK_STOP_EARLY")) return 0;

    // ---- throughput: the 8960 x 1536 projection, 505 rows ----
    const int n_out = 8960;
    const int nrows = 505;
    std::vector<uint8_t> W(static_cast<size_t>(n_out) * nblocks * 144);
    fill_q4k(W, n_out * nblocks);

    std::vector<float> X(static_cast<size_t>(nrows) * n_in);
    for (auto &v : X) v = dist(rng);
    std::vector<int8_t> XQ(static_cast<size_t>(nrows) * n_in);
    const int nsub = n_in / 32;
    std::vector<float> XD(static_cast<size_t>(nrows) * nsub);
    std::vector<int32_t> XS(static_cast<size_t>(nrows) * nsub);
    std::vector<int16_t> XB(static_cast<size_t>(nrows) * nblocks * 8);
    std::vector<float> Y(static_cast<size_t>(nrows) * n_out);
    const size_t row_bytes = static_cast<size_t>(nblocks) * 144;

    double t0 = now_s();
    for (int r = 0; r < nrows; r++)
        quantize_q8_row_sx(X.data() + static_cast<size_t>(r) * n_in, n_in,
                           XQ.data() + static_cast<size_t>(r) * n_in,
                           XD.data() + static_cast<size_t>(r) * nsub,
                           XS.data() + static_cast<size_t>(r) * nsub);
    double t1 = now_s();
    std::printf("quantize_q8_row_sx : %.1f ms\n", (t1 - t0) * 1e3);

    std::vector<int8_t> XQK(static_cast<size_t>(nrows) * n_in);
    std::vector<float> XDK(static_cast<size_t>(nrows) * nblocks);
    t0 = now_s();
    for (int r = 0; r < nrows; r++)
        quantize_q8_row_k(X.data() + static_cast<size_t>(r) * n_in, n_in,
                          XQK.data() + static_cast<size_t>(r) * n_in,
                          XDK.data() + static_cast<size_t>(r) * nblocks,
                          XB.data() + static_cast<size_t>(r) * nblocks * 8);
    t1 = now_s();
    std::printf("quantize_q8_row_k  : %.1f ms\n", (t1 - t0) * 1e3);

    const double macs = 2.0 * nrows * n_out * n_in;

    // old tier: x32, the current default
    t0 = now_s();
    for (int o = 0; o < n_out; o++) {
        const uint8_t *wr = W.data() + o * row_bytes;
        int r = 0;
        for (; r + 32 <= nrows; r += 32)
            dot_q4_K_q8_sx_x32(wr, XQ.data() + static_cast<size_t>(r) * n_in,
                               XD.data() + static_cast<size_t>(r) * nsub,
                               XS.data() + static_cast<size_t>(r) * nsub,
                               n_in, n_in, nsub, nsub,
                               Y.data() + static_cast<size_t>(r) * n_out + o,
                               n_out);
        for (; r + 8 <= nrows; r += 8)
            dot_q4_K_q8_sx_x8(wr, XQ.data() + static_cast<size_t>(r) * n_in,
                              XD.data() + static_cast<size_t>(r) * nsub,
                              XS.data() + static_cast<size_t>(r) * nsub,
                              n_in, n_in, nsub, nsub,
                              Y.data() + static_cast<size_t>(r) * n_out + o,
                              n_out);
    }
    t1 = now_s();
    const double old_s = t1 - t0;
    std::printf("x32 per-row epilogue: %.1f ms  %.1f GMAC/s\n", old_s * 1e3,
                macs / old_s / 1e9);

    // new tier
    if (std::getenv("KRK_SKIP_NEW")) { std::printf("skip new\n"); return 0; }
    t0 = now_s();
    for (int o = 0; o < n_out; o++) {
        const uint8_t *wr = W.data() + o * row_bytes;
        int r = 0;
        for (; r + 8 <= nrows; r += 8)
            dot_q4_K_q8_k_x8(wr, XQK.data() + static_cast<size_t>(r) * n_in,
                             XDK.data() + static_cast<size_t>(r) * nblocks,
                             XB.data() + static_cast<size_t>(r) * nblocks * 8,
                             n_in, n_in, nblocks, nblocks * 8,
                             Y.data() + static_cast<size_t>(r) * n_out + o,
                             n_out);
    }
    t1 = now_s();
    const double new_s = t1 - t0;
    std::printf("k  int16-folded x8  : %.1f ms  %.1f GMAC/s\n", new_s * 1e3,
                macs / new_s / 1e9);

    // all-core: disjoint column ranges, x16 tiles, the shape the grouped
    // prefill actually issues. This is the scaling question the single-thread
    // number cannot answer.
    for (int nt : {6, 12}) {
        std::vector<std::thread> th;
        std::atomic<int> next{0};
        const int nchunk = (n_out + 63) / 64;
        t0 = now_s();
        for (int t = 0; t < nt; t++)
            th.emplace_back([&] {
                for (;;) {
                    const int c = next.fetch_add(1);
                    if (c >= nchunk) break;
                    const int o0 = c * 64, o1 = std::min(n_out, o0 + 64);
                    for (int o = o0; o < o1; o++) {
                        const uint8_t *wr = W.data() + o * row_bytes;
                        int r = 0;
                        for (; r + 16 <= nrows; r += 16)
                            dot_q4_K_q8_k_x16(
                                wr, XQK.data() + static_cast<size_t>(r) * n_in,
                                XDK.data() + static_cast<size_t>(r) * nblocks,
                                XB.data() + static_cast<size_t>(r) * nblocks * 8,
                                n_in, n_in, nblocks, nblocks * 8,
                                Y.data() + static_cast<size_t>(r) * n_out + o,
                                n_out);
                        for (; r + 8 <= nrows; r += 8)
                            dot_q4_K_q8_k_x8(
                                wr, XQK.data() + static_cast<size_t>(r) * n_in,
                                XDK.data() + static_cast<size_t>(r) * nblocks,
                                XB.data() + static_cast<size_t>(r) * nblocks * 8,
                                n_in, n_in, nblocks, nblocks * 8,
                                Y.data() + static_cast<size_t>(r) * n_out + o,
                                n_out);
                    }
                }
            });
        for (auto &x : th) x.join();
        t1 = now_s();
        std::printf("k x16 %2d threads    : %.1f ms  %.1f GMAC/s\n", nt,
                    (t1 - t0) * 1e3, macs / (t1 - t0) / 1e9);
    }
    std::printf("speedup: %.2fx (single thread)\n", old_s / new_s);
    return 0;
}
