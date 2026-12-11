// Bit-for-bit probe: the batched Q4_K x8/x32 kernels against the per-row
// dot_q4_K_q8_sx() they are supposed to replace. The 2026-12-11 CPU A/B showed
// the batched path producing incoherent text on a Q4_K_M model; this isolates
// the arithmetic from the engine, with a valid Q4_K block header and the same
// q8 activation sidecar the backend builds.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "krk/quant.hpp"

using namespace krk;

int main() {
    const int nb = 35;                // 8960 values, the 1.5B ff width
    const int n = nb * 256;
    const int nsub = n / 32;
    const int rows = 32;
    std::vector<uint8_t> w(static_cast<size_t>(nb) * 144);
    for (int b = 0; b < nb; b++) {
        uint8_t *p = w.data() + static_cast<size_t>(b) * 144;
        p[0] = 0x00; p[1] = 0x3C;     // d = 1.0
        p[2] = 0x00; p[3] = 0x38;     // dmin = 0.5
        for (int i = 4; i < 144; i++)
            p[i] = static_cast<uint8_t>((i * 37 + b * 11) & 0xFF);
    }
    std::vector<int8_t> xq(static_cast<size_t>(rows) * n);
    std::vector<float> dx(static_cast<size_t>(rows) * nsub);
    std::vector<int32_t> sx(static_cast<size_t>(rows) * nsub, 0);
    std::vector<float> xf(static_cast<size_t>(rows) * n);
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < n; i++)
            xf[static_cast<size_t>(r) * n + i] =
                0.37f * std::sin(static_cast<float>(i * 0.017 + r)) +
                0.11f * std::cos(static_cast<float>(i * 0.031 - r));
        // The backend's own quantizer, not a hand-built sidecar: this is the
        // path that fills xq/dx/sx in gemm().
        quantize_q8_row_sx(xf.data() + static_cast<size_t>(r) * n, n,
                           xq.data() + static_cast<size_t>(r) * n,
                           dx.data() + static_cast<size_t>(r) * nsub,
                           sx.data() + static_cast<size_t>(r) * nsub);
    }

    std::vector<float> ref(static_cast<size_t>(rows));
    for (int r = 0; r < rows; r++)
        ref[r] = dot_q4_K_q8_sx(
            w.data(), xq.data() + static_cast<size_t>(r) * n,
            dx.data() + static_cast<size_t>(r) * nsub,
            sx.data() + static_cast<size_t>(r) * nsub, n);

    std::vector<float> got8(8 * 97, -1.0f), got32(32 * 97, -1.0f);
    dot_q4_K_q8_sx_x8(w.data(), xq.data(), dx.data(), sx.data(), n, n, nsub,
                      nsub, got8.data() + 3, 97);
    dot_q4_K_q8_sx_x32(w.data(), xq.data(), dx.data(), sx.data(), n, n, nsub,
                       nsub, got32.data() + 3, 97);

    int bad8 = 0, bad32 = 0;
    double max8 = 0.0, max32 = 0.0;
    for (int r = 0; r < 8; r++) {
        const double d = std::fabs(static_cast<double>(got8[r * 97 + 3] - ref[r]));
        if (d > 0.0) bad8++;
        if (d > max8) max8 = d;
    }
    for (int r = 0; r < 32; r++) {
        const double d = std::fabs(static_cast<double>(got32[r * 97 + 3] - ref[r]));
        if (d > 0.0) bad32++;
        if (d > max32) max32 = d;
    }
    std::printf("q4k probe: x8 %d/8 differ max|d|=%.6g; x32 %d/32 differ max|d|=%.6g\n",
                bad8, max8, bad32, max32);
    for (int r = 0; r < 8; r++)
        std::printf("  r%d ref=%.9g x8=%.9g x32=%.9g\n", r, ref[r],
                    got8[r * 97 + 3], got32[r * 97 + 3]);
    return (bad8 || bad32) ? 1 : 0;
}

