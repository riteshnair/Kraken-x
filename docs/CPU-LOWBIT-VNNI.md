# CPU low-bit VNNI and activation-pass experiments

## Implemented

- Q2_K/Q3_K have runtime-dispatched 128-bit VNNI integer dot cores. The AVX-VNNI
  rung serves CPUs such as Meteor Lake; an AVX512VL+AVX512VNNI rung executes the
  same algorithm on AVX-512 hosts. Scalar/SSSE3 remains available.
- Q2_K scalar decode unpacks each 16-value plane directly into a register and
  dots it immediately, avoiding the 256-byte temporary value array. It uses
  AVX2/FMA automatically and the VNNI rung where available. Its x8 VNNI kernel
  measured no benefit and is opt-in with `KRK_CPU_Q23_VNNI=1`; `=0` disables
  Q2_K/Q3_K VNNI. `KRK_CPU_Q23_DIRECT=0` retains the previous scalar decode.
- TQ2_0 x8 computes `q*x - sum(x)` directly from packed codes. It never
  materializes the old positive/negative arrays, handles code 3 as +2, and does
  not negate x (so -128 is exact). Dispatch is outside the row/chunk loops.
- TQ1_0/PTQ1_0 use an immutable byte-to-trit lookup table instead of repeating
  base-3 decode arithmetic per value. TQ2_0 unpacks its bit planes with AVX2.
- Ternary and 2-bit code dots use VNNI where available and retain eight F32 FMA
  lanes across 32-value chunks. This removes a horizontal reduction per chunk.
  `KRK_CPU_TERNARY_LANES=0` restores scalar chunk reductions. Lane accumulation
  changes floating-point reduction order, not integer products.
- Adaptive/residual recovery uses `quantize_q8_row_risk()` to calculate risk in
  the Q8 pass and reuses Q8 activations plus Q4_K/Q6_K sidecars in the ordinary
  GEMM. Residual mode still makes its intentional second matrix pass.

No model, GGUF layout, weight tensor, or default scalar reference is modified.
VNNI dispatch is based on the actual encoding required; AVX-VNNI is not assumed
to imply AVX-512.

## Focused validation

- Q2_K/Q3_K f64 decoder differential: pass.
- Q2_K/Q3_K x8 versus decode bit equality: pass, including forced Q2_K VNNI.
- TQ1/TQ2 extreme signed-byte and all-code tests: pass with lane accumulation on
  and off.
- Activation recovery: 10/10, including bit-exact Q8/sx/sq4 sidecar reuse.
- RV32: 855/855.
- A portable `-mavx2 -mfma -mf16c` build with AVX-VNNI target-dispatch code passes
  the same focused tests. A completely non-AVX2 build retains a pre-existing
  `vec_dot_wide_row` build failure outside this experiment.

## Isolated kernel measurements

Host: Intel Xeon 2.60 GHz, AVX512VL+AVX512VNNI, no AVX-VNNI. Release build,
4096 inputs x 512 outputs, three alternating runs of 40 repetitions, median
GMAC/s. This host exercises the AVX-512VL encoding, so these are not claimed
Meteor Lake measurements.

**Correction:** an earlier table here is withdrawn. The benchmark allocated one
weight block per row although its kernels consumed sixteen blocks, causing an
out-of-bounds read and eventually heap corruption. ASan identified the fixture
error. It now allocates and initializes all sixteen blocks. Do not compare the
old numbers with these corrected runs.

| Kernel | Rows | Previous path | Optimized | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Q2_K direct decode | 1 | 3.551 | 4.345 | 1.22x |
| TQ2_0 raw-code x8 | 8 | 7.068 | 35.594 | 5.04x |

The TQ2 control is `KRK_CPU_TERNARY_LANES=0`; the optimized control is the
default raw-code path. Q2 uses `KRK_CPU_Q23_DIRECT=0` for its control. These
ratios are kernel-only and must not be read as model-wide speedups.

Portable `-mavx2 -mfma -mf16c` with target-dispatched AVX-VNNI, same controls:
Q2_K scalar median 3.442 -> 3.862 GMAC/s (1.12x), and TQ2_0 x8 median 6.465 ->
15.296 GMAC/s (2.37x). The hardware still executes VNNI; this validates the
portable build, not native Zen 3 throughput.

Direct-register Q3_K scalar and x8 variants were also implemented and measured
but rejected: both were slower, and x8 loses the benefit of sharing one unpack
across eight activation rows. Raw-code TQ2 scalar was slower too, so its
expanded-buffer scalar kernel remains. Existing Q3_K VNNI and TQ1/TQ2 SIMD
work is retained, but the withdrawn fixture means it needs a fresh corrected
benchmark before quoting a new ratio.

## Residual recovery cost

`kraken-act-recovery-bench` uses immutable random Q2_K weights, 4096 inputs and
256 outputs. Ten repetitions after warmup produced:

| Rows | Off | Residual | Adaptive | Both |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.231 ms | 0.585 ms | 0.225 ms | 0.716 ms |
| 8 | 0.888 ms | 1.915 ms | 0.882 ms | 1.837 ms |

No fallback fired in this fixture. These are synthetic GEMM timings, not model
accuracy, perplexity, hallucination, or end-to-end tokens/s results.

---

## 2026-12-11: the Q4_K batch tier and the llama.cpp CPU gap

Measured on the same 1.5B Q4_K_M file (`E:\camne-1.5b-Q4_K_M.gguf`,
`--cpu`, greedy, 12 threads unless noted), against llama.cpp `c81901a57`
built CPU-only with MSVC:

| arm | pp81 | pp501 | tg32 |
|---|---:|---:|---:|
| llama.cpp CPU | 259.2 | 281.5 | 33.5 |
| Kraken exact (`KRK_CPU_DOT_EXACT=1`) | 57.5-62.5 | 54.2 | 25.9-26.6 |
| Kraken default (batched) | 81.6-87.1 | 72.5 | 23.0-25.4 |

The gap is the prefill GEMM: `KRK_KPROF=1` at pp501 puts 2.5 s of 5.5 s in
`gemm_q4k_i8_rN` and 1.0 s in `gemm_q6k_rN`; attention is 1.66 s. llama.cpp's
repacked CPU kernels do ~3-4x the Q4_K MAC rate.

What landed:

- The x8/x32/x64 kernels now reproduce the exact **pairwise 64-value
  grouping** of `dot_q4_K_q8_sx_avx2_d` (sub-blocks 2j and 2j+1 in one f32
  fmadd pair, the min term scalar in sub-block order, the horizontal sum last)
  instead of folding the min term into the vector accumulator. The probe is
  **0/8 and 0/32 differing**, and the 32-token greedy text is **identical** to
  the exact arm.
- `dot_q4_K_q8_sx_x32` / `_x64` decode one 144-byte block for 32/64 rows
  (1 KiB / 2 KiB L1 accumulator scratch). `KRK_CPU_Q4K_TILE=8|32|64` selects
  the tile; 32 is the default.
- The tier is **default ON** because it is text-identical and faster:
  pp81 57.5-62.5 -> 81.6-87.1, pp501 54.2 -> 72.5. `KRK_CPU_DOT_EXACT=1`
  (or `KRK_CPU_Q4K_BATCH=0`) restores the per-row chain for the oracle.
- `tools/probe_q4k_x8.cpp` (`kraken-probe-q4kx8`) compares x8/x32 against
  `dot_q4_K_q8_sx` on real `quantize_q8_row_sx` sidecars at n=1536 and n=8960,
  with a strided output; it is the regression gate for the tier.
- A vectorized softmax exponent was tried and removed: it moved no time
  (attention stayed 1.66 s) and changed the bits, so the libm `exp` stays.

Still open: Q6_K has no x32/x64 tile; attention is still 13 GMAC/s against a
~0.83 s dot roofline; and pp501 72.5 is 3.9x behind llama.cpp's 281.5. The next
step is a repacked Q4_K/Q6_K layout that decodes once per **batch**, not once
per 32 rows, which is what llama.cpp's `GGML_USE_CPU_REPACK` does.
