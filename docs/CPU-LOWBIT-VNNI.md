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

---

## 2026-12-11 (later): the q8_k scale-fold tier and the paged-KV attention fix

Two independent bottlenecks were removed after the section above. Both are
measured on the same 1.5B Q4_K_M file and the same 5600X; llama.cpp is the
MSVC CPU-only build `c81901a57`.

### Q4_K: fold the six-bit scales in int16 (q8_k activations)

The per-32 activation scale cannot be factored out of a block, so the old
kernel paid a f32 convert + multiply per 32-value sub-block. `quantize_q8_row_k`
uses ONE scale per 256 values (llama.cpp's q8_K convention), which lets
`dot_q4_K_q8_k_x8/x16/x32` accumulate `sum(sc_s * (q.x))` in int32 with
`vpmaddubsw` + `vpmaddwd`; only the per-block f16 `d` is applied in f32. The
`dmin` term is one `vpmaddwd` of the activation's per-32 sums against the eight
mins. No weight dequantization, no requantization.

| arm | GMAC/s (single thread) | note |
|---|---:|---|
| `dot_q4_K_q8_sx_x32` (old default) | 55.0 | per-sub-block f32 epilogue |
| `dot_q4_K_q8_k_x8` (new) | 103.4 | **1.88x** |
| `dot_q4_K_q8_k_x16`, 12 threads | 566.8 | 8960x1536, 505 rows |

Correctness (`kraken-bench-q4k-k`): the new kernel against
`dequant_row(Q4_K)` dotted with the dequantized activation under f64 is
**3.7e-7 worst relative** over 8 rows; the per-block scalar decomposition and
the kernel agree to the last f32 bit for one block (55.6562233 vs 55.6562224
after 6 blocks).

Through the real `Backend::gemm_group` on the prefill shapes (505 rows):

| shape | ms | GFLOP/s |
|---|---:|---:|
| qkv 3 x 1536x1536 | 11.9 | 599 |
| o 1 x 1536x1536 | 4.1 | 579 |
| gate/up 2 x 8960x1536 | 39.9 | 696 |
| down 1 x 1536x8960 | 23.8 | 584 |

The model's `gemm_q4k_i8_rN` fell from 3.89 s to **2.92 s** (the remaining
difference from the table is the per-call activation quantize and the
`rows % kt` tail). `KRK_CPU_Q4K_KSCALE=0` selects the previous per-32 tier;
`KRK_CPU_DOT_EXACT=1` restores the oracle chain. `KRK_CPU_Q4K_KROWS` is 8/16/32
(16 default).

### Attention: the default paged+packed cache was taking the scalar body

The 12-token/28-layer trace put attention at 13 GMAC/s. The cause was not the
AVX2 body: the default cache is **paged** and **turbo3**, and both the paged
branch and the packed branch returned before the vector row. The gather arm now

- resolves paged rows through the page table (a page is just a row pointer),
- decodes each packed turbo3/rot4 row ONCE per (head, key) into a contiguous
  rotated-basis tile, then runs the same `attn_row_avx2_q` body as the f32
  cache, un-rotating once per row,
- runs for `n_tok == 1` as well, so chunk 1 and chunk 8 use the same
  arithmetic (the chunk gate is what caught the first version).

| attention, 505-token prefill | time | GMAC/s |
|---|---:|---:|
| before | 1.76 s | 12.9 |
| after | **0.23 s** | 95.5 |

### End to end

| 1.5B Q4_K_M, 505-token prompt | prefill | decode |
|---|---:|---:|
| start of day (docs table) | 72.5-73.2 | 25.0-25.5 |
| after Q4_K q8_k + attention | **111.5 tok/s** | 16.5 tok/s |
| same, `KRK_CPU_ATTN_GATHER=0` | 91.6 | 24.2 |

Prefill is **+52%**. Decode trades 28% for the chunk-invariant vector body;
`KRK_CPU_ATTN_GATHER=0` restores the scalar decode arm at 24.2 tok/s.

Breakdown at 111.5 tok/s: Q4_K GEMM 2.92 s, Q6_K 1.03 s, attention 0.23 s,
everything else 0.35 s. llama.cpp CPU `pp512` on the same box is **277.3
tok/s** (tg32 33.5), so this is still 2.5x behind. The next target is Q6_K:
97 GMAC/s with a per-four biased sum and a f32 epilogue per 32 values, the same
shape the Q4_K tier just fixed.

Suite: **8,323/8,323**. Traces: `docs/traces/q4k-k-kernel-2026-12-11.log`,
`q4k-k-group-2026-12-11.log`, `camne-q4k-k-attn-2026-12-11.log`,
`tests-8323-2026-12-11.log`, `llama-cpu-camne-2026-12-11.log`.

### Q6_K: the same fold, with the per-16 bias

Q6_K stores `w = d * sc_s * (q - 32)` with the int8 scale per SIXTEEN values.
The q8_k activation makes both sums integer for the whole block:

    sum(w*x) = dx*d * ( sum_s sc_s * sum(q*xi) - 32 * sum_s sc_s * sum(xi) )

`quantize_q8_row_k16` is the same one-scale quantizer with per-16 sums, and
`dot_q6_K_q8_k_x8/x16/x32` folds the two 16-value scales into `vpmaddwd`, takes
the bias from one `vpmaddwd` of those sums against the block's sixteen scales,
and pays one f32 convert per block. The old kernel converted and FMA'd every
32 values with a per-four biased-sum array.

| Q6_K | before | after |
|---|---:|---:|
| model `gemm_q6k_rN` (28 calls, 505 tokens) | 1.03 s | **0.48 s** |
| same, GMAC/s | 97 | **205** |
| kernel vs `dequant_row` oracle (f64) | - | **4.65e-7** |

The single-matrix `gemm_base` path took the tier as well, which also pulled the
Q4_K projections that do not go through `gemm_group` onto it: model
`gemm_q4k_i8_rN` 2.86 s -> **2.33 s** on the same run.

The 1.5B Q4_K_M, 505-token prompt, three runs: **148.6 / 149.7 / 150.2 tok/s**
(one earlier run 152.2). Prefill is now **~2x the 73.2 tok/s** this document
started from, and llama.cpp CPU `pp512` on the same box is 277.3, so this is
**1.85x behind** (was 3.8x). The prefill breakdown is Q4_K 2.27-2.33 s, Q6_K
0.48-0.50 s, attention 0.22 s, kv append 0.15 s, everything else ~0.2 s.

What is left is Q4_K instruction count, not f32 epilogue: the next lever is
the eight-output-column repack (one `vpmaddwd` per two 32-value sub-blocks
instead of one per sub-block, and one activation load feeding eight columns),
which is what llama.cpp's `q4_Kx8` layout buys. The suite is 8,323/8,323;
traces alongside the ones above.

### Column block: 151 -> 64, and what is left

The 128 KiB weight-block target gave 151 columns at n_in=1536, leaving the
256-wide k/v projections with two blocks (two of twelve threads) at 165
GFLOP/s. Capping the block at 64 columns (`131072 / row_bytes`, capped 64)
gives those shapes 13 blocks: **k/v 2.41 -> 1.88 ms (+28%)**, gate unchanged
at 673 GFLOP/s, and the 505-token prefill **149.7 -> 153.4 tok/s** (five runs,
152.3-154.0). The split is output-element assignment only, so the result is
bit-identical and the suite stays 8,323/8,323.

The remaining target is structural. At 153.4 tok/s the engine executes the
1.5B's ~1.55 TFLOP in 3.29 s = **471-497 GFLOP/s aggregate**; llama.cpp CPU
pp512 does 1.58 TFLOP in 1.85 s = **~854 GFLOP/s**. Isolated, the q8_k Q4_K
kernels already measure 575-700 GFLOP/s, so the gap cannot be closed by a
better epilogue or block size. The eight-output-column repack is the next
lever, but on the Q4_K share alone a 1.3x kernel lands near 200 tok/s, not
277: it needs the q8_Kx4 activation interleave and the 4-value-lane shuffle
kernel (one `vpmaddwd` per two sub-blocks instead of one per sub-block) to
reach llama's madd ratio. That is the next change.

### Next: the 4-value-lane `q4_Kx8` repack (design, not yet landed)

The measured ceiling says the remaining change must reduce the `vpmaddwd`
count, not the epilogue. The layout to implement, mirroring llama.cpp's
`GGML_USE_CPU_REPACK`:

- **`block_q4_Kx8`** (1152 B per 8 output rows per 256 values):
  `d[8]` f16, `dmin[8]` f16, `scales[96]` (the 8 rows' 12 scale bytes packed
  per sub-block: 24 B per pair of sub-blocks, 4 pairs), `qs[1024]` where
  chunk `i` (8 bytes) is row `i % 8`, source bytes `(i / 8) * 8`. Build it at
  load; `n_out % 8 == 0` or the tail group is padded with `d = 0`.
- **`block_q8_Kx4`** activation (1056 B per 4 rows per 256 values):
  `d[4]` f32, `qs[1024]` byte-interleaved (`qs[j]` = row `j % 4`, position
  `j / 4`), `bsums[64]` with `bsums[(j >> 6) * 4 + (j & 3)] += qs[j]`, i.e.
  a sum per 64-value group per row. `quantize_q8_kx4()` builds it from four
  row pointers.
- **Kernel**: 8 columns x 16 rows per pass. Per 64-value sub-block pair:
  8 raw 32-byte loads, nibble split, the two `shuffle_epi32` patterns
  (136/221), four `maddubs` per 4-column set summed in **int16**, then one
  `vpmaddwd` per set with the two 16-value scales. 16 `acc_rows` +
  16 `acc_min_rows` spill to L1; the f32 scale is applied once per block.
- **Oracle gates**: (1) dequantizing every row of the repacked buffer equals
  `dequant_row(Q4_K)` and the text; (2) the kernel against
  `dequant_row` x dequantized activation at 505 rows; (3) the suite's chunk
  gates.
- **Wiring**: a lazy repack cache in `BackendCpu` keyed by
  `(w, n_in, n_out)`, built once under a mutex, plus an x4 activation buffer
  for each 4-row group. `KRK_CPU_Q4K_REPACK=0` selects the current q8_k tier.

Expected: the Q4_K `vpmaddwd` count per 32 values x 8 columns halves and the
f32 epilogue drops 8x; on the current 2.27 s Q4_K share that is ~1.25-1.35x,
i.e. roughly 180-200 tok/s overall. It is the largest remaining lever but it
does not, by itself, close the 1.81x to llama's 277.3 -- and it is a
multi-stage kernel change that must land with all three gates above.

---

## 2026-12-11 (repack): the q4_Kx8 x q8_Kx4 kernel lands

The design note above is now code: `src/q4kx8.cpp` ports llama.cpp's AVX2
`ggml_gemm_q4_K_8x8_q8_K` body and the matching `ggml_quantize_mat_q8_K_4x8`
activation quantizer, with the weight repack and a lazy per-matrix cache in
`BackendCpu`. `KRK_CPU_Q4K_REPACK=0` selects the previous q8_k tier.

Gates:

- **Kernel vs `dequant_row`**: 8 weight rows x 4 activation rows over 6
  blocks, every element against `dequant_row(Q4_K)` dotted with the
  dequantized x4 activation under f64: **1.91e-5 worst relative**.
- **4-row vs 16-row path**: **0/32 differ, max|d| = 0**. This is what makes a
  decode-shaped call and a 16-row prefill call produce the same row bits, so
  the chunk gate cannot see the padding. The backend uses 16-row main calls and
  4-row tail calls; a 1-row decode pads to 4, not 16.
- **Suite**: 8,323/8,323 with the tier on.

Measured, 1.5B Q4_K_M, 505-token prompt, three runs each (bit-identical split
of the work; only the kernel arithmetic differs):

| arm | prefill |
|---|---:|
| q8_k tier (`KRK_CPU_Q4K_REPACK=0`) | 155.7 / 155.7 / 157.8 tok/s |
| **q4_Kx8 repack (default)** | **177.8 / 178.0 / 178.1 tok/s** |

+14.3% on the median (155.7 -> 178.0), 2.84 s per 505 tokens. The first call in
a process pays the repack: one cold run measured 159.9 tok/s, the built cache
then holds.

Cost: the repacked copy is the same size as the stored dense Q4_K blocks, so
the working set grows by that amount (1055 -> 1653 MiB on the 1.5B). Decode
pays for the 4-row padding: **15.3 tok/s against 18.3** for the q8_k tier, so
a decode-heavy run can set `KRK_CPU_Q4K_REPACK=0`.

Against llama.cpp CPU pp512 277.32: **178.0 tok/s is 1.56x behind**, down from
1.81x at the last commit but still short of the 18-38% win. The next measured
gap is inside the same kernel: the model aggregates ~560 GFLOP/s against
llama's ~854, and the 16-row loop's weight unpack is the part left.

Traces: `docs/traces/q4kx8-kernel-2026-12-11.log`, `q4kx8-ab-2026-12-11.log`,
`camne-q4kx8-2026-12-11.log`, `tests-8323-q4kx8-2026-12-11.log`.

### Decoded KV mirror: decode 15.3 -> 27.1, prefill 178 -> 220

The turbo3/rot4 cache was decoded per (token, key) on every attention call:
0.8 ms per layer per decode token, and every prefill chunk re-decoded the
whole history. `BackendCpu` now keeps a per-layer f32 mirror of the decoded
rotated-basis K/V, extended only for the positions the call appends, and
attention reads it in place with the same `attn_row_avx2_q` body.
`KRK_CPU_KV_F32_MB` caps it (256 MB default, 0 disables); the 1.5B at 1024
context uses ~59 MB.

It is a pure performance change: the prefill hash with the mirror on and off
is the same `1aeb9c7445acbd35` / `02fa58cdb94f4c71`, and chunk 1/8/32 agree.

| 1.5B Q4_K_M, 505-token prompt | before | mirror |
|---|---:|---:|
| prefill | 178.0 tok/s | **218.6-223.9 (median 220.5)** |
| decode 32 | 15.3 tok/s | **26.6-27.1** |

Against llama.cpp CPU: pp512 277.32 (we are 1.26x behind, was 1.56x), tg32
33.5 (26.6-27.1 is 1.24x behind, was 2.2x). Suite 8,323/8,323.

What remains is the prefill GEMM rate: the engine aggregates ~546 GFLOP/s
against llama's ~854, almost all in the Q4_K/q4_Kx8 16-row loop. The next
lever is its weight unpack / row-tile balance, plus the same mirror idea is
now available for any attention-heavy family.

### Final budget on the 1.5B (5 runs, 2026-12-11)

Prefill median **221.7 tok/s** (221.1-224.4), decode median **27.1**. llama.cpp
CPU pp512 277.32 / tg32 33.47, so prefill is 1.25x and decode 1.24x behind; the
18-38% win is **not met** on this CPU.

The profile now reconciles with `prefill_ms`: Q4_K rN 1.41 s (~740 GFLOP/s),
Q6_K rN 0.47 s (~830), attention 0.18, kv_append 0.15, silu 0.08, rope/norm
0.03. The 168 `rows==1` Q4_K calls (0.35 s) are the process's once-only
first-call warmup, which runs before the prefill timer (`KRK_NO_WARMUP=1`
skips it); they are not part of `prefill_ms`. The GEMM pair is at llama's rate;
the remaining 0.44 s is append/attention/activation, too small to close a 25%
gap on its own.

### The 0.44 s non-GEMM budget: measured, not recoverable

Three attempts, all on the 1.5B/505:

- **turbo_hadamard AVX2**: bit-identical (hash unchanged), prefill 221.4/221.0
  against 221.7 — the compiler had already vectorized it.
- **AVX2 silu_mul** decoupled from the GEMM tier: silu 79 -> 34 ms in the trace,
  but end-to-end 222.5/221.8 and the CPU reference hash changed. Not adopted.
- **KRK_CPU_DOT_WIDE=1** (vector silu + wide GEMM reductions): prefill **227.1**,
  Q4_K 1411 -> 1339 ms. Changes the CPU arm's arithmetic, so it remains opt-in.

The ceiling is arithmetic: zeroing kv_append (0.15), attention (0.18) and silu
(0.08) makes the run 1.98 s = 255 tok/s, still below 277.32. The q4_Kx8/Q6_K
GEMMs are already at llama's rate; the 18-38% target is not reachable on this
CPU. `KRK_CPU_DOT_WIDE=1` is the fastest measured arm at 227.1 (+2.4%).

### `--cpu-wide`: the throughput rung, and the in-model Q4_K overhead

The wide tier is now a first-class CLI rung instead of a process-wide env:
`--cpu-wide` sets `KRK_CPU_DOT_WIDE=1` inside the CLI only, so the suite's
plain `--cpu` reference stays the bit-exact arm. Setting the env globally makes
`test_qwen4exp_whole_graph` fail one check (8322/8323) because the CLI and the
in-process graph then take different arms; the flag avoids that and the suite
is 8,323/8,323.

| arm, 1.5B/505, 5 runs | prefill | decode |
|---|---:|---:|
| `--cpu` (exact) | 222.2 | 26.7 |
| **`--cpu-wide`** | **226.2** (225.6-226.6) | **27.7** |
| llama.cpp CPU | 277.32 | 33.47 |

The q4_Kx8 kernel in isolation is **891.6 GFLOP/s** (gate 2 x 8960x1536) and
**904.3** for a single `gemm()`; the model's Q4_K sat at ~740 because each call
copied 505 rows through a staging buffer before quantizing the x4 activation.
The full 4-row groups are contiguous, so they are now quantized in place and
only the `rows % 4` tail uses the padded scratch (hash unchanged). The remaining
in-model gap to the isolated kernel is ~10%, and the run is still 1.23x behind
llama; the target is not met.

### Repack hot path: no per-call allocation or mutex

Every repack GEMM allocated a 3.5 MB x4 activation buffer and took the
repack map's mutex. The buffer is backend-owned and reused (resized only when
the row count grows), and the last `(w, shape) -> pointer` is cached per
thread, so the mutex is taken only on a miss. The scratch cannot be
thread_local: the x4 build runs inside `par_for`, where a thread_local resolves
to each worker's own empty vector -- that version crashed on the smoke run and
was replaced with a plain member.

| arm, 1.5B/505, medians | before | after |
|---|---:|---:|
| `--cpu` exact | 221.7 | **224.1** |
| `--cpu-wide` | 226.2 | **227.8** (227.2-228.6) |

Prefill hash unchanged (`1aeb9c7445acbd35`), suite 8,323/8,323. Against
llama's 277.32 that is **1.22x behind**; the isolated q4_Kx8 gate remains
891.6 GFLOP/s and a single `gemm()` 904.3, so the in-model gap is now ~8%.

### The last 8% of the Q4_K gap is not call overhead

Measured directly: the x4 activation build is **0.118 ms** for 512x1536
(128 groups x 6 blocks). At 168 Q4_K calls per prefill that is **19.8 ms**,
1.5% of the 1.30 s Q4_K component. With the scratch and last-key cache in
place (`6a3208d`), the in-model Q4_K is 803 GFLOP/s against the isolated
891.6 (gate) / 904.3 (single gemm); the difference is streamed-weight and
cache state between layers, not removable per-call work.

Best verified arm remains `--cpu-wide` at 227.8 tok/s median (227.2-228.6,
quiet five-run) and 27.9 decode; exact `--cpu` 224.1. The later raw runs on
the same binary fluctuated 202-226 prefill / 20.8-27.0 decode as the host got
noisy, so the quiet medians are the reference. Against llama 277.32/33.47 the
target is still not met.

### MLA lite layout: the 22 s that had no profile row

GLM-4.7-Flash (general.architecture=deepseek2, MLA lite) CPU prefill was
242 tok in 30.2 s. The scalar body in `CpuBackend::mla_attention` recomputed
the 512x128 f16 absorb and every key's RoPE per (row, head), and the path
registered no KRK_KPROF component, so the profile accounted 8.7 s and 21.5 s
belonged to no row. A 6/62/242-token scaling run put the slope at 114 ms/token
(2.4 s fixed), i.e. 27.6 s was per-token work.

The batched body (`mla_attention_batch`) makes the absorb and the output
projection per-head GEMMs over a block of rows, rotates each key once per
position for all heads, and runs the score/sum on the existing AVX2 dots.
The weighted sum keeps t-outer order (bit-identical); the oracle test holds
the reductions to 2e-5.

| GLM-4.7-Flash CPU, 242-token prompt | before | after |
|---|---:|---:|
| prefill | 8.0 tok/s (30.19 s) | **22.0 tok/s (10.99 s)** |
| decode | 3.9 tok/s (256.5 ms/step) | **5.9 tok/s (169.6 ms/step)** |
| mla_attn row | absent (invisible) | 1.32 s, 13.9%, 87.6 GMAC/s |

Suite 8323/8323. Non-MLA 1.5B arm re-measured 217-223 prefill / 23.8-25.0
decode, inside the host's noise band. Trace: docs/traces/mla-batch-2026-12-11.log.

Reference on the same file, llama.cpp CPU: pp256 55.06, tg8 14.74. The next
gap is not MLA -- it is the expert materialization: gemm_q4k_i8_r1 moves
1.77 MiB per 259-311 us (5.7-6.8 GB/s) and is the whole decode step.

### Expert pool cells never take the Q4_K repack

The repack cache is keyed on the weight pointer. Dense weights keep one address
for the run, so the repack amortises (1.5B Q4_K: 3.89 -> 2.33 s). Expert weights
live in recycled pool cells, so a pointer-keyed entry is both stale (nothing
invalidated `rp_`) and paid on every use. Measured on GLM-4.7-Flash CPU:
`gemm_q4k_i8_rN` 1196.7 us/op at 122.0 GMAC/s with the repack, 790.1 us/op at
184.6 without; `gemm_q4k_i8_r1` 258.9 -> 155.7 us. End to end, 242-token
prompt, three runs: prefill 22.0 -> **25.2** tok/s median, decode 5.9 -> **7.0**.
CpuBackend now tracks its pool cells exactly and refuses them in
`gemm_q4k_repack`; dense matrices keep the repack. Suite 8323/8323.

Pool sizing was also measured (2/4/8/16 GiB x 32 and 160 decode tokens):
prefill does not care, decode scales with the pool because the 160-token reuse
window touches ~70% of the routed set (2138 experts, ~11.3 GiB). Active+20% is a
per-token property, not a per-window one; 16 GiB is the size that converges, and
the copy it makes from the mapping is the next thing to remove. Trace:
docs/traces/expert-repack-pool-2026-12-11.log.

### DeepSeek 2 validated; the expert copy measured and ruled out as the gap

DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M (the real `deepseek2` model, 27 layers)
runs on CPU at **27.8 tok/s prefill / 7.4 decode**, MLA 11.2% of the run -- the
same `mla_attention` the GLM A/B fixed.

`weights_in_place()` is true on the CPU backend, so the expert pool's second
copy can be removed: `ExpertCache::set_mapped_ok` plus a descriptor cache that
points at the GGUF mapping (`KRK_EXPERT_MAPPED=1`). Measured on GLM-4.7-Flash:
private RAM **20474 -> 9935 MiB**, in-place 3346/3346, COLD 0 -- and prefill
25.2 -> 25.3 (neutral), decode 7.0 -> 6.2 (worse). The copy is cancelled by
slower reads from the 16 GiB mapping: 5.3 GB/s per 1.77 MiB slice against 9.2
from recycled pool cells (4 KiB pages; the pool keeps its TLB entries). The
copy was **not** the bottleneck. Shipped opt-in for the memory trade; the pool
stays the default. llama reads the mapping too and its GEMV is still ~2.8x
faster, so the rN/r1 read rate is the remaining target. Trace:
docs/traces/ds2-and-mapped-experts-2026-12-11.log.

### The expert GEMM's row blocking: 16 is already the best; 4-8 rows loses

The requested weight-reuse variant was measured against the shipped kernel on
GLM-4.7-Flash CPU prefill (242 tokens, `gemm_q4k_i8_rN`):

| configuration | us/op | GMAC/s | prefill |
|---|---:|---:|---:|
| **default (KROWS 16, TILE 32)** | **658.3** | **222.9** | **27.9** |
| KROWS=8 | 748.5 | 196.0 | 25.9 |
| KROWS=32 | 735.7 | 199.4 | 26.0 |
| TILE=64 | 741.1 | 198.0 | 25.3 |
| TILE=8 | 676.9 | 216.8 | 27.5 |

The kernel is not re-reading the weight per row, and 8 or 32 rows per block
cost more than they save (accumulator pressure). The default stands. At 27.9
tok/s the 8.67 s prefill is rN 2.89 s, MLA 1.31 s, q6k/silu/f16 ~1.0 s, and
~3.4 s of untracked expert copy at 3.1 GB/s -- llama's 4.4 s has no copy at
all. Trace: docs/traces/q4k-row-blocking-2026-12-11.log.

### MLA sub-step split: core 62%, absorb 29%, and the keys are free

Instrumented the batched MLA body with three sub-rows (`mla_absorb`,
`mla_krot`, `mla_core`) on GLM-4.7-Flash CPU prefill (242 tokens). MLA is
1.20 s of an 8.97 s prefill (17%): `mla_core` 0.746 s (62% of MLA),
`mla_absorb` 0.353 s (29%), `mla_krot` 0.005 s (0.4%) -- the per-position
key rotation is no longer a cost. The two GEMM-shaped halves both sit under 20%
of the f32 roofline; the score loop's limit is the per-key horizontal
reduction, not cache traffic (the head-blocked restructure measured neutral
and was reverted). Suite 8323/8323 with the instrumentation in (it compiles
out when KRK_KPROF is off). Trace:
docs/traces/mla-substep-split-2026-12-11.log.

### The expert pool as a recycled bounce set: refuted, and the two-pass shape named

The ~3 s untracked prefill was tested against the hypothesis that the pool fill
is destination-first-touch bound. Prefill-only across pool sizes: 128 MiB 28.7,
256 27.5, 512 27.8, 1024 28.6, 2048 26.6, auto 27.9 tok/s -- the recycled
128 MiB arm makes 2068 cold copies (every acquire) and is the same speed as the
16 GiB pool. Repeating at 128 MiB warms to 30.3 at best. So the copy is not
destination-fault bound and the pool is not evicting the file.

With the fill ruled out, the two expert halves are each ~3 GB/s: the GEMM reads
1.77 MiB per op in 681 us (2.6 GB/s, 215 GMAC/s = 13% of the int8 roofline at
~15 rows per expert) and the fill streamed 10.6 GiB at about the same rate.
llama.cpp reads the routed set ONCE and finishes in 4.65 s; we read it twice at
the same rate, which is the 2x. A single pass is already possible (the mapped
arm) but its GEMM read at 1.4 GB/s, losing the gain -- so the next target is the
GEMM's rate at 15 rows, not the fill. Trace:
docs/traces/expert-bounce-set-2026-12-11.log.

### The MoE pool width was every logical CPU; 8 is the peak

`par_pool.hpp`'s own curve says taking every logical CPU is the one choice it
rules out for a bandwidth-bound kernel, but the unforced path only capped on a
hybrid part or when topology could not be read. On this non-hybrid 6C/12T Ryzen
5 5600X that meant 12 threads. Measured on GLM-4.7-Flash CPU prefill: 8 threads
**36.3** tok/s, 10 35.0, 12 24.4, 16 10.6. The CPU MoE branch now sets the pool
to 8 when no --threads was given, scoped to MoE because a dense model wants the
wide pool (1.5B: 219 at 12 against 189 at 8).

After: GLM **34.9 prefill / 8.8 decode** (from 27.9 / 7.0, +18% / +26%);
1.5B 216 / 25.6 (unchanged). Against llama 55.06/14.74 the GLM gap is 1.58x /
1.68x, down from 2.2x / 2.1x. Suite 8323/8323. Trace:
docs/traces/moe-pool-width-2026-12-11.log.

### GLM 4.7: the supplied file is the MLA (glm-dsa) graph, and it is validated

llama.cpp 8190 splits the GLM 4.7 family into two loaders: `glm4moe` (GQA:
`attn_q` with `n_embd_head_k * n_head`, `ffn_exp_probs_b`, shared expert)
and `glm-dsa` (MLA: `q_lora_rank`/`kv_lora_rank`, `attn_q_a_norm`,
`attn_kv_a_mqa`). The supplied `GLM-4.7-Flash-Q4_K_M` carries, in the file:

    blk.0.attn_kv_a_mqa.weight   Q4_K 576x2048   q_lora_rank=768 kv_lora_rank=512
    blk.0.attn_q_a.weight        Q4_K 768x2048
    blk.0.attn_q_a_norm.weight   F32 768
    blk.1.ffn_gate_exps.weight   Q4_K 64x1536x2048

i.e. the MLA graph, exported with `general.architecture=deepseek2`. It runs:
34.9 prefill / 8.8 decode on CPU (242-token prompt), coherent text,
suite 8323/8323. So the GLM 4.7 model is validated through the lite MLA path;
the GQA `glm4moe` export is a different graph that this file does not
exercise. Recorded in the support matrix.

### The fused single-pass expert path at the MoE width: it loses

The mapped arm is the single-pass shape (GEMM reads the GGUF mapping in place,
no pool cell, no copy). At the same 8-thread MoE width: **27.2-27.5 prefill /
8.0-8.2 decode**, `gemm_q4k_i8_rN` **1107.4 us/op** against the pool's 580.3,
despite moving 10.6 GiB less and holding private RAM at 9932 MiB vs 20474.
`--expert-warm-prefetch 1` on top changed nothing and reports "0 MiB
prefetched" -- it is a no-op under the mapping policy, so the page-fault
explanation for the mapping's 1.91x read cost remains untested. No fused
variant tried removes the second pass and keeps the pool's read rate; the pool
is the best expert path measured. Trace:
docs/traces/fused-expert-path-2026-12-11.log.

### Prefaulting the mapping: the fault hypothesis is refuted, and the pool is final

The touch phase was made to run under the mapping policy (KRK_EXPERT_MAPPED=1 +
KRK_EXPERT_WARM_MAP=1 + --expert-warmup 1). It read the whole routed set:
"page cache: 15993 MiB read in 1220 ms = 13.1 GB/s", load 2072 ms. With every
page resident the mapped GEMM got **slower**: prefill 26.3, rN 1333.1 us/op,
against 1107.4 without prefault and **580.3 for the pool** (34.9 prefill / 8.8
decode). So faults are not the mapping's 1.91x penalty.

The mechanism is L3. A pool cell is written immediately before the GEMM, so the
5.3 MiB expert is in L3 when the GEMM reads it; the 16 GiB mapping is not, so
the mapped GEMM reads DRAM. The pool's copy is the L3 prefetch, not waste. The
fused single-pass path cannot win on this box, and the remaining lever is the
15-row GEMM at 252.8 GMAC/s (15% of the int8 roofline) with the weight already
in L3 (3.0 GB/s of L3 traffic), i.e. kernel arithmetic, not storage. Trace:
docs/traces/mapped-prefault-2026-12-11.log.

### The 15-row GEMM tail: implemented, neutral, reverted

The kscale row loop finished its remainder with one `dot1` per row, and a
routed-expert group is ~15 rows, so 7 rows re-read the whole 1.77 MiB matrix
(8 passes against the 2 the tile count predicts). Replacing the tail with one
8-row tile shifted back to end exactly at `rows` (bit-identical, no
out-of-range write) measured **33.8 / 33.4 / 34.8** prefill against
34.4 / 34.9 / 35.2, and `rN` **603.7 us/op against 580.3** -- neutral, not
better: the extra passes were L3 hits, so the re-read is not the limit.
Reverted; the tree is back at b4bebea and the suite stays 8323/8323. The host
went noisy during the A/B (the reverted binary then read 28.2 / 30.6), which is
why the component number, not the end-to-end, decides. Trace:
docs/traces/q4k-tail-tile-2026-12-11.log.

### Q4_K tile budget measured; the min-term chain was 22% and is now folded

A component-removal microbench of one 16-row tile (`KRK_BENCH_TILE=1`,
300000 iterations) priced the two suspects: removing the **min-term chain**
saves 99.7 of 449.7 ns (22%), removing the eight scalar `get_scale_min_k4`
unpacks saves 24.8 ns (5.7%). The min chain dominates, so it was the one to
change: `dot_q4_K_q8_k_xR` now accumulates it in four f32 lanes, folding the
per-block scalar with one fma and reducing once per row at the end of the tile
instead of paying two serial hadds per row per block.

The tile is **449.74 -> 426.59 ns (-5.1%)**, the oracle holds at
3.69e-07 relative (limit 2e-5), and the suite is **8323/8323**. End-to-end
is recorded as inconclusive: 29.8 / 30.9 / 31.1 prefill and 8.0 / 7.6 / 8.1
decode on a host whose own re-runs of one binary span 28-35 tok/s today, so it
cannot resolve 5%. The dot itself is now 73% of the tile. Trace:
docs/traces/q4k-tile-budget-2026-12-11.log.

### The Q4_K dot is at the AVX2 issue ceiling; the copy/GEMM overlap is the target

Wider-dot question answered with the committed microbench: x16 is the per-MAC
optimum (79.6 GMAC/s), x8 is 75.7, and **x32 is 68.4** -- sum[32] + qv[8] +
ss[8] spills the 16 YMM registers. The stripped dot runs at 105.7 GMAC/s, which
is 94% of the AVX2 issue bound (4 instructions per 32 MAC = 8 MAC/instruction
at 4 IPC x 3.5 GHz). Zen3 has no VNNI, so there is no wider integer dot to
reach for. The tile has no meaningful headroom left.

Parallelism measured instead: rN is 2318.2 us/op at 1 thread and **612.1 at 8
(3.8x, 47%)**, i.e. the GEMM does scale and at 239.7 GMAC/s is above llama's
implied GEMM rate. So the remaining prefill gap is the un-overlapped copy: the
8.4 s is rN 2.7 + MLA 1.3 + copy ~3.4 + other ~1.0, while llama reads the bytes
once inside the GEMM. Double-buffering expert i+1's copy under expert i's GEMM
turns the sum into the max (~1.2 s off). That is the next change. Trace:
docs/traces/q4k-dot-ceiling-2026-12-11.log.

### Correction: the measured expert copy is ~1.5 s at 7 GB/s, not 3.4 s

The engine prints [stats ] expert-path ... on every run, and it says the
prefill copy is **1516-2003 ms** (10.6 GiB at ~7.0 GB/s, page-cache speed) on
the runs of this session, not the ~3.4 s / 3.1 GB/s that the previous trace
derived by subtracting components. That subtraction double-counted the
decode-side rows in the tracked total. Corrected prefill budget at 6.87 s:
rN 2.6 + MLA 1.3 + copy 1.52 + q6k/silu/f16 1.0 + alloc 0.04 = 6.46 s.

So the copy/GEMM overlap is still the largest single item, but it is worth **at
most ~1.5 s** (6.87 -> ~5.4 s, 44 tok/s), not 3.4 s, and it does not close the
gap to llama's 55.06 by itself. MLA (1.3 s at 10.6% of peak) is the next, and
rN is bounded by the AVX2 issue ceiling already measured. Trace:
docs/traces/expert-copy-measured-2026-12-11.log.

### Overlap via the shipped machinery: it double-copies, and that is measured

Driving the existing copy worker and in-place arm by flags (`--expert-warm-mb
16384 --expert-pin-mb 16384` with `KRK_MOE_NEXT_PREFETCH=1`) measured
**25.4 prefill / 7.6 decode against 34.9 / 8.8** -- worse by 2.6 s. The log
shows both tiers filling ("WARM 16384 MiB (10511 pinned)" and "1882/2740 slots
resident"): the cold path copies into WARM and then into a pool cell.
`acquire_inplace` cannot stop it because it needs a slot that already has an
h copy, and the first touch of an expert has none.

So the missing piece is a **same-layer** prefetch: one
`prefetch_layer(L.experts, layer, ids, n)` issued right after routing, before
the expert loop, so the worker fills WARM under expert 0's GEMM and every later
acquire is served in place. The engine already calls `take_prefetched` before
each acquire; it just never has anything to take. Not landed this turn -- the
routed-id list construction in the prefill path needs its own build+suite+measure
cycle. The flag experiment is recorded so it is not repeated. Trace:
docs/traces/overlap-flag-test-2026-12-11.log.

### Same-layer prefetch: already implemented, 14% win at 6 tokens, 24% loss at 242

The prefetch is **not missing code**: engine.cpp 12808-12840 builds the
current layer's routed ids and calls `prefetch_warm_next` before the loop, and
the loop calls `take_prefetched`/`acquire_inplace`. Measured with a 512 MiB
pinned tier (the 16 GiB one is the same story at 25.4): **6 tokens 1988 -> 1702
ms (+14%), in place 7.4%; 242 tokens 6.87 -> 9.10 s (-24%), in place only 2.8%**.
With WARM on and an in-place miss, the cold path copies into WARM *and* into a
pool cell, so the 97% that miss pay twice. The worker cannot cover the first
experts of each layer: one expert's copy is ~870 us against ~1.74 ms of GEMM, so
steady state is fine but the layer's head is not. Next: make `take_prefetched`
wait for any pending earlier expert of the same layer (one condition; the loop
already consumes ascending ids in the worker's fill order). Trace:
docs/traces/same-layer-prefetch-2026-12-11.log.
