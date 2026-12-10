# RDNA2 (gfx1031) tuning dossier

Everything below was measured on one machine, as-is, with the build in
`build-hip` (Release, `CMAKE_HIP_ARCHITECTURES=gfx1031`). This is the
**raw-development** state of the card, not the tuned RDNA4 numbers: the
9070 XT run was the development target, so every figure here is a starting
point for the second tuning pass, not a regression.

| | |
|---|---|
| card | AMD Radeon RX 6700 XT, gfx1031, 40 CU, 12.0 GiB, wave32 |
| runtime | HIP 7.16.26332, driver 71626332, BAR: runtime reports 256 MiB (measured WIDE) |
| host | Ryzen 5 5600X, 47.9 GiB RAM, Windows |
| kernels | no WMMA on gfx1031 -> packed-math GEMMs |
| measured H2D | pageable 14.7 GB/s blocking, pinned 19.8 GB/s, single 1.7 MiB copy 12.6 GB/s, 1 GiB 28.3 GB/s |

## Measurements

| model | ctx | expert pool | prefill | decode | notes |
|---|---|---:|---:|---:|---|
| Llama-3.2-1B Q8_0 | 4,096 | - | 539.2 tok/s | 219.0 tok/s (4.6 ms) | dense, f16 KV, 128 MiB |
| Llama-3.2-1B Q8_0 | 32,768 | - (KV tiered) | 118.4 tok/s | 3.3 tok/s (298.7 ms) | 6 HOT slots for 16 KV layers |
| Qwen3.5-35B-A3B Q4 | 4,096 | 4 GiB | 11.8 tok/s | 14.2 tok/s (70.3 ms) | untuned |
| Qwen3.5-35B-A3B Q4 | 4,096 | 1 GiB | 17.4 tok/s | 14.4 tok/s (69.6 ms) | pool size did not matter |
| Qwen3.5-35B-A3B Q4 | 4,096 | 1 GiB + 2 GiB WARM | 12.3 tok/s | 10.2 tok/s (97.9 ms) | 55.2% COLD, 402.6 MiB/token from file |
| Qwen3.5-35B-A3B Q4 | 32,768 | 4 GiB (607 tok) | 49.1 tok/s | 21.9 tok/s (45.7 ms) | untuned |
| Unsloth-Ornith-1.5-35B Q4 | 32,768 | 4 GiB (16,001 tok) | 103.5 tok/s | 15.1 tok/s (66.3 ms) | untuned |
| Unsloth-Ornith-1.5-35B Q4 | 32,768 | 4 GiB (16,001 tok) | 103.7 tok/s | 16.5 tok/s (60.7 ms) | `--expert-scan` plan, **+9.3% decode** |
| Qwen3.8-Flash-Next REAP-320 | 32,768 | 4 GiB (16,001 tok) | 46.4 tok/s | 3.3 tok/s (303.7 ms) | untuned; routed set 36.4 GiB > 29.4 GiB WARM |
| Qwen3.8-Flash-Next REAP-320 | 32,768 | 4 GiB (16,001 tok) | 47.1 tok/s | 3.0 tok/s (331.2 ms) | tuned + `--hybrid-experts 1`; COLD 4.7% -> 0.2% |
| Qwen3.8-Flash-Next REAP-320 | 32,768 | 6 GiB (16,001 tok) | 47.0 tok/s | (0 tok reported) | tuned + hybrid; `room` 143 s -> **1.8 ms**, falls 10,476 |

Reference on the same card, same file, same 16,001-token prompt
(Kindi on HIP, its token path): prefill 30.7 tok/s, decode 25.0 tok/s
(40.0 ms/token), with 3,856 card-resident experts at 96% of picks and
1,845 experts computed in the host pool.

## The model-larger-than-RAM regime (the DS4.1 shape)

Qwen3.8-Flash-Next REAP-320 is 62.4 GB, 48 layers, 320 experts top-10; its
routed set is **36.4 GiB** against a 29.4 GiB WARM tier, so this is the first
run today where the corpus genuinely does not fit:

| | |
|---|---|
| prefill / decode | 46.4 tok/s / 3.3 tok/s (303.7 ms/step) |
| acquires | 201,878 - **HOT 18.8%, WARM 14.7%, in place 61.8%, COLD 4.7%** |
| promotions | 29,689 for 60,620 MiB in 131.6 s = 0.4 GB/s (4,431 us/expert) |
| file reads | 19,855 MiB in total = **1,240.91 MiB per token** |
| decode split | read 1,053.6 ms, xfer 688.6 ms, promote total 1,342.7 ms (15 steps) |
| read-ahead | 882 jobs, 1,737 experts, 3,598 MiB read on the worker |
| eviction | 4,978 scans, 1,059.1 ms releasing |

The arithmetic is unavoidable and worth stating plainly: 10 experts x 48
layers x ~2.37 MiB is ~1.14 GB of expert weights per token, which matches the
measured 1.24 GB/token. At ~4 GB/s of effective host-plus-disk bandwidth,
~3.3 tok/s is the ceiling for this shape unless the per-token bytes fall -
which is exactly what a CPU lane or a smaller expert slice would do.

## Defects, ranked by measured cost

### 1. Promotion latency scales with context, not with the link

Same pinned WARM tier, same experts, same card:

| context | promotions | bytes | rate | us/expert |
|---:|---:|---:|---:|---:|
| 4,096 | 673 | 1,134 MiB | 2.1 GB/s | 780.9 |
| 4,096 | 1,602 | 2,707 MiB | 2.2 GB/s | 744.2 |
| 32,768 (607 tok) | 1,943 | 3,274 MiB | 0.3 GB/s | 5,353.7 |
| 32,768 (16,001 tok) | 3,306 | 6,065 MiB | 0.2 GB/s | 8,448.3 |
| 32,768 (16,001 tok, tuned) | 2,001 | 3,681 MiB | 0.3 GB/s | 5,534.5 |

`bar_probe` puts a single 1.7 MiB copy at 12.6 GB/s. At long context the
enqueue costs 10-40x what the copy itself should, which is queue
back-pressure: the promote timers wrap the *enqueue*, so the copy stream is
already full when these calls arrive. The decode step at 16K is 60.7 ms; the
per-expert figure is the dominant term.

### 2. WARM hit rate collapses exactly when it matters

| context | HOT | WARM | in place |
|---:|---:|---:|---:|
| 4,096 | 30.2% | 20.0% | 49.8% |
| 32,768 (607 tok) | 31.6% | 14.1% | 54.3% |
| 32,768 (16,001 tok) | 33.7% | 2.9% | 63.4% |
| 32,768 (16,001 tok, tuned) | 33.5% | 1.8% | 64.8% |

The 4 GiB pool holds ~24% of the 16.8 GiB routed set, so long prompts
churn. The tuning pass recovers ~9% of decode by replacing churn with
in-place hits, and halves the promotion count, but the residual WARM rate
falls below 2%.

### 3. `--hybrid-experts` works, but only above RAM, and the release path eats it

With 21 GB of experts in 48 GB of RAM the host arm ran **0 experts over 0
rows**: `only experts the device tier could not hold were candidates for the
host`. The device tier holds everything (via WARM), so the CPU lane is
unreachable - it needs a corpus larger than host RAM.

On Qwen3.8 (routed set 36.4 GiB vs 29.4 GiB WARM) it does engage, and it is
good at its job:

| | untuned | tuned + hybrid |
|---|---:|---:|
| decode | 3.3 tok/s (303.7 ms) | 3.0 tok/s (331.2 ms) |
| COLD misses | 4.7% | **0.2%** |
| file read | 19,855 MiB (1,240.91 MiB/tok) | **839 MiB (52.41 MiB/tok)** |
| host arm | - | 870 experts / 870 rows in 1,991.9 ms = **2.29 ms/expert** |

A miss costs **2.29 ms on the host versus 3,917 us to promote one expert**,
so computing is cheaper than copying - as expected. What negates it is
defect 6: the extra evictions that the smaller device working set causes cost
117 s in release marks. Fix the release path and the CPU lane should show a
net win.

### 4. Whole-layer KV tiering is a 200x cliff when HOT cannot hold one pass

Llama-3.2-1B at 32K with 384 MiB HOT: 6 slots for 16 KV layers ->
4.6 ms/step becomes 298.7 ms/step, 14,976 MiB migrated for 8 tokens. The
engine warns correctly; the arithmetic is simply that a slot short of the
working set costs one migration per layer per step with no reuse.

### 5. The KV codecs are unreachable on this backend

`--kv-quant turbo3|rot4|int8` all refuse for llama: `this backend has no
reader for that cache layout`. KV therefore runs f16 everywhere, so the
4.5x cache reduction the codecs implement never reaches the card. This is
the single largest **memory** lever left, and it is a missing kernel reader,
not a policy question.

### 6. The pool's release path was a hidden sync - fixed, and it moved the cost

| run | scans | releasing | per scan |
|---|---:|---:|---:|
| Ornith-35B, 16K, tuned | 892 | 7,082.9 ms | 7.9 ms |
| Qwen3.8, 16K, tuned+hybrid | 36,933 | 117,041.5 ms | 3.2 ms |

`retire()` -> `drop()` -> `release_pooled_batch()` took the `else` branch of
its mark test whenever a release happened to need no burst mark, and that
branch called **`hipDeviceSynchronize()`**. When every cell already carries
its own reader-done mark there is nothing for the sync to stand in for - the
cells are queued with that mark and a reuse waits on that cell's own readers -
so the sync was redundant as synchronisation and ran 42,280 times in one
62 GB run.

The fix (src/hip/backend_hip.hip, release_batch_) makes the sync conditional
on `any_plain`, i.e. only when a cell genuinely lacked a mark and no burst
mark could be opened. Measured on the same config:

| 62 GB hybrid, 16K | before | after |
|---|---:|---:|
| guard-fallback (device syncs) | 42,280 | **0** |
| `releasing` | 117,041 ms | 28,208 ms |
| `room` | 117,112 ms | 28,290 ms |
| `xfer` | 63,730 ms | 167,367 ms |
| promote total | 200,342 ms | 196,133 ms |
| prefill | 47.1 tok/s | 47.6 tok/s |

**The total did not move.** The 89 s that left `room` reappeared in `xfer`:
the copies were always taking that time, and the sync was simply where the
queue's back-pressure surfaced. The fix is still right - a device-wide stall
per release is not something to keep, and the host is free to enqueue - but
it is not the wall. **The wall is promotion throughput at 0.4-0.5 GB/s**, and
that is the number to attack: fewer promotions (bigger pool, the tuned plan,
the CPU lane) or cheaper ones (coalescing, larger slices).

### 7. `--host-ram-mb` reports a budget it then overrides

`--host-ram-mb 6144` printed `6.0 GiB budget ... -> expert WARM tier 17208 MiB`,
100% in use, peak RSS 19,960 MiB. Holding the whole corpus is a defensible
policy, but the line reads as if the budget was applied when it was not;
only `--expert-warm-mb` actually bounds the tier. Worth making the report say
which of the two won.

### 8. Hot ring left off

The engine's own note: `+10.8% prefill but crashes a long decode in the
pool's async reuse path`. That is a known-broken fast path worth more than
the expert index gave.

### 9. Decode intermittently reports 0 tokens at 16K

Two of the four hybrid runs printed `decode 0 tok in 0.0 ms over 0 timed
steps`: the prompt was read in full, the router pass ran, and the decode loop
never entered. No error, no exception, exit 0, and the text printed normally.
The same binary decoded 16 tokens on the 4 GiB run, so it is the hybrid
configuration at 16K that trips it. Until it is explained, any decode number
from a hybrid run has to be checked against the token count.

## What is NOT a lever on this card

- **Expert pool size.** 1 GiB vs 4 GiB decoded 14.4 vs 14.2 tok/s. At 24%
  residency the pool is churning either way; the admission policy question is
  moot and LRU vs LFU cannot show a difference.
- **Prefetch.** Measured as a loss under one VRAM budget elsewhere in this
  tree; nothing here contradicts it.
- **Cache-aware routing.** Changes the model's own selection; not a speed
  knob.

## Order of work for the RDNA2 pass

The wall is **promotion throughput**: 0.4-0.5 GB/s (3,900-4,400 us/expert)
against a link that measures 12.6 GB/s for a single expert-sized copy. On the
62 GB model that is 1.14-1.24 GB of expert weights per token, so ~3.3 tok/s
is the arithmetic ceiling until either fewer bytes move or the same bytes
move faster.

1. **Cheaper promotions.** `0 coalesced` in every run; the three slices of an
   expert already go as one batch, so the next step is across experts that
   are adjacent in the file, and/or a larger slice regime.
2. **Fewer promotions.** The tuned plan is worth +9.3% decode on the 21 GB
   model; the CPU lane removes the disk reads entirely (COLD 4.7% -> 0.2%)
   but needs the per-token bytes to fall before it shows in tok/s.
3. **A KV codec reader for this backend** (defect 5) - the only memory lever
   left, currently stuck at f16.
4. **Hot ring** (defect 8) - +10.8% prefill already measured, needs the async
   reuse crash fixed.
5. **The 0-token decode report** (defect 9) - correctness of the measurement
   itself before any more decode tuning.

Already done: the release-path device sync (defect 6). It removes 42,280
device-wide stalls per run; it does not change wall time, and the difference
moved into `xfer`.

## Reproducing

```
# 16,001-token prompt from a file (argv caps at 32,767 chars)
kraken --model MODEL.gguf --prompt-file prompt.txt --max-tokens 16 \
       --ctx 32768 --greedy --expert-cache-mb 4096

# rebuild the tuning the tier plan follows
kraken --model MODEL.gguf --prompt-file short.txt --max-tokens 8 \
       --ctx 2048 --greedy --expert-cache-mb 4096 --expert-scan
```
