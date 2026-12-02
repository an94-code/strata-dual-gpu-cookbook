# Case: why 1,553 GB was read, and where it went (0.1.62, 448K, 2 GPUs)

**Hardware**: RTX 4080 Laptop 12 GB + RTX 2080Ti 22G (eGPU, PCIe x4 3.0, measured 2.4 GB/s), i9-14900HX, 32 GB DDR5, Windows 11 (see the Machine table in the README).
**Engine**: Strata `0.1.62` (app `0.2.16`), Qwen3.8-Flash-Next SC117 Q2_0, layer split, 448K prompt (438,649 tokens), temperature 0, restart per arm.

## The symptom

A `--vram-reserve-mib 2048 → 1024` change raised CUDA0's expert cache from 2,449 to 3,225 slots (+32%) and made prefill 2.5% faster, but the **borrowed-slot count stayed at exactly 1,730**. It looked like a policy cap. It is not.

## What it actually is

From the engine source (`engine/src/program/generate.cpp`, v0.2.16; unchanged in v0.2.24):

```cpp
auto lend_slots = [&](int64_t c) { return slots_from_bytes(Prefill::bytes_needed(g, ss, c, ...)); };
const int64_t bound = o.prefill_auto ? auto_ceiling : o.prefill_chunk;   // 8192 for a bare auto
```

The borrowed count is **the prompt path's buffer need for one chunk, expressed in cache slots**. It is sized at start-up from the chunk, and it does **not** read the cache size. Two things can only lower it: the 128-slot floor and `kAutoLendPct` (85% by default, 90% when the pinned share ≥ 0.9). At 1,730 / 2,449 = 70.6% the cap was never reached — so raising `STRATA_PREFILL_LEND_PCT` does nothing.

Measured at start-up with `--resident-experts` (the mode that prints it): **C=6912, R=96, N=1730, K=0**.

> Why this line is missing in the `--mmap-experts` arms: that path logs the older one-liner (`the prompt path borrows 1730 CUDA0 cache slots (2.23 GiB)`) instead of `lend sizing: …`. The strings are in the binary either way; only the resident path prints the full line.

## The trap that costs the disk

`--mmap-experts` means **no RAM copy at all** — every expert outside VRAM is served through mapped files. With 32 GB of RAM the page cache cannot hold the ~20.6 GB of unheld experts, so **every chunk reads them again**:

| arm | chunk | chunks | read per chunk | total read |
|---|---:|---:|---:|---:|
| `--mmap-experts` | 6,912 | 63.5 | 24.5 GB | **1,553 GB** |
| `--resident-experts`, complement 17.08 GiB | 6,912 | 63.5 | 5.6 GB | **355 GB** |
| `--resident-experts`, complement 20.07 GiB (repeat, chunk halved by k8v4) | 3,456 | 127 | 3.3 GB | **423 GB** |

⇒ **reads ≈ chunks × (experts neither in VRAM nor in the RAM complement)**. The 1,730 borrowed slots are worth only ~150 GB of that — a side term, not the main account.

## Numbers (same engine, temperature 0, restart per arm)

| arm | ready | prefill | read | hit | slots / borrow / chunk | draft |
|---|---:|---:|---:|---:|---|---|
| mmap | 44.7 s | 256.0 s | 1,553 GB | 85.5% | 2449 / 1730 / 6912 | — |
| + `--resident-experts` | 32.1 s | 247.4 s | 355 GB | 84.3% | 2449 / 1730 / 6912 | 1/4 |
| + `--mtp rt --spec-min-p 0.5` (q4_0 KV, ctx 458752) | 35.6 s | 237.1 s | 249 GB | 87.2% | 2449 / 1730 / 6912 | 31/57 |
| production shape (k8v4 KV, ctx 524288) | 35.5 s | 327.8 s | 448 GB | 84.3% | **1317 / 1017 / 3456** | 38/71 |
| same, repeated (no parameter changed) | 35.6 s | **327.9 s** | 423 GB | 84.3% | 1317 / 1017 / 3456 | 38/71 |
| *reference*: `0.1.45`, launcher defaults | 32.3 s | 343.6 s | 649 GB | 86.6% | 3494 / — / 6656 | 32/51 |

**Read −31% against the 0.1.45 reference; wall time +4.6%, which is inside this machine's ±3–5% run-to-run band — so it is not a speed claim.**

> Provenance note for two rows: the `327.8 s` run's engine log was overwritten by its own repeat (which kept `327.9 s`), and the `343.6 s` reference log was later overwritten by a gap-cleared re-run of the same profile (`331.7 s`). Both values come from the per-run summary written next to the log, and every other number above appears verbatim in a `logs/` file.

## Two things worth copying

1. **Reproducibility is a usable criterion.** The unchanged repeat moved prefill by **0.03%** (327.8 → 327.9 s). On this box a same-shape pair settles a prefill question; three arms are not needed.
2. **A half-size cache can still win.** In the production shape the caches hold 1,317 slots against 0.1.45's 3,494 and the chunk is 3,456 against 6,656 — and it still reads 31% less. The gain is in the compute path, not in holding more experts.

## Not claimed (read before quoting)

- The q4_0 / 458,752 arm is **not comparable** to the k8v4 / 524,288 reference (two shape variables differ).
- The 0.1.45 reference is a **single run** — no paired repeat yet.
- 0.1.62's own history: one report (#6478) had it at 70.2% expert hit against 0.1.52's 96.8%; this box measures 84.3%; `STRATA_SM75_PERF=1` measured **−1.5%** on 0.1.62 here (against +1.8% on 0.1.45).

## Sources

- `docs/MULTI_GPU.md` (the prompt path's loan and its streamed ring; the start-up `lend sizing` line)
- PR #1190 (a layer split's RAM copy keeps each stage's lend region)
- issue #1683 (a RAM budget's lend region — closed as not planned; the 0.1.62 branch fills it as far as the budget allows)
