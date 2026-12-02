# strata-dual-gpu-cookbook

Reproducible dual-GPU measurements for **Strata / Strata-HotRod** running **Qwen3.8-Flash-Next (125B MoE)** on **Windows**, across an **RTX 4080 Laptop 12 GB + RTX 2080Ti 22 GB eGPU** pair with **no P2P**: 512K context, expert offload from SSD, KV-cache variants, layer-split choices, and the three traps that quietly invalidate naive A/B numbers on this kind of machine.

Local paths in the logs and configs are redacted (<ENGINE_DIR>, <MODELS>, <STRATA_HOME>, <AUDIT> …) — the shapes are unchanged, so the numbers stay checkable.

This is **not** a leaderboard. Every number here has a log file in `logs/` and a config in `configs/`. If we could not substantiate a number, it is marked *unverified* / *forgotten* instead of being filled in.

---

## Search terms

If you are looking for any of these, this repo is about it: 2080Ti eGPU running a large MoE model, QWEN3.8 Flash-Next on Windows, 512K context on consumer GPUs, expert offload to NVMe with a 32 GB RAM machine, Strata vs llama.cpp on Turing sm_75 + Ada sm_89, dual-GPU layer split without P2P over Thunderbolt/USB4, kv cache quantization (int8 / k8v4 / q4_0) measured on long prompts, reproducible long-context prefill benchmarks, and why A/B numbers on a laptop+eGPU setup disagree between runs.

---

## Upstream (please read before cloning anything)

- Original engine: **Strata** — <https://github.com/Niko1221/Strata> (MIT).
- The fork we actually build and run: **Strata-HotRod** — <https://github.com/sangharshadhyeta/Strata-HotRod> (this is where our bug report issue #10 lives).
- Everything in `data/bench.csv` was produced on **that fork**, self-built with MSVC 14.44 + CUDA 13.0 for `arch 75;89`.
- Engine binaries are identified **by sha256**, not by `--version`: the fork keeps printing `strata 0.1.45` for both the 0.1.45 build and the `ratrod.v1.3` tag (see `data/engines.md`).

---

## Machine (verified 2026-11-29)

| Item | Value | Status |
|---|---|---|
| Laptop | MECHREVO yaoshi16 Super (`GM6IX8B`) | verified |
| CPU | Intel Core i9-14900HX | verified |
| GPU-A | RTX 4080 Laptop 12 GB (`12282 MiB`), CUDA0 | verified |
| GPU-B | RTX 2080Ti 22 GB (`22528 MiB`), CUDA1, **external** | verified |
| Link to GPU-B | PCIe 3.0 x4, **measured 2.4 GB/s** (not the theoretical 3.9) | verified |
| RAM | 2 × 16 GB DDR5-5600 = **31.7 GiB** (48 GB upgrade **not** installed) | verified 2026-11-30, live `Win32_PhysicalMemory`; an older internal note said DDR5-6400 — that was wrong, corrected here |
| OS | Windows 11 Pro, `10.0.22621` (22H2), driver 610.88 | verified |
| Storage | 1 TB NVMe (system), models on local NVMe | verified |

---

## The three traps (read this even if you skip everything else)

### Trap 1 — the RAM tier is shifted by a *learned* reserve in `data/ram-reserve.json`, and the shift is ~2.5 GiB

Same config (`512K context, kv k8v4, layer split 36`), three boots in a row at 23:2x:

| boot | RAM tier | chunk | prefill | disk read |
|---|---:|---:|---:|---:|
| 23:23 | **14.37 GiB** | 6656 | 359.9 s | 687 GB |
| 23:30 | **14.41 GiB** | 6656 | 373.7 s | 684 GB |
| 23:37 | **14.18 GiB** | 6656 | 380.9 s | 701 GB |

and two earlier boots of the *same* config:

| boot | RAM tier | chunk | prefill | disk read |
|---|---:|---:|---:|---:|
| 22:20 | **16.63 GiB** | 6656 | 352.3 s | 661 GB |
| 22:48 | **16.36 GiB** | 6656 | 343.0 s | not captured |

Two clusters, 1.7 GiB apart, no overlap. The cause is in the engine's own boot line, not in page cache:

```
first boot of this (ctx, kv):  16.63 GiB tier, "2.50 GiB kept free for the engine's memory floor"
later boots:                   14.18 GiB tier, "5.08 GiB kept free …, of which 2.58 GiB learned
                                               (ram-reserve.json: what the engine allocates after
                                               this sizing, and the largest drop a request made)"
```

After one long request the engine **learns a `gap` per (GPU, ctx, kv)** and stores it in `data/ram-reserve.json`; the memory floor grows by that gap (here 2600 MiB for `ctx524288/k8v4`), so every later boot sizes a smaller resident tier. Proof, one boot with those entries zeroed:

```
RAM tier (--resident-budget-gib auto): 16.55 GiB (… 2.50 GiB kept free …)   # no "learned" part
```

This also explains the kv difference we first mis-attributed to `--kv` itself. One caution on the numbers we first quoted (`~2608 MiB` vs `~470 MiB`): **they are point-in-time reads from different `(ctx, kv)` keys, not one 448K pair** — subtracting them as "a 2.09 GiB tier difference at 448K" is wrong. Take a single snapshot of `data/ram-reserve.json` instead: at 448K it reads `k8v4 = 2495 MiB` vs `q4_0 = 2466 MiB` (gaps nearly equal), and at 512K `k8v4 = 2161 MiB` vs `q4_0 = 1950 MiB`. What holds is only the *ordering* — `q4_0` has needed less than `k8v4` in every snapshot we have — not a fixed size.

Practical rules:

- **The same config is not the same machine on its first run and its tenth run.** The first run of a `(ctx, kv)` pair is the fast one; after that you pay the learned gap.
- log the engine's own `RAM tier (--resident-budget-gib auto): X GiB` **and the "of which … learned"** part for every boot;
- for an A/B series, either **back up and clear `data/ram-reserve.json`** (then both arms start from the same 2.50 GiB floor) or pin `--resident-budget-gib` — be aware the pin is **clamped**: asking for 16 GiB with 19.05 GiB available gave `exceeds available RAM (19.05 minus 4 GiB headroom and 0.25 GiB margin): 14.80 GiB`;
- ⚠️ **clearing the learned reserve trades a safety margin for speed — it is not a free optimisation.** The gap exists because a long request once dropped that much. If you clear it, you are betting that the request you are about to send will not need it; we have not measured an out-of-memory case, but nothing here proves it is safe on every prompt. Do not ship a cleared `ram-reserve.json` as a default;
- ≥ 3 boots per arm before quoting a percentage; the same config moved 5% in prefill between clusters.

### Trap 2 — on Windows the file-tier I/O prefetch is compiled out, so look-ahead cannot run at all

`FileExpertSource::set_io_prefetch()` is entirely inside `#if defined(__linux__)` (`src/core/expert_source.cpp`, the non-Linux branch is `(void) on; (void) threads;`). Therefore on Windows:

- `io_pf_` stays false → `warms()` is false (`include/strata/core/expert_source.hpp`, `(!role_ptr_.empty() || io_pf_) && (direct_.empty() || io_overlay_active())`);
- `start_routing_lookahead()` is never taken → the log line `routing-aware prefetch on|off` **never appears** (we grepped every log we own: 0 hits);
- the upstream "look-ahead prefetch, 17.2 → 27.2 tok/s (+58%)" result and the 5.1 MB `predictor-qwen38-iq3s-v3` state are **structurally unreachable on Windows** — a predictor file dropped into `data/` is never loaded (`look-ahead learner: starts from the plain router (not on)`, `[look-ahead off]`), and the file's mtime does not change.

`--resident-experts` does not help either (it is `--mmap-experts` + `--resident-cpu-experts`; same log line, and the expert cache shrank 1746 → 1217 slots in our boot test).

### Trap 3 — a `--kv` change is a *config-level* result, not a KV-only result

Making V quantised (kv `k8v4` → `q4_0`) frees ~0.9 GiB, and the engine then sizes a **larger** RAM tier (15.95–16.38 vs 14.19–14.36 at 448K) and a **larger** prefill chunk (7424 vs 6912). So the gain is "kv + tier + chunk together". Quote it as *config-level*, and if you need a KV-only figure, compare **disk read** (which does not follow tier) instead of tok/s: 432–457 GB vs 582–593 GB at 448K.

---

## Cases

Mechanism write-ups (one per surprise worth keeping):

| case | engine · shape | one line |
|---|---|---|
| [2026-12-02 — why 1,553 GB was read](cases/2026-12-02-lend-slots-and-reads.md) | 0.1.62 · 448K · dual GPU | `--mmap-experts` reads 1,553 GB; `--resident-experts` reads 355 GB; borrowed slots are chunk arithmetic, not a policy cap |

---
## Measured results (all rows in `data/bench.csv`)

Qwen3.8-Flash-Next SC117 **Q2_0** (62 GB, two shards), `ratrod.v1.3`, layer split 36, MTP head 836 MiB, `--prefill auto:16384`, greedy, `temperature 0`, thinking off, one fresh engine boot per row, voice apps stopped before boot:

| ctx | kv | prompt tok | RAM tier | chunk | prefill | prefill t/s | TTFT | disk read |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 458,752 | k8v4 | 438,649 | 14.19–14.36 | 6912 | 298.9–301.0 s | 1457–1467 | 5.0 min | 582–593 GB |
| 458,752 | q4_0 | 438,649 | 15.95–16.38 | 7424 | 265.9–271.5 s | 1616–1650 | 4.5 min | 432–457 GB |
| 524,288 | k8v4 | 500,787 | 14.18–17.06 | 6656 | 339.9–380.9 s | 1315–1473 | 5.7–6.3 min | 493–701 GB |
| 524,288 | q4_0 | 500,787 | 18.94–19.20 | 7168 | 316.7–320.9 s | 1560–1581 | 5.3 min | 323–339 GB |
| 589,824 | k8v4 | 564,763 | 16.06 | 6400 | 418.9 s | 1348.1 | 7.0 min | 817 GB |
| 655,360 | k8v4 | 624,763 → 625,374 | 15.78 | 6144 | 494.4 s | 1264.9 | 8.2 min | 961 GB |

Qwen3.8-Flash-Next **IQ3_S** (78 GB), kv int8, ctx 229,376, 82,772-token prompt:

| layer split | RAM tier | chunk | prefill | prefill t/s | disk read |
|---|---:|---:|---:|---:|---:|
| auto (chose 35) | 16.06 | 6400 | 104.6 s | 791.1 | 275 GB |
| 27 | 16.43 | 6656 | 117.9 s | 702.2 | 250 GB |
| 35 | 16.67 | 6400 | 105.7 s | 782.9 | 268 GB |

Notes that are easy to get wrong:

- **512K kv comparison, done fairly** (learned gap zeroed before every boot, 3 boots per arm, same prompt): `k8v4` 339.9–352.9 s / 1419–1473 t/s / 493–533 GB read; `q4_0` 316.7–320.9 s / 1560–1581 t/s / 323–339 GB read. That is **+10.2% prefill and −35% disk read** for `q4_0` at this length, with no illegal/OOM in any of the six runs and KV pinned steady at 3.59 vs 2.53 GiB — of which **~1.06 GiB is the smaller KV pinning**; the remaining **~1.3 GiB of the 2.44 GiB available-RAM difference (19.00 → 21.44 GiB) is not yet attributed**, so do not put the whole 2.4 GiB on the KV format. It is still a *config-level* number: `q4_0` also booted into a 1.9 GiB higher tier and a 512-token larger chunk, and the tiers of the two arms do not overlap.
  - ⚠️ **Clearing the gap is the "no safety margin" state, not the production state.** In steady state both arms learn their gap back, and the learned values differ: on one 512K/500K run the `ctx524288/k8v4` entry sat at ~2600 MiB while the `q4_0` entry sat at ~470 MiB; after a later series of runs the same file read ~2129 MiB and ~1950 MiB. **These are point-in-time values — the gap grows with use and is re-learned after every long request, so never quote one as a constant.** What holds is the ordering: `q4_0` has needed less reserve than `k8v4` in every snapshot we have, which is why its advantage is **not an artifact of clearing the reserve**.
- **Layer split N means CUDA1 starts at layer N** — smaller N gives the slow-but-roomy 2080Ti *more* layers. On IQ3_S, 27 is ~11% slower than 35/auto; on Q2_0, the split search preferred 36 (fewer layers on CUDA1). Do not copy a split value from one pack to another.
- Do **not** compare prefill t/s across context lengths (throughput falls with length by itself). Cross-length comparisons in this repo are only about **TTFT against the 10-minute experience line** and about **disk read growth**.
- `STRATA_BF16_TC=1` was measured at 512K: 371.8 s / 1347.0 t/s vs 356.7 s / 1404.0 t/s baseline at the same tier cluster — i.e. **no gain, slightly negative**, and the switch leaves **no trace in the engine log**, so we can only say "the numbers did not move", not "the switch is effective". The upstream +12% claim did not reproduce here (it also did not reproduce in an earlier session).

---

## Reproducing

1. Build the fork for your pair. On Windows this needs the two-line POSIX shim described in issue #10 (strata-HotRod `generate.cpp` uses `sysconf`/`setenv` unguarded) — Windows branch only, nothing else changed.
2. Take the config from `configs/` (they are the exact JSON profiles; `args` is what the engine received).
3. **Stop applications that hold RAM/VRAM before the boot** (we stop a whisper server and a TTS server: ~5 GiB). Then boot and read the door plate from the engine log:

```
strata generate: RAM tier (--resident-budget-gib auto): <tier> GiB
strata generate: pre-filled <n> of <n> slots …
strata generate: expert cache … <slots> slots
strata serve:    prompt chunk auto: <chunk> tokens …
strata generate: KV streaming: … the K/V in <x> GiB of pinned RAM
```

4. Send one request per boot (`/v1/chat/completions`, `temperature 0`, one fresh boot each). Record everything into one row of `data/bench.csv`.
5. Take ≥ 3 boots per arm and check the tier cluster **before** computing a median.

---

## What we did NOT verify

- **Long-context quality** of kv `q4_0` at 438K/500K tokens: our 10-question retrieval set is a 52.8K-character fictional document, so it only shows "short-context quality is intact". No long-context answer key exists in this repo.
- **48 GB RAM** is not installed here (31.7 GiB today); anything about RAM-dependent thresholds is about 32 GiB.
- **Other models** mentioned in our notes (Qwen3.6-27B/35B-A3B, UD-Q4_K_XL, GLM, Inkling) are **not** part of this repo's data; they had no dual-GPU runs of this shape.
- The `engine 0.1.67` / `0.2.21` rows: we ran them in earlier sessions for a different model (Inkling), **not** for Q2_0/IQ3_S at these contexts. They are not in `bench.csv`.

---

## Data provenance rules used here

1. One row = one request = one engine boot, with the log file named in the row.
2. If a number came from a console capture rather than an engine log, the `note` column says so.
3. Numbers that we only remember but cannot point at a log are written as *unverified/forgotten*, never filled in with someone else's figure.
4. No row mixes two boot clusters; when a row's tier is an outlier it stays visible in `ram_tier` instead of being averaged away.

---

*Built and measured on one machine (see hardware table). Configs and logs are published so the numbers can be re-run, not copied.*

## License — what covers what

- **Data and documentation** — `data/` (bench.csv, engines.md, machine.json), `configs/`, `logs/`, and every `*.md` in this repo — are licensed **CC BY 4.0** (`LICENSE`). You may reuse and redistribute them, including commercially, **as long as you credit this repository and the engine authors it builds on** (see "Upstream" above), and indicate if changes were made.
- **Code** — any script or program in this repository is licensed **MIT** (`LICENSE-MIT`). At the time of writing the repository contains **no code**: `configs/` are JSON engine configs and `logs/` are engine output, both covered by CC BY 4.0. If scripts are added later they go under MIT.
- Neither licence grants rights to the **engine binaries**, which are not redistributed here; see "Upstream".
