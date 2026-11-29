# Engines: what actually ran, and how each is identified

`strata.exe --version` prints `strata 0.1.45` for **both** the 0.1.45 build and the `ratrod.v1.3` tag (the fork did not bump the string). **Identify a build by sha256, never by `--version`.**

| Build label | sha256 (first 16) | built | Ran here? | Where |
|---|---|---|---|---|
| `ratrod.v1.3` (tag `52e5551`) | `4fca6e8e0d7ff8c3d45181cb509840c1e60680571240e578cdaa1c8873de1693` | 2026-11-29 16:04 | **yes** — every row in `data/bench.csv` | self-built, MSVC 14.44 + CUDA 13.0, `arch 75;89`, local Windows shim re-applied |
| `0.1.45` (fork `main`) | `214d77ff82df65af797999c6e8054946f8b6664302344cdc0890cbfe5b5b47c6` | 2026-11-26 21:39 | **yes** — in earlier sessions (not in `bench.csv`) | same toolchain |
| `0.1.65` control package | — (Python launcher dir `components/control/0.1.65`) | — | **yes** — it is the launcher/`strata.cmd` we always start from, not a different engine binary | — |
| upstream `0.1.67` / `0.2.21` | — | — | **ran, but on a different model** (Inkling) — **not** on Q2_0/IQ3_S at these contexts | not in this repo's data |

Build provenance for the rows published here: `BUILD.json` says `source: local`, `version 0.1.45`, `archs [75, 89]`, `src 28115afa33b64d87`.

Things we **did not** run in the sessions that produced `bench.csv`: `0.1.31` `0.1.32` `0.1.34` `0.1.38` `0.1.39` `0.1.40` `0.1.42` `0.1.43` `0.1.55` `0.1.62` `0.1.70`. Those numbers, if they appear in our notes elsewhere, are **forgotten / unverified** and are deliberately absent here.


Note: the two sha256 values above are computed locally from the binaries we ran (Get-FileHash -Algorithm SHA256). Only the first 8 hex digits could be cross-checked by the other side of this project; the rest is our own measurement, not an independent attestation.

