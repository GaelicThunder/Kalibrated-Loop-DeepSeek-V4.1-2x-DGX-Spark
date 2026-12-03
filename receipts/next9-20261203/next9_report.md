# Kalibrated Loop v1.2 — `next9-loop` & NGC 26.10 / CUDA 13.4 A/B Report (2026-12-03)

All runs below were executed on the same **2× NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory each, ConnectX-7 RoCE MTU 9000)** pair running **DeepSeek-V4.1-Flash-1017** (`Plus-Ten EXL3 2.9 bpw + Keys`) with **`R5-A@300` (`TF_DS_DEPTH=2`)**, `PARALLEL=4`, `CONTEXT=1048576`, `DSpark MTP (d=5)`, and warmed CUDA graphs (`R=1..6`).

Benchmark harness: [`scripts/bench_next9_ab.py`](../../scripts/bench_next9_ab.py) (3 sampled prompts @ `T=1.0, top_p=0.95, top_k=20, seed=42`, 256 tokens each: Python LRU-TTL code, Italian EXL3/NVFP4 technical prose, Italian GB10 MoE thinking trace + 2 greedy prompts @ `T=0.0, logprobs=true`, 96 tokens each: Zig merge function, Italian RoCE v2 summary).

---

## 1. What `next9-loop` (v1.2) Adds Over `next7-loop` (v1.1)

Unified diff: [`patches/tensorfold-next7-loop-to-next9-loop.patch`](../../patches/tensorfold-next7-loop-to-next9-loop.patch).

- **Spill restore-after-drop & durable lookup diagnostics** (MiaAI-Lab PR #136, `0070–0072`): a prompt pass whose kept state is evicted for room asks the NVMe spill tier once instead of re-prefilling from 0; adds `disk_queries`, `disk_rejected_*`, and `restores_after_drop` counters.
- **Lossless keyed Gumbel draft noise** (`TF_DS_T26_KEYED_DRAFT=1`, MiaAI-Lab PR #109 / `0054`, frame kind `pass_keyed = 15`): adds the sampler's keyed Gumbel noise to drafter logits on sampled streams so drafts match target draws at `T=1.0` with **zero change to the target distribution**.
- **GPU radix-select top-k/top-p device draw** (`TF_DS_T27_DEVICE_DRAW=1`, MiaAI-Lab PR #110 / `0055`): draws sampled rows (`top_k` 1..56) directly on GPU instead of copying full 129,280-vocab logits to host; adds `RoundRules.wantLogits()` so requests asking for `logprobs` cleanly fall back to host draw.
- **Per-session `/snapshot` & KV pool telemetry** (MiaAI-Lab PR #137, `0073–0085`): adds `/snapshot` with live queue/stream/pool/prefill breakdown while preserving existing Prometheus `/metrics` gauges for scraper compatibility.
- **Concurrency use-after-free fix in `LaneHost.deliver()` (`zig/src/core/lane_host.zig`):** caught by `zig build test` (`lane_host_tier_test` panic under `0084` `/snapshot`). `deliver()` previously called `h.finish(job)` (destroying `Job` and signaling the caller) *before* removing `job` from `h.admitted`, allowing concurrent `statusFn` / `/snapshot` readers to dereference freed `job.stream`. Fixed by removing `job` from `h.admitted` inside `deliver()` prior to `h.finish()` and locking `job.started`/`job.began` publication on ARM64.
- **Prefill layer slicing** (`TF_DS_PREFILL_SLICE`, MiaAI-Lab PR #107 / `0052`, frame kind `fill_slice = 16`): adapted for `TF_DS_DEPTH=2` so `nextSlice` / `sliceFitsCore` never split inside the looped core `[24, 36)` (pass 0, `WorkspaceEntry`, and pass 1 always run atomically inside one slice).
- **Opt-in routed-expert pruning, window cap & grid place bound** (`TF_DS_T13_EXPERT_PRUNE`, `TF_DS_T13_EXPERT_CAP`, `TF_DS_T15_PLACE_BOUND`, MiaAI-Lab PR #108 / `0053`): wired into both normal and loop-adapter (`store_y=false`) `exl3_experts` decode paths and verified clean on live GPU (zero NaN/collapse).
- **RDMA proxy CPU pinning** (`TF_DS_RDMA_CPUS=19`): pins `tf-rdma-proxy` to a GB10 Cortex-X925 performance core on both ranks.
- **NGC `26.10` (`CUDA 13.4`, `NCCL 2.32.3`, `PyTorch 2.15`, `Triton 3.8`, `Pillow 13.0`) + `Zig 0.17.1` + CUDA 13.4 EXL3 `sm_121` cubins** (MiaAI-Lab PR #140).

All new switches (`T26`, `T27`, `0052`, `0053`) are opt-in and **off by default**; unset behavior is bit-identical to `next7-loop`, and `T26`/`T27`/`0053` stay out of the spill fingerprint so existing warm NVMe spill points remain valid.

---

## 2. Paired Decode & Quality A/B Results

| Configuration (`TF_DS_DEPTH=2`) | Code (t/s) | Italian (t/s) | Think (t/s) | **Agg Sampled** | **tok/rnd** | **Accept %** | Greedy Code LP | Greedy IT LP | Greedy Parity vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `next7`-equivalent (`T26=0, T27=0`, no RDMA pin, `26.07`) | `43.9` | `40.2` | `44.6` | **`42.84 t/s`** | `2.25` | `56.8%` | `-0.0200` | `-0.1028` | baseline (lossless) |
| **`next9-loop` lossless** (`T26=1, T27=1, RDMA=19`, `26.07`) | `45.8` | `40.6` | `48.2` | **`44.65 t/s`** (`+4.2%`) | `2.42` | `59.9%` | `-0.0200` | `-0.1028` | **100% bit-exact** (5/5 identical SHA) |
| **`next9-loop` + `0053` conservative** (`0.92,4`, no cap, `26.07`) | `48.2` | `42.6` | `45.1` | **`45.20 t/s`** (`+5.5%`) | `2.48` | `60.7%` | `-0.0254` | `-0.0868` | lossy (clean code/IT) |
| **`next9-loop` + `0053` + `CAP` + `BOUND`** (`0.88,3` + `16,2` + `BOUND=1`, `26.07`) | **`59.0`** | **`43.8`** | **`55.5`** | **`51.91 t/s`** (**+21.2%**) | **`2.68`** | **`68.2%`** | `-0.0235` | `-0.0917` | lossy (**252/252** & **322/322** chars matched) |
| **`next9-loop` lossless (`26.10` + `Zig 0.17.1` + CUDA 13.4 EXL3 kit)** | `41.1`* | `40.6` | `48.1` | `43.02 t/s`* | `2.42` | `59.9%` | `-0.0200` | `-0.1028` | **100% bit-exact** vs `26.07` (5/5 SHA) |
| **`next9-loop` + `0053` + `CAP` + `BOUND` (`26.10` + `Zig 0.17.1` + CUDA 13.4 kit, warm)** | `58.5` | `43.0` | `54.7` | **`51.13 t/s`** (**+19.4%**) | **`2.68`** | **`68.2%`** | `-0.0235` | `-0.0917` | **100% bit-exact** vs `26.07` `0053` (5/5 SHA) |

*\*First `26.10` lossless run included one extra cold CUDA graph capture on `sampled_code_no_think` (`6.23s`); Italian (`40.6` vs `40.6`), Think (`48.1` vs `48.2`), and greedy (`27.6/27.2` vs `27.4/26.7`) matched within noise.*

---

## 3. Prefill Comparison (`5,895` Cold Prompt Tokens, `T=0`, `max_tokens=1`)

| Stack | Elapsed | Throughput | Delta |
|---|---:|---:|---:|
| `NGC 26.07` (`CUDA 13.3`, `NCCL 2.30.7`, `kit-abe07c7`) | `3.46 s` | `1,703 tok/s` | baseline |
| **`NGC 26.10` (`CUDA 13.4`, `NCCL 2.32.3`, `Zig 0.17.1`, `kit-2610` EXL3 cubins)** | **`3.02 s`** | **`1,951 tok/s`** | **+14.6%** |

---

## 4. Compatibility & Caveats

- **`TF_DS_KV_SHARD=1`:** explicitly refused at startup under `TF_DS_DEPTH=2` (`TF_DS_DEPTH=2 does not run with TF_DS_KV_SHARD=1 yet: set TF_DS_KV_SHARD=0`).
- **`TF_DS_PREFILL_SLICE` (`0052`):** active when `TF_DS_PREFILL_INTERLEAVE_MS > 0` and `TF_FILL_CHUNKS=0` (alternative to `TF_FILL_CHUNKS=1 + TF_FILL_CUT_IN=8192`).
- **`0053` (`EXPERT_PRUNE`/`CAP`) is lossy:** while the 5-prompt suite showed clean code/Italian output and identical greedy completions at `0.88,3 + CAP=16,2 + PLACE_BOUND=1`, full long-trajectory / NLL parity under pruning has not yet been measured on `r13`; disable instantly with `EXPERT_PRUNE=off` if you want 100% lossless behavior (`44.65 tok/s`).
- **Host unit tests:** `664/666` passing (`111/111` on `lane_host` after the `deliver()` UAF fix; 1 skipped; 1 expected Docker-root `chmod 000` `recover_drops_on_io` mutant).
