# Kalibrated Loop — DeepSeek-V4.1-Flash-1017 Recurrent-Depth Looping on 2× NVIDIA DGX Spark

![Kalibrated Loop — Dual DGX Spark Recurrent-Depth Architecture](assets/kalibrated-loop-hero.jpg)

**Kalibrated Loop** is a native **Zig + CUDA (`sm_121`) TensorFold TP2** port of recurrent-depth looping (`TF_DS_DEPTH=2`) for **DeepSeek-V4.1-Flash-1017** on **2× NVIDIA DGX Spark (GB10, 128 GB unified memory each, ConnectX-7 RoCE)**, running [Jason Titus' `R5-A@300` loop adapter](https://github.com/jasontitus/dsv41-loop-eval) directly on top of EXL3 2.9 bpw weights — **with DSpark MTP speculative decoding (`d=5`), NVMe KV spill persistence, and zero rank-cache rebuild.**

- **Hugging Face (prebuilt `sm_121` binaries + `R5-A@300` adapter mirror):** [`GaelicThunder/DeepSeek-V4.1-Flash-1017-Kalibrated-Loop`](https://huggingface.co/GaelicThunder/DeepSeek-V4.1-Flash-1017-Kalibrated-Loop)
- **Adapter weights (35.4M params, FP32, 136 MB):** trained and released by **Jason Titus (`jasontitus`)** (`sushi-dsv41-loop-v1`, `r5a_mxfp4` step 300). This repo provides the native Zig/CUDA TensorFold TP2 engine port, Python reference oracle, NVMe spill extension, and full 2× DGX Spark benchmark receipts.

---

## Why this exists

Recurrent-depth loop adapters pass the middle core of DeepSeek-V4.1-Flash-1017 (**layers 24–35**) through a second pass with a gated anchor-mix entry and lightweight rank-16 LoRAs (plus coda adaptation on **layers 36–39**), adding effective depth (`40 → 52` active transformer blocks) without retraining the base model.

Until now, `R5-A@300` ran on Apple Silicon MLX (`sushi`) or FP8/MXFP4 `vLLM` — not on **native Zig TensorFold TP2** over EXL3 2.9 bpw on 2× DGX Spark, and not alongside **DSpark MTP speculative decoding** or **NVMe KV spill**.

Two open questions mattered before switching a 24/7 Spark cluster onto it:
1. **Does an adapter trained on official MXFP4 English code transfer to an EXL3 2.9 bpw + Keys-abliterated pack (including Italian and tool calling)?**
2. **Does DSpark MTP acceptance collapse under depth-2 looping?**

Both answers came back cleanly: **yes, it transfers with zero regressions across all 4 domains (12/12 NLL lower)**, and **DSpark acceptance does not drop at all (`57.4%` loop vs `56.5%` stock)**.

![Kalibrated Loop Benchmarks](assets/kalibrated-loop-bench.png)

---

## Measured Results (2× DGX Spark, EXL3 2.9 bpw + Keys)

All comparisons are same-cluster, same-weights (`Plus-Ten EXL3 2.9 bpw + Keys wo_b L10–35`), paired `Stock (TF_DS_DEPTH=1)` vs `Kalibrated Loop (TF_DS_DEPTH=2, R5-A@300)`. Raw receipts live in [`receipts/`](receipts/) and full tables in [`BENCHMARK.md`](BENCHMARK.md).

### 1. Verification & Parity
- **GPU kernel oracle (`tf-dsv41-loop-check`):** **34/34 PASS** (`0–1 ulp` / bitwise against the Python oracle, deterministic `--fmad=false` `sm_121` kernels, 0 register spills).
- **Gate 0 (`TF_DS_DEPTH=2, TF_DS_LOOP_ZERO=1` vs `DEPTH=1` stock):** **100% bit-exact** (`|ΔNLL| = 0.00e+00`, identical greedy token SHA-256 and identical DSpark round/draft/accept counts across all 8 MTP prompts).
- **NVMe KV Spill persistence & restore (`next7-loop` v1.1):** **bit-exact** across full engine restart (`recovered_points=1`, `restored_tokens=8192` + all 12 core `pass_ring` planes, `7.29 MB/rank`, `0` CRC/size errors, `2.03s` vs `5.79s` cold prefill, identical SHA-256 `d4eae95fdb8d3f27`).

### 2. Quality & Efficiency

| Benchmark | Stock (`DEPTH=1`) | Kalibrated Loop (`DEPTH=2`, `R5-A@300`) | Delta |
|---|---:|---:|---:|
| **NLL — Code** (1,606 tok, 3 seq) | `0.5344` | **`0.4948`** | **-7.43%** (3/3 better) |
| **NLL — Italian** (1,524 tok, 3 seq) | `0.9005` | **`0.8274`** | **-8.12%** (3/3 better) |
| **NLL — English prose** (3 seq) | `1.7204` | **`1.5767`** | **-8.35%** (3/3 better) |
| **NLL — Hermes tools** (576 tok, 3 seq) | `0.5402` | **`0.4759`** | **-11.90%** (3/3 better) |
| **LiveCodeBench v6 `r13`** (13 hard, strict / lenient) | `9/13` / `9/13` | `9/13` / **`10/13`** | **+1 lenient** (`arc192_e`) |
| **LiveCodeBench `r13` — 32k cap hits** | `4` | **`1`** | **4× fewer truncations** |
| **LiveCodeBench `r13` — mean thinking tokens** | `25,468` | **`21,295`** | **-16.4%** |
| **LiveCodeBench `r13` — DSpark acceptance** | `56.5%` (`2.35 tok/r`) | **`57.4%`** (`2.37 tok/r`) | **+0.9 pp** (no collapse) |
| **LiveCodeBench `r13` — decode speed** | `63.9 tok/s` | `47.2 tok/s` | `-26.1%` (`+16.7%` wall-clock) |
| **Native Zig decode (code / math / tools suite)** | — | **`60.4 tok/s`** (`60–75 t/s` peak) | `+39%` vs Python MTP, `2.4×` vs Python serial |
| **GPQA-Diamond** (25 paired, 16k cap) | `20/25` (`80.0%`) | `20/25` (`80.0%`) | `0` (flat; all failures were cap hits) |

### Honest Caveats
- **Speed tax is real:** looping 12 extra MoE layers (`40 → 52`) costs `~26%` raw decode tok/s on long hard trajectories (`63.9 → 47.2 t/s` on `r13`). Because `R5-A@300` thinks **16.4% shorter** (and hits the 32k ceiling 4× less often), net wall-clock on `r13` is only **`+16.7%`** (`5,319s → 6,210s`).
- **GPQA-Diamond stayed flat (`20/25` vs `20/25`):** `R5-A@300` was SFT-trained for only 300 steps on English code, not RLVR-trained on general science. It does not hurt GPQA, and it cuts rambling/caps on hard coding, but big pass@1 jumps on general QA will wait for longer-trained / RLVR loop adapters — which will drop right into this same engine.
- **Memory overhead:** `+228 MiB/rank` GPU arena (`+310 MiB` total active memory on rank 0). The 106 GB `native-cache-r{0,1}` files are mounted `:ro` and untouched.

### 3. v1.2 (`next9-loop` + NGC `26.10` / CUDA `13.4` / Zig `0.17.1`) Speedups

![Kalibrated Loop v1.2 — Next9-Loop & NGC 26.10 Benchmarks](assets/kalibrated-loop-v1.2-card.png)

Integrating MiaAI-Lab PRs **#107 (`0052`)**, **#108 (`0053`)**, **#109 (`0054`)**, **#110 (`0055`)**, **#136 (`0070–0072`)**, **#137 (`0073–0085`)**, and **#140 (`NGC 26.10` + `Zig 0.17.1`)** on top of `next7-loop` (full A/B receipts in [`receipts/next9-20261203/next9_report.md`](receipts/next9-20261203/next9_report.md)):

| Config (`TF_DS_DEPTH=2`, warmed graphs, 5-prompt suite) | Code | Italian | Think | **Agg Sampled** | **Accept %** | Prefill 5.9k |
|---|---:|---:|---:|---:|---:|---:|
| `next7`-equiv (`T26=0, T27=0`, `26.07`) | `43.9` | `40.2` | `44.6` | `42.84 t/s` | `56.8%` | — |
| **`next9-loop` lossless** (`T26=1, T27=1, RDMA=19`, `26.07`) | `45.8` | `40.6` | `48.2` | **`44.65 t/s`** (`+4.2%`) | `59.9%` | `1,703 t/s` |
| **`next9-loop` + `0053`** (`0.88,3` + `CAP=16,2` + `BOUND=1`, `26.07`) | **`59.0`** | **`43.8`** | **`55.5`** | **`51.91 t/s`** (**+21.2%**) | **`68.2%`** | `1,703 t/s` |
| **`next9-loop` + `0053` (`26.10` + `Zig 0.17.1` + CUDA 13.4 EXL3 kit)** | `58.5` | `43.0` | `54.7` | **`51.13 t/s`** (**+19.4%**) | **`68.2%`** | **`1,951 t/s`** (**+14.6%**) |

- **Lossless (`T26_KEYED_DRAFT=1` + `T27_DEVICE_DRAW=1` + `RDMA_CPUS=19`):** `+4.2%` decode (`+8%` on thinking) with **100% bit-exact** outputs (5/5 identical SHA), zero logits GPU→CPU copy, `/snapshot` session/pool telemetry, and `0070–0072` spill restore-after-drop.
- **Opt-in `0053` (`EXPERT_PRUNE=0.88,3 EXPERT_CAP=16,2 PLACE_BOUND=1`):** verified clean on `dsv41-loop`'s `store_y=false` LoRA expert path (`+19..21%` decode, `68.2%` draft acceptance, identical 252/252 & 322/322 greedy outputs on code/IT; **lossy by design**, toggle off with `EXPERT_PRUNE=off`).
- **Fourth bug caught & fixed (`deliver()` use-after-free in `zig/src/core/lane_host.zig`):** under `0084` `/snapshot`, `deliver()` called `h.finish(job)` before removing `job` from `h.admitted`, causing a use-after-free panic in `statusFn` on concurrent readers; fixed by removing `job` before `finish()` and locking `job.started`/`job.began` publication on ARM64 (`111/111` `lane_host` tests green).
- **Depth-2 safety for `0052` (`TF_DS_PREFILL_SLICE`):** `nextSlice` / `sliceFitsCore` keep the looped core `[24, 36)` atomic inside one slice so interleaved decode rounds never overwrite loop anchor/LoRA scratch between pass 0 and pass 1 (frame kinds numbered `pass_keyed = 15`, `fill_slice = 16` to avoid colliding with `reload = 13` / `score = 14`).

---

## Architecture & Engineering Notes

### What the Zig + CUDA Port Adds (`TensorFold-next6` → `next7-loop` v1.1)
- **5 deterministic CUDA kernels** (`zig_new/dsv41_loop.cu`, compiled `--fmad=false` for `sm_121`):
  1. `dsv41_loop_anchor_mix` — per-HC-stream `rms_match` + gated low-rank (`r=128`) entry fusion (`a + tanh(gs)*(rms_match(rms(s), a) - a) + gm*(concat[rms(s), rms(a)] @ A @ B)`).
  2. `dsv41_loop_lora_gemv` / `dsv41_loop_lora_add` — FP32 rank-16 LoRA across all 8 target sites (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, `shexp_w1`, `shexp_w2`, `shexp_w3`) with TP2 column/row sharding.
  3. `dsv41_loop_silu_mul` — fused SiLU-gate for pass-1 shared expert MLP.
  4. `dsv41_loop_copy_f32` — anchor `pre_lag` save/restore across passes.
- **Native DSpark MTP compatibility:** DeepSeek-V4.1-Flash's DSpark target taps are `[37, 38, 39]` — all in the coda (`>= 36`), after the looped core (`[24, 36)`). SWA ring buffers carry `RING_EXTRA=16`, so 6-row speculative verification rolls back cleanly across both `rings` (pass 0) and `pass_rings` (pass 1).
- **NVMe KV Spill (`next7-loop` v1.1):**
  - Adds `Kind.pass_ring = 7` to `spill_state.zig` (12 core pass-1 rings, `+1,769,472` bytes to `small_bytes` at `DEPTH=2`; `DEPTH=1` layout and pinned digest `7d85b947...6873` remain byte-identical to `next6`).
  - Adds `LoopTag { mode, round, core, digest }` to `fingerprint.zig` so loop spill stores are isolated in their own namespace (`native-spill-<compat>`) and never collide with stock `DEPTH=1` spill points.
- **TP2 rank agreement:** `Model.agree()` exchanges 8 words (including loop mode, rounding mode, and adapter SHA-256 digest) so rank 0 and rank 1 refuse to boot on mismatched adapters.

### Three Bugs We Hit & Fixed Along the Way
1. **AOT `_route` kernel specialization (`shared_id = 385` → `MissingTritonVariant`):** the `/kit/aot` routing kernel is only specialized for `div16` expert counts (`384 % 16 == 0`). Padding `shared_id = ((experts.count + 15) / 16) * 16` (`400`) matches the `pe >= 0 && pe < ep.E` bounds checks in `experts.cu` and keeps `exl3_experts` running natively on pass 1 without recompiling the AOT kit.
2. **Shared-expert trellis layout (`raw` vs `strips`):** `weights.Experts` stores `shared_gate/up/down` in raw `[K/16, N/16, w16]` tile order, whereas `exl3_linear` expects `[N/128, K/16, 8, 8*bits]` strips order. Reordering all 48 shared-expert trellises once at load via `weights.strips()` into a single `~120 MiB/rank` arena block fixed a `+33%..+93%` initial NLL blowup and restored full quality.
3. **First-request NVMe restore CUDA context quirk:** on a cold boot, `Host.bind()` lazily calls `cuCtxSetCurrent` on the `lane_host` thread on the first backend vtable call (`prefill`). If the very first request after boot is an immediate NVMe disk hit, `spillReserve` hits `CUDA_ERROR_INVALID_CONTEXT (201)` and falls back to prefill. Firing a 1-token warmup request at the end of `serve-loop.sh start` binds the context before traffic arrives so even the first resumed session restores from NVMe in ~2s.

---

## Quickstart (2× NVIDIA DGX Spark)

### Option A — Use Prebuilt `sm_121` Binaries (Fastest)
1. Download the prebuilt `next7-loop` v1.1 binaries + `r5a-000300` adapter from Hugging Face:
   ```bash
   hf download GaelicThunder/DeepSeek-V4.1-Flash-1017-Kalibrated-Loop --local-dir ./kalibrated-loop
   ```
   Or pull the adapter directly from Jason Titus' official release using [`deploy/download-adapter.sh`](deploy/download-adapter.sh).
2. Stage `r5a-000300` onto both rank 0 and rank 1 (and drop page cache on GB10 unified memory after copying!).
3. Copy [`deploy/loop.env.example`](deploy/loop.env.example) to `deploy/loop.env`, fill in your node paths/IPs, and launch:
   ```bash
   ./start.sh
   ```
   Boots in **~45s** on 2× DGX Spark with `TF_DS_DEPTH=2`, DSpark MTP, and dedicated NVMe spill (`24 GiB`).

#### Start/stop interface (Mia-recipe style)

The top-level scripts mirror the Mia AI Lab two-Spark recipe, so the same habits work here:

```bash
./start.sh                 # start rank 1 then rank 0, wait for /health
./start.sh restart         # stop (saving logs) and start again
./stop.sh                  # stop both ranks, save each rank's log
./start.sh status          # health + container status
./start.sh logs            # follow rank 0's log
FOREGROUND=1 ./start.sh    # attach to rank 0's log after boot
DRY_RUN=1 ./stop.sh        # show what would stop
```

Environment variables override `deploy/loop.env`, as in the Mia recipe:
`PORT=9000 CONTEXT=262144 ./start.sh restart`. Logs go to
`~/.cache/dsv41-tensorfold/logs` (`LOG_DIR`, `LOG_KEEP`).

#### Optional launcher settings

`serve-loop.sh` reads these from `loop.env`; the defaults preserve the stock launch:

| Setting | Default | Meaning |
|---|---|---|
| `HOST` | `127.0.0.1` | listen address; set `0.0.0.0` to serve beyond this node |
| `REASONING_EFFORT` | empty | `low`/`medium`/`high`/`xhigh`; empty uses the chat template's default |
| `THINKING_BUDGET` | empty | reasoning-token cap; empty means no cap |
| `ROUND_ROWS` | empty | `16` matches the pinned kit's row kernels (upstream issue #23) |
| `DRAFTS` | `1` | `0` passes `--no-drafts` here and `--drafts 0` on rank 1 |
| `LOOP_GUARD` | empty | the prebuilt native binaries refuse `--loop-guard` |

`HEAD_TEMPLATE` and `WORKER_TEMPLATE` are mounted only when set; leave them empty if the model directory already contains `chat_template.jinja`.

### Option B — Build from Source on `TensorFold-next6`
1. Apply [`patches/tensorfold-next6-to-next7-loop.patch`](patches/tensorfold-next6-to-next7-loop.patch) on top of a `TensorFold-next6` checkout (`zig/` directory — 17 files touched, 4 new files, zero changes to `weights.py` or rank cache format):
   ```bash
   cd TensorFold-next6
   patch -p1 < /path/to/patches/tensorfold-next6-to-next7-loop.patch
   ```
2. Build `tensorfold-native`, `tf-dsv41-lanes`, and `tf-dsv41-loop-check` with your DGX Spark `sm_121` Zig + CUDA toolchain.
3. Sync `zig-out` to both ranks (both ranks must run the matching 8-word `Model.agree()` build).
4. Optional verification: generate golden fixtures with `python3 tools/gen_loop_fixtures.py` and run `tf-dsv41-loop-check` (expects `34/34 PASS`).

---

## Repository Layout

| Path | Description |
|---|---|
| [`patches/tensorfold-next6-to-next7-loop.patch`](patches/tensorfold-next6-to-next7-loop.patch) | Unified diff (`TensorFold-next6` → `next7-loop` v1.1: `TF_DS_DEPTH=2` + DSpark MTP + NVMe spill). |
| [`patches/tensorfold-next7-loop-to-next9-loop.patch`](patches/tensorfold-next7-loop-to-next9-loop.patch) | Unified diff (`next7-loop` → `next9-loop` v1.2: `0052`/`0053`/`0054`/`0055`/`0070–0085` + depth-2 slice guard + `deliver()` UAF fix). |
| [`zig_new/`](zig_new/) | Standalone copies of the 4 new Zig/CUDA files (`dsv41_loop.cu`, `loop_ops.zig`, `loop_adapter.zig`, `loop_check_main.zig`). |
| [`python_oracle/`](python_oracle/) | Patched Python TensorFold reference oracle (`loop_adapter.py`, `model.py`, `graph.py`, `engine.py`, `app.py` — zero `weights.py` changes). |
| [`start.sh`](start.sh) / [`stop.sh`](stop.sh) | Mia-recipe-style entry point (`start`, `restart`, `status`, `logs`; stop saves each rank's log). |
| [`deploy/`](deploy/) | Clean 2× DGX Spark launch scripts (`loop.env.example`, `serve-loop.sh`, `download-adapter.sh`). |
| [`scripts/`](scripts/) | Evaluation harnesses (Gate 0, NLL across 4 domains, GPQA-Diamond, MTP A/B, LiveCodeBench `r13`). |
| [`tests/`](tests/) | CPU parity tests (`test_loop_parity.py`) and eval suite unit tests (`test_eval_suite.py`). |
| [`receipts/`](receipts/) | Raw JSONL/Markdown/log benchmark outputs from our 2× DGX Spark runs. |
| [`BENCHMARK.md`](BENCHMARK.md) | Full numerical breakdown and methodology. |

---

## Credits & License

This port stands directly on the work of a remarkable open-source community — full credit to every upstream author:

- **Loop adapter weights (`R5-A@300`, 35.4M FP32) & recurrent-depth training:** **Jason Titus** ([`jasontitus/dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval), [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer), `@jasontitus`) — trained and released the `R5-A@300` checkpoint.
- **`sushi-dsv41-loop-v1` format & Zig loop reference (`sushi` PR #280):** **Beamsters** ([`beamivalice/sushi`](https://github.com/beamivalice/sushi), `@Beamsters1`).
- **TensorFold:** **Ash Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), `@ashxhart`).
- **Native Zig DeepSeek-V4.1 TP2 CUDA engine & DGX Spark optimizations:** **Bertholomus AI** ([`bertholomus/TensorFold`](https://github.com/bertholomus/TensorFold) `deepseek-v41-zig`, `@bertholomusai`) and **Blackwellboy** (`BLACKFOLD` recipe, `TF_DS_ENGRAM_LEAD`, `TF_FILL_CHUNKS`, `TF_DS_SOLO_OVERHEAD`).
- **2× DGX Spark `next6` & follow-up patch series (NVMe KV spill, CUDA graph cap, RDMA nap, draft calibration, PRs #107/#108/#109/#110/#136/#137/#140):** **MiaAI-Lab** ([`MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks), `@MiaAI_lab`) and contributors (`hecisaza`, `Takle`).
- **Python TensorFold `deepseek-v41-tp2` branch & container recipe (used by `python_oracle/`):** **JJ Eaton** (`@jayleaton`) and **Luis Catacora** (`@lucataco`).
- **Base model, EXL3 2.9 bpw Plus-Ten & Keys abliteration:** **DeepSeek-AI** (`DeepSeek-V4.1-Flash-1017`), **LibertAIDAI**, and **drowzeys** ([`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated)).
- **Discovery / spotlight:** **Ivan Fioravanti** (`@ivanfioravanti`).
- **License:** Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
