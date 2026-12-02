# Kalibrated Loop — Benchmark Receipts (2026-12-02)

All runs below were executed on the same **2× NVIDIA DGX Spark (GB10, 128 GB unified memory per node, ConnectX-7 RoCE MTU 9000)** pair serving **DeepSeek-V4.1-Flash-1017** (`Plus-Ten EXL3 2.9 bpw + Keys wo_b L10–35` abliteration) with the **`R5-A@300`** loop adapter (`sushi-dsv41-loop-v1`, 35.4M FP32 params, core `L24–35` ×2, coda `L36–39`, rank-16 LoRAs on 8 sites).

Raw files are committed verbatim under [`receipts/`](receipts/).

---

## 1. Kernel & Mathematical Parity

| Check | Scope | Result | Receipt |
|---|---|---|---|
| Python CPU parity (`pytest`) | `test_loop_parity.py` + `test_eval_suite.py` | **75/75 PASS** | `tests/` |
| GPU kernel check (`tf-dsv41-loop-check`) | 5 `sm_121` `--fmad=false` CUDA kernels vs Python oracle | **34/34 PASS** (`0–1 ulp` / bitwise) | [`receipts/suite-20261202/loop-check.log`](receipts/suite-20261202/loop-check.log) |
| Python Gate 0 (`zero` vs `stock`, serial & MTP `d=5`) | NLL + greedy token SHA-256 + DSpark counters | **7/7 PASS** (`\|ΔNLL\| = 0.00e+00`, exact SHA-256 `ff594587d7d2a869`) | [`receipts/canary-20261202/gate0.json`](receipts/canary-20261202/gate0.json) |
| Native Zig Gate 0 (`DEPTH=2 LOOP_ZERO=1` vs `DEPTH=1`) | 4 NLL probes + 8 MTP generation prompts (`PARALLEL=4, CTX=1M`) | **100% bit-exact** (`\|ΔNLL\| = 0.00e+00`, identical token SHA-256 & draft counts) | [`receipts/suite-20261202/comparison.txt`](receipts/suite-20261202/comparison.txt) |
| Host unit tests (`next7-loop` v1.1 NVMe spill) | `spill_state`, `fingerprint`, `loop_adapter`, `dsv41` | **552/554 PASS** (1 skipped, 1 expected Docker-root `chmod 000` mutant) | — |
| Live NVMe KV Spill write → restart → restore | 10,220-tok prompt (`8,192` tok + 12 `pass_ring` planes) | **Bit-exact** (`7.29 MB/rank`, `0` CRC/size errors, `2.03s` vs `5.79s` cold, SHA-256 `d4eae95fdb8d3f27`) | live verified 2026-12-02 |

---

## 2. Teacher-Forced NLL Across 4 Domains (12/12 Improved)

| Domain | Sequences | Tokens | Stock NLL | `R5-A@300` NLL | Delta | Receipt |
|---|---:|---:|---:|---:|---:|---|
| Code | 3 | 1,606 | `0.5344` | **`0.4948`** | **-7.43%** | [`canary-report.md`](receipts/canary-20261202/canary-report.md) |
| Italian | 3 | 1,524 | `0.9005` | **`0.8274`** | **-8.12%** | [`canary-report.md`](receipts/canary-20261202/canary-report.md) |
| English (non-code) | 3 | — | `1.7204` | **`1.5767`** | **-8.35%** | [`en_extra.json`](receipts/suite-20261202/en_extra.json) |
| Hermes tool calls | 3 | 576 | `0.5402` | **`0.4759`** | **-11.90%** | [`canary-report.md`](receipts/canary-20261202/canary-report.md) |

All 12 sequences improved individually (0 regressions), confirming strong zero-shot transfer of an English-code MXFP4 adapter to EXL3 2.9 bpw + Keys, Italian prose, and structured tool calling.

---

## 3. LiveCodeBench v6 `r13` (13 Hard Problems — Native Zig `next7-loop` TP2 + DSpark MTP)

Settings: `T=1.0, top_p=0.95, top_k=20, max_tokens=32768`, thinking enabled, DSpark MTP ON, `PARALLEL=4, CONTEXT=1M`. Full per-problem report in [`receipts/r13-native-20261202/r13_report.md`](receipts/r13-native-20261202/r13_report.md).

| Metric | Stock (`DEPTH=1`) | Kalibrated Loop (`DEPTH=2`, `R5-A@300`) | Delta |
|---|---:|---:|---:|
| **Strict pass@1** | `9/13` (`69.2%`) | `9/13` (`69.2%`) | `+0` (`both=8, stock_only=1 [abc397_f], r5a_only=1 [arc192_e], both_fail=3`) |
| **Lenient pass@1** | `9/13` (`69.2%`) | **`10/13` (`76.9%`)** | **`+1`** (`both=9, stock_only=0, r5a_only=1 [arc192_e]`) |
| **32k max-token cap hits** | `4` | **`1`** | **`-75%` (`4 → 1`)** |
| **Mean reasoning tokens** | `25,468` | **`21,295`** | **`-16.4%`** |
| **Total rounds** | `143,867` | `121,086` | `-15.8%` |
| **DSpark acceptance rate** | `56.5%` (`2.35 tok/r`) | **`57.4%` (`2.37 tok/r`)** | **`+0.9 pp`** |
| **Mean decode speed** | `63.9 tok/s` | `47.2 tok/s` | `-26.1%` |
| **Total wall-clock (all 13)** | `5,319 s` | `6,210 s` | `+16.7%` |

Note: on `abc397_f`, `R5-A@300` produced the correct passing Python solution inside its final response without closing a markdown fence cleanly (counted as lenient pass, strict miss).

---

## 4. GPQA-Diamond & LiveCodeBench `smoke4` & MTP A/B

- **GPQA-Diamond (25 paired questions, Python MTP `d=5`, 16k token cap):**
  - `stock`: **20/25 (`80.0%`)** vs `r5a`: **20/25 (`80.0%`)** (`both=19, stock_only=1, r5a_only=1, both_fail=4`).
  - Zero wrong final letters when completed — all 10 failures across both arms were 16k cap hits. Receipt: [`receipts/suite-20261202/gpqa_results.jsonl`](receipts/suite-20261202/gpqa_results.jsonl).
- **LiveCodeBench `smoke4` (4 hard problems, serial Python baseline):**
  - `stock`: `4/4` vs `r5a`: `4/4`; thinking tokens `100,709 → 88,629` (**-12.0%**); decode `35.8 → 25.4 t/s`. Receipt: [`receipts/canary-20261202/smoke4_results.jsonl`](receipts/canary-20261202/smoke4_results.jsonl).
- **Python MTP A/B (`d=5`):**
  - `stock`: `44.9%` acc (`3.245 tok/r`, `67.6 t/s`) vs `r5a`: **`45.8%` acc (`3.289 tok/r`, `43.5 t/s` = `1.71×` vs serial)**. Receipt: [`receipts/suite-20261202/mtp_ab.md`](receipts/suite-20261202/mtp_ab.md).
- **Native Zig 8-prompt suite (`code / math / IT / Hermes tools`):**
  - Mean decode **`60.4 tok/s`** (`60–75 tok/s` on coding/math/tools), **4/4 NLL improved**, **8/8 clean generations**, `+39%` faster than Python MTP and `2.4×` faster than Python serial. Receipt: [`receipts/suite-20261202/comparison.txt`](receipts/suite-20261202/comparison.txt).
