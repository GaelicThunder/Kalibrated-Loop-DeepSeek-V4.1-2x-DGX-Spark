# DeepSeek-V4.1 loop canary — R5-A@300 (`r5a`) vs `stock`

- server `http://127.0.0.1:8888` · generated 2026-12-02 14:09:07 · seed 42 · effort `high`

## Gate 0 — identity (`zero` == `stock`) and adapter liveness

| check | prompt | result | detail |
|---|---|---|---|
| text stock==zero | g0_code | PASS | identical (557 chars) |
| nll stock==zero | g0_code | PASS | /dNLL/=0.00e+00 (n=61) top5 same |
| text stock==zero | g0_it | PASS | identical (542 chars) |
| nll stock==zero | g0_it | PASS | /dNLL/=0.00e+00 (n=60) top5 same |
| text stock==zero | g0_math | PASS | identical (363 chars) |
| nll stock==zero | g0_math | PASS | /dNLL/=0.00e+00 (n=67) top5 same |
| r5a live | g0_code | PASS | non-empty reply (differs vs stock), NLL 4.0459 vs stock 4.1023 (d=-5.65e-02) |

**Gate 0: PASS** (2026-12-02 12:17:39)

## Teacher-forced NLL by domain (target spans, token-weighted)

| domain | seqs | tokens | stock NLL | r5a NLL | ΔNLL | Δ% | flag |
|---|---|---|---|---|---|---|---|
| code | 3 | 1606 | 0.5344 | 0.4948 | -0.0397 | -7.43% | better |
| italian | 3 | 1524 | 0.9005 | 0.8274 | -0.0731 | -8.12% | better |
| hermes_tools | 3 | 576 | 0.5402 | 0.4759 | -0.0643 | -11.90% | better |

<details><summary>per sequence</summary>

| id | stock | r5a | Δ |
|---|---|---|---|
| code_intervals | 0.5012 | 0.4713 | -0.0299 |
| code_tokenbucket | 0.3889 | 0.3537 | -0.0352 |
| code_cpp_overflow | 0.8364 | 0.7778 | -0.0586 |
| it_pompa_calore | 0.7773 | 0.7127 | -0.0646 |
| it_porto_trieste | 1.0064 | 0.9329 | -0.0736 |
| it_mail_ritardo | 0.9280 | 0.8437 | -0.0843 |
| hermes_parallel_it | 0.5690 | 0.4667 | -0.1023 |
| hermes_nested_event | 0.2936 | 0.2564 | -0.0372 |
| hermes_followup_it | 0.8423 | 0.7788 | -0.0636 |

</details>

## LiveCodeBench `smoke4` — paired, temperature 1.0, max_tokens 32768

| arm | n | pass@1 | lenient | mean completion tok | mean reasoning tok | mean tok/s | cap hits | empty |
|---|---|---|---|---|---|---|---|---|
| stock | 4 | 4/4 (1.00) | 4 | 25828 | 25177 | 35.8 | 0 | 0 |
| r5a | 4 | 4/4 (1.00) | 4 | 22730 | 22157 | 25.4 | 0 | 0 |

Thinking-token delta r5a vs stock: **-12.0%** · tok/s delta: **-29.0%** · pass delta: **+0**

| problem | stock | r5a | stock tok | r5a tok | stock finish | r5a finish |
|---|---|---|---|---|---|---|
| arc190_d | ✔ | ✔ | 30193 | 17433 | stop | stop |
| arc196_b | ✔ | ✔ | 19895 | 15898 | stop | stop |
| arc193_b | ✔ | ✔ | 28071 | 29998 | stop | stop |
| 3674 | ✔ | ✔ | 25154 | 27591 | stop | stop |

## Italian & tool probes — paired

| probe | arm | ok | finish | tokens | tok/s | detail |
|---|---|---|---|---|---|---|
| it_prose | stock | ✔ | length | 600 | 35.0 | nonempty=ok, italian=ok, not_degenerate=ok |
| it_prose | r5a | ✔ | length | 600 | 25.3 | nonempty=ok, italian=ok, not_degenerate=ok |
| it_reason | stock | ✔ | stop | 682 | 35.2 | nonempty=ok, italian=ok, not_degenerate=ok, expect=ok |
| it_reason | r5a | ✔ | stop | 663 | 25.6 | nonempty=ok, italian=ok, not_degenerate=ok, expect=ok |
| tool_it | stock | ✔ | tool_calls | 384 | 33.3 | crea_evento_calendario ok (1 call(s)) |
| tool_it | r5a | ✔ | tool_calls | 384 | 24.5 | crea_evento_calendario ok (1 call(s)) |
| tool_code | stock | ✔ | tool_calls | 245 | 31.6 | edit_file ok (1 call(s)) |
| tool_code | r5a | ✔ | tool_calls | 342 | 23.8 | edit_file ok (1 call(s)) |

## CANARY VERDICT

**GO for extended A/B or native port**

- all gates passed
