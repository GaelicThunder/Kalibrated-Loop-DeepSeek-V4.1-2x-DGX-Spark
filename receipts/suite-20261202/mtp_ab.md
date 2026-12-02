# MTP acceptance A/B — `r5a` vs `stock`

- server `http://127.0.0.1:18892` · 2026-12-02 15:33:27 · seed 42 · canary log `out/canary-requests.jsonl`

## Gate 0 MTP identity (`g0_code`, stock vs zero, T=0): **PASS**

- stock sha `ff594587d7d2a869` · zero sha `ff594587d7d2a869`
- stock: {'completion_tokens': 42, 'rounds': 8, 'drafted': 40, 'accepted': 34, 'tok_s': 78.09823706699812}
- zero: {'completion_tokens': 42, 'rounds': 8, 'drafted': 40, 'accepted': 34, 'tok_s': 80.89412218194065}

## Aggregate over 8/8 paired prompts

| metric | stock | r5a | Δ r5a vs stock |
|---|---|---|---|
| prompts (with telemetry) | 8 (8) | 8 (8) | |
| completion tokens | 3793 | 4348 | +14.6% |
| rounds | 1168 | 1321 | – |
| drafted | 5835 | 6598 | – |
| accepted | 2622 | 3024 | – |
| acceptance % | 44.9 | 45.8 | +2.0% |
| accepted / round | 2.245 | 2.289 | +2.0% |
| tokens / round | 3.245 | 3.289 | +1.4% |
| draft ms (round-weighted) | 4.02 | 4.25 | +5.7% |
| verify ms (round-weighted) | 49.86 | 79.50 | +59.5% |
| absorb ms (round-weighted) | 0.56 | 0.59 | +5.8% |
| mean decode tok/s | 67.6 | 43.5 | -35.7% |
| aggregate decode tok/s | 59.6 | 39.0 | -34.6% |
| total wall s | 69.6 | 124.1 | +78.2% |

## Per prompt

| prompt | stock tok | r5a tok | stock acc/drafted | r5a acc/drafted | stock acc % | r5a acc % | stock tok/s | r5a tok/s |
|---|---|---|---|---|---|---|---|---|
| it_prose | 600 | 600 | 303/1480 | 314/1422 | 20.5 | 22.1 | 37.8 | 25.1 |
| it_reason | 682 | 735 | 501/900 | 523/1055 | 55.7 | 49.6 | 71.4 | 41.9 |
| tool_it | 384 | 384 | 302/410 | 302/410 | 73.7 | 73.7 | 83.9 | 54.5 |
| tool_code | 245 | 270 | 187/290 | 203/330 | 64.5 | 61.5 | 73.6 | 47.4 |
| code_dijkstra | 272 | 589 | 199/365 | 431/790 | 54.5 | 54.6 | 67.5 | 44.0 |
| code_lru | 900 | 900 | 694/1025 | 686/1067 | 67.7 | 64.3 | 79.3 | 49.4 |
| en_prose_mtp | 540 | 700 | 304/1180 | 432/1339 | 25.8 | 32.3 | 41.3 | 30.7 |
| en_math_mtp | 170 | 170 | 132/185 | 133/185 | 71.4 | 71.9 | 86.0 | 54.7 |
