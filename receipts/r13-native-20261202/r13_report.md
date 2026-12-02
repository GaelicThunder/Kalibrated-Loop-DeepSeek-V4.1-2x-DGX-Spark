# LiveCodeBench `r13` (13 hard) — Native Zig `next7-loop` (`r5a` vs `stock`)

- generated 2026-12-02 21:50:01 · T=1.0 · top_p=1.0 · effort=high · max_tokens=32768 · DSpark ON

| arm | n | pass@1 | lenient | cap hits | mean rt | mean decode t/s | acc % | tok/round | total wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stock | 13 | 9/13 (0.69) | 9/13 | 4 | 25468 | 63.9 | 56.5 | 2.35 | 5319 |
| r5a | 13 | 9/13 (0.69) | 10/13 | 1 | 21295 | 47.2 | 57.4 | 2.37 | 6210 |

## Paired contingency (13/13 problems)

| metric | both pass | stock only | r5a only | both fail | net (r5a - stock) |
|---|---:|---:|---:|---:|---:|
| strict | 8 | 1 | 1 | 3 | +0 |
| lenient | 9 | 0 | 1 | 3 | +1 |

- Thinking tokens Δ: **-16.4%** · Decode tok/s Δ: **-26.1%** · Wall-clock Δ: **+16.7%**

## Per problem

| problem | stock | r5a | stock rt | r5a rt | stock t/s | r5a t/s | stock s | r5a s | stock finish | r5a finish |
|---|---|---|---|---|---|---|---|---|---|---|
| 3701 | ✔ | ✔ | 13246 | 12485 | 63.9 | 44.7 | 221 | 296 | stop | stop |
| 3770 | ✔ | ✔ | 24346 | 27626 | 63.2 | 44.8 | 401 | 636 | stop | stop |
| abc389_g | ✘ | ✘ | 32768 | 26051 | 60.7 | 44.7 | 540 | 617 | length | stop |
| abc390_g | ✔ | ✔ | 12041 | 8016 | 68.3 | 53.2 | 190 | 166 | stop | stop |
| abc392_g | ✘ | ✘ | 32768 | 12876 | 72.5 | 58.9 | 453 | 248 | length | stop |
| abc394_g | ✔ | ✔ | 23342 | 17535 | 62.0 | 47.5 | 396 | 394 | stop | stop |
| abc397_f | ✔ | (~✔) | 28500 | 30588 | 65.3 | 49.5 | 452 | 619 | stop | stop |
| arc192_e | ✘ | ✔ | 32768 | 23197 | 63.7 | 46.6 | 515 | 516 | length | stop |
| arc194_b | ✔ | ✔ | 29773 | 28972 | 63.4 | 44.8 | 473 | 653 | stop | stop |
| arc194_e | ✘ | ✘ | 32768 | 32768 | 61.0 | 42.8 | 538 | 767 | length | length |
| abc388_f | ✔ | ✔ | 22603 | 19467 | 58.5 | 43.2 | 396 | 464 | stop | stop |
| abc397_g | ✔ | ✔ | 18092 | 14509 | 64.0 | 46.8 | 298 | 328 | stop | stop |
| arc193_a | ✔ | ✔ | 28070 | 22740 | 64.3 | 46.5 | 448 | 507 | stop | stop |
