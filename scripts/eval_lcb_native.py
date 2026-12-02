#!/usr/bin/env python3
"""Run LiveCodeBench (`bench_data/r13.txt`) on the native Zig TensorFold-next7-loop server, one arm at a time
(stock = DEPTH=1, r5a = DEPTH=2), saving resumable JSONL and writing a paired report once both arms exist.

Uses the exact same prompt format, sampling (T=1.0, top_p=1.0, seed=42, effort=high, max_tokens=32768), and
strict + lenient grader (`bench_data/lcb_eval.py`) as `scripts/eval_canary.py`, plus captures native Zig
`tensorfold` + `speculative` telemetry per problem.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import eval_canary as ec  # noqa: E402

ARMS = ("stock", "r5a")


def run_arm(a) -> int:
    lcb = ec.load_lcb(a.lcb_eval)
    items = ec.load_problems(a.problems, a.ids)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_f = out / "r13_results.jsonl"
    done = {(r["question_id"], r["arm"]) for r in ec.read_jsonl(res_f) if not r.get("error")}
    client = ec.Client(a.server, timeout=a.timeout, retries=a.retries, retry_wait=a.retry_wait)

    errors = 0
    arm = a.arm
    print(f"=== Native Zig LCB r13 arm={arm} ({len(items)} problems) on {a.server} ===", flush=True)
    for k, it in enumerate(items):
        qid = it["question_id"]
        if (qid, arm) in done:
            print(f"[r13] {qid:<10} {arm:<5} SKIP (already done) [{k + 1}/{len(items)}]", flush=True)
            continue
        body = {
            "messages": [{"role": "user", "content": lcb.build_lcb_prompt(it)}],
            "max_tokens": int(a.max_tokens),
            "temperature": float(a.temperature),
            "top_p": float(a.top_p),
            "seed": int(a.seed),
            "reasoning_effort": a.effort,
            "stream": False,
        }
        try:
            resp, wall = client.chat(body)
        except Exception as e:  # noqa: BLE001
            errors += 1
            ec.append_jsonl(res_f, {"question_id": qid, "arm": arm, "error": repr(e)[:1000], "t": time.strftime("%F %T")})
            print(f"[r13] {qid:<10} {arm:<5} ERROR {repr(e)[:200]} [{k + 1}/{len(items)}]", flush=True)
            continue

        m = ec.split_message(resp)
        code = lcb.extract_code(m["raw_content"], thinking=False)
        passed = bool(lcb.grade_livecodebench(it, code))
        passed_len, len_src = lcb.lenient_pass(it, m["raw_content"], m["reasoning"], passed)
        ct = m["usage"].get("completion_tokens")
        rt, rt_src = ec.reasoning_tokens(m)
        tf = resp.get("tensorfold") or {}
        spec = resp.get("speculative") or {}
        dec_tps = tf.get("tokens_per_second")
        wall_tps = round(ct / wall, 2) if isinstance(ct, int) and wall > 0 else None
        row = {
            "question_id": qid,
            "arm": arm,
            "difficulty": it.get("difficulty"),
            "platform": it.get("platform"),
            "passed": passed,
            "passed_lenient": bool(passed_len),
            "lenient_source": len_src,
            "finish_reason": m["finish_reason"],
            "cap_hit": m["finish_reason"] == "length",
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "reasoning_tokens_src": rt_src,
            "reasoning_chars": len(m["reasoning"]),
            "wall_s": round(wall, 2),
            "wall_tok_s": wall_tps,
            "decode_tok_s": round(dec_tps, 2) if isinstance(dec_tps, (int, float)) else None,
            "prefill_s": tf.get("prefill_seconds"),
            "rounds": spec.get("rounds"),
            "drafted": spec.get("drafted"),
            "accepted": spec.get("accepted"),
            "acceptance_rate": spec.get("acceptance_rate"),
            "tokens_per_round": spec.get("tokens_per_round"),
            "empty_answer": not m["content"],
            "content": m["raw_content"],
            "reasoning_tail": m["reasoning"][-ec.REASONING_TAIL:],
            "error": None,
            "t": time.strftime("%F %T"),
        }
        ec.append_jsonl(res_f, row)
        acc_str = f"acc={100*row['acceptance_rate']:.1f}%" if isinstance(row["acceptance_rate"], (int, float)) else ""
        tps_str = f"{row['decode_tok_s']:.1f}t/s" if isinstance(row["decode_tok_s"], (int, float)) else f"{wall_tps}t/s"
        print(f"[r13] {qid:<10} {arm:<5} pass={str(passed):<5} len={str(bool(passed_len)):<5} ct={ct} rt={rt} "
              f"{tps_str} {acc_str} {m['finish_reason']} {wall:.0f}s [{k + 1}/{len(items)}]", flush=True)

    write_report(out, [it["question_id"] for it in items])
    return 3 if errors else 0


def _mean(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    return sum(v) / len(v) if v else None


def write_report(out: Path, ids: list[str]) -> dict:
    rows = [r for r in ec.read_jsonl(out / "r13_results.jsonl") if not r.get("error")]
    last = {(r["question_id"], r["arm"]): r for r in rows}
    want = set(ids)
    last = {k: v for k, v in last.items() if k[0] in want}

    arms_s = {}
    for arm in ARMS:
        rs = [last[(q, arm)] for q in ids if (q, arm) in last]
        n = len(rs)
        tot_d = sum(r.get("drafted") or 0 for r in rs)
        tot_a = sum(r.get("accepted") or 0 for r in rs)
        tot_r = sum(r.get("rounds") or 0 for r in rs)
        arms_s[arm] = {
            "n": n,
            "passed": sum(bool(r["passed"]) for r in rs),
            "pass@1": sum(bool(r["passed"]) for r in rs) / n if n else None,
            "lenient": sum(bool(r["passed_lenient"]) for r in rs),
            "cap_hits": sum(bool(r["cap_hit"]) for r in rs),
            "empty": sum(bool(r["empty_answer"]) for r in rs),
            "mean_ct": _mean([r.get("completion_tokens") for r in rs]),
            "mean_rt": _mean([r.get("reasoning_tokens") for r in rs]),
            "tot_rt": sum(r.get("reasoning_tokens") or 0 for r in rs),
            "mean_decode_tps": _mean([r.get("decode_tok_s") for r in rs]),
            "mean_wall_tps": _mean([r.get("wall_tok_s") for r in rs]),
            "tot_wall_s": round(sum(r.get("wall_s") or 0.0 for r in rs), 1),
            "acceptance_pct": 100.0 * tot_a / tot_d if tot_d else None,
            "tokens_per_round": (tot_a + tot_r) / tot_r if tot_r else None,
        }

    paired = [q for q in ids if (q, "stock") in last and (q, "r5a") in last]
    c = {"n": len(paired), "both_pass": 0, "stock_only": 0, "r5a_only": 0, "both_fail": 0,
         "lenient_both": 0, "lenient_stock_only": 0, "lenient_r5a_only": 0, "lenient_both_fail": 0}
    for q in paired:
        s, r = bool(last[(q, "stock")]["passed"]), bool(last[(q, "r5a")]["passed"])
        c["both_pass" if s and r else "stock_only" if s else "r5a_only" if r else "both_fail"] += 1
        sl, rl = bool(last[(q, "stock")]["passed_lenient"]), bool(last[(q, "r5a")]["passed_lenient"])
        c["lenient_both" if sl and rl else "lenient_stock_only" if sl else "lenient_r5a_only" if rl else "lenient_both_fail"] += 1
    c["net_delta"] = c["r5a_only"] - c["stock_only"]
    c["lenient_net_delta"] = c["lenient_r5a_only"] - c["lenient_stock_only"]
    if paired:
        srt = sum(last[(q, "stock")].get("reasoning_tokens") or 0 for q in paired)
        rrt = sum(last[(q, "r5a")].get("reasoning_tokens") or 0 for q in paired)
        sw = sum(last[(q, "stock")].get("wall_s") or 0.0 for q in paired)
        rw = sum(last[(q, "r5a")].get("wall_s") or 0.0 for q in paired)
        stps = _mean([last[(q, "stock")].get("decode_tok_s") for q in paired])
        rtps = _mean([last[(q, "r5a")].get("decode_tok_s") for q in paired])
        c["think_delta_pct"] = ec._pct(rrt, srt)
        c["wall_delta_pct"] = ec._pct(rw, sw)
        c["decode_tps_delta_pct"] = ec._pct(rtps, stps)

    summary = {"generated": time.strftime("%F %T"), "arms": arms_s, "paired": c}
    (out / "r13_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    f = ec._f
    L = [
        "# LiveCodeBench `r13` (13 hard) — Native Zig `next7-loop` (`r5a` vs `stock`)",
        "",
        f"- generated {summary['generated']} · T=1.0 · top_p=1.0 · effort=high · max_tokens=32768 · DSpark ON",
        "",
        "| arm | n | pass@1 | lenient | cap hits | mean rt | mean decode t/s | acc % | tok/round | total wall s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        s = arms_s[arm]
        L.append(
            f"| {arm} | {s['n']} | {s['passed']}/{s['n']} ({f(s['pass@1'], '{:.2f}')}) | {s['lenient']}/{s['n']} | "
            f"{s['cap_hits']} | {f(s['mean_rt'], '{:.0f}')} | {f(s['mean_decode_tps'], '{:.1f}')} | "
            f"{f(s['acceptance_pct'], '{:.1f}')} | {f(s['tokens_per_round'], '{:.2f}')} | {s['tot_wall_s']:.0f} |"
        )
    L += [
        "",
        f"## Paired contingency ({c['n']}/{len(ids)} problems)",
        "",
        "| metric | both pass | stock only | r5a only | both fail | net (r5a - stock) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| strict | {c['both_pass']} | {c['stock_only']} | {c['r5a_only']} | {c['both_fail']} | {c['net_delta']:+d} |",
        f"| lenient | {c['lenient_both']} | {c['lenient_stock_only']} | {c['lenient_r5a_only']} | {c['lenient_both_fail']} | {c['lenient_net_delta']:+d} |",
        "",
        f"- Thinking tokens Δ: **{f(c.get('think_delta_pct'), '{:+.1f}%')}** · Decode tok/s Δ: **{f(c.get('decode_tps_delta_pct'), '{:+.1f}%')}** · Wall-clock Δ: **{f(c.get('wall_delta_pct'), '{:+.1f}%')}**",
        "",
        "## Per problem",
        "",
        "| problem | stock | r5a | stock rt | r5a rt | stock t/s | r5a t/s | stock s | r5a s | stock finish | r5a finish |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for q in ids:
        s, r = last.get((q, "stock")), last.get((q, "r5a"))
        def mark(x):
            if not x: return "–"
            return "✔" if x["passed"] else ("(~✔)" if x["passed_lenient"] else "✘")
        L.append(
            f"| {q} | {mark(s)} | {mark(r)} | {(s or {}).get('reasoning_tokens', '–')} | {(r or {}).get('reasoning_tokens', '–')} | "
            f"{f((s or {}).get('decode_tok_s'), '{:.1f}')} | {f((r or {}).get('decode_tok_s'), '{:.1f}')} | "
            f"{f((s or {}).get('wall_s'), '{:.0f}')} | {f((r or {}).get('wall_s'), '{:.0f}')} | "
            f"{(s or {}).get('finish_reason', '–')} | {(r or {}).get('finish_reason', '–')} |"
        )
    L.append("")
    md = "\n".join(L)
    (out / "r13_report.md").write_text(md)
    print("\n" + md, flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:18893")
    ap.add_argument("--arm", choices=list(ARMS) + ["report"], required=True)
    ap.add_argument("--problems", default=str(ROOT / "bench_data" / "problems_lcb_canary.jsonl"))
    ap.add_argument("--ids", default=str(ROOT / "bench_data" / "r13.txt"))
    ap.add_argument("--lcb-eval", default=None)
    ap.add_argument("--out", default="out/r13-native")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--retry-wait", type=float, default=5.0)
    a = ap.parse_args()
    if a.arm == "report":
        items = ec.load_problems(a.problems, a.ids)
        write_report(Path(a.out), [it["question_id"] for it in items])
        return 0
    return run_arm(a)


if __name__ == "__main__":
    raise SystemExit(main())
