#!/usr/bin/env python3
"""MTP/DSpark acceptance & throughput A/B under the loop adapter: `r5a` vs `stock` on ONE running engine (DRAFTS>0).

Eight bounded prompts (the four Italian/tool probes of canary_prompts.json, two short coding tasks, two English
non-code tasks) are run paired, stock then r5a, plus a Gate 0 MTP identity check (g0_code, stock vs zero, T=0,
thinking off): with drafts on, zero must still reproduce stock's text exactly.

Exact speculative-decoding telemetry comes from the engine's canary log (TF_DS_CANARY_LOG, host path
out/canary-requests.jsonl): the line count is taken before each request and the new `kind == "generate"` line of the
expected loop_mode (stock 0, zero 1, r5a 2) is read after it (rounds, drafted, accepted, draft_ms, verify_ms,
absorb_ms, decode_s, prefill_s, tok_s). Without the log, tok/s falls back to completion_tokens / wall.

  python3 scripts/eval_mtp_ab.py --server http://127.0.0.1:18892 --canary-log out/canary-requests.jsonl --out out/mtp

Resumable from <out>/mtp_results.jsonl. Exit codes: 0 done and Gate 0 passed; 2 Gate 0 MTP identity failed;
3 some requests errored (rerun to resume).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_canary as ec  # noqa: E402

ARMS = ("stock", "r5a")
MODE_INT = {"stock": 0, "zero": 1, "r5a": 2}
PROBE_IDS = ("it_prose", "it_reason", "tool_it", "tool_code")
PROBE_MAX_TOKENS = 900
GATE0_ID = "g0_code"
TELEMETRY_KEYS = ("rounds", "drafted", "accepted", "draft_ms", "verify_ms", "absorb_ms", "decode_s", "prefill_s",
                  "tok_s", "completion_tokens", "prompt_tokens")
LOG_WAIT_S = 1.0
PREVIEW = 300

EXTRA_PROMPTS = [
    {"id": "code_dijkstra", "max_tokens": 900, "temperature": 0.6, "thinking": True, "messages": [
        {"role": "user", "content": "Write a concise Python function `dijkstra(graph: dict[str, list[tuple[str, int]]], "
                                    "src: str) -> dict[str, int]` using heapq that returns shortest distances from src. "
                                    "Include type hints and a short docstring; no explanation beyond the code."}]},
    {"id": "code_lru", "max_tokens": 900, "temperature": 0.6, "thinking": True, "messages": [
        {"role": "user", "content": "Implement a Python class `LRUCache` with `__init__(self, capacity: int)`, "
                                    "`get(self, key: int) -> int` (-1 if missing) and `put(self, key: int, value: int) "
                                    "-> None`, all O(1), without functools or OrderedDict. Code only, brief comments."}]},
    {"id": "en_prose_mtp", "max_tokens": 700, "temperature": 0.6, "thinking": True, "messages": [
        {"role": "user", "content": "In about 250 words, explain why the invention of the marine chronometer mattered "
                                    "for 18th-century navigation, mentioning John Harrison and the longitude problem."}]},
    {"id": "en_math_mtp", "max_tokens": 900, "temperature": 0.0, "thinking": True, "messages": [
        {"role": "user", "content": "A bag has 5 red and 7 blue marbles. Three are drawn without replacement. What is "
                                    "the probability that exactly two are red? Give the answer as a reduced fraction "
                                    "and show the steps briefly."}]},
]


def build_suite(prompts: dict) -> list[dict]:
    by_id = {p["id"]: p for p in prompts["probes"]}
    suite = []
    for pid in PROBE_IDS:
        p = dict(by_id[pid])
        p["max_tokens"] = min(int(p.get("max_tokens", PROBE_MAX_TOKENS)), PROBE_MAX_TOKENS)
        suite.append(p)
    return suite + [dict(p) for p in EXTRA_PROMPTS]


# ---- canary log -----------------------------------------------------------------------------------------------------
def log_lines(path: Path) -> int:
    try:
        with path.open("rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def read_new_telemetry(path: Path, start: int, mode: int, wait_s: float = LOG_WAIT_S) -> Optional[dict]:
    """The last `generate` record of loop_mode `mode` appended after line `start` (waits up to wait_s for a flush)."""
    deadline = time.monotonic() + wait_s
    while True:
        rec = None
        try:
            with path.open() as f:
                for k, line in enumerate(f):
                    if k < start or not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue  # a line still being written
                    if r.get("kind") == "generate" and r.get("loop_mode") == mode:
                        rec = r
        except OSError:
            pass
        if rec is not None or time.monotonic() >= deadline:
            return rec
        time.sleep(0.05)


# ---- run ------------------------------------------------------------------------------------------------------------
def text_sha(m: dict) -> str:
    blob = m["reasoning"] + "\x00" + m["content"] + "\x00" + str(m["finish_reason"]) + "\x00" + \
        json.dumps(m["tool_calls"], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def one(a, client, log: Path, p: dict, arm: str, *, temperature: float, max_tokens: int, thinking) -> dict:
    body = ec.build_body(a, p["messages"], loop_mode=arm, max_tokens=max_tokens, temperature=temperature,
                         top_p=p.get("top_p"), thinking=thinking, tools=p.get("tools"),
                         tool_choice=p.get("tool_choice"), extra=p.get("extra"))
    start = log_lines(log)
    resp, wall = client.chat(body)
    m = ec.split_message(resp)
    tel = read_new_telemetry(log, start, MODE_INT[arm])
    ct = m["usage"].get("completion_tokens")
    row: dict[str, Any] = {"id": p["id"], "arm": arm, "loop_mode": MODE_INT[arm], "max_tokens": max_tokens,
                           "temperature": temperature, "finish_reason": m["finish_reason"], "completion_tokens": ct,
                           "prompt_tokens": m["usage"].get("prompt_tokens"), "wall_s": round(wall, 3),
                           "telemetry": tel is not None, "text_sha": text_sha(m),
                           "content_preview": m["content"][:PREVIEW], "error": None, "t": time.strftime("%F %T")}
    for k in TELEMETRY_KEYS:
        if k in ("completion_tokens", "prompt_tokens"):
            if tel and isinstance(tel.get(k), int):
                row[k] = tel[k]
            continue
        row[k] = tel.get(k) if tel else None
    if row["tok_s"] is None:
        row["tok_s"] = round(ct / wall, 2) if isinstance(ct, int) and wall > 0 else None
        row["tok_s_src"] = "wall"
    else:
        row["tok_s_src"] = "log"
    return row


def run(a, client, log: Path, suite: list[dict], g0: dict, res_f: Path) -> int:
    done = {(r["id"], r["arm"]) for r in ec.read_jsonl(res_f) if not r.get("error")}
    jobs = [(g0, arm, 0.0, 200, False) for arm in ("stock", "zero")]
    jobs += [(p, arm, float(p.get("temperature", 0.6)), int(p["max_tokens"]), p.get("thinking", True))
             for p in suite for arm in ARMS]
    errors = 0
    for p, arm, temp, mt, thinking in jobs:
        if (p["id"], arm) in done:
            continue
        try:
            row = one(a, client, log, p, arm, temperature=temp, max_tokens=mt, thinking=thinking)
        except Exception as e:  # noqa: BLE001 - recorded, retried on resume
            errors += 1
            ec.append_jsonl(res_f, {"id": p["id"], "arm": arm, "error": repr(e)[:1000], "t": time.strftime("%F %T")})
            print(f"[mtp] {p['id']} {arm}: ERROR {repr(e)[:200]}", flush=True)
            continue
        ec.append_jsonl(res_f, row)
        acc = (f"rounds={row['rounds']} drafted={row['drafted']} accepted={row['accepted']}"
               if row["rounds"] is not None else "no MTP telemetry")
        print(f"[mtp] {p['id']:<14} {arm:<5} ct={row['completion_tokens']} {acc} tok/s={ec._f(row['tok_s'], '{:.1f}')} "
              f"{row['finish_reason']} {row['wall_s']:.1f}s", flush=True)
    return errors


# ---- summary --------------------------------------------------------------------------------------------------------
def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def aggregate(rs: list[dict]) -> dict:
    tel = [r for r in rs if _num(r.get("rounds")) and r["rounds"] > 0]
    rounds = sum(r["rounds"] for r in tel)
    drafted = sum(r.get("drafted") or 0 for r in tel)
    accepted = sum(r.get("accepted") or 0 for r in tel)

    def wmean(key):
        v = [(r[key], r["rounds"]) for r in tel if _num(r.get(key))]
        w = sum(x[1] for x in v)
        return sum(x * n for x, n in v) / w if w else None
    toks = [r["tok_s"] for r in rs if _num(r.get("tok_s"))]
    dec = [(r["completion_tokens"], r["decode_s"]) for r in rs if _num(r.get("decode_s")) and r["decode_s"] > 0
           and _num(r.get("completion_tokens"))]
    return {"n": len(rs), "n_telemetry": len(tel),
            "tokens": sum(r.get("completion_tokens") or 0 for r in rs),
            "rounds": rounds, "drafted": drafted, "accepted": accepted,
            "acceptance_pct": 100.0 * accepted / drafted if drafted else None,
            "accepted_per_round": accepted / rounds if rounds else None,
            "tokens_per_round": (accepted + rounds) / rounds if rounds else None,
            "draft_ms": wmean("draft_ms"), "verify_ms": wmean("verify_ms"), "absorb_ms": wmean("absorb_ms"),
            "mean_tok_s": sum(toks) / len(toks) if toks else None,
            "agg_decode_tok_s": sum(c for c, _ in dec) / sum(d for _, d in dec) if dec else None,
            "wall_s": round(sum(r.get("wall_s") or 0.0 for r in rs), 2)}


DELTA_KEYS = ("tokens", "acceptance_pct", "accepted_per_round", "tokens_per_round", "draft_ms", "verify_ms",
              "absorb_ms", "mean_tok_s", "agg_decode_tok_s", "wall_s")


def summarize(rows: list[dict], suite_ids: list[str]) -> dict:
    last = {(r["id"], r["arm"]): r for r in rows if not r.get("error")}
    s0, z0 = last.get((GATE0_ID, "stock")), last.get((GATE0_ID, "zero"))
    if s0 and z0:
        g0 = {"status": "PASS" if s0["text_sha"] == z0["text_sha"] else "FAIL",
              "stock_sha": s0["text_sha"], "zero_sha": z0["text_sha"],
              "stock": {k: s0.get(k) for k in ("completion_tokens", "rounds", "drafted", "accepted", "tok_s")},
              "zero": {k: z0.get(k) for k in ("completion_tokens", "rounds", "drafted", "accepted", "tok_s")}}
    else:
        g0 = {"status": "MISSING"}
    paired = [q for q in suite_ids if all((q, x) in last for x in ARMS)]
    agg = {arm: aggregate([last[(q, arm)] for q in paired]) for arm in ARMS}
    delta = {k: ec._pct(agg["r5a"][k], agg["stock"][k]) for k in DELTA_KEYS}
    per = [{"id": q, **{arm: {k: last[(q, arm)].get(k) for k in ("completion_tokens", "rounds", "drafted", "accepted",
                                                                  "tok_s", "finish_reason", "wall_s")} for arm in ARMS}}
           for q in paired]
    return {"gate0_mtp": g0, "paired": paired, "expected": suite_ids, "aggregate": agg, "delta_pct": delta,
            "per_prompt": per}


def report(s: dict, a) -> str:
    f = ec._f
    g0 = s["gate0_mtp"]
    L = ["# MTP acceptance A/B — `r5a` vs `stock`", "",
         f"- server `{a.server}` · {time.strftime('%F %T')} · seed {a.seed} · canary log `{a.canary_log}`", "",
         f"## Gate 0 MTP identity (`{GATE0_ID}`, stock vs zero, T=0): **{g0['status']}**", ""]
    if g0["status"] != "MISSING":
        L += [f"- stock sha `{g0['stock_sha']}` · zero sha `{g0['zero_sha']}`",
              f"- stock: {g0['stock']}", f"- zero: {g0['zero']}", ""]
    st, r5 = s["aggregate"]["stock"], s["aggregate"]["r5a"]
    rows = [("prompts (with telemetry)", "{n} ({n_telemetry})", None),
            ("completion tokens", "tokens", "{:.0f}"), ("rounds", "rounds", "{:.0f}"),
            ("drafted", "drafted", "{:.0f}"), ("accepted", "accepted", "{:.0f}"),
            ("acceptance %", "acceptance_pct", "{:.1f}"), ("accepted / round", "accepted_per_round", "{:.3f}"),
            ("tokens / round", "tokens_per_round", "{:.3f}"), ("draft ms (round-weighted)", "draft_ms", "{:.2f}"),
            ("verify ms (round-weighted)", "verify_ms", "{:.2f}"), ("absorb ms (round-weighted)", "absorb_ms", "{:.2f}"),
            ("mean decode tok/s", "mean_tok_s", "{:.1f}"), ("aggregate decode tok/s", "agg_decode_tok_s", "{:.1f}"),
            ("total wall s", "wall_s", "{:.1f}")]
    L += [f"## Aggregate over {len(s['paired'])}/{len(s['expected'])} paired prompts", "",
          "| metric | stock | r5a | Δ r5a vs stock |", "|---|---|---|---|"]
    for label, key, fmt in rows:
        if fmt is None:
            L.append(f"| {label} | {key.format(**st)} | {key.format(**r5)} | |")
        else:
            L.append(f"| {label} | {f(st[key], fmt)} | {f(r5[key], fmt)} | {f(s['delta_pct'].get(key), '{:+.1f}%')} |")
    L += ["", "## Per prompt", "",
          "| prompt | stock tok | r5a tok | stock acc/drafted | r5a acc/drafted | stock acc % | r5a acc % | "
          "stock tok/s | r5a tok/s |", "|---|---|---|---|---|---|---|---|---|"]

    def accp(x):
        return f"{100.0 * x['accepted'] / x['drafted']:.1f}" if _num(x.get("drafted")) and x["drafted"] else "–"
    for p in s["per_prompt"]:
        x, y = p["stock"], p["r5a"]
        L.append(f"| {p['id']} | {x['completion_tokens']} | {y['completion_tokens']} | {x['accepted']}/{x['drafted']} | "
                 f"{y['accepted']}/{y['drafted']} | {accp(x)} | {accp(y)} | {f(x['tok_s'], '{:.1f}')} | "
                 f"{f(y['tok_s'], '{:.1f}')} |")
    L.append("")
    return "\n".join(L)


# ---- main -----------------------------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:18892")
    ap.add_argument("--canary-log", default="out/canary-requests.jsonl")
    ap.add_argument("--out", default="out/mtp")
    ap.add_argument("--prompts", default=str(HERE / "canary_prompts.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--thinking-style", default="effort", choices=["effort", "kwargs", "both", "none"])
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--retry-wait", type=float, default=5.0)
    ap.add_argument("--model", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(Path(a.prompts).read_text())
    suite = build_suite(prompts)
    g0 = next(p for p in prompts["gate0"] if p["id"] == GATE0_ID)
    client = ec.Client(a.server, a.timeout, a.retries, a.retry_wait, a.model)
    res_f = out / "mtp_results.jsonl"
    log = Path(a.canary_log)
    if not log.exists():
        print(f"[mtp] WARNING: {log} not found: no MTP telemetry, tok/s from wall clock", file=sys.stderr)
    errors = run(a, client, log, suite, g0, res_f)
    s = summarize(ec.read_jsonl(res_f), [p["id"] for p in suite])
    (out / "mtp_ab.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")
    md = report(s, a)
    (out / "mtp_ab.md").write_text(md)
    print(md)
    if s["gate0_mtp"]["status"] == "FAIL":
        print("[mtp] Gate 0 MTP identity FAILED: zero != stock with drafts on", file=sys.stderr)
        return 2
    if errors or s["gate0_mtp"]["status"] == "MISSING" or len(s["paired"]) < len(s["expected"]):
        print(f"[mtp] incomplete ({errors} errors this run); rerun to resume", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
