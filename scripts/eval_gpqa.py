#!/usr/bin/env python3
"""GPQA-Diamond (40-question stratified subset) paired A/B: R5-A@300 (`r5a`) against `stock` on ONE running engine.

Each question is asked under `stock`, then `r5a` (temperature 0.6, top_p 0.95, seed, reasoning_effort). The final
letter is extracted deterministically from the visible answer (never from the reasoning, never guessed): a reply cut
off while still thinking counts as `unparsed` (wrong). Fully resumable from <out>/gpqa_results.jsonl; errored rows
are retried on the next run.

  python3 scripts/eval_gpqa.py --server http://127.0.0.1:18892 --out out/gpqa
  python3 scripts/eval_gpqa.py --build-dataset          # (re)build bench_data/gpqa_diamond_40.jsonl from the HF cache

Exit codes: 0 every requested (id, arm) completed without error; 3 some requests errored (rerun to resume).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import eval_canary as ec  # noqa: E402

ARMS = ("stock", "r5a")
LETTERS = ("A", "B", "C", "D")
DEFAULT_DATASET = ROOT / "bench_data" / "gpqa_diamond_40.jsonl"
PER_LETTER = 10
PREVIEW = 400

INSTRUCTION = ("Think carefully step by step, then conclude your response with a final line in the exact format: "
               "Final Answer: X (where X is A, B, C, or D).")

_RX_FINAL = re.compile(
    r"(?i:Final Answer:)\s*(?:\*\*)?\s*(?:\(([A-Da-d])\)|([A-D])(?=$|[\s\.\,\)\:\;\!\?\*]))(?:\*\*)?"
)
_RX_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*([A-D])\s*\}?\s*\}")
_RX_ANSWER = re.compile(
    r"(?i:(?:the\s+)?(?:correct\s+)?answer\s*(?:is|:))\s*(?:\*\*)?\s*\(?([A-D])\)?(?:\*\*)?(?=$|[\s\.\,\)\:\;\!\?\*])"
)
_RX_LINE = re.compile(r"^\s*(?:\*\*)?\(?([A-D])\)?(?:\*\*)?[\.\)]?\s*$")


# ---- dataset --------------------------------------------------------------------------------------------------------
def has_options(question: str) -> bool:
    return all(re.search(rf"(?m)^{L}\.\s", question) for L in LETTERS)


def build_dataset(path: Path, seed: int = 42) -> list[dict]:
    """10 questions per gold letter from fingertap/GPQA-Diamond (test, 198), chosen and ordered by Random(seed)."""
    from datasets import load_dataset  # only needed here
    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    rng = random.Random(seed)
    by_letter: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(ds):
        if r["answer"] in LETTERS and has_options(r["question"]):
            by_letter[r["answer"]].append(i)
    picks = []
    for L in LETTERS:
        picks += rng.sample(sorted(by_letter[L]), PER_LETTER)
    rng.shuffle(picks)
    rows = [{"id": f"gpqa_{k:02d}", "orig_idx": i, "question": ds[i]["question"].strip(), "answer": ds[i]["answer"]}
            for k, i in enumerate(picks)]
    validate_dataset(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def validate_dataset(rows: list[dict]) -> None:
    for r in rows:
        if not r.get("question") or not has_options(r["question"]) or r.get("answer") not in LETTERS:
            raise ValueError(f"bad GPQA row {r.get('id')}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate ids in GPQA dataset")


def load_dataset_rows(path: Path, limit: int = 0) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    validate_dataset(rows)
    return rows[:limit] if limit and limit > 0 else rows


def build_prompt(question: str) -> str:
    return ("Answer the following multiple-choice question. Exactly one option is correct.\n\n"
            f"{question.strip()}\n\n{INSTRUCTION}")


# ---- answer extraction ----------------------------------------------------------------------------------------------
def extract_choice(content: str, reasoning: str = "") -> tuple[Optional[str], str]:
    """(letter, source) from the visible answer only; (None, "unparsed") when absent. `reasoning` is deliberately not
    searched: a reply that hit the cap mid-thought has no committed answer."""
    text = (content or "").strip()
    if not text:
        return None, "unparsed"
    for name, rx in (("final_answer", _RX_FINAL), ("boxed", _RX_BOXED), ("answer_is", _RX_ANSWER)):
        found = rx.findall(text)
        if found:
            last = found[-1]
            letter = next((g for g in last if g), "") if isinstance(last, tuple) else last
            if letter:
                return letter.upper(), name
    lines = [x for x in text.splitlines() if x.strip()]
    if lines:
        m = _RX_LINE.match(lines[-1])
        if m:
            return m.group(1).upper(), "last_line"
    return None, "unparsed"


# ---- run ------------------------------------------------------------------------------------------------------------
def completed(rows: list[dict]) -> set[tuple[str, str]]:
    return {(r["id"], r["arm"]) for r in rows if not r.get("error")}


def run(a, client, items: list[dict], res_f: Path) -> int:
    done = completed(ec.read_jsonl(res_f))
    errors = 0
    for k, it in enumerate(items):
        for arm in ARMS:
            if (it["id"], arm) in done:
                continue
            body = ec.build_body(a, [{"role": "user", "content": build_prompt(it["question"])}], loop_mode=arm,
                                 max_tokens=a.max_tokens, temperature=a.temperature, top_p=a.top_p, thinking=True)
            base = {"id": it["id"], "orig_idx": it.get("orig_idx"), "arm": arm, "gold": it["answer"]}
            try:
                resp, wall = client.chat(body)
                m = ec.split_message(resp)
            except Exception as e:  # noqa: BLE001 - recorded, retried on resume
                errors += 1
                ec.append_jsonl(res_f, {**base, "pred": None, "match_source": None, "correct": False,
                                        "finish_reason": None, "prompt_tokens": None, "completion_tokens": None,
                                        "reasoning_tokens": None, "wall_s": None, "tok_s": None,
                                        "content_preview": "", "error": repr(e)[:1000], "t": time.strftime("%F %T")})
                print(f"[gpqa] {it['id']} {arm}: ERROR {repr(e)[:200]}", flush=True)
                continue
            pred, src = extract_choice(m["content"], m["reasoning"])
            u = m["usage"]
            ct = u.get("completion_tokens")
            rt, _ = ec.reasoning_tokens(m)
            row = {**base, "pred": pred, "match_source": src, "correct": pred == it["answer"],
                   "finish_reason": m["finish_reason"], "prompt_tokens": u.get("prompt_tokens"),
                   "completion_tokens": ct, "reasoning_tokens": rt, "wall_s": round(wall, 3),
                   "tok_s": round(ct / wall, 2) if isinstance(ct, int) and wall > 0 else None,
                   "content_preview": m["content"][-PREVIEW:], "error": None, "t": time.strftime("%F %T")}
            ec.append_jsonl(res_f, row)
            print(f"[gpqa] {it['id']} {arm:<5} gold={it['answer']} pred={pred} ({src}) ct={ct} rt={rt} "
                  f"{m['finish_reason']} {wall:.0f}s [{k + 1}/{len(items)}]", flush=True)
    return errors


# ---- summary --------------------------------------------------------------------------------------------------------
def _mean(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return sum(v) / len(v) if v else None


def summarize(rows: list[dict], ids: Optional[list[str]] = None) -> dict:
    last: dict[tuple[str, str], dict] = {}
    for r in rows:
        if not r.get("error"):
            last[(r["id"], r["arm"])] = r
    if ids is not None:
        want = set(ids)
        last = {k: v for k, v in last.items() if k[0] in want}
    order = ids if ids is not None else list(dict.fromkeys(k[0] for k in last))
    arms = {}
    for arm in ARMS:
        rs = [last[(q, arm)] for q in order if (q, arm) in last]
        n = len(rs)
        arms[arm] = {"n": n, "correct": sum(bool(r["correct"]) for r in rs),
                     "pass@1": sum(bool(r["correct"]) for r in rs) / n if n else None,
                     "unparsed": sum(r["pred"] is None for r in rs),
                     "cap_hits": sum(r.get("finish_reason") == "length" for r in rs),
                     "mean_ct": _mean([r.get("completion_tokens") for r in rs]),
                     "mean_rt": _mean([r.get("reasoning_tokens") for r in rs]),
                     "mean_tok_s": _mean([r.get("tok_s") for r in rs]),
                     "total_wall_s": round(sum(r.get("wall_s") or 0.0 for r in rs), 2)}
    paired = [q for q in order if all((q, x) in last for x in ARMS)]
    c = {"n": len(paired), "both_pass": 0, "stock_only": 0, "r5a_only": 0, "both_fail": 0}
    for q in paired:
        s, r = bool(last[(q, "stock")]["correct"]), bool(last[(q, "r5a")]["correct"])
        c["both_pass" if s and r else "stock_only" if s else "r5a_only" if r else "both_fail"] += 1
    c["net_delta"] = c["r5a_only"] - c["stock_only"]
    prt = {arm: _mean([last[(q, arm)].get("reasoning_tokens") for q in paired]) for arm in ARMS}
    pts = {arm: _mean([last[(q, arm)].get("tok_s") for q in paired]) for arm in ARMS}
    c["think_delta_pct"] = ec._pct(prt["r5a"], prt["stock"])
    c["tok_s_delta_pct"] = ec._pct(pts["r5a"], pts["stock"])
    per_q = [{"id": q, "gold": last[(q, ARMS[0])]["gold"] if (q, ARMS[0]) in last else last[(q, ARMS[1])]["gold"],
              **{arm: ({k: last[(q, arm)].get(k) for k in ("pred", "match_source", "correct", "finish_reason",
                                                            "completion_tokens", "reasoning_tokens", "wall_s")}
                       if (q, arm) in last else None) for arm in ARMS}}
             for q in order if any((q, x) in last for x in ARMS)]
    return {"arms": arms, "paired": c, "per_question": per_q, "expected": len(order)}


def report(summary: dict, a) -> str:
    f = ec._f
    L = ["# GPQA-Diamond 40 — `r5a` vs `stock` (paired)", "",
         f"- server `{a.server}` · {time.strftime('%F %T')} · T={a.temperature} top_p={a.top_p} "
         f"max_tokens={a.max_tokens} effort `{a.effort}` seed {a.seed}", "",
         "| arm | n | correct | pass@1 | unparsed | cap hits | mean ct | mean rt | mean tok/s | total wall s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        s = summary["arms"][arm]
        L.append(f"| {arm} | {s['n']} | {s['correct']} | {f(s['pass@1'], '{:.3f}')} | {s['unparsed']} | "
                 f"{s['cap_hits']} | {f(s['mean_ct'], '{:.0f}')} | {f(s['mean_rt'], '{:.0f}')} | "
                 f"{f(s['mean_tok_s'], '{:.1f}')} | {s['total_wall_s']:.0f} |")
    c = summary["paired"]
    L += ["", f"## Paired contingency ({c['n']} questions answered by both arms)", "",
          "| both pass | stock only | r5a only | both fail | net (r5a − stock) | thinking Δ | tok/s Δ |",
          "|---|---|---|---|---|---|---|",
          f"| {c['both_pass']} | {c['stock_only']} | {c['r5a_only']} | {c['both_fail']} | {c['net_delta']:+d} | "
          f"{f(c['think_delta_pct'], '{:+.1f}%')} | {f(c['tok_s_delta_pct'], '{:+.1f}%')} |", "",
          "## Per question", "", "| id | gold | stock | r5a | stock rt | r5a rt | stock finish | r5a finish |",
          "|---|---|---|---|---|---|---|---|"]

    def cell(x):
        return "–" if x is None else f"{x['pred'] or '∅'} {'✔' if x['correct'] else '✘'}"
    for q in summary["per_question"]:
        s, r = q["stock"], q["r5a"]
        L.append(f"| {q['id']} | {q['gold']} | {cell(s)} | {cell(r)} | {(s or {}).get('reasoning_tokens', '–')} | "
                 f"{(r or {}).get('reasoning_tokens', '–')} | {(s or {}).get('finish_reason', '–')} | "
                 f"{(r or {}).get('finish_reason', '–')} |")
    L.append("")
    return "\n".join(L)


# ---- main -----------------------------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:18892")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out", default="out/gpqa")
    ap.add_argument("--limit", type=int, default=0, help="first N questions (0 = all)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--thinking-style", default="effort", choices=["effort", "kwargs", "both", "none"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--retry-wait", type=float, default=5.0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--build-dataset", action="store_true", help="rebuild --dataset from the HF cache and exit")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.build_dataset:
        rows = build_dataset(Path(a.dataset), a.seed)
        print(f"wrote {len(rows)} rows to {a.dataset}")
        return 0
    items = load_dataset_rows(Path(a.dataset), a.limit)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_f = out / "gpqa_results.jsonl"
    client = ec.Client(a.server, a.timeout, a.retries, a.retry_wait, a.model)
    run(a, client, items, res_f)
    ids = [it["id"] for it in items]
    rows = ec.read_jsonl(res_f)
    summary = summarize(rows, ids)
    (out / "gpqa_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    md = report(summary, a)
    (out / "gpqa_report.md").write_text(md)
    print(md)
    missing = [(q, arm) for q in ids for arm in ARMS if (q, arm) not in completed(rows)]
    if missing:
        print(f"{len(missing)} (id, arm) not completed (see errors in {res_f}); rerun to resume", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
