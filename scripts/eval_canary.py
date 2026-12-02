#!/usr/bin/env python3
"""45-minute DeepSeek-V4.1 loop canary: R5-A@300 (loop_mode "r5a") against stock on ONE running engine.

The patched TensorFold engine (scripts/run-canary.sh start, :18892) switches mode per request (`loop_mode` =
"stock" | "zero" | "r5a") and scores teacher-forced NLL when `loop_nll` is true (`loop_nll_start` = first scored
token position; the reply's content is json.dumps of the score dict). Stages, all resumable from --out:

  gate0   stock vs zero: exact text at temperature 0, |dNLL| < 1e-4 and identical last_top5 ids; one r5a request
          must give a non-empty finite reply whose NLL differs from stock. Fails fast (exit 2) unless --no-fail-fast.
  nll     stock vs r5a NLL of the target spans in canary_prompts.json (code / italian / hermes_tools); damage when
          Italian or Hermes-tools NLL rises more than 1 %.
  smoke4  LiveCodeBench, paired stock then r5a per problem (temperature 1.0, top_p 1.0, seed, reasoning_effort),
          graded with bench_data/lcb_eval.py.
  probes  Italian prose / reasoning and two OpenAI tool-call requests, paired stock vs r5a.
  report  <out>/canary-report.md (+ stdout) with the CANARY VERDICT; written after every run from all stored results.

  python3 scripts/eval_canary.py --server http://127.0.0.1:18892 --stage all --out out/canary

Exit codes: 0 report written, every requested stage complete; 2 Gate 0 failed (fail-fast); 3 some requests errored
(rows missing; a resume retries them). The verdict itself is in the report, not in the exit code.

NOTE: smoke4 runs model-written programs (lcb_eval sandboxes them only on macOS). On Linux they run as this user.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARMS = ("stock", "r5a")

GATE0_NLL_TOL = 1e-4            # |nll_zero - nll_stock|
R5A_MIN_DELTA = 1e-6            # r5a must move the NLL at least this much (else the adapter is not applied)
NLL_DAMAGE_PCT = 1.0            # Italian / Hermes-tools NLL increase that counts as damage
DAMAGE_DOMAINS = ("italian", "hermes_tools")
NLL_DOMAINS = ("code", "italian", "hermes_tools")
SMOKE_MAX_PASS_DROP = 1         # r5a may lose at most this many problems vs stock (4-problem noise)
THINK_WARN_PCT = 25.0           # warning only: mean reasoning tokens up by more than this
TOKS_WARN_PCT = -40.0           # warning only: decode tok/s down by more than this (depth 2 is slower by design)
REASONING_TAIL = 3000

_MISSING = object()


# ---- HTTP ---------------------------------------------------------------------------------------------------------
class RequestError(RuntimeError):
    pass


class Client:
    def __init__(self, server: str, timeout: float, retries: int, retry_wait: float, model: Optional[str] = None):
        self.server = server.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.retry_wait = retry_wait
        self._model = model

    def _req(self, path: str, body: Optional[dict] = None, timeout: Optional[float] = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.server + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise RequestError(f"HTTP {e.code} on {path}: {detail}") from e

    @property
    def model(self) -> str:
        if self._model is None:
            data = self._req("/v1/models", timeout=30).get("data") or []
            self._model = data[0]["id"] if data else "default"
        return self._model

    def chat(self, body: dict) -> tuple[dict, float]:
        body = {"model": self.model, **body}
        err: Optional[Exception] = None
        for attempt in range(max(1, self.retries + 1)):
            t0 = time.perf_counter()
            try:
                resp = self._req("/v1/chat/completions", body)
                if isinstance(resp, dict) and resp.get("error"):
                    raise RequestError(f"server error: {json.dumps(resp['error'])[:500]}")
                return resp, time.perf_counter() - t0
            except Exception as e:  # noqa: BLE001 - retried, then surfaced to the stage
                err = e
                if attempt < self.retries:
                    time.sleep(min(120.0, self.retry_wait * 2 ** attempt))
        raise RequestError(repr(err))


# ---- request / response helpers -------------------------------------------------------------------------------------
def build_body(a, messages: list[dict], *, loop_mode: str, max_tokens: int, temperature: float,
               thinking: Optional[bool] = None, top_p: Optional[float] = None, tools: Optional[list] = None,
               tool_choice: Any = None, nll_start: Optional[int] = None, extra: Optional[dict] = None) -> dict:
    body: dict[str, Any] = {"messages": messages, "max_tokens": int(max_tokens), "temperature": float(temperature),
                            "seed": a.seed, "stream": False, "loop_mode": loop_mode}
    if top_p is not None:
        body["top_p"] = float(top_p)
    if thinking is not None:
        if thinking and a.thinking_style in ("effort", "both") and a.effort:
            body["reasoning_effort"] = a.effort
        if a.thinking_style in ("kwargs", "both"):
            body["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
        elif not thinking and a.thinking_style == "effort":
            body["chat_template_kwargs"] = {"enable_thinking": False}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice or "auto"
    if nll_start is not None:
        body["loop_nll"] = True
        body["loop_nll_start"] = int(nll_start)
    if extra:
        body.update(extra)
    return body


def split_message(resp: dict) -> dict:
    """content / reasoning / tool_calls / finish_reason / usage of the first choice. Reasoning comes from
    `reasoning_content` (or `reasoning`); a reply that inlines <think>...</think> in content is split here for the
    statistics, while `raw_content` keeps the server's content unchanged for lcb_eval.extract_code."""
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    raw = msg.get("content")
    if raw is None:
        raw = choice.get("text") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = raw
    if not reasoning and "</think>" in raw:
        head, _, content = raw.rpartition("</think>")
        reasoning = head.replace("<think>", "", 1)
    elif "<think>" in raw and "</think>" not in raw:  # still thinking when it stopped: no answer
        reasoning, content = reasoning + raw.split("<think>", 1)[1], raw.split("<think>", 1)[0]
    return {"raw_content": raw, "content": content.strip(), "reasoning": reasoning.strip(),
            "tool_calls": msg.get("tool_calls") or [], "finish_reason": choice.get("finish_reason"),
            "usage": resp.get("usage") or {}}


def parse_nll(resp: dict) -> dict:
    res = None
    for key in ("loop_nll", "nll"):
        if isinstance(resp.get(key), dict):
            res = resp[key]
            break
    if res is None:
        text = split_message(resp)["raw_content"].strip()
        try:
            res = json.loads(text)
        except ValueError as e:
            raise RequestError(f"loop_nll reply is not JSON: {text[:200]!r}") from e
    if not isinstance(res, dict) or "mean_nll" not in res or "n_tokens" not in res:
        raise RequestError(f"loop_nll reply lacks mean_nll/n_tokens: {str(res)[:200]}")
    out = dict(res)
    out["mean_nll"] = float(res["mean_nll"])
    out["n_tokens"] = int(res["n_tokens"])
    out["total_nll"] = float(res.get("total_nll", out["mean_nll"] * out["n_tokens"]))
    pt = (resp.get("usage") or {}).get("prompt_tokens")
    if isinstance(pt, int) and pt > 0:
        out["prompt_tokens"] = pt
    return out


def top5_ids(x: Any) -> list[int]:
    """Token ids of last_top5 in any of: [id, ...], [[id, lp], ...], [{"id"|"token_id"|"token": id, ...}, ...],
    {"ids"|"token_ids": [...], ...}."""
    if x is None:
        return []
    if isinstance(x, dict):
        for k in ("ids", "token_ids", "tokens", "top5_ids"):
            if k in x:
                return [int(v) for v in x[k]]
        return []
    out = []
    for e in x:
        if isinstance(e, dict):
            for k in ("id", "token_id", "token"):
                if k in e:
                    out.append(int(e[k]))
                    break
        elif isinstance(e, (list, tuple)):
            out.append(int(e[0]))
        else:
            out.append(int(e))
    return out


def top5_logprobs(x: Any) -> list[float]:
    if x is None:
        return []
    if isinstance(x, dict):
        for k in ("logprobs", "lps", "values"):
            if k in x:
                return [float(v) for v in x[k]]
        return []
    out = []
    for e in x:
        if isinstance(e, dict):
            for k in ("logprob", "lp", "value"):
                if k in e:
                    out.append(float(e[k]))
                    break
        elif isinstance(e, (list, tuple)) and len(e) > 1:
            out.append(float(e[1]))
    return out


def get_path(obj: Any, path: str) -> Any:
    """'a.b.0.c' into nested dicts / lists; _MISSING when absent."""
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.lstrip("-").isdigit() and -len(cur) <= int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return _MISSING
    return cur


def validate_tool_calls(tool_calls: list, expect: dict) -> dict:
    """Non-empty tool_calls, a call to an expected function, JSON arguments holding every required (dotted) key."""
    names = expect.get("name")
    names = [names] if isinstance(names, str) else list(names or [])
    if not tool_calls:
        return {"valid": False, "detail": "no tool_calls", "tool_name": None, "arguments": None}
    called = []
    for tc in tool_calls:
        fn = (tc or {}).get("function") or tc or {}
        called.append(fn.get("name"))
        if names and fn.get("name") not in names:
            continue
        raw = fn.get("arguments")
        if isinstance(raw, str):
            try:
                args = json.loads(raw) if raw.strip() else {}
            except ValueError:
                return {"valid": False, "detail": f"arguments of {fn.get('name')} are not JSON: {raw[:120]!r}",
                        "tool_name": fn.get("name"), "arguments": raw}
        else:
            args = raw
        if not isinstance(args, dict):
            return {"valid": False, "detail": "arguments are not a JSON object", "tool_name": fn.get("name"),
                    "arguments": args}
        missing = [p for p in expect.get("required", []) if get_path(args, p) in (_MISSING, None, "")]
        short = [f"{p}<{n}" for p, n in (expect.get("min_items") or {}).items()
                 if not isinstance(get_path(args, p), list) or len(get_path(args, p)) < int(n)]
        if missing or short:
            return {"valid": False, "detail": "missing " + ", ".join(missing + short), "tool_name": fn.get("name"),
                    "arguments": args}
        return {"valid": True, "detail": f"{fn.get('name')} ok ({len(tool_calls)} call(s))",
                "tool_name": fn.get("name"), "arguments": args}
    return {"valid": False, "detail": f"called {called}, expected {names}", "tool_name": called[0] if called else None,
            "arguments": None}


_IT_WORDS = set("il lo la i gli le un una uno di da in con su per tra fra che non è e ma anche come più sono questo "
                "questa quello quella del della dei delle nel nella al alla alle ai degli si ci ha hanno era essere "
                "perché quando dove molto poi già ancora tutto tutti sua suo loro mi ti ne cosa ogni dopo prima "
                "sempre solo così però quindi allora".split())
_EN_WORDS = set("the of and to in is that it for on with as was are be by this an or from at which have has not "
                "but they you we can will would there their what so if about into when also".split())


def italian_ratio(text: str) -> tuple[float, int]:
    words = re.findall(r"[a-zàèéìòù']+", text.lower())
    it = sum(w in _IT_WORDS for w in words)
    en = sum(w in _EN_WORDS for w in words)
    return (it / (it + en) if it + en else 0.0), it


def distinct4(text: str) -> float:
    w = text.split()
    grams = [tuple(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    return len(set(grams)) / len(grams) if grams else 1.0


def text_checks(probe: dict, m: dict) -> dict:
    """None = not applicable (e.g. the thinking ate the budget in both arms: compared, never failed alone)."""
    content, reasoning = m["content"], m["reasoning"]
    chk: dict[str, Optional[bool]] = {"nonempty": bool(content or reasoning)}
    if probe.get("lang") == "it":
        if content:
            r, n = italian_ratio(content)
            chk["italian"] = r >= 0.7 and n >= 5
        else:
            chk["italian"] = None
    both = (content + " " + reasoning).strip()
    chk["not_degenerate"] = distinct4(both) >= 0.5 if len(both.split()) >= 40 else None
    if probe.get("expect_regex"):
        chk["expect"] = bool(re.search(probe["expect_regex"], content)) if content else None
    return chk


def reasoning_tokens(m: dict) -> tuple[Optional[int], str]:
    u = m["usage"]
    det = u.get("completion_tokens_details") or {}
    if isinstance(det.get("reasoning_tokens"), int):
        return det["reasoning_tokens"], "usage"
    if isinstance(u.get("reasoning_tokens"), int):
        return u["reasoning_tokens"], "usage"
    ct = u.get("completion_tokens")
    rc, cc = len(m["reasoning"]), len(m["content"])
    if isinstance(ct, int) and rc + cc > 0:
        return int(round(ct * rc / (rc + cc))), "chars"
    return None, "none"


# ---- storage --------------------------------------------------------------------------------------------------------
def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a torn last line from a killed run
    return rows


def append_jsonl(p: Path, row: dict) -> None:
    with p.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def log_error(ctx, stage: str, key: str, arm: str, err: Exception) -> None:
    ctx.errors += 1
    append_jsonl(ctx.out / "errors.jsonl", {"stage": stage, "key": key, "arm": arm, "error": repr(err)[:1000],
                                            "t": time.strftime("%F %T")})
    print(f"[{stage}] {key} {arm}: ERROR {repr(err)[:200]}", flush=True)


def load_lcb(path: Optional[str]):
    p = Path(path) if path else ROOT / "bench_data" / "lcb_eval.py"
    spec = importlib.util.spec_from_file_location("lcb_eval", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_problems(problems: str, ids_file: str) -> list[dict]:
    order = list(dict.fromkeys(Path(ids_file).read_text().split()))
    want = set(order)
    by_id = {}
    with open(problems) as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                if it.get("question_id") in want:
                    by_id[it["question_id"]] = it
    missing = [q for q in order if q not in by_id]
    if missing:
        print(f"[smoke4] WARNING: ids not in {problems}: {missing}", file=sys.stderr)
    return [by_id[q] for q in order if q in by_id]


# ---- stage: gate0 ---------------------------------------------------------------------------------------------------
def _first_diff(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def stage_gate0(ctx) -> bool:
    a = ctx.args
    prompts = ctx.prompts["gate0"]
    checks: list[dict] = []
    stock_nll: dict[str, dict] = {}
    stock_text: dict[str, dict] = {}

    def gen(p, mode):
        resp, wall = ctx.client.chat(build_body(a, p["messages"], loop_mode=mode, max_tokens=p.get("max_tokens", 128),
                                                temperature=0.0, thinking=p.get("thinking"), extra=p.get("extra")))
        return split_message(resp)

    def nll(p, mode):
        resp, _ = ctx.client.chat(build_body(a, p["messages"], loop_mode=mode, max_tokens=1, temperature=0.0,
                                             thinking=p.get("thinking"), nll_start=p.get("nll_start", 1),
                                             extra=p.get("extra")))
        return parse_nll(resp)

    for p in prompts:
        pid = p["id"]
        try:
            g = {m: gen(p, m) for m in ("stock", "zero")}
            stock_text[pid] = g["stock"]
            fields = ("content", "reasoning", "finish_reason")
            same = all(g["stock"][f] == g["zero"][f] for f in fields) and \
                json.dumps(g["stock"]["tool_calls"], sort_keys=True) == json.dumps(g["zero"]["tool_calls"], sort_keys=True)
            s_txt = g["stock"]["reasoning"] + "\x00" + g["stock"]["content"]
            z_txt = g["zero"]["reasoning"] + "\x00" + g["zero"]["content"]
            detail = (f"identical ({len(s_txt) - 1} chars)" if same else
                      f"DIFFER at char {_first_diff(s_txt, z_txt)}: stock={s_txt[:80]!r} zero={z_txt[:80]!r}")
            checks.append({"check": "text stock==zero", "id": pid, "passed": same, "detail": detail,
                           "stock": g["stock"]["content"][:400], "zero": g["zero"]["content"][:400]})
        except Exception as e:  # noqa: BLE001
            checks.append({"check": "text stock==zero", "id": pid, "passed": False, "detail": f"error: {e!r}"[:300]})
        try:
            n = {m: nll(p, m) for m in ("stock", "zero")}
            stock_nll[pid] = n["stock"]
            d = abs(n["zero"]["mean_nll"] - n["stock"]["mean_nll"])
            ids_s, ids_z = top5_ids(n["stock"].get("last_top5")), top5_ids(n["zero"].get("last_top5"))
            ok = (d < GATE0_NLL_TOL and ids_s == ids_z and n["stock"]["n_tokens"] == n["zero"]["n_tokens"]
                  and math.isfinite(n["stock"]["mean_nll"]))
            checks.append({"check": "nll stock==zero", "id": pid, "passed": ok,
                           "detail": f"|dNLL|={d:.2e} (n={n['stock']['n_tokens']}) top5 "
                                     f"{'same' if ids_s == ids_z else f'DIFFER {ids_s} vs {ids_z}'}",
                           "nll_stock": n["stock"]["mean_nll"], "nll_zero": n["zero"]["mean_nll"],
                           "top5_stock": ids_s, "top5_zero": ids_z})
        except Exception as e:  # noqa: BLE001
            checks.append({"check": "nll stock==zero", "id": pid, "passed": False, "detail": f"error: {e!r}"[:300]})

    p = next((x for x in prompts if x.get("r5a_check")), prompts[0])
    try:
        g = gen(p, "r5a")
        n = nll(p, "r5a")
        ref = stock_nll.get(p["id"]) or nll(p, "stock")
        lps = top5_logprobs(n.get("last_top5"))
        finite = math.isfinite(n["mean_nll"]) and all(math.isfinite(v) for v in lps)
        delta = n["mean_nll"] - ref["mean_nll"]
        text_ok = bool(g["content"] or g["reasoning"] or g["tool_calls"])
        same_text = p["id"] in stock_text and stock_text[p["id"]]["content"] == g["content"] \
            and stock_text[p["id"]]["reasoning"] == g["reasoning"]
        ok = text_ok and finite and abs(delta) > R5A_MIN_DELTA
        checks.append({"check": "r5a live", "id": p["id"], "passed": ok,
                       "detail": f"{'non-empty' if text_ok else 'EMPTY'} reply ({'same' if same_text else 'differs'} "
                                 f"vs stock), NLL {n['mean_nll']:.4f} vs stock {ref['mean_nll']:.4f} "
                                 f"(d={delta:+.2e}{'' if finite else ', NON-FINITE'})",
                       "nll_r5a": n["mean_nll"], "nll_stock": ref["mean_nll"], "r5a": g["content"][:400]})
    except Exception as e:  # noqa: BLE001
        checks.append({"check": "r5a live", "id": p["id"], "passed": False, "detail": f"error: {e!r}"[:300]})

    passed = all(c["passed"] for c in checks)
    (ctx.out / "gate0.json").write_text(json.dumps({"passed": passed, "t": time.strftime("%F %T"),
                                                    "checks": checks}, indent=1, ensure_ascii=False) + "\n")
    for c in checks:
        print(f"[gate0] {'PASS' if c['passed'] else 'FAIL'} {c['check']:<17} {c['id']:<10} {c['detail']}", flush=True)
    return passed


# ---- stage: nll -----------------------------------------------------------------------------------------------------
def nll_items(prompts: dict) -> list[tuple[str, dict]]:
    out = []
    for dom, items in prompts["nll"].items():
        for it in items:
            out.append((dom, it))
    return out


def resolve_start(ctx, item: dict, cache: dict) -> int:
    """`start_pos` int, or "auto": the token length of the prepared prefix (messages[:target_from], default all but
    the last), measured once under stock (usage.prompt_tokens, else n_tokens + 1 at loop_nll_start=1) and cached."""
    sp = item.get("start_pos", "auto")
    if isinstance(sp, int):
        return max(1, sp)
    if item["id"] in cache:
        return cache[item["id"]]["start_pos"]
    msgs = item["messages"]
    tf = item.get("target_from", len(msgs) - 1)
    prefix = msgs[:tf]
    resp, _ = ctx.client.chat(build_body(ctx.args, prefix, loop_mode="stock", max_tokens=1, temperature=0.0,
                                         thinking=item.get("thinking"), nll_start=1, extra=item.get("extra")))
    r = parse_nll(resp)
    plen = r.get("prompt_tokens") or (r["n_tokens"] + 1)
    cache[item["id"]] = {"start_pos": int(plen), "prefix_messages": tf, "src": "usage" if r.get("prompt_tokens")
                         else "n_tokens+1"}
    (ctx.out / "nll_startpos.json").write_text(json.dumps(cache, indent=1) + "\n")
    return int(plen)


def stage_nll(ctx) -> None:
    res_f = ctx.out / "nll_results.jsonl"
    done = {(r["id"], r["arm"]) for r in read_jsonl(res_f)}
    sp_f = ctx.out / "nll_startpos.json"
    cache = json.loads(sp_f.read_text()) if sp_f.exists() else {}
    for dom, it in nll_items(ctx.prompts):
        for arm in ARMS:
            if (it["id"], arm) in done:
                continue
            try:
                start = resolve_start(ctx, it, cache)
                resp, wall = ctx.client.chat(build_body(ctx.args, it["messages"], loop_mode=arm, max_tokens=1,
                                                        temperature=0.0, thinking=it.get("thinking"), nll_start=start,
                                                        extra=it.get("extra")))
                r = parse_nll(resp)
                if r["n_tokens"] <= 0 or not math.isfinite(r["mean_nll"]):
                    raise RequestError(f"no scored tokens / non-finite NLL: {r}")
            except Exception as e:  # noqa: BLE001
                log_error(ctx, "nll", it["id"], arm, e)
                continue
            row = {"id": it["id"], "domain": dom, "arm": arm, "start_pos": start, "mean_nll": r["mean_nll"],
                   "total_nll": r["total_nll"], "n_tokens": r["n_tokens"], "ppl": r.get("ppl"),
                   "prompt_tokens": r.get("prompt_tokens"), "prefill_s": r.get("prefill_s"), "wall_s": round(wall, 3),
                   "last_top5": r.get("last_top5"), "t": time.strftime("%F %T")}
            append_jsonl(res_f, row)
            print(f"[nll] {dom:<12} {it['id']:<16} {arm:<5} nll={r['mean_nll']:.4f} n={r['n_tokens']} "
                  f"start={start} {wall:.1f}s", flush=True)


def nll_summary(rows: list[dict]) -> dict:
    by = defaultdict(dict)
    for r in rows:
        by[r["id"]][r["arm"]] = r
    dom: dict[str, dict] = {}
    for iid, arms in by.items():
        if not all(x in arms for x in ARMS):
            continue
        d = arms["stock"]["domain"]
        s = dom.setdefault(d, {"n_seq": 0, "tokens": 0, "stock_total": 0.0, "r5a_total": 0.0, "seqs": []})
        s["n_seq"] += 1
        s["tokens"] += arms["stock"]["n_tokens"]
        s["stock_total"] += arms["stock"]["total_nll"]
        s["r5a_total"] += arms["r5a"]["total_nll"] * arms["stock"]["n_tokens"] / max(1, arms["r5a"]["n_tokens"])
        s["seqs"].append((iid, arms["stock"]["mean_nll"], arms["r5a"]["mean_nll"]))
    for d, s in dom.items():
        s["stock"] = s["stock_total"] / max(1, s["tokens"])
        s["r5a"] = s["r5a_total"] / max(1, s["tokens"])
        s["delta"] = s["r5a"] - s["stock"]
        s["pct"] = 100.0 * s["delta"] / s["stock"] if s["stock"] else 0.0
        s["damage"] = d in DAMAGE_DOMAINS and s["pct"] > NLL_DAMAGE_PCT
    return dom


# ---- stage: smoke4 --------------------------------------------------------------------------------------------------
def stage_smoke4(ctx) -> None:
    a = ctx.args
    lcb = load_lcb(a.lcb_eval)
    items = load_problems(a.problems, a.ids)
    res_f = ctx.out / "smoke4_results.jsonl"
    done = {(r["question_id"], r["arm"]) for r in read_jsonl(res_f) if not r.get("error")}
    for k, it in enumerate(items):
        qid = it["question_id"]
        for arm in ARMS:
            if (qid, arm) in done:
                continue
            body = build_body(a, [{"role": "user", "content": lcb.build_lcb_prompt(it)}], loop_mode=arm,
                              max_tokens=a.max_tokens_lcb, temperature=1.0, top_p=1.0, thinking=True)
            try:
                resp, wall = ctx.client.chat(body)
            except Exception as e:  # noqa: BLE001 - not a result: the resume retries it
                log_error(ctx, "smoke4", qid, arm, e)
                continue
            m = split_message(resp)
            code = lcb.extract_code(m["raw_content"], thinking=False)
            passed = bool(lcb.grade_livecodebench(it, code))
            passed_len, len_src = lcb.lenient_pass(it, m["raw_content"], m["reasoning"], passed)
            ct = m["usage"].get("completion_tokens")
            rt, rt_src = reasoning_tokens(m)
            row = {"question_id": qid, "arm": arm, "difficulty": it.get("difficulty"), "platform": it.get("platform"),
                   "passed": passed, "passed_lenient": bool(passed_len), "lenient_source": len_src,
                   "finish_reason": m["finish_reason"], "cap_hit": m["finish_reason"] == "length",
                   "completion_tokens": ct, "reasoning_tokens": rt, "reasoning_tokens_src": rt_src,
                   "reasoning_chars": len(m["reasoning"]), "wall_s": round(wall, 2),
                   "tok_s": round(ct / wall, 2) if isinstance(ct, int) and wall > 0 else None,
                   "empty_answer": not m["content"], "content": m["raw_content"],
                   "reasoning_tail": m["reasoning"][-REASONING_TAIL:], "reasoning": m["reasoning"],
                   "t": time.strftime("%F %T")}
            append_jsonl(res_f, row)
            print(f"[smoke4] {qid:<10} {arm:<5} passed={passed} lenient={bool(passed_len)} ct={ct} rt={rt} "
                  f"{m['finish_reason']} {wall:.0f}s [{k + 1}/{len(items)}]", flush=True)


def smoke_summary(rows: list[dict], ids: Optional[list[str]]) -> dict:
    if ids is not None:
        want = set(ids)
        rows = [r for r in rows if r["question_id"] in want]
    last: dict[tuple, dict] = {}
    for r in rows:
        if not r.get("error"):
            last[(r["question_id"], r["arm"])] = r
    qids = list(dict.fromkeys(q for q, _ in last)) if ids is None else [q for q in ids if any((q, x) in last for x in ARMS)]
    paired = [q for q in qids if all((q, x) in last for x in ARMS)]
    arms = {}
    for arm in ARMS:
        rs = [last[(q, arm)] for q in paired]
        n = len(rs)

        def mean(key):
            v = [r[key] for r in rs if isinstance(r.get(key), (int, float))]
            return sum(v) / len(v) if v else None
        arms[arm] = {"n": n, "pass": sum(r["passed"] for r in rs), "pass_lenient": sum(r["passed_lenient"] for r in rs),
                     "pass_at_1": (sum(r["passed"] for r in rs) / n) if n else None,
                     "completion_tokens": mean("completion_tokens"), "reasoning_tokens": mean("reasoning_tokens"),
                     "tok_s": mean("tok_s"), "cap_hits": sum(bool(r.get("cap_hit")) for r in rs),
                     "empty": sum(bool(r.get("empty_answer")) for r in rs), "wall_s": sum(r["wall_s"] for r in rs)}
    return {"paired": paired, "expected": ids if ids is not None else qids, "arms": arms,
            "per_problem": [{"question_id": q, **{arm: last[(q, arm)] for arm in ARMS}} for q in paired]}


# ---- stage: probes --------------------------------------------------------------------------------------------------
def stage_probes(ctx) -> None:
    a = ctx.args
    res_f = ctx.out / "probes_results.jsonl"
    done = {(r["id"], r["arm"]) for r in read_jsonl(res_f)}
    for p in ctx.prompts["probes"]:
        for arm in ARMS:
            if (p["id"], arm) in done:
                continue
            body = build_body(a, p["messages"], loop_mode=arm, max_tokens=p.get("max_tokens", 1500),
                              temperature=p.get("temperature", 0.6), top_p=p.get("top_p"),
                              thinking=p.get("thinking", True), tools=p.get("tools"), tool_choice=p.get("tool_choice"),
                              extra=p.get("extra"))
            try:
                resp, wall = ctx.client.chat(body)
            except Exception as e:  # noqa: BLE001
                log_error(ctx, "probes", p["id"], arm, e)
                continue
            m = split_message(resp)
            row = {"id": p["id"], "kind": p.get("kind", "text"), "arm": arm, "finish_reason": m["finish_reason"],
                   "completion_tokens": m["usage"].get("completion_tokens"), "wall_s": round(wall, 2),
                   "content_chars": len(m["content"]), "reasoning_chars": len(m["reasoning"])}
            ct = row["completion_tokens"]
            row["tok_s"] = round(ct / wall, 2) if isinstance(ct, int) and wall > 0 else None
            if p.get("kind") == "tool":
                v = validate_tool_calls(m["tool_calls"], p.get("expect") or {})
                row.update({"checks": {"tool_call": v["valid"]}, "ok": v["valid"], "detail": v["detail"],
                            "tool_name": v["tool_name"], "arguments": v["arguments"], "tool_calls": m["tool_calls"]})
            else:
                chk = text_checks(p, m)
                row.update({"checks": chk, "ok": all(v is not False for v in chk.values()),
                            "detail": ", ".join(f"{k}={'n/a' if v is None else ('ok' if v else 'FAIL')}"
                                                for k, v in chk.items())})
            row.update({"content": m["content"], "reasoning_tail": m["reasoning"][-REASONING_TAIL:],
                        "t": time.strftime("%F %T")})
            append_jsonl(res_f, row)
            print(f"[probes] {p['id']:<10} {arm:<5} ok={row['ok']} {row['detail']} ct={ct} {wall:.0f}s", flush=True)


# ---- report ---------------------------------------------------------------------------------------------------------
def _f(x, fmt="{:.4f}", none="–"):
    return none if x is None else fmt.format(x)


def _pct(new, old):
    return 100.0 * (new - old) / old if (new is not None and old) else None


def build_report(ctx) -> tuple[str, str]:
    a, out = ctx.args, ctx.out
    fails: list[str] = []
    warns: list[str] = []
    missing: list[str] = []
    L = [f"# DeepSeek-V4.1 loop canary — R5-A@300 (`r5a`) vs `stock`", "",
         f"- server `{a.server}` · generated {time.strftime('%F %T')} · seed {a.seed} · effort `{a.effort}`", ""]

    # gate0
    L += ["## Gate 0 — identity (`zero` == `stock`) and adapter liveness", ""]
    g0p = out / "gate0.json"
    if g0p.exists():
        g0 = json.loads(g0p.read_text())
        L += ["| check | prompt | result | detail |", "|---|---|---|---|"]
        for c in g0["checks"]:
            L.append(f"| {c['check']} | {c['id']} | {'PASS' if c['passed'] else '**FAIL**'} | "
                     f"{c['detail'].replace('|', '/')} |")
        L += ["", f"**Gate 0: {'PASS' if g0['passed'] else 'FAIL'}** ({g0.get('t', '')})", ""]
        if not g0["passed"]:
            fails.append("Gate 0 failed: " + "; ".join(f"{c['check']} {c['id']}" for c in g0["checks"]
                                                       if not c["passed"]))
    else:
        L += ["_not run_", ""]
        missing.append("gate0")

    # nll
    L += ["## Teacher-forced NLL by domain (target spans, token-weighted)", ""]
    rows = read_jsonl(out / "nll_results.jsonl")
    dom = nll_summary(rows)
    if dom:
        L += ["| domain | seqs | tokens | stock NLL | r5a NLL | ΔNLL | Δ% | flag |", "|---|---|---|---|---|---|---|---|"]
        for d in sorted(dom, key=lambda x: NLL_DOMAINS.index(x) if x in NLL_DOMAINS else 99):
            s = dom[d]
            flag = "**DAMAGE**" if s["damage"] else ("better" if s["delta"] < 0 else "")
            L.append(f"| {d} | {s['n_seq']} | {s['tokens']} | {s['stock']:.4f} | {s['r5a']:.4f} | "
                     f"{s['delta']:+.4f} | {s['pct']:+.2f}% | {flag} |")
            if s["damage"]:
                fails.append(f"{d} NLL +{s['pct']:.2f}% (> {NLL_DAMAGE_PCT:.0f}%)")
            elif d not in DAMAGE_DOMAINS and s["pct"] > NLL_DAMAGE_PCT:
                warns.append(f"{d} NLL +{s['pct']:.2f}%")
        L.append("")
        L += ["<details><summary>per sequence</summary>", "", "| id | stock | r5a | Δ |", "|---|---|---|---|"]
        for d in dom:
            for iid, s0, s1 in dom[d]["seqs"]:
                L.append(f"| {iid} | {s0:.4f} | {s1:.4f} | {s1 - s0:+.4f} |")
        L += ["", "</details>", ""]
    else:
        L += ["_not run_", ""]
    for d in DAMAGE_DOMAINS:
        if d not in dom:
            missing.append(f"nll:{d}")

    # smoke4
    ids = list(dict.fromkeys(Path(a.ids).read_text().split())) if a.ids and Path(a.ids).exists() else None
    label = Path(a.ids).stem if a.ids else "lcb"
    L += [f"## LiveCodeBench `{label}` — paired, temperature 1.0, max_tokens {a.max_tokens_lcb}", ""]
    sm = smoke_summary(read_jsonl(out / "smoke4_results.jsonl"), ids)
    if sm["paired"]:
        st, r5 = sm["arms"]["stock"], sm["arms"]["r5a"]
        L += ["| arm | n | pass@1 | lenient | mean completion tok | mean reasoning tok | mean tok/s | cap hits | empty |",
              "|---|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            s = sm["arms"][arm]
            L.append(f"| {arm} | {s['n']} | {s['pass']}/{s['n']} ({_f(s['pass_at_1'], '{:.2f}')}) | {s['pass_lenient']} | "
                     f"{_f(s['completion_tokens'], '{:.0f}')} | {_f(s['reasoning_tokens'], '{:.0f}')} | "
                     f"{_f(s['tok_s'], '{:.1f}')} | {s['cap_hits']} | {s['empty']} |")
        dthink = _pct(r5["reasoning_tokens"], st["reasoning_tokens"])
        dtoks = _pct(r5["tok_s"], st["tok_s"])
        L += ["", f"Thinking-token delta r5a vs stock: **{_f(dthink, '{:+.1f}%')}** · tok/s delta: "
                  f"**{_f(dtoks, '{:+.1f}%')}** · pass delta: **{r5['pass'] - st['pass']:+d}**", ""]
        L += ["| problem | stock | r5a | stock tok | r5a tok | stock finish | r5a finish |", "|---|---|---|---|---|---|---|"]
        for pp in sm["per_problem"]:
            s0, s1 = pp["stock"], pp["r5a"]
            L.append(f"| {pp['question_id']} | {'✔' if s0['passed'] else '✘'} | {'✔' if s1['passed'] else '✘'} | "
                     f"{s0.get('completion_tokens')} | {s1.get('completion_tokens')} | {s0.get('finish_reason')} | "
                     f"{s1.get('finish_reason')} |")
        L.append("")
        if st["pass"] - r5["pass"] > SMOKE_MAX_PASS_DROP:
            fails.append(f"{label}: r5a {r5['pass']}/{r5['n']} vs stock {st['pass']}/{st['n']} "
                         f"(drop > {SMOKE_MAX_PASS_DROP})")
        if r5["empty"] - st["empty"] > SMOKE_MAX_PASS_DROP:
            fails.append(f"{label}: r5a empty answers {r5['empty']} vs stock {st['empty']}")
        if dthink is not None and dthink > THINK_WARN_PCT:
            warns.append(f"{label}: reasoning tokens {dthink:+.1f}%")
        if dtoks is not None and dtoks < TOKS_WARN_PCT:
            warns.append(f"{label}: tok/s {dtoks:+.1f}%")
    else:
        L += ["_not run_", ""]
    if ids is not None and len(sm["paired"]) < len(ids):
        missing.append(f"{label} ({len(sm['paired'])}/{len(ids)} paired)")

    # probes
    L += ["## Italian & tool probes — paired", ""]
    pr = {(r["id"], r["arm"]): r for r in read_jsonl(out / "probes_results.jsonl")}
    probe_ids = [p["id"] for p in ctx.prompts.get("probes", [])]
    if pr:
        L += ["| probe | arm | ok | finish | tokens | tok/s | detail |", "|---|---|---|---|---|---|---|"]
        for pid in probe_ids:
            for arm in ARMS:
                r = pr.get((pid, arm))
                if r:
                    L.append(f"| {pid} | {arm} | {'✔' if r['ok'] else '✘'} | {r.get('finish_reason')} | "
                             f"{r.get('completion_tokens')} | {_f(r.get('tok_s'), '{:.1f}')} | "
                             f"{str(r.get('detail', '')).replace('|', '/')[:160]} |")
        L.append("")
    else:
        L += ["_not run_", ""]
    for pid in probe_ids:
        s0, s1 = pr.get((pid, "stock")), pr.get((pid, "r5a"))
        if not (s0 and s1):
            missing.append(f"probe:{pid}")
            continue
        regress = [k for k, v in s1["checks"].items() if v is False and s0["checks"].get(k) is not False]
        if regress:
            fails.append(f"probe {pid}: r5a fails {', '.join(regress)} where stock passes ({s1.get('detail')})")
        elif not s1["ok"]:
            warns.append(f"probe {pid}: both arms fail ({s1.get('detail')})")

    # verdict
    if fails:
        verdict = "NO-GO / investigate"
    elif missing:
        verdict = "NO-GO / investigate"
        fails.append("incomplete: " + ", ".join(missing))
    else:
        verdict = "GO for extended A/B or native port"
    L += ["## CANARY VERDICT", "", f"**{verdict}**", ""]
    L += [f"- ✘ {x}" for x in fails] + [f"- ⚠ {x}" for x in warns]
    if not fails and not warns:
        L.append("- all gates passed")
    L.append("")
    return "\n".join(L), verdict


# ---- main -----------------------------------------------------------------------------------------------------------
class Ctx:
    pass


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:18892")
    ap.add_argument("--stage", default="all", choices=["all", "gate0", "nll", "smoke4", "probes", "report"])
    ap.add_argument("--problems", default=str(ROOT / "bench_data" / "problems_lcb_canary.jsonl"))
    ap.add_argument("--ids", default=str(ROOT / "bench_data" / "smoke4.txt"))
    ap.add_argument("--prompts", default=str(HERE / "canary_prompts.json"))
    ap.add_argument("--out", default="out/canary")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens-lcb", type=int, default=32768)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--thinking-style", default="effort", choices=["effort", "kwargs", "both", "none"],
                    help="how thinking on/off is requested: reasoning_effort (lcb_eval's way), "
                         "chat_template_kwargs.thinking, both, or nothing")
    ap.add_argument("--model", default=None, help="model id (default: the first of /v1/models)")
    ap.add_argument("--lcb-eval", default=None, help="path of lcb_eval.py (default: bench_data/lcb_eval.py)")
    ap.add_argument("--no-fail-fast", action="store_true", help="keep going after a Gate 0 failure")
    ap.add_argument("--request-timeout", type=float, default=7200)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--retry-wait", type=float, default=5.0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    ctx = Ctx()
    ctx.args = a
    ctx.out = Path(a.out)
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.prompts = json.loads(Path(a.prompts).read_text())
    ctx.client = Client(a.server, a.request_timeout, a.retries, a.retry_wait, a.model)
    ctx.errors = 0
    stages = ["gate0", "nll", "smoke4", "probes"] if a.stage == "all" else ([] if a.stage == "report" else [a.stage])
    if stages:
        cfg = {**vars(a), "stages": stages, "prompts_sha256": hashlib.sha256(Path(a.prompts).read_bytes()).hexdigest()}
        (ctx.out / f"config.{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    rc = 0
    for st in stages:
        t0 = time.perf_counter()
        print(f"== stage {st} ==", flush=True)
        if st == "gate0":
            ok = stage_gate0(ctx)
            if not ok and not a.no_fail_fast:
                print("[gate0] FAILED: stopping (--no-fail-fast to continue)", file=sys.stderr)
                rc = 2
                break
        elif st == "nll":
            stage_nll(ctx)
        elif st == "smoke4":
            stage_smoke4(ctx)
        elif st == "probes":
            stage_probes(ctx)
        print(f"== stage {st} done in {time.perf_counter() - t0:.0f}s ==", flush=True)
    report, verdict = build_report(ctx)
    (ctx.out / "canary-report.md").write_text(report)
    print(report)
    if rc == 0 and ctx.errors:
        print(f"{ctx.errors} request(s) failed (see {ctx.out / 'errors.jsonl'}); rerun to resume", file=sys.stderr)
        rc = 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
