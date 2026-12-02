#!/usr/bin/env python3
"""Evaluate one running native Zig TensorFold-next7-loop server (DEPTH=1 stock, DEPTH=2 ZERO=1 Gate 0, or DEPTH=2 r5a).

Runs:
  1. Gate 0 greedy text + prompt_score (g0_code, g0_it, g0_math)
  2. Teacher-forced NLL on the 9 canary_prompts.json sequences (code/italian/hermes_tools) via score_prompt_from
  3. 8 paired MTP throughput prompts (4 IT/tool probes + 2 code + 2 EN) capturing native `speculative` + `tensorfold` telemetry

Saves JSON to --out so stock, zero, and r5a runs can be diffed cleanly (--compare stock.json zero.json r5a.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_canary as ec  # noqa: E402
import eval_mtp_ab as em  # noqa: E402


def _req_body(messages, *, max_tokens: int, temperature: float, thinking: bool | None = None,
              effort: str = "high", seed: int = 42, tools=None, tool_choice=None,
              score_from: int | None = None) -> dict:
    b: dict = {"messages": messages, "max_tokens": int(max_tokens), "temperature": float(temperature),
               "seed": seed, "stream": False}
    if thinking is True:
        b["reasoning_effort"] = effort
    elif thinking is False:
        b["chat_template_kwargs"] = {"enable_thinking": False}
    if tools:
        b["tools"] = tools
        b["tool_choice"] = tool_choice or "auto"
    if score_from is not None:
        b["score_prompt_from"] = int(score_from)
    return b


def run_eval(server: str, label: str, out_path: Path) -> int:
    prompts = json.loads((HERE / "canary_prompts.json").read_text())
    client = ec.Client(server, timeout=600, retries=1, retry_wait=3.0)
    data: dict = {"label": label, "server": server, "ts": time.strftime("%F %T"),
                  "gate0": [], "nll": [], "mtp": []}

    print(f"=== Native Zig eval [{label}] on {server} ===", flush=True)

    # 1. Gate 0 greedy text + prompt_score
    for g in prompts["gate0"]:
        b = _req_body(g["messages"], max_tokens=200, temperature=0.0, thinking=False)
        resp, wall = client.chat(b)
        m = ec.split_message(resp)
        sha = em.text_sha(m)
        # prompt_score on the prompt itself (from token 1)
        bs = _req_body(g["messages"], max_tokens=1, temperature=0.0, thinking=False, score_from=1)
        rs, _ = client.chat(bs)
        ps = rs.get("prompt_score") or {}
        nll_val = -ps["mean_logprob"] if "mean_logprob" in ps else None
        row = {"id": g["id"], "sha": sha, "chars": len(m["content"]), "content": m["content"],
               "ct": m["usage"].get("completion_tokens"), "wall_s": round(wall, 3),
               "speculative": resp.get("speculative"), "tensorfold": resp.get("tensorfold"),
               "mean_nll": nll_val, "n_tokens": ps.get("count"), "sum_logprob": ps.get("sum_logprob")}
        data["gate0"].append(row)
        print(f"  [g0] {g['id']:8s} sha={sha} chars={row['chars']} ct={row['ct']} {wall:.2f}s nll={nll_val} n={row['n_tokens']}", flush=True)

    # 2. 9 NLL sequences (truncated to <=120 total tokens so draft.absorb keep<=128 holds with DSpark on)
    for domain, items in prompts["nll"].items():
        for it in items:
            msgs = [dict(m) for m in it["messages"]]
            # Trim assistant content so total prompt stays <= ~115 tokens (upstream draft.zig:371 keep<=128)
            if msgs and msgs[-1].get("role") == "assistant" and isinstance(msgs[-1].get("content"), str):
                words = msgs[-1]["content"].split()
                msgs[-1]["content"] = " ".join(words[:45])
            try:
                bp = _req_body(msgs[:-1], max_tokens=1, temperature=0.0, thinking=False, score_from=1)
                rp, _ = client.chat(bp)
                start_pos = (rp.get("usage") or {}).get("prompt_tokens") or 1
                if start_pos > 90:
                    msgs[-1]["content"] = " ".join(msgs[-1]["content"].split()[:max(10, 105 - start_pos)])
                bf = _req_body(msgs, max_tokens=1, temperature=0.0, thinking=False, score_from=start_pos)
                rf, wall = client.chat(bf)
                ps = rf.get("prompt_score") or {}
                nll_val = -ps["mean_logprob"] if "mean_logprob" in ps else None
                row = {"id": it["id"], "domain": domain, "start_pos": start_pos,
                       "prompt_tokens": (rf.get("usage") or {}).get("prompt_tokens"),
                       "mean_nll": nll_val, "sum_logprob": ps.get("sum_logprob"),
                       "n_tokens": ps.get("count"), "wall_s": round(wall, 3)}
                data["nll"].append(row)
                print(f"  [nll] {it['id']:20s} ({domain:12s}) start={start_pos} n={row['n_tokens']} nll={nll_val:.4f} ({wall:.2f}s)"
                      if nll_val is not None else f"  [nll] {it['id']:20s} ({domain:12s}) score={ps}", flush=True)
            except Exception as exc:
                print(f"  [nll] {it['id']:20s} ({domain:12s}) SKIP: {str(exc)[:140]}", flush=True)

    # 3. 8 MTP prompts (same suite as eval_mtp_ab.py!)
    suite = em.build_suite(prompts)
    for p in suite:
        b = _req_body(p["messages"], max_tokens=int(p["max_tokens"]),
                      temperature=float(p.get("temperature", 0.6)),
                      thinking=p.get("thinking", True),
                      tools=p.get("tools"), tool_choice=p.get("tool_choice"))
        resp, wall = client.chat(b)
        m = ec.split_message(resp)
        ct = m["usage"].get("completion_tokens") or 0
        rt, _ = ec.reasoning_tokens(m)
        spec = resp.get("speculative") or {}
        tf = resp.get("tensorfold") or {}
        tok_s = round(ct / wall, 1) if wall > 0 else 0.0
        row = {"id": p["id"], "finish": m["finish_reason"], "ct": ct, "rt": rt,
               "wall_s": round(wall, 3), "wall_tok_s": tok_s,
               "speculative": spec, "tensorfold": tf,
               "tool_calls": len(m["tool_calls"]), "chars": len(m["content"]),
               "sha": em.text_sha(m), "preview": m["content"][:200]}
        data["mtp"].append(row)
        print(f"  [mtp] {p['id']:14s} ct={ct:4d} finish={m['finish_reason']:10s} wall={wall:5.2f}s ({tok_s:5.1f} t/s) "
              f"tf={tf} spec={spec}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {out_path}", flush=True)
    return 0


def compare(paths: list[str]) -> int:
    runs = [json.loads(Path(p).read_text()) for p in paths]
    by_label = {r["label"]: r for r in runs}
    print("\n=== NATIVE ZIG COMPARISON ===")
    if "stock" in by_label and "zero" in by_label:
        s0 = {g["id"]: g for g in by_label["stock"]["gate0"]}
        z0 = {g["id"]: g for g in by_label["zero"]["gate0"]}
        print("\n-- Gate 0 (stock vs zero) --")
        for gid in s0:
            same_txt = s0[gid]["sha"] == z0[gid]["sha"]
            dnll = abs((s0[gid]["mean_nll"] or 0) - (z0[gid]["mean_nll"] or 0))
            print(f"  {gid:8s}: text_same={same_txt} |dNLL|={dnll:.2e} stock={s0[gid]['mean_nll']} zero={z0[gid]['mean_nll']}")

    if "stock" in by_label and "r5a" in by_label:
        sn = {x["id"]: x for x in by_label["stock"]["nll"]}
        rn = {x["id"]: x for x in by_label["r5a"]["nll"]}
        print("\n-- Teacher-forced NLL (stock vs r5a) --")
        by_dom: dict[str, list] = {}
        for nid in sn:
            s, r = sn[nid], rn[nid]
            ds = r["mean_nll"] - s["mean_nll"]
            pct = 100.0 * ds / s["mean_nll"]
            print(f"  {nid:20s} ({s['domain']:12s}): stock={s['mean_nll']:.4f} r5a={r['mean_nll']:.4f} delta={ds:+.4f} ({pct:+.2f}%)")
            by_dom.setdefault(s["domain"], []).append((s, r))
        for dom, pairs in by_dom.items():
            nt = sum(s["n_tokens"] for s, _ in pairs)
            ms = sum(s["mean_nll"] * s["n_tokens"] for s, _ in pairs) / nt
            mr = sum(r["mean_nll"] * r["n_tokens"] for _, r in pairs) / nt
            print(f"  DOMAIN {dom:12s} ({nt:4d} tok): stock={ms:.4f} -> r5a={mr:.4f} ({100*(mr-ms)/ms:+.2f}%)")

        sm = {x["id"]: x for x in by_label["stock"]["mtp"]}
        rm = {x["id"]: x for x in by_label["r5a"]["mtp"]}
        print("\n-- MTP Throughput (stock vs r5a) --")
        s_ct = r_ct = 0
        s_w = r_w = 0.0
        for mid in sm:
            x, y = sm[mid], rm[mid]
            s_ct += x["ct"]; r_ct += y["ct"]
            s_w += x["wall_s"]; r_w += y["wall_s"]
            print(f"  {mid:14s}: stock {x['ct']:4d} tok ({x['wall_tok_s']:5.1f} wall t/s, tf={x['tensorfold']}, spec={x['speculative']})"
                  f" | r5a {y['ct']:4d} tok ({y['wall_tok_s']:5.1f} wall t/s, tf={y['tensorfold']}, spec={y['speculative']})")
        print(f"  AGGREGATE WALL: stock {s_ct/s_w:.1f} t/s ({s_ct} tok / {s_w:.1f}s) vs r5a {r_ct/r_w:.1f} t/s ({r_ct} tok / {r_w:.1f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:18893")
    ap.add_argument("--label", default="r5a")
    ap.add_argument("--out", default="out/native-zig/r5a.json")
    ap.add_argument("--compare", nargs="+", default=None)
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)
    return run_eval(a.server, a.label, Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
