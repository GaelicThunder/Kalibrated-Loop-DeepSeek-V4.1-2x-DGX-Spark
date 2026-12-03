#!/usr/bin/env python3
"""Stage 2 reproducible benchmark for TensorFold next9-loop (decode speed, acceptance, greedy quality & logprobs)."""
import json, re, subprocess, sys, time, urllib.request, hashlib

URL = "http://127.0.0.1:8888"
MODEL = "DeepSeek-V4.1-Flash-1017"

def post_chat(payload):
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        d = json.loads(resp.read())
    dt = time.perf_counter() - t0
    c = d["choices"][0]
    u = d.get("usage", {})
    msg = c["message"]
    text = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
    lp = c.get("logprobs")
    lps = [x["logprob"] for x in lp["content"]] if lp and lp.get("content") else []
    return {
        "id": d.get("id", ""),
        "dt": dt,
        "ctok": u.get("completion_tokens", 0),
        "ptok": u.get("prompt_tokens", 0),
        "tps": u.get("completion_tokens", 0) / dt if dt > 0 else 0.0,
        "finish": c.get("finish_reason"),
        "sha": hashlib.sha256(text.encode()).hexdigest()[:12],
        "text": text,
        "mean_lp": sum(lps) / len(lps) if lps else None,
        "n_lp": len(lps),
    }

def log_stats_for(chat_id):
    out = subprocess.check_output(["docker", "logs", "--tail", "40", "dsv41-native"], stderr=subprocess.STDOUT, text=True)
    for line in reversed(out.splitlines()):
        if chat_id and chat_id in line and "done " in line:
            m = re.search(r"rounds=(\d+) accepted=(\d+)/(\d+)", line)
            if m:
                r, a, t = map(int, m.groups())
                return r, a, t
    return 0, 0, 0

def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    # Warmup to capture all R=1..6 CUDA graphs before timing
    _ = post_chat({"model": MODEL, "messages": [{"role": "user", "content": "Write 5 short bullet points about Linux namespaces."}], "max_tokens": 64, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}})
    _ = post_chat({"model": MODEL, "messages": [{"role": "user", "content": "Count 1 to 15."}], "max_tokens": 32, "temperature": 0.0, "logprobs": True, "chat_template_kwargs": {"enable_thinking": False}})

    cases = [
        ("sampled_code_no_think", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Write a complete, clean Python implementation of an LRU cache with TTL expiration and O(1) get/put using a doubly linked list and hash map, including brief docstrings and edge case handling."}],
            "max_tokens": 256, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("sampled_it_no_think", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Spiega in italiano chiaro e tecnico come funziona la quantizzazione trellis EXL3 rispetto a NVFP4 su GPU NVIDIA Blackwell e quali compromessi comporta su modelli Mixture-of-Experts."}],
            "max_tokens": 256, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("sampled_think_agent", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Un sistema ha 2 nodi GB10 da 273 GB/s ciascuno con un MoE che attiva 11B parametri a 2.9 bpw. Calcola il tetto teorico di decode in tok/s e spiega perché lo speculative decoding può superarlo o rallentarlo a seconda degli esperti unici attivati."}],
            "max_tokens": 256, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": True},
        }),
        ("greedy_code_lp", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Write a Zig function that merges two sorted u32 slices into a caller-provided output buffer without allocating. Output code only."}],
            "max_tokens": 96, "temperature": 0.0, "logprobs": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
        ("greedy_it_lp", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Riassumi in 4 punti sintetici in italiano cos'è il protocollo RoCE v2 e perché richiede MTU 9000 o PFC per bassa latenza."}],
            "max_tokens": 96, "temperature": 0.0, "logprobs": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }),
    ]

    results = {"tag": tag, "cases": {}}
    print(f"=== BENCH [{tag}] ===")
    for name, payload in cases:
        res = post_chat(payload)
        rnd, acc, tot = log_stats_for(res["id"])
        res["rounds"], res["accepted"], res["drafted"] = rnd, acc, tot
        res["tok_per_round"] = res["ctok"] / rnd if rnd else 0.0
        res["accept_pct"] = (100.0 * acc / tot) if tot else 0.0
        results["cases"][name] = res
        lp_s = f" mean_lp={res['mean_lp']:.4f}" if res["mean_lp"] is not None else ""
        print(f"  {name:24s}: {res['ctok']:3d} tok in {res['dt']:5.2f}s = {res['tps']:5.1f} tok/s | {res['tok_per_round']:4.2f} tok/rnd | acc {acc}/{tot} ({res['accept_pct']:4.1f}%) | sha={res['sha']}{lp_s}")

    # Summary of sampled decode cases
    sc = [results["cases"][k] for k in ["sampled_code_no_think", "sampled_it_no_think", "sampled_think_agent"]]
    tot_tok = sum(x["ctok"] for x in sc)
    tot_dt = sum(x["dt"] for x in sc)
    tot_rnd = sum(x["rounds"] for x in sc)
    tot_acc = sum(x["accepted"] for x in sc)
    tot_dr = sum(x["drafted"] for x in sc)
    print(f"  >>> SAMPLED AGG [{tag}]: {tot_tok} tok in {tot_dt:.2f}s = {tot_tok/tot_dt:.2f} tok/s | {tot_tok/tot_rnd if tot_rnd else 0:.2f} tok/rnd | acc {tot_acc}/{tot_dr} ({100*tot_acc/tot_dr if tot_dr else 0:.1f}%)")

    out_path = f"./bench_{tag}.json"
    with open(out_path, "w") as fp:
        json.dump(results, fp, indent=2)
    print("  SAVED", out_path)

if __name__ == "__main__":
    main()
