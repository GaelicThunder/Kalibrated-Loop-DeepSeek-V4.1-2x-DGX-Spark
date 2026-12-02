#!/usr/bin/env python3
"""Quick English-only NLL + paired generation probe (prose & reasoning, non-code) for the loop canary."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_canary as ec  # noqa: E402

EN_NLL = [
    {
        "id": "en_printing_press",
        "messages": [
            {"role": "user", "content": "Explain in ~300 words how the printing press changed scientific publishing in early modern Europe."},
            {"role": "assistant", "content": (
                "Before Johannes Gutenberg's movable-type press reached Mainz in the 1450s, scientific texts circulated "
                "through slow, fragile chains of manual copying. Every transcription introduced drift: diagrams warped, "
                "astronomical tables accumulated arithmetic errors, and marginal commentary bled into the primary text. "
                "A scholar in Bologna could rarely be certain that his copy of Ptolemy or Galen matched a colleague's "
                "in Paris, which meant much of intellectual life went into textual repair rather than empirical testing.\n\n"
                "Print reversed that bottleneck by standardizing both prose and visual evidence. When Andreas Vesalius "
                "published De humani corporis fabrica in 1543, hundreds of anatomists across Europe opened identical "
                "woodcuts and compared them directly against dissected bodies. In the same year, Nicolaus Copernicus's "
                "De revolutionibus orbium coelestium placed a uniform set of planetary models and tables into dozens of "
                "libraries simultaneously, allowing Tycho Brahe and Johannes Kepler to measure discrepancies against a "
                "fixed baseline rather than suspected scribal slips.\n\n"
                "Standardization also changed the rhythm of critique. Errors became publicly visible and cumulatively "
                "correctable across editions, turning isolated notebooks into an interlocking reference network. By the "
                "1660s, when the Royal Society launched Philosophical Transactions, print had shifted science from a "
                "private craft of guarded manuscripts into a rapid, verifiable conversation where priority belonged to "
                "whoever published reproducible results first."
            )},
        ],
    },
    {
        "id": "en_bayes_medical",
        "messages": [
            {"role": "user", "content": "A rare condition affects 1 in 1,000 people. A screening test has 99% sensitivity and 95% specificity. If someone tests positive, what is the probability they actually have the condition? Walk through the intuition clearly."},
            {"role": "assistant", "content": (
                "Even with a seemingly accurate test, a positive result still leaves the probability fairly low: about 1.94%.\n\n"
                "The clearest way to see why is to picture a cohort of 100,000 people:\n"
                "1. At a prevalence of 1 in 1,000, roughly 100 people truly have the condition and 99,900 do not.\n"
                "2. Among the 100 affected people, 99% sensitivity means 99 test positive (true positives) and 1 tests negative.\n"
                "3. Among the 99,900 healthy people, 95% specificity means a 5% false-positive rate, producing 4,995 false positives.\n\n"
                "Putting both groups together, the screening flags 99 + 4,995 = 5,094 positive results in total. Out of those "
                "5,094 positives, only 99 actually have the condition, so the posterior probability is 99 / 5,094 = 0.01943, "
                "or roughly 1.94%.\n\n"
                "The underlying lesson is base-rate dominance: when a condition is rare, even a modest false-positive rate "
                "applied to the huge healthy majority easily outnumbers the true positives. That is why clinical screening "
                "programs follow an initial positive with an independent confirmatory test before starting treatment."
            )},
        ],
    },
    {
        "id": "en_maritime_logistics",
        "messages": [
            {"role": "user", "content": "Summarize why containerization after 1956 reshaped global manufacturing supply chains, not just ocean shipping."},
            {"role": "assistant", "content": (
                "Standardized intermodal containers—pioneered commercially by Malcom McLean in 1956 and codified by ISO "
                "dimensions in the late 1960s—did far more than lower freight bills across oceans. Before containerization, "
                "break-bulk cargo had to be unpacked and restacked by hand at every transfer between truck, train, and ship. "
                "Loading a vessel could take a week, pilferage was routine, and arrival times were too unpredictable for "
                "tightly coupled factories.\n\n"
                "Once a sealed steel box could move straight from a factory dock to a crane, a container ship, and a railcar "
                "without touching the contents inside, port turnaround dropped from days to hours and variance collapsed "
                "alongside unit cost. Predictable transit times made geographic separation viable: components could be "
                "fabricated where labor or specialized tooling was cheapest, shipped on fixed weekly schedules, and fed "
                "directly into final assembly lines half a world away with minimal buffer inventory. In effect, the container "
                "turned ocean transport into an extension of the factory conveyor belt."
            )},
        ],
    },
]

EN_PROBES = [
    {
        "id": "en_prose",
        "max_tokens": 700,
        "temperature": 0.6,
        "thinking": True,
        "messages": [
            {"role": "user", "content": "Write a ~400-word essay on how the printing press changed the way scientific knowledge spread in Europe, with concrete examples and dates."}
        ],
    },
    {
        "id": "en_reason",
        "max_tokens": 1500,
        "temperature": 0.0,
        "thinking": True,
        "expect_substr": ["1.9", "19", "99"],
        "messages": [
            {"role": "user", "content": "A disease affects 1 in 1,000 people. A test has 99% sensitivity and 95% specificity. If a random person tests positive, what is the exact probability (as a fraction and percentage to two decimals) that they have the disease? Show your steps concisely."}
        ],
    },
]


def main() -> int:
    server = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8888"
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "out/canary/en_extra.json")
    client = ec.Client(server, timeout=600, retries=2, retry_wait=5.0)

    class Args:
        seed = 42
        effort = "high"
        thinking_style = "effort"

    a = Args()
    nll_rows = []
    tot_s = tot_r = 0.0
    tot_n = 0
    print("== English NLL (non-code) ==", flush=True)
    for it in EN_NLL:
        # Resolve start_pos from prefix [user] with thinking=False so exact assistant span is scored
        pref_body = ec.build_body(a, it["messages"][:-1], loop_mode="stock", max_tokens=1,
                                  temperature=0.0, thinking=False, nll_start=1)
        pref_resp, _ = client.chat(pref_body)
        start_pos = ec.parse_nll(pref_resp).get("prompt_tokens") or (ec.parse_nll(pref_resp)["n_tokens"] + 1)
        row = {"id": it["id"], "start_pos": start_pos}
        for arm in ("stock", "r5a"):
            body = ec.build_body(a, it["messages"], loop_mode=arm, max_tokens=1,
                                 temperature=0.0, thinking=False, nll_start=start_pos)
            resp, wall = client.chat(body)
            r = ec.parse_nll(resp)
            row[arm] = {"mean_nll": r["mean_nll"], "n_tokens": r["n_tokens"], "ppl": r["ppl"], "wall_s": round(wall, 2)}
            print(f"  [en_nll] {it['id']:22s} {arm:5s} nll={r['mean_nll']:.4f} n={r['n_tokens']} ({wall:.1f}s)", flush=True)
        tot_s += row["stock"]["mean_nll"] * row["stock"]["n_tokens"]
        tot_r += row["r5a"]["mean_nll"] * row["r5a"]["n_tokens"]
        tot_n += row["stock"]["n_tokens"]
        nll_rows.append(row)

    ms, mr = tot_s / tot_n, tot_r / tot_n
    pct = 100.0 * (mr - ms) / ms
    print(f"  [en_nll] WEIGHTED MEAN ({tot_n} tok): stock={ms:.4f} r5a={mr:.4f} delta={mr - ms:+.4f} ({pct:+.2f}%)", flush=True)

    probe_rows = []
    print("\n== English Generation Probes ==", flush=True)
    for p in EN_PROBES:
        for arm in ("stock", "r5a"):
            body = ec.build_body(a, p["messages"], loop_mode=arm, max_tokens=p["max_tokens"],
                                 temperature=p["temperature"], thinking=p["thinking"])
            resp, wall = client.chat(body)
            m = ec.split_message(resp)
            ct = m["usage"].get("completion_tokens") or 0
            rt, _ = ec.reasoning_tokens(m)
            tok_s = round(ct / wall, 1) if wall > 0 else 0.0
            row = {"id": p["id"], "arm": arm, "finish": m["finish_reason"], "ct": ct, "rt": rt,
                   "wall_s": round(wall, 1), "tok_s": tok_s, "chars": len(m["content"]),
                   "preview": m["content"][:220]}
            probe_rows.append(row)
            print(f"  [en_probe] {p['id']:10s} {arm:5s} finish={m['finish_reason']} ct={ct} rt={rt} {tok_s} t/s ({wall:.1f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"nll_weighted": {"tokens": tot_n, "stock": ms, "r5a": mr, "delta": mr - ms, "pct": pct},
               "nll_rows": nll_rows, "probes": probe_rows}
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
