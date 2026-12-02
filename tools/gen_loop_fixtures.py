#!/usr/bin/env python3
"""Fixtures for the native Zig loop adapter (tmp/tf-next7-loop: loop_ops.zig, loop_adapter.zig, tf-dsv41-loop-check).

Every expected output comes from ``patched/loop_adapter.py`` itself (CPU, fp32), so the Zig host references and the
CUDA kernels are checked against the oracle that the live canary validated, not against a re-derivation.

Writes into ``tmp/tf-next7-loop/zig/tests/fixtures/loop/`` (or ``--out``):

- ``entry_case.safetensors``   entry_apply on random anchor / s (bf16 [T, hc, D]) with random gs, gm, A, B; plus the
                               fp32 intermediates (stat = rms_a, rms_s, rms_ns, q; mid = pair @ A) per row-stream.
- ``lora_case.safetensors``    lora_delta for the packed-A sites: x bf16 [R, K], two pairs (A1 [K,16], B1 [16,N1]) and
                               (A2 [K,16], B2 [16,N2]) that the engine packs as A = [A1 | A2] [K, 32]; bf16 "oracle"
                               adds (out = bf16(base) + bf16(delta)) on two bf16 bases, an fp32 add on an fp32 base, and
                               the single-pair f32 x case (x f32, like the w2 site reads hh... in bf16; both covered).
- ``wo_a_case.safetensors``    grouped_wo_a_lora_delta: x bf16 [T, G, gin], A [G, gin, 16], B [G, 16, gout], bf16 add.
- ``swiglu_case.safetensors``  shared_expert_with_lora's SwiGLU: g, u bf16 [R, n] -> hh bf16, limit 10.
- ``cases.json``               dims and scalars of every case.
- ``slices.json``              (needs the real adapter) the TP2 slices of ``ShardedLayerLoRA`` for every site, rank and
                               layer: sha256 of each sliced A / B (fp32 LE, contiguous) plus the engine's packed
                               ``in_a = [wq_a.A | wkv.A]`` and ``sh_a = [w1.A | w3.A]`` [5120, 32]; the three files'
                               sha256, the loop digest (first 8 bytes, little endian, of sha256(loop.json bytes ||
                               entry hex || core hex || coda hex)) and the sha256 of entry p1's four tensors.

Run: ``python3 tools/gen_loop_fixtures.py [--adapter adapters/r5a-000300] [--out DIR]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "patched"))
import loop_adapter as la  # noqa: E402  (the oracle)

BF16, F32 = torch.bfloat16, torch.float32

# DeepSeek-V4.1 dims (config.zig test_config): what ShardedLayerLoRA reads from cfg.
DSV41 = SimpleNamespace(dim=5120, hc=4, n_heads=64, head_dim=512, q_rank=1280, o_rank=1024, o_groups=8, inter=2304,
                        n_layers=40)


def entry_case(g: torch.Generator) -> tuple[dict, dict]:
    T, hc, D, r = 3, 4, 512, 128
    anchor = (torch.randn(T, hc, D, generator=g) * 1.7).to(BF16)
    s = (torch.randn(T, hc, D, generator=g) * 0.6 + 0.05).to(BF16)
    gs = torch.randn(hc, D, generator=g) * 0.8
    gm = torch.randn(hc, D, generator=g) * 0.5
    a = torch.randn(2 * D, r, generator=g) * (1.0 / (2 * D) ** 0.5)
    b = torch.randn(r, D, generator=g) * (1.0 / r ** 0.5)
    out = la.entry_apply(anchor, s, gs, gm, a, b)
    # the intermediates entry_apply computes, op for op (the kernels' tf_loop_entry_mid outputs)
    af, sf = anchor.float(), s.float()
    ra, rs = la._rms(af), la._rms(sf)
    ns, na = sf / rs, af / ra
    rn = la._rms(ns)
    q = ra / rn
    mid = torch.matmul(torch.cat((ns, na), dim=-1), a)
    stat = torch.cat((ra, rs, rn, q), dim=-1)
    t = {"anchor": anchor, "s": s, "gs": gs, "gm": gm, "a": a, "b": b, "out": out,
         "mid": mid.reshape(T * hc, r).contiguous(), "stat": stat.reshape(T * hc, 4).contiguous()}
    return t, {"T": T, "hc": hc, "D": D, "rank": r}


def lora_case(g: torch.Generator) -> tuple[dict, dict]:
    R, K, N1, N2, r, scale = 5, 512, 384, 256, 16, 2.0
    x = torch.randn(R, K, generator=g).to(BF16)
    xf = torch.randn(R, K, generator=g)
    a1 = torch.randn(K, r, generator=g) * 0.05
    b1 = torch.randn(r, N1, generator=g) * 0.05
    a2 = torch.randn(K, r, generator=g) * 0.05
    b2 = torch.randn(r, N2, generator=g) * 0.05
    base1 = torch.randn(R, N1, generator=g).to(BF16)
    base2 = torch.randn(R, N2, generator=g).to(BF16)
    basef = torch.randn(R, N1, generator=g)
    t = {
        "x": x, "xf": xf, "a1": a1, "b1": b1, "a2": a2, "b2": b2, "base1": base1, "base2": base2, "basef": basef,
        # x @ [A1 | A2] in fp32 (the lora_a output t [R, 32])
        "t": torch.matmul(x.float(), torch.cat((a1, a2), dim=1)),
        # the oracle's bf16 site: base (bf16) + lora_delta(..., BF16): torch adds two bf16 tensors in fp32, rounds once
        "out1": base1 + la.lora_delta(x, a1, b1, scale, BF16),
        "out2": base2 + la.lora_delta(x, a2, b2, scale, BF16),
        # the fp32 site (wo_b, w2): base f32 + lora_delta(..., F32), x bf16
        "outf": basef + la.lora_delta(x, a1, b1, scale, F32),
        # an f32 input (lora_a's x_kind 1) on the f32 site
        "outff": basef + la.lora_delta(xf, a1, b1, scale, F32),
    }
    return t, {"R": R, "K": K, "N1": N1, "N2": N2, "rank": r, "scale": scale}


def wo_a_case(g: torch.Generator) -> tuple[dict, dict]:
    T, G, gin, gout, r, scale = 4, 4, 256, 128, 16, 2.0
    x = torch.randn(T, G, gin, generator=g).to(BF16)
    a = torch.randn(G, gin, r, generator=g) * 0.06
    b = torch.randn(G, r, gout, generator=g) * 0.06
    base = torch.randn(T, G, gout, generator=g).to(BF16)
    out = base + la.grouped_wo_a_lora_delta(x, a, b, scale, BF16)
    return {"x": x, "a": a, "b": b, "base": base, "out": out}, {"T": T, "G": G, "gin": gin, "gout": gout, "rank": r,
                                                                "scale": scale}


def swiglu_case(g: torch.Generator) -> tuple[dict, dict]:
    R, n, limit = 3, 1152, 10.0
    gg = (torch.randn(R, n, generator=g) * 6.0).to(BF16)
    u = (torch.randn(R, n, generator=g) * 6.0).to(BF16)
    # shared_expert_with_lora's activation, verbatim
    gf = gg.float().clamp(max=limit)
    uf = u.float().clamp(-limit, limit)
    hh = (F.silu(gf) * uf).to(BF16)
    return {"g": gg, "u": u, "hh": hh}, {"R": R, "n": n, "limit": limit}


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().to(F32).contiguous().numpy().tobytes()).hexdigest()


def slices(adapter: Path) -> dict:
    bd = la.load_adapter_bundle(adapter, verify=True)
    meta_bytes = (adapter / "loop.json").read_bytes()
    meta = json.loads(meta_bytes)
    files = {"entry": la._sha256(adapter / "entry.safetensors"),
             "core": la._sha256(adapter / "core" / "adapter.safetensors"),
             "coda": la._sha256(adapter / "coda" / "adapter.safetensors")}
    assert files["entry"] == meta["entry_sha256"]
    assert files["core"] == meta["adapters"]["core"]["adapter_sha256"]
    assert files["coda"] == meta["adapters"]["coda"]["adapter_sha256"]
    dg = hashlib.sha256(meta_bytes + files["entry"].encode() + files["core"].encode() + files["coda"].encode()).digest()
    digest = int.from_bytes(dg[:8], "little")
    out: dict = {"adapter": str(adapter.relative_to(ROOT)) if adapter.is_relative_to(ROOT) else str(adapter),
                 "files": files, "digest": f"{digest:016x}", "digest_rule":
                 "u64 little-endian of sha256(loop.json bytes || entry hex || core hex || coda hex)[0:8]",
                 "scale": bd.lora_scale, "core": [bd.core_start, bd.core_end], "coda": bd.coda, "layers": {}}
    e1 = bd.entries[1]
    out["entry_p1"] = {"gs": sha(e1.gs), "gm": sha(e1.gm), "a": sha(e1.a), "b": sha(e1.b), "is_zero": e1.is_zero}
    raw = {**bd.core_lora, **bd.coda_lora}
    for li in sorted(raw):
        per = {}
        for rank in (0, 1):
            sl = la.ShardedLayerLoRA(raw[li], DSV41, rank, 2, bd.lora_scale, device="cpu")
            d = {}
            for site in la.SITES:
                a, b = getattr(sl, site)
                d[f"{site}.A"] = sha(a)
                d[f"{site}.B"] = sha(b)
                d[f"{site}.A.shape"] = list(a.shape)
                d[f"{site}.B.shape"] = list(b.shape)
            d["in_a"] = sha(torch.cat((sl.wq_a[0], sl.wkv[0]), dim=1))
            d["sh_a"] = sha(torch.cat((sl.w1[0], sl.w3[0]), dim=1))
            per[str(rank)] = d
        out["layers"][str(li)] = per
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "adapters" / "r5a-000300"))
    ap.add_argument("--out", default=str(ROOT / "tmp" / "tf-next7-loop" / "zig" / "tests" / "fixtures" / "loop"))
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    torch.set_num_threads(1)  # one reduction order for the oracle's fp32 matmuls, run to run
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(args.seed)
    cases = {}
    for name, fn in (("entry", entry_case), ("lora", lora_case), ("wo_a", wo_a_case), ("swiglu", swiglu_case)):
        tensors, dims = fn(g)
        path = out / f"{name}_case.safetensors"
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
        cases[name] = {"file": path.name, "dims": dims,
                       "tensors": {k: {"dtype": str(v.dtype).removeprefix("torch."), "shape": list(v.shape)}
                                   for k, v in tensors.items()}}
    (out / "cases.json").write_text(json.dumps({"seed": args.seed, "torch": torch.__version__, "cases": cases},
                                               indent=1) + "\n")
    adapter = Path(args.adapter).resolve()
    if (adapter / "loop.json").is_file():
        (out / "slices.json").write_text(json.dumps(slices(adapter), indent=1) + "\n")
        # the adapter's loop.json beside the fixtures: the parse test runs without the 141 MB of safetensors
        (out / "loop.json").write_bytes((adapter / "loop.json").read_bytes())
    else:
        print(f"note: no adapter at {adapter}: slices.json not written", file=sys.stderr)
    for p in sorted(out.iterdir()):
        print(f"{p.stat().st_size:>10}  {p}")


if __name__ == "__main__":
    main()
