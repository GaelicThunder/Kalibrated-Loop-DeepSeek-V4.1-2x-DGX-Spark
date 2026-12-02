"""CPU tests of the DeepSeek-V4.1 loop adapter patch (patched/, SPEC.md Task A).

The patched modules run unmodified on the CPU: TensorFold's EXL3 pieces are replaced by exact fp32 stand-ins (a
linear is ``x @ W``, the routed experts the reference SwiGLU), the torch path runs (``TF_DS_KERNELS=0``), and each
loaded module's ``torch`` is a proxy that turns ``device="cuda"`` into the CPU. "fp32 families" load the same files
with ``BF16 = torch.float32`` (tolerance checks across chunkings / TP splits); "bf16 families" keep bf16
(bit-identity checks).
"""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import importlib.util
import json
import math
import os
import py_compile
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
PATCHED = ROOT / "patched"
UP = ROOT / "upstream" / "deepseek_v41"
ADAPTER = ROOT / "adapters" / "r5a-000300"
PATCHED_FILES = ("loop_adapter.py", "model.py", "graph.py", "engine.py", "app.py")

os.environ["TF_DS_KERNELS"] = "0"            # the plain-torch path
os.environ["TF_DS_KV"] = "bf16"              # (required by it)
os.environ["TF_DS_GROUPED_LINEAR"] = "0"     # mm() calls the linear itself
os.environ["TF_DS_EXACT_MM"] = "0"

sys.path.insert(0, str(ROOT / "reference" / "vllm_loop"))
from dsv41_loop import math_ops as ref  # noqa: E402  (the vllm_loop reference)

F32 = torch.float32
BF16 = torch.bfloat16


# == stand-ins for TensorFold (CPU, exact) ===========================================================================

class FakeLinear:
    """An EXL3 linear as y = x @ W (fp32 math, rounded to out_dtype)."""

    def __init__(self, w: torch.Tensor):
        self.w = w.to(F32).contiguous()
        self.k, self.n = self.w.shape

    def __call__(self, x, out=None, out_dtype=None):
        return (x.float() @ self.w).to(out_dtype or BF16)

    grouped = __call__

    @classmethod
    def from_tensors(cls, trellis, suh, svh, codebook, bias=None, device="cuda", layout="strips"):
        assert layout == "strips" and codebook in ("3inst", "mcg", "mul1")
        return cls(trellis)                      # the stand-in "trellis" is the fp32 weight itself


class FakeScratch:
    def __init__(self, ex, rows, slots, *a, prompt=False, **k):
        self.rows, self.slots, self.prompt, self.y = rows, slots, prompt, None


def fake_routed(x, pick, wts, ex, s, out, R, limit, act_mode, before_down=None):
    """Routed experts with the ACT_F32 SwiGLU (Model._moe_exact's arithmetic), slots in expert order a row."""

    assert s.slots == pick.shape[1], (s.slots, pick.shape)
    E, dt = ex.count, x.dtype
    y = torch.zeros((x.shape[0], ex.dims), dtype=F32)
    for e in sorted(set(pick.flatten().tolist())):
        rows, slot = torch.where(pick == e)
        xs = x[rows].float()
        g = (xs @ ex.keep[e]).to(dt).float().clamp(max=limit)
        u = (xs @ ex.keep[E + e]).to(dt).float().clamp(-limit, limit)
        hh = (F.silu(g) * u * wts[rows, slot, None]).to(dt)
        y.index_add_(0, rows, hh.float() @ ex.keep[2 * E + e])
    return y


def _topk_indices(score: torch.Tensor, k: int) -> torch.Tensor:   # kernels.topk_indices (pure torch)
    bits = (score + 0.0).view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(torch.int64)
    keys = (ordered << 32) | (0xFFFFFFFF - torch.arange(score.shape[-1], device=score.device, dtype=torch.int64))
    top = keys.topk(k, dim=-1, sorted=False).values
    return (0xFFFFFFFF - (top & 0xFFFFFFFF)).sort(dim=-1).values


class RequestError(Exception):
    pass


class FakeApp:
    """tensorfold.cuda.server.App: run() returns a finished reply."""

    reads_ignore_eos = False

    def __init__(self, *a, **k):
        pass

    def run(self, body, chat, emit, *, prepared=None, cancelled=None):
        return {"final": {}, "calls": None, "finish": "stop", "content": "hi", "reasoning": "", "prompt_tokens": 3,
                "completion_tokens": 2, "cached_tokens": 0, "reasoning_tokens": 0, "calls_streamed": 0,
                "stats": {"prefill_s": 0.5, "decode_s": 1.0, "tokens_per_second": 4.0, "sha256": "abcd"}}


@dataclasses.dataclass
class FakePrepared:
    prompt: list
    max_tokens: int = 1
    vision: object = None


def _module(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__path__ = []
    m.__dict__.update(attrs)
    sys.modules[name] = m
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, m)
    return m


def _install_tensorfold() -> None:
    for name in ("tensorfold", "tensorfold.cuda", "tensorfold.cuda.exl3", "tensorfold.server"):
        _module(name)
    _module("tensorfold.cuda.exl3.experts", ACT_BF16=0, ACT_F32=1, EXACT_ROWS=64, Scratch=FakeScratch,
            routed=fake_routed)
    _module("tensorfold.cuda.exl3.prefill", Workspace=lambda: None,
            matmul=lambda layer, x, out, ws: out.copy_(layer(x, out_dtype=out.dtype)))
    _module("tensorfold.cuda.exl3.linear", Exl3Linear=FakeLinear)
    _module("tensorfold.cuda.server", App=FakeApp, PreparedRequest=FakePrepared)
    _module("tensorfold.server.errors", RequestError=RequestError)


_install_tensorfold()


class _CpuTorch(types.ModuleType):
    """``torch`` with every function's ``device="cuda"`` sent to the CPU (the modules' literal devices)."""

    def __getattr__(self, name):
        attr = getattr(torch, name)
        if isinstance(attr, (types.BuiltinFunctionType, types.FunctionType)):
            def call(*a, **k):
                if k.get("device") == "cuda":
                    k["device"] = "cpu"
                return attr(*a, **k)
            return call
        return attr


CPU_TORCH = _CpuTorch("torch")
_FAMILIES: dict = {}


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    parent, _, child = name.rpartition(".")
    setattr(sys.modules[parent], child, mod)
    return mod


def family(kind: str, fp32: bool = False) -> SimpleNamespace:
    """The DeepSeek-V4.1 family's modules as a package of their own: ``kind`` "patched" (patched/) or "upstream"."""

    key = (kind, fp32)
    if key in _FAMILIES:
        return _FAMILIES[key]
    root = f"_dsv41_{kind}_{'f32' if fp32 else 'bf16'}"
    fam = root + ".deepseek_v41"
    for name in (root, fam, fam + ".cuda"):
        _module(name)
    cfg = _load(fam + ".config", UP / "config.py")
    ops = _load(fam + ".ops", UP / "ops.py")
    ops.torch = CPU_TORCH
    if fp32:
        ops.BF16 = F32
    _module(fam + ".cuda.kernels", topk_indices=_topk_indices, on=lambda name: False, DECODE_ROWS=0)
    la = _load(fam + ".cuda.loop_adapter", PATCHED / "loop_adapter.py")
    if fp32:
        la.BF16 = F32
    model = _load(fam + ".cuda.model", (PATCHED if kind == "patched" else UP / "cuda") / "model.py")
    model.torch = CPU_TORCH
    assert not model.KERNELS and not model.KV_QUANT and not model.GROUPED and not model.EXACT_MM
    ns = SimpleNamespace(config=cfg, ops=ops, la=la, model=model, engine=None, graph=None, app=None)
    if kind == "patched":
        ns.engine = _load(fam + ".cuda.engine", PATCHED / "engine.py")
        ns.engine.torch = CPU_TORCH
        ns.graph = _load(fam + ".cuda.graph", PATCHED / "graph.py")
        ns.app = _load(fam + ".cuda.app", PATCHED / "app.py")
    _FAMILIES[key] = ns
    return ns


# == a tiny synthetic DeepSeek-V4.1 =================================================================================
# 8 layers: core [4, 6), coda [6, 8). Layer 1 is the kv source (compressor + index keys) and the candidate source;
# layer 5 (core) an index layer of its own; layers 2, 4, 6 use the top-k handed on (layer 4 on pass 1: the anchor's);
# layers 0, 3, 7 window only. window 8, ring 24 slots, ratio 4.
CORE, CODA = (4, 6), [6, 7]


def tiny_cfg(fam) -> object:
    return fam.config.Cfg(
        vocab=96, dim=64, inter=32, n_layers=8, n_heads=4, head_dim=16, rope_dim=8, q_rank=32, o_rank=16, o_groups=2,
        window=8, eps=1e-6, n_routed=6, topk=2, route_scale=1.5, swiglu_limit=4.0,
        compress_ratios=[0, 4, 4, 0, 4, 4, 4, 0], kv_sources=[1], index_sources=[1, 5], idx_heads=8, idx_dim=16,
        idx_topk=2, cand_source=1, cand_blocks=3, cand_block=1, hc=4, hc_iters=3, hc_eps=1e-6, rope_theta=10000.0,
        compress_theta=160000.0, rope_factor=1.0, orig_len=0, beta_fast=32, beta_slow=1, engram_layers=[],
        engram_rows=[], engram_ngram=1, engram_vocab=0, engram_heads=0, engram_dim=0, engram_pad=2, engram_cvocab=0)


def full_weights(cfg, seed: int = 0) -> SimpleNamespace:
    g = torch.Generator().manual_seed(seed)

    def rn(*shape, s=1.0):
        return torch.randn(*shape, generator=g) * s

    D, hc, hd, E = cfg.dim, cfg.hc, cfg.head_dim, cfg.n_routed + 1
    mix = (2 + hc) * hc
    group_in = cfg.n_heads // cfg.o_groups * hd

    def hc_params():
        return (rn(mix, hc * D, s=0.05), torch.tensor([0.7, 0.7, 0.7]), rn(mix, s=0.2))

    layers = []
    for i in range(cfg.n_layers):
        L = SimpleNamespace(
            hc_attn=hc_params(), hc_ffn=hc_params(), attn_norm=1 + rn(D, s=0.1), ffn_norm=1 + rn(D, s=0.1),
            wq_a=rn(D, cfg.q_rank, s=D ** -0.5), q_norm=1 + rn(cfg.q_rank, s=0.1),
            wq_b=rn(cfg.q_rank, cfg.n_heads * hd, s=cfg.q_rank ** -0.5), wkv=rn(D, hd, s=D ** -0.5),
            kv_norm=1 + rn(hd, s=0.1), sink=rn(cfg.n_heads, s=0.5),
            wo_a=[rn(group_in, cfg.o_rank, s=group_in ** -0.5) for _ in range(cfg.o_groups)],
            wo_b=rn(cfg.o_groups * cfg.o_rank, D, s=(cfg.o_groups * cfg.o_rank) ** -0.5),
            comp_wkv=None, comp_wgate=None, comp_norm=None, idx_wq_b=None, idx_proj=None, idx_wk=None,
            idx_k_norm=None, gate_w=rn(cfg.n_routed, D, s=D ** -0.5), gate_b=rn(cfg.n_routed, s=0.1),
            w1=[rn(D, cfg.inter, s=D ** -0.5) for _ in range(E)], w3=[rn(D, cfg.inter, s=D ** -0.5) for _ in range(E)],
            w2=[rn(cfg.inter, D, s=cfg.inter ** -0.5) for _ in range(E)])
        if i in cfg.kv_sources:
            L.comp_wkv, L.comp_wgate, L.comp_norm = rn(D, hd, s=D ** -0.5), rn(D, hd, s=D ** -0.5), 1 + rn(hd, s=0.1)
        if i in cfg.index_sources:
            L.idx_wq_b = rn(cfg.q_rank, cfg.idx_heads * cfg.idx_dim, s=cfg.q_rank ** -0.5)
            L.idx_proj = rn(cfg.idx_heads, D, s=D ** -0.5)
            if i in cfg.kv_sources:
                L.idx_wk, L.idx_k_norm = rn(hd, cfg.idx_dim, s=hd ** -0.5), 1 + rn(cfg.idx_dim, s=0.1)
        layers.append(L)
    return SimpleNamespace(embed=rn(cfg.vocab, D).to(BF16), norm=1 + rn(D, s=0.1), head=rn(D, cfg.vocab, s=D ** -0.5),
                           layers=layers)


def rank_weights(full, cfg, rank: int, world: int, act=BF16) -> SimpleNamespace:
    """weights.py's split of the full weights for (rank, world)."""

    hd, Hl, gl = cfg.head_dim, cfg.n_heads // world, cfg.o_groups // world
    il, vl, E = cfg.inter // world, cfg.vocab // world, cfg.n_routed + 1
    ci = slice(rank * il, (rank + 1) * il)
    lin = lambda w: None if w is None else FakeLinear(w)            # noqa: E731
    layers = []
    for i, L in enumerate(full.layers):
        ex = SimpleNamespace(count=E, dims=cfg.dim, width=il, cb=0,
                             keep=[w[:, ci] for w in L.w1] + [w[:, ci] for w in L.w3] + [w[ci] for w in L.w2],
                             suh_g=torch.ones(E, cfg.dim), svh_g=torch.ones(E, il), suh_u=torch.ones(E, cfg.dim),
                             svh_u=torch.ones(E, il), suh_d=torch.ones(E, il), svh_d=torch.ones(E, cfg.dim))
        layers.append(SimpleNamespace(
            idx=i, ratio=cfg.compress_ratios[i], hc_attn=L.hc_attn, hc_ffn=L.hc_ffn, attn_norm=L.attn_norm,
            ffn_norm=L.ffn_norm, wq_a=lin(L.wq_a), q_norm=L.q_norm,
            wq_b=lin(L.wq_b[:, rank * Hl * hd:(rank + 1) * Hl * hd]), wkv=lin(L.wkv), kv_norm=L.kv_norm,
            sink=L.sink[rank * Hl:(rank + 1) * Hl].contiguous(),
            wo_a=[lin(L.wo_a[g]) for g in range(rank * gl, (rank + 1) * gl)],
            wo_b=lin(L.wo_b[rank * gl * cfg.o_rank:(rank + 1) * gl * cfg.o_rank]),
            comp_wkv=lin(L.comp_wkv), comp_wgate=lin(L.comp_wgate), comp_norm=L.comp_norm, idx_wq_b=lin(L.idx_wq_b),
            idx_proj=L.idx_proj, idx_wk=lin(L.idx_wk), idx_k_norm=L.idx_k_norm, gate_w=L.gate_w, gate_b=L.gate_b,
            gate_b_vl=None, experts=ex, engram_wkv=None, engram_qk=None))
    return SimpleNamespace(cfg=cfg, rank=rank, world=world, embed=full.embed.to(act), norm=full.norm,
                           head=FakeLinear(full.head[:, rank * vl:(rank + 1) * vl]), vocab_lo=rank * vl,
                           vocab_hi=(rank + 1) * vl, layers=layers, model_dir=None, dspark=None)


def write_adapter(d: Path, cfg, seed: int = 1, zero: bool = False) -> Path:
    """A sushi loop export (loop.json, entry.safetensors, core/, coda/) for the tiny model: all 8 LoRA sites."""

    g = torch.Generator().manual_seed(seed)

    def rn(*shape, s=1.0):
        return torch.randn(*shape, generator=g) * s

    D, hc, r, er = cfg.dim, cfg.hc, 4, 8
    d.mkdir(parents=True, exist_ok=True)
    entry = {}
    for q in (1, 2):
        entry[f"entry.p{q}.gs"] = rn(hc, D, s=0.8) * (0 if zero else 1)
        entry[f"entry.p{q}.gm"] = rn(hc, D, s=0.3) * (0 if zero else 1)
        entry[f"entry.p{q}.a"] = rn(2 * D, er, s=(2 * D) ** -0.5)
        entry[f"entry.p{q}.b"] = rn(er, D, s=er ** -0.5)
    save_file(entry, str(d / "entry.safetensors"))
    group_in = cfg.n_heads // cfg.o_groups * cfg.head_dim
    sites = {"attn.linears.wq_a": (D, cfg.q_rank), "attn.linears.wkv": (D, cfg.head_dim),
             "attn.linears.wq_b": (cfg.q_rank, cfg.n_heads * cfg.head_dim),
             "attn.linears.wo_b": (cfg.o_groups * cfg.o_rank, D), "ffn.shared_experts.w1": (D, cfg.inter),
             "ffn.shared_experts.w3": (D, cfg.inter), "ffn.shared_experts.w2": (cfg.inter, D)}
    sites.update({f"attn.linears.wo_a.g{k}": (group_in, cfg.o_rank) for k in range(cfg.o_groups)})
    targets = ["shexp_w1", "shexp_w2", "shexp_w3", "wkv", "wo_a", "wo_b", "wq_a", "wq_b"]
    shas = {}
    for part, layers in (("core", list(range(*CORE))), ("coda", CODA)):
        t = {}
        for L in layers:
            for site, (i, o) in sites.items():
                t[f"blocks.{L}.{site}.lora_a"] = rn(i, r, s=i ** -0.5)
                t[f"blocks.{L}.{site}.lora_b"] = rn(r, o, s=0.3 * r ** -0.5)
        (d / part).mkdir(exist_ok=True)
        save_file(t, str(d / part / "adapter.safetensors"))
        (d / part / "adapter_config.json").write_text(json.dumps(
            {"rank": r, "adapter_layers": layers, "targets": targets, "wo_a_groups": cfg.o_groups}))
        shas[part] = hashlib.sha256((d / part / "adapter.safetensors").read_bytes()).hexdigest()
    meta = {"format": "sushi-dsv41-loop-v1", "core": list(CORE), "coda": CODA, "passes": 3, "entry_rank": er,
            "hidden": D, "hc_mult": hc, "lora_rank": r, "lora_scale": 2.0, "control": False,
            "entry_sha256": hashlib.sha256((d / "entry.safetensors").read_bytes()).hexdigest(),
            "adapters": {p: {"layers": list(range(*CORE)) if p == "core" else CODA, "adapter_sha256": shas[p],
                             "targets": targets} for p in ("core", "coda")}}
    (d / "loop.json").write_text(json.dumps(meta))
    return d


# == running models ==================================================================================================

class Hub:
    """All-gather between rank threads of one process (TensorFold's NCCL gather)."""

    def __init__(self, world: int):
        self.slots = [None] * world
        self.bar = threading.Barrier(world, timeout=120)


class FakeNCCL:
    def __init__(self, hub: Hub, rank: int):
        self.hub, self.rank = hub, rank

    def all_gather(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        self.hub.slots[self.rank] = src.clone()
        self.hub.bar.wait()
        dst.copy_(torch.cat([s.reshape(-1) for s in self.hub.slots]))
        self.hub.bar.wait()


def make_models(fam, full, cfg, world: int = 1, adapter: Path | None = None, act=BF16) -> list:
    hub = Hub(world)
    out = []
    for rank in range(world):
        w = rank_weights(full, cfg, rank, world, act)
        comm = fam.model.Comm(FakeNCCL(hub, rank) if world > 1 else None, world)
        m = fam.model.Model(w, comm)
        if adapter is not None:
            m.load_loop_adapter(adapter, device="cpu")
        out.append(m)
    return out


def on_ranks(models: list, fn) -> list:
    """fn(model) on every rank at once (threads, lockstep through the gathers); every rank's result."""

    if len(models) == 1:
        return [fn(models[0])]
    res, errs = [None] * len(models), []

    def run(i):
        try:
            res[i] = fn(models[i])
        except BaseException as exc:            # noqa: BLE001
            errs.append(exc)
            models[i].comm.nccl.hub.bar.abort()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(models))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errs:
        raise errs[0]
    return res


def run_seq(m, toks: list[int], prefill: int, loop_mode: int | None = 0, chunk: int | None = None) -> torch.Tensor:
    """Logits [len(toks), V]: the first ``prefill`` tokens as a prompt (in ``chunk``-token chunks, every row's logits),
    then one decode step a token. loop_mode None: the upstream signature."""

    kw = {} if loop_mode is None else {"loop_mode": loop_mode}
    sc = m.new_cache(64)
    out = []
    chunk = chunk or prefill
    for s in range(0, prefill, chunk):
        e = min(prefill, s + chunk)
        out.append(m.forward(sc, torch.tensor(toks[s:e]), s, all_logits=True, **kw))
    for p in range(prefill, len(toks)):
        out.append(m.forward(sc, torch.tensor([toks[p]]), p, **kw))
    m._last_sc = sc
    return torch.cat(out, 0)


def toks(n: int, seed: int = 7) -> list[int]:
    return torch.randint(0, 96, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    fam = family("patched")
    cfg = tiny_cfg(fam)
    root = tmp_path_factory.mktemp("adapters")
    return SimpleNamespace(cfg=cfg, full=full_weights(cfg), adapter=write_adapter(root / "r5a", cfg),
                           zero_adapter=write_adapter(root / "zero", cfg, zero=True))


# == 1. math parity vs vllm_loop ======================================================================================

def test_entry_apply_parity_random():
    la = family("patched").la
    g = torch.Generator().manual_seed(0)
    T, hc, D, r = 5, 4, 5120, 128
    anchor = torch.randn(T, hc, D, generator=g).to(BF16)
    s = (torch.randn(T, hc, D, generator=g) * 3).to(BF16)
    gs, gm = torch.randn(hc, D, generator=g) * 0.5, torch.randn(hc, D, generator=g) * 0.1
    a, b = torch.randn(2 * D, r, generator=g) * 0.02, torch.randn(r, D, generator=g) * 0.02
    out, want = la.entry_apply(anchor, s, gs, gm, a, b), ref.entry_apply(anchor, s, gs, gm, a, b)
    assert out.dtype == BF16 and torch.equal(out, want)
    out32 = la.entry_apply(anchor.float(), s.float(), gs, gm, a, b)
    assert torch.equal(out32, ref.entry_apply(anchor.float(), s.float(), gs, gm, a, b))
    assert not torch.equal(out, anchor)


def test_entry_apply_parity_real_weights(real_bundle):
    la = family("patched").la
    g = torch.Generator().manual_seed(1)
    anchor = torch.randn(3, 4, 5120, generator=g).to(BF16)
    s = torch.randn(3, 4, 5120, generator=g).to(BF16)
    for q in (1, 2):
        e = real_bundle.entries[q]
        assert not e.is_zero
        out = la.entry_apply(anchor, s, e.gs, e.gm, e.a, e.b)
        assert torch.equal(out, ref.entry_apply(anchor, s, e.gs, e.gm, e.a, e.b))


def test_lora_delta_parity():
    la = family("patched").la
    g = torch.Generator().manual_seed(2)
    x = torch.randn(7, 96, generator=g).to(BF16)
    a, b = torch.randn(96, 16, generator=g), torch.randn(16, 40, generator=g)
    for dt in (BF16, F32):
        assert torch.equal(la.lora_delta(x, a, b, 2.0, dt), ref.lora_delta(x, a, b, 2.0, dt))
    xg = torch.randn(7, 4, 64, generator=g).to(BF16)
    ag, bg = torch.randn(4, 64, 16, generator=g), torch.randn(4, 16, 32, generator=g)
    for dt in (BF16, F32):
        assert torch.equal(la.grouped_wo_a_lora_delta(xg, ag, bg, 2.0, dt),
                           ref.grouped_wo_a_lora_delta(xg, ag, bg, 2.0, dt))


def test_parse_loop_mode():
    p = family("patched").la.parse_loop_mode
    for v, want in ((0, 0), (1, 1), (2, 2), ("0", 0), ("2", 2), ("stock", 0), ("Zero", 1), (" R5A ", 2)):
        assert p(v) == want
    for bad in (3, -1, "r4b", "", None, True, 1.0):
        with pytest.raises(ValueError):
            p(bad)


# == 2. the real R5-A adapter: load, counts, TP2 sharding =============================================================

REAL_CFG = SimpleNamespace(dim=5120, q_rank=1280, n_heads=64, head_dim=512, o_groups=8, o_rank=1024, inter=2304, hc=4,
                           n_layers=40)


@pytest.fixture(scope="module")
def real_bundle():
    if not (ADAPTER / "loop.json").is_file():
        pytest.skip("adapters/r5a-000300 not present")
    return family("patched").la.load_adapter_bundle(ADAPTER)


def test_real_adapter_loader_matches_reference(real_bundle):
    want = ref.load_loop_bundle(ADAPTER)
    b = real_bundle
    assert (b.core_start, b.core_end, b.passes, b.lora_scale) == (want.core_start, want.core_end, want.passes,
                                                                  want.lora_scale) == (24, 36, 3, 2.0)
    for q in (1, 2):
        for f in ("gs", "gm", "a", "b"):
            assert torch.equal(getattr(b.entries[q], f), getattr(want.entries[q], f))
    for mine, theirs in ((b.core_lora, want.core_lora), (b.coda_lora, want.coda_lora)):
        assert sorted(mine) == sorted(theirs)
        for L in mine:
            for site in ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2"):
                for x, y in zip(getattr(mine[L], site), getattr(theirs[L], site)):
                    assert torch.equal(x, y), (L, site)


def test_real_adapter_runtime_counts():
    la = family("patched").la
    rt = la.load_loop_runtime(ADAPTER, REAL_CFG, rank=1, world=2, device="cpu")
    assert (rt.core_start, rt.core_end, rt.coda_layers, rt.passes, rt.scale) == (24, 36, [36, 37, 38, 39], 3, 2.0)
    assert sorted(rt.core_lora) == list(range(24, 36)) and sorted(rt.coda_lora) == [36, 37, 38, 39]
    assert rt.get_entry(1) is rt.entries[1] and rt.get_entry(2) is rt.entries[2] and rt.get_entry(7) is rt.entries[2]
    with pytest.raises(ValueError):
        rt.get_entry(0)
    for lora in list(rt.core_lora.values()) + list(rt.coda_lora.values()):
        assert lora.scale == 2.0 and lora.has_shared_expert_lora()
        for site in ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2"):
            a, b = getattr(lora, site)
            assert a.dtype == b.dtype == F32 and a.is_contiguous() and b.is_contiguous()


def test_real_adapter_sha_check(tmp_path):
    la = family("patched").la
    d = tmp_path / "bad"
    d.mkdir()
    (d / "loop.json").write_text((ADAPTER / "loop.json").read_text())
    data = bytearray((ADAPTER / "entry.safetensors").read_bytes())
    data[-1] ^= 1
    (d / "entry.safetensors").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256"):
        la.load_adapter_bundle(d)


def test_real_adapter_tp2_sharding(real_bundle):
    la = family("patched").la
    c = REAL_CFG
    shapes = {"wq_a": ((5120, 16), (16, 1280)), "wkv": ((5120, 16), (16, 512)), "wq_b": ((1280, 16), (16, 16384)),
              "wo_a": ((4, 4096, 16), (4, 16, 1024)), "wo_b": ((4096, 16), (16, 5120)),
              "w1": ((5120, 16), (16, 1152)), "w3": ((5120, 16), (16, 1152)), "w2": ((1152, 16), (16, 5120))}
    g = torch.Generator().manual_seed(3)
    T = 3
    x = (torch.randn(T, 5120, generator=g) * 0.1).to(BF16)
    qr = (torch.randn(T, 1280, generator=g) * 0.1).to(BF16)
    og = (torch.randn(T, 8, 4096, generator=g) * 0.1).to(BF16)
    u = (torch.randn(T, 8192, generator=g) * 0.1).to(BF16)
    hh = (torch.randn(T, 2304, generator=g) * 0.1).to(BF16)
    worst = 0.0
    layers = {**real_bundle.core_lora, **real_bundle.coda_lora}
    assert sorted(layers) == list(range(24, 40))
    for L, raw in layers.items():
        tp1 = la.ShardedLayerLoRA(raw, c, 0, 1, 2.0, "cpu")
        tp2 = [la.ShardedLayerLoRA(raw, c, r, 2, 2.0, "cpu") for r in (0, 1)]
        for site, (sa, sb) in shapes.items():
            for sh in tp2:
                assert tuple(getattr(sh, site)[0].shape) == sa and tuple(getattr(sh, site)[1].shape) == sb, (L, site)

        def d(sh, site, inp):
            return la.lora_delta(inp, getattr(sh, site)[0], getattr(sh, site)[1], sh.scale, F32)

        checks = []
        for site, inp in (("wq_a", x), ("wkv", x)):                        # replicated
            checks.append((d(tp2[0], site, inp), d(tp1, site, inp)))
            assert torch.equal(d(tp2[0], site, inp), d(tp2[1], site, inp))
        for site, inp in (("wq_b", qr), ("w1", x), ("w3", x)):              # output columns: concatenated
            checks.append((torch.cat([d(sh, site, inp) for sh in tp2], -1), d(tp1, site, inp)))
        wo_a = [la.grouped_wo_a_lora_delta(og[:, 4 * r:4 * r + 4], *tp2[r].wo_a, 2.0, F32) for r in (0, 1)]
        checks.append((torch.cat(wo_a, 1), la.grouped_wo_a_lora_delta(og, *tp1.wo_a, 2.0, F32)))
        checks.append((d(tp2[0], "wo_b", u[:, :4096]) + d(tp2[1], "wo_b", u[:, 4096:]), d(tp1, "wo_b", u)))
        checks.append((d(tp2[0], "w2", hh[:, :1152]) + d(tp2[1], "w2", hh[:, 1152:]), d(tp1, "w2", hh)))
        for got, want in checks:
            assert got.shape == want.shape
            worst = max(worst, (got - want).abs().max().item())
    assert worst < 1e-5, worst


# == 3. the synthetic model end to end ================================================================================

def test_mode0_bitwise_matches_upstream(tiny):
    up = make_models(family("upstream"), tiny.full, tiny.cfg)[0]
    pa = make_models(family("patched"), tiny.full, tiny.cfg, adapter=tiny.adapter)[0]
    seq = toks(30)
    want = run_seq(up, seq, 12, loop_mode=None)
    got = run_seq(pa, seq, 12, loop_mode=0)
    assert torch.equal(got, want)
    assert torch.equal(run_seq(pa, seq, 12, loop_mode=0, chunk=5), run_seq(up, seq, 12, loop_mode=None, chunk=5))
    assert all(not r.any() for r in pa._last_sc.pass_ring[1].values())      # mode 0 never touches pass 1's rings


@pytest.mark.parametrize("chunk", [None, 5])
def test_mode1_bitwise_identity(tiny, chunk):
    fam = family("patched")
    m = make_models(fam, tiny.full, tiny.cfg, adapter=tiny.adapter)[0]
    seq = toks(30)
    stock = run_seq(m, seq, 12, loop_mode=0, chunk=chunk)
    zero = run_seq(m, seq, 12, loop_mode=1, chunk=chunk)
    assert torch.equal(zero, stock)
    sc = m._last_sc
    for lid in range(*CORE):                       # pass 1 wrote its own rings, with pass 0's bits
        assert sc.pass_ring[1][lid].any() and torch.equal(sc.pass_ring[1][lid], sc.ring[lid])
        assert sc.pass_ring[1][lid].data_ptr() != sc.ring[lid].data_ptr()
    # the zero-gate adapter at loop_mode 2 is identity too only without LoRA: R5-A's LoRA makes 2 differ
    r5a = run_seq(m, seq, 12, loop_mode=2, chunk=chunk)
    assert torch.isfinite(r5a).all() and (r5a - stock).abs().max() > 1e-2


def test_mode1_needs_anchor_state(tiny, monkeypatch):
    """Negative controls: pass 1 entering without the anchor's pre mix or its top-k is not the identity."""

    fam = family("patched")
    m = make_models(fam, tiny.full, tiny.cfg, adapter=tiny.adapter)[0]
    seq = toks(20)
    stock = run_seq(m, seq, 12, loop_mode=0)
    turn = fam.model.Model.loop_turn

    def keep_pre(self, loop_mode, pass_idx, h, pre, shared, anchor):
        h2, pre2, anchor2 = turn(self, loop_mode, pass_idx, h, pre, shared, anchor)
        return h2, (pre if pass_idx else pre2), anchor2

    def keep_topk(self, loop_mode, pass_idx, h, pre, shared, anchor):
        topk = shared.get("topk")
        out = turn(self, loop_mode, pass_idx, h, pre, shared, anchor)
        if pass_idx:
            shared["topk"] = topk
        return out

    for broken in (keep_pre, keep_topk):
        monkeypatch.setattr(fam.model.Model, "loop_turn", broken)
        assert not torch.equal(run_seq(m, seq, 12, loop_mode=1), stock), broken.__name__
    monkeypatch.setattr(fam.model.Model, "loop_turn", turn)
    assert torch.equal(run_seq(m, seq, 12, loop_mode=1), stock)


def test_zero_adapter_mode2_without_lora_is_identity(tiny):
    """A zeroed entry gate at loop_mode 2 with the LoRA dropped: the stock logits bit for bit (entry_apply's
    identity at gs = gm = 0)."""

    m = make_models(family("patched"), tiny.full, tiny.cfg, adapter=tiny.zero_adapter)[0]
    m.loop.core_lora.clear()
    m.loop.coda_lora.clear()
    seq = toks(20)
    assert torch.equal(run_seq(m, seq, 12, loop_mode=2), run_seq(m, seq, 12, loop_mode=0))


@pytest.mark.parametrize("prompt", [1, 5, 13])
def test_mode2_prefill_matches_decode(tiny, prompt):
    """loop_mode 2 over 30 tokens (window 8, ring 24, compressed groups of 4): one full prefill vs a prompt then
    single-token decode steps (fp32 family: the remaining difference is matmul blocking)."""

    fam = family("patched", fp32=True)
    m = make_models(fam, tiny.full, tiny.cfg, adapter=tiny.adapter, act=F32)[0]
    seq = toks(30, seed=11)
    full = run_seq(m, seq, 30, loop_mode=2)
    stepped = run_seq(m, seq, prompt, loop_mode=2)
    chunked = run_seq(m, seq, 30, loop_mode=2, chunk=7)
    assert (full - stepped).abs().max().item() < 1e-5
    assert (full - chunked).abs().max().item() < 1e-5
    stock = run_seq(m, seq, 30, loop_mode=0)
    assert (full - stock).abs().max().item() > 1e-2


@pytest.mark.parametrize("fp32", [True, False])
def test_mode2_tp2_matches_tp1(tiny, fp32):
    fam = family("patched", fp32=fp32)
    act = F32 if fp32 else BF16
    seq = toks(18, seed=5)
    tp1 = run_seq(make_models(fam, tiny.full, tiny.cfg, adapter=tiny.adapter, act=act)[0], seq, 12, loop_mode=2)
    ranks = make_models(fam, tiny.full, tiny.cfg, world=2, adapter=tiny.adapter, act=act)
    assert ranks[0].loop.core_lora[4].wq_b[1].shape[1] == ranks[0].Hl * tiny.cfg.head_dim
    r0, r1 = on_ranks(ranks, lambda m: run_seq(m, seq, 12, loop_mode=2))
    assert torch.equal(r0, r1)                                             # both ranks hold the same bits
    err = (r0 - tp1).abs().max().item()
    if fp32:
        assert err < 1e-5, err
    else:                                                                  # bf16: rounding flips of the split sums
        assert err < 0.1 * tp1.abs().max().item(), err
    stock = on_ranks(ranks, lambda m: run_seq(m, seq, 12, loop_mode=0))[0]
    assert (r0 - stock).abs().max() > 1e-2


def test_loop_mode_validation(tiny):
    fam = family("patched")
    m = make_models(fam, tiny.full, tiny.cfg)[0]                           # no adapter
    sc = m.new_cache(64)
    assert sc.pass_ring == {}
    with pytest.raises(ValueError, match="adapter"):
        m.forward(sc, torch.tensor([1, 2]), 0, loop_mode=2)
    with pytest.raises(AssertionError):                                   # default core (24, 36) > 8 layers
        m.forward(sc, torch.tensor([1, 2]), 0, loop_mode=1)
    mt = make_models(fam, tiny.full, dataclasses.replace(tiny.cfg, dspark_taps=[5, 6]), adapter=tiny.adapter)[0]
    with pytest.raises(ValueError, match="overlap loop core"):              # a tap layer inside the core [4, 6)
        mt.forward(mt.new_cache(64), torch.tensor([1, 2]), 0, taps=[], loop_mode=1)
    sched, cs = m.schedule(0)
    assert cs == -1 and [(lay.idx, p, lo) for lay, p, lo in sched] == [(i, 0, None) for i in range(8)]
    ma = make_models(fam, tiny.full, tiny.cfg, adapter=tiny.adapter)[0]
    assert set(ma.new_cache(64).pass_ring[1]) == {4, 5}
    sched, cs = ma.schedule(2)
    assert cs == 4 and [(lay.idx, p) for lay, p, _ in sched] == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0),
                                                                    (4, 1), (5, 1), (6, 0), (7, 0)]
    assert [lo is None for _, _, lo in sched] == [True] * 6 + [False] * 4
    assert all(lo is None for _, _, lo in ma.schedule(1)[0])


def test_load_asserts_core_sources(tiny, tmp_path):
    fam = family("patched")
    cfg = dataclasses.replace(tiny.cfg, kv_sources=[1, 5])
    m = fam.model.Model(rank_weights(tiny.full, cfg, 0, 1), fam.model.Comm(None, 1))
    with pytest.raises(AssertionError):
        m.load_loop_adapter(tiny.adapter, device="cpu")
    cfg = dataclasses.replace(tiny.cfg, cand_source=4)
    m = fam.model.Model(rank_weights(tiny.full, cfg, 0, 1), fam.model.Comm(None, 1))
    with pytest.raises(AssertionError):
        m.load_loop_adapter(tiny.adapter, device="cpu")


# == score_nll, the engine's header, graph keys, the app =============================================================

def _engine(fam, model):
    e = fam.engine.DsEngine.__new__(fam.engine.DsEngine)
    e.model, e.sc, e.limit, e.max_rows, e.rank, e.world = model, None, 64, 1, 0, 1
    e.quiet, e.concurrent, e.scheduler, e.multi, e.drafter, e.runner = True, False, None, None, None, None
    e.default_loop_mode, e.request = 0, threading.local()
    return e


@pytest.mark.parametrize("loop_mode", [0, 2])
def test_score_nll_multichunk_matches_single_shot(tiny, monkeypatch, loop_mode):
    fam = family("patched", fp32=True)
    m = make_models(fam, tiny.full, tiny.cfg, adapter=tiny.adapter, act=F32)[0]
    eng = _engine(fam, m)
    seq, start = toks(30, seed=3), 3
    monkeypatch.setattr(fam.engine, "PREFILL_CHUNK", 7)
    res = eng.score_nll(seq, loop_mode=loop_mode, start_pos=start)
    sc = m.new_cache(64)
    logits = m.forward(sc, torch.tensor(seq), 0, all_logits=True, loop_mode=loop_mode)
    want = F.cross_entropy(logits[start - 1:-1], torch.tensor(seq[start:]), reduction="mean").item()
    assert res["n_tokens"] == len(seq) - start and res["loop_mode"] == loop_mode
    assert abs(res["mean_nll"] - want) < 1e-5, (res["mean_nll"], want)
    assert res["ppl"] == math.exp(res["mean_nll"]) and abs(res["ppl"] / math.exp(want) - 1) < 1e-5
    lp = torch.log_softmax(logits[-1], -1)
    assert [t for t, _ in res["last_top5"]] == lp.topk(5).indices.tolist()
    assert max(abs(v - w) for (_, v), w in zip(res["last_top5"], lp.topk(5).values.tolist())) < 1e-5
    for chunk_start in (1, 7, 8, 29):                                      # starts on / beside chunk boundaries
        r = eng.score_nll(seq, loop_mode=loop_mode, start_pos=chunk_start)
        w = F.cross_entropy(logits[chunk_start - 1:-1], torch.tensor(seq[chunk_start:]), reduction="sum").item()
        assert r["n_tokens"] == 30 - chunk_start and abs(r["total_nll"] - w) < 1e-4 * max(1.0, abs(w))
    with pytest.raises(ValueError):
        eng.score_nll(seq, loop_mode=loop_mode, start_pos=30)


def test_engine_header_lockstep(tiny, monkeypatch):
    """Rank 0's shared header (generate and score_nll) is what follow() unpacks on a worker: same steps, same mode."""

    fam = family("patched")
    m = make_models(fam, tiny.full, tiny.cfg, adapter=tiny.adapter)[0]
    lead, worker = _engine(fam, m), _engine(fam, m)
    wire, calls = [], []
    lead._share = lambda v: wire.append(list(v)) or list(v)
    lead._run = lambda *a, **k: calls.append(("lead_run", k.get("loop_mode"))) or {}
    lead._run_nll = lambda p, mode, s: calls.append(("lead_nll", mode, s)) or {}
    lead.request.loop_mode = 2
    lead.generate([5, 6, 7], 4, None, lambda new: None)
    lead.score_nll([5, 6, 7, 8], loop_mode=1, start_pos=2)
    assert [len(wire[0]), len(wire[2])] == [14, 14] and wire[0][-2:] == [2, -1] and wire[2][-2:] == [1, 2]

    feed = list(wire)

    def share(_):
        if not feed:
            raise EOFError
        return feed.pop(0)

    worker._share = share
    worker._run = lambda *a, **k: calls.append(("worker_run", k.get("loop_mode"))) or {}
    worker._run_nll = lambda p, mode, s: calls.append(("worker_nll", mode, s)) or {}
    monkeypatch.setitem(sys.modules, "tensorfold.engine.exact_sampling", types.SimpleNamespace(Sampling=None))
    monkeypatch.setitem(sys.modules, "tensorfold.engine", types.ModuleType("tensorfold.engine"))
    with pytest.raises(EOFError):
        worker.follow()
    assert calls == [("lead_run", 2), ("lead_nll", 1, 2), ("worker_run", 2), ("worker_nll", 1, 2)]
    lead.request.loop_mode = 5
    with pytest.raises(ValueError):
        lead.generate([5, 6, 7], 4, None, lambda new: None)


def test_graph_runner_keys(tiny, monkeypatch):
    fam = family("patched")
    g = fam.graph
    made = []

    class FakeDecoder:
        def __init__(self, model, sc, rows, bucket, taps, loop_mode=0):
            made.append((loop_mode, rows, bucket, taps))
            self.ids, self.pos, self.e_in, self.taps = torch.zeros(rows, dtype=torch.long), \
                torch.zeros(rows, dtype=torch.long), {}, None

        def capture(self, pool):
            pass

        def run(self, ids, start, e_rows):
            return ("logits", len(made))

    class GraphTorch(_CpuTorch):
        cuda = SimpleNamespace(graph_pool_handle=lambda: "pool", synchronize=lambda: None, memory_reserved=lambda: 0)

    monkeypatch.setattr(g, "StaticDecoder", FakeDecoder)
    monkeypatch.setattr(g, "torch", GraphTorch("torch"))
    for adapter, modes in ((None, [0]), (tiny.adapter, [0, 2])):
        made.clear()
        m = make_models(fam, tiny.full, tiny.cfg, adapter=adapter)[0]
        sc = m.new_cache(4096)
        runner = g.GraphRunner(m, 1)
        runner.warm(sc, 4096)
        buckets = runner.buckets(4096, sc.cap)
        assert set(runner.graphs) == {(mode, 1, b, False) for b in buckets for mode in modes}
        n = len(made)
        runner.forward(sc, [3], 100, False, loop_mode=0)
        assert len(made) == n                                              # warmed: replayed
        if adapter is not None:
            runner.forward(sc, [3], 100, False, loop_mode=2)
            assert len(made) == n and runner.captures == 0
            runner.forward(sc, [3], 100, False, loop_mode=1)                 # Gate 0: captured lazily
            assert made[-1] == (1, 1, g.bucket_for(101, sc.cap), False) and runner.captures == 1


def test_app_loop_requests(tiny, tmp_path, monkeypatch):
    fam = family("patched")
    la = fam.la
    log = tmp_path / "canary.jsonl"
    monkeypatch.setenv("TF_DS_CANARY_LOG", str(log))
    scored = []

    class Turns:
        def take(self, background, cancelled):
            scored.append("take")

        def give(self):
            scored.append("give")

    def check(mode):
        mode = la.parse_loop_mode(mode)
        if mode == 2 and engine.loop is None:
            raise ValueError("needs the adapter")
        return mode

    engine = SimpleNamespace(default_loop_mode=0, request=threading.local(), concurrent=False, loop=object(),
                             check_loop_mode=check)
    engine.score_nll = lambda prompt, loop_mode, start_pos: scored.append((list(prompt), loop_mode, start_pos)) or {
        "mean_nll": 1.25, "total_nll": 2.5, "n_tokens": 2, "ppl": 3.49, "last_top5": [[1, -0.1]],
        "loop_mode": loop_mode, "prefill_s": 0.25}
    app = fam.app.DsApp.__new__(fam.app.DsApp)
    app.engine = engine
    app.prepare = lambda body, chat: FakePrepared(prompt=[9, 8, 7])
    app._turns = lambda: Turns()

    out = app.run({"loop_mode": "r5a", "loop_nll": True, "loop_nll_start": 1}, False, lambda d: True)
    assert scored == ["take", ([9, 8, 7], 2, 1), "give"]
    assert json.loads(out["content"])["mean_nll"] == 1.25 and out["final"] == {"content": out["content"]}
    assert (out["prompt_tokens"], out["completion_tokens"], out["finish"]) == (3, 0, "stop")
    out = app.run({"temperature": 0}, True, lambda d: True)
    assert engine.request.loop_mode == 0 and out["content"] == "hi"
    with pytest.raises(RequestError):
        app.run({"loop_mode": "bogus"}, True, lambda d: True)
    with pytest.raises(RequestError):
        app.run({"loop_mode": 1, "loop_nll": True, "loop_nll_start": 3}, False, lambda d: True)
    engine.loop = None
    with pytest.raises(RequestError):
        app.run({"loop_mode": 2}, True, lambda d: True)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [x["kind"] for x in lines] == ["nll", "generate"]
    keys = {"ts", "loop_mode", "prompt_tokens", "completion_tokens", "prefill_s", "decode_s", "tok_s",
            "finish_reason", "sha256"}
    assert all(keys <= set(x) for x in lines)
    assert lines[0]["loop_mode"] == 2 and lines[1] | {"ts": 0} == {
        "ts": 0, "kind": "generate", "loop_mode": 0, "prompt_tokens": 3, "completion_tokens": 2, "prefill_s": 0.5,
        "decode_s": 1.0, "tok_s": 4.0, "finish_reason": "stop", "sha256": "abcd"}


# == DSpark (MTP drafts) under the looped modes: taps, verify windows, rollback, the engine, graphs, the app ==========
TAPS = [6, 7]                                       # the coda (core_end 6): DeepSeek-V4.1's 37, 38, 39 past core_end 36


def taps_cfg(tiny, taps=TAPS):
    return dataclasses.replace(tiny.cfg, dspark_taps=list(taps))


def serial_taps(m, seq: list[int], prompt: int, loop_mode: int, cap: int = 64) -> tuple:
    """(logits [T, V], taps [T, len(TAPS) * dim]): ``prompt`` tokens as one prefill, then one token a step."""

    sc = m.new_cache(cap)
    taps: list = []
    lg = [m.forward(sc, torch.tensor(seq[:prompt]), 0, all_logits=True, taps=taps, loop_mode=loop_mode)]
    tp = [torch.cat(taps, -1)]
    for p in range(prompt, len(seq)):
        taps = []
        lg.append(m.forward(sc, torch.tensor([seq[p]]), p, taps=taps, loop_mode=loop_mode))
        tp.append(torch.cat(taps, -1))
    return torch.cat(lg, 0), torch.cat(tp, 0)


ACCEPT = (0, 2, 5, 1, 0, 3, 4)


def spec_taps(m, seq: list[int], prompt: int, loop_mode: int, k: int = 5, cap: int = 64) -> tuple:
    """The same rows through verify windows of 1 + k: each round accepts the next ACCEPT count of true drafts, the
    rejected ones bogus (never the true next token), and rolls the cache back to P + a + 1 (engine._spec's rule).
    -> (logits [T, V], taps [T, ...]) of the accepted rows, the window sizes used."""

    sc = m.new_cache(cap)
    taps: list = []
    lg = [m.forward(sc, torch.tensor(seq[:prompt]), 0, all_logits=True, taps=taps, loop_mode=loop_mode)]
    tp = [torch.cat(taps, -1)]
    P, r, sizes = prompt, 0, []
    while P < len(seq):
        a = min(ACCEPT[r % len(ACCEPT)], len(seq) - P - 1)
        r += 1
        window = seq[P:P + 1 + a]
        window += [(seq[P + a + 1] + 1 + j) % 96 if P + a + 1 < len(seq) else (7 * j + 3) % 96
                   for j in range(k - a)]
        assert len(window) == k + 1 and (a == k or P + a + 1 >= len(seq) or window[a + 1] != seq[P + a + 1])
        taps = []
        out = m.forward(sc, torch.tensor(window), P, all_logits=True, taps=taps, loop_mode=loop_mode)
        t = torch.cat(taps, -1)
        assert out.shape[0] == t.shape[0] == k + 1
        lg.append(out[:a + 1])
        tp.append(t[:a + 1])
        sizes.append(a)
        sc.length = P + a + 1                         # rollback: the rejected rows' cache entries are rewritten later
        P += a + 1
    return torch.cat(lg, 0), torch.cat(tp, 0), sizes


def test_loop_taps_tail_and_overlap_guard(tiny):
    seq = toks(20, seed=13)
    fam = family("patched")
    m = make_models(fam, tiny.full, taps_cfg(tiny), adapter=tiny.adapter)[0]
    got = {}
    for mode in (0, 1, 2):
        taps: list = []
        m.forward(m.new_cache(64), torch.tensor(seq), 0, all_logits=True, taps=taps, loop_mode=mode)
        assert m.taps_start == 0                                           # the torch path sets it too
        assert len(taps) == len(TAPS) and all(t.shape == (len(seq), tiny.cfg.dim) and t.dtype == BF16 for t in taps)
        got[mode] = torch.cat(taps, -1)
    assert torch.equal(got[1], got[0])                                     # zero gate: the stock taps, bit for bit
    assert torch.isfinite(got[2].float()).all() and (got[2].float() - got[0].float()).abs().max() > 1e-2
    # a tap layer inside the core would run twice: refused by the eager path and by the graph decoder
    for bad in ([5, 6], [3, 7], [4]):
        mb = make_models(fam, tiny.full, taps_cfg(tiny, bad), adapter=tiny.adapter)[0]
        for mode in (1, 2):
            with pytest.raises(ValueError, match="overlap loop core"):
                mb.forward(mb.new_cache(64), torch.tensor(seq[:4]), 0, taps=[], loop_mode=mode)
        mb.forward(mb.new_cache(64), torch.tensor(seq[:4]), 0, taps=[], loop_mode=0)     # stock: any tap layer
        with pytest.raises(AssertionError, match="overlap loop core"):
            fam.graph.StaticDecoder(mb, mb.new_cache(64), 6, 1024, True, loop_mode=2)
        mb.forward(mb.new_cache(64), torch.tensor(seq[:4]), 0, loop_mode=2)              # no taps: served
    g = fam.graph
    saved = g.torch
    g.torch = CPU_TORCH
    try:
        d = g.StaticDecoder(m, m.new_cache(64), 6, 1024, True, loop_mode=2)          # coda taps: accepted
        assert d.want_taps and d.loop_mode == 2 and d.ids.shape == (6,)
    finally:
        g.torch = saved


def test_loop_verify_window_and_pass_ring_rollback(tiny):
    """1 + 5 draft verify windows with partial acceptance and rollback over 48 positions (window 8, ring 24: both
    sc.ring and the pass-1 rings wrap twice) against one-token steps: the accepted rows' logits and taps."""

    seq = toks(48, seed=17)
    prompt = 5
    f32 = family("patched", fp32=True)
    m = make_models(f32, tiny.full, taps_cfg(tiny), adapter=tiny.adapter, act=F32)[0]
    assert m.new_cache(64).ring_size == tiny.cfg.window + f32.model.RING_EXTRA == 24 and len(seq) >= 2 * 24
    want_lg, want_tp = serial_taps(m, seq, prompt, 2)
    got_lg, got_tp, sizes = spec_taps(m, seq, prompt, 2)
    assert {0, 5} <= set(sizes) and any(0 < a < 5 for a in sizes) and len(sizes) > len(ACCEPT)
    assert got_lg.shape == want_lg.shape == (48, 96) and got_tp.shape == want_tp.shape
    assert (got_lg - want_lg).abs().max().item() < 1e-4
    assert (got_tp - want_tp).abs().max().item() < 1e-4
    stock_lg, _ = serial_taps(m, seq, prompt, 0)
    assert (got_lg - stock_lg).abs().max().item() > 1e-2                  # R5-A really ran
    bf = family("patched")
    mb = make_models(bf, tiny.full, taps_cfg(tiny), adapter=tiny.adapter)[0]
    # bf16: the zero gate's verify windows with rollback are the stock windows bit for bit, logits and taps
    z_lg, z_tp, _ = spec_taps(mb, seq, prompt, 1)
    s_lg, s_tp, _ = spec_taps(mb, seq, prompt, 0)
    assert torch.equal(z_lg, s_lg) and torch.equal(z_tp, s_tp)
    # (a 6-row window is not the 1-row step's bits on the CPU stand-ins, even stock: x @ W's blocking depends on the
    # row count; the zero gate serial is the stock serial bit for bit, and the windows sit within bf16 of it)
    ser_lg, ser_tp = serial_taps(mb, seq, prompt, 0)
    zs_lg, zs_tp = serial_taps(mb, seq, prompt, 1)
    assert torch.equal(zs_lg, ser_lg) and torch.equal(zs_tp, ser_tp)
    assert (z_lg - ser_lg).abs().max().item() < 0.05 * ser_lg.abs().max().item()


class MockDrafter:
    """dspark.Drafter's interface: draft() returns ``k`` tokens whose first ``a`` (cycling through ``accept``) are the
    target's own continuation (``truth``: position -> token) and the rest wrong; absorb() records each call."""

    def __init__(self, truth: dict, accept=(0, 2, 5, 1, 5, 3), k: int = 5):
        self.truth, self.accept, self.k = truth, accept, k
        self.absorbs: list = []
        self.rounds = 0

    def new_cache(self):
        return SimpleNamespace(absorbed=0)

    def draft(self, dc, sc, token, q0):
        assert dc.absorbed == q0 == sc.length, (dc.absorbed, q0, sc.length)
        a = self.accept[self.rounds % len(self.accept)]
        self.rounds += 1
        out = []
        for j in range(self.k):
            t = self.truth.get(q0 + 1 + j, 0)
            out.append(t if j < a else (t + 1 + j) % 96)
        return out, torch.full((self.k,), 0.5)

    def absorb(self, dc, sc, taps, start):
        assert start == dc.absorbed, (start, dc.absorbed)
        self.absorbs.append((start, taps.clone()))
        dc.absorbed = start + taps.shape[0]


@pytest.mark.parametrize("loop_mode", [0, 2])
def test_engine_spec_with_loop_mode(tiny, monkeypatch, loop_mode):
    fam = family("patched", fp32=True)
    m = make_models(fam, tiny.full, taps_cfg(tiny), adapter=tiny.adapter, act=F32)[0]
    monkeypatch.setitem(sys.modules, "tensorfold.cuda.sampling",
                        types.SimpleNamespace(sample_rows=lambda lg, positions, sampling: lg.argmax(-1).tolist()))
    monkeypatch.setattr(fam.engine, "ADAPTIVE", False)
    prompt, max_tokens = toks(7, seed=23), 30
    eng = _engine(fam, m)
    eng.eos, eng.drafts, eng.max_rows, eng.dc = (1,), 5, 6, None
    eng.drafter = MockDrafter({})
    serial: list = []
    st0 = eng._run(prompt, max_tokens, None, False, serial.extend, False, loop_mode=loop_mode)
    assert len(serial) == max_tokens and "rounds" not in st0
    L = len(prompt)
    eng.drafter = d = MockDrafter({L + i: t for i, t in enumerate(serial)})
    spec: list = []
    st = eng._run(prompt, max_tokens, None, False, spec.extend, True, loop_mode=loop_mode)
    assert spec == serial                                                 # drafted output == serial output
    assert st["loop_mode"] == loop_mode and st["sha256"] == st0["sha256"]
    assert {"rounds", "drafted", "accepted", "draft_ms", "verify_ms", "absorb_ms"} <= set(st)
    assert st["rounds"] == d.rounds and st["accepted"] < st["drafted"]
    # absorb: the prompt's taps at 0, then each round's first a + 1 window rows at P, contiguous to the end
    seq = prompt + serial
    _, want = serial_taps(m, seq, L, loop_mode)
    starts = [s for s, _ in d.absorbs]
    assert starts[0] == 0 and d.absorbs[0][1].shape[0] == L
    rows = [t.shape[0] for _, t in d.absorbs[1:]]
    assert len(rows) == st["rounds"] and sum(r - 1 for r in rows) == st["accepted"]
    assert {1, 6} <= set(rows) and any(1 < r < 6 for r in rows)          # a = 0, partial and all 5 drafts
    for s, t in d.absorbs:
        assert t.shape[1] == len(TAPS) * tiny.cfg.dim
        assert (t - want[s:s + t.shape[0]]).abs().max().item() < 1e-4, s
    assert starts[-1] + d.absorbs[-1][1].shape[0] in (len(seq) - 1, len(seq))      # (a cut last round)


def test_graph_runner_mtp_loop_keys(tiny, monkeypatch):
    fam = family("patched")
    g = fam.graph
    made = []

    class FakeDecoder:
        def __init__(self, model, sc, rows, bucket, taps, loop_mode=0):
            made.append((loop_mode, rows, bucket, taps))
            self.ids, self.pos, self.e_in = torch.zeros(rows, dtype=torch.long), torch.zeros(rows, dtype=torch.long), {}
            self.taps = torch.zeros(rows, 1) if taps else None

        def capture(self, pool):
            pass

        def run(self, ids, start, e_rows):
            return torch.zeros(len(ids), 1)

    class GraphTorch(_CpuTorch):
        cuda = SimpleNamespace(graph_pool_handle=lambda: "pool", synchronize=lambda: None, memory_reserved=lambda: 0)

    monkeypatch.setattr(g, "StaticDecoder", FakeDecoder)
    monkeypatch.setattr(g, "torch", GraphTorch("torch"))
    for adapter, modes in ((None, [0]), (tiny.adapter, [0, 2])):
        made.clear()
        m = make_models(fam, tiny.full, taps_cfg(tiny), adapter=adapter)[0]
        sc = m.new_cache(4096)
        runner = g.GraphRunner(m, 6)
        info = runner.warm(sc, 4096)
        buckets = runner.buckets(4096, sc.cap)
        want = {(mode, n, b, n > 1) for b in buckets for n in range(1, 7) for mode in modes}
        assert set(runner.graphs) == want and info["graphs"] == len(want) == len(made)
        assert made[0] == (0, 6, buckets[0], True)                         # the largest window and bucket first
        if adapter is not None:
            assert made[len(range(1, 7))] == (2, 6, buckets[0], True)    # then loop_mode 2's at the same bucket
        assert runner.warm(sc, 4096)["graphs"] == 0                       # nothing left to capture
        n = len(made)
        for mode in modes:
            for rows in (6, 3, 1):
                _, taps = runner.forward(sc, list(range(rows)), 200, rows > 1, loop_mode=mode)
                assert (taps is not None) == (rows > 1)
        assert len(made) == n and runner.captures == 0                    # every verify window replayed


def test_app_canary_log_mtp_fields(tiny, tmp_path, monkeypatch):
    fam = family("patched")
    log = tmp_path / "canary.jsonl"
    monkeypatch.setenv("TF_DS_CANARY_LOG", str(log))
    engine = SimpleNamespace(default_loop_mode=0, request=threading.local(), concurrent=False, loop=object(),
                             check_loop_mode=fam.la.parse_loop_mode)
    app = fam.app.DsApp.__new__(fam.app.DsApp)
    app.engine = engine
    spec = {"prefill_s": 0.5, "decode_s": 1.0, "tokens_per_second": 4.0, "sha256": "ef01", "rounds": 7,
            "drafted": 35, "accepted": 20, "draft_ms": 1.5, "verify_ms": 30.25, "absorb_ms": 0.75}
    base = FakeApp.run(None, {}, False, None)
    monkeypatch.setattr(FakeApp, "run", lambda self, body, chat, emit, **k: {**base, "stats": dict(spec)})
    app.run({"loop_mode": "r5a"}, True, lambda d: True)
    monkeypatch.setattr(FakeApp, "run", lambda self, body, chat, emit, **k: base)
    app.run({"loop_mode": 0}, True, lambda d: True)
    a, b = [json.loads(x) for x in log.read_text().splitlines()]
    mtp = ("rounds", "drafted", "accepted", "draft_ms", "verify_ms", "absorb_ms")
    assert a["loop_mode"] == 2 and {k: a[k] for k in mtp} == {k: spec[k] for k in mtp} and a["sha256"] == "ef01"
    assert not set(mtp) & set(b) and b | {"ts": 0} == {
        "ts": 0, "kind": "generate", "loop_mode": 0, "prompt_tokens": 3, "completion_tokens": 2, "prefill_s": 0.5,
        "decode_s": 1.0, "tok_s": 4.0, "finish_reason": "stop", "sha256": "abcd"}


# == 4. the patched files ============================================================================================

def test_patched_files_compile_and_scope():
    assert sorted(p.name for p in PATCHED.glob("*.py")) == sorted(PATCHED_FILES)
    assert not (PATCHED / "weights.py").exists()
    for name in PATCHED_FILES:
        py_compile.compile(str(PATCHED / name), doraise=True)
    added = (PATCHED / "loop_adapter.py").read_text().splitlines()
    for name in ("model.py", "graph.py", "engine.py", "app.py"):              # copies of upstream, patched
        up, new = (UP / "cuda" / name).read_text().splitlines(), (PATCHED / name).read_text().splitlines()
        assert up[0] == new[0]
        added += [ln[1:] for ln in difflib.unified_diff(up, new, lineterm="", n=0)
                  if ln.startswith("+") and not ln.startswith("+++")]
    text = "\n".join(added)
    for banned in ("loop_cd", "LoopCD", "R4-B", "MultiDecoder", "RoundDecoder", "steer", "dspark_loop"):
        assert banned not in text, banned
