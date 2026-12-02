"""DeepSeek-V4.1 stem loop adapter (R5-A) for the TensorFold engine: math, loader and TP-sharded GPU binding.

The math and the sushi-export loader are ported op for op from ``dsv41_loop.math_ops`` (vllm_loop), itself bit-exact
to ``exl3_mlx.loop``. Loop modes (one engine serves all three, chosen per request):

  LOOP_STOCK (0)  depth 1: the stock forward, untouched.
  LOOP_ZERO  (1)  depth 2 with a zero entry gate and no LoRA: the core runs twice, pass 1 entering at the anchor
                  itself (Gate 0: must give the stock logits bit for bit).
  LOOP_R5A   (2)  depth 2: pass 1 enters through WorkspaceEntry ``p1``, the core LoRA on pass 1, the coda LoRA on the
                  layers after the core.

TP split (``weights.py``): wq_a / wkv replicated, wq_b by output columns (local heads), wo_a by group, wo_b by input
rows (local groups), the shared expert's w1 / w3 by output columns and w2 by input rows. A rank-local LoRA delta of a
row-split site (wo_b, w2) is a partial like the base matmul's: it rides the same gather + rank-order sum.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

BF16 = torch.bfloat16
F32 = torch.float32

ENTRY_EPS: float = 1e-6

LOOP_STOCK, LOOP_ZERO, LOOP_R5A = 0, 1, 2
_MODE_NAMES = {"stock": LOOP_STOCK, "zero": LOOP_ZERO, "r5a": LOOP_R5A}
DEFAULT_CORE = (24, 36)            # R5-A's core [start, end) (loop_mode=1 without an adapter loaded)

CB_NAMES = {0: "3inst", 1: "mcg", 2: "mul1"}   # Exl3RoutedExperts.cb -> Exl3Linear codebook name


def parse_loop_mode(val: Any) -> int:
    """0 / 1 / 2 (int or digit string) or "stock" / "zero" / "r5a" (any case) -> 0 / 1 / 2; ValueError otherwise."""

    if isinstance(val, bool):
        raise ValueError(f"loop_mode must be 0/1/2 or stock/zero/r5a, got {val!r}")
    if isinstance(val, int):
        mode = val
    elif isinstance(val, str):
        s = val.strip().lower()
        mode = _MODE_NAMES.get(s, int(s) if s.isdigit() else -1)
    else:
        raise ValueError(f"loop_mode must be 0/1/2 or stock/zero/r5a, got {val!r}")
    if mode not in (LOOP_STOCK, LOOP_ZERO, LOOP_R5A):
        raise ValueError(f"loop_mode must be 0/1/2 or stock/zero/r5a, got {val!r}")
    return mode


# -- math (dsv41_loop.math_ops, op for op) ------------------------------------------------------------------------

def _rms(x: torch.Tensor) -> torch.Tensor:
    """RMS along last dimension in fp32 with epsilon=1e-6."""
    return torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + ENTRY_EPS)


def entry_apply(anchor: torch.Tensor, s: torch.Tensor, gs: torch.Tensor, gm: torch.Tensor, a: torch.Tensor,
                b: torch.Tensor, *, zero_short_circuit: bool = False) -> torch.Tensor:
    """WorkspaceEntry per hyper-connection stream: anchor, s ``[T, hc, D]``; gs, gm ``[hc, D]``, a ``[2D, r]``,
    b ``[r, D]`` fp32. fp32 inside, rounded once to ``anchor.dtype``."""
    if anchor.shape != s.shape:
        raise ValueError(f"anchor shape {anchor.shape} != s shape {s.shape}")
    if anchor.ndim != 3:
        raise ValueError(f"expected 3D [T, hc, D], got {anchor.shape}")
    if zero_short_circuit and torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0:
        return anchor

    af = anchor.to(torch.float32)
    sf = s.to(torch.float32)
    rms_af = _rms(af)
    rms_sf = _rms(sf)
    ns = sf / rms_sf
    na = af / rms_af
    s_hat = ns * (rms_af / _rms(ns))
    pair = torch.cat((ns, na), dim=-1)
    delta = torch.matmul(torch.matmul(pair, a), b)
    out = af + torch.tanh(gs) * (s_hat - af) + gm * delta
    return out.to(anchor.dtype)


def lora_delta(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``(scale * ((x_f32 @ a) @ b)).to(out_dtype)``, a ``[in, r]``, b ``[r, out]`` fp32."""
    z = torch.matmul(torch.matmul(x.to(torch.float32), a), b)
    return (z * float(scale)).to(out_dtype)


def grouped_wo_a_lora_delta(x_groups: torch.Tensor, a_groups: torch.Tensor, b_groups: torch.Tensor, scale: float,
                            out_dtype: torch.dtype) -> torch.Tensor:
    """x_groups ``[T, G, group_in]``, a_groups ``[G, group_in, r]``, b_groups ``[G, r, group_out]`` ->
    ``[T, G, group_out]`` in ``out_dtype``."""
    xf = x_groups.to(torch.float32)
    xt = xf.transpose(0, 1)                 # [G_local, T, group_in]
    mid = torch.bmm(xt, a_groups)           # [G_local, T, r]
    out = torch.bmm(mid, b_groups)          # [G_local, T, group_out]
    return (out.transpose(0, 1) * float(scale)).to(out_dtype)


# -- adapter bundle (sushi export: loop.json, entry.safetensors, core/, coda/) ------------------------------------

@dataclass
class EntryWeights:
    gs: torch.Tensor  # [hc, D] fp32
    gm: torch.Tensor  # [hc, D] fp32
    a: torch.Tensor   # [2*D, r] fp32
    b: torch.Tensor   # [r, D] fp32
    is_zero: bool

    def to(self, device) -> EntryWeights:
        def mv(t):
            return t.to(device=device, dtype=torch.float32).contiguous()

        return EntryWeights(mv(self.gs), mv(self.gm), mv(self.a), mv(self.b), self.is_zero)


WorkspaceEntryWeights = EntryWeights


@dataclass
class LayerLoRA:
    """One layer's LoRA pairs in trainer layout (A ``[in, r]``, B ``[r, out]``, fp32, unsharded); ``wo_a`` stacked
    ``([G, 4096, r], [G, r, o_rank])``."""

    wq_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
    wkv: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
    wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
    w1: tuple[torch.Tensor, torch.Tensor] | None = None
    w3: tuple[torch.Tensor, torch.Tensor] | None = None
    w2: tuple[torch.Tensor, torch.Tensor] | None = None

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))


@dataclass
class LoopAdapterBundle:
    core_start: int
    core_end: int                  # exclusive
    coda: list[int]
    passes: int                    # trained pass count (entries 1 .. passes - 1)
    hidden_size: int
    hc_mult: int
    entry_rank: int
    lora_rank: int
    lora_scale: float
    control: bool
    entries: dict[int, EntryWeights]
    core_lora: dict[int, LayerLoRA]
    coda_lora: dict[int, LayerLoRA]


_TARGET_TO_ATTR: dict[str, str] = {
    "wq_a": "wq_a", "wq_b": "wq_b", "wkv": "wkv", "wo_a": "wo_a", "wo_b": "wo_b",
    "shexp_w1": "w1", "shexp_w3": "w3", "shexp_w2": "w2", "w1": "w1", "w3": "w3", "w2": "w2",
}

SITES = ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_sha(path: Path, want: str | None) -> None:
    """A file whose sha256 differs from loop.json's (a partial copy to one node) would split the ranks: refuse it."""
    if want and _sha256(path) != want:
        raise ValueError(f"{path}: sha256 differs from loop.json's {want[:16]}... (incomplete or stale copy)")


def _extract_layer_lora_from_sushi_adapter(adapter_dir: Path) -> dict[int, LayerLoRA]:
    """``stqtrain.export_adapter`` safetensors (``blocks.{L}.*``), every target the config lists required."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = load_safetensors(str(adapter_dir / "adapter.safetensors"))
    layer_ids = [int(x) for x in cfg["adapter_layers"]]
    n_groups = int(cfg.get("wo_a_groups", 8))
    expected_targets = list(cfg.get("targets", ["wq_a", "wo_b"]))

    out: dict[int, LayerLoRA] = {}
    for layer_id in layer_ids:
        ll = LayerLoRA()
        prefix_candidates = (f"blocks.{layer_id}.", f"layers.{layer_id}.", f"model.layers.{layer_id}.")
        layer_keys = {k: v for k, v in tensors.items() if any(k.startswith(p) for p in prefix_candidates)}
        if not layer_keys:
            raise ValueError(f"no LoRA tensors found for layer {layer_id} in {adapter_dir} "
                             f"(checked prefixes {prefix_candidates})")

        def find_pair(patterns: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor] | None:
            for pat in patterns:
                ka = next((k for k in layer_keys
                           if k.endswith(f"{pat}.lora_A.weight") or k.endswith(f"{pat}.lora_a")), None)
                kb = next((k for k in layer_keys
                           if k.endswith(f"{pat}.lora_B.weight") or k.endswith(f"{pat}.lora_b")), None)
                if ka is not None and kb is not None:
                    a, b = layer_keys[ka].to(torch.float32), layer_keys[kb].to(torch.float32)
                    if ka.endswith(".lora_A.weight"):
                        a = a.t().contiguous()
                        b = b.t().contiguous()
                    return (a, b)
            return None

        ll.wq_a = find_pair(("attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a"))
        ll.wq_b = find_pair(("attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b"))
        ll.wkv = find_pair(("attn.linears.wkv", "attn.wkv", "self_attn.wkv"))
        ll.wo_b = find_pair(("attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b"))
        ll.w1 = find_pair(("ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1"))
        ll.w3 = find_pair(("ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3"))
        ll.w2 = find_pair(("ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2"))

        g0 = find_pair(("attn.linears.wo_a.g0", "attn.wo_a.g0", "attn.wo_a_0"))
        if g0 is not None:
            a_list, b_list = [], []
            for g in range(n_groups):
                gp = find_pair((f"attn.linears.wo_a.g{g}", f"attn.wo_a.g{g}", f"attn.wo_a_{g}"))
                if gp is None:
                    raise ValueError(f"missing wo_a group {g} for layer {layer_id} in {adapter_dir}")
                a_list.append(gp[0])
                b_list.append(gp[1])
            ll.wo_a = (torch.stack(a_list, dim=0), torch.stack(b_list, dim=0))

        for tgt in expected_targets:                  # strict: never silently drop an expected target
            attr = _TARGET_TO_ATTR.get(tgt)
            if attr is None:
                raise ValueError(f"unsupported LoRA target {tgt!r} in {adapter_dir}")
            if getattr(ll, attr) is None:
                raise ValueError(f"expected LoRA target {tgt!r} (attr={attr}) missing for layer {layer_id} "
                                 f"in {adapter_dir}")
        out[layer_id] = ll
    return out


def load_adapter_bundle(path: str | Path, *, verify: bool = True) -> LoopAdapterBundle:
    """A sushi export dir (``loop.json``, ``entry.safetensors``, ``core/``, ``coda/``) on the CPU; ``verify``: each
    file's sha256 against loop.json's."""
    p = Path(path)
    if not (p / "loop.json").is_file():
        raise FileNotFoundError(f"{p}: expected a sushi loop export (loop.json)")
    meta = json.loads((p / "loop.json").read_text())
    adapters = meta.get("adapters") or {}
    if verify:
        _check_sha(p / "entry.safetensors", meta.get("entry_sha256"))
    et = load_safetensors(str(p / "entry.safetensors"))
    core_start, core_end = int(meta["core"][0]), int(meta["core"][1])
    passes = int(meta["passes"])

    entries: dict[int, EntryWeights] = {}
    for q in range(1, passes):
        gs = et[f"entry.p{q}.gs"].to(torch.float32)
        gm = et[f"entry.p{q}.gm"].to(torch.float32)
        a = et[f"entry.p{q}.a"].to(torch.float32)
        b = et[f"entry.p{q}.b"].to(torch.float32)
        is_zero = bool(torch.count_nonzero(gs) == 0 and torch.count_nonzero(gm) == 0)
        entries[q] = EntryWeights(gs=gs, gm=gm, a=a, b=b, is_zero=is_zero)

    def part(name: str) -> dict[int, LayerLoRA]:
        d = p / name
        if not (d / "adapter_config.json").is_file():
            return {}
        if verify:
            _check_sha(d / "adapter.safetensors", (adapters.get(name) or {}).get("adapter_sha256"))
        return _extract_layer_lora_from_sushi_adapter(d)

    core_lora, coda_lora = part("core"), part("coda")
    coda = [int(x) for x in meta.get("coda", sorted(coda_lora))]
    return LoopAdapterBundle(
        core_start=core_start, core_end=core_end, coda=coda, passes=passes, hidden_size=int(meta["hidden"]),
        hc_mult=int(meta["hc_mult"]), entry_rank=int(meta["entry_rank"]), lora_rank=int(meta["lora_rank"]),
        lora_scale=float(meta["lora_scale"]), control=bool(meta.get("control", False)), entries=entries,
        core_lora=core_lora, coda_lora=coda_lora)


# -- TP-sharded binding ----------------------------------------------------------------------------------------

class ShardedLayerLoRA:
    """One layer's LoRA on one TP rank (rank, world), fp32 contiguous on ``device``, sliced as ``weights.py`` slices
    the base weights: wq_a / wkv replicated; wq_b B by local heads' columns; wo_a by local groups; wo_b A by local
    groups' input rows; w1 / w3 B by local intermediate columns; w2 A by local intermediate rows."""

    def __init__(self, raw: LayerLoRA, cfg, rank: int, world: int, scale: float, device="cuda") -> None:
        if cfg.n_heads % world or cfg.o_groups % world or cfg.inter % world:
            raise ValueError(f"heads {cfg.n_heads}, groups {cfg.o_groups}, inter {cfg.inter} must split by {world}")
        self.scale = float(scale)
        hd, o_rank = cfg.head_dim, cfg.o_rank
        Hl, gl, inter_l = cfg.n_heads // world, cfg.o_groups // world, cfg.inter // world
        group_in = cfg.n_heads // cfg.o_groups * hd

        def mv(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, dtype=torch.float32).contiguous()

        def take(site: str, a_lead: tuple, b_out: int, b_lead: tuple = (), a_sl=None, b_sl=None, groups=None):
            """The (A, B) pair of ``site`` (A [*a_lead, r], B [*b_lead, r, b_out]) sliced to this rank, or None."""
            pair = getattr(raw, site)
            if pair is None:
                return None
            a, b = pair
            if (tuple(a.shape[:-1]) != a_lead or tuple(b.shape[:-2]) != b_lead or b.shape[-1] != b_out
                    or a.shape[-1] != b.shape[-2]):
                raise ValueError(f"LoRA {site}: A {tuple(a.shape)} B {tuple(b.shape)} do not fit the model "
                                 f"(A [*{a_lead}, r], B [*{b_lead}, r, {b_out}])")
            if groups is not None:
                a, b = a[groups], b[groups]
            if a_sl is not None:
                a = a[a_sl]
            if b_sl is not None:
                b = b[:, b_sl]
            return (mv(a), mv(b))

        g0, i0 = rank * gl, rank * inter_l
        self.wq_a = take("wq_a", (cfg.dim,), cfg.q_rank)
        self.wkv = take("wkv", (cfg.dim,), hd)
        self.wq_b = take("wq_b", (cfg.q_rank,), cfg.n_heads * hd, b_sl=slice(rank * Hl * hd, (rank + 1) * Hl * hd))
        self.wo_a = take("wo_a", (cfg.o_groups, group_in), o_rank, b_lead=(cfg.o_groups,), groups=slice(g0, g0 + gl))
        self.wo_b = take("wo_b", (cfg.o_groups * o_rank,), cfg.dim, a_sl=slice(g0 * o_rank, (g0 + gl) * o_rank))
        self.w1 = take("w1", (cfg.dim,), cfg.inter, b_sl=slice(i0, i0 + inter_l))
        self.w3 = take("w3", (cfg.dim,), cfg.inter, b_sl=slice(i0, i0 + inter_l))
        self.w2 = take("w2", (cfg.inter,), cfg.dim, a_sl=slice(i0, i0 + inter_l))

    def has_shared_expert_lora(self) -> bool:
        return any(x is not None for x in (self.w1, self.w3, self.w2))


@dataclass
class LoopRuntime:
    """What the forward reads: the core [core_start, core_end), the coda layers, entries and LoRA on this rank."""

    core_start: int
    core_end: int
    coda_layers: list[int]
    passes: int
    scale: float
    entries: dict[int, EntryWeights]
    core_lora: dict[int, ShardedLayerLoRA]
    coda_lora: dict[int, ShardedLayerLoRA]

    @property
    def max_pass(self) -> int:
        return self.passes - 1

    def get_entry(self, pass_idx: int) -> EntryWeights:
        """The entry of core pass ``pass_idx`` >= 1, clamped to the last trained one (vllm_loop's rule)."""
        if pass_idx < 1:
            raise ValueError(f"pass_idx must be >= 1, got {pass_idx}")
        return self.entries[min(pass_idx, self.max_pass)]


def load_loop_runtime(adapter_dir: str | Path, cfg, rank: int, world: int, device="cuda") -> LoopRuntime:
    """The adapter at ``adapter_dir`` bound to this rank of a ``cfg`` model (shapes checked against it)."""
    bd = load_adapter_bundle(adapter_dir)
    cs, ce = bd.core_start, bd.core_end
    if bd.hidden_size != cfg.dim or bd.hc_mult != cfg.hc:
        raise ValueError(f"adapter hidden/hc {bd.hidden_size}/{bd.hc_mult} != model {cfg.dim}/{cfg.hc}")
    if not 0 < cs < ce <= cfg.n_layers or bd.passes < 2:
        raise ValueError(f"adapter core [{cs}, {ce}) passes {bd.passes} do not fit {cfg.n_layers} layers")
    if any(not cs <= i < ce for i in bd.core_lora) or any(not ce <= i < cfg.n_layers for i in bd.coda_lora):
        raise ValueError(f"adapter core LoRA {sorted(bd.core_lora)} / coda LoRA {sorted(bd.coda_lora)} outside "
                         f"core [{cs}, {ce}) / coda [{ce}, {cfg.n_layers})")
    for q, e in bd.entries.items():
        if e.gs.shape != (cfg.hc, cfg.dim) or e.a.shape[0] != 2 * cfg.dim or e.b.shape[1] != cfg.dim:
            raise ValueError(f"entry p{q}: gs {tuple(e.gs.shape)} a {tuple(e.a.shape)} b {tuple(e.b.shape)}")

    def bind(lora: dict[int, LayerLoRA]) -> dict[int, ShardedLayerLoRA]:
        return {i: ShardedLayerLoRA(raw, cfg, rank, world, bd.lora_scale, device) for i, raw in sorted(lora.items())}

    return LoopRuntime(core_start=cs, core_end=ce, coda_layers=sorted(bd.coda), passes=bd.passes,
                       scale=bd.lora_scale, entries={q: e.to(device) for q, e in bd.entries.items()},
                       core_lora=bind(bd.core_lora), coda_lora=bind(bd.coda_lora))


# -- the shared expert with LoRA --------------------------------------------------------------------------------

def build_shared_expert_linears(lay) -> tuple:
    """(w1, w3, w2) Exl3Linears over the shared expert's trellises (the last expert of ``lay.experts``), made once
    and cached on ``lay._loop_shared_linears``: the LoRA path runs it outside the grouped expert launch."""
    sh = getattr(lay, "_loop_shared_linears", None)
    if sh is not None:
        return sh
    from tensorfold.cuda.exl3.linear import Exl3Linear

    ex = lay.experts
    E = ex.count
    e = E - 1
    if len(ex.keep) != 3 * E:
        raise ValueError(f"layer {lay.idx}: experts keep {len(ex.keep)} trellises, expected {3 * E}")
    cb = CB_NAMES[ex.cb]
    sh = (Exl3Linear.from_tensors(ex.keep[e], ex.suh_g[e], ex.svh_g[e], cb, layout="strips"),
          Exl3Linear.from_tensors(ex.keep[E + e], ex.suh_u[e], ex.svh_u[e], cb, layout="strips"),
          Exl3Linear.from_tensors(ex.keep[2 * E + e], ex.suh_d[e], ex.svh_d[e], cb, layout="strips"))
    lay._loop_shared_linears = sh
    return sh


def shared_expert_with_lora(mm_fn, lay, x: torch.Tensor, lora: ShardedLayerLoRA, swiglu_limit: float) -> torch.Tensor:
    """fp32 partial ``[n, D]`` of the shared expert on rows x with w1 / w3 / w2 LoRA; the SwiGLU of
    ``exl3_experts.ACT_F32`` (``Model._moe_exact``'s arithmetic): bf16 gate/up, fp32 clamp and silu, bf16 down input."""
    sh_w1, sh_w3, sh_w2 = build_shared_expert_linears(lay)
    g = mm_fn(sh_w1, x, BF16)
    if lora.w1 is not None:
        g = g + lora_delta(x, lora.w1[0], lora.w1[1], lora.scale, BF16)
    u = mm_fn(sh_w3, x, BF16)
    if lora.w3 is not None:
        u = u + lora_delta(x, lora.w3[0], lora.w3[1], lora.scale, BF16)
    gf = g.float().clamp(max=swiglu_limit)
    uf = u.float().clamp(-swiglu_limit, swiglu_limit)
    hh = (F.silu(gf) * uf).to(BF16)
    y = mm_fn(sh_w2, hh, F32)
    if lora.w2 is not None:
        y = y + lora_delta(hh, lora.w2[0], lora.w2[1], lora.scale, F32)
    return y
