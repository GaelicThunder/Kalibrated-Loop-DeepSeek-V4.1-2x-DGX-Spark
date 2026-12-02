//! The R5-A loop adapter (TF_DS_DEPTH=2), host side: options, the sushi export's loader (loop.json, entry.safetensors,
//! core/ and coda/ adapters) with its sha256 checks, the TP slices of patched/loop_adapter.py's ShardedLayerLoRA, the
//! device upload (LoRA weights, entry, pass rings, anchor, scratch), the visit schedule and the agree() words.
//!
//! The oracle is patched/loop_adapter.py (+ patched/model.py's schedule): layers [0, core_end) pass 0, then
//! [core_start, core_end) again as pass 1 (own window rings, core LoRA, entering through WorkspaceEntry p1), then the
//! coda [core_end, layers) pass 0 with the coda LoRA. Mode .zero (TF_DS_LOOP_ZERO=1) runs the same schedule with pass 1
//! entering at the anchor itself and no LoRA (Gate 0: the stock logits bit for bit).
//!
//! Device layouts (this rank's slice; every tensor f32 row-major):
//! - Layer.in_a [D, 32] = [wq_a.A | wkv.A]: row k holds wq_a.A[k, 0..16] then wkv.A[k, 0..16]. One lora_a (C = 32) on x
//!   gives t [R, 32]; lora_b reads wq_a's half at t (t_ld 32) and wkv's at t + 16 floats (t_ld 32):
//!   loop_ops.packedHalf. Layer.sh_a [D, 32] = [w1.A | w3.A] the same way.
//! - wo_a_a [4][4096, 16] (group stride 4096 * 16 floats), wo_a_b [4][16, 1024] (group stride 16 * 1024): lora_a with
//!   G = 4, x_gstride = 4096, a_gstride = 4096 * 16 gives t [4][R][16] (t_gstride R * 16); lora_b with
//!   b_gstride 16 * 1024, o_gstride 1024, ldo 4 * 1024.
//! - TP2 (rank r): wq_b.B columns [r * 16384, (r + 1) * 16384); wo_a groups [4r, 4r + 4); wo_b.A rows
//!   [r * 4096, (r + 1) * 4096); w1.B / w3.B columns [r * 1152, (r + 1) * 1152); w2.A rows [r * 1152, (r + 1) * 1152);
//!   wq_a, wkv, wo_b.B, w2.B and the entry whole. Row-split sites (wo_b, w2) give partial deltas the existing gathers
//!   sum, like the base matmuls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const st = core.safetensors;
const config = @import("config.zig");
const Config = config.Config;
const weights = @import("weights.zig");
const prompt = @import("prompt.zig");
const loop_ops = @import("loop_ops.zig");
const fingerprint = @import("fingerprint.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const max_core = 16;
/// Loop.layers' length (layers by index).
pub const max_layers = 64;
pub const format = "sushi-dsv41-loop-v1";
/// The oracle's DEFAULT_CORE: the core of TF_DS_LOOP_ZERO=1 without an adapter.
pub const default_core = [2]u32{ 24, 36 };
/// agree() words of a rank whose loop setup failed (it refuses with its own error after the gather).
pub const agree_bad: u64 = std.math.maxInt(u64);

pub const Mode = enum(u8) { stock, zero, r5a };
/// How a bf16 site's delta is rounded: .oracle bf16(base) + bf16(delta) (patched/loop_adapter.py, what v1 serves);
/// .trainer bf16(base_f32 + delta) (the export's declared lora_round; v1.1).
pub const Round = enum(u8) { oracle, trainer };

/// The loop's settings (native.zig from the environment, lanes_main.zig from flags else the environment).
pub const Options = struct {
    depth: u8 = 1,
    dir: ?[]const u8 = null,
    zero: bool = false,
    round: Round = .oracle,

    /// depth 1: .stock (no file read); depth 2: .zero with TF_DS_LOOP_ZERO=1, else .r5a (needs the adapter).
    pub fn mode(o: Options) !Mode {
        return switch (o.depth) {
            1 => .stock,
            2 => if (o.zero) .zero else if (o.dir != null) .r5a else error.LoopNeedsAdapter,
            else => error.BadLoopDepth,
        };
    }

    /// TF_DS_DEPTH, TF_DS_LOOP_ADAPTER, TF_DS_LOOP_ZERO.
    pub fn fromEnv() !Options {
        return .{
            .depth = try parseDepth(env("TF_DS_DEPTH")),
            .dir = if (env("TF_DS_LOOP_ADAPTER")) |v| (if (v.len == 0) null else v) else null,
            .zero = try parseFlag(env("TF_DS_LOOP_ZERO")),
        };
    }
};

fn env(name: [*:0]const u8) ?[]const u8 {
    return std.mem.span(std.c.getenv(name) orelse return null);
}

/// TF_DS_DEPTH: unset or empty -> 1; "1" or "2"; anything else error.BadLoopDepth (v1 refuses 3+: p2, a second ring set).
pub fn parseDepth(v: ?[]const u8) !u8 {
    const s = std.mem.trim(u8, v orelse return 1, " \t\r\n");
    if (s.len == 0) return 1;
    if (std.mem.eql(u8, s, "1")) return 1;
    if (std.mem.eql(u8, s, "2")) return 2;
    return error.BadLoopDepth;
}

/// A 0 / 1 flag: unset or empty -> false.
pub fn parseFlag(v: ?[]const u8) !bool {
    const s = std.mem.trim(u8, v orelse return false, " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return false;
    if (std.mem.eql(u8, s, "1")) return true;
    return error.BadLoopFlag;
}

/// The model's dims the adapter must fit (config.zig; defaults: DeepSeek-V4.1).
pub const Dims = struct {
    dim: usize = 5120,
    hc: usize = 4,
    heads: usize = 64,
    head_dim: usize = 512,
    q_rank: usize = 1280,
    o_rank: usize = 1024,
    o_groups: usize = 8,
    inter: usize = 2304, // the shared expert's intermediate (moe_intermediate_size * n_shared_experts)
    layers: usize = 40,
    lora_rank: usize = loop_ops.lora_rank,
    entry_rank: usize = loop_ops.entry_rank,

    pub fn fromConfig(c: *const Config) Dims {
        return .{ .dim = c.hidden, .hc = c.hc, .heads = c.heads, .head_dim = c.head_dim, .q_rank = c.q_lora, .o_rank = c.o_lora, .o_groups = c.o_groups, .inter = c.expert_width * c.shared_experts, .layers = c.layers };
    }

    /// wo_a's input width a group (heads / groups * head_dim).
    pub fn groupIn(d: Dims) usize {
        return d.heads / d.o_groups * d.head_dim;
    }
};

/// The LoRA sites, in loop_adapter.SITES order.
pub const Site = enum(u3) { wq_a, wkv, wq_b, wo_a, wo_b, w1, w3, w2 };
pub const sites = [_]Site{ .wq_a, .wkv, .wq_b, .wo_a, .wo_b, .w1, .w3, .w2 };

/// loop.json / adapter_config.json target names (loop_adapter._TARGET_TO_ATTR).
fn targetSite(name: []const u8) ?Site {
    const names = .{
        .{ "wq_a", Site.wq_a }, .{ "wq_b", Site.wq_b },     .{ "wkv", Site.wkv },     .{ "wo_a", Site.wo_a },
        .{ "wo_b", Site.wo_b }, .{ "shexp_w1", Site.w1 },   .{ "shexp_w3", Site.w3 }, .{ "shexp_w2", Site.w2 },
        .{ "w1", Site.w1 },     .{ "w3", Site.w3 },         .{ "w2", Site.w2 },
    };
    inline for (names) |n| if (std.mem.eql(u8, name, n[0])) return n[1];
    return null;
}

/// The key stems _extract_layer_lora_from_sushi_adapter tries a site (wo_a: one per group, `{g}` the group).
fn stems(site: Site) []const []const u8 {
    return switch (site) {
        .wq_a => &.{ "attn.linears.wq_a", "attn.wq_a", "self_attn.wq_a" },
        .wq_b => &.{ "attn.linears.wq_b", "attn.wq_b", "self_attn.wq_b" },
        .wkv => &.{ "attn.linears.wkv", "attn.wkv", "self_attn.wkv" },
        .wo_b => &.{ "attn.linears.wo_b", "attn.wo_b", "self_attn.wo_b" },
        .w1 => &.{ "ffn.shared_experts.w1", "mlp.shared_experts.gate_proj", "ffn.shexp_w1" },
        .w3 => &.{ "ffn.shared_experts.w3", "mlp.shared_experts.up_proj", "ffn.shexp_w3" },
        .w2 => &.{ "ffn.shared_experts.w2", "mlp.shared_experts.down_proj", "ffn.shexp_w2" },
        .wo_a => &.{ "attn.linears.wo_a.g{d}", "attn.wo_a.g{d}", "attn.wo_a_{d}" },
    };
}

const layer_prefixes = [_][]const u8{ "blocks.", "layers.", "model.layers." };

/// A site's unsharded (A rows, B columns); wo_a a group's.
fn siteShape(d: Dims, site: Site) [2]usize {
    return switch (site) {
        .wq_a => .{ d.dim, d.q_rank },
        .wkv => .{ d.dim, d.head_dim },
        .wq_b => .{ d.q_rank, d.heads * d.head_dim },
        .wo_a => .{ d.groupIn(), d.o_rank },
        .wo_b => .{ d.o_groups * d.o_rank, d.dim },
        .w1, .w3 => .{ d.dim, d.inter },
        .w2 => .{ d.inter, d.dim },
    };
}

// -- loop.json ----------------------------------------------------------------------------------------------------

pub const Part = struct {
    layers: []const u32 = &.{},
    sha: []const u8 = "",
    targets: []const []const u8 = &.{},
};

/// loop.json's fields (strings and lists live in the caller's arena).
pub const Meta = struct {
    core: [2]u32,
    coda: []const u32,
    passes: u32,
    entry_rank: u32,
    hidden: u32,
    hc: u32,
    lora_rank: u32,
    scale: f32,
    round: Round,
    control: bool,
    entry_sha: []const u8,
    core_part: Part,
    coda_part: Part,

    /// Parses and checks the format; the fields against the model come in `check`.
    pub fn parse(arena: std.mem.Allocator, bytes: []const u8) !Meta {
        const v = std.json.parseFromSliceLeaky(std.json.Value, arena, bytes, .{}) catch return error.LoopJson;
        if (v != .object) return error.LoopJson;
        const o = v.object;
        if (!std.mem.eql(u8, try str(o, "format"), format)) return error.LoopFormat;
        const c = try uints(arena, o.get("core") orelse return error.LoopJson);
        if (c.len != 2) return error.LoopJson;
        const round_name = if (o.get("lora_round")) |r| (if (r == .string) r.string else return error.LoopJson) else "oracle";
        const round: Round = if (std.mem.eql(u8, round_name, "trainer")) .trainer else if (std.mem.eql(u8, round_name, "oracle")) .oracle else return error.LoopJson;
        const ad = o.get("adapters") orelse return error.LoopJson;
        if (ad != .object) return error.LoopJson;
        return .{
            .core = .{ c[0], c[1] },
            .coda = try uints(arena, o.get("coda") orelse return error.LoopJson),
            .passes = try uint(o, "passes"),
            .entry_rank = try uint(o, "entry_rank"),
            .hidden = try uint(o, "hidden"),
            .hc = try uint(o, "hc_mult"),
            .lora_rank = try uint(o, "lora_rank"),
            .scale = @floatCast(try number(o, "lora_scale")),
            .round = round,
            .control = if (o.get("control")) |x| (if (x == .bool) x.bool else return error.LoopJson) else false,
            .entry_sha = try str(o, "entry_sha256"),
            .core_part = try part(arena, ad.object, "core"),
            .coda_part = try part(arena, ad.object, "coda"),
        };
    }

    /// §3.4: control off, hidden / hc / ranks match the model, passes >= 2, core and coda inside the model.
    pub fn check(m: *const Meta, d: Dims) !void {
        if (m.control) return error.LoopControl;
        if (m.hidden != d.dim or m.hc != d.hc or m.lora_rank != d.lora_rank or m.entry_rank != d.entry_rank) return error.LoopShape;
        if (m.passes < 2) return error.LoopPasses;
        const cs = m.core[0];
        const ce = m.core[1];
        if (!(0 < cs and cs < ce and ce <= d.layers) or ce - cs > max_core or d.layers > max_layers) return error.LoopCoreShape;
        for (m.coda, 0..) |x, i| if (x != ce + i or x >= d.layers) return error.LoopCoreShape;
        if (!sameLayers(m.core_part.layers, cs, ce)) return error.LoopCoreShape;
        if (!sameLayers(m.coda_part.layers, ce, ce + @as(u32, @intCast(m.coda.len)))) return error.LoopCoreShape;
    }

    /// The coda as a range [core_end, core_end + len).
    pub fn codaRange(m: *const Meta) [2]u32 {
        return .{ m.core[1], m.core[1] + @as(u32, @intCast(m.coda.len)) };
    }
};

fn sameLayers(ids: []const u32, lo: u32, hi: u32) bool {
    if (ids.len != hi - lo) return false;
    for (ids, 0..) |x, i| if (x != lo + i) return false;
    return true;
}

fn part(arena: std.mem.Allocator, ad: std.json.ObjectMap, name: []const u8) !Part {
    const v = ad.get(name) orelse return error.LoopJson;
    if (v != .object) return error.LoopJson;
    const o = v.object;
    const t = o.get("targets") orelse return error.LoopJson;
    if (t != .array) return error.LoopJson;
    const targets = try arena.alloc([]const u8, t.array.items.len);
    for (t.array.items, targets) |x, *y| y.* = if (x == .string) x.string else return error.LoopJson;
    return .{ .layers = try uints(arena, o.get("layers") orelse return error.LoopJson), .sha = try str(o, "adapter_sha256"), .targets = targets };
}

fn str(o: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = o.get(key) orelse return error.LoopJson;
    return if (v == .string) v.string else error.LoopJson;
}

fn uintOf(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |i| std.math.cast(u32, i) orelse error.LoopJson,
        else => error.LoopJson,
    };
}

fn uint(o: std.json.ObjectMap, key: []const u8) !u32 {
    return uintOf(o.get(key) orelse return error.LoopJson);
}

fn number(o: std.json.ObjectMap, key: []const u8) !f64 {
    return switch (o.get(key) orelse return error.LoopJson) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.LoopJson,
    };
}

fn uints(arena: std.mem.Allocator, v: std.json.Value) ![]const u32 {
    if (v != .array) return error.LoopJson;
    const out = try arena.alloc(u32, v.array.items.len);
    for (v.array.items, out) |x, *y| y.* = try uintOf(x);
    return out;
}

// -- the adapter on the host --------------------------------------------------------------------------------------

/// One LoRA pair in trainer layout (A [k, 16], B [16, n]), f32 little-endian bytes in the mapped file.
pub const HostPair = struct { a: []const u8, b: []const u8 };

/// One layer's eight sites (wo_a: one pair a group).
pub const HostLayer = struct {
    pairs: [8]HostPair = undefined, // by @intFromEnum(Site); .wo_a unused
    wo_a: [16]HostPair = undefined, // groups 0 .. o_groups
};

/// The sushi export parsed and verified on the host (before agree()): every check of §3.4 that needs no model state
/// beyond `Dims`. Its tensors stay in the mapped files until `close`.
pub const HostAdapter = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    meta: Meta,
    json: []const u8,
    files: [3]st.File, // entry, core, coda
    sha: [3][64]u8,
    digest: u64,
    dims: Dims,
    entry: [4][]const u8, // p1: gs [hc, D], gm [hc, D], a [2D, 128], b [128, D]
    layers: [max_layers]?HostLayer = @splat(null),

    /// `dir`: the export (loop.json, entry.safetensors, core/, coda/). Refuses anything §3.4 refuses.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, d: Dims) !HostAdapter {
        var h: HostAdapter = .{ .gpa = gpa, .arena = std.heap.ArenaAllocator.init(gpa), .meta = undefined, .json = &.{}, .files = undefined, .sha = undefined, .digest = 0, .dims = d, .entry = undefined };
        errdefer h.arena.deinit();
        const a = h.arena.allocator();
        h.json = Dir.read(io, a, dir, "loop.json", 1 << 20) catch |e| return if (e == error.FileNotFound) error.LoopNoAdapter else e;
        h.meta = try Meta.parse(a, h.json);
        try h.meta.check(d);
        const names = [3][]const u8{ "entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors" };
        const want = [3][]const u8{ h.meta.entry_sha, h.meta.core_part.sha, h.meta.coda_part.sha };
        var opened: usize = 0;
        errdefer for (h.files[0..opened]) |*f| f.close(io);
        for (names, 0..) |n, i| {
            const path = try std.fs.path.join(a, &.{ dir, n });
            h.files[i] = try st.File.open(gpa, io, path);
            opened += 1;
            var out: [32]u8 = undefined;
            Sha256.hash(h.files[i].map.memory, &out, .{});
            h.sha[i] = std.fmt.bytesToHex(out, .lower);
            if (!std.mem.eql(u8, &h.sha[i], want[i])) return error.LoopSha;
        }
        h.digest = digestOf(h.json, h.sha);
        // the entry of pass 1 (depth 2 reads p1 only)
        const ent = [4]struct { []const u8, [2]usize }{
            .{ "entry.p1.gs", .{ d.hc, d.dim } }, .{ "entry.p1.gm", .{ d.hc, d.dim } },
            .{ "entry.p1.a", .{ 2 * d.dim, d.entry_rank } }, .{ "entry.p1.b", .{ d.entry_rank, d.dim } },
        };
        for (ent, &h.entry) |e, *slot| {
            const t = h.files[0].get(e[0]) orelse return error.LoopEntry;
            if (!t.is(.f32, &e[1])) return error.LoopShape;
            slot.* = t.bytes;
        }
        // core / coda: adapter_config.json (the oracle's source of layers, targets and wo_a groups) and each pair
        for ([2][]const u8{ "core", "coda" }, [2]*const Part{ &h.meta.core_part, &h.meta.coda_part }, 1..) |pname, p, fi| {
            const cfg_path = try std.fs.path.join(a, &.{ pname, "adapter_config.json" });
            const cfg_bytes = try Dir.read(io, a, dir, cfg_path, 1 << 20);
            const cv = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_bytes, .{}) catch return error.LoopJson;
            if (cv != .object) return error.LoopJson;
            const ids = try uints(a, cv.object.get("adapter_layers") orelse return error.LoopJson);
            if (!std.mem.eql(u32, ids, p.layers)) return error.LoopCoreShape;
            const groups = if (cv.object.get("wo_a_groups")) |g| try uintOf(g) else 8;
            if (groups != d.o_groups) return error.LoopShape;
            const tv = cv.object.get("targets") orelse return error.LoopJson;
            if (tv != .array) return error.LoopJson;
            var want_sites: [8]bool = @splat(false);
            for (tv.array.items) |t| {
                if (t != .string) return error.LoopJson;
                want_sites[@intFromEnum(targetSite(t.string) orelse return error.LoopTarget)] = true;
            }
            for (p.targets) |t| if (!want_sites[@intFromEnum(targetSite(t) orelse return error.LoopTarget)]) return error.LoopTarget;
            // v1 runs every site: all eight are required on every layer
            for (want_sites) |w| if (!w) return error.LoopTarget;
            for (ids) |li| h.layers[li] = try hostLayer(a, &h.files[fi], li, d);
        }
        return h;
    }

    pub fn close(h: *HostAdapter, io: std.Io) void {
        for (&h.files) |*f| f.close(io);
        h.arena.deinit();
        h.* = undefined;
    }

    /// `site` of layer `li` sliced to `rank` of `world` as ShardedLayerLoRA slices it, as owned f32 arrays: A
    /// [lead, k, 16] and B [lead, 16, n] (lead = the rank's wo_a groups, else 1).
    pub fn slice(h: *const HostAdapter, gpa: std.mem.Allocator, li: usize, site: Site, rank: usize, world: usize) !Slice {
        const d = h.dims;
        if (d.heads % world != 0 or d.o_groups % world != 0 or d.inter % world != 0) return error.LoopSplit;
        const lay = h.layers[li] orelse return error.LoopNoLayer;
        const r = d.lora_rank;
        const gl = d.o_groups / world;
        const g0 = rank * gl;
        const il = d.inter / world;
        const c0 = rank * il;
        const hcols = d.heads / world * d.head_dim;
        if (site == .wo_a) {
            const gin = d.groupIn();
            const a = try gpa.alloc(f32, gl * gin * r);
            errdefer gpa.free(a);
            const b = try gpa.alloc(f32, gl * r * d.o_rank);
            for (0..gl) |j| {
                const p = lay.wo_a[g0 + j];
                rows(a[j * gin * r ..][0 .. gin * r], p.a, 0, gin * r);
                rows(b[j * r * d.o_rank ..][0 .. r * d.o_rank], p.b, 0, r * d.o_rank);
            }
            return .{ .a = a, .b = b, .groups = gl, .k = gin, .n = d.o_rank };
        }
        const p = lay.pairs[@intFromEnum(site)];
        const shape = siteShape(d, site);
        // A rows [a0, a0 + k) of [shape[0], r]; B columns [b0, b0 + n) of [r, shape[1]]
        const ak: [2]usize = switch (site) {
            .wo_b => .{ g0 * d.o_rank, gl * d.o_rank },
            .w2 => .{ c0, il },
            else => .{ 0, shape[0] },
        };
        const bn: [2]usize = switch (site) {
            .wq_b => .{ rank * hcols, hcols },
            .w1, .w3 => .{ c0, il },
            else => .{ 0, shape[1] },
        };
        const a0 = ak[0];
        const k = ak[1];
        const b0 = bn[0];
        const n = bn[1];
        const a = try gpa.alloc(f32, k * r);
        errdefer gpa.free(a);
        const b = try gpa.alloc(f32, r * n);
        rows(a, p.a, a0 * r, k * r);
        for (0..r) |i| rows(b[i * n ..][0..n], p.b, i * shape[1] + b0, n);
        return .{ .a = a, .b = b, .groups = 1, .k = k, .n = n };
    }
};

/// A sliced pair (owned): A [groups][k, 16], B [groups][16, n].
pub const Slice = struct {
    a: []f32,
    b: []f32,
    groups: usize,
    k: usize,
    n: usize,

    pub fn free(s: *Slice, gpa: std.mem.Allocator) void {
        gpa.free(s.a);
        gpa.free(s.b);
        s.* = undefined;
    }
};

/// out = the f32 values [at, at + count) of little-endian bytes `src`.
fn rows(out: []f32, src: []const u8, at: usize, count: usize) void {
    for (out[0..count], 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, src[4 * (at + i) ..][0..4], .little));
}

fn hostLayer(a: std.mem.Allocator, f: *const st.File, li: usize, d: Dims) !HostLayer {
    var out: HostLayer = .{};
    for (sites) |site| {
        const shape = siteShape(d, site);
        if (site == .wo_a) {
            for (0..d.o_groups) |g| out.wo_a[g] = try findPair(a, f, li, site, g, shape, d.lora_rank);
        } else out.pairs[@intFromEnum(site)] = try findPair(a, f, li, site, 0, shape, d.lora_rank);
    }
    return out;
}

/// The first stem with both `<prefix><li>.<stem>.lora_a` and `.lora_b` (the export's trainer layout, A [k, r] and
/// B [r, n]); F32 and exactly the shapes the model needs, else refused. (The PEFT lora_A.weight layout the oracle also
/// reads is not produced by the sushi export and is refused here.)
fn findPair(a: std.mem.Allocator, f: *const st.File, li: usize, site: Site, g: usize, shape: [2]usize, r: usize) !HostPair {
    for (layer_prefixes) |pre| for (stems(site)) |stem_fmt| {
        const stem = if (site == .wo_a) try groupStem(a, stem_fmt, g) else stem_fmt;
        const ka = try std.fmt.allocPrint(a, "{s}{d}.{s}.lora_a", .{ pre, li, stem });
        const kb = try std.fmt.allocPrint(a, "{s}{d}.{s}.lora_b", .{ pre, li, stem });
        const ta = f.get(ka) orelse continue;
        const tb = f.get(kb) orelse continue;
        if (!ta.is(.f32, &.{ shape[0], r }) or !tb.is(.f32, &.{ r, shape[1] })) return error.LoopShape;
        return .{ .a = ta.bytes, .b = tb.bytes };
    };
    return error.LoopTarget;
}

fn groupStem(a: std.mem.Allocator, stem_fmt: []const u8, g: usize) ![]const u8 {
    const at = std.mem.indexOf(u8, stem_fmt, "{d}") orelse return stem_fmt;
    return std.fmt.allocPrint(a, "{s}{d}{s}", .{ stem_fmt[0..at], g, stem_fmt[at + 3 ..] });
}

/// The agree() digest: the first 8 bytes (little endian) of sha256(loop.json bytes || entry, core and coda sha256 as
/// lowercase hex).
pub fn digestOf(json: []const u8, sha: [3][64]u8) u64 {
    var s = Sha256.init(.{});
    s.update(json);
    for (sha) |x| s.update(&x);
    var out: [32]u8 = undefined;
    s.final(&out);
    return std.mem.readInt(u64, out[0..8], .little);
}

const Dir = struct {
    fn read(io: std.Io, a: std.mem.Allocator, dir: []const u8, sub: []const u8, limit: usize) ![]u8 {
        const path = try std.fs.path.join(a, &.{ dir, sub });
        return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit));
    }
};

// -- rank agreement, refusals -------------------------------------------------------------------------------------

/// Model.agree's words 6 and 7: depth | zero << 8 | round << 9, and the adapter digest (0 without an adapter). Depth 1
/// sends (1, 0) whatever else is set.
pub fn agreeWords(mode: Mode, round: Round, digest: u64) [2]u64 {
    return switch (mode) {
        .stock => .{ 1, 0 },
        .zero => .{ 2 | 1 << 8 | @as(u64, @intFromEnum(round)) << 9, digest },
        .r5a => .{ 2 | @as(u64, @intFromEnum(round)) << 9, digest },
    };
}

/// Every rank's two words after the gather: equal, and none the failure sentinel, else error.LoopMismatch.
pub fn checkAgree(all: []const [2]u64) !void {
    for (all) |w| if (w[0] == agree_bad or w[1] == agree_bad) return error.LoopMismatch;
    for (all[1..]) |w| if (w[0] != all[0][0] or w[1] != all[0][1]) return error.LoopMismatch;
}

/// The spill fingerprint's loop tag (fingerprint.Inputs.loop) of a rank serving `mode`: null at depth 1 (the stock
/// fingerprint, unchanged); every rank of the pair derives it from the same agreed settings (agree()'s words 6 and 7
/// already compared mode, round and digest), so rank 0's and rank 1's tags are equal.
pub fn tagOf(mode: Mode, round: Round, cr: [2]u32, digest: u64) ?fingerprint.LoopTag {
    return .{ .mode = switch (mode) {
        .stock => return null,
        .zero => .zero,
        .r5a => .r5a,
    }, .round = @intFromEnum(round), .core = cr, .digest = digest };
}

/// §3.4's topology refusals for depth 2. The spill tier is allowed (v1.1): its state layout carries the core's pass-1
/// rings (spill_state's pass_ring planes) and the fingerprint's features the loop's mode and digest.
pub fn checkTopology(world: usize, two: bool, kv_shard: bool) !void {
    if (world != 2 or two) return error.LoopNeedsTp2;
    if (kv_shard) return error.LoopNeedsNoKvShard;
}

/// §3.4's core shape: layer core_start rewrites the indexer state (an index source), the candidate pool and every
/// compressed KV plane are written before the core, the replay cut (layers / 2) precedes it, no Engram layer in
/// [core_start, core_end], every DSpark tap at or after core_end.
pub fn checkCoreShape(c: *const Config, cr: [2]u32) !void {
    const cs = cr[0];
    const ce = cr[1];
    if (!(0 < cs and cs < ce and ce <= c.layers)) return error.LoopCoreShape;
    if (!c.index_sources.has(cs)) return error.LoopCoreShape;
    if (c.candidate_source >= cs) return error.LoopCoreShape;
    for (c.kv_sources.slice()) |x| if (x >= cs) return error.LoopCoreShape;
    if (c.layers / 2 >= cs) return error.LoopCoreShape;
    for (c.engram_layers.slice()) |x| if (x >= cs and x <= ce) return error.LoopCoreShape;
    for (c.dspark_taps.slice()) |x| if (x < ce) return error.LoopCoreShape;
}

// -- the device side ----------------------------------------------------------------------------------------------

/// A device LoRA pair, this rank's slice: f32 A [k, 16], B [16, n].
pub const Pair = struct { a: u64, b: u64, k: u32, n: u32 };

pub const Layer = struct {
    in_a: u64, // f32 [D, 32] = [wq_a.A | wkv.A] (one lora_a, C = 32, for both)
    wq_a_b: u64, // f32 [16, q_rank]
    wkv_b: u64, // f32 [16, head_dim]
    wq_b: Pair, // A [q_rank, 16] (whole), B [16, local heads * head_dim]
    wo_a_a: u64, // f32 [gl][group_in, 16] (local groups), group stride group_in * 16
    wo_a_b: u64, // f32 [gl][16, o_rank], group stride 16 * o_rank
    wo_b: Pair, // A [gl * o_rank, 16] (local groups' rows), B [16, D] (whole)
    sh_a: u64, // f32 [D, 32] = [w1.A | w3.A]
    w1_b: u64, // f32 [16, inter / world] (local intermediate columns)
    w3_b: u64,
    w2: Pair, // A [inter / world, 16] (local rows), B [16, D] (whole)
    sh_gate: weights.Linear, // views on the shared expert's trellises (expert E - 1 of the layer's Experts)
    sh_up: weights.Linear,
    sh_down: weights.Linear,
};

/// Entry p1 on the device: f32 gs, gm [hc, D], a [2D, 128], b [128, D].
pub const Entry = loop_ops.EntryW;

pub const Loop = struct {
    mode: Mode,
    core: [2]u32,
    coda: [2]u32, // [core_end, layers)
    scale: f32,
    digest: u64,
    round: Round = .oracle,
    layers: [max_layers]?Layer = @splat(null), // core layers (used on pass 1 only) and coda layers; null elsewhere
    entry: ?Entry = null,
    pass_rings: []u64 = &.{}, // [core_len] each streams * ring_bytes, zeroed at upload (gpa-owned slice)
    anchor_h: u64 = 0, // bf16 [anchor_rows, hc, D]
    anchor_pre: u64 = 0, // f32 [anchor_rows, hc]
    anchor_sh: prompt.Shared = .{},
    anchor_kk: usize = 0,
    anchor_cand: bool = false,
    anchor_cblk: bool = false,
    t: u64 = 0, // f32 [max(gl, 2) * anchor_rows * 16]: lora_a outputs, every site's in turn
    sh_g: u64 = 0, // bf16 [anchor_rows, inter / world]
    sh_u: u64 = 0,
    sh_hh: u64 = 0,
    sh_out: u64 = 0, // f32 [anchor_rows, D]
    e_mid: u64 = 0, // f32 [anchor_rows * hc, 128]
    e_stat: u64 = 0, // f32 [anchor_rows * hc, 4]: rms_a, rms_s, rms_ns, q = rms_a / rms_ns
    anchor_rows: usize = 0,
    plan: Plan = .{},
    k: loop_ops.Kernels,

    pub fn deinit(l: *Loop, gpa: std.mem.Allocator) void {
        gpa.free(l.pass_rings);
        l.k.unload();
        l.* = undefined;
    }

    /// This loop's spill fingerprint tag (tagOf).
    pub fn tag(l: *const Loop) ?fingerprint.LoopTag {
        return tagOf(l.mode, l.round, l.core, l.digest);
    }

    /// Pass ring of core layer `li` (pass 1), or null outside the core.
    pub fn passRing(l: *const Loop, li: usize) ?u64 {
        if (li < l.core[0] or li >= l.core[1]) return null;
        return l.pass_rings[li - l.core[0]];
    }

    pub fn visits(l: *const Loop, li: usize, end: usize) VisitIter {
        return visitsOf(l.mode, l.core, &l.layers, li, end);
    }
};

/// The two device regions' layout (bytes; every piece 256-aligned). weights: the LoRA layers and entry p1 (r5a only);
/// region: pass rings, anchor h / pre, then (r5a) t, sh_g / u / hh, sh_out, e_mid, e_stat.
pub const Plan = struct {
    layer: usize = 0, // one LoRA layer's weights
    entry: usize = 0,
    weights: usize = 0,
    rings: usize = 0,
    anchor_h: usize = 0,
    anchor_pre: usize = 0,
    scratch: usize = 0, // t .. e_stat
    region: usize = 0,

    pub fn total(p: Plan) usize {
        return p.weights + p.region;
    }
};

/// Offsets from a base, every piece 256-aligned (prompt.Arena's alignment).
const Carve = struct {
    base: u64 = 0,
    at: usize = 0,

    fn take(c: *Carve, bytes: usize) u64 {
        const p = c.base + c.at;
        c.at = std.mem.alignForward(usize, c.at + bytes, 256);
        return p;
    }
};

const LayerAt = struct { in_a: u64, wq_a_b: u64, wkv_b: u64, wq_b_a: u64, wq_b_b: u64, wo_a_a: u64, wo_a_b: u64, wo_b_a: u64, wo_b_b: u64, sh_a: u64, w1_b: u64, w3_b: u64, w2_a: u64, w2_b: u64 };

fn layerLayout(c: *Carve, d: Dims, world: usize) LayerAt {
    const r = d.lora_rank;
    const gl = d.o_groups / world;
    const il = d.inter / world;
    return .{
        .in_a = c.take(d.dim * 2 * r * 4),
        .wq_a_b = c.take(r * d.q_rank * 4),
        .wkv_b = c.take(r * d.head_dim * 4),
        .wq_b_a = c.take(d.q_rank * r * 4),
        .wq_b_b = c.take(r * d.heads / world * d.head_dim * 4),
        .wo_a_a = c.take(gl * d.groupIn() * r * 4),
        .wo_a_b = c.take(gl * r * d.o_rank * 4),
        .wo_b_a = c.take(gl * d.o_rank * r * 4),
        .wo_b_b = c.take(r * d.dim * 4),
        .sh_a = c.take(d.dim * 2 * r * 4),
        .w1_b = c.take(r * il * 4),
        .w3_b = c.take(r * il * 4),
        .w2_a = c.take(il * r * 4),
        .w2_b = c.take(r * d.dim * 4),
    };
}

fn entryLayout(c: *Carve, d: Dims) Entry {
    return .{ .gs = c.take(d.hc * d.dim * 4), .gm = c.take(d.hc * d.dim * 4), .a = c.take(2 * d.dim * d.entry_rank * 4), .b = c.take(d.entry_rank * d.dim * 4) };
}

const RegionAt = struct { rings: u64, anchor_h: u64, anchor_pre: u64, t: u64 = 0, sh_g: u64 = 0, sh_u: u64 = 0, sh_hh: u64 = 0, sh_out: u64 = 0, e_mid: u64 = 0, e_stat: u64 = 0, scratch_from: usize = 0 };

fn regionLayout(c: *Carve, mode: Mode, d: Dims, world: usize, core_len: usize, streams: usize, ring_bytes: usize, rows_: usize) RegionAt {
    const ring = std.mem.alignForward(usize, streams * ring_bytes, 256);
    var out: RegionAt = .{ .rings = c.take(core_len * ring), .anchor_h = c.take(rows_ * d.hc * d.dim * 2), .anchor_pre = c.take(rows_ * d.hc * 4) };
    out.scratch_from = c.at;
    if (mode != .r5a) return out;
    const il = d.inter / world;
    out.t = c.take(@max(d.o_groups / world, 2) * rows_ * d.lora_rank * 4);
    out.sh_g = c.take(rows_ * il * 2);
    out.sh_u = c.take(rows_ * il * 2);
    out.sh_hh = c.take(rows_ * il * 2);
    out.sh_out = c.take(rows_ * d.dim * 4);
    out.e_mid = c.take(rows_ * d.hc * d.entry_rank * 4);
    out.e_stat = c.take(rows_ * d.hc * 4 * 4);
    return out;
}

/// §3.2's bytes a rank: `lora_layers` LoRA layers (core + coda), `core_len` pass rings of `streams * ring_bytes`.
pub fn plan(mode: Mode, d: Dims, world: usize, core_len: usize, lora_layers: usize, streams: usize, ring_bytes: usize, anchor_rows: usize) Plan {
    var p: Plan = .{};
    if (mode == .stock) return p;
    var lc: Carve = .{};
    _ = layerLayout(&lc, d, world);
    p.layer = lc.at;
    var ec: Carve = .{};
    _ = entryLayout(&ec, d);
    p.entry = ec.at;
    if (mode == .r5a) p.weights = lora_layers * p.layer + p.entry;
    var rc: Carve = .{};
    const at = regionLayout(&rc, mode, d, world, core_len, streams, ring_bytes, anchor_rows);
    p.rings = @intCast(at.anchor_h - at.rings);
    p.anchor_h = @intCast(at.anchor_pre - at.anchor_h);
    p.anchor_pre = at.scratch_from - @as(usize, @intCast(at.anchor_pre));
    p.region = rc.at;
    p.scratch = rc.at - at.scratch_from;
    return p;
}

/// Where upload() puts things: the driver, the main stream, the model's arena.
pub const Device = struct { d: *const cuda.Driver, stream: cuda.Stream, arena: *prompt.Arena };

/// What the device needs beyond the adapter.
pub const Shape = struct {
    world: usize = 2,
    rank: usize,
    streams: usize, // PARALLEL slots: a pass ring each
    ring_bytes: usize, // prompt.Engine.ringBytes()
    anchor_rows: usize, // the chunk's rows (2048): the most rows a loop turn stashes
};

/// The Loop of `mode` on the device: kernels loaded, the two arena takes of §3.2 (weights; rings + anchor + scratch
/// carved by offset), pass rings zeroed, this rank's LoRA slices, entry p1 and the shared-expert views uploaded.
/// `host` is required for .r5a; with .zero it only supplies core / coda / digest (nothing of it is uploaded).
/// `layers`: the model's weights.Layers by index (their Experts give the shared-expert views).
pub fn upload(gpa: std.mem.Allocator, mode: Mode, host: ?*const HostAdapter, d: Dims, dev: Device, layers: []const weights.Layer, image: []const u8, sh: Shape) !Loop {
    if (mode == .stock) return error.LoopStock;
    if (mode == .r5a and host == null) return error.LoopNeedsAdapter;
    const cr: [2]u32 = if (host) |h| h.meta.core else default_core;
    const coda: [2]u32 = if (host) |h| h.meta.codaRange() else .{ default_core[1], @intCast(d.layers) };
    const core_len: usize = cr[1] - cr[0];
    const lora_layers: usize = core_len + (coda[1] - coda[0]);
    const p = plan(mode, d, sh.world, core_len, lora_layers, sh.streams, sh.ring_bytes, sh.anchor_rows);
    var k = try loop_ops.Kernels.load(dev.d, image);
    errdefer k.unload();
    var l: Loop = .{ .mode = mode, .core = cr, .coda = coda, .scale = if (host) |h| h.meta.scale else 0, .digest = if (host) |h| h.digest else 0, .anchor_rows = sh.anchor_rows, .plan = p, .k = k };
    const drv = dev.d;
    // (1) the weights, (2) one region carved by offset: both >= 64 MiB at the served sizes, so each is its own block
    const wbase: u64 = if (p.weights > 0) try dev.arena.take(p.weights) else 0;
    const rbase = try dev.arena.take(p.region);
    var rc: Carve = .{ .base = rbase };
    const at = regionLayout(&rc, mode, d, sh.world, core_len, sh.streams, sh.ring_bytes, sh.anchor_rows);
    std.debug.assert(rc.at == p.region);
    l.pass_rings = try gpa.alloc(u64, core_len);
    errdefer gpa.free(l.pass_rings);
    const ring = std.mem.alignForward(usize, sh.streams * sh.ring_bytes, 256);
    for (l.pass_rings, 0..) |*r, j| r.* = at.rings + j * ring;
    try drv.check(drv.api.cuMemsetD8Async(at.rings, 0, core_len * ring, dev.stream.handle), "cuMemsetD8Async");
    l.anchor_h = at.anchor_h;
    l.anchor_pre = at.anchor_pre;
    l.t = at.t;
    l.sh_g = at.sh_g;
    l.sh_u = at.sh_u;
    l.sh_hh = at.sh_hh;
    l.sh_out = at.sh_out;
    l.e_mid = at.e_mid;
    l.e_stat = at.e_stat;
    if (mode == .r5a) {
        const h = host.?;
        var wc: Carve = .{ .base = wbase };
        // Shared-expert trellises in weights.Experts sit in raw [K/16, N/16, w16] tile order; exl3_linear expects
        // strips [N/128, K/16, 8, 8*bits] (weights.strips, matching Python Exl3Linear.from_tensors(layout="strips")).
        // Take one dedicated arena block for all 48 reordered trellises (~110-140 MiB/rank).
        var sh_bytes: usize = 0;
        {
            var lj = cr[0];
            while (lj < coda[1]) : (lj += 1) {
                if (lj >= layers.len or layers[lj].idx != lj) return error.LoopNoLayer;
                const ex = &layers[lj].experts;
                for ([3][2]u64{ ex.shared_gate, ex.shared_up, ex.shared_down }) |tr| {
                    if (tr[0] == 0 or tr[1] == 0) return error.LoopSharedExpert;
                    sh_bytes += std.mem.alignForward(usize, @intCast(tr[1]), 256);
                }
            }
        }
        const sh_base = try dev.arena.take(sh_bytes);
        var sc: Carve = .{ .base = sh_base };
        var li = cr[0];
        while (li < coda[1]) : (li += 1) {
            if (li >= layers.len or layers[li].idx != li) return error.LoopNoLayer;
            l.layers[li] = try uploadLayer(gpa, drv, h, layerLayout(&wc, d, sh.world), &sc, li, sh, &layers[li].experts, d);
        }
        std.debug.assert(sc.at == sh_bytes);
        const e = entryLayout(&wc, d);
        std.debug.assert(wc.at == p.weights);
        for ([4]u64{ e.gs, e.gm, e.a, e.b }, h.entry) |dst, src| try put(drv, dst, src);
        l.entry = e;
    }
    // the uploads are plain cuMemcpyHtoD from pageable memory (they may return before their DMA lands): the whole
    // context, not only the stream, before the first kernel reads them
    try drv.check(drv.api.cuCtxSynchronize(), "cuCtxSynchronize");
    try dev.stream.synchronize();
    return l;
}

fn put(d: *const cuda.Driver, dst: u64, bytes: []const u8) !void {
    try d.check(d.api.cuMemcpyHtoD_v2(dst, bytes.ptr, bytes.len), "cuMemcpyHtoD");
}

fn putF32(d: *const cuda.Driver, dst: u64, v: []const f32) !void {
    try put(d, dst, std.mem.sliceAsBytes(v));
}

fn uploadLayer(gpa: std.mem.Allocator, drv: *const cuda.Driver, h: *const HostAdapter, at: LayerAt, sc: *Carve, li: usize, sh: Shape, ex: *const weights.Experts, d: Dims) !Layer {
    var s: [8]Slice = undefined;
    var n: usize = 0;
    defer for (s[0..n]) |*x| x.free(gpa);
    for (sites, 0..) |site, i| {
        s[i] = try h.slice(gpa, li, site, sh.rank, sh.world);
        n += 1;
    }
    const S = struct {
        fn of(all: *const [8]Slice, site: Site) *const Slice {
            return &all[@intFromEnum(site)];
        }
    };
    const packed_a = try gpa.alloc(f32, d.dim * 32);
    defer gpa.free(packed_a);
    loop_ops.packPair(S.of(&s, .wq_a).a, S.of(&s, .wkv).a, packed_a, d.dim);
    try putF32(drv, at.in_a, packed_a);
    loop_ops.packPair(S.of(&s, .w1).a, S.of(&s, .w3).a, packed_a, d.dim);
    try putF32(drv, at.sh_a, packed_a);
    try putF32(drv, at.wq_a_b, S.of(&s, .wq_a).b);
    try putF32(drv, at.wkv_b, S.of(&s, .wkv).b);
    try putF32(drv, at.wq_b_a, S.of(&s, .wq_b).a);
    try putF32(drv, at.wq_b_b, S.of(&s, .wq_b).b);
    try putF32(drv, at.wo_a_a, S.of(&s, .wo_a).a);
    try putF32(drv, at.wo_a_b, S.of(&s, .wo_a).b);
    try putF32(drv, at.wo_b_a, S.of(&s, .wo_b).a);
    try putF32(drv, at.wo_b_b, S.of(&s, .wo_b).b);
    try putF32(drv, at.w1_b, S.of(&s, .w1).b);
    try putF32(drv, at.w3_b, S.of(&s, .w3).b);
    try putF32(drv, at.w2_a, S.of(&s, .w2).a);
    try putF32(drv, at.w2_b, S.of(&s, .w2).b);
    const views = try sharedViews(gpa, drv, sc, ex, d, sh.world);
    const wq_b = S.of(&s, .wq_b);
    const wo_b = S.of(&s, .wo_b);
    const w2 = S.of(&s, .w2);
    return .{
        .in_a = at.in_a,
        .wq_a_b = at.wq_a_b,
        .wkv_b = at.wkv_b,
        .wq_b = .{ .a = at.wq_b_a, .b = at.wq_b_b, .k = @intCast(wq_b.k), .n = @intCast(wq_b.n) },
        .wo_a_a = at.wo_a_a,
        .wo_a_b = at.wo_a_b,
        .wo_b = .{ .a = at.wo_b_a, .b = at.wo_b_b, .k = @intCast(wo_b.k), .n = @intCast(wo_b.n) },
        .sh_a = at.sh_a,
        .w1_b = at.w1_b,
        .w3_b = at.w3_b,
        .w2 = .{ .a = at.w2_a, .b = at.w2_b, .k = @intCast(w2.k), .n = @intCast(w2.n) },
        .sh_gate = views[0],
        .sh_up = views[1],
        .sh_down = views[2],
    };
}

/// The shared expert (expert E - 1 of the layer's packed Experts) as three EXL3 linears in strips (the oracle's
/// build_shared_expert_linears): its trellises are copied from raw [K/16, N/16, w16] expert layout, reordered via
/// weights.strips() into [N/128, K/16, 8, 8*bits], and uploaded into `sc` so exl3_linear reads them identically to
/// Python's Exl3Linear.from_tensors(layout="strips").
pub fn sharedViews(gpa: std.mem.Allocator, drv: *const cuda.Driver, sc: *Carve, ex: *const weights.Experts, d: Dims, world: usize) ![3]weights.Linear {
    if (ex.count == 0) return error.LoopSharedExpert;
    const e: u64 = ex.count - 1;
    if (ex.dims != d.dim or ex.width != d.inter / world or ex.down_k != d.inter / world or ex.down_n != d.dim) return error.LoopSharedExpert;
    var k2: [3]i32 = undefined;
    for ([3]u64{ ex.gate_k2, ex.up_k2, ex.down_k2 }, &k2) |table, *v| try drv.check(drv.api.cuMemcpyDtoH_v2(v, table + 4 * e, 4), "cuMemcpyDtoH");
    for (k2) |v| if (v <= 0) return error.LoopSharedExpert;
    var out = [3]weights.Linear{
        .{ .words = ex.shared_gate[0], .suh = ex.suh_g + e * ex.dims * 2, .svh = ex.svh_g + e * ex.width * 2, .k = ex.dims, .n = ex.width, .k2 = @intCast(k2[0]) },
        .{ .words = ex.shared_up[0], .suh = ex.suh_u + e * ex.dims * 2, .svh = ex.svh_u + e * ex.width * 2, .k = ex.dims, .n = ex.width, .k2 = @intCast(k2[1]) },
        .{ .words = ex.shared_down[0], .suh = ex.suh_d + e * ex.down_k * 2, .svh = ex.svh_d + e * ex.down_n * 2, .k = ex.down_k, .n = ex.down_n, .k2 = @intCast(k2[2]) },
    };
    for (&out, [3][2]u64{ ex.shared_gate, ex.shared_up, ex.shared_down }) |*lin, tr| {
        const len: usize = @intCast(tr[1]);
        if (tr[0] == 0 or @as(u64, lin.k) * lin.n * lin.k2 / 16 != tr[1]) return error.LoopSharedExpert;
        if (lin.k % 16 != 0 or lin.n % 128 != 0) return error.LoopSharedExpert;
        const raw = try gpa.alloc(u8, len);
        defer gpa.free(raw);
        const striped = try gpa.alloc(u8, len);
        defer gpa.free(striped);
        try drv.check(drv.api.cuMemcpyDtoH_v2(raw.ptr, tr[0], len), "cuMemcpyDtoH");
        weights.strips(raw, striped, @as(usize, lin.k) / 16, @as(usize, lin.n) / 16, @as(usize, lin.k2) * 16);
        const dst = sc.take(len);
        try put(drv, dst, striped);
        lin.words = dst;
    }
    return out;
}

// -- the schedule -------------------------------------------------------------------------------------------------

pub const Visit = struct {
    layer: u32,
    pass: u1,
    lora: ?*const Layer,
    /// The loop turn happens before this visit: the core's first layer, either pass (pass 0 stashes, pass 1 enters).
    turn: bool,
};

/// Layers [li, end) in schedule order: on reaching core_end at pass 0 (a stretch that ran the whole core), the core
/// again at pass 1, then on. LoRA on (pass 1, core layer) and (pass 0, coda layer), mode .r5a only. A stretch must not
/// start strictly inside the core (stretches cut at Engram layers; checkCoreShape keeps them out of the core).
pub const VisitIter = struct {
    mode: Mode,
    core: [2]u32,
    layers: *const [max_layers]?Layer,
    cur: u32,
    end: u32,
    pass: u1 = 0,
    armed: bool,

    pub fn next(it: *VisitIter) ?Visit {
        if (it.pass == 0 and it.cur >= it.end) return null;
        const layer = it.cur;
        const pass = it.pass;
        const cs = it.core[0];
        const ce = it.core[1];
        const in_core = layer >= cs and layer < ce;
        const lora_here = it.mode == .r5a and ((pass == 1 and in_core) or (pass == 0 and layer >= ce));
        const v: Visit = .{ .layer = layer, .pass = pass, .lora = if (lora_here) (if (it.layers[layer]) |*x| x else null) else null, .turn = it.mode != .stock and layer == cs };
        if (pass == 0 and layer + 1 == ce and it.armed) {
            it.armed = false;
            it.pass = 1;
            it.cur = cs;
        } else if (pass == 1 and layer + 1 == ce) {
            it.pass = 0;
            it.cur = ce;
        } else it.cur += 1;
        return v;
    }
};

pub fn visitsOf(mode: Mode, cr: [2]u32, layers: *const [max_layers]?Layer, li: usize, end: usize) VisitIter {
    std.debug.assert(!(li > cr[0] and li < cr[1]));
    return .{ .mode = mode, .core = cr, .layers = layers, .cur = @intCast(li), .end = @intCast(end), .armed = mode != .stock and li <= cr[0] and end >= cr[1] };
}

// -- tests --------------------------------------------------------------------------------------------------------

const testing = std.testing;

test "options: depth, flags and modes" {
    try testing.expectEqual(@as(u8, 1), try parseDepth(null));
    try testing.expectEqual(@as(u8, 1), try parseDepth(""));
    try testing.expectEqual(@as(u8, 2), try parseDepth(" 2\n"));
    try testing.expectError(error.BadLoopDepth, parseDepth("3"));
    try testing.expectError(error.BadLoopDepth, parseDepth("two"));
    try testing.expect(!try parseFlag(null));
    try testing.expect(try parseFlag("1"));
    try testing.expectError(error.BadLoopFlag, parseFlag("yes"));
    try testing.expectEqual(Mode.stock, try (Options{ .zero = true, .dir = "x" }).mode());
    try testing.expectEqual(Mode.zero, try (Options{ .depth = 2, .zero = true }).mode());
    try testing.expectEqual(Mode.r5a, try (Options{ .depth = 2, .dir = "/loop" }).mode());
    try testing.expectError(error.LoopNeedsAdapter, (Options{ .depth = 2 }).mode());
    try testing.expectError(error.BadLoopDepth, (Options{ .depth = 3, .dir = "/loop" }).mode());
}

test "agree words" {
    try testing.expectEqual([2]u64{ 1, 0 }, agreeWords(.stock, .trainer, 0x1234));
    try testing.expectEqual([2]u64{ 2 | 1 << 8, 7 }, agreeWords(.zero, .oracle, 7));
    try testing.expectEqual([2]u64{ 2, 0xabcdef }, agreeWords(.r5a, .oracle, 0xabcdef));
    try testing.expectEqual([2]u64{ 2 | 1 << 9, 9 }, agreeWords(.r5a, .trainer, 9));
    const w = agreeWords(.r5a, .oracle, 42);
    try checkAgree(&.{ w, w });
    try testing.expectError(error.LoopMismatch, checkAgree(&.{ w, agreeWords(.r5a, .oracle, 43) }));
    try testing.expectError(error.LoopMismatch, checkAgree(&.{ w, agreeWords(.zero, .oracle, 42) }));
    try testing.expectError(error.LoopMismatch, checkAgree(&.{ w, agreeWords(.stock, .oracle, 0) }));
    try testing.expectError(error.LoopMismatch, checkAgree(&.{ .{ agree_bad, agree_bad }, .{ agree_bad, agree_bad } }));
}

test "the spill fingerprint's loop tag: none at depth 1, the mode, round, core and digest at depth 2" {
    try testing.expectEqual(@as(?fingerprint.LoopTag, null), tagOf(.stock, .oracle, .{ 24, 36 }, 7));
    const r = tagOf(.r5a, .oracle, .{ 24, 36 }, 0xabc).?;
    try testing.expectEqual(fingerprint.LoopMode.r5a, r.mode);
    try testing.expectEqual(@as(u8, 0), r.round);
    try testing.expectEqual([2]u32{ 24, 36 }, r.core);
    try testing.expectEqual(@as(u64, 0xabc), r.digest);
    try testing.expectEqual(fingerprint.LoopMode.zero, tagOf(.zero, .trainer, .{ 24, 36 }, 0).?.mode);
    try testing.expectEqual(@as(u8, 1), tagOf(.zero, .trainer, .{ 24, 36 }, 0).?.round);
}

test "topology and core shape refusals" {
    try checkTopology(2, false, false); // (TP2 with the spill tier or without: both accepted)
    try testing.expectError(error.LoopNeedsTp2, checkTopology(4, false, false));
    try testing.expectError(error.LoopNeedsTp2, checkTopology(2, true, false));
    try testing.expectError(error.LoopNeedsNoKvShard, checkTopology(2, false, true));
    var why: config.Why = .{};
    const c = try config.parse(testing.allocator, config.test_config, &why);
    try checkCoreShape(&c, .{ 24, 36 });
    try testing.expectError(error.LoopCoreShape, checkCoreShape(&c, .{ 25, 36 })); // not an index source
    try testing.expectError(error.LoopCoreShape, checkCoreShape(&c, .{ 20, 36 })); // the candidate source, a kv source
    try testing.expectError(error.LoopCoreShape, checkCoreShape(&c, .{ 24, 38 })); // a DSpark tap inside
    try testing.expectError(error.LoopCoreShape, checkCoreShape(&c, .{ 14, 36 })); // Engram layer 14, kv source
    const d = Dims.fromConfig(&c);
    try testing.expectEqual(Dims{}, d);
}

fn dummyLayers() [max_layers]?Layer {
    var ls: [max_layers]?Layer = @splat(null);
    for (24..40) |i| ls[i] = std.mem.zeroes(Layer);
    return ls;
}

test "the visit schedule" {
    const ls = dummyLayers();
    // [0, 40): 36 + 12 + 4 = 52 visits in the oracle's order
    var it = visitsOf(.r5a, .{ 24, 36 }, &ls, 0, 40);
    var n: usize = 0;
    var lora: usize = 0;
    var turns: usize = 0;
    while (it.next()) |v| : (n += 1) {
        const want_layer: usize = if (n < 36) n else if (n < 48) n - 36 + 24 else n - 48 + 36;
        const want_pass: u1 = if (n >= 36 and n < 48) 1 else 0;
        try testing.expectEqual(want_layer, @as(usize, v.layer));
        try testing.expectEqual(want_pass, v.pass);
        const want_lora = (v.pass == 1 and v.layer >= 24 and v.layer < 36) or (v.pass == 0 and v.layer >= 36);
        try testing.expectEqual(want_lora, v.lora != null);
        if (v.lora) |p| try testing.expect(p == &ls[v.layer].?);
        if (v.lora != null) lora += 1;
        if (v.turn) turns += 1;
    }
    try testing.expectEqual(@as(usize, 52), n);
    try testing.expectEqual(@as(usize, 16), lora);
    try testing.expectEqual(@as(usize, 2), turns);
    // the last round stretch [14, 40): 22 + 12 + 4
    it = visitsOf(.r5a, .{ 24, 36 }, &ls, 14, 40);
    n = 0;
    while (it.next()) |_| n += 1;
    try testing.expectEqual(@as(usize, 38), n);
    // the earlier stretches never loop
    it = visitsOf(.r5a, .{ 24, 36 }, &ls, 1, 14);
    n = 0;
    while (it.next()) |v| : (n += 1) try testing.expect(v.pass == 0 and v.lora == null and !v.turn);
    try testing.expectEqual(@as(usize, 13), n);
    // zero mode: the same 52 visits, no LoRA
    it = visitsOf(.zero, .{ 24, 36 }, &ls, 0, 40);
    n = 0;
    while (it.next()) |v| : (n += 1) try testing.expect(v.lora == null);
    try testing.expectEqual(@as(usize, 52), n);
    // stock: 40 visits
    it = visitsOf(.stock, .{ 24, 36 }, &ls, 0, 40);
    n = 0;
    while (it.next()) |v| : (n += 1) try testing.expect(v.pass == 0 and !v.turn);
    try testing.expectEqual(@as(usize, 40), n);
}

test "memory arithmetic of §3.2" {
    const d: Dims = .{};
    const ring: usize = (128 + 16) * 512 * 2;
    try testing.expectEqual(@as(usize, 147456), ring);
    const p4 = plan(.r5a, d, 2, 12, 16, 4, ring, 2048);
    try testing.expectEqual(@as(usize, 1_251_328 * 4), p4.layer);
    try testing.expectEqual(@as(usize, 8_028_160), p4.entry);
    try testing.expectEqual(@as(usize, 88_113_152), p4.weights);
    try testing.expectEqual(@as(usize, 7_077_888), p4.rings);
    try testing.expectEqual(@as(usize, 83_886_080), p4.anchor_h);
    try testing.expectEqual(@as(usize, 32_768), p4.anchor_pre);
    try testing.expectEqual(@as(usize, 524_288 + 14_155_776 + 41_943_040 + 4_325_376), p4.scratch);
    // the spec's totals add the 48 shared-expert views' split-K counters (prompt.addLoopLinear, not ours)
    const counters: usize = 16 * (288 + 288 + 1280);
    try testing.expectEqual(@as(usize, 240_088_064), p4.total() + counters);
    const p1 = plan(.r5a, d, 2, 12, 16, 1, ring, 2048);
    try testing.expectEqual(@as(usize, 1_769_472), p1.rings);
    try testing.expectEqual(@as(usize, 234_779_648), p1.total() + counters);
    const z = plan(.zero, d, 2, 12, 16, 4, ring, 2048);
    try testing.expectEqual(@as(usize, 0), z.weights);
    try testing.expectEqual(@as(usize, 90_996_736), z.total());
    // both takes >= 64 MiB: prompt.Arena gives each its own block
    try testing.expect(p4.weights >= 64 << 20 and p4.region >= 64 << 20 and z.region >= 64 << 20);
    try testing.expectEqual(@as(usize, 0), plan(.stock, d, 2, 12, 16, 4, ring, 2048).total());
}

test "loop.json of r5a-000300 parses and fits the model" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = std.Io.Dir.cwd().readFileAlloc(testing.io, loop_ops.fixture_dir ++ "/loop.json", a, .limited(1 << 20)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    const m = try Meta.parse(a, bytes);
    try m.check(.{});
    try testing.expectEqual([2]u32{ 24, 36 }, m.core);
    try testing.expectEqual([2]u32{ 36, 40 }, m.codaRange());
    try testing.expectEqual(@as(u32, 3), m.passes);
    try testing.expectEqual(@as(f32, 2.0), m.scale);
    try testing.expectEqual(Round.trainer, m.round);
    try testing.expect(!m.control);
    try testing.expectEqual(@as(usize, 8), m.core_part.targets.len);
    try testing.expectEqualStrings("70ff56c95a45de6434b079bccc87eb3eee0c307b599d73e5568a344af8b8a4fe", m.entry_sha);
    try testing.expectError(error.LoopShape, m.check(.{ .dim = 4096 }));
    try testing.expectError(error.LoopCoreShape, m.check(.{ .layers = 30 }));
}

// A synthetic export at toy dims for the refusal tests.
const toy: Dims = .{ .dim = 32, .hc = 2, .heads = 4, .head_dim = 8, .q_rank = 16, .o_rank = 8, .o_groups = 2, .inter = 16, .layers = 6 };

const Broken = struct {
    format: []const u8 = format,
    control: bool = false,
    drop: ?Site = null, // a core layer's site left out of the safetensors
    wide: bool = false, // core layer 2's wkv B one column too wide
    bad_sha: bool = false, // loop.json's core sha of another file
};

const Tensor = struct { name: []const u8, shape: []const usize };

/// A safetensors file of F32 tensors whose values are their element index scaled by `salt`.
fn safetensors(a: std.mem.Allocator, ts: []const Tensor, salt: f32) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    var body: std.ArrayList(u8) = .empty;
    try header.append(a, '{');
    for (ts, 0..) |t, i| {
        var n: usize = 1;
        for (t.shape) |x| n *= x;
        const begin = body.items.len;
        for (0..n) |j| {
            var w: [4]u8 = undefined;
            std.mem.writeInt(u32, &w, @bitCast(@as(f32, @floatFromInt(j % 97)) * salt), .little);
            try body.appendSlice(a, &w);
        }
        if (i > 0) try header.append(a, ',');
        try header.print(a, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{t.name});
        for (t.shape, 0..) |x, k| try header.print(a, "{s}{d}", .{ if (k > 0) "," else "", x });
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ begin, body.items.len });
    }
    try header.append(a, '}');
    var out: std.ArrayList(u8) = .empty;
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.items.len, .little);
    try out.appendSlice(a, &len);
    try out.appendSlice(a, header.items);
    try out.appendSlice(a, body.items);
    return out.items;
}

fn layerTensors(a: std.mem.Allocator, list: *std.ArrayList(Tensor), li: usize, d: Dims, br: Broken, is_core: bool) !void {
    for (sites) |site| {
        if (is_core and br.drop == site) continue;
        const sh = siteShape(d, site);
        const groups: usize = if (site == .wo_a) d.o_groups else 1;
        for (0..groups) |g| {
            const stem = if (site == .wo_a) try groupStem(a, stems(site)[0], g) else stems(site)[0];
            const bn = if (is_core and br.wide and site == .wkv and li == 2) sh[1] + 1 else sh[1];
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "blocks.{d}.{s}.lora_a", .{ li, stem }), .shape = try a.dupe(usize, &.{ sh[0], d.lora_rank }) });
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "blocks.{d}.{s}.lora_b", .{ li, stem }), .shape = try a.dupe(usize, &.{ d.lora_rank, bn }) });
        }
    }
}

fn hexSha(bytes: []const u8) [64]u8 {
    var out: [32]u8 = undefined;
    Sha256.hash(bytes, &out, .{});
    return std.fmt.bytesToHex(out, .lower);
}

/// Writes the toy export (6 layers: core [2, 4), coda [4, 6)) under dir/<sub>.
fn writeToy(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub: []const u8, br: Broken) !void {
    const d = toy;
    const ent = [_]Tensor{
        .{ .name = "entry.p1.gs", .shape = &.{ d.hc, d.dim } },              .{ .name = "entry.p1.gm", .shape = &.{ d.hc, d.dim } },
        .{ .name = "entry.p1.a", .shape = &.{ 2 * d.dim, d.entry_rank } },   .{ .name = "entry.p1.b", .shape = &.{ d.entry_rank, d.dim } },
        .{ .name = "entry.p2.gs", .shape = &.{ d.hc, d.dim } },              .{ .name = "entry.p2.gm", .shape = &.{ d.hc, d.dim } },
        .{ .name = "entry.p2.a", .shape = &.{ 2 * d.dim, d.entry_rank } },   .{ .name = "entry.p2.b", .shape = &.{ d.entry_rank, d.dim } },
    };
    const entry_bytes = try safetensors(a, &ent, 0.01);
    var core_list: std.ArrayList(Tensor) = .empty;
    for (2..4) |li| try layerTensors(a, &core_list, li, d, br, true);
    const core_bytes = try safetensors(a, core_list.items, 0.02);
    var coda_list: std.ArrayList(Tensor) = .empty;
    for (4..6) |li| try layerTensors(a, &coda_list, li, d, br, false);
    const coda_bytes = try safetensors(a, coda_list.items, 0.03);
    const targets = "[\"shexp_w1\",\"shexp_w2\",\"shexp_w3\",\"wkv\",\"wo_a\",\"wo_b\",\"wq_a\",\"wq_b\"]";
    const entry_sha = hexSha(entry_bytes);
    const coda_sha = hexSha(coda_bytes);
    const core_sha = if (br.bad_sha) coda_sha else hexSha(core_bytes);
    const json = try std.fmt.allocPrint(a,
        \\{{"format": "{s}", "core": [2, 4], "coda": [4, 5], "passes": 3, "entry_rank": 128, "hidden": 32, "hc_mult": 2,
        \\ "lora_rank": 16, "lora_scale": 2.0, "lora_round": "trainer", "control": {s}, "entry_sha256": "{s}",
        \\ "adapters": {{"core": {{"layers": [2, 3], "adapter_sha256": "{s}", "targets": {s}}},
        \\  "coda": {{"layers": [4, 5], "adapter_sha256": "{s}", "targets": {s}}}}}}}
    , .{ br.format, if (br.control) "true" else "false", &entry_sha, &core_sha, targets, &coda_sha, targets });
    const files = [_][2][]const u8{
        .{ "loop.json", json },                         .{ "entry.safetensors", entry_bytes },
        .{ "core/adapter.safetensors", core_bytes },    .{ "coda/adapter.safetensors", coda_bytes },
        .{ "core/adapter_config.json", "{\"adapter_layers\": [2, 3], \"targets\": " ++ targets ++ ", \"wo_a_groups\": 2}" },
        .{ "coda/adapter_config.json", "{\"adapter_layers\": [4, 5], \"targets\": " ++ targets ++ ", \"wo_a_groups\": 2}" },
    };
    try dir.createDirPath(io, try std.fs.path.join(a, &.{ sub, "core" }));
    try dir.createDirPath(io, try std.fs.path.join(a, &.{ sub, "coda" }));
    for (files) |f| try dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub, f[0] }), .data = f[1] });
}

fn openToy(br: Broken) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeToy(a, io, tmp.dir, "x", br);
    const path = try std.fs.path.join(a, &.{ ".zig-cache", "tmp", &tmp.sub_path, "x" });
    var h = try HostAdapter.open(testing.allocator, io, path, toy);
    defer h.close(io);
    try testing.expectEqual([2]u32{ 2, 4 }, h.meta.core);
    try testing.expect(h.layers[2] != null and h.layers[5] != null and h.layers[1] == null);
    try testing.expectEqual(digestOf(h.json, h.sha), h.digest);
    // TP2 slices at the toy dims: wq_b B by local heads' columns, wo_a by groups, w2 A by rows
    var s = try h.slice(testing.allocator, 3, .wq_b, 1, 2);
    defer s.free(testing.allocator);
    try testing.expectEqual(@as(usize, 16), s.k);
    try testing.expectEqual(@as(usize, 16), s.n); // 2 local heads * 8
    const full_b = h.layers[3].?.pairs[@intFromEnum(Site.wq_b)].b; // [16, 32]
    try testing.expectEqual(@as(u32, @bitCast(s.b[16 + 3])), std.mem.readInt(u32, full_b[4 * (32 + 16 + 3) ..][0..4], .little));
    var w = try h.slice(testing.allocator, 4, .wo_a, 1, 2);
    defer w.free(testing.allocator);
    try testing.expectEqual(@as(usize, 1), w.groups);
    try testing.expectEqual(@as(usize, 16), w.k); // group_in = 4 / 2 * 8
    var w2 = try h.slice(testing.allocator, 4, .w2, 1, 2);
    defer w2.free(testing.allocator);
    try testing.expectEqual(@as(usize, 8), w2.k);
    try testing.expectEqual(@as(usize, 32), w2.n);
    try testing.expectEqual(@as(u32, @bitCast(w2.a[0])), std.mem.readInt(u32, h.layers[4].?.pairs[@intFromEnum(Site.w2)].a[4 * 8 * 16 ..][0..4], .little));
}

test "a toy export loads, and every §3.4 refusal refuses" {
    try openToy(.{});
    try testing.expectError(error.LoopFormat, openToy(.{ .format = "sushi-dsv41-loop-v0" }));
    try testing.expectError(error.LoopControl, openToy(.{ .control = true }));
    try testing.expectError(error.LoopTarget, openToy(.{ .drop = .wkv }));
    try testing.expectError(error.LoopTarget, openToy(.{ .drop = .wo_a }));
    try testing.expectError(error.LoopShape, openToy(.{ .wide = true }));
    try testing.expectError(error.LoopSha, openToy(.{ .bad_sha = true }));
}

/// The real export (adapters/r5a-000300 from the build root, or TF_DS_LOOP_TEST_ADAPTER), else the test skips.
fn realAdapterDir() []const u8 {
    if (env("TF_DS_LOOP_TEST_ADAPTER")) |v| return v;
    return "../../adapters/r5a-000300";
}

test "TP2 slices of r5a-000300 equal ShardedLayerLoRA's (slices.json)" {
    const gpa = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const want_bytes = std.Io.Dir.cwd().readFileAlloc(io, loop_ops.fixture_dir ++ "/slices.json", a, .limited(1 << 22)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    var h = HostAdapter.open(gpa, io, realAdapterDir(), .{}) catch |e| switch (e) {
        error.LoopNoAdapter, error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer h.close(io);
    const want = try std.json.parseFromSliceLeaky(std.json.Value, a, want_bytes, .{});
    const files = want.object.get("files").?.object;
    try testing.expectEqualStrings(files.get("entry").?.string, &h.sha[0]);
    try testing.expectEqualStrings(files.get("core").?.string, &h.sha[1]);
    try testing.expectEqualStrings(files.get("coda").?.string, &h.sha[2]);
    try testing.expectEqual(try std.fmt.parseInt(u64, want.object.get("digest").?.string, 16), h.digest);
    const ent = want.object.get("entry_p1").?.object;
    for ([_][]const u8{ "gs", "gm", "a", "b" }, h.entry) |name, bytes| try testing.expectEqualStrings(ent.get(name).?.string, &hexSha(bytes));
    var it = want.object.get("layers").?.object.iterator();
    var checked: usize = 0;
    while (it.next()) |kv| {
        const li = try std.fmt.parseInt(usize, kv.key_ptr.*, 10);
        for (0..2) |rank| {
            const rk = try std.fmt.allocPrint(a, "{d}", .{rank});
            const per = kv.value_ptr.object.get(rk).?.object;
            var s: [8]Slice = undefined;
            var n: usize = 0;
            defer for (s[0..n]) |*x| x.free(gpa);
            for (sites, 0..) |site, i| {
                s[i] = try h.slice(gpa, li, site, rank, 2);
                n += 1;
                const ka = try std.fmt.allocPrint(a, "{t}.A", .{site});
                const kb = try std.fmt.allocPrint(a, "{t}.B", .{site});
                try testing.expectEqualStrings(per.get(ka).?.string, &hexSha(std.mem.sliceAsBytes(s[i].a)));
                try testing.expectEqualStrings(per.get(kb).?.string, &hexSha(std.mem.sliceAsBytes(s[i].b)));
                checked += 2;
            }
            const pk = try gpa.alloc(f32, h.dims.dim * 32);
            defer gpa.free(pk);
            loop_ops.packPair(s[@intFromEnum(Site.wq_a)].a, s[@intFromEnum(Site.wkv)].a, pk, h.dims.dim);
            try testing.expectEqualStrings(per.get("in_a").?.string, &hexSha(std.mem.sliceAsBytes(pk)));
            loop_ops.packPair(s[@intFromEnum(Site.w1)].a, s[@intFromEnum(Site.w3)].a, pk, h.dims.dim);
            try testing.expectEqualStrings(per.get("sh_a").?.string, &hexSha(std.mem.sliceAsBytes(pk)));
        }
    }
    try testing.expectEqual(@as(usize, 16 * 2 * 16), checked);
}

test "every declaration compiles (upload, sharedViews and Loop's methods are not called by the host tests)" {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Loop);
    std.testing.refAllDecls(HostAdapter);
    std.testing.refAllDecls(Meta);
    std.testing.refAllDecls(Options);
    std.testing.refAllDecls(VisitIter);
    _ = &upload;
    _ = &uploadLayer;
    _ = &sharedViews;
}
