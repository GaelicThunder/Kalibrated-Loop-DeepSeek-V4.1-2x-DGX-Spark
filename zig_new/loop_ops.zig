//! The loop adapter's kernels (zig/kernels/cuda/dsv41_loop.cu, R5-A at TF_DS_DEPTH=2): launchers with their exact
//! geometry, and host references that replay each kernel's reduction order, so a kernel's output can be compared bit
//! for bit (pure add / mul paths) and the references against patched/loop_adapter.py's outputs on the fixtures
//! (tools/gen_loop_fixtures.py -> zig/tests/fixtures/loop/).
//!
//! The kernels (every output a fixed-order fp32 reduction: row-invariant and deterministic):
//! - lora_a: t[g][r][c] = sum_k f32(x[r, g * x_gstride + k]) * A[g][k][c] (the LoRA down-projection, C = 16 or 32).
//! - lora_b: out[g][r][n] (+)= scale * sum_{i<16} t[g][r][i] * B[g][i][n], into a bf16 base (bf16(base) + bf16(delta),
//!   the oracle's rounding) or an fp32 one.
//! - entry_mid / entry_out: WorkspaceEntry (loop_adapter.entry_apply) per row-stream.
//! - swiglu: the shared expert's activation of shared_expert_with_lora.
//!
//! Packed A, C = 32 (loop_adapter.Layer.in_a, .sh_a): A [K, 32] row-major, row k = (A1[k, 0..16], A2[k, 0..16]); one
//! lora_a gives t [R, 32] with t[r, 0..16] = x A1 and t[r, 16..32] = x A2. lora_b then reads the first pair's rows at
//! `t` and the second's at `t + 16 * 4` bytes, both with t_ld = 32 (see `packedHalf`).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const st = core.safetensors;

/// The LoRA rank every site uses (the kernels' lora_b sums exactly 16 terms).
pub const lora_rank = 16;
/// WorkspaceEntry's rank (tf_loop_entry_mid: one thread a column).
pub const entry_rank = 128;
/// tf_loop_entry_mid's shared rows (af, sf: 2 * 5120 floats = 40 KB of static shared memory).
pub const max_d = 5120;
/// The SwiGLU clamp of the served model (config.json swiglu_limit).
pub const swiglu_limit: f32 = 10.0;

pub const XKind = enum(c_int) { bf16 = 0, f32 = 1 };
/// bf16: out = bf16(f32(out) + f32(bf16(v))) (the oracle's bf16 sites: wq_a, wkv, wq_b, wo_a, w1, w3);
/// f32: out = out + v (wo_b, w2).
pub const OutKind = enum(c_int) { bf16 = 0, f32 = 1 };

/// lora_a's arguments: x rows `ldx` elements apart (group g's columns from g * x_gstride), A [G][K][C] (group g at
/// g * a_gstride floats), t [G][rows][C] f32.
pub const LoraA = struct {
    x: u64,
    ldx: usize,
    x_kind: XKind,
    a: u64,
    k: usize,
    c: usize = lora_rank,
    t: u64,
    rows: usize,
    groups: usize = 1,
    x_gstride: usize = 0,
    a_gstride: usize = 0,
};

/// lora_b's arguments: t rows t_ld floats apart (group g at g * t_gstride), B [G][16][n] (group g at g * b_gstride
/// floats), out rows ldo elements apart (group g at g * o_gstride elements).
pub const LoraB = struct {
    t: u64,
    t_ld: usize = lora_rank,
    b: u64,
    n: usize,
    scale: f32,
    out: u64,
    ldo: usize,
    out_kind: OutKind,
    rows: usize,
    groups: usize = 1,
    t_gstride: usize = 0,
    b_gstride: usize = 0,
    o_gstride: usize = 0,
};

/// WorkspaceEntry's weights on the device (loop_adapter.Entry has the same fields): f32 gs, gm [hc, D], a [2D, 128],
/// b [128, D].
pub const EntryW = struct { gs: u64, gm: u64, a: u64, b: u64 };

/// The t of a packed [A1 | A2] lora_a (C = 32): half 0 -> A1's rank columns, half 1 -> A2's; read with t_ld = 32.
pub fn packedHalf(t: u64, half: u1) u64 {
    return t + @as(u64, half) * lora_rank * 4;
}

pub const Kernels = struct {
    module: cuda.Module,
    lora_a: cuda.Function,
    lora_b: cuda.Function,
    entry_mid: cuda.Function,
    entry_out: cuda.Function,
    swiglu_fn: cuda.Function,

    /// The dsv41_loop image (cuda.kernels.dsv41_loop, or a fatbin's bytes).
    pub fn load(d: *const cuda.Driver, image: []const u8) !Kernels {
        if (image.len == 0) return error.NoLoopKernels;
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        return .{
            .module = m,
            .lora_a = try m.function("tf_loop_lora_a"),
            .lora_b = try m.function("tf_loop_lora_b"),
            .entry_mid = try m.function("tf_loop_entry_mid"),
            .entry_out = try m.function("tf_loop_entry_out"),
            .swiglu_fn = try m.function("tf_loop_swiglu"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.module.unload();
        k.* = undefined;
    }

    /// tf_loop_lora_a: grid (ceil(rows / 4), groups), block 256.
    pub fn loraA(k: *const Kernels, s: cuda.Stream, p: LoraA) !void {
        if (p.rows == 0) return;
        if (p.c != 16 and p.c != 32) return error.BadLoraColumns;
        if (p.groups == 0 or p.groups > 65535 or p.k == 0) return error.BadLoraShape;
        var a: cuda.Args = .{};
        a.add(p.x);
        a.add(@as(c_longlong, @intCast(p.ldx)));
        a.add(@as(c_int, @intFromEnum(p.x_kind)));
        a.add(p.a);
        a.add(@as(c_int, @intCast(p.k)));
        a.add(@as(c_int, @intCast(p.c)));
        a.add(p.t);
        a.add(@as(c_int, @intCast(p.rows)));
        a.add(@as(c_int, @intCast(p.groups)));
        a.add(@as(c_longlong, @intCast(p.x_gstride)));
        a.add(@as(c_longlong, @intCast(p.a_gstride)));
        try cuda.launch.launch(k.lora_a, .{ .grid = .{ .x = @intCast((p.rows + 3) / 4), .y = @intCast(p.groups) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// tf_loop_lora_b: grid (ceil(n / 256), rows, groups), block 256.
    pub fn loraB(k: *const Kernels, s: cuda.Stream, p: LoraB) !void {
        if (p.rows == 0) return;
        if (p.rows > 65535 or p.groups == 0 or p.groups > 65535 or p.n == 0) return error.BadLoraShape;
        if (p.t_ld < lora_rank) return error.BadLoraShape;
        var a: cuda.Args = .{};
        a.add(p.t);
        a.add(@as(c_int, @intCast(p.t_ld)));
        a.add(p.b);
        a.add(@as(c_int, @intCast(p.n)));
        a.add(p.scale);
        a.add(p.out);
        a.add(@as(c_longlong, @intCast(p.ldo)));
        a.add(@as(c_int, @intFromEnum(p.out_kind)));
        a.add(@as(c_int, @intCast(p.rows)));
        a.add(@as(c_int, @intCast(p.groups)));
        a.add(@as(c_longlong, @intCast(p.t_gstride)));
        a.add(@as(c_longlong, @intCast(p.b_gstride)));
        a.add(@as(c_longlong, @intCast(p.o_gstride)));
        try cuda.launch.launch(k.lora_b, .{ .grid = .{ .x = @intCast((p.n + 255) / 256), .y = @intCast(p.rows), .z = @intCast(p.groups) }, .block = .{ .x = 256 } }, s, &a);
    }

    /// tf_loop_entry_mid: anchor, s bf16 [rs, d] -> mid f32 [rs, 128], stat f32 [rs, 4]; grid rs, block 128.
    pub fn entryMid(k: *const Kernels, s: cuda.Stream, anchor: u64, sv: u64, a: u64, mid: u64, stat: u64, rs: usize, d: usize) !void {
        if (rs == 0) return;
        if (d == 0 or d > max_d) return error.BadEntryWidth;
        var g: cuda.Args = .{};
        g.add(anchor);
        g.add(sv);
        g.add(a);
        g.add(mid);
        g.add(stat);
        g.add(@as(c_int, @intCast(rs)));
        g.add(@as(c_int, @intCast(d)));
        try cuda.launch.launch(k.entry_mid, .{ .grid = .{ .x = @intCast(rs) }, .block = .{ .x = entry_rank } }, s, &g);
    }

    /// tf_loop_entry_out: out bf16 [rows * hc, d] (never anchor or s); grid (rows * hc, ceil(d / 256)), block 256.
    pub fn entryOut(k: *const Kernels, s: cuda.Stream, anchor: u64, sv: u64, stat: u64, mid: u64, b: u64, gs: u64, gm: u64, out: u64, rows: usize, hc: usize, d: usize) !void {
        if (rows == 0) return;
        if (d == 0 or d > max_d or hc == 0) return error.BadEntryWidth;
        if (out == anchor or out == sv) return error.EntryInPlace;
        var g: cuda.Args = .{};
        for ([_]u64{ anchor, sv, stat, mid, b, gs, gm, out }) |v| g.add(v);
        g.add(@as(c_int, @intCast(rows)));
        g.add(@as(c_int, @intCast(hc)));
        g.add(@as(c_int, @intCast(d)));
        try cuda.launch.launch(k.entry_out, .{ .grid = .{ .x = @intCast(rows * hc), .y = @intCast((d + 255) / 256) }, .block = .{ .x = 256 } }, s, &g);
    }

    /// The whole WorkspaceEntry: entry_mid then entry_out (mid [rows * hc, 128], stat [rows * hc, 4] scratch).
    pub fn entry(k: *const Kernels, s: cuda.Stream, anchor: u64, sv: u64, e: EntryW, mid: u64, stat: u64, out: u64, rows: usize, hc: usize, d: usize) !void {
        try k.entryMid(s, anchor, sv, e.a, mid, stat, rows * hc, d);
        try k.entryOut(s, anchor, sv, stat, mid, e.b, e.gs, e.gm, out, rows, hc, d);
    }

    /// tf_loop_swiglu over `count` elements: grid-stride, blocks of 256 (at most 65535).
    pub fn swiglu(k: *const Kernels, s: cuda.Stream, g: u64, u: u64, hh: u64, count: usize, limit: f32) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(g);
        a.add(u);
        a.add(hh);
        a.add(@as(c_ulonglong, count));
        a.add(limit);
        try cuda.launch.launch(k.swiglu_fn, .{ .grid = .{ .x = blocks(count, 256) }, .block = .{ .x = 256 } }, s, &a);
    }
};

fn blocks(count: usize, threads: usize) u32 {
    return @intCast(@min((count + threads - 1) / threads, 65535));
}

// -- bf16 ---------------------------------------------------------------------------------------------------------

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// __float2bfloat16_rn: round to nearest even; a NaN stays a (quiet) NaN.
pub fn f32ToBf16(v: f32) u16 {
    const x: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((x >> 16) | 0x40);
    const lsb = (x >> 16) & 1;
    return @truncate((x +% 0x7fff +% lsb) >> 16);
}

/// The distance in bf16 steps (ordered as integers, +0 and -0 equal).
pub fn bf16Ulps(a: u16, b: u16) u32 {
    const oa: i32 = if (a & 0x8000 != 0) -@as(i32, a & 0x7fff) else @as(i32, a);
    const ob: i32 = if (b & 0x8000 != 0) -@as(i32, b & 0x7fff) else @as(i32, b);
    return @abs(oa - ob);
}

// -- host references: each kernel's arithmetic in its reduction order ---------------------------------------------

/// A warp's __shfl_xor tree (16, 8, 4, 2, 1) as each lane sees it; lane 0's sum.
fn warpTree(v: [32]f32) f32 {
    var cur = v;
    var off: usize = 16;
    while (off > 0) : (off >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = cur[l] + cur[l ^ off];
        cur = next;
    }
    return cur[0];
}

/// A block's per-thread partials summed as the kernels do: a tree per warp, then the warps in order.
fn blockTree(comptime threads: usize, part: *const [threads]f32) f32 {
    const warps = threads / 32;
    var w: [warps]f32 = undefined;
    for (0..warps) |i| w[i] = warpTree(part[i * 32 ..][0..32].*);
    var s = w[0];
    for (1..warps) |i| s = s + w[i];
    return s;
}

/// x of lora_a as the host holds it.
pub const XIn = union(enum) {
    bf16: []const u16,
    f32: []const f32,

    fn at(x: XIn, i: usize) f32 {
        return switch (x) {
            .bf16 => |v| bf16ToF32(v[i]),
            .f32 => |v| v[i],
        };
    }
};

/// tf_loop_lora_a on the host (same arguments; t [groups][rows][c]).
pub fn refLoraA(x: XIn, ldx: usize, a: []const f32, k: usize, c: usize, t: []f32, rows: usize, groups: usize, x_gstride: usize, a_gstride: usize) void {
    for (0..groups) |g| for (0..rows) |r| for (0..c) |col| {
        var part: [256]f32 = undefined;
        for (0..256) |tid| {
            var acc: f32 = 0.0;
            var kk = tid;
            while (kk < k) : (kk += 256) acc = acc + x.at(r * ldx + g * x_gstride + kk) * a[g * a_gstride + kk * c + col];
            part[tid] = acc;
        }
        t[(g * rows + r) * c + col] = blockTree(256, &part);
    };
}

/// lora_b's output as the host holds it.
pub const OutRef = union(enum) {
    bf16: []u16,
    f32: []f32,
};

/// tf_loop_lora_b on the host (same arguments).
pub fn refLoraB(t: []const f32, t_ld: usize, b: []const f32, n: usize, scale: f32, out: OutRef, ldo: usize, rows: usize, groups: usize, t_gstride: usize, b_gstride: usize, o_gstride: usize) void {
    for (0..groups) |g| for (0..rows) |r| for (0..n) |col| {
        var z: f32 = 0.0;
        for (0..lora_rank) |i| z = z + t[g * t_gstride + r * t_ld + i] * b[g * b_gstride + i * n + col];
        const v = z * scale;
        const o = g * o_gstride + r * ldo + col;
        switch (out) {
            .bf16 => |ob| ob[o] = f32ToBf16(bf16ToF32(ob[o]) + bf16ToF32(f32ToBf16(v))),
            .f32 => |of| of[o] = of[o] + v,
        }
    };
}

fn rmsOf(part: *const [entry_rank]f32, d: usize) f32 {
    return @sqrt(blockTree(entry_rank, part) / @as(f32, @floatFromInt(d)) + 1e-6);
}

/// tf_loop_entry_mid on the host: anchor, s bf16 [rs, d], A [2d, 128] -> mid [rs, 128], stat [rs, 4].
pub fn refEntryMid(gpa: std.mem.Allocator, anchor: []const u16, s: []const u16, a: []const f32, mid: []f32, stat: []f32, rs: usize, d: usize) !void {
    const ns = try gpa.alloc(f32, d);
    defer gpa.free(ns);
    const na = try gpa.alloc(f32, d);
    defer gpa.free(na);
    for (0..rs) |row| {
        const ar = anchor[row * d ..][0..d];
        const sr = s[row * d ..][0..d];
        var pa: [entry_rank]f32 = undefined;
        var ps: [entry_rank]f32 = undefined;
        for (0..entry_rank) |tid| {
            var sa: f32 = 0.0;
            var ss: f32 = 0.0;
            var kk = tid;
            while (kk < d) : (kk += entry_rank) {
                const av = bf16ToF32(ar[kk]);
                const sv = bf16ToF32(sr[kk]);
                sa = sa + av * av;
                ss = ss + sv * sv;
            }
            pa[tid] = sa;
            ps[tid] = ss;
        }
        const ra = rmsOf(&pa, d);
        const rsv = rmsOf(&ps, d);
        var pn: [entry_rank]f32 = undefined;
        for (0..entry_rank) |tid| {
            var sn: f32 = 0.0;
            var kk = tid;
            while (kk < d) : (kk += entry_rank) {
                ns[kk] = bf16ToF32(sr[kk]) / rsv;
                na[kk] = bf16ToF32(ar[kk]) / ra;
                sn = sn + ns[kk] * ns[kk];
            }
            pn[tid] = sn;
        }
        const rn = rmsOf(&pn, d);
        for (0..entry_rank) |c| {
            var acc: f32 = 0.0;
            for (0..d) |kk| acc = acc + ns[kk] * a[kk * entry_rank + c];
            for (0..d) |kk| acc = acc + na[kk] * a[(d + kk) * entry_rank + c];
            mid[row * entry_rank + c] = acc;
        }
        stat[row * 4 ..][0..4].* = .{ ra, rsv, rn, ra / rn };
    }
}

/// tf_loop_entry_out on the host: out bf16 [rows * hc, d].
pub fn refEntryOut(anchor: []const u16, s: []const u16, stat: []const f32, mid: []const f32, b: []const f32, gs: []const f32, gm: []const f32, out: []u16, rows: usize, hc: usize, d: usize) void {
    for (0..rows * hc) |row| {
        const j = row % hc;
        const rsv = stat[row * 4 + 1];
        const q = stat[row * 4 + 3];
        for (0..d) |n| {
            var delta: f32 = 0.0;
            for (0..entry_rank) |c| delta = delta + mid[row * entry_rank + c] * b[c * d + n];
            const av = bf16ToF32(anchor[row * d + n]);
            const ns = bf16ToF32(s[row * d + n]) / rsv;
            const s_hat = ns * q;
            const t1 = s_hat - av;
            const t2 = std.math.tanh(gs[j * d + n]) * t1;
            const t3 = av + t2;
            const t4 = gm[j * d + n] * delta;
            out[row * d + n] = f32ToBf16(t3 + t4);
        }
    }
}

/// tf_loop_swiglu on the host.
pub fn refSwiglu(g: []const u16, u: []const u16, hh: []u16, limit: f32) void {
    for (g, u, hh) |gv, uv, *o| {
        const gf = @min(bf16ToF32(gv), limit);
        const uf = @min(@max(bf16ToF32(uv), -limit), limit);
        const sl = gf / (1.0 + @exp(-gf));
        o.* = f32ToBf16(sl * uf);
    }
}

/// A packed [A1 | A2] [k, 32] from two A [k, 16] (loop_adapter's in_a and sh_a layout).
pub fn packPair(a1: []const f32, a2: []const f32, out: []f32, k: usize) void {
    for (0..k) |r| {
        @memcpy(out[r * 32 ..][0..16], a1[r * 16 ..][0..16]);
        @memcpy(out[r * 32 + 16 ..][0..16], a2[r * 16 ..][0..16]);
    }
}

// -- fixtures (tools/gen_loop_fixtures.py) -------------------------------------------------------------------------

/// The fixtures' directory from the build root (zig build test runs there); tf-dsv41-loop-check takes its own.
pub const fixture_dir = "zig/tests/fixtures/loop";

/// One `<name>_case.safetensors` of the fixtures, its tensors copied out as aligned host arrays.
pub const Fixture = struct {
    file: st.File,
    arena: std.heap.ArenaAllocator,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) !Fixture {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const path = try std.fmt.allocPrint(arena.allocator(), "{s}/{s}_case.safetensors", .{ dir, name });
        const file = try st.File.open(gpa, io, path);
        return .{ .file = file, .arena = arena };
    }

    pub fn close(f: *Fixture, io: std.Io) void {
        f.file.close(io);
        f.arena.deinit();
        f.* = undefined;
    }

    pub fn tensor(f: *const Fixture, name: []const u8) !st.Tensor {
        return f.file.get(name) orelse error.FixtureMissing;
    }

    pub fn f32s(f: *Fixture, name: []const u8) ![]f32 {
        const t = try f.tensor(name);
        if (t.dtype != .f32) return error.FixtureDType;
        const out = try f.arena.allocator().alloc(f32, t.bytes.len / 4);
        for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little));
        return out;
    }

    pub fn bf16s(f: *Fixture, name: []const u8) ![]u16 {
        const t = try f.tensor(name);
        if (t.dtype != .bf16) return error.FixtureDType;
        const out = try f.arena.allocator().alloc(u16, t.bytes.len / 2);
        for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little);
        return out;
    }

    pub fn dim(f: *const Fixture, name: []const u8, i: usize) !usize {
        return (try f.tensor(name)).dim(i);
    }
};

/// The worst bf16 distance between two arrays (in steps).
pub fn maxUlps(got: []const u16, want: []const u16) u32 {
    var m: u32 = 0;
    for (got, want) |g, w| m = @max(m, bf16Ulps(g, w));
    return m;
}

/// The worst |got - want| over max |want| (a norm-relative error: fp32 sums in another order).
pub fn normRel(got: []const f32, want: []const f32) f32 {
    var scale: f32 = 0;
    for (want) |w| scale = @max(scale, @abs(w));
    var m: f32 = 0;
    for (got, want) |g, w| m = @max(m, @abs(g - w));
    return if (scale == 0) m else m / scale;
}

/// Opens a fixture, or skips the test when the fixtures were not generated (`python3 tools/gen_loop_fixtures.py`).
fn openFixture(gpa: std.mem.Allocator, name: []const u8) !Fixture {
    return Fixture.open(gpa, std.testing.io, fixture_dir, name) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
}

const testing = std.testing;
/// fp32 against the oracle (torch reduces in another order): norm-relative.
const f32_tol: f32 = 1e-5;

test "bf16 rounding is round to nearest even" {
    try testing.expectEqual(@as(u16, 0x3f80), f32ToBf16(1.0));
    try testing.expectEqual(@as(u16, 0x3f80), f32ToBf16(@bitCast(@as(u32, 0x3f808000)))); // tie to even (down)
    try testing.expectEqual(@as(u16, 0x3f82), f32ToBf16(@bitCast(@as(u32, 0x3f818000)))); // tie to even (up)
    try testing.expectEqual(@as(u16, 0x3f81), f32ToBf16(@bitCast(@as(u32, 0x3f808001))));
    try testing.expectEqual(@as(u32, 0), bf16Ulps(0x0000, 0x8000));
    try testing.expectEqual(@as(u32, 2), bf16Ulps(0x0001, 0x8001));
}

test "launch geometry" {
    try testing.expectEqual(@as(u32, 1), blocks(1, 256));
    try testing.expectEqual(@as(u32, 65535), blocks(1 << 40, 256));
    try testing.expectEqual(@as(u64, 0x1000 + 64), packedHalf(0x1000, 1));
}

test "lora_a's host reference is row invariant" {
    const gpa = testing.allocator;
    const k = 700;
    const x = try gpa.alloc(f32, 6 * k);
    defer gpa.free(x);
    const a = try gpa.alloc(f32, k * 32);
    defer gpa.free(a);
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    for (x) |*v| v.* = rnd.floatNorm(f32);
    for (a) |*v| v.* = rnd.floatNorm(f32) * 0.05;
    var t6: [6 * 32]f32 = undefined;
    var t1: [32]f32 = undefined;
    refLoraA(.{ .f32 = x }, k, a, k, 32, &t6, 6, 1, 0, 0);
    refLoraA(.{ .f32 = x[4 * k ..][0..k] }, k, a, k, 32, &t1, 1, 1, 0, 0);
    try testing.expectEqualSlices(u32, @as(*const [32]u32, @ptrCast(&t1)), @as(*const [32]u32, @ptrCast(t6[4 * 32 ..][0..32])));
}

test "lora_a packed [A1 | A2] and lora_b (bf16 and f32 sites) against loop_adapter.lora_delta" {
    const gpa = testing.allocator;
    var f = try openFixture(gpa, "lora");
    defer f.close(testing.io);
    const r = try f.dim("x", 0);
    const k = try f.dim("x", 1);
    const n1 = try f.dim("b1", 1);
    const n2 = try f.dim("b2", 1);
    const scale: f32 = 2.0;
    const x = try f.bf16s("x");
    const a1 = try f.f32s("a1");
    const a2 = try f.f32s("a2");
    const packed_a = try gpa.alloc(f32, k * 32);
    defer gpa.free(packed_a);
    packPair(a1, a2, packed_a, k);
    // one C = 32 lora_a for both pairs
    const t = try gpa.alloc(f32, r * 32);
    defer gpa.free(t);
    refLoraA(.{ .bf16 = x }, k, packed_a, k, 32, t, r, 1, 0, 0);
    try testing.expect(normRel(t, try f.f32s("t")) <= f32_tol);
    // the two halves of t with t_ld 32 into the bf16 bases
    const o1 = try f.bf16s("base1");
    refLoraB(t[0..], 32, try f.f32s("b1"), n1, scale, .{ .bf16 = o1 }, n1, r, 1, 0, 0, 0);
    try testing.expect(maxUlps(o1, try f.bf16s("out1")) <= 1);
    const o2 = try f.bf16s("base2");
    refLoraB(t[16..], 32, try f.f32s("b2"), n2, scale, .{ .bf16 = o2 }, n2, r, 1, 0, 0, 0);
    try testing.expect(maxUlps(o2, try f.bf16s("out2")) <= 1);
    // C = 16 into an fp32 base, x bf16 then x f32
    const t16 = try gpa.alloc(f32, r * 16);
    defer gpa.free(t16);
    refLoraA(.{ .bf16 = x }, k, a1, k, 16, t16, r, 1, 0, 0);
    const of = try f.f32s("basef");
    refLoraB(t16, 16, try f.f32s("b1"), n1, scale, .{ .f32 = of }, n1, r, 1, 0, 0, 0);
    try testing.expect(normRel(of, try f.f32s("outf")) <= f32_tol);
    refLoraA(.{ .f32 = try f.f32s("xf") }, k, a1, k, 16, t16, r, 1, 0, 0);
    const off = try f.f32s("basef");
    refLoraB(t16, 16, try f.f32s("b1"), n1, scale, .{ .f32 = off }, n1, r, 1, 0, 0, 0);
    try testing.expect(normRel(off, try f.f32s("outff")) <= f32_tol);
}

test "grouped wo_a lora against loop_adapter.grouped_wo_a_lora_delta" {
    const gpa = testing.allocator;
    var f = try openFixture(gpa, "wo_a");
    defer f.close(testing.io);
    const tr = try f.dim("x", 0);
    const g = try f.dim("x", 1);
    const gin = try f.dim("x", 2);
    const gout = try f.dim("b", 2);
    const t = try gpa.alloc(f32, g * tr * 16);
    defer gpa.free(t);
    // x [T, G, gin]: row stride G * gin, group g's columns from g * gin; A [G, gin, 16]: group stride gin * 16
    refLoraA(.{ .bf16 = try f.bf16s("x") }, g * gin, try f.f32s("a"), gin, 16, t, tr, g, gin, gin * 16);
    const out = try f.bf16s("base");
    // t [G][T][16]: group stride T * 16; B [G, 16, gout]; out [T, G, gout]: row stride G * gout, group stride gout
    refLoraB(t, 16, try f.f32s("b"), gout, 2.0, .{ .bf16 = out }, g * gout, tr, g, tr * 16, 16 * gout, gout);
    try testing.expect(maxUlps(out, try f.bf16s("out")) <= 1);
}

test "WorkspaceEntry against loop_adapter.entry_apply" {
    const gpa = testing.allocator;
    var f = try openFixture(gpa, "entry");
    defer f.close(testing.io);
    const tr = try f.dim("anchor", 0);
    const hc = try f.dim("anchor", 1);
    const d = try f.dim("anchor", 2);
    const rs = tr * hc;
    const anchor = try f.bf16s("anchor");
    const s = try f.bf16s("s");
    const mid = try gpa.alloc(f32, rs * entry_rank);
    defer gpa.free(mid);
    const stat = try gpa.alloc(f32, rs * 4);
    defer gpa.free(stat);
    try refEntryMid(gpa, anchor, s, try f.f32s("a"), mid, stat, rs, d);
    try testing.expect(normRel(stat, try f.f32s("stat")) <= f32_tol);
    try testing.expect(normRel(mid, try f.f32s("mid")) <= f32_tol);
    const out = try gpa.alloc(u16, rs * d);
    defer gpa.free(out);
    refEntryOut(anchor, s, stat, mid, try f.f32s("b"), try f.f32s("gs"), try f.f32s("gm"), out, tr, hc, d);
    try testing.expect(maxUlps(out, try f.bf16s("out")) <= 1);
}

test "shared expert SwiGLU against shared_expert_with_lora's activation" {
    const gpa = testing.allocator;
    var f = try openFixture(gpa, "swiglu");
    defer f.close(testing.io);
    const g = try f.bf16s("g");
    const hh = try gpa.alloc(u16, g.len);
    defer gpa.free(hh);
    refSwiglu(g, try f.bf16s("u"), hh, swiglu_limit);
    try testing.expect(maxUlps(hh, try f.bf16s("hh")) <= 1);
}

test "every declaration compiles" {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Kernels);
    std.testing.refAllDecls(Fixture);
}
