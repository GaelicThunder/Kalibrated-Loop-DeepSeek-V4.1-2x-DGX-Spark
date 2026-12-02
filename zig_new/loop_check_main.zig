//! tf-dsv41-loop-check [FIXTURE_DIR] [--rows N]: the loop adapter's kernels (dsv41_loop.cu) on the GPU against
//! loop_ops.zig's host references (bit for bit on the pure add / mul paths, <= 1 bf16 step after expf / tanhf) and
//! patched/loop_adapter.py's outputs on the fixtures (tools/gen_loop_fixtures.py; fp32 norm-relative <= 1e-5, bf16
//! <= 1 step); then at the served widths (D 5120, K 5120 / 4096 / 1152, entry rank 128) row invariance (R = 1, 6, 16,
//! 48 and N = --rows, default 2048: each launch's rows equal the same rows of the N-row launch bit for bit, the batch
//! starting at another place in a 4-row tile) and determinism (the N-row launches twice, equal bits). Needs ~0.5 GB of
//! device memory (and ~1 GB of host memory) at N = 2048. Prints one PASS / FAIL line a check; exit 0 when every check passes.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");
const ops = dsv41.loop_ops;

const usage = "usage: tf-dsv41-loop-check [FIXTURE_DIR] [--rows N]\n";

/// Device buffers of one run, freed together.
const Gpu = struct {
    d: *const cuda.Driver,
    s: cuda.Stream,
    gpa: std.mem.Allocator,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,

    fn alloc(g: *Gpu, bytes: usize) !u64 {
        const b = try cuda.DeviceBuffer.alloc(g.d, @max(bytes, 256));
        try g.bufs.append(g.gpa, b);
        return b.ptr;
    }

    fn put(g: *Gpu, comptime T: type, v: []const T) !u64 {
        const p = try g.alloc(v.len * @sizeOf(T));
        try g.set(T, p, v);
        return p;
    }

    /// In the stream's order: a plain cuMemcpyHtoD from pageable memory may return before its DMA lands, and the
    /// kernels run on a non-blocking stream that does not wait for it. Synchronized at once (`v` may be a temporary).
    fn set(g: *Gpu, comptime T: type, p: u64, v: []const T) !void {
        try g.d.check(g.d.api.cuMemcpyHtoDAsync_v2(p, v.ptr, v.len * @sizeOf(T), g.s.handle), "cuMemcpyHtoDAsync");
        try g.s.synchronize();
    }

    fn get(g: *Gpu, comptime T: type, p: u64, out: []T) !void {
        try g.s.synchronize();
        try g.d.check(g.d.api.cuMemcpyDtoH_v2(out.ptr, p, out.len * @sizeOf(T)), "cuMemcpyDtoH");
    }

    fn deinit(g: *Gpu) void {
        for (g.bufs.items) |*b| b.free();
        g.bufs.deinit(g.gpa);
    }
};

const Report = struct {
    w: *std.Io.Writer,
    failed: usize = 0,
    passed: usize = 0,

    fn check(r: *Report, ok: bool, comptime what: []const u8, args: anytype) !void {
        if (ok) r.passed += 1 else r.failed += 1;
        try r.w.print("{s} ", .{if (ok) "PASS" else "FAIL"});
        try r.w.print(what ++ "\n", args);
        try r.w.flush();
    }
};

fn sameBits(comptime T: type, a: []const T, b: []const T) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

fn randBf16(a: std.mem.Allocator, rnd: std.Random, n: usize, scale: f32) ![]u16 {
    const out = try a.alloc(u16, n);
    for (out) |*v| v.* = ops.f32ToBf16(rnd.floatNorm(f32) * scale);
    return out;
}

fn randF32(a: std.mem.Allocator, rnd: std.Random, n: usize, scale: f32) ![]f32 {
    const out = try a.alloc(f32, n);
    for (out) |*v| v.* = rnd.floatNorm(f32) * scale;
    return out;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    var dir: []const u8 = ops.fixture_dir;
    var big: usize = 2048;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--rows") and i + 1 < args.len) {
            big = try std.fmt.parseInt(usize, args[i + 1], 10);
            i += 1;
        } else if (std.mem.startsWith(u8, args[i], "-")) {
            std.debug.print("{s}", .{usage});
            return 2;
        } else dir = args[i];
    }
    if (big < 48) big = 48;
    var out_buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);
    var rep: Report = .{ .w = &out.interface };

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var k = try ops.Kernels.load(&driver, cuda.kernels.dsv41_loop);
    defer k.unload();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var g: Gpu = .{ .d = &driver, .s = stream, .gpa = init.gpa };
    defer g.deinit();

    try fixtures(a, io, &g, &k, dir, &rep);
    try served(a, &g, &k, big, &rep);

    try rep.w.print("{{\"passed\": {d}, \"failed\": {d}, \"ok\": {s}}}\n", .{ rep.passed, rep.failed, if (rep.failed == 0) "true" else "false" });
    try rep.w.flush();
    return if (rep.failed == 0) 0 else 1;
}

/// Every kernel on the fixtures: against the host reference and against the oracle's outputs.
fn fixtures(a: std.mem.Allocator, io: std.Io, g: *Gpu, k: *const ops.Kernels, dir: []const u8, rep: *Report) !void {
    const s = g.s;
    {
        var f = try ops.Fixture.open(a, io, dir, "lora");
        defer f.close(io);
        const r = try f.dim("x", 0);
        const kk = try f.dim("x", 1);
        const n1 = try f.dim("b1", 1);
        const n2 = try f.dim("b2", 1);
        const x = try f.bf16s("x");
        const pk = try a.alloc(f32, kk * 32);
        ops.packPair(try f.f32s("a1"), try f.f32s("a2"), pk, kk);
        const dx = try g.put(u16, x);
        const da = try g.put(f32, pk);
        const dt = try g.alloc(r * 32 * 4);
        try k.loraA(s, .{ .x = dx, .ldx = kk, .x_kind = .bf16, .a = da, .k = kk, .c = 32, .t = dt, .rows = r });
        const t = try a.alloc(f32, r * 32);
        try g.get(f32, dt, t);
        const ht = try a.alloc(f32, r * 32);
        ops.refLoraA(.{ .bf16 = x }, kk, pk, kk, 32, ht, r, 1, 0, 0);
        try rep.check(sameBits(f32, t, ht), "lora_a C=32 (packed [A1|A2]) == host reference, bitwise", .{});
        try rep.check(ops.normRel(t, try f.f32s("t")) <= 1e-5, "lora_a C=32 vs oracle x @ [A1|A2]: rel {e}", .{ops.normRel(t, try f.f32s("t"))});
        // the two halves of t (t_ld 32) into bf16 bases
        for ([2][]const u8{ "1", "2" }, [2]usize{ n1, n2 }, [2]u1{ 0, 1 }) |sfx, n, half| {
            const base = try f.bf16s(try std.fmt.allocPrint(a, "base{s}", .{sfx}));
            const want = try f.bf16s(try std.fmt.allocPrint(a, "out{s}", .{sfx}));
            const b = try f.f32s(try std.fmt.allocPrint(a, "b{s}", .{sfx}));
            const dout = try g.put(u16, base);
            try k.loraB(s, .{ .t = ops.packedHalf(dt, half), .t_ld = 32, .b = try g.put(f32, b), .n = n, .scale = 2.0, .out = dout, .ldo = n, .out_kind = .bf16, .rows = r });
            const got = try a.alloc(u16, base.len);
            try g.get(u16, dout, got);
            const host = try a.dupe(u16, base);
            ops.refLoraB(ht[@as(usize, half) * 16 ..], 32, b, n, 2.0, .{ .bf16 = host }, n, r, 1, 0, 0, 0);
            try rep.check(sameBits(u16, got, host), "lora_b bf16 half {d} (t_ld 32) == host reference, bitwise", .{half});
            try rep.check(ops.maxUlps(got, want) <= 1, "lora_b bf16 half {d} vs oracle base + lora_delta: {d} ulp", .{ half, ops.maxUlps(got, want) });
        }
        // C = 16 into an fp32 base: x bf16, then x f32
        for ([2]bool{ false, true }) |xf| {
            const a1 = try f.f32s("a1");
            const b1 = try f.f32s("b1");
            const basef = try f.f32s("basef");
            const want = try f.f32s(if (xf) "outff" else "outf");
            const t16 = try g.alloc(r * 16 * 4);
            const xin: ops.XIn = if (xf) .{ .f32 = try f.f32s("xf") } else .{ .bf16 = x };
            const dxi = switch (xin) {
                .f32 => |v| try g.put(f32, v),
                .bf16 => |v| try g.put(u16, v),
            };
            try k.loraA(s, .{ .x = dxi, .ldx = kk, .x_kind = if (xf) .f32 else .bf16, .a = try g.put(f32, a1), .k = kk, .t = t16, .rows = r });
            const dout = try g.put(f32, basef);
            try k.loraB(s, .{ .t = t16, .b = try g.put(f32, b1), .n = n1, .scale = 2.0, .out = dout, .ldo = n1, .out_kind = .f32, .rows = r });
            const got = try a.alloc(f32, basef.len);
            try g.get(f32, dout, got);
            const ht16 = try a.alloc(f32, r * 16);
            ops.refLoraA(xin, kk, a1, kk, 16, ht16, r, 1, 0, 0);
            const host = try a.dupe(f32, basef);
            ops.refLoraB(ht16, 16, b1, n1, 2.0, .{ .f32 = host }, n1, r, 1, 0, 0, 0);
            try rep.check(sameBits(f32, got, host), "lora_a C=16 + lora_b f32 (x {s}) == host reference, bitwise", .{if (xf) "f32" else "bf16"});
            try rep.check(ops.normRel(got, want) <= 1e-5, "lora f32 site (x {s}) vs oracle: rel {e}", .{ if (xf) "f32" else "bf16", ops.normRel(got, want) });
        }
    }
    {
        var f = try ops.Fixture.open(a, io, dir, "wo_a");
        defer f.close(io);
        const tr = try f.dim("x", 0);
        const gg = try f.dim("x", 1);
        const gin = try f.dim("x", 2);
        const gout = try f.dim("b", 2);
        const x = try f.bf16s("x");
        const aa = try f.f32s("a");
        const bb = try f.f32s("b");
        const base = try f.bf16s("base");
        const dt = try g.alloc(gg * tr * 16 * 4);
        try k.loraA(s, .{ .x = try g.put(u16, x), .ldx = gg * gin, .x_kind = .bf16, .a = try g.put(f32, aa), .k = gin, .t = dt, .rows = tr, .groups = gg, .x_gstride = gin, .a_gstride = gin * 16 });
        const dout = try g.put(u16, base);
        try k.loraB(s, .{ .t = dt, .b = try g.put(f32, bb), .n = gout, .scale = 2.0, .out = dout, .ldo = gg * gout, .out_kind = .bf16, .rows = tr, .groups = gg, .t_gstride = tr * 16, .b_gstride = 16 * gout, .o_gstride = gout });
        const got = try a.alloc(u16, base.len);
        try g.get(u16, dout, got);
        const ht = try a.alloc(f32, gg * tr * 16);
        ops.refLoraA(.{ .bf16 = x }, gg * gin, aa, gin, 16, ht, tr, gg, gin, gin * 16);
        const host = try a.dupe(u16, base);
        ops.refLoraB(ht, 16, bb, gout, 2.0, .{ .bf16 = host }, gg * gout, tr, gg, tr * 16, 16 * gout, gout);
        try rep.check(sameBits(u16, got, host), "wo_a grouped lora (G={d}) == host reference, bitwise", .{gg});
        try rep.check(ops.maxUlps(got, try f.bf16s("out")) <= 1, "wo_a grouped lora vs oracle grouped_wo_a_lora_delta: {d} ulp", .{ops.maxUlps(got, try f.bf16s("out"))});
    }
    {
        var f = try ops.Fixture.open(a, io, dir, "entry");
        defer f.close(io);
        const tr = try f.dim("anchor", 0);
        const hc = try f.dim("anchor", 1);
        const d = try f.dim("anchor", 2);
        const rs = tr * hc;
        const anchor = try f.bf16s("anchor");
        const sv = try f.bf16s("s");
        const ea = try f.f32s("a");
        const eb = try f.f32s("b");
        const gs = try f.f32s("gs");
        const gm = try f.f32s("gm");
        const dmid = try g.alloc(rs * 128 * 4);
        const dstat = try g.alloc(rs * 4 * 4);
        const dout = try g.alloc(rs * d * 2);
        const dan = try g.put(u16, anchor);
        const dsv = try g.put(u16, sv);
        try k.entry(s, dan, dsv, .{ .gs = try g.put(f32, gs), .gm = try g.put(f32, gm), .a = try g.put(f32, ea), .b = try g.put(f32, eb) }, dmid, dstat, dout, tr, hc, d);
        const mid = try a.alloc(f32, rs * 128);
        const stat = try a.alloc(f32, rs * 4);
        const got = try a.alloc(u16, rs * d);
        try g.get(f32, dmid, mid);
        try g.get(f32, dstat, stat);
        try g.get(u16, dout, got);
        const hmid = try a.alloc(f32, rs * 128);
        const hstat = try a.alloc(f32, rs * 4);
        try ops.refEntryMid(a, anchor, sv, ea, hmid, hstat, rs, d);
        const host = try a.alloc(u16, rs * d);
        ops.refEntryOut(anchor, sv, hstat, hmid, eb, gs, gm, host, tr, hc, d);
        try rep.check(sameBits(f32, stat, hstat) and sameBits(f32, mid, hmid), "entry_mid (stat, mid) == host reference, bitwise", .{});
        try rep.check(ops.normRel(mid, try f.f32s("mid")) <= 1e-5 and ops.normRel(stat, try f.f32s("stat")) <= 1e-5, "entry_mid vs oracle: mid rel {e}, stat rel {e}", .{ ops.normRel(mid, try f.f32s("mid")), ops.normRel(stat, try f.f32s("stat")) });
        try rep.check(ops.maxUlps(got, host) <= 1, "entry_out vs host reference: {d} ulp (tanhf)", .{ops.maxUlps(got, host)});
        try rep.check(ops.maxUlps(got, try f.bf16s("out")) <= 1, "entry vs oracle entry_apply: {d} ulp", .{ops.maxUlps(got, try f.bf16s("out"))});
    }
    {
        var f = try ops.Fixture.open(a, io, dir, "swiglu");
        defer f.close(io);
        const gv = try f.bf16s("g");
        const uv = try f.bf16s("u");
        const dhh = try g.alloc(gv.len * 2);
        try k.swiglu(s, try g.put(u16, gv), try g.put(u16, uv), dhh, gv.len, ops.swiglu_limit);
        const got = try a.alloc(u16, gv.len);
        try g.get(u16, dhh, got);
        const host = try a.alloc(u16, gv.len);
        ops.refSwiglu(gv, uv, host, ops.swiglu_limit);
        try rep.check(ops.maxUlps(got, host) <= 1, "swiglu vs host reference: {d} ulp (expf)", .{ops.maxUlps(got, host)});
        try rep.check(ops.maxUlps(got, try f.bf16s("hh")) <= 1, "swiglu vs oracle: {d} ulp", .{ops.maxUlps(got, try f.bf16s("hh"))});
    }
}

const sizes = [_]usize{ 1, 6, 16, 48 };

/// The served widths: row invariance and determinism.
fn served(a: std.mem.Allocator, g: *Gpu, k: *const ops.Kernels, big: usize, rep: *Report) !void {
    const s = g.s;
    var prng = std.Random.DefaultPrng.init(0x100b);
    const rnd = prng.random();
    const D = 5120;
    // lora at the in_a site: x [big, 5120] bf16, A [5120, 32] packed, then the wq_a half into a [big, 1280] bf16 base
    {
        const x = try randBf16(a, rnd, big * D, 1.0);
        const pk = try randF32(a, rnd, D * 32, 0.02);
        const b = try randF32(a, rnd, 16 * 1280, 0.02);
        const base = try randBf16(a, rnd, big * 1280, 1.0);
        const dx = try g.put(u16, x);
        const da = try g.put(f32, pk);
        const db = try g.put(f32, b);
        const dt = try g.alloc(big * 32 * 4);
        const dout = try g.alloc(big * 1280 * 2);
        const full_t = try a.alloc(f32, big * 32);
        const full_o = try a.alloc(u16, big * 1280);
        var runs: [2][]u16 = undefined;
        for (&runs) |*run| {
            try g.set(u16, dout, base);
            try k.loraA(s, .{ .x = dx, .ldx = D, .x_kind = .bf16, .a = da, .k = D, .c = 32, .t = dt, .rows = big });
            try k.loraB(s, .{ .t = dt, .t_ld = 32, .b = db, .n = 1280, .scale = 2.0, .out = dout, .ldo = 1280, .out_kind = .bf16, .rows = big });
            run.* = try a.alloc(u16, big * 1280);
            try g.get(u16, dout, run.*);
        }
        try g.get(f32, dt, full_t);
        @memcpy(full_o, runs[0]);
        try rep.check(sameBits(u16, runs[0], runs[1]), "lora (K 5120, C 32, N 1280) at R={d}: two runs bitwise equal", .{big});
        const ht = try a.alloc(f32, 3 * 32);
        ops.refLoraA(.{ .bf16 = x[0 .. 3 * D] }, D, pk, D, 32, ht, 3, 1, 0, 0);
        try rep.check(sameBits(f32, ht, full_t[0 .. 3 * 32]), "lora_a K 5120 rows 0..3 == host reference, bitwise", .{});
        for (sizes) |r| {
            const off = big - r; // the batch's rows start at another place in a 4-row tile
            try g.set(u16, dout, base);
            try k.loraA(s, .{ .x = dx + off * D * 2, .ldx = D, .x_kind = .bf16, .a = da, .k = D, .c = 32, .t = dt, .rows = r });
            try k.loraB(s, .{ .t = dt, .t_ld = 32, .b = db, .n = 1280, .scale = 2.0, .out = dout + off * 1280 * 2, .ldo = 1280, .out_kind = .bf16, .rows = r });
            const t = try a.alloc(f32, r * 32);
            try g.get(f32, dt, t);
            const o = try a.alloc(u16, r * 1280);
            try g.get(u16, dout + off * 1280 * 2, o);
            try rep.check(sameBits(f32, t, full_t[off * 32 ..][0 .. r * 32]) and sameBits(u16, o, full_o[off * 1280 ..][0 .. r * 1280]), "lora rows invariant: R={d} (from row {d}) == R={d}, bitwise", .{ r, off, big });
        }
    }
    // grouped wo_a at the served widths: x [big, 4 * 4096], 4 groups of A [4096, 16], B [16, 1024]
    {
        const gin = 4096;
        const x = try randBf16(a, rnd, big * 4 * gin, 1.0);
        const aa = try randF32(a, rnd, 4 * gin * 16, 0.02);
        const bb = try randF32(a, rnd, 4 * 16 * 1024, 0.02);
        const dx = try g.put(u16, x);
        const da = try g.put(f32, aa);
        const db = try g.put(f32, bb);
        const dt = try g.alloc(4 * big * 16 * 4);
        const dout = try g.alloc(big * 4 * 1024 * 2);
        const zero = try a.alloc(u16, big * 4 * 1024);
        @memset(zero, 0);
        var runs: [2][]u16 = undefined;
        for (&runs) |*run| {
            try g.set(u16, dout, zero);
            try k.loraA(s, .{ .x = dx, .ldx = 4 * gin, .x_kind = .bf16, .a = da, .k = gin, .t = dt, .rows = big, .groups = 4, .x_gstride = gin, .a_gstride = gin * 16 });
            try k.loraB(s, .{ .t = dt, .b = db, .n = 1024, .scale = 2.0, .out = dout, .ldo = 4 * 1024, .out_kind = .bf16, .rows = big, .groups = 4, .t_gstride = big * 16, .b_gstride = 16 * 1024, .o_gstride = 1024 });
            run.* = try a.alloc(u16, big * 4 * 1024);
            try g.get(u16, dout, run.*);
        }
        try rep.check(sameBits(u16, runs[0], runs[1]), "wo_a grouped lora at R={d}: two runs bitwise equal", .{big});
        var ok = true;
        for (sizes) |r| {
            const off = big - r;
            try g.set(u16, dout, zero);
            try k.loraA(s, .{ .x = dx + off * 4 * gin * 2, .ldx = 4 * gin, .x_kind = .bf16, .a = da, .k = gin, .t = dt, .rows = r, .groups = 4, .x_gstride = gin, .a_gstride = gin * 16 });
            try k.loraB(s, .{ .t = dt, .b = db, .n = 1024, .scale = 2.0, .out = dout, .ldo = 4 * 1024, .out_kind = .bf16, .rows = r, .groups = 4, .t_gstride = r * 16, .b_gstride = 16 * 1024, .o_gstride = 1024 });
            const o = try a.alloc(u16, r * 4 * 1024);
            try g.get(u16, dout, o);
            ok = ok and sameBits(u16, o, runs[0][off * 4 * 1024 ..][0 .. r * 4 * 1024]);
        }
        try rep.check(ok, "wo_a grouped lora rows invariant: R=1,6,16,48 == R={d}, bitwise", .{big});
    }
    // the f32 site at the w2 width: x = hh [big, 1152] bf16, A [1152, 16], B [16, 5120] into an f32 partial
    {
        const kk = 1152;
        const x = try randBf16(a, rnd, big * kk, 1.0);
        const aa = try randF32(a, rnd, kk * 16, 0.03);
        const bb = try randF32(a, rnd, 16 * D, 0.03);
        const base = try randF32(a, rnd, big * D, 1.0);
        const dx = try g.put(u16, x);
        const da = try g.put(f32, aa);
        const db = try g.put(f32, bb);
        const dt = try g.alloc(big * 16 * 4);
        const dout = try g.alloc(big * D * 4);
        var runs: [2][]f32 = undefined;
        for (&runs) |*run| {
            try g.set(f32, dout, base);
            try k.loraA(s, .{ .x = dx, .ldx = kk, .x_kind = .bf16, .a = da, .k = kk, .t = dt, .rows = big });
            try k.loraB(s, .{ .t = dt, .b = db, .n = D, .scale = 2.0, .out = dout, .ldo = D, .out_kind = .f32, .rows = big });
            run.* = try a.alloc(f32, big * D);
            try g.get(f32, dout, run.*);
        }
        try rep.check(sameBits(f32, runs[0], runs[1]), "w2 lora (f32 site) at R={d}: two runs bitwise equal", .{big});
        const host = try a.dupe(f32, base[0 .. 2 * D]);
        const ht = try a.alloc(f32, 2 * 16);
        ops.refLoraA(.{ .bf16 = x[0 .. 2 * kk] }, kk, aa, kk, 16, ht, 2, 1, 0, 0);
        ops.refLoraB(ht, 16, bb, D, 2.0, .{ .f32 = host }, D, 2, 1, 0, 0, 0);
        try rep.check(sameBits(f32, host, runs[0][0 .. 2 * D]), "w2 lora rows 0..2 == host reference, bitwise", .{});
        var ok = true;
        for (sizes) |r| {
            const off = big - r;
            try g.set(f32, dout, base);
            try k.loraA(s, .{ .x = dx + off * kk * 2, .ldx = kk, .x_kind = .bf16, .a = da, .k = kk, .t = dt, .rows = r });
            try k.loraB(s, .{ .t = dt, .b = db, .n = D, .scale = 2.0, .out = dout + off * D * 4, .ldo = D, .out_kind = .f32, .rows = r });
            const o = try a.alloc(f32, r * D);
            try g.get(f32, dout + off * D * 4, o);
            ok = ok and sameBits(f32, o, runs[0][off * D ..][0 .. r * D]);
        }
        try rep.check(ok, "w2 lora rows invariant: R=1,6,16,48 == R={d}, bitwise", .{big});
    }
    // the entry at D 5120, hc 4: anchor, s [big, 4, 5120] bf16
    {
        const hc = 4;
        const rs = big * hc;
        const anchor = try randBf16(a, rnd, rs * D, 1.5);
        const sv = try randBf16(a, rnd, rs * D, 0.7);
        const ea = try randF32(a, rnd, 2 * D * 128, 0.01);
        const eb = try randF32(a, rnd, 128 * D, 0.08);
        const gs = try randF32(a, rnd, hc * D, 0.8);
        const gm = try randF32(a, rnd, hc * D, 0.5);
        const dan = try g.put(u16, anchor);
        const dsv = try g.put(u16, sv);
        const e: ops.EntryW = .{ .gs = try g.put(f32, gs), .gm = try g.put(f32, gm), .a = try g.put(f32, ea), .b = try g.put(f32, eb) };
        const dmid = try g.alloc(rs * 128 * 4);
        const dstat = try g.alloc(rs * 4 * 4);
        const dout = try g.alloc(rs * D * 2);
        var runs: [2][]u16 = undefined;
        for (&runs) |*run| {
            try k.entry(s, dan, dsv, e, dmid, dstat, dout, big, hc, D);
            run.* = try a.alloc(u16, rs * D);
            try g.get(u16, dout, run.*);
        }
        try rep.check(sameBits(u16, runs[0], runs[1]), "entry (D 5120) at R={d}: two runs bitwise equal", .{big});
        const mid = try a.alloc(f32, 2 * hc * 128);
        try g.get(f32, dmid, mid);
        const hmid = try a.alloc(f32, 2 * hc * 128);
        const hstat = try a.alloc(f32, 2 * hc * 4);
        try ops.refEntryMid(a, anchor[0 .. 2 * hc * D], sv[0 .. 2 * hc * D], ea, hmid, hstat, 2 * hc, D);
        try rep.check(sameBits(f32, mid, hmid), "entry_mid D 5120 rows 0..2 == host reference, bitwise", .{});
        const host = try a.alloc(u16, 2 * hc * D);
        ops.refEntryOut(anchor[0 .. 2 * hc * D], sv[0 .. 2 * hc * D], hstat, hmid, eb, gs, gm, host, 2, hc, D);
        try rep.check(ops.maxUlps(runs[0][0 .. 2 * hc * D], host) <= 1, "entry_out D 5120 rows 0..2 vs host reference: {d} ulp", .{ops.maxUlps(runs[0][0 .. 2 * hc * D], host)});
        var ok = true;
        for (sizes) |r| {
            const off = big - r;
            const o = off * hc * D * 2;
            try k.entry(s, dan + o, dsv + o, e, dmid, dstat, dout, r, hc, D);
            const got = try a.alloc(u16, r * hc * D);
            try g.get(u16, dout, got);
            ok = ok and sameBits(u16, got, runs[0][off * hc * D ..][0 .. r * hc * D]);
        }
        try rep.check(ok, "entry rows invariant: R=1,6,16,48 == R={d}, bitwise", .{big});
    }
    // swiglu over [big, 1152]
    {
        const n = big * 1152;
        const gv = try randBf16(a, rnd, n, 6.0);
        const uv = try randBf16(a, rnd, n, 6.0);
        const dhh = try g.alloc(n * 2);
        try k.swiglu(s, try g.put(u16, gv), try g.put(u16, uv), dhh, n, ops.swiglu_limit);
        const got = try a.alloc(u16, n);
        try g.get(u16, dhh, got);
        const host = try a.alloc(u16, n);
        ops.refSwiglu(gv, uv, host, ops.swiglu_limit);
        try rep.check(ops.maxUlps(got, host) <= 1, "swiglu [R={d}, 1152] vs host reference: {d} ulp", .{ big, ops.maxUlps(got, host) });
    }
}
