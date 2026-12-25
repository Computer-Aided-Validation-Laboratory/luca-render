// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher)
// --------------------------------------------------------------------------------------

//! Scattered single-hit shader evaluator for ray tracers and point queries.
//! Evaluates any prepared Luca shader (`ShaderMonoPrepared`, `ShaderPipePrepared`, or
//! `ShaderExecutionPrepared`) directly from contiguous element-ordered arrays with zero
//! heap allocation.

const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const cfg = buildconfig.config;
const F = buildconfig.F;
const max_channels = cfg.max_image_channels;
const shadertypes = @import("shadertypes.zig");
const shaderfunc = @import("shaderfunc.zig");
const shaderpipe = @import("shaderpipe.zig");
const texturetypes = @import("texturetypes.zig");
const textureops = @import("textureops.zig");
const speckleops = @import("speckleops.zig");

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub fn HitEvalPoint(comptime N: usize) type {
    return struct {
        elem_idx: usize,
        weights: [N]F,
        xi: F,
        eta: F,
        world_pos: [3]F = .{ 0.0, 0.0, 0.0 },
        normal: [3]F = .{ 0.0, 0.0, 1.0 },
    };
}

// --------------------------------------------------------------------------------------
// Public Entry-Point Funcs
// --------------------------------------------------------------------------------------

pub fn evalHit(
    comptime N: usize,
    exec: *const shadertypes.ShaderExecutionPrepared,
    hit: HitEvalPoint(N),
    out_channels: []F,
) void {
    switch (exec.*) {
        .direct => |*mono| {
            std.debug.assert(out_channels.len >= 1);
            out_channels[0] = evalMonoHit(N, mono, hit);
        },
        .pipe => |*pipe| {
            evalPipeHit(N, pipe, hit, out_channels);
        },
    }
}

pub fn evalMonoHit(
    comptime N: usize,
    shader: *const shadertypes.ShaderMonoPrepared,
    hit: HitEvalPoint(N),
) F {
    return switch (shader.*) {
        .nodal => |*nodal| evalNodalComp(N, nodal, hit, 0),
        .elem => |*elem| evalElemComp(elem, hit.elem_idx, 0),
        .tex_u8 => |*tex| evalTex(N, u8, 1, tex, hit)[0],
        .tex_u16 => |*tex| evalTex(N, u16, 1, tex, hit)[0],
        .tex_f => |*tex| evalTex(N, F, 1, tex, hit)[0],
        .func => |*func_s| evalFuncMono(N, func_s, hit),
        .speckle => |*speck| evalSpeckle(N, speck, hit),
    };
}

pub fn evalPipeHit(
    comptime N: usize,
    pipe: *const shadertypes.ShaderPipePrepared,
    hit: HitEvalPoint(N),
    out_channels: []F,
) void {
    std.debug.assert(out_channels.len >= pipe.channels);

    var registers_out: shaderpipe.RegistersOutputScalar = .{};
    var source_values: [max_channels]F = @splat(0.0);

    for (pipe.stages) |*stage| {
        switch (stage.*) {
            .shader => |*src| {
                const count: usize = @intCast(src.channels);
                evalPipeSource(N, &src.shader, hit, count, source_values[0..count]);
                for (0..count) |cc| {
                    var dest = src.register_dest;
                    dest.index += @intCast(cc);
                    registers_out.set(dest, source_values[cc]);
                }
            },
            .grey_to_emissivity => |stage_cfg| {
                const src_val = registers_out.get(stage_cfg.register_source);
                const grey = std.math.clamp(
                    (src_val - stage_cfg.greylevel_at_black) / stage_cfg.greylevel_range,
                    0.0,
                    1.0,
                );
                registers_out.set(
                    stage_cfg.register_dest,
                    stage_cfg.emissivity_at_black + grey * stage_cfg.emissivity_range,
                );
            },
            .clamp => |stage_cfg| {
                const clamped = std.math.clamp(
                    registers_out.get(stage_cfg.register_source),
                    stage_cfg.lower,
                    stage_cfg.upper,
                );
                registers_out.set(stage_cfg.register_dest, clamped);
            },
            .affine_map => |stage_cfg| stage_cfg.apply(&registers_out),
            .lut_map => |stage_cfg| stage_cfg.apply(&registers_out, true),
            .blend => |stage_cfg| stage_cfg.apply(&registers_out),
            .normalise => |stage_cfg| stage_cfg.apply(&registers_out),
        }
    }

    var resolved: [max_channels]F = undefined;
    pipe.resolver.evaluate(&registers_out, pipe.constants, pipe.channels, &resolved);
    for (0..pipe.channels) |cc| {
        out_channels[cc] = resolved[cc];
    }
}

// --------------------------------------------------------------------------------------
// Internal Evaluation Helpers
// --------------------------------------------------------------------------------------

inline fn interpElemNodeComp(
    comptime N: usize,
    array: *const lagomath.NDArray(F),
    elem_idx: usize,
    comp_idx: usize,
    weights: [N]F,
) F {
    const base = array.subBase2(elem_idx, comp_idx);
    var sum: F = 0.0;
    inline for (0..N) |nn| {
        sum += weights[nn] * array.slice[base + nn];
    }
    return sum;
}

inline fn interpElemUV(
    comptime N: usize,
    elem_uvs: *const lagomath.NDArray(F),
    elem_idx: usize,
    weights: [N]F,
) [2]F {
    return .{
        interpElemNodeComp(N, elem_uvs, elem_idx, 0, weights),
        interpElemNodeComp(N, elem_uvs, elem_idx, 1, weights),
    };
}

inline fn evalNodalComp(
    comptime N: usize,
    nodal: *const shadertypes.NodalPrepared,
    hit: HitEvalPoint(N),
    comp_idx: usize,
) F {
    const val = interpElemNodeComp(N, &nodal.elem_field, hit.elem_idx, comp_idx, hit.weights);
    return val * nodal.scale_mul + nodal.scale_add;
}

inline fn evalElemComp(
    elem: *const shadertypes.ElemPrepared,
    elem_idx: usize,
    comp_idx: usize,
) F {
    const base = elem.elem_field.planeBase(elem_idx);
    const val = elem.elem_field.slice[base + comp_idx];
    return val * elem.scale_mul + elem.scale_add;
}

inline fn sampleTexOne(
    comptime C: usize,
    comptime samp_cfg: texturetypes.TexSampConfig,
    tex: anytype,
    uv_u: F,
    uv_v: F,
) [C]F {
    if (comptime cfg.simd == .on) {
        return textureops.sampOneLane(C, samp_cfg, tex, uv_u, uv_v);
    }
    return textureops.sampScal(C, samp_cfg, tex, uv_u, uv_v);
}

fn evalTex(
    comptime N: usize,
    comptime T: type,
    comptime C: usize,
    shader: *const shadertypes.TexPrepared(T, C),
    hit: HitEvalPoint(N),
) [C]F {
    @setEvalBranchQuota(20000);
    const uv = interpElemUV(N, &shader.elem_uvs, hit.elem_idx, hit.weights);
    const samp_cfg = shader.samp_cfg.sanitise();

    const raw: [C]F = switch (samp_cfg.sample) {
        .nearest => sampleTexOne(
            C,
            .{ .sample = .nearest, .mode = .direct },
            shader.tex,
            uv[0],
            uv[1],
        ),
        .linear => sampleTexOne(
            C,
            .{ .sample = .linear, .mode = .direct },
            shader.tex,
            uv[0],
            uv[1],
        ),
        inline else => |sample_kind| switch (samp_cfg.mode) {
            inline else => |mode_kind| sampleTexOne(
                C,
                .{ .sample = sample_kind, .mode = mode_kind },
                shader.tex,
                uv[0],
                uv[1],
            ),
        },
    };

    var out: [C]F = undefined;
    inline for (0..C) |cc| {
        out[cc] = raw[cc] * shader.scale_mul + shader.scale_add;
    }
    return out;
}

fn evalTexMulti(
    comptime N: usize,
    comptime T: type,
    shader: *const shadertypes.TexMultiPrepared(T),
    hit: HitEvalPoint(N),
    out_vals: []F,
) void {
    const ch_count = shader.tex.array.dims[0];
    std.debug.assert(out_vals.len >= ch_count);
    inline for (1..max_channels + 1) |C| {
        if (ch_count == C) {
            const concrete = shadertypes.concreteTexture(T, C, shader);
            const vals = evalTex(N, T, C, &concrete, hit);
            inline for (0..C) |cc| {
                out_vals[cc] = vals[cc];
            }
            return;
        }
    }
    unreachable;
}

inline fn buildFuncCoord(
    comptime N: usize,
    shader: *const shadertypes.FuncPrepared,
    hit: HitEvalPoint(N),
) shaderfunc.FuncCoord {
    var coord = shaderfunc.FuncCoord{
        .coord_0 = 0.0,
        .coord_1 = 0.0,
        .normal_x = if (shader.needs_normal) hit.normal[0] else 0.0,
        .normal_y = if (shader.needs_normal) hit.normal[1] else 0.0,
        .normal_z = if (shader.needs_normal) hit.normal[2] else 1.0,
    };

    switch (shader.coord_mode) {
        .uv => {
            const uvs = &shader.elem_uvs.?;
            const uv = interpElemUV(N, uvs, hit.elem_idx, hit.weights);
            coord.coord_0 = uv[0];
            coord.coord_1 = uv[1];
        },
        .para => {
            coord.coord_0 = hit.xi;
            coord.coord_1 = hit.eta;
        },
        .world_reference => {
            if (shader.hit_geometry.coords_ref) |coords_ref| {
                coord.coord_0 = interpElemNodeComp(
                    N,
                    &coords_ref,
                    hit.elem_idx,
                    0,
                    hit.weights,
                );
                coord.coord_1 = interpElemNodeComp(
                    N,
                    &coords_ref,
                    hit.elem_idx,
                    1,
                    hit.weights,
                );
            } else {
                coord.coord_0 = hit.world_pos[0];
                coord.coord_1 = hit.world_pos[1];
            }
        },
        .world_deformed => {
            if (shader.hit_geometry.coords_def) |coords_def| {
                coord.coord_0 = interpElemNodeComp(
                    N,
                    &coords_def,
                    hit.elem_idx,
                    0,
                    hit.weights,
                );
                coord.coord_1 = interpElemNodeComp(
                    N,
                    &coords_def,
                    hit.elem_idx,
                    1,
                    hit.weights,
                );
            } else {
                coord.coord_0 = hit.world_pos[0];
                coord.coord_1 = hit.world_pos[1];
            }
        },
    }

    return coord;
}

fn evalFuncMono(
    comptime N: usize,
    shader: *const shadertypes.FuncPrepared,
    hit: HitEvalPoint(N),
) F {
    const coord = buildFuncCoord(N, shader, hit);
    const val = shaderfunc.evalFuncShaderBuiltinGreyNorm(
        shader.builtin,
        coord,
        shader.params,
    );
    return val * shader.scale_mul + shader.scale_add;
}

fn evalFuncRGB(
    comptime N: usize,
    shader: *const shadertypes.FuncPrepared,
    hit: HitEvalPoint(N),
) [3]F {
    const coord = buildFuncCoord(N, shader, hit);
    const vals = shaderfunc.evalFuncShaderBuiltinRGBNorm(
        shader.builtin,
        coord,
        shader.params,
    );
    return .{
        vals[0] * shader.scale_mul + shader.scale_add,
        vals[1] * shader.scale_mul + shader.scale_add,
        vals[2] * shader.scale_mul + shader.scale_add,
    };
}

fn evalFuncMulti(
    comptime N: usize,
    shader: *const shadertypes.FuncPrepared,
    hit: HitEvalPoint(N),
    out_vals: []F,
) void {
    const coord = buildFuncCoord(N, shader, hit);
    for (shader.channels, 0..) |channel, cc| {
        const val = shaderfunc.evalFuncShaderBuiltinGreyNorm(
            channel.builtin,
            coord,
            channel.params,
        );
        out_vals[cc] = val * channel.scale_mul + channel.scale_add;
    }
}

fn sampleSpeckleScal(uv_u: F, uv_v: F, resources: *const speckleops.Resources) F {
    @setEvalBranchQuota(20000);
    return switch (resources.kernel_index.?) {
        inline 0...speckleops.kernel_configs.len - 1 => |index| speckleops.Kernel(
            index,
        ).sampleScal(uv_u, uv_v, resources),
        else => unreachable,
    };
}

fn evalSpeckle(
    comptime N: usize,
    shader: *const shadertypes.SpecklePrepared,
    hit: HitEvalPoint(N),
) F {
    const uv = interpElemUV(N, &shader.elem_uvs, hit.elem_idx, hit.weights);
    const val = sampleSpeckleScal(uv[0], uv[1], shader.resources) * shader.output_gain +
        shader.output_offset;
    return val * shader.scale_mul + shader.scale_add;
}

fn evalPipeSource(
    comptime N: usize,
    source: *const shadertypes.PipeSourcePrepared,
    hit: HitEvalPoint(N),
    count: usize,
    out_vals: []F,
) void {
    switch (source.*) {
        .nodal => |*nodal| {
            for (0..count) |cc| {
                out_vals[cc] = evalNodalComp(N, nodal, hit, cc);
            }
        },
        .elem => |*elem| {
            for (0..count) |cc| {
                out_vals[cc] = evalElemComp(elem, hit.elem_idx, cc);
            }
        },
        .tex_u8 => |*tex| {
            out_vals[0] = evalTex(N, u8, 1, tex, hit)[0];
        },
        .tex_u16 => |*tex| {
            out_vals[0] = evalTex(N, u16, 1, tex, hit)[0];
        },
        .tex_f => |*tex| {
            out_vals[0] = evalTex(N, F, 1, tex, hit)[0];
        },
        .tex_rgb_u8 => |*tex| {
            const rgb = evalTex(N, u8, 3, tex, hit);
            inline for (0..3) |cc| out_vals[cc] = rgb[cc];
        },
        .tex_rgb_u16 => |*tex| {
            const rgb = evalTex(N, u16, 3, tex, hit);
            inline for (0..3) |cc| out_vals[cc] = rgb[cc];
        },
        .tex_rgb_f => |*tex| {
            const rgb = evalTex(N, F, 3, tex, hit);
            inline for (0..3) |cc| out_vals[cc] = rgb[cc];
        },
        .tex_multi_f => |*tex| {
            evalTexMulti(N, F, tex, hit, out_vals);
        },
        .func => |*func_s| {
            out_vals[0] = evalFuncMono(N, func_s, hit);
        },
        .func_rgb => |*func_s| {
            const rgb = evalFuncRGB(N, func_s, hit);
            inline for (0..3) |cc| out_vals[cc] = rgb[cc];
        },
        .func_multi => |*func_s| {
            evalFuncMulti(N, func_s, hit, out_vals);
        },
        .speckle => |*speck| {
            out_vals[0] = evalSpeckle(N, speck, hit);
        },
    }
}

// --------------------------------------------------------------------------------------
// Tests
// --------------------------------------------------------------------------------------

test "evalHit evaluates elem, nodal, func, and pipe shaders" {
    const allocator = std.testing.allocator;
    const tol_val: F = if (F == f32) 1e-5 else 1e-12;

    // 1. ElemPrepared direct shader: 2 elements, 1 component
    var elem_arr = try lagomath.NDArray(F).initFlat(allocator, &.{ 2, 1 });
    defer {
        allocator.free(elem_arr.slice);
        elem_arr.deinit(allocator);
    }
    elem_arr.set(&.{ 0, 0 }, 0.25);
    elem_arr.set(&.{ 1, 0 }, 0.75);

    const elem_exec = shadertypes.ShaderExecutionPrepared{
        .direct = .{
            .elem = .{
                .elem_field = elem_arr,
                .scale_mul = 2.0,
                .scale_add = 0.1,
            },
        },
    };
    var out_mono = [1]F{0.0};
    evalHit(3, &elem_exec, .{
        .elem_idx = 1,
        .weights = .{ 0.2, 0.3, 0.5 },
        .xi = 0.3,
        .eta = 0.5,
    }, &out_mono);
    try std.testing.expectApproxEqAbs(@as(F, 1.6), out_mono[0], tol_val);

    // 2. NodalPrepared direct shader: 1 element, 1 component, 3 nodes
    var nodal_arr = try lagomath.NDArray(F).initFlat(allocator, &.{ 1, 1, 3 });
    defer {
        allocator.free(nodal_arr.slice);
        nodal_arr.deinit(allocator);
    }
    nodal_arr.set(&.{ 0, 0, 0 }, 1.0);
    nodal_arr.set(&.{ 0, 0, 1 }, 2.0);
    nodal_arr.set(&.{ 0, 0, 2 }, 3.0);

    const nodal_exec = shadertypes.ShaderExecutionPrepared{
        .direct = .{
            .nodal = .{ .elem_field = nodal_arr },
        },
    };
    evalHit(3, &nodal_exec, .{
        .elem_idx = 0,
        .weights = .{ 0.2, 0.3, 0.5 },
        .xi = 0.3,
        .eta = 0.5,
    }, &out_mono);
    try std.testing.expectApproxEqAbs(@as(F, 2.3), out_mono[0], tol_val);

    // 3. RGB ShaderPipePrepared using ElemPrepared + AffineMapStage
    var rgb_arr = try lagomath.NDArray(F).initFlat(allocator, &.{ 1, 3 });
    defer {
        allocator.free(rgb_arr.slice);
        rgb_arr.deinit(allocator);
    }
    rgb_arr.set(&.{ 0, 0 }, 0.2);
    rgb_arr.set(&.{ 0, 1 }, 0.4);
    rgb_arr.set(&.{ 0, 2 }, 0.6);

    const stages = [_]shadertypes.ShaderPipeStagePrepared{
        .{
            .shader = .{
                .shader = .{ .elem = .{ .elem_field = rgb_arr } },
                .register_dest = .{ .kind = .channel, .index = 0 },
                .channels = 3,
            },
        },
        .{
            .affine_map = .{
                .register_source = .{ .kind = .channel, .index = 1 },
                .register_dest = .{ .kind = .channel, .index = 1 },
                .gain = 2.0,
                .offset = 0.05,
            },
        },
    };
    const pipe = shadertypes.ShaderPipePrepared{
        .stages = &stages,
        .resolver = .{ .identity = shaderpipe.identity_channels_3 },
        .constants = &.{},
        .channels = 3,
    };
    var out_rgb = [3]F{ 0.0, 0.0, 0.0 };
    evalPipeHit(3, &pipe, .{
        .elem_idx = 0,
        .weights = .{ 1.0, 0.0, 0.0 },
        .xi = 0.0,
        .eta = 0.0,
    }, &out_rgb);
    try std.testing.expectApproxEqAbs(@as(F, 0.2), out_rgb[0], tol_val);
    try std.testing.expectApproxEqAbs(@as(F, 0.85), out_rgb[1], tol_val);
    try std.testing.expectApproxEqAbs(@as(F, 0.6), out_rgb[2], tol_val);
}

test "evalMonoHit evaluates tex_u8 with sampOneLane / sampScal" {
    const allocator = std.testing.allocator;
    const tol_val: F = if (F == f32) 1e-4 else 1e-12;

    var tex = try texturetypes.TexDataFix(u8, 1).init(allocator, 2, 2);
    defer tex.deinit(allocator);
    tex.setVal(0, 0, 0, 0);
    tex.setVal(0, 0, 1, 100);
    tex.setVal(0, 1, 0, 100);
    tex.setVal(0, 1, 1, 200);

    var uvs = try lagomath.NDArray(F).initFlat(allocator, &.{ 1, 2, 3 });
    defer {
        allocator.free(uvs.slice);
        uvs.deinit(allocator);
    }
    uvs.set(&.{ 0, 0, 0 }, 0.0);
    uvs.set(&.{ 0, 0, 1 }, 1.0);
    uvs.set(&.{ 0, 0, 2 }, 0.0);
    uvs.set(&.{ 0, 1, 0 }, 0.0);
    uvs.set(&.{ 0, 1, 1 }, 0.0);
    uvs.set(&.{ 0, 1, 2 }, 1.0);

    const shader = shadertypes.ShaderMonoPrepared{
        .tex_u8 = .{
            .elem_uvs = uvs,
            .tex = tex,
            .samp_cfg = .{ .sample = .linear, .mode = .direct },
            .scale_mul = 1.0 / 255.0,
            .scale_add = 0.0,
        },
    };
    const val = evalMonoHit(3, &shader, .{
        .elem_idx = 0,
        .weights = .{ 0.0, 0.5, 0.5 },
        .xi = 0.5,
        .eta = 0.5,
    });
    // At (u=0.5, v=0.5), bilinear average of (0, 100, 100, 200) = 100 -> 100 / 255.
    try std.testing.expectApproxEqAbs(@as(F, 100.0 / 255.0), val, tol_val);
}

test "evalMonoHit constant texture invariant across all samplers" {
    const allocator = std.testing.allocator;
    const tol_val: F = if (F == f32) 1e-4 else 1e-11;

    var tex = try texturetypes.TexDataFix(F, 1).init(allocator, 8, 8);
    defer tex.deinit(allocator);
    @memset(tex.array.slice, 0.42);

    var uvs = try lagomath.NDArray(F).initFlat(allocator, &.{ 1, 2, 3 });
    defer {
        allocator.free(uvs.slice);
        uvs.deinit(allocator);
    }
    uvs.set(&.{ 0, 0, 0 }, 0.0);
    uvs.set(&.{ 0, 0, 1 }, 1.0);
    uvs.set(&.{ 0, 0, 2 }, 0.0);
    uvs.set(&.{ 0, 1, 0 }, 0.0);
    uvs.set(&.{ 0, 1, 1 }, 0.0);
    uvs.set(&.{ 0, 1, 2 }, 1.0);

    const hit = HitEvalPoint(3){
        .elem_idx = 0,
        .weights = .{ 0.2, 0.37, 0.43 },
        .xi = 0.37,
        .eta = 0.43,
    };

    const all_samplers = [_]texturetypes.TexSamp{
        .nearest,
        .linear,
        .cubic_catmull_rom,
        .cubic_mitchell_netravali,
        .lanczos3,
        .cubic_bspline,
        .quintic_bspline,
        .lanczos2,
    };
    for (all_samplers) |samp_kind| {
        const shader = shadertypes.ShaderMonoPrepared{
            .tex_f = .{
                .elem_uvs = uvs,
                .tex = tex,
                .samp_cfg = .{ .sample = samp_kind, .mode = .direct },
            },
        };
        const out = evalMonoHit(3, &shader, hit);
        try std.testing.expectApproxEqAbs(@as(F, 0.42), out, tol_val);
    }
}
