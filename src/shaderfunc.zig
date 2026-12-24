// --------------------------------------------------------------------------------------
// Riley: A High Performance Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher)
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");

const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const S = buildconfig.SimdWidth;
const VecSF = buildconfig.VecSF;
const VecSI = buildconfig.VecSI;
const VecSB = buildconfig.VecSB;

const shaderops = @import("shaderops.zig");

// --------------------------------------------------------------------------------------
// Coordinate Modes & Builtins
// --------------------------------------------------------------------------------------

/// Selects UV, element parametric, reference-world, or deformed-world coordinates for a
/// function shader.
pub const FuncCoordMode = enum {
    uv,
    para,
    world_reference,
    world_deformed,
};

/// Available built-in functions for analytic shader patterns and normal-based shading.
pub const FuncShaderBuiltin = enum {
    constant,
    linear,
    quadratic,
    sinusoidal,
    sinusoidal_approx,
    checker,
    checker_smooth,
    lambertian_normal_z,
    eggbox,
};

pub const FuncCoord = struct {
    coord_0: F,
    coord_1: F,
    normal_x: F,
    normal_y: F,
    normal_z: F,
};

pub const FuncCoordSIMD = struct {
    coord_0: VecSF,
    coord_1: VecSF,
    normal_x: VecSF,
    normal_y: VecSF,
    normal_z: VecSF,
};

// --------------------------------------------------------------------------------------
// Function Shader Parameters
// --------------------------------------------------------------------------------------

/// Constant output values for scalar and RGB function shaders.
pub const ConstantParams = struct {
    value: F = 0.5,
    value_rgb: [3]F = .{ 0.2, 0.5, 0.8 },
};

/// Linear coefficients ordered as constant, first coordinate, and second coordinate; RGB
/// has one set per channel.
pub const LinearParams = struct {
    coeffs: [3]F = .{ 0.5, 0.25, 0.2 },
    coeffs_rgb: [3][3]F = .{
        .{ 0.5, 0.25, 0.0 },
        .{ 0.5, 0.0, 0.25 },
        .{ 0.5, 0.15, -0.15 },
    },
};

/// Coefficients for `1, a, b, a², a*b, b²`, where `a` and `b` are the
/// first and second coordinates. RGB has one set per channel.
pub const QuadraticParams = struct {
    coeffs: [6]F = .{ 0.35, 0.2, 0.15, 0.1, -0.08, 0.06 },
    coeffs_rgb: [3][6]F = .{
        .{ 0.3, 0.0, 0.0, 0.2, 0.0, 0.0 },
        .{ 0.3, 0.0, 0.0, 0.0, 0.0, 0.2 },
        .{ 0.3, 0.0, 0.0, 0.0, 0.12, 0.0 },
    },
};

/// Wave numbers, biases, and amplitudes shared by exact and approximate sinusoidal shaders.
pub const SinusoidalParams = struct {
    wave_num_scalar: [2]F = .{ 6.0, 5.0 },
    wave_num_rgb: [3]F = .{ 6.0, 6.0, 4.0 },
    bias: F = 0.5,
    amplitudes: [2]F = .{ 0.25, 0.2 },
    bias_rgb: [3]F = .{ 0.5, 0.5, 0.5 },
    amplitudes_rgb: [3]F = .{ 0.25, 0.25, 0.2 },
};

/// Alternating scalar levels or RGB colour triplets for a checker pattern.
pub const CheckerParams = struct {
    levels: [2]F = .{ 0.0, 1.0 },
    levels_rgb: [2][3]F = .{
        .{ 0.0, 0.0, 0.0 },
        .{ 1.0, 1.0, 1.0 },
    },
};

/// Frequency control for the smooth checker pattern.
pub const CheckerSmoothParams = struct {
    frequency: F = 8.0,
};

/// Bias and normal-z gain for scalar or per-channel RGB normal shading.
pub const LambertianParams = struct {
    coeffs: [2]F = .{ 0.5, 0.5 },
    coeffs_rgb: [3][2]F = .{
        .{ 0.5, 0.5 },
        .{ 0.375, 0.375 },
        .{ 0.25, 0.25 },
    },
};

/// Mean, contrast, per-axis pitch, and phase of the eggbox pattern.
pub const EggboxParams = struct {
    mean: F = 0.5,
    contrast: F = 0.4,
    pitch: [2]F = .{ 1.0, 1.0 },
    phase: [2]F = .{ 0.0, 0.0 },
};

/// Coordinate scale and offset plus settings for the selected built-in function.
pub const FuncShaderParams = struct {
    /// Per-axis multiplier applied to the input coordinates before adding `coord_offset`.
    coord_scale: [2]F = .{ 1.0, 1.0 },
    coord_offset: [2]F = .{ 0.0, 0.0 },
    /// Set the tag to the selected built-in to override its defaults.
    settings: union(FuncShaderBuiltin) {
        constant: ConstantParams,
        linear: LinearParams,
        quadratic: QuadraticParams,
        sinusoidal: SinusoidalParams,
        sinusoidal_approx: SinusoidalParams,
        checker: CheckerParams,
        checker_smooth: CheckerSmoothParams,
        lambertian_normal_z: LambertianParams,
        eggbox: EggboxParams,
    } = .{ .constant = .{} },
};

pub inline fn normFuncShaderParams(
    builtin: FuncShaderBuiltin,
    params: FuncShaderParams,
) FuncShaderParams {
    var out = params;
    out.settings = switch (builtin) {
        .constant => .{
            .constant = if (params.settings == .constant)
                params.settings.constant
            else
                ConstantParams{},
        },
        .linear => .{
            .linear = if (params.settings == .linear)
                params.settings.linear
            else
                LinearParams{},
        },
        .quadratic => .{
            .quadratic = if (params.settings == .quadratic)
                params.settings.quadratic
            else
                QuadraticParams{},
        },
        .sinusoidal => .{
            .sinusoidal = if (params.settings == .sinusoidal)
                params.settings.sinusoidal
            else
                SinusoidalParams{},
        },
        .sinusoidal_approx => .{
            .sinusoidal_approx = if (params.settings == .sinusoidal_approx)
                params.settings.sinusoidal_approx
            else
                SinusoidalParams{},
        },
        .checker => .{
            .checker = if (params.settings == .checker)
                params.settings.checker
            else
                CheckerParams{},
        },
        .checker_smooth => .{
            .checker_smooth = if (params.settings == .checker_smooth)
                params.settings.checker_smooth
            else
                CheckerSmoothParams{},
        },
        .lambertian_normal_z => .{
            .lambertian_normal_z = if (params.settings == .lambertian_normal_z)
                params.settings.lambertian_normal_z
            else
                LambertianParams{},
        },
        .eggbox => .{
            .eggbox = if (params.settings == .eggbox)
                params.settings.eggbox
            else
                EggboxParams{},
        },
    };
    return out;
}

// --------------------------------------------------------------------------------------
// Coordinate & Output Parameter Adjustments
// --------------------------------------------------------------------------------------

pub inline fn cubicSmoothStep(val: F) F {
    const clamped = @max(0.0, @min(1.0, val));
    return clamped * clamped * (3.0 - 2.0 * clamped);
}

pub inline fn cubicSmoothStepSIMD(v_val: VecSF) VecSF {
    const v_zero: VecSF = @splat(0.0);
    const v_one: VecSF = @splat(1.0);
    const clamped = @max(v_zero, @min(v_one, v_val));
    return clamped * clamped * (@as(VecSF, @splat(3.0)) -
        @as(VecSF, @splat(2.0)) * clamped);
}

pub inline fn applyFuncShaderCoordParams(
    coord: FuncCoord,
    params: FuncShaderParams,
) FuncCoord {
    var out = coord;
    out.coord_0 = params.coord_scale[0] * coord.coord_0 + params.coord_offset[0];
    out.coord_1 = params.coord_scale[1] * coord.coord_1 + params.coord_offset[1];
    return out;
}

pub inline fn applyFuncShaderCoordParamsSIMD(
    coord: FuncCoordSIMD,
    params: FuncShaderParams,
) FuncCoordSIMD {
    var out = coord;
    out.coord_0 = @as(VecSF, @splat(params.coord_scale[0])) * coord.coord_0 +
        @as(VecSF, @splat(params.coord_offset[0]));
    out.coord_1 = @as(VecSF, @splat(params.coord_scale[1])) * coord.coord_1 +
        @as(VecSF, @splat(params.coord_offset[1]));
    return out;
}

pub inline fn sinApproxScalar(val: F) F {
    const vals: [1]F = lagomath.maths_simd.sinApproxSIMD(1, F, .{val});
    return vals[0];
}

pub inline fn cosApproxScalar(val: F) F {
    const vals: [1]F = lagomath.maths_simd.cosApproxSIMD(1, F, .{val});
    return vals[0];
}

// --------------------------------------------------------------------------------------
// Builtin Evaluation (Scalar)
// --------------------------------------------------------------------------------------

pub inline fn evalFuncShaderBuiltinGreyNorm(
    builtin: FuncShaderBuiltin,
    coord: FuncCoord,
    params: FuncShaderParams,
) F {
    const eval_coord = applyFuncShaderCoordParams(coord, params);
    const value = switch (builtin) {
        .constant => blk: {
            const p = params.settings.constant;
            break :blk p.value;
        },
        .linear => blk: {
            const p = params.settings.linear;
            break :blk p.coeffs[0] +
                p.coeffs[1] * eval_coord.coord_0 +
                p.coeffs[2] * eval_coord.coord_1;
        },
        .quadratic => blk: {
            const p = params.settings.quadratic;
            const coord_u = eval_coord.coord_0;
            const coord_v = eval_coord.coord_1;
            const c = p.coeffs;
            const term_u = coord_u * (c[1] + c[3] * coord_u);
            const term_v = coord_v * (c[2] + c[4] * coord_u + c[5] * coord_v);
            break :blk c[0] + term_u + term_v;
        },
        .sinusoidal => blk: {
            const p = params.settings.sinusoidal;
            break :blk p.bias +
                p.amplitudes[0] * @sin(p.wave_num_scalar[0] * eval_coord.coord_0) +
                p.amplitudes[1] * @cos(p.wave_num_scalar[1] * eval_coord.coord_1);
        },
        .sinusoidal_approx => blk: {
            const p = params.settings.sinusoidal_approx;
            break :blk p.bias +
                p.amplitudes[0] *
                    sinApproxScalar(p.wave_num_scalar[0] * eval_coord.coord_0) +
                p.amplitudes[1] *
                    cosApproxScalar(p.wave_num_scalar[1] * eval_coord.coord_1);
        },
        .checker => blk: {
            const p = params.settings.checker;
            const cell_x: i64 = @intFromFloat(@floor(eval_coord.coord_0));
            const cell_y: i64 = @intFromFloat(@floor(eval_coord.coord_1));
            break :blk if (@mod(cell_x + cell_y, 2) == 0)
                p.levels[0]
            else
                p.levels[1];
        },
        .checker_smooth => blk: {
            const p = params.settings.checker_smooth;
            const phase_x = 0.5 + 0.5 * @sin(
                p.frequency * std.math.pi * eval_coord.coord_0,
            );
            const phase_y = 0.5 + 0.5 * @sin(
                p.frequency * std.math.pi * eval_coord.coord_1,
            );
            const prod = phase_x * phase_y;
            break :blk cubicSmoothStep(prod);
        },
        .lambertian_normal_z => blk: {
            const p = params.settings.lambertian_normal_z;
            break :blk p.coeffs[0] + p.coeffs[1] * eval_coord.normal_z;
        },
        .eggbox => blk: {
            const p = params.settings.eggbox;
            const phase_x = 2.0 * std.math.pi *
                (eval_coord.coord_0 + p.phase[0]) / p.pitch[0];
            const phase_y = 2.0 * std.math.pi *
                (eval_coord.coord_1 + p.phase[1]) / p.pitch[1];
            break :blk p.mean +
                0.5 * p.contrast * (1.0 + @cos(phase_x)) * (1.0 + @cos(phase_y)) -
                p.contrast;
        },
    };
    return value;
}

pub inline fn evalFuncShaderBuiltinRGBNorm(
    builtin: FuncShaderBuiltin,
    coord: FuncCoord,
    params: FuncShaderParams,
) [3]F {
    const eval_coord = applyFuncShaderCoordParams(coord, params);
    const vals = switch (builtin) {
        .constant => blk: {
            const p = params.settings.constant;
            break :blk p.value_rgb;
        },
        .linear => blk: {
            const p = params.settings.linear;
            const c = p.coeffs_rgb;
            break :blk .{
                c[0][0] + c[0][1] * eval_coord.coord_0 + c[0][2] * eval_coord.coord_1,
                c[1][0] + c[1][1] * eval_coord.coord_0 + c[1][2] * eval_coord.coord_1,
                c[2][0] + c[2][1] * eval_coord.coord_0 + c[2][2] * eval_coord.coord_1,
            };
        },
        .quadratic => blk: {
            const p = params.settings.quadratic;
            const coord_u = eval_coord.coord_0;
            const coord_v = eval_coord.coord_1;
            const c = p.coeffs_rgb;

            const val_r = c[0][0] + coord_u * (c[0][1] + c[0][3] * coord_u) +
                coord_v * (c[0][2] + c[0][4] * coord_u + c[0][5] * coord_v);
            const val_g = c[1][0] + coord_u * (c[1][1] + c[1][3] * coord_u) +
                coord_v * (c[1][2] + c[1][4] * coord_u + c[1][5] * coord_v);
            const val_b = c[2][0] + coord_u * (c[2][1] + c[2][3] * coord_u) +
                coord_v * (c[2][2] + c[2][4] * coord_u + c[2][5] * coord_v);
            break :blk .{ val_r, val_g, val_b };
        },
        .sinusoidal => blk: {
            const p = params.settings.sinusoidal;
            break :blk .{
                p.bias_rgb[0] + p.amplitudes_rgb[0] *
                    @sin(p.wave_num_rgb[0] * eval_coord.coord_0),
                p.bias_rgb[1] + p.amplitudes_rgb[1] *
                    @cos(p.wave_num_rgb[1] * eval_coord.coord_1),
                p.bias_rgb[2] + p.amplitudes_rgb[2] *
                    @sin(p.wave_num_rgb[2] * (eval_coord.coord_0 + eval_coord.coord_1)),
            };
        },
        .sinusoidal_approx => blk: {
            const p = params.settings.sinusoidal_approx;
            break :blk .{
                p.bias_rgb[0] + p.amplitudes_rgb[0] *
                    sinApproxScalar(p.wave_num_rgb[0] * eval_coord.coord_0),
                p.bias_rgb[1] + p.amplitudes_rgb[1] *
                    cosApproxScalar(p.wave_num_rgb[1] * eval_coord.coord_1),
                p.bias_rgb[2] + p.amplitudes_rgb[2] *
                    sinApproxScalar(
                        p.wave_num_rgb[2] *
                            (eval_coord.coord_0 + eval_coord.coord_1),
                    ),
            };
        },
        .checker => blk: {
            const p = params.settings.checker;
            const cell_x: i64 = @intFromFloat(@floor(eval_coord.coord_0));
            const cell_y: i64 = @intFromFloat(@floor(eval_coord.coord_1));
            break :blk if (@mod(cell_x + cell_y, 2) == 0)
                p.levels_rgb[0]
            else
                p.levels_rgb[1];
        },
        .checker_smooth => blk: {
            const p = params.settings.checker_smooth;
            const phase_x = 0.5 + 0.5 * @sin(
                p.frequency * std.math.pi * eval_coord.coord_0,
            );
            const phase_y = 0.5 + 0.5 * @sin(
                p.frequency * std.math.pi * eval_coord.coord_1,
            );
            const base = cubicSmoothStep(phase_x * phase_y);
            break :blk .{
                base,
                cubicSmoothStep(1.0 - base),
                0.5 + 0.5 * @sin(2.0 * std.math.pi * base),
            };
        },
        .lambertian_normal_z => blk: {
            const p = params.settings.lambertian_normal_z;
            break :blk .{
                p.coeffs_rgb[0][0] + p.coeffs_rgb[0][1] * eval_coord.normal_z,
                p.coeffs_rgb[1][0] + p.coeffs_rgb[1][1] * eval_coord.normal_z,
                p.coeffs_rgb[2][0] + p.coeffs_rgb[2][1] * eval_coord.normal_z,
            };
        },
        .eggbox => blk: {
            const p = params.settings.eggbox;
            const phase_x = 2.0 * std.math.pi *
                (eval_coord.coord_0 + p.phase[0]) / p.pitch[0];
            const phase_y = 2.0 * std.math.pi *
                (eval_coord.coord_1 + p.phase[1]) / p.pitch[1];
            const value = p.mean +
                0.5 * p.contrast * (1.0 + @cos(phase_x)) * (1.0 + @cos(phase_y)) -
                p.contrast;
            break :blk .{ value, value, value };
        },
    };
    return vals;
}

pub inline fn evalFuncShaderGreyNormSIMD(
    builtin: FuncShaderBuiltin,
    coord: FuncCoordSIMD,
    params: FuncShaderParams,
) VecSF {
    const eval_coord = applyFuncShaderCoordParamsSIMD(coord, params);
    const v_value = switch (builtin) {
        .constant => blk: {
            const p = params.settings.constant;
            break :blk @as(VecSF, @splat(p.value));
        },
        .linear => blk: {
            const p = params.settings.linear;
            break :blk @as(VecSF, @splat(p.coeffs[0])) +
                @as(VecSF, @splat(p.coeffs[1])) * eval_coord.coord_0 +
                @as(VecSF, @splat(p.coeffs[2])) * eval_coord.coord_1;
        },
        .quadratic => blk: {
            const p = params.settings.quadratic;
            const coord_u = eval_coord.coord_0;
            const coord_v = eval_coord.coord_1;
            const c = p.coeffs;
            const term_u = coord_u * (@as(VecSF, @splat(c[1])) +
                @as(VecSF, @splat(c[3])) * coord_u);
            const term_v = coord_v * (@as(VecSF, @splat(c[2])) +
                @as(VecSF, @splat(c[4])) * coord_u +
                @as(VecSF, @splat(c[5])) * coord_v);
            break :blk @as(VecSF, @splat(c[0])) + term_u + term_v;
        },
        .sinusoidal => blk: {
            const p = params.settings.sinusoidal;
            const v_bias: VecSF = @splat(p.bias);
            const v_amp_0: VecSF = @splat(p.amplitudes[0]);
            const v_amp_1: VecSF = @splat(p.amplitudes[1]);
            const v_wave_num_0: VecSF = @splat(p.wave_num_scalar[0]);
            const v_wave_num_1: VecSF = @splat(p.wave_num_scalar[1]);
            break :blk v_bias +
                v_amp_0 * @sin(v_wave_num_0 * eval_coord.coord_0) +
                v_amp_1 * @cos(v_wave_num_1 * eval_coord.coord_1);
        },
        .sinusoidal_approx => blk: {
            const p = params.settings.sinusoidal_approx;
            const v_bias: VecSF = @splat(p.bias);
            const v_amp_0: VecSF = @splat(p.amplitudes[0]);
            const v_amp_1: VecSF = @splat(p.amplitudes[1]);
            const v_wave_num_0: VecSF = @splat(p.wave_num_scalar[0]);
            const v_wave_num_1: VecSF = @splat(p.wave_num_scalar[1]);
            break :blk v_bias +
                v_amp_0 * lagomath.maths_simd.sinApproxSIMD(
                    S,
                    F,
                    v_wave_num_0 * eval_coord.coord_0,
                ) +
                v_amp_1 * lagomath.maths_simd.cosApproxSIMD(
                    S,
                    F,
                    v_wave_num_1 * eval_coord.coord_1,
                );
        },
        .checker => blk: {
            const p = params.settings.checker;
            const v_cell_x: VecSI = @intFromFloat(@floor(eval_coord.coord_0));
            const v_cell_y: VecSI = @intFromFloat(@floor(eval_coord.coord_1));
            const v_parity = @mod(
                v_cell_x + v_cell_y,
                @as(VecSI, @splat(2)),
            ) == @as(VecSI, @splat(0));
            break :blk @select(
                F,
                @as(VecSB, v_parity),
                @as(VecSF, @splat(p.levels[0])),
                @as(VecSF, @splat(p.levels[1])),
            );
        },
        .checker_smooth => blk: {
            const p = params.settings.checker_smooth;
            const v_half: VecSF = @splat(0.5);
            const v_freq_pi: VecSF = @splat(p.frequency * std.math.pi);
            const v_phase_x = v_half +
                v_half * @sin(v_freq_pi * eval_coord.coord_0);
            const v_phase_y = v_half +
                v_half * @sin(v_freq_pi * eval_coord.coord_1);
            break :blk cubicSmoothStepSIMD(v_phase_x * v_phase_y);
        },
        .lambertian_normal_z => blk: {
            const p = params.settings.lambertian_normal_z;
            break :blk @as(VecSF, @splat(p.coeffs[0])) +
                @as(VecSF, @splat(p.coeffs[1])) * eval_coord.normal_z;
        },
        .eggbox => blk: {
            const p = params.settings.eggbox;
            const v_two_pi: VecSF = @splat(2.0 * std.math.pi);
            const v_phase_0: VecSF = @splat(p.phase[0]);
            const v_phase_1: VecSF = @splat(p.phase[1]);
            const v_pitch_0: VecSF = @splat(p.pitch[0]);
            const v_pitch_1: VecSF = @splat(p.pitch[1]);
            const v_mean: VecSF = @splat(p.mean);
            const v_half_contrast: VecSF = @splat(0.5 * p.contrast);
            const v_contrast: VecSF = @splat(p.contrast);
            const v_one: VecSF = @splat(1.0);
            const v_phase_x = v_two_pi * (eval_coord.coord_0 + v_phase_0) / v_pitch_0;
            const v_phase_y = v_two_pi * (eval_coord.coord_1 + v_phase_1) / v_pitch_1;
            break :blk v_mean + v_half_contrast * (v_one + @cos(v_phase_x)) *
                (v_one + @cos(v_phase_y)) - v_contrast;
        },
    };
    return v_value;
}

pub inline fn evalFuncShaderRGBNormSIMD(
    builtin: FuncShaderBuiltin,
    coord: FuncCoordSIMD,
    params: FuncShaderParams,
) [3]VecSF {
    const eval_coord = applyFuncShaderCoordParamsSIMD(coord, params);

    const v_vals = switch (builtin) {
        .constant => blk: {
            const p = params.settings.constant;
            break :blk .{
                @as(VecSF, @splat(p.value_rgb[0])),
                @as(VecSF, @splat(p.value_rgb[1])),
                @as(VecSF, @splat(p.value_rgb[2])),
            };
        },
        .linear => blk: {
            const p = params.settings.linear;
            const c = p.coeffs_rgb;
            break :blk .{
                @as(VecSF, @splat(c[0][0])) +
                    @as(VecSF, @splat(c[0][1])) * eval_coord.coord_0 +
                    @as(VecSF, @splat(c[0][2])) * eval_coord.coord_1,
                @as(VecSF, @splat(c[1][0])) +
                    @as(VecSF, @splat(c[1][1])) * eval_coord.coord_0 +
                    @as(VecSF, @splat(c[1][2])) * eval_coord.coord_1,
                @as(VecSF, @splat(c[2][0])) +
                    @as(VecSF, @splat(c[2][1])) * eval_coord.coord_0 +
                    @as(VecSF, @splat(c[2][2])) * eval_coord.coord_1,
            };
        },
        .quadratic => blk: {
            const p = params.settings.quadratic;
            const coord_u = eval_coord.coord_0;
            const coord_v = eval_coord.coord_1;
            const c = p.coeffs_rgb;

            const val_r = @as(VecSF, @splat(c[0][0])) +
                coord_u * (@as(VecSF, @splat(c[0][1])) +
                    @as(VecSF, @splat(c[0][3])) * coord_u) +
                coord_v * (@as(VecSF, @splat(c[0][2])) +
                    @as(VecSF, @splat(c[0][4])) * coord_u +
                    @as(VecSF, @splat(c[0][5])) * coord_v);
            const val_g = @as(VecSF, @splat(c[1][0])) +
                coord_u * (@as(VecSF, @splat(c[1][1])) +
                    @as(VecSF, @splat(c[1][3])) * coord_u) +
                coord_v * (@as(VecSF, @splat(c[1][2])) +
                    @as(VecSF, @splat(c[1][4])) * coord_u +
                    @as(VecSF, @splat(c[1][5])) * coord_v);
            const val_b = @as(VecSF, @splat(c[2][0])) +
                coord_u * (@as(VecSF, @splat(c[2][1])) +
                    @as(VecSF, @splat(c[2][3])) * coord_u) +
                coord_v * (@as(VecSF, @splat(c[2][2])) +
                    @as(VecSF, @splat(c[2][4])) * coord_u +
                    @as(VecSF, @splat(c[2][5])) * coord_v);

            break :blk .{ val_r, val_g, val_b };
        },
        .sinusoidal => blk: {
            const p = params.settings.sinusoidal;
            const v_bias_0: VecSF = @splat(p.bias_rgb[0]);
            const v_bias_1: VecSF = @splat(p.bias_rgb[1]);
            const v_bias_2: VecSF = @splat(p.bias_rgb[2]);
            const v_amp_0: VecSF = @splat(p.amplitudes_rgb[0]);
            const v_amp_1: VecSF = @splat(p.amplitudes_rgb[1]);
            const v_amp_2: VecSF = @splat(p.amplitudes_rgb[2]);
            const v_wave_num_0: VecSF = @splat(p.wave_num_rgb[0]);
            const v_wave_num_1: VecSF = @splat(p.wave_num_rgb[1]);
            const v_wave_num_2: VecSF = @splat(p.wave_num_rgb[2]);
            const v_coord_sum = eval_coord.coord_0 + eval_coord.coord_1;

            break :blk .{
                v_bias_0 + v_amp_0 * @sin(v_wave_num_0 * eval_coord.coord_0),
                v_bias_1 + v_amp_1 * @cos(v_wave_num_1 * eval_coord.coord_1),
                v_bias_2 + v_amp_2 * @sin(v_wave_num_2 * v_coord_sum),
            };
        },
        .sinusoidal_approx => blk: {
            const p = params.settings.sinusoidal_approx;
            const v_bias_0: VecSF = @splat(p.bias_rgb[0]);
            const v_bias_1: VecSF = @splat(p.bias_rgb[1]);
            const v_bias_2: VecSF = @splat(p.bias_rgb[2]);

            const v_amp_0: VecSF = @splat(p.amplitudes_rgb[0]);
            const v_amp_1: VecSF = @splat(p.amplitudes_rgb[1]);
            const v_amp_2: VecSF = @splat(p.amplitudes_rgb[2]);

            const v_wave_num_0: VecSF = @splat(p.wave_num_rgb[0]);
            const v_wave_num_1: VecSF = @splat(p.wave_num_rgb[1]);
            const v_wave_num_2: VecSF = @splat(p.wave_num_rgb[2]);

            const v_coord_sum = eval_coord.coord_0 + eval_coord.coord_1;

            const v_wc0 = v_wave_num_0 * eval_coord.coord_0;
            const v_wc1 = v_wave_num_1 * eval_coord.coord_1;
            const v_wc2 = v_wave_num_2 * v_coord_sum;

            break :blk .{
                v_bias_0 + v_amp_0 * lagomath.maths_simd.sinApproxSIMD(S, F, v_wc0),
                v_bias_1 + v_amp_1 * lagomath.maths_simd.cosApproxSIMD(S, F, v_wc1),
                v_bias_2 + v_amp_2 * lagomath.maths_simd.sinApproxSIMD(S, F, v_wc2),
            };
        },
        .checker => blk: {
            const p = params.settings.checker;
            const v_cell_x: VecSI = @intFromFloat(@floor(eval_coord.coord_0));
            const v_cell_y: VecSI = @intFromFloat(@floor(eval_coord.coord_1));

            const v_0: VecSI = @splat(0);
            const v_2: VecSI = @splat(2);

            const v_parity = @as(VecSB, @mod(v_cell_x + v_cell_y, v_2) == v_0);
            const v_r0 = @as(VecSF, @splat(p.levels_rgb[0][0]));
            const v_r1 = @as(VecSF, @splat(p.levels_rgb[1][0]));
            const v_g0 = @as(VecSF, @splat(p.levels_rgb[0][1]));
            const v_g1 = @as(VecSF, @splat(p.levels_rgb[1][1]));
            const v_b0 = @as(VecSF, @splat(p.levels_rgb[0][2]));
            const v_b1 = @as(VecSF, @splat(p.levels_rgb[1][2]));

            break :blk .{
                @select(F, v_parity, v_r0, v_r1),
                @select(F, v_parity, v_g0, v_g1),
                @select(F, v_parity, v_b0, v_b1),
            };
        },
        .checker_smooth => blk: {
            const p = params.settings.checker_smooth;

            const v_half: VecSF = @splat(0.5);
            const v_one: VecSF = @splat(1.0);
            const v_two_pi: VecSF = @splat(2.0 * std.math.pi);
            const v_freq_pi: VecSF = @splat(p.frequency * std.math.pi);

            const v_phase_x = v_half + v_half * @sin(v_freq_pi * eval_coord.coord_0);
            const v_phase_y = v_half + v_half * @sin(v_freq_pi * eval_coord.coord_1);
            const v_base = cubicSmoothStepSIMD(v_phase_x * v_phase_y);

            break :blk .{
                v_base,
                cubicSmoothStepSIMD(v_one - v_base),
                v_half + v_half * @sin(v_two_pi * v_base),
            };
        },
        .lambertian_normal_z => blk: {
            const p = params.settings.lambertian_normal_z;
            const v_c00: VecSF = @as(VecSF, @splat(p.coeffs_rgb[0][0]));
            const v_c01: VecSF = @as(VecSF, @splat(p.coeffs_rgb[0][1]));
            const v_c10: VecSF = @as(VecSF, @splat(p.coeffs_rgb[1][0]));
            const v_c11: VecSF = @as(VecSF, @splat(p.coeffs_rgb[1][1]));
            const v_c20: VecSF = @as(VecSF, @splat(p.coeffs_rgb[2][0]));
            const v_c21: VecSF = @as(VecSF, @splat(p.coeffs_rgb[2][1]));

            break :blk .{
                v_c00 + v_c01 * eval_coord.normal_z,
                v_c10 + v_c11 * eval_coord.normal_z,
                v_c20 + v_c21 * eval_coord.normal_z,
            };
        },
        .eggbox => blk: {
            const p = params.settings.eggbox;
            const v_two_pi: VecSF = @splat(2.0 * std.math.pi);

            const v_phase_0: VecSF = @splat(p.phase[0]);
            const v_phase_1: VecSF = @splat(p.phase[1]);
            const v_pitch_0: VecSF = @splat(p.pitch[0]);
            const v_pitch_1: VecSF = @splat(p.pitch[1]);

            const v_mean: VecSF = @splat(p.mean);
            const v_half_contrast: VecSF = @splat(0.5 * p.contrast);
            const v_contrast: VecSF = @splat(p.contrast);
            const v_one: VecSF = @splat(1.0);

            const v_phase_x = v_two_pi * (eval_coord.coord_0 + v_phase_0) / v_pitch_0;
            const v_phase_y = v_two_pi * (eval_coord.coord_1 + v_phase_1) / v_pitch_1;

            const v_value = v_mean + v_half_contrast * (v_one + @cos(v_phase_x)) *
                (v_one + @cos(v_phase_y)) - v_contrast;

            break :blk .{ v_value, v_value, v_value };
        },
    };
    return v_vals;
}

// --------------------------------------------------------------------------------------
// Tests
// --------------------------------------------------------------------------------------

const unit_tol: F = if (F == f32) 1e-5 else 1e-12;

test "FuncShaderParams defaults preserve constant shader" {
    const coord = FuncCoord{
        .coord_0 = 0.25,
        .coord_1 = -0.5,
        .normal_x = 0.0,
        .normal_y = 0.0,
        .normal_z = 1.0,
    };
    const value = evalFuncShaderBuiltinGreyNorm(
        .constant,
        coord,
        normFuncShaderParams(.constant, .{}),
    );
    try std.testing.expectApproxEqAbs(@as(F, 0.5), value, unit_tol);
}

test "FuncShaderParams control sinusoidal frequency" {
    const coord = FuncCoord{
        .coord_0 = 0.25,
        .coord_1 = 0.0,
        .normal_x = 0.0,
        .normal_y = 0.0,
        .normal_z = 1.0,
    };
    const base = evalFuncShaderBuiltinGreyNorm(
        .sinusoidal,
        coord,
        normFuncShaderParams(.sinusoidal, .{}),
    );
    const shifted = evalFuncShaderBuiltinGreyNorm(
        .sinusoidal,
        coord,
        normFuncShaderParams(.sinusoidal, .{
            .coord_scale = .{ 2.0, 1.0 },
        }),
    );
    const expected_base = 0.5 + 0.25 * @sin(6.0 * 0.25) + 0.2 * @cos(0.0);
    const expected_shifted = 0.5 + 0.25 * @sin(6.0 * 0.5) + 0.2 * @cos(0.0);
    try std.testing.expectApproxEqAbs(expected_base, base, unit_tol);
    try std.testing.expectApproxEqAbs(expected_shifted, shifted, unit_tol);
}

test "checker texfunc creates hard black white cells from coord scale" {
    const coord_black = FuncCoord{
        .coord_0 = 0.01,
        .coord_1 = 0.01,
        .normal_x = 0.0,
        .normal_y = 0.0,
        .normal_z = 1.0,
    };
    const coord_white = FuncCoord{
        .coord_0 = 0.05,
        .coord_1 = 0.01,
        .normal_x = 0.0,
        .normal_y = 0.0,
        .normal_z = 1.0,
    };
    const params = FuncShaderParams{
        .coord_scale = .{ 36.0, 36.0 },
    };

    const value_black = evalFuncShaderBuiltinGreyNorm(
        .checker,
        coord_black,
        normFuncShaderParams(.checker, params),
    );
    const value_white = evalFuncShaderBuiltinGreyNorm(
        .checker,
        coord_white,
        normFuncShaderParams(.checker, params),
    );

    try std.testing.expectEqual(@as(F, 0.0), value_black);
    try std.testing.expectEqual(@as(F, 1.0), value_white);
}

test "eggbox reaches mean plus contrast at cell center" {
    const coord = FuncCoord{
        .coord_0 = 0.0,
        .coord_1 = 0.0,
        .normal_x = 0.0,
        .normal_y = 0.0,
        .normal_z = 1.0,
    };
    const params = FuncShaderParams{
        .settings = .{
            .eggbox = .{
                .mean = 0.5,
                .contrast = 0.4,
                .pitch = .{ 1.0, 1.0 },
            },
        },
    };
    const value = evalFuncShaderBuiltinGreyNorm(
        .eggbox,
        coord,
        normFuncShaderParams(.eggbox, params),
    );
    try std.testing.expectApproxEqAbs(@as(F, 0.9), value, unit_tol);
}

test "eggbox reaches mean minus contrast on grid line" {
    const coord = FuncCoord{
        .coord_0 = 0.5,
        .coord_1 = 0.0,
        .normal_x = 0.0,
        .normal_y = 0.0,
        .normal_z = 1.0,
    };
    const params = FuncShaderParams{
        .settings = .{
            .eggbox = .{
                .mean = 0.5,
                .contrast = 0.4,
                .pitch = .{ 1.0, 1.0 },
            },
        },
    };
    const value = evalFuncShaderBuiltinGreyNorm(
        .eggbox,
        coord,
        normFuncShaderParams(.eggbox, params),
    );
    try std.testing.expectApproxEqAbs(@as(F, 0.1), value, unit_tol);
}

test "SIMD func builtin matches scalar builtin per lane" {
    const coord_scalar = [_]FuncCoord{
        .{
            .coord_0 = 0.1,
            .coord_1 = -0.2,
            .normal_x = 0.0,
            .normal_y = 0.0,
            .normal_z = 1.0,
        },
        .{
            .coord_0 = 0.35,
            .coord_1 = 0.125,
            .normal_x = 0.1,
            .normal_y = -0.2,
            .normal_z = 0.7,
        },
        .{
            .coord_0 = -0.45,
            .coord_1 = 0.8,
            .normal_x = -0.3,
            .normal_y = 0.2,
            .normal_z = 0.4,
        },
        .{
            .coord_0 = 1.2,
            .coord_1 = -0.9,
            .normal_x = 0.0,
            .normal_y = 0.0,
            .normal_z = 1.0,
        },
    };

    var v_coord_0: [S]F = undefined;
    var v_coord_1: [S]F = undefined;
    var v_norm_x: [S]F = undefined;
    var v_norm_y: [S]F = undefined;
    var v_norm_z: [S]F = undefined;

    for (0..S) |ii| {
        const idx = ii % coord_scalar.len;
        v_coord_0[ii] = coord_scalar[idx].coord_0;
        v_coord_1[ii] = coord_scalar[idx].coord_1;
        v_norm_x[ii] = coord_scalar[idx].normal_x;
        v_norm_y[ii] = coord_scalar[idx].normal_y;
        v_norm_z[ii] = coord_scalar[idx].normal_z;
    }

    const coord_simd = FuncCoordSIMD{
        .coord_0 = v_coord_0,
        .coord_1 = v_coord_1,
        .normal_x = v_norm_x,
        .normal_y = v_norm_y,
        .normal_z = v_norm_z,
    };

    const scalar_builtins = [_]FuncShaderBuiltin{
        .constant,
        .linear,
        .quadratic,
        .sinusoidal,
        .sinusoidal_approx,
        .checker,
        .checker_smooth,
        .lambertian_normal_z,
        .eggbox,
    };

    const params = FuncShaderParams{
        .coord_scale = .{ 2.5, -1.5 },
        .coord_offset = .{ 0.25, 0.5 },
    };

    for (scalar_builtins) |builtin| {
        const v_vals = evalFuncShaderGreyNormSIMD(
            builtin,
            coord_simd,
            normFuncShaderParams(builtin, params),
        );
        const vals_arr: [S]F = v_vals;
        for (coord_scalar, 0..) |coord, ll| {
            const expected = evalFuncShaderBuiltinGreyNorm(
                builtin,
                coord,
                normFuncShaderParams(builtin, params),
            );
            try std.testing.expectApproxEqAbs(expected, vals_arr[ll], unit_tol);
        }

        const v_rgb = evalFuncShaderRGBNormSIMD(
            builtin,
            coord_simd,
            normFuncShaderParams(builtin, params),
        );
        inline for (0..3) |ch| {
            const vals_rgb_arr: [S]F = v_rgb[ch];
            for (coord_scalar, 0..) |coord, ll| {
                const expected = evalFuncShaderBuiltinRGBNorm(
                    builtin,
                    coord,
                    normFuncShaderParams(builtin, params),
                )[ch];
                try std.testing.expectApproxEqAbs(
                    expected,
                    vals_rgb_arr[ll],
                    unit_tol,
                );
            }
        }
    }
}
