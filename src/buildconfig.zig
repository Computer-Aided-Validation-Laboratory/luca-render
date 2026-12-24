// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
// --------------------------------------------------------------------------------------

const std = @import("std");
const lagomath = @import("lagomath");
const build_options_mod = @import("build_options");
const buildoptions = @import("buildoptions.zig");

const build_options = build_options_mod.values;

pub const comptime_eval_branch_quota: comptime_int = 50000;

// --------------------------------------------------------------------------------------
// Main Config
// --------------------------------------------------------------------------------------

pub const ShaderPipeConfig = struct {
    max_stages: comptime_int = 8,
    max_registers: comptime_int = 16,
    max_ops: comptime_int = 64,
    max_stack: comptime_int = 16,
};

pub const BuildConfig = struct {
    shaderpipe: ShaderPipeConfig = .{},
    simd: SimdMode = default_simd,
    tol_tuning: TolTuning = default_tol_tuning,
    simd_vec_width: comptime_int = defaultSimdVecWidthForPrecision(F),
    max_nodal_fields: comptime_int = 8,
    max_image_channels: comptime_int = 8,
    distort_newton_iter_max: comptime_int = 15,
    interp_lut_size: comptime_int = 1024,
    precision: type = F,
    tol: Tol = defaultTolForPrecision(F),
};

comptime {
    if (config.shaderpipe.max_registers < config.max_image_channels or
        config.shaderpipe.max_registers > 256)
    {
        @compileError(
            "Shader-pipe registers must cover image channels and fit a u8 index",
        );
    }
    if (config.shaderpipe.max_stages < 1 or config.shaderpipe.max_ops < 1 or
        config.shaderpipe.max_stack < 1)
    {
        @compileError("Shader-pipe capacity limits must be positive");
    }
}

/// Luca's build-selected scalar floating-point type (`f32` or `f64`).
pub const default_precision = switch (build_options.precision) {
    .f32 => f32,
    .f64 => f64,
};
pub const F = default_precision;
pub const Scal = F;
pub const Scalar = Scal;

pub const Vec2F = lagomath.Vec2T(F);
pub const Vec3F = lagomath.Vec3T(F);
pub const Mat22F = lagomath.Mat22T(F);
pub const Mat33F = lagomath.Mat33T(F);
pub const Mat44F = lagomath.Mat44T(F);

pub const default_simd: SimdMode = @field(SimdMode, @tagName(build_options.simd));
pub const default_tol_tuning: TolTuning =
    @field(TolTuning, @tagName(build_options.tol_tuning));
pub const enable_all_evaluators = build_options.enable_all_evaluators;
pub const speckle_mask_samples_per_cell: comptime_int =
    @backingInt(build_options.speckle_mask_resolution);

pub const config = configForPrecision(F);
pub const SimdWidth = config.simd_vec_width;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const SimdMode = buildoptions.SimdMode;
pub const TolTuning = buildoptions.TolTuning;

pub const SimdTexInterpMode = enum {
    inner,
    over_pixels,
};

pub const TexSIMDPolicy = struct {
    pub fn resolve(
        comptime channels: comptime_int,
        comptime is_linear: bool,
        comptime uses_lut: bool,
    ) SimdTexInterpMode {
        if (is_linear) {
            return .over_pixels;
        }
        if (channels == 1) {
            if (uses_lut) {
                return .inner;
            }
            return .over_pixels;
        }
        return .inner;
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn defaultSimdVecWidthForPrecision(comptime precision: type) comptime_int {
    if (build_options.simd_vector_width > 0) {
        return build_options.simd_vector_width;
    }
    const option_precision: buildoptions.Precision = switch (precision) {
        f32 => .f32,
        f64 => .f64,
        else => @compileError("Only f32 and f64 precision are supported."),
    };
    return comptime option_precision.defaultSimdVectorWidth();
}

pub fn defaultTolForPrecision(comptime precision: type) Tol {
    return switch (precision) {
        f32 => tol_f32,
        f64 => switch (default_tol_tuning) {
            .accurate => tol_f64,
            .fast => tol_f64_fast,
        },
        else => @compileError("Only f32 and f64 precision are supported."),
    };
}

pub fn configForPrecision(comptime precision: type) BuildConfig {
    _ = defaultSimdVecWidthForPrecision(precision);
    return .{
        .precision = precision,
        .simd_vec_width = defaultSimdVecWidthForPrecision(precision),
        .tol = defaultTolForPrecision(precision),
    };
}

// --------------------------------------------------------------------------------------
// Shared Tolerances
// --------------------------------------------------------------------------------------

pub const NormalTol = struct {
    normalise_magnitude: Scal = 1e-12,
};

pub const DistortTol = struct {
    resid: Scal = 1e-12,
    delta: Scal = 1e-10,
    det: Scal = 1e-12,
    tilt_identity: Scal = 1e-12,
};

pub const TexTol = struct {
    lancsoz_centre_snap: Scal = 1e-6,
    samp_coeff_sum: Scal = 1e-9,
};

pub const PSFTol = struct {
    supp_radius_inclusion: Scal = 1e-12,
    pixel_box_identity_supp_radius: Scal = 1e-12,
    anisotropic_axis_align: Scal = 1e-12,
};

pub const ImageTol = struct {
    auto_scale_range: Scal = 1e-9,
};

pub const Tol = struct {
    normals: NormalTol = .{},
    distort: DistortTol = .{},
    tex: TexTol = .{},
    psf: PSFTol = .{},
    image: ImageTol = .{},
};

pub const distort_tol_accurate: DistortTol = .{};
pub const distort_tol_fast: DistortTol = .{ .resid = 5e-11 };

pub const tol_f64: Tol = .{ .distort = distort_tol_accurate };
const tol_f64_fast: Tol = .{ .distort = distort_tol_fast };

pub const tol_f32 = Tol{
    .normals = .{
        .normalise_magnitude = 1e-8,
    },
    .distort = .{
        .resid = 1e-5,
        .delta = 1e-5,
        .det = 1e-7,
        .tilt_identity = 1e-12,
    },
    .tex = .{
        .lancsoz_centre_snap = 1e-6,
        .samp_coeff_sum = 1e-6,
    },
    .psf = .{
        .supp_radius_inclusion = 1e-6,
        .pixel_box_identity_supp_radius = 1e-6,
        .anisotropic_axis_align = 1e-6,
    },
    .image = .{
        .auto_scale_range = 1e-8,
    },
};

// --------------------------------------------------------------------------------------
// SIMD Vector Type Aliases
// --------------------------------------------------------------------------------------

pub const VecSF = @Vector(SimdWidth, F);
pub const VecSU = @Vector(SimdWidth, usize);
pub const VecSI = @Vector(SimdWidth, isize);
pub const VecSB = @Vector(SimdWidth, bool);
pub const VecSU8 = @Vector(SimdWidth, u8);

// --------------------------------------------------------------------------------------
// Tests
// --------------------------------------------------------------------------------------

test "TexSIMDPolicy resolves tex cases" {
    const expectEqual = std.testing.expectEqual;

    try expectEqual(
        SimdTexInterpMode.over_pixels,
        TexSIMDPolicy.resolve(1, true, false),
    );
    try expectEqual(
        SimdTexInterpMode.inner,
        TexSIMDPolicy.resolve(1, false, true),
    );
    try expectEqual(
        SimdTexInterpMode.over_pixels,
        TexSIMDPolicy.resolve(1, false, false),
    );
    try expectEqual(
        SimdTexInterpMode.over_pixels,
        TexSIMDPolicy.resolve(3, true, false),
    );
    try expectEqual(
        SimdTexInterpMode.inner,
        TexSIMDPolicy.resolve(3, false, true),
    );
    try expectEqual(
        SimdTexInterpMode.inner,
        TexSIMDPolicy.resolve(3, false, false),
    );
}
