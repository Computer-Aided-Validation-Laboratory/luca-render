// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher)
// --------------------------------------------------------------------------------------

const std = @import("std");
const buildoptions = @import("src/buildoptions.zig");
const speckleconfig = @import("src/speckleconfig.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const defaults: buildoptions.Options = .{};
    const options: buildoptions.Options = .{
        .precision = b.option(
            buildoptions.Precision,
            "precision",
            "Floating point precision: f64 or f32",
        ) orelse defaults.precision,
        .simd = b.option(
            buildoptions.SimdMode,
            "simd",
            "Master SIMD switch: on or off",
        ) orelse defaults.simd,
        .tol_tuning = b.option(
            buildoptions.TolTuning,
            "tol-tuning",
            "Numerical tolerance tuning: accurate or fast",
        ) orelse defaults.tol_tuning,
        .simd_vector_width = b.option(
            u32,
            "simd-vector-width",
            "SIMD vector width S (0 uses precision default: 8 for f64, 16 for f32)",
        ) orelse defaults.simd_vector_width,
        .enable_all_evaluators = b.option(
            bool,
            "enable-all-evaluators",
            "Compile all procedural speckle evaluators",
        ) orelse defaults.enable_all_evaluators,
        .speckle_mask_resolution = b.option(
            speckleconfig.MaskResolution,
            "speckle-mask-resolution",
            "Procedural speckle mask samples per cell: eight, twelve, or sixteen",
        ) orelse defaults.speckle_mask_resolution,
    };

    const opts = b.addOptions();
    opts.addOption(buildoptions.Options, "values", options);
    const build_options_module = opts.createModule();

    const lagomath_dep = b.dependency("lagomath", .{
        .target = target,
        .optimize = optimize,
    });
    const lagomath_module = lagomath_dep.module("lagomath");

    const luca = b.addModule("luca", .{
        .root_source_file = b.path("src/luca.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "build_options", .module = build_options_module },
            .{ .name = "lagomath", .module = lagomath_module },
        },
    });

    const tests = b.addTest(.{
        .root_module = luca,
    });
    const run_tests = b.addRunArtifact(tests);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_tests.step);
}
