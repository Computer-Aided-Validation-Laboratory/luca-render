// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
// Ported from Leonhard Gruenschloss' Sobol' generator (Joe-Kuo direction numbers, MIT).
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const num_dimensions: u32 = 1024;
pub const matrix_size: u32 = 52;
pub const matrix_mask: u64 = (@as(u64, 1) << matrix_size) - 1;
pub const inv_two_pow_52: f64 = 1.0 / @as(f64, @floatFromInt(@as(u64, 1) << matrix_size));

pub const dim_pixel: u32 = 0;
pub const dim_lens: u32 = 2;
pub const dim_bounce_base: u32 = 4;
pub const dims_per_bounce: u32 = 3;
pub const bounce_off_decision: u32 = 0;
pub const bounce_off_scatter: u32 = 1;

const sobol_bytes align(@alignOf(u64)) = @embedFile("sobol_matrices.bin").*;
const sobol_matrices: *const [num_dimensions * matrix_size]u64 =
    std.mem.bytesAsValue([num_dimensions * matrix_size]u64, &sobol_bytes);

pub const SobolSampler = struct {
    index: u64 = 0,
    scramble: u64 = 0,

    pub fn get(self: SobolSampler, dimension: u32) F {
        return sample(self.index, dimension, self.scramble);
    }

    pub fn pixelJitter(self: SobolSampler) [2]F {
        return .{
            self.get(dim_pixel),
            self.get(dim_pixel + 1),
        };
    }

    pub fn lensSample(self: SobolSampler) [2]F {
        return .{
            self.get(dim_lens),
            self.get(dim_lens + 1),
        };
    }

    pub fn bounceDecision(self: SobolSampler, depth: u32) F {
        return self.get(bounceDim(depth) + bounce_off_scatter);
    }

    pub fn bounceScatter(self: SobolSampler, depth: u32) [2]F {
        const base_dim = bounceDim(depth) + bounce_off_scatter;
        return .{
            self.get(base_dim),
            self.get(base_dim + 1),
        };
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Func
// --------------------------------------------------------------------------------------

pub inline fn bounceDim(depth: u32) u32 {
    return dim_bounce_base + dims_per_bounce * depth;
}

pub inline fn sample(index_in: u64, dimension: u32, scramble: u64) F {
    std.debug.assert(dimension < num_dimensions);
    var idx = index_in;
    var result: u64 = scramble & matrix_mask;
    const mat_base: usize = @as(usize, dimension) * @as(usize, matrix_size);

    while (idx != 0) {
        const bit_pos: usize = @intCast(@ctz(idx));
        result ^= std.mem.littleToNative(u64, sobol_matrices[mat_base + bit_pos]);
        idx &= idx - 1;
    }

    const val_f64: f64 = @as(f64, @floatFromInt(result)) * inv_two_pow_52;
    return @floatCast(val_f64);
}

pub inline fn pixelScramble(px: u32, py: u32) u64 {
    var z_val: u64 = (@as(u64, py) << 32) ^ @as(u64, px);
    z_val = z_val +% 0x9E3779B97F4A7C15;
    z_val = (z_val ^ (z_val >> 30)) *% 0xBF58476D1CE4E5B9;
    z_val = (z_val ^ (z_val >> 27)) *% 0x94D049BB133111EB;
    z_val = z_val ^ (z_val >> 31);
    return z_val & matrix_mask;
}

// --------------------------------------------------------------------------------------
// Tests
// --------------------------------------------------------------------------------------

test "SobolSampler stays in [0, 1) and is deterministic" {
    const scramble = pixelScramble(17, 42);
    for (0..64) |ii| {
        const sampler = SobolSampler{
            .index = ii,
            .scramble = scramble,
        };
        const jitter = sampler.pixelJitter();
        try std.testing.expect(jitter[0] >= 0.0 and jitter[0] < 1.0);
        try std.testing.expect(jitter[1] >= 0.0 and jitter[1] < 1.0);
        const lens = sampler.lensSample();
        try std.testing.expect(lens[0] >= 0.0 and lens[0] < 1.0);
        try std.testing.expect(lens[1] >= 0.0 and lens[1] < 1.0);
    }

    try std.testing.expectEqual(
        sample(5, 0, 0),
        sample(5, 0, 0),
    );
    try std.testing.expect(pixelScramble(1, 2) != pixelScramble(2, 1));

    // Unscrambled invariants: index 0 -> 0.0, index 1 dim 0 -> 0.5, mean of 1024 -> ~0.5.
    try std.testing.expectEqual(@as(F, 0.0), sample(0, 0, 0));
    try std.testing.expectEqual(@as(F, 0.0), sample(0, 17, 0));
    try std.testing.expectApproxEqAbs(@as(F, 0.5), sample(1, 0, 0), 1e-12);
    var sum: F = 0.0;
    for (0..1024) |ii| {
        sum += sample(ii, 0, 0);
    }
    try std.testing.expectApproxEqAbs(@as(F, 0.5), sum / 1024.0, 1e-3);
}
