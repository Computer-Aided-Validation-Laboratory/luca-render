// --------------------------------------------------------------------------------------
// Riley: A High Performance Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
// --------------------------------------------------------------------------------------
const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const tol = buildconfig.config.tol;
const textureops = @import("textureops.zig");
const texturetypes = @import("texturetypes.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

/// Intensity mapping. Input bounds depend on the caller: image and field paths
/// can scan samples, while procedural shaders can use nominal bounds.
pub const ScaleStrategy = union(enum) {
    /// Leave values unchanged.
    none,
    /// Map the input bounds to the full output range.
    auto,
    /// Map explicit `[min, max]` input bounds to the full output range where supported.
    fixed: [2]F,
    /// Map the input bounds to `[min_fraction, max_fraction]` of the output range.
    frac: [2]F,
};

pub const ScalingParams = struct { min: F, range: F };
pub const ScaleFactors = struct { mul: F, add: F };

// --------------------------------------------------------------------------------------
// Public Entry-Point Func
// --------------------------------------------------------------------------------------

pub fn getScaleMax(bits: ?u8) F {
    if (bits) |b| {
        const max_u32 = (@as(u32, 1) << @as(u5, @intCast(b))) - 1;
        return @as(F, @floatFromInt(max_u32));
    }
    return 1.0;
}

/// Build an affine map from the caller-supplied `params`. Does not scan samples
/// or read the `.fixed` payload; callers choose the bounds before calling.
pub fn getScaleFactors(
    strategy: ScaleStrategy,
    bits: ?u8,
    params: ScalingParams,
) ScaleFactors {
    if (strategy == .none) return .{ .mul = 1.0, .add = 0.0 };

    var mul = 1.0 / params.range;
    var add = -params.min / params.range;

    switch (strategy) {
        .frac => |f| {
            mul = (f[1] - f[0]) / params.range;
            add = f[0] - params.min * (f[1] - f[0]) / params.range;
        },
        else => {},
    }

    if (bits) |b| {
        const m = getScaleMax(b);
        mul *= m;
        add *= m;
    }

    return .{ .mul = mul, .add = add };
}

pub fn getScalingParamsTex(
    comptime T: type,
    comptime channels: ?usize,
    tex: *const (if (channels) |count| texturetypes.TexDataFix(T, count) else texturetypes.TexDataDyn(T)),
    strategy: ScaleStrategy,
) ScalingParams {
    switch (strategy) {
        .none => return .{ .min = 0.0, .range = 1.0 },
        .auto, .frac => {
            var px_min: F = std.math.inf(F);
            var px_max: F = -std.math.inf(F);
            const array = &tex.array;
            if (channels == null) {
                const cols = tex.cols_num;
                const plane_size = tex.rows_num * cols;
                if (array.strides[0] == plane_size and array.strides[1] == cols) {
                    scanTexelBounds(T, array.slice[0 .. array.dims[0] * plane_size], &px_min, &px_max);
                } else {
                    for (0..array.dims[0]) |ch| {
                        for (0..tex.rows_num) |row| {
                            const start = array.subBase2(ch, row);
                            scanTexelBounds(T, array.slice[start..][0..cols], &px_min, &px_max);
                        }
                    }
                }
            } else {
                scanTexelBounds(T, array.slice, &px_min, &px_max);
            }
            const range = if (@abs(px_max - px_min) < tol.image.auto_scale_range)
                1.0
            else
                px_max - px_min;
            return .{ .min = px_min, .range = range };
        },
        .fixed => |range| {
            const px_rng = if (range[1] > range[0]) range[1] - range[0] else 1.0;
            return .{ .min = range[0], .range = px_rng };
        },
    }
}

fn scanTexelBounds(comptime T: type, texels: []const T, px_min: *F, px_max: *F) void {
    var lo = px_min.*;
    var hi = px_max.*;
    for (texels) |val| {
        const val_f = textureops.texelToFloat(T, val);
        if (val_f < lo) lo = val_f;
        if (val_f > hi) hi = val_f;
    }
    px_min.* = lo;
    px_max.* = hi;
}

pub fn getScalingParams(
    image: *const lagomath.MatView(F),
    strategy: ScaleStrategy,
) ScalingParams {
    switch (strategy) {
        .none => return .{ .min = 0.0, .range = 1.0 },
        .auto, .frac => {
            const px_min = std.mem.min(F, image.slice);
            const px_max = std.mem.max(F, image.slice);
            const px_rng = if (px_max > px_min) px_max - px_min else 1.0;
            return .{ .min = px_min, .range = px_rng };
        },
        .fixed => |range| {
            const px_rng = if (range[1] > range[0]) range[1] - range[0] else 1.0;
            return .{ .min = range[0], .range = px_rng };
        },
    }
}

/// Compute scaling over the whole array, or one slice along axis 0 when
/// `frame_idx` is set (clamped to the last entry).
pub fn getScalingParamsNDArray(
    array: *const lagomath.NDArray(F),
    frame_idx: ?usize,
    strategy: ScaleStrategy,
) ScalingParams {
    switch (strategy) {
        .none => return .{ .min = 0.0, .range = 1.0 },
        .auto, .frac => {
            var px_min: F = std.math.inf(F);
            var px_max: F = -std.math.inf(F);

            if (frame_idx) |fi| {
                const safe_fi = @min(fi, array.dims[0] - 1);
                const stride = array.strides[0];
                const frame_mem = array.slice[safe_fi * stride .. (safe_fi + 1) * stride];
                px_min = std.mem.min(F, frame_mem);
                px_max = std.mem.max(F, frame_mem);
            } else {
                px_min = std.mem.min(F, array.slice);
                px_max = std.mem.max(F, array.slice);
            }

            const px_rng = if (px_max > px_min) px_max - px_min else 1.0;
            return .{ .min = px_min, .range = px_rng };
        },
        .fixed => |range| {
            const px_rng = if (range[1] > range[0]) range[1] - range[0] else 1.0;
            return .{ .min = range[0], .range = px_rng };
        },
    }
}

pub fn applyScaling(
    val: F,
    strategy: ScaleStrategy,
    bits: ?u8,
    params: ScalingParams,
) F {
    const norm = switch (strategy) {
        .none => return val,
        .auto, .fixed => (val - params.min) / params.range,
        .frac => |f| f[0] + ((val - params.min) / params.range) * (f[1] - f[0]),
    };

    if (bits) |b| {
        return norm * getScaleMax(b);
    }
    return norm;
}

pub fn applyClamping(val: F, bits: ?u8) F {
    if (bits) |b| {
        const max_v = getScaleMax(b);
        return @round(@max(0.0, @min(max_v, val)));
    }
    return val;
}

pub fn avgImage(
    image_subpx: *const lagomath.MatView(F),
    sub_samp: u32,
    image_avg: *lagomath.MatView(F),
) void {
    const num_px_x: usize = (image_subpx.cols_n) / @as(usize, sub_samp);
    const num_px_y: usize = (image_subpx.rows_n) / @as(usize, sub_samp);
    const sub_samp_us: usize = @as(usize, sub_samp);
    const sub_samp_f: F = @as(F, @floatFromInt(sub_samp));
    const subpx_per_px: F = sub_samp_f * sub_samp_f;

    var px_sum: F = 0.0;

    for (0..num_px_y) |iy| {
        for (0..num_px_x) |ix| {
            px_sum = 0.0;
            for (0..sub_samp_us) |sy| {
                for (0..sub_samp_us) |sx| {
                    px_sum += image_subpx.get(
                        sub_samp_us * iy + sy,
                        sub_samp_us * ix + sx,
                    );
                }
            }
            image_avg.set(iy, ix, px_sum / subpx_per_px);
        }
    }
}

// --------------------------------------------------------------------------------------
// 5-D Image Batch Buffer Helpers ([camera][frame][channel][row][column])
// --------------------------------------------------------------------------------------

pub fn calcImageBatchDims(
    camera_pixels: []const [2]u32,
    num_frames: usize,
    num_channels: u8,
) ![5]usize {
    if (camera_pixels.len == 0) return error.NoCameras;
    if (num_frames == 0) return error.InvalidFrameCount;
    if (num_channels == 0) return error.InvalidChannelCount;

    var max_cols: u32 = 0;
    var max_rows: u32 = 0;
    for (camera_pixels) |pix| {
        if (pix[0] == 0 or pix[1] == 0) return error.InvalidCameraPixels;
        max_cols = @max(max_cols, pix[0]);
        max_rows = @max(max_rows, pix[1]);
    }

    return .{
        camera_pixels.len,
        num_frames,
        @as(usize, num_channels),
        @as(usize, max_rows),
        @as(usize, max_cols),
    };
}

pub fn validateImageBatchArray(
    images_arr: *const lagomath.NDArray(F),
    expected_dims: [5]usize,
) !void {
    if (images_arr.dims.len != 5) return error.InvalidImageArrayDims;
    for (0..5) |dd| {
        if (images_arr.dims[dd] != expected_dims[dd]) {
            return error.InvalidImageArrayDims;
        }
    }
}

pub fn initImageBatchArray(
    outer_alloc: std.mem.Allocator,
    dims: [5]usize,
) !lagomath.NDArray(F) {
    return try lagomath.NDArray(F).initFlat(outer_alloc, dims[0..]);
}

pub fn frameImageView(
    outer_alloc: std.mem.Allocator,
    images_arr: *lagomath.NDArray(F),
    camera_idx: usize,
    frame_idx: usize,
) !lagomath.NDArray(F) {
    std.debug.assert(images_arr.dims.len == 5);
    return try images_arr.fixedPrefixView(
        outer_alloc,
        &[_]usize{ camera_idx, frame_idx },
    );
}

test "5-D image batch buffer helpers" {
    const allocator = std.testing.allocator;
    const cam_pixels = [_][2]u32{
        .{ 16, 12 },
        .{ 20, 10 },
    };
    const dims = try calcImageBatchDims(&cam_pixels, 3, 2);
    try std.testing.expectEqual([5]usize{ 2, 3, 2, 12, 20 }, dims);

    var batch = try initImageBatchArray(allocator, dims);
    defer {
        allocator.free(batch.slice);
        batch.deinit(allocator);
    }

    try validateImageBatchArray(&batch, dims);
    try std.testing.expectError(
        error.InvalidImageArrayDims,
        validateImageBatchArray(&batch, .{ 2, 3, 1, 12, 20 }),
    );

    var view = try frameImageView(allocator, &batch, 1, 2);
    defer view.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), view.dims.len);
    try std.testing.expectEqual(@as(usize, 2), view.dims[0]);
    try std.testing.expectEqual(@as(usize, 12), view.dims[1]);
    try std.testing.expectEqual(@as(usize, 20), view.dims[2]);

    view.set(&[_]usize{ 1, 5, 7 }, 42.5);
    try std.testing.expectEqual(@as(F, 42.5), batch.get(&[_]usize{ 1, 2, 1, 5, 7 }));

    // Expected validation errors.
    const empty_cams = [_][2]u32{};
    try std.testing.expectError(error.NoCameras, calcImageBatchDims(&empty_cams, 1, 1));
    try std.testing.expectError(error.InvalidFrameCount, calcImageBatchDims(&cam_pixels, 0, 1));
    try std.testing.expectError(
        error.InvalidChannelCount,
        calcImageBatchDims(&cam_pixels, 1, 0),
    );
    const bad_cams = [_][2]u32{.{ 0, 10 }};
    try std.testing.expectError(
        error.InvalidCameraPixels,
        calcImageBatchDims(&bad_cams, 1, 1),
    );
    try std.testing.expectError(
        error.InvalidImageArrayDims,
        validateImageBatchArray(&view, dims),
    );
}
