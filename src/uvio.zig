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
const csvio = @import("csvio.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

/// Owned per-node texture coordinates with shape `[node][2]`. Each row
/// stores `u` then `v`; use `deinit` to release storage and metadata.
pub const UVMap = struct {
    /// Array metadata and view over `buff`.
    array: lagomath.NDArray(F),
    /// Owned backing storage for the UV pairs.
    buff: []F,

    const Self = @This();

    pub fn init(outer_alloc: std.mem.Allocator, nodes_num: usize) !Self {
        const buff = try outer_alloc.alloc(F, nodes_num * 2);
        @memset(buff, 0.0);

        const dims = [_]usize{ nodes_num, 2 }; // u, v

        const array = try lagomath.NDArray(F).init(outer_alloc, buff, dims[0..]);

        return .{
            .array = array,
            .buff = buff,
        };
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        self.array.deinit(outer_alloc);
        outer_alloc.free(self.buff);
    }

    pub fn getU(self: *const Self, node_idx: usize) F {
        std.debug.assert(node_idx < self.array.dims[0]);
        return self.array.get(&[_]usize{ node_idx, 0 });
    }

    pub fn getV(self: *const Self, node_idx: usize) F {
        std.debug.assert(node_idx < self.array.dims[0]);
        return self.array.get(&[_]usize{ node_idx, 1 });
    }

    /// Return a mutable two-element view of a node's UV pair, without copying.
    pub fn getUV(self: *const Self, node_idx: usize) []F {
        std.debug.assert(node_idx < self.array.dims[0]);
        const start = node_idx * 2;
        return self.buff[start .. start + 2];
    }

    pub fn setUV(self: *Self, node_idx: usize, u: F, v: F) void {
        std.debug.assert(node_idx < self.array.dims[0]);
        self.array.set(&[_]usize{ node_idx, 0 }, u);
        self.array.set(&[_]usize{ node_idx, 1 }, v);
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

/// Load a UV array in `UVMap` layout, with nodes in CSV row order.
/// The caller frees its `slice` and calls `deinit` with `outer_alloc`.
pub fn loadUVs(
    outer_alloc: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !lagomath.NDArray(F) {
    const uv_arr = try csvio.loadScalarCsv2D(outer_alloc, io, path);

    if (uv_arr.dims.len != 2 or uv_arr.dims[1] != 2) {
        outer_alloc.free(uv_arr.slice);
        var tmp = uv_arr;
        tmp.deinit(outer_alloc);
        return error.InvalidCsvFormat;
    }

    return uv_arr;
}

/// Load an owned `UVMap`, with nodes in CSV row order.
pub fn loadUVMap(outer_alloc: std.mem.Allocator, io: std.Io, path: []const u8) !UVMap {
    const uv_arr = try loadUVs(outer_alloc, io, path);
    return UVMap{
        .array = uv_arr,
        .buff = uv_arr.slice,
    };
}

// --------------------------------------------------------------------------------------
// Tests
// --------------------------------------------------------------------------------------

test "Load UVMap from standalone CSV fixture" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const csv_data = "0.4,0.4\n0.5,0.25\n0.75,0.5\n0.6,0.6\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "uvs.csv", .data = csv_data });

    const root_path = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root_path);
    const uv_path = try std.fs.path.join(allocator, &.{ root_path, "uvs.csv" });
    defer allocator.free(uv_path);

    var uv_map = try loadUVMap(allocator, io, uv_path);
    defer uv_map.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 4), uv_map.array.dims[0]);
    try std.testing.expectApproxEqAbs(@as(F, 0.4), uv_map.getU(0), 1e-8);
    try std.testing.expectApproxEqAbs(@as(F, 0.4), uv_map.getV(0), 1e-8);
    try std.testing.expectApproxEqAbs(@as(F, 0.6), uv_map.getU(3), 1e-8);
    try std.testing.expectApproxEqAbs(@as(F, 0.6), uv_map.getV(3), 1e-8);

    const uv = uv_map.getUV(1);
    try std.testing.expectApproxEqAbs(@as(F, 0.5), uv[0], 1e-8);
    try std.testing.expectApproxEqAbs(@as(F, 0.25), uv[1], 1e-8);
}
