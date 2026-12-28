// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const F = @import("buildconfig.zig").F;
const Array = @import("lagomath").NDArray(F);

pub fn initElemArray(outer_alloc: std.mem.Allocator, dims: [3]usize) !Array {
    const plane_len = try std.math.mul(usize, dims[1], dims[2]);
    const len = try std.math.mul(usize, dims[0], plane_len);
    const slice = try outer_alloc.alloc(F, len);
    errdefer outer_alloc.free(slice);
    if (len != 0) return Array.init(outer_alloc, slice, &dims);

    // Lagomath's constructor expects nonempty dimensions. Preserve the shape of
    // an empty output selection and keep its metadata owned by the caller.
    const dims_mem = try outer_alloc.dupe(usize, &dims);
    errdefer outer_alloc.free(dims_mem);
    return .{
        .slice = slice,
        .dims = dims_mem,
        .strides = try outer_alloc.dupe(usize, &.{ plane_len, dims[2], 1 }),
    };
}
