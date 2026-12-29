// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const attributeops = @import("attributeops.zig");
const std = @import("std");
const lm = @import("lagomath");
const F = @import("buildconfig.zig").F;
const meshtypes = @import("meshtypes.zig");
const Connect = meshtypes.Connect;

const IndexTable = meshtypes.IndexTable;
const Array = lm.NDArray(F);

pub const UVInput = union(enum) {
    nodal: Array, // [geometry_node][2]
    elemental: Array, // [element][local_node][2]
    indexed: struct {
        values: Array, // [uv_index][2]
        connect: IndexTable, // [element][local_node]
    },
};

pub const UVError = error{ InvalidUvDimensions, InvalidUvIndex, NonFiniteUvs };

pub fn validate(input: UVInput, geom: *const Connect, coords_num: usize) UVError!void {
    return validateInput(input, geom, coords_num, true);
}

pub fn validateLayout(input: UVInput, geom: *const Connect, coords_num: usize) UVError!void {
    return validateInput(input, geom, coords_num, false);
}

fn validateInput(input: UVInput, geom: *const Connect, coords_num: usize, comptime scan_values: bool) UVError!void {
    switch (input) {
        .nodal => |array| try validateArray(array, &.{ coords_num, 2 }, scan_values),
        .elemental => |array| try validateArray(array, &.{ geom.getElemsNum(), geom.getNodesPerElem(), 2 }, scan_values),
        .indexed => |indexed| {
            if (indexed.values.dims.len != 2 or !meshtypes.checkIndexShape(indexed.connect, geom))
                return error.InvalidUvDimensions;
            const count = indexed.values.dims[0];
            try validateArray(indexed.values, &.{ count, 2 }, scan_values);
            for (indexed.connect.slice) |idx| {
                if (idx >= count) return error.InvalidUvIndex;
            }
        },
    }
}

fn validateArray(array: Array, dims: []const usize, comptime scan_values: bool) UVError!void {
    if (!std.mem.eql(usize, array.dims, dims) or array.strides.len != dims.len)
        return error.InvalidUvDimensions;
    for (dims) |dim| {
        if (dim == 0) return;
    }
    var last: usize = 0;
    for (dims, array.strides) |dim, stride| {
        const offset = std.math.mul(usize, dim - 1, stride) catch return error.InvalidUvDimensions;
        last = std.math.add(usize, last, offset) catch return error.InvalidUvDimensions;
    }
    if (last >= array.slice.len) return error.InvalidUvDimensions;

    if (!scan_values) return;

    const elems = if (dims.len == 3) dims[0] else 1;
    const nodes = dims[dims.len - 2];
    const elem_stride = if (dims.len == 3) array.strides[0] else 0;
    const node_stride = array.strides[dims.len - 2];
    const uv_stride = array.strides[dims.len - 1];
    for (0..elems) |ee| {
        for (0..nodes) |nn| {
            const base = ee * elem_stride + nn * node_stride;
            if (!std.math.isFinite(array.slice[base]) or
                !std.math.isFinite(array.slice[base + uv_stride])) return error.NonFiniteUvs;
        }
    }
}

/// Read validated UVs using a layout selected outside the element loop.
pub fn getLocal(
    comptime layout: std.meta.Tag(UVInput),
    data: anytype,
    elem: usize,
    local_node: usize,
    geom_node: usize,
) [2]F {
    return switch (layout) {
        .nodal => .{ data.get(&.{ geom_node, 0 }), data.get(&.{ geom_node, 1 }) },
        .elemental => .{ data.get(&.{ elem, local_node, 0 }), data.get(&.{ elem, local_node, 1 }) },
        .indexed => blk: {
            const idx = data.connect.getSlice(elem)[local_node];
            break :blk .{ data.values.get(&.{ idx, 0 }), data.values.get(&.{ idx, 1 }) };
        },
    };
}

/// Allocate component-major UVs [element][2][local_node] from validated mesh topology.
pub fn createUVStaticFromInput(
    outer_alloc: std.mem.Allocator,
    input: UVInput,
    geom: *const Connect,
    coords_num: usize,
) !Array {
    std.debug.assert(blk: {
        validateLayout(input, geom, coords_num) catch break :blk false;
        break :blk true;
    });
    const elems = geom.getElemsNum();
    const nodes = geom.getNodesPerElem();
    const out = try attributeops.initElemArray(outer_alloc, .{ elems, 2, nodes });
    const slice = out.slice;
    switch (input) {
        inline else => |data, layout| {
            for (0..elems) |ee| {
                const geom_nodes = geom.getElem(ee);
                const base = out.planeBase(ee);
                for (geom_nodes, 0..) |node, nn| {
                    const uv = getLocal(layout, data, ee, nn, node);
                    slice[base + nn] = uv[0];
                    slice[base + nodes + nn] = uv[1];
                }
            }
        },
    }
    return out;
}

test "strided and indexed UVs gather into component-major rows" {
    const alloc = std.testing.allocator;
    var indices = [_]usize{ 0, 1, 2, 2, 1, 3 };
    const geom = Connect.init(&indices, 2, 3);
    const pad = std.math.nan(F);
    var data = [_]F{ 0, pad, 1, 2, pad, 3, 4, pad, 5, 6, pad, 7 };
    var dims = [_]usize{ 4, 2 };
    var strides = [_]usize{ 3, 2 };
    const values: Array = .{ .slice = &data, .dims = &dims, .strides = &strides };
    const nodal = try createUVStaticFromInput(alloc, .{ .nodal = values }, &geom, 4);
    defer {
        alloc.free(nodal.slice);
        nodal.deinit(alloc);
    }
    try std.testing.expectEqualSlices(F, &.{ 0, 2, 4, 1, 3, 5, 4, 2, 6, 5, 3, 7 }, nodal.slice);

    var uv_ids = [_]usize{ 0, 1, 2, 1, 1, 3 };
    const indexed: UVInput = .{ .indexed = .{ .values = values, .connect = IndexTable.init(&uv_ids, 2, 3) } };
    const prepared = try createUVStaticFromInput(alloc, indexed, &geom, 4);
    defer {
        alloc.free(prepared.slice);
        prepared.deinit(alloc);
    }
    try std.testing.expectEqualSlices(F, &.{ 0, 2, 4, 1, 3, 5, 2, 2, 6, 3, 3, 7 }, prepared.slice);
    uv_ids[4] = 4;
    try std.testing.expectError(
        error.InvalidUvIndex,
        validate(indexed, &geom, 4),
    );
    strides[0] = std.math.maxInt(usize);
    try std.testing.expectError(
        error.InvalidUvDimensions,
        validate(.{ .nodal = values }, &geom, 4),
    );
}

test "empty geometry retains component-major UV shape" {
    const alloc = std.testing.allocator;
    var conn_mem: [0]usize = .{};
    var uv_mem: [0]F = .{};
    var dims = [_]usize{ 0, 2 };
    var strides = [_]usize{ 2, 1 };
    const geom = Connect.init(&conn_mem, 0, 4);
    const values: Array = .{ .slice = &uv_mem, .dims = &dims, .strides = &strides };
    const prepared = try createUVStaticFromInput(alloc, .{ .nodal = values }, &geom, 0);
    defer {
        alloc.free(prepared.slice);
        prepared.deinit(alloc);
    }
    try std.testing.expectEqualSlices(usize, &.{ 0, 2, 4 }, prepared.dims);
    try std.testing.expectEqual(@as(usize, 0), prepared.slice.len);
}
