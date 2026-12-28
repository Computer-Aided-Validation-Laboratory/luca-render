// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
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
const Vec3F = buildconfig.Vec3F;
const fieldtypes = @import("fieldtypes.zig");
const normals = @import("normals.zig");
const shadertypes = @import("shadertypes.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

/// Supported finite element topologies.
/// The selected type determines the expected number and ordering of nodes
/// in each connectivity row.
pub const MeshType = enum(u8) {
    /// Three-node linear triangle.
    tri3 = 0,
    /// Three-node linear triangle (optimised rasteriser variant alias).
    tri3opt = 1,
    /// Six-node quadratic triangle.
    tri6 = 2,
    /// Four-node bilinear quadrilateral.
    quad4 = 4,
    /// Eight-node serendipity quadrilateral.
    quad8 = 5,
    /// Nine-node biquadratic quadrilateral with a centre node.
    quad9 = 6,

    pub inline fn getNodesNum(self: MeshType) usize {
        return switch (self) {
            .tri3, .tri3opt => 3,
            .tri6 => 6,
            .quad4 => 4,
            .quad8 => 8,
            .quad9 => 9,
        };
    }

    pub inline fn isCurved(self: MeshType) bool {
        return switch (self) {
            .tri6, .quad8, .quad9 => true,
            .tri3, .tri3opt, .quad4 => false,
        };
    }

    pub fn fromNodesPerElem(nodes_per_elem: usize) !MeshType {
        return switch (nodes_per_elem) {
            3 => .tri3,
            4 => .quad4,
            6 => .tri6,
            8 => .quad8,
            9 => .quad9,
            else => error.UnsupportedElementType,
        };
    }
};

/// Row-major node positions of shape `[node][3]`, with `x`, `y`, then `z`.
pub const Coords = struct {
    mat: lagomath.MatView(F),
    mem: []F,

    const Self: type = @This();

    pub fn init(mem: []F, coords_num: usize) Self {
        std.debug.assert(mem.len == coords_num * 3);
        const mat_coords = lagomath.MatView(F).init(mem, coords_num, 3);

        return .{
            .mat = mat_coords,
            .mem = mem,
        };
    }

    pub fn initAlloc(outer_alloc: std.mem.Allocator, coords_num: usize) !Self {
        const mat_mem = try outer_alloc.alloc(F, coords_num * 3);

        return init(mat_mem, coords_num);
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.mem);
    }

    pub fn getNodesNum(self: *const Self) usize {
        return self.mat.rows_num;
    }

    pub inline fn x(self: *const Self, ind: usize) F {
        return self.mat.get(ind, 0);
    }

    pub inline fn y(self: *const Self, ind: usize) F {
        return self.mat.get(ind, 1);
    }

    pub inline fn z(self: *const Self, ind: usize) F {
        return self.mat.get(ind, 2);
    }

    pub fn getVecSlice(self: *const Self, ind: usize) []F {
        return self.mat.getSlice(ind);
    }

    pub fn getVec3(self: *const Coords, ind: usize) Vec3F {
        const vec_slice = self.mat.getSlice(ind);
        return Vec3F.initSlice(vec_slice);
    }
};

/// Borrowed, packed element-local indices for an attribute.
pub const IndexTable = struct {
    slice: []const usize,
    rows_num: usize,
    cols_num: usize,

    pub fn init(slice: []const usize, rows_num: usize, cols_num: usize) IndexTable {
        return .{ .slice = slice, .rows_num = rows_num, .cols_num = cols_num };
    }

    pub fn getSlice(self: IndexTable, row: usize) []const usize {
        return self.slice[row * self.cols_num ..][0..self.cols_num];
    }
};

pub fn checkIndexShape(table: IndexTable, geom: *const Connect) bool {
    const rows = geom.getElemsNum();
    const cols = geom.getNodesPerElem();
    const len = std.math.mul(usize, rows, cols) catch return false;
    return table.rows_num == rows and table.cols_num == cols and table.slice.len == len;
}

/// Row-major connectivity of shape `[element][local_node]`. Entries are
/// zero-based indices into `Coords`, in the mesh type's local node order.
pub const Connect = struct {
    table: lagomath.MatView(usize),
    table_mem: []usize,

    const Self: type = @This();

    pub fn init(mem: []usize, elems_num: usize, nodes_per_elem: usize) Self {
        std.debug.assert(mem.len == elems_num * nodes_per_elem);
        const mat_table = lagomath.MatView(usize).init(mem, elems_num, nodes_per_elem);

        return .{
            .table = mat_table,
            .table_mem = mem,
        };
    }

    pub fn initAlloc(
        outer_alloc: std.mem.Allocator,
        elems_num: usize,
        nodes_per_elem: usize,
    ) !Self {
        const mat_mem = try outer_alloc.alloc(usize, elems_num * nodes_per_elem);

        return init(mat_mem, elems_num, nodes_per_elem);
    }

    pub inline fn getElemsNum(self: Self) usize {
        return self.table.rows_num;
    }

    pub inline fn getNodesPerElem(self: Self) usize {
        return self.table.cols_num;
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        outer_alloc.free(self.table_mem);
    }

    pub fn getElem(self: *const Self, elem_num: usize) []usize {
        const ind_start: usize = elem_num * self.getNodesPerElem();
        const ind_end: usize = ind_start + self.getNodesPerElem();
        return self.table_mem[ind_start..ind_end];
    }
};

const NormalInput = normals.NormalInput;

/// Mesh topology, reference coordinates, optional frame displacements, and shader inputs.
/// Displacements and nodal fields follow the reference node order.
pub const MeshInput = struct {
    mesh_type: MeshType,
    normals: NormalInput = .exact,
    /// Optional uniform edge subdivision count into linear `.tri3` elements
    /// performed once during static mesh preprocessing (`null` = render native
    /// element, `n >= 1` = divide each edge into `n` segments; `0` is invalid).
    subtess_divs: ?u8 = null,
    coords: Coords,
    connect: Connect,
    /// A `Field` with three displacement components in `x`, `y`, `z` order.
    disp: ?fieldtypes.Field,
    shaders: shadertypes.MeshShaderSetInput,
};

pub fn ElemNodeCoords(comptime N: usize) type {
    return struct {
        x: [N]F,
        y: [N]F,
        z: [N]F,
    };
}

pub fn gatherElemNodeCoords(
    comptime N: usize,
    coords_nodes: *const Coords,
    connect: *const Connect,
    elem_idx: usize,
) ElemNodeCoords(N) {
    const elem_nodes = connect.getElem(elem_idx);
    var coords_elem: ElemNodeCoords(N) = undefined;
    for (0..N) |nn| {
        const node_idx = elem_nodes[nn];
        coords_elem.x[nn] = coords_nodes.x(node_idx);
        coords_elem.y[nn] = coords_nodes.y(node_idx);
        coords_elem.z[nn] = coords_nodes.z(node_idx);
    }
    return coords_elem;
}

test "MeshType.isCurved" {
    try std.testing.expect(!MeshType.tri3.isCurved());
    try std.testing.expect(!MeshType.tri3opt.isCurved());
    try std.testing.expect(!MeshType.quad4.isCurved());
    try std.testing.expect(MeshType.tri6.isCurved());
    try std.testing.expect(MeshType.quad8.isCurved());
    try std.testing.expect(MeshType.quad9.isCurved());
}
