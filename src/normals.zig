// --------------------------------------------------------------------------------------
// Riley: A High Performance Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
// --------------------------------------------------------------------------------------
const meshtypes = @import("meshtypes.zig");
const lagomath = @import("lagomath");
const attributeops = @import("attributeops.zig");
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const tol = buildconfig.config.tol;
const shapefun = @import("shapefun.zig");
const parachunkexec = @import("parachunkexec.zig");

/// How surface normals are prepared for mesh shading.
pub const NormalType = enum {
    /// Do not prepare surface normals.
    none,
    /// Compute normals separately at each element's nodes.
    exact,
    /// Sum area-weighted contributions from incident elements at each node, then normalise.
    avg,
    /// Sum interior-angle-weighted (Thuermer-Wuethrich) contributions at each node, then normalise.
    angle_avg,

    pub inline fn needsNodeAccumulation(self: NormalType) bool {
        return self == .avg or self == .angle_avg;
    }
};

/// One smoothing-group ID per element-local node. A group may refer to only one geometry node.
pub const NormalConnect = struct {
    connect: meshtypes.IndexTable,
    groups_num: usize,
};

/// A null topology for either averaged mode uses geometry node IDs as smoothing groups.
pub const NormalInput = union(NormalType) {
    none,
    exact,
    avg: ?NormalConnect,
    angle_avg: ?NormalConnect,
};

const NormalAvgStatic = struct {
    connect: meshtypes.IndexTable,
    groups_num: usize,
};

pub const NormalStatic = union(NormalType) {
    none,
    exact,
    avg: NormalAvgStatic,
    angle_avg: NormalAvgStatic,
};

/// Validate explicit smoothing membership once. The returned topology borrows the input
/// table or the geometry connectivity. The scratch allocator backs validation only.
pub fn createNormalStaticFromInput(
    local_alloc: std.mem.Allocator,
    input: NormalInput,
    geom: *const meshtypes.Connect,
) !NormalStatic {
    return switch (input) {
        .none => .none,
        .exact => .exact,
        inline .avg, .angle_avg => |groups, mode| blk: {
            const geometry = meshtypes.IndexTable.init(
                geom.table_mem,
                geom.getElemsNum(),
                geom.getNodesPerElem(),
            );
            const topology = if (groups) |explicit| topo: {
                if (!meshtypes.checkIndexShape(explicit.connect, geom))
                    return error.InvalidNormalConnectivityDimensions;
                const group_nodes = try local_alloc.alloc(?usize, explicit.groups_num);
                defer local_alloc.free(group_nodes);
                @memset(group_nodes, null);
                for (explicit.connect.slice, geometry.slice) |group, node| {
                    if (group >= group_nodes.len) return error.InvalidNormalGroupIndex;
                    if (group_nodes[group]) |previous| {
                        if (previous != node) return error.NormalGroupSpansGeometryNodes;
                    } else {
                        group_nodes[group] = node;
                    }
                }
                break :topo NormalAvgStatic{
                    .connect = explicit.connect,
                    .groups_num = explicit.groups_num,
                };
            } else NormalAvgStatic{
                .connect = geometry,
                .groups_num = getConnectNodesNum(geom),
            };
            break :blk @unionInit(NormalStatic, @tagName(mode), topology);
        },
    };
}

// --------------------------------------------------------------------------------------
// Public Entry-Point Func
// --------------------------------------------------------------------------------------

pub fn calcElemNodeNormal(
    comptime N: usize,
    nodal_derivs: shapefun.NodalDerivs,
    sx: []const F,
    sy: []const F,
    sz: []const F,
    node_idx: usize,
) [3]F {
    var dx_dxi: F = 0;
    var dx_deta: F = 0;
    var dy_dxi: F = 0;
    var dy_deta: F = 0;
    var dz_dxi: F = 0;
    var dz_deta: F = 0;

    for (0..N) |nn| {
        const du = nodal_derivs.dNu[node_idx][nn];
        const dv = nodal_derivs.dNv[node_idx][nn];
        dx_dxi += du * sx[nn];
        dx_deta += dv * sx[nn];
        dy_dxi += du * sy[nn];
        dy_deta += dv * sy[nn];
        dz_dxi += du * sz[nn];
        dz_deta += dv * sz[nn];
    }

    return .{
        dy_dxi * dz_deta - dz_dxi * dy_deta,
        dz_dxi * dx_deta - dx_dxi * dz_deta,
        dx_dxi * dy_deta - dy_dxi * dx_deta,
    };
}

pub fn normaliseNormal(normal_vec: *[3]F) void {
    const nx = normal_vec[0];
    const ny = normal_vec[1];
    const nz = normal_vec[2];
    const magnitude = @sqrt(nx * nx + ny * ny + nz * nz);

    if (magnitude > tol.normals.normalise_magnitude) {
        normal_vec[0] = nx / magnitude;
        normal_vec[1] = ny / magnitude;
        normal_vec[2] = nz / magnitude;
    }
}

fn writePrepNormal(
    prep_normals: *lagomath.NDArray(F),
    pp: usize,
    nn: usize,
    normal_vec: [3]F,
) void {
    const elem_base = prep_normals.planeBase(pp);
    const field_stride = prep_normals.strides[1];
    prep_normals.slice[elem_base + 0 * field_stride + nn] = normal_vec[0];
    prep_normals.slice[elem_base + 1 * field_stride + nn] = normal_vec[1];
    prep_normals.slice[elem_base + 2 * field_stride + nn] = normal_vec[2];
}

//------------------------------------------------------------------------------------------
// Serial Normal Calculation Implementations
//------------------------------------------------------------------------------------------

pub fn calcVisExactNormals(
    comptime N: usize,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    prep_normals: *lagomath.NDArray(F),
) void {
    const nodal_derivs = comptime shapefun.getNodalDerivs(N);

    for (vis_orig_elem_inds, 0..) |orig_ee, pp| {
        const coords_elem = meshtypes.gatherElemNodeCoords(
            N,
            coords_nodes,
            connect,
            orig_ee,
        );
        for (0..N) |nn| {
            var normal_vec = calcElemNodeNormal(
                N,
                nodal_derivs,
                &coords_elem.x,
                &coords_elem.y,
                &coords_elem.z,
                nn,
            );
            normaliseNormal(&normal_vec);
            writePrepNormal(prep_normals, pp, nn, normal_vec);
        }
    }
}

pub fn prepVisNormals(
    comptime MT: meshtypes.MeshType,
    allocator: std.mem.Allocator,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    normal_static: NormalStatic,
) !lagomath.MappedNDArray(F) {
    const N = comptime MT.getNodesNum();
    var prep = try initIdentityMappedNormals(N, allocator, vis_orig_elem_inds.len);
    errdefer {
        allocator.free(prep.array.slice);
        prep.deinit(allocator);
    }
    try prepNormalsInto(MT, allocator, coords_nodes, connect, vis_orig_elem_inds, normal_static, &prep.array);
    return prep;
}

/// Write normals in the requested element order to a caller-owned
/// [selected_element][3][local_node] array. IDs must be valid for the mesh.
pub fn prepNormalsInto(
    comptime MT: meshtypes.MeshType,
    local_alloc: std.mem.Allocator,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    orig_elem_inds: []const usize,
    normal_static: NormalStatic,
    dest: *lagomath.NDArray(F),
) !void {
    if (orig_elem_inds.len == 0) return;
    switch (normal_static) {
        .none => unreachable,
        .exact => calcVisExactNormals(MT.getNodesNum(), coords_nodes, connect, orig_elem_inds, dest),
        inline .avg, .angle_avg => |groups, mode| {
            const len = try std.math.mul(usize, groups.groups_num, 3);
            const accum = try local_alloc.alloc(F, len);
            defer local_alloc.free(accum);
            @memset(accum, 0.0);
            const accumulate = if (mode == .avg)
                accumAvgNodeNormalsRange
            else
                accumAngleAvgNodeNormalsRange;
            accumulate(MT, coords_nodes, connect, groups.connect, accum, 0, connect.getElemsNum());
            writeVisAvgNormalsRange(
                MT,
                groups.connect,
                orig_elem_inds,
                accum,
                dest,
                0,
                orig_elem_inds.len,
            );
        },
    }
}

//------------------------------------------------------------------------------------------
// Threaded Normal Calculation Stages
//------------------------------------------------------------------------------------------

pub fn prepVisExactNormalsRange(
    comptime MT: meshtypes.MeshType,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    prep_normals: *lagomath.NDArray(F),
    vis_start: usize,
    vis_end: usize,
) void {
    const N = comptime MT.getNodesNum();
    const nodal_derivs = comptime shapefun.getNodalDerivs(N);

    for (vis_start..vis_end) |pp| {
        const orig_ee = vis_orig_elem_inds[pp];
        const coords_elem = meshtypes.gatherElemNodeCoords(
            N,
            coords_nodes,
            connect,
            orig_ee,
        );
        for (0..N) |nn| {
            var normal_vec = calcElemNodeNormal(
                N,
                nodal_derivs,
                &coords_elem.x,
                &coords_elem.y,
                &coords_elem.z,
                nn,
            );
            normaliseNormal(&normal_vec);
            writePrepNormal(prep_normals, pp, nn, normal_vec);
        }
    }
}

pub fn accumAvgNodeNormalsRange(
    comptime MT: meshtypes.MeshType,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    groups: meshtypes.IndexTable,
    node_normals: []F,
    elem_start: usize,
    elem_end: usize,
) void {
    const N = comptime MT.getNodesNum();
    const nodal_derivs = comptime shapefun.getNodalDerivs(N);

    for (elem_start..elem_end) |ee| {
        const coords_elem = meshtypes.gatherElemNodeCoords(
            N,
            coords_nodes,
            connect,
            ee,
        );
        const group_inds = groups.getSlice(ee);

        for (0..N) |nn| {
            const normal_vec = calcElemNodeNormal(
                N,
                nodal_derivs,
                &coords_elem.x,
                &coords_elem.y,
                &coords_elem.z,
                nn,
            );
            const node_idx = group_inds[nn];
            node_normals[node_idx * 3 + 0] += normal_vec[0];
            node_normals[node_idx * 3 + 1] += normal_vec[1];
            node_normals[node_idx * 3 + 2] += normal_vec[2];
        }
    }
}

pub fn accumAngleAvgNodeNormalsRange(
    comptime MT: meshtypes.MeshType,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    groups: meshtypes.IndexTable,
    node_normals: []F,
    elem_start: usize,
    elem_end: usize,
) void {
    accumAngleAvgNodeNormalsRangeN(
        comptime MT.getNodesNum(),
        coords_nodes,
        connect,
        groups,
        node_normals,
        elem_start,
        elem_end,
    );
}

fn accumAngleAvgNodeNormalsRangeN(
    comptime N: usize,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    groups: meshtypes.IndexTable,
    node_normals: []F,
    elem_start: usize,
    elem_end: usize,
) void {
    const is_tri = (N == 3 or N == 6);
    const num_corners: usize = if (is_tri) 3 else 4;
    const prev_corners = if (is_tri)
        [4]usize{ 2, 0, 1, 0 }
    else
        [4]usize{ 3, 0, 1, 2 };
    const next_corners = if (is_tri)
        [4]usize{ 1, 2, 0, 0 }
    else
        [4]usize{ 1, 2, 3, 0 };
    const eps: F = if (F == f32) 1e-18 else 1e-30;

    for (elem_start..elem_end) |ee| {
        const coords_elem = meshtypes.gatherElemNodeCoords(
            N,
            coords_nodes,
            connect,
            ee,
        );
        const group_inds = groups.getSlice(ee);

        var corner_contribs: [4][3]F = @splat(.{ 0.0, 0.0, 0.0 });
        inline for (0..num_corners) |cc| {
            const prev_idx = prev_corners[cc];
            const next_idx = next_corners[cc];

            const e1x = coords_elem.x[next_idx] - coords_elem.x[cc];
            const e1y = coords_elem.y[next_idx] - coords_elem.y[cc];
            const e1z = coords_elem.z[next_idx] - coords_elem.z[cc];

            const e2x = coords_elem.x[prev_idx] - coords_elem.x[cc];
            const e2y = coords_elem.y[prev_idx] - coords_elem.y[cc];
            const e2z = coords_elem.z[prev_idx] - coords_elem.z[cc];

            const nx = e1y * e2z - e1z * e2y;
            const ny = e1z * e2x - e1x * e2z;
            const nz = e1x * e2y - e1y * e2x;

            const n_len = @sqrt(nx * nx + ny * ny + nz * nz);
            const e1_len = @sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
            const e2_len = @sqrt(e2x * e2x + e2y * e2y + e2z * e2z);

            if (n_len > eps and e1_len > eps and e2_len > eps) {
                const dot_val = e1x * e2x + e1y * e2y + e1z * e2z;
                const angle = std.math.atan2(n_len, dot_val);
                const scale = angle / n_len;
                corner_contribs[cc] = .{ nx * scale, ny * scale, nz * scale };
            }

            const node_idx = group_inds[cc];
            node_normals[node_idx * 3 + 0] += corner_contribs[cc][0];
            node_normals[node_idx * 3 + 1] += corner_contribs[cc][1];
            node_normals[node_idx * 3 + 2] += corner_contribs[cc][2];
        }

        if (comptime N == 6) {
            const tri_mids = [3][3]usize{
                .{ 3, 0, 1 },
                .{ 4, 1, 2 },
                .{ 5, 2, 0 },
            };
            inline for (tri_mids) |mid| {
                const node_idx = group_inds[mid[0]];
                const ca = corner_contribs[mid[1]];
                const cb = corner_contribs[mid[2]];
                node_normals[node_idx * 3 + 0] += 0.5 * (ca[0] + cb[0]);
                node_normals[node_idx * 3 + 1] += 0.5 * (ca[1] + cb[1]);
                node_normals[node_idx * 3 + 2] += 0.5 * (ca[2] + cb[2]);
            }
        } else if (comptime N == 8 or N == 9) {
            const quad_mids = [4][3]usize{
                .{ 4, 0, 1 },
                .{ 5, 1, 2 },
                .{ 6, 2, 3 },
                .{ 7, 3, 0 },
            };
            inline for (quad_mids) |mid| {
                const node_idx = group_inds[mid[0]];
                const ca = corner_contribs[mid[1]];
                const cb = corner_contribs[mid[2]];
                node_normals[node_idx * 3 + 0] += 0.5 * (ca[0] + cb[0]);
                node_normals[node_idx * 3 + 1] += 0.5 * (ca[1] + cb[1]);
                node_normals[node_idx * 3 + 2] += 0.5 * (ca[2] + cb[2]);
            }
            if (comptime N == 9) {
                const center_idx = group_inds[8];
                node_normals[center_idx * 3 + 0] += 0.25 * (corner_contribs[0][0] +
                    corner_contribs[1][0] + corner_contribs[2][0] + corner_contribs[3][0]);
                node_normals[center_idx * 3 + 1] += 0.25 * (corner_contribs[0][1] +
                    corner_contribs[1][1] + corner_contribs[2][1] + corner_contribs[3][1]);
                node_normals[center_idx * 3 + 2] += 0.25 * (corner_contribs[0][2] +
                    corner_contribs[1][2] + corner_contribs[2][2] + corner_contribs[3][2]);
            }
        }
    }
}

pub fn writeVisAvgNormalsRange(
    comptime MT: meshtypes.MeshType,
    groups: meshtypes.IndexTable,
    vis_orig_elem_inds: []const usize,
    node_normals: []const F,
    prep_normals: *lagomath.NDArray(F),
    vis_start: usize,
    vis_end: usize,
) void {
    const N = comptime MT.getNodesNum();
    for (vis_start..vis_end) |pp| {
        const group_inds = groups.getSlice(vis_orig_elem_inds[pp]);
        for (0..N) |nn| {
            const node_idx = group_inds[nn];
            var normal_vec = [3]F{
                node_normals[node_idx * 3 + 0],
                node_normals[node_idx * 3 + 1],
                node_normals[node_idx * 3 + 2],
            };
            normaliseNormal(&normal_vec);
            writePrepNormal(prep_normals, pp, nn, normal_vec);
        }
    }
}

pub fn NormalStages(comptime MT: meshtypes.MeshType) type {
    return struct {
        const ExactNormalsStage = struct {
            coords_nodes: *const meshtypes.Coords,
            connect: *const meshtypes.Connect,
            vis_orig_elem_inds: []const usize,
            prep_normals: *lagomath.NDArray(F),
        };

        pub fn runPrepVisExactNormals(
            ctx_ptr: *anyopaque,
            chunk_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            _ = chunk_idx;
            const stage: *ExactNormalsStage = @ptrCast(@alignCast(ctx_ptr));
            prepVisExactNormalsRange(
                MT,
                stage.coords_nodes,
                stage.connect,
                stage.vis_orig_elem_inds,
                stage.prep_normals,
                range_start,
                range_end,
            );
        }

        const AccumAvgNormalsStage = struct {
            coords_nodes: *const meshtypes.Coords,
            connect: *const meshtypes.Connect,
            groups: meshtypes.IndexTable,
            chunk_node_normals: []F,
            node_normals_stride: usize,
        };

        pub fn runAccumAvgNormals(
            ctx_ptr: *anyopaque,
            chunk_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            const stage: *AccumAvgNormalsStage = @ptrCast(@alignCast(ctx_ptr));
            const accum_start = chunk_idx * stage.node_normals_stride;
            const accum_end = accum_start + stage.node_normals_stride;
            accumAvgNodeNormalsRange(
                MT,
                stage.coords_nodes,
                stage.connect,
                stage.groups,
                stage.chunk_node_normals[accum_start..accum_end],
                range_start,
                range_end,
            );
        }

        pub fn runAccumAngleAvgNormals(
            ctx_ptr: *anyopaque,
            chunk_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            const stage: *AccumAvgNormalsStage = @ptrCast(@alignCast(ctx_ptr));
            const accum_start = chunk_idx * stage.node_normals_stride;
            const accum_end = accum_start + stage.node_normals_stride;
            accumAngleAvgNodeNormalsRange(
                MT,
                stage.coords_nodes,
                stage.connect,
                stage.groups,
                stage.chunk_node_normals[accum_start..accum_end],
                range_start,
                range_end,
            );
        }

        const WriteVisAvgNormalsStage = struct {
            groups: meshtypes.IndexTable,
            vis_orig_elem_inds: []const usize,
            node_normals: []const F,
            prep_normals: *lagomath.NDArray(F),
        };

        pub fn runWriteVisAvgNormals(
            ctx_ptr: *anyopaque,
            chunk_idx: usize,
            range_start: usize,
            range_end: usize,
        ) void {
            _ = chunk_idx;
            const stage: *WriteVisAvgNormalsStage = @ptrCast(@alignCast(ctx_ptr));
            writeVisAvgNormalsRange(
                MT,
                stage.groups,
                stage.vis_orig_elem_inds,
                stage.node_normals,
                stage.prep_normals,
                range_start,
                range_end,
            );
        }
    };
}

//------------------------------------------------------------------------------------------
// Pipeline Integration Helpers
//------------------------------------------------------------------------------------------

pub fn prepVisNormalsThreaded(
    comptime MT: meshtypes.MeshType,
    allocator: std.mem.Allocator,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    normal_static: NormalStatic,
    chunk_exec: *parachunkexec.ParaChunkExecutor,
    elem_chunk_size: usize,
    vis_chunk_size: usize,
) !lagomath.MappedNDArray(F) {
    return try prepVisNormalsThreadedN(
        comptime MT.getNodesNum(),
        MT,
        allocator,
        coords_nodes,
        connect,
        vis_orig_elem_inds,
        normal_static,
        chunk_exec,
        elem_chunk_size,
        vis_chunk_size,
    );
}

pub fn prepVisNormalsThreadedN(
    comptime N: usize,
    comptime MT: meshtypes.MeshType,
    allocator: std.mem.Allocator,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    normal_static: NormalStatic,
    chunk_exec: *parachunkexec.ParaChunkExecutor,
    elem_chunk_size: usize,
    vis_chunk_size: usize,
) !lagomath.MappedNDArray(F) {
    var prep_normals = try initIdentityMappedNormals(
        N,
        allocator,
        vis_orig_elem_inds.len,
    );

    errdefer {
        allocator.free(prep_normals.array.slice);
        prep_normals.deinit(allocator);
    }
    if (vis_orig_elem_inds.len == 0) return prep_normals;

    const Stages = NormalStages(MT);

    switch (normal_static) {
        .none => unreachable,
        .exact => {
            var exact_stage = Stages.ExactNormalsStage{
                .coords_nodes = coords_nodes,
                .connect = connect,
                .vis_orig_elem_inds = vis_orig_elem_inds,
                .prep_normals = &prep_normals.array,
            };
            parachunkexec.runStaticRange(
                chunk_exec,
                &exact_stage,
                Stages.runPrepVisExactNormals,
                vis_orig_elem_inds.len,
                vis_chunk_size,
            );
        },
        .avg, .angle_avg => |groups| {
            const elem_chunks_num = parachunkexec.getStaticPartitionsNum(
                chunk_exec,
                connect.getElemsNum(),
                elem_chunk_size,
            );
            const node_normals_stride = try std.math.mul(usize, groups.groups_num, 3);
            const chunk_node_normals = try allocator.alloc(
                F,
                try std.math.mul(usize, elem_chunks_num, node_normals_stride),
            );
            defer allocator.free(chunk_node_normals);
            @memset(chunk_node_normals, 0.0);

            var accum_stage = Stages.AccumAvgNormalsStage{
                .coords_nodes = coords_nodes,
                .connect = connect,
                .groups = groups.connect,
                .chunk_node_normals = chunk_node_normals,
                .node_normals_stride = node_normals_stride,
            };
            const accum_fn: parachunkexec.RangeFn = if (normal_static == .angle_avg)
                Stages.runAccumAngleAvgNormals
            else
                Stages.runAccumAvgNormals;
            parachunkexec.runStaticRange(
                chunk_exec,
                &accum_stage,
                accum_fn,
                connect.getElemsNum(),
                elem_chunk_size,
            );

            const node_normals = try allocator.alloc(F, node_normals_stride);
            defer allocator.free(node_normals);
            @memset(node_normals, 0.0);

            for (0..elem_chunks_num) |cc| {
                const chunk_start = cc * node_normals_stride;
                const chunk_end = chunk_start + node_normals_stride;
                for (chunk_start..chunk_end) |ii| {
                    node_normals[ii - chunk_start] += chunk_node_normals[ii];
                }
            }

            var write_stage = Stages.WriteVisAvgNormalsStage{
                .groups = groups.connect,
                .vis_orig_elem_inds = vis_orig_elem_inds,
                .node_normals = node_normals,
                .prep_normals = &prep_normals.array,
            };
            parachunkexec.runStaticRange(
                chunk_exec,
                &write_stage,
                Stages.runWriteVisAvgNormals,
                vis_orig_elem_inds.len,
                vis_chunk_size,
            );
        },
    }

    return prep_normals;
}

pub fn getConnectNodesNum(connect: *const meshtypes.Connect) usize {
    if (connect.table_mem.len == 0) return 0;
    var max_node_idx: usize = 0;
    for (connect.table_mem) |node_idx| {
        max_node_idx = @max(max_node_idx, node_idx);
    }
    return max_node_idx + 1;
}

pub fn initIdentityMappedNormals(
    comptime N: usize,
    allocator: std.mem.Allocator,
    prep_count: usize,
) !lagomath.MappedNDArray(F) {
    const prep_normals = try attributeops.initElemArray(allocator, .{ prep_count, 3, N });
    errdefer {
        allocator.free(prep_normals.slice);
        prep_normals.deinit(allocator);
    }
    const map = try allocator.alloc(usize, prep_count);
    for (0..prep_count) |pp| {
        map[pp] = pp;
    }

    return .{
        .array = prep_normals,
        .map = map,
    };
}

test "angle_avg weights incident triangles by interior angle" {
    const allocator = std.testing.allocator;
    const tol_val: F = if (F == f32) 1e-5 else 1e-12;

    // Two right-ish triangles sharing vertex 0 at origin:
    // Tri 0 lies in XY plane (normal +Z) with 90-degree corner at node 0.
    // Tri 1 lies in XZ plane (normal -Y) with 45-degree corner at node 0.
    var coords_mem = [_]F{
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        1.0, 0.0, 1.0,
    };
    const coords = meshtypes.Coords.init(&coords_mem, 4);
    var conn_mem = [_]usize{
        0, 1, 2,
        0, 1, 3,
    };
    const connect = meshtypes.Connect.init(&conn_mem, 2, 3);
    const vis = [_]usize{ 0, 1 };

    var prep = try prepVisNormals(
        .tri3,
        allocator,
        &coords,
        &connect,
        &vis,
        try createNormalStaticFromInput(allocator, .{ .angle_avg = null }, &connect),
    );
    defer {
        allocator.free(prep.array.slice);
        prep.deinit(allocator);
    }

    // Expected at shared node 0: (0, -pi/4, pi/2) normalised -> (0, -1/sqrt(5), 2/sqrt(5)).
    const inv_sqrt5: F = 1.0 / @sqrt(@as(F, 5.0));
    const nx = prep.array.get(&[_]usize{ 0, 0, 0 });
    const ny = prep.array.get(&[_]usize{ 0, 1, 0 });
    const nz = prep.array.get(&[_]usize{ 0, 2, 0 });

    try std.testing.expectApproxEqAbs(@as(F, 0.0), nx, tol_val);
    try std.testing.expectApproxEqAbs(-inv_sqrt5, ny, tol_val);
    try std.testing.expectApproxEqAbs(2.0 * inv_sqrt5, nz, tol_val);
}

test "angle_avg handles quadratic elements (tri6, quad8, quad9)" {
    const allocator = std.testing.allocator;
    const tol_val: F = if (F == f32) 1e-5 else 1e-12;

    inline for (.{
        meshtypes.MeshType.tri6,
        meshtypes.MeshType.quad8,
        meshtypes.MeshType.quad9,
    }) |MT| {
        const N = comptime MT.getNodesNum();
        const ref_pts = shapefun.parentNodeCoords(N);
        var coords_mem: [N * 3]F = undefined;
        var conn_mem: [N]usize = undefined;
        for (0..N) |ii| {
            coords_mem[ii * 3 + 0] = ref_pts[ii][0];
            coords_mem[ii * 3 + 1] = ref_pts[ii][1];
            coords_mem[ii * 3 + 2] = 0.0;
            conn_mem[ii] = ii;
        }
        const coords = meshtypes.Coords.init(&coords_mem, N);
        const connect = meshtypes.Connect.init(&conn_mem, 1, N);
        const vis = [_]usize{0};

        var prep = try prepVisNormals(
            MT,
            allocator,
            &coords,
            &connect,
            &vis,
            try createNormalStaticFromInput(allocator, .{ .angle_avg = null }, &connect),
        );
        defer {
            allocator.free(prep.array.slice);
            prep.deinit(allocator);
        }

        for (0..N) |nn| {
            try std.testing.expectApproxEqAbs(
                @as(F, 0.0),
                prep.array.get(&[_]usize{ 0, 0, nn }),
                tol_val,
            );
            try std.testing.expectApproxEqAbs(
                @as(F, 0.0),
                prep.array.get(&[_]usize{ 0, 1, nn }),
                tol_val,
            );
            try std.testing.expectApproxEqAbs(
                @as(F, 1.0),
                prep.array.get(&[_]usize{ 0, 2, nn }),
                tol_val,
            );
        }
    }
}

test "angle_avg threaded matches serial and handles degenerate triangles" {
    const allocator = std.testing.allocator;
    const tol_val: F = if (F == f32) 1e-5 else 1e-12;

    try std.testing.expect(!NormalType.none.needsNodeAccumulation());
    try std.testing.expect(!NormalType.exact.needsNodeAccumulation());
    try std.testing.expect(NormalType.avg.needsNodeAccumulation());
    try std.testing.expect(NormalType.angle_avg.needsNodeAccumulation());

    // 2 valid triangles + 1 collapsed degenerate triangle (0, 0, 1).
    var coords_mem = [_]F{
        0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        1.0, 0.0, 1.0,
    };
    const coords = meshtypes.Coords.init(&coords_mem, 4);
    var conn_mem = [_]usize{
        0, 1, 2,
        0, 1, 3,
        0, 0, 1,
    };
    const connect = meshtypes.Connect.init(&conn_mem, 3, 3);
    const vis = [_]usize{ 0, 1, 2 };

    var serial = try prepVisNormals(
        .tri3,
        allocator,
        &coords,
        &connect,
        &vis,
        try createNormalStaticFromInput(allocator, .{ .angle_avg = null }, &connect),
    );
    defer {
        allocator.free(serial.array.slice);
        serial.deinit(allocator);
    }

    var chunk_exec = parachunkexec.ParaChunkExecutor.init(std.testing.io, 2);
    var threaded = try prepVisNormalsThreaded(
        .tri3,
        allocator,
        &coords,
        &connect,
        &vis,
        try createNormalStaticFromInput(allocator, .{ .angle_avg = null }, &connect),
        &chunk_exec,
        1,
        1,
    );
    defer {
        allocator.free(threaded.array.slice);
        threaded.deinit(allocator);
    }

    for (serial.array.slice, threaded.array.slice) |sv, tv| {
        try std.testing.expect(std.math.isFinite(sv));
        try std.testing.expectApproxEqAbs(sv, tv, tol_val);
    }
}

test "cube corner groups preserve axis normals and smooth across unselected faces" {
    const alloc = std.testing.allocator;
    var positions = [_]F{
        0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
        0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1,
    };
    var indices = [_]usize{
        0, 3, 2, 1, // -Z
        4, 5, 6, 7, // +Z
        0, 1, 5, 4, // -Y
        3, 7, 6, 2, // +Y
        0, 4, 7, 3, // -X
        1, 2, 6, 5, // +X
    };
    const expected = [_][3]F{
        .{ 0, 0, -1 }, .{ 0, 0, 1 },  .{ 0, -1, 0 },
        .{ 0, 1, 0 },  .{ -1, 0, 0 }, .{ 1, 0, 0 },
    };
    var groups: [24]usize = undefined;
    for (&groups, 0..) |*group, idx| group.* = idx;
    const geom = meshtypes.Connect.init(&indices, 6, 4);
    const coords = meshtypes.Coords.init(&positions, 8);
    const topology = NormalConnect{ .connect = meshtypes.IndexTable.init(&groups, 6, 4), .groups_num = groups.len };
    const vis = [_]usize{ 5, 4, 3, 2, 1, 0 };
    var executor = parachunkexec.ParaChunkExecutor.init(std.testing.io, 2);
    inline for (.{ .avg, .angle_avg }) |mode| {
        const hard = try createNormalStaticFromInput(alloc, @unionInit(NormalInput, @tagName(mode), topology), &geom);
        const prepared = try prepVisNormalsThreaded(.quad4, alloc, &coords, &geom, &vis, hard, &executor, 1, 1);
        defer {
            alloc.free(prepared.array.slice);
            prepared.deinit(alloc);
        }
        for (vis, 0..) |orig, row| {
            try std.testing.expectEqual(row, prepared.map[row]);
            for (0..4) |node| {
                for (0..3) |axis| {
                    try std.testing.expectEqual(expected[orig][axis], prepared.array.get(&.{ row, axis, node }));
                }
            }
        }

        const soft = try createNormalStaticFromInput(alloc, @unionInit(NormalInput, @tagName(mode), null), &geom);
        const visible_face = try prepVisNormals(.quad4, alloc, &coords, &geom, &.{0}, soft);
        defer {
            alloc.free(visible_face.array.slice);
            visible_face.deinit(alloc);
        }
        for (0..3) |axis| {
            try std.testing.expectApproxEqAbs(-1 / @sqrt(@as(F, 3)), visible_face.array.get(&.{ 0, axis, 0 }), 4 * std.math.floatEps(F));
        }
    }
}

test "explicit normal groups cannot join split geometry nodes" {
    var geometry = [_]usize{ 0, 1, 2, 3, 4, 5 };
    var ids = [_]usize{ 0, 1, 2, 0, 4, 5 };
    const geom = meshtypes.Connect.init(&geometry, 2, 3);
    const groups = NormalConnect{ .connect = meshtypes.IndexTable.init(&ids, 2, 3), .groups_num = 6 };
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.NormalGroupSpansGeometryNodes, createNormalStaticFromInput(alloc, .{ .avg = groups }, &geom));
    ids[3] = 6;
    try std.testing.expectError(error.InvalidNormalGroupIndex, createNormalStaticFromInput(alloc, .{ .angle_avg = groups }, &geom));
    const malformed = NormalConnect{ .connect = meshtypes.IndexTable.init(ids[0..5], 2, 3), .groups_num = 6 };
    try std.testing.expectError(error.InvalidNormalConnectivityDimensions, createNormalStaticFromInput(alloc, .{ .avg = malformed }, &geom));
}

test "empty normal selection produces no rows" {
    const alloc = std.testing.allocator;
    var indices = [_]usize{ 0, 1, 2 };
    var positions = [_]F{ 0, 0, 0, 1, 0, 0, 0, 1, 0 };
    const geom = meshtypes.Connect.init(&indices, 1, 3);
    const coords = meshtypes.Coords.init(&positions, 3);
    const topology = try createNormalStaticFromInput(alloc, .{ .angle_avg = null }, &geom);
    const prepared = try prepVisNormals(.tri3, alloc, &coords, &geom, &.{}, topology);
    defer {
        alloc.free(prepared.array.slice);
        prepared.deinit(alloc);
    }
    try std.testing.expectEqualSlices(usize, &.{ 0, 3, 3 }, prepared.array.dims);
    try std.testing.expectEqual(@as(usize, 0), prepared.map.len);
    try std.testing.expectEqual(@as(usize, 0), prepared.array.slice.len);
}

test "coincident split geometry nodes do not smooth by default" {
    const alloc = std.testing.allocator;
    var geometry = [_]usize{ 0, 1, 2, 3, 4, 5 };
    var positions = [_]F{ 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1 };
    const geom = meshtypes.Connect.init(&geometry, 2, 3);
    const coords = meshtypes.Coords.init(&positions, 6);
    const topology = try createNormalStaticFromInput(alloc, .{ .avg = null }, &geom);
    const prepared = try prepVisNormals(.tri3, alloc, &coords, &geom, &.{ 0, 1 }, topology);
    defer {
        alloc.free(prepared.array.slice);
        prepared.deinit(alloc);
    }
    try std.testing.expectEqualSlices(F, &.{
        0, 0, 0, 0, 0, 0, 1, 1, 1,
        0, 0, 0, 1, 1, 1, 0, 0, 0,
    }, prepared.array.slice);
}
