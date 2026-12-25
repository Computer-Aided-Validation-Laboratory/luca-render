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

pub fn calcVisAvgNormals(
    comptime N: usize,
    allocator: std.mem.Allocator,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    prep_normals: *lagomath.NDArray(F),
) !void {
    const nodal_derivs = comptime shapefun.getNodalDerivs(N);
    var max_node_idx: usize = 0;
    for (connect.table_mem) |node_idx| {
        max_node_idx = @max(max_node_idx, node_idx);
    }

    const nodes_num = max_node_idx + 1;
    const node_normals = try allocator.alloc(F, nodes_num * 3);
    defer allocator.free(node_normals);
    @memset(node_normals, 0.0);

    for (0..connect.getElemsNum()) |ee| {
        const coords_elem = meshtypes.gatherElemNodeCoords(
            N,
            coords_nodes,
            connect,
            ee,
        );
        const coord_inds = connect.getElem(ee);

        for (0..N) |nn| {
            const normal_vec = calcElemNodeNormal(
                N,
                nodal_derivs,
                &coords_elem.x,
                &coords_elem.y,
                &coords_elem.z,
                nn,
            );
            const node_idx = coord_inds[nn];
            node_normals[node_idx * 3 + 0] += normal_vec[0];
            node_normals[node_idx * 3 + 1] += normal_vec[1];
            node_normals[node_idx * 3 + 2] += normal_vec[2];
        }
    }

    for (vis_orig_elem_inds, 0..) |orig_ee, pp| {
        const coord_inds = connect.getElem(orig_ee);
        for (0..N) |nn| {
            const node_idx = coord_inds[nn];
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

pub fn calcVisAngleAvgNormals(
    comptime N: usize,
    allocator: std.mem.Allocator,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    prep_normals: *lagomath.NDArray(F),
) !void {
    const nodes_num = getConnectNodesNum(connect);
    const node_normals = try allocator.alloc(F, nodes_num * 3);
    defer allocator.free(node_normals);
    @memset(node_normals, 0.0);

    accumAngleAvgNodeNormalsRangeN(
        N,
        coords_nodes,
        connect,
        node_normals,
        0,
        connect.getElemsNum(),
    );

    for (vis_orig_elem_inds, 0..) |orig_ee, pp| {
        const coord_inds = connect.getElem(orig_ee);
        for (0..N) |nn| {
            const node_idx = coord_inds[nn];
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

pub fn prepVisNormals(
    comptime MT: meshtypes.MeshType,
    allocator: std.mem.Allocator,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    normal_type: NormalType,
) !lagomath.MappedNDArray(F) {
    const N = comptime MT.getNodesNum();
    var prep_normals = try initIdentityMappedNormals(
        N,
        allocator,
        vis_orig_elem_inds.len,
    );
    switch (normal_type) {
        .none => unreachable,
        .exact => calcVisExactNormals(
            N,
            coords_nodes,
            connect,
            vis_orig_elem_inds,
            &prep_normals.array,
        ),
        .avg => try calcVisAvgNormals(
            N,
            allocator,
            coords_nodes,
            connect,
            vis_orig_elem_inds,
            &prep_normals.array,
        ),
        .angle_avg => try calcVisAngleAvgNormals(
            N,
            allocator,
            coords_nodes,
            connect,
            vis_orig_elem_inds,
            &prep_normals.array,
        ),
    }
    return prep_normals;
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
        const coord_inds = connect.getElem(ee);

        for (0..N) |nn| {
            const normal_vec = calcElemNodeNormal(
                N,
                nodal_derivs,
                &coords_elem.x,
                &coords_elem.y,
                &coords_elem.z,
                nn,
            );
            const node_idx = coord_inds[nn];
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
    node_normals: []F,
    elem_start: usize,
    elem_end: usize,
) void {
    accumAngleAvgNodeNormalsRangeN(
        comptime MT.getNodesNum(),
        coords_nodes,
        connect,
        node_normals,
        elem_start,
        elem_end,
    );
}

fn accumAngleAvgNodeNormalsRangeN(
    comptime N: usize,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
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
        const coord_inds = connect.getElem(ee);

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

            const node_idx = coord_inds[cc];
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
                const node_idx = coord_inds[mid[0]];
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
                const node_idx = coord_inds[mid[0]];
                const ca = corner_contribs[mid[1]];
                const cb = corner_contribs[mid[2]];
                node_normals[node_idx * 3 + 0] += 0.5 * (ca[0] + cb[0]);
                node_normals[node_idx * 3 + 1] += 0.5 * (ca[1] + cb[1]);
                node_normals[node_idx * 3 + 2] += 0.5 * (ca[2] + cb[2]);
            }
            if (comptime N == 9) {
                const center_idx = coord_inds[8];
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
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    node_normals: []const F,
    prep_normals: *lagomath.NDArray(F),
    vis_start: usize,
    vis_end: usize,
) void {
    const N = comptime MT.getNodesNum();
    for (vis_start..vis_end) |pp| {
        const coord_inds = connect.getElem(vis_orig_elem_inds[pp]);
        for (0..N) |nn| {
            const node_idx = coord_inds[nn];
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
                stage.chunk_node_normals[accum_start..accum_end],
                range_start,
                range_end,
            );
        }

        const WriteVisAvgNormalsStage = struct {
            connect: *const meshtypes.Connect,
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
                stage.connect,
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
    normal_type: NormalType,
    chunk_exec: *parachunkexec.ParaChunkExecutor,
    elem_chunk_size: usize,
    vis_chunk_size: usize,
    referenced_nodes_num: usize,
) !lagomath.MappedNDArray(F) {
    return try prepVisNormalsThreadedN(
        comptime MT.getNodesNum(),
        MT,
        allocator,
        coords_nodes,
        connect,
        vis_orig_elem_inds,
        normal_type,
        chunk_exec,
        elem_chunk_size,
        vis_chunk_size,
        referenced_nodes_num,
    );
}

pub fn prepVisNormalsThreadedN(
    comptime N: usize,
    comptime MT: meshtypes.MeshType,
    allocator: std.mem.Allocator,
    coords_nodes: *const meshtypes.Coords,
    connect: *const meshtypes.Connect,
    vis_orig_elem_inds: []const usize,
    normal_type: NormalType,
    chunk_exec: *parachunkexec.ParaChunkExecutor,
    elem_chunk_size: usize,
    vis_chunk_size: usize,
    referenced_nodes_num: usize,
) !lagomath.MappedNDArray(F) {
    var prep_normals = try initIdentityMappedNormals(
        N,
        allocator,
        vis_orig_elem_inds.len,
    );

    const Stages = NormalStages(MT);

    switch (normal_type) {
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
        .avg, .angle_avg => {
            const nodes_num = referenced_nodes_num;
            const elem_chunks_num = parachunkexec.getStaticPartitionsNum(
                chunk_exec,
                connect.getElemsNum(),
                elem_chunk_size,
            );
            const node_normals_stride = nodes_num * 3;
            const chunk_node_normals = try allocator.alloc(
                F,
                elem_chunks_num * node_normals_stride,
            );
            defer allocator.free(chunk_node_normals);
            @memset(chunk_node_normals, 0.0);

            var accum_stage = Stages.AccumAvgNormalsStage{
                .coords_nodes = coords_nodes,
                .connect = connect,
                .chunk_node_normals = chunk_node_normals,
                .node_normals_stride = node_normals_stride,
            };
            const accum_fn: parachunkexec.RangeFn = if (normal_type == .angle_avg)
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
                .connect = connect,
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
    const prep_normals = try lagomath.NDArray(F).initFlat(
        allocator,
        &[_]usize{ prep_count, 3, N },
    );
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
        .angle_avg,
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
            .angle_avg,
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
        .angle_avg,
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
        .angle_avg,
        &chunk_exec,
        1,
        1,
        getConnectNodesNum(&connect),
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
