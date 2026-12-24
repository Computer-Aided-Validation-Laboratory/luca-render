// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher)
// --------------------------------------------------------------------------------------

const std = @import("std");
const luca = @import("luca");
const F = luca.F;

pub fn main(init: std.process.Init) !void {
    try exercise(init.gpa);
}

fn exercise(alloc: std.mem.Allocator) !void {
    // 1. Lagomath + Rotation
    const rot = luca.Rotation.init(0.0, 0.0, std.math.pi * 0.5);
    const pt = luca.lagomath.initVec3(F, 0.0, 1.0, 0.0);
    const rot_pt = rot.matrix.mulVec(pt);
    try std.testing.expectApproxEqAbs(@as(F, 0.0), rot_pt.vec[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(F, 0.0), rot_pt.vec[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(F, 1.0), rot_pt.vec[2], 1e-12);

    // 2. FE Shape Functions (partition of unity)
    var shape_vals: [4]F = undefined;
    var d_xi: [4]F = undefined;
    var d_eta: [4]F = undefined;
    luca.shapefun.shapeFunc(4, 0.25, -0.5, &shape_vals, &d_xi, &d_eta);
    const weight_sum = shape_vals[0] + shape_vals[1] + shape_vals[2] + shape_vals[3];
    try std.testing.expectApproxEqAbs(@as(F, 1.0), weight_sum, 1e-12);

    // 3. Camera + Brown-Conrady Distortion + PSF preparation
    const bc_params = luca.BrownConParams{ .k1 = -0.1, .k2 = 0.02, .p1 = 0.001 };
    const fwd = luca.cameramodels.BrownCon.ford(bc_params, 0.2, -0.15);
    const inv = try luca.cameramodels.BrownCon.inv(bc_params, fwd.x, fwd.y);
    try std.testing.expectApproxEqAbs(@as(F, 0.2), inv.x, 1e-10);
    try std.testing.expectApproxEqAbs(@as(F, -0.15), inv.y, 1e-10);

    var cam = try luca.cameraprojops.CameraPrepared.init(alloc, .{
        .pixels_num = .{ 64, 48 },
        .pixels_size = .{ 5.0e-6, 5.0e-6 },
        .pos_world = luca.lagomath.initVec3(F, 0.0, 0.0, 0.2),
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .roi_cent_world = luca.lagomath.initVec3(F, 0.0, 0.0, 0.0),
        .focal_length = 0.05,
        .sub_sample = 2,
        .distort = .{ .brown_con = bc_params },
        .psf = .{ .gaussian = .{ .sigma_px = 0.6, .supp_rad_px = 2.0 } },
    });
    defer cam.deinit(alloc);
    try std.testing.expectEqual(@as(u32, 64), cam.pixels_num[0]);

    // 4. Texture sampling
    var tex = try luca.TexDataFix(F, 1).init(alloc, 4, 4);
    defer tex.deinit(alloc);
    tex.array.fill(0.75);
    const sampled = luca.textureops.sampScal(
        1,
        .{ .sample = .linear, .mode = .direct },
        &tex,
        0.5,
        0.5,
    );
    try std.testing.expectApproxEqAbs(@as(F, 0.75), sampled[0], 1e-12);

    // 5. Procedural speckle parameter validation
    const speckle = luca.SpeckleParams{
        .disk = .{ .coverage = 0.45, .radius = 0.002 },
    };
    try speckle.validate();

    // 6. Function shader + Shader pipe register/resolver
    const coord = luca.shaderfunc.FuncCoord{
        .coord_0 = 0.25,
        .coord_1 = 0.5,
        .normal_x = 0.0,
        .normal_y = 0.0,
        .normal_z = 1.0,
    };
    const func_val = luca.shaderfunc.evalFuncShaderBuiltinGreyNorm(
        .constant,
        coord,
        .{},
    );
    try std.testing.expectApproxEqAbs(@as(F, 0.5), func_val, 1e-12);
}
