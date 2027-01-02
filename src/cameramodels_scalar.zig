// --------------------------------------------------------------------------------------
// Riley: A High Performance Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
// --------------------------------------------------------------------------------------
const buildconfig = @import("buildconfig.zig");
const cameramodels_common = @import("cameramodels_common.zig");

const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Entry-Point Func
// --------------------------------------------------------------------------------------

pub fn fordDistortModel(
    distort: cameramodels_common.DistortModel,
    x: F,
    y: F,
) cameramodels_common.DistortCoords {
    return switch (distort) {
        .none => .{ .x = x, .y = y },
        .brown_con => |params| cameramodels_common.BrownCon.ford(params, x, y),
        .brown_con_ext => |model| model.ford(x, y),
        .poly => |poly| poly.ford(x, y),
        .brown_con_poly => |chain| chain.ford(x, y),
        .brown_con_ext_poly => |chain| chain.ford(x, y),
    };
}

pub fn invDistortModel(
    distort: cameramodels_common.DistortModel,
    x_d: F,
    y_d: F,
) !cameramodels_common.DistortCoords {
    return switch (distort) {
        .none => .{ .x = x_d, .y = y_d },
        .brown_con => |params| try cameramodels_common.BrownCon.inv(params, x_d, y_d),
        .brown_con_ext => |model| try model.inv(x_d, y_d),
        .poly => |poly| try poly.inv(x_d, y_d),
        .brown_con_poly => |chain| try chain.inv(x_d, y_d),
        .brown_con_ext_poly => |chain| try chain.inv(x_d, y_d),
    };
}

pub fn invDistortModelWithSeed(
    distort: cameramodels_common.DistortModel,
    x_d: F,
    y_d: F,
    x_seed: F,
    y_seed: F,
) !cameramodels_common.DistortCoords {
    return switch (distort) {
        .none => .{ .x = x_d, .y = y_d },
        .brown_con => |params| try cameramodels_common.BrownCon.invWithSeed(
            params,
            x_d,
            y_d,
            x_seed,
            y_seed,
        ),
        .brown_con_ext => |model| try model.invWithSeed(x_d, y_d, x_seed, y_seed),
        .poly => |poly| try poly.invWithSeed(x_d, y_d, x_seed, y_seed),
        .brown_con_poly => |chain| try chain.invWithSeed(x_d, y_d, x_seed, y_seed),
        .brown_con_ext_poly => |chain| try chain.invWithSeed(x_d, y_d, x_seed, y_seed),
    };
}
