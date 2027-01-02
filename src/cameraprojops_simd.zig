// --------------------------------------------------------------------------------------
// Riley: A High Performance Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
// --------------------------------------------------------------------------------------
const cameratypes = @import("cameratypes.zig");
const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const cameramodels = @import("cameramodels.zig");
const cfg = buildconfig.config;
const S = buildconfig.SimdWidth;
const VecSB = buildconfig.VecSB;
const VecSF = buildconfig.VecSF;
const VecSU = buildconfig.VecSU;
const cameraprojops_common = @import("cameraprojops_common.zig");
const simdops = @import("simdops.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const CameraPrepared = cameratypes.CameraPreparedType(@This());

// --------------------------------------------------------------------------------------
// Public Entry-Point Func
// --------------------------------------------------------------------------------------

pub fn calcPinholeRasterPointSIMD(
    camera: *const CameraPrepared,
    v_observed_x_px: VecSF,
    v_observed_y_px: VecSF,
    v_lane_active: VecSB,
) !struct { x: VecSF, y: VecSF } {
    if (cameratypes.isNoDistort(camera.distort)) {
        return .{ .x = v_observed_x_px, .y = v_observed_y_px };
    }

    const focal_px = camera.calcFocalPx();
    const offsets = camera.calcRasterOffsets();
    const v_x_dist = (v_observed_x_px - @as(VecSF, @splat(offsets.x_off))) /
        @as(VecSF, @splat(focal_px.fx));
    const v_y_dist = (v_observed_y_px - @as(VecSF, @splat(offsets.y_off))) /
        @as(VecSF, @splat(focal_px.fy));

    const solved = try cameramodels.invDistortModelSIMD(
        camera.distort,
        v_x_dist,
        v_y_dist,
        v_lane_active,
    );
    return .{
        .x = solved.x * @as(VecSF, @splat(focal_px.fx)) +
            @as(VecSF, @splat(offsets.x_off)),
        .y = solved.y * @as(VecSF, @splat(focal_px.fy)) +
            @as(VecSF, @splat(offsets.y_off)),
    };
}

pub fn fillTileIdealCentersPerTile(
    camera: *const CameraPrepared,
    scratch_x_px_min: i32,
    scratch_x_px_max: i32,
    scratch_y_px_min: i32,
    scratch_y_px_max: i32,
    subpx_tile_size: usize,
    ideal_pixel_centers: []F,
) !void {
    const sub_samp: usize = @intCast(camera.sub_sample);
    const ideal_x_plane = cameraprojops_common.getIdealXPlaneScratch(ideal_pixel_centers);
    const ideal_y_plane = cameraprojops_common.getIdealYPlaneScratch(ideal_pixel_centers);
    const start_x = scratch_x_px_min * @as(i32, @intCast(sub_samp));
    const start_y = scratch_y_px_min * @as(i32, @intCast(sub_samp));
    const tile_w_px = scratch_x_px_max - scratch_x_px_min;
    const tile_h_px = scratch_y_px_max - scratch_y_px_min;
    const tile_w: usize = @intCast(tile_w_px * @as(i32, @intCast(sub_samp)));
    const tile_h: usize = @intCast(tile_h_px * @as(i32, @intCast(sub_samp)));

    const step = 1.0 / @as(F, @floatFromInt(camera.sub_sample));
    const off = 0.5 / @as(F, @floatFromInt(camera.sub_sample));

    if (cameratypes.isNoDistort(camera.distort)) {
        for (0..tile_h) |jj| {
            const global_y = start_y + @as(i32, @intCast(jj));
            const observed_y = @as(F, @floatFromInt(global_y)) * step + off;
            const scratch_row_off = jj * subpx_tile_size;
            @memset(
                ideal_y_plane[scratch_row_off .. scratch_row_off + tile_w],
                observed_y,
            );
        }
        for (0..tile_w) |ii| {
            const global_x = start_x + @as(i32, @intCast(ii));
            ideal_x_plane[ii] = @as(F, @floatFromInt(global_x)) * step + off;
        }
        for (1..tile_h) |jj| {
            const scratch_row_off = jj * subpx_tile_size;
            @memcpy(
                ideal_x_plane[scratch_row_off .. scratch_row_off + tile_w],
                ideal_x_plane[0..tile_w],
            );
        }
        return;
    }

    for (0..tile_h) |jj| {
        const global_y = start_y + @as(i32, @intCast(jj));
        const observed_y = @as(F, @floatFromInt(global_y)) * step + off;
        const v_observed_y: VecSF = @splat(observed_y);
        const scratch_row_off = jj * subpx_tile_size;

        var ii: usize = 0;
        while (ii < tile_w) : (ii += S) {
            const lane_count = @min(S, tile_w - ii);
            const v_active = calcActiveMask(lane_count);
            const global_x_start = start_x + @as(i32, @intCast(ii));
            const v_observed_x = calcObservedXVec(
                global_x_start,
                step,
                off,
            );

            const ideal = try calcPinholeRasterPointSIMD(
                camera,
                v_observed_x,
                v_observed_y,
                v_active,
            );
            storeIdealPairs(
                ideal_x_plane,
                ideal_y_plane,
                scratch_row_off + ii,
                lane_count,
                ideal.x,
                ideal.y,
            );
        }
    }
}

pub fn fillTileIdealCentersFullInMem(
    camera: *const CameraPrepared,
    scratch_x_px_min: i32,
    scratch_x_px_max: i32,
    scratch_y_px_min: i32,
    scratch_y_px_max: i32,
    subpx_tile_size: usize,
    ideal_pixel_centers: []F,
) !void {
    if (cameratypes.isNoDistort(camera.distort)) {
        return fillTileIdealCentersPerTile(
            camera,
            scratch_x_px_min,
            scratch_x_px_max,
            scratch_y_px_min,
            scratch_y_px_max,
            subpx_tile_size,
            ideal_pixel_centers,
        );
    }

    const cache = camera.ideal_center_cache orelse {
        return fillTileIdealCentersPerTile(
            camera,
            scratch_x_px_min,
            scratch_x_px_max,
            scratch_y_px_min,
            scratch_y_px_max,
            subpx_tile_size,
            ideal_pixel_centers,
        );
    };

    const sub_samp: usize = @intCast(camera.sub_sample);
    const ideal_x_plane = cameraprojops_common.getIdealXPlaneScratch(ideal_pixel_centers);
    const ideal_y_plane = cameraprojops_common.getIdealYPlaneScratch(ideal_pixel_centers);
    const start_x = scratch_x_px_min * @as(i32, @intCast(sub_samp));
    const start_y = scratch_y_px_min * @as(i32, @intCast(sub_samp));
    const tile_w_px = scratch_x_px_max - scratch_x_px_min;
    const tile_h_px = scratch_y_px_max - scratch_y_px_min;
    const tile_w: usize = @intCast(tile_w_px * @as(i32, @intCast(sub_samp)));
    const tile_h: usize = @intCast(tile_h_px * @as(i32, @intCast(sub_samp)));

    const halo_i32: i32 = @intCast(cache.halo_offset);
    const src_x_start: usize = @intCast(start_x + halo_i32);
    const src_y_start: usize = @intCast(start_y + halo_i32);

    for (0..tile_h) |jj| {
        const src_off = (src_y_start + jj) * cache.width + src_x_start;
        const dst_off = jj * subpx_tile_size;
        @memcpy(
            ideal_x_plane[dst_off .. dst_off + tile_w],
            cache.x_plane[src_off .. src_off + tile_w],
        );
        @memcpy(
            ideal_y_plane[dst_off .. dst_off + tile_w],
            cache.y_plane[src_off .. src_off + tile_w],
        );
    }
}

pub fn fillIdealCenterCacheRows(
    camera: *CameraPrepared,
    row_start: usize,
    row_end: usize,
) !void {
    const cache = camera.ideal_center_cache orelse return;
    const focal_px = camera.calcFocalPx();
    const offsets = camera.calcRasterOffsets();
    const inv_fx = 1.0 / focal_px.fx;
    const inv_fy = 1.0 / focal_px.fy;
    const v_fx: VecSF = @splat(focal_px.fx);
    const v_fy: VecSF = @splat(focal_px.fy);
    const v_inv_fx: VecSF = @splat(inv_fx);
    const v_x_off: VecSF = @splat(offsets.x_off);
    const v_y_off: VecSF = @splat(offsets.y_off);
    const halo_i32: i32 = @intCast(cache.halo_offset);

    const step: F = 1.0 / @as(F, @floatFromInt(camera.sub_sample));
    const off: F = 0.5 / @as(F, @floatFromInt(camera.sub_sample));

    for (row_start..row_end) |jj| {
        const global_y = @as(i32, @intCast(jj)) - halo_i32;
        const observed_y = @as(F, @floatFromInt(global_y)) * step + off;
        const y_dist = (observed_y - offsets.y_off) * inv_fy;
        const v_y_dist: VecSF = @splat(y_dist);
        const row_off = jj * cache.width;

        var prev_x: F = 0.0;
        var prev_y: F = 0.0;
        var prev_x_d: F = 0.0;

        var ii: usize = 0;
        while (ii < cache.width) : (ii += S) {
            const lane_count = @min(S, cache.width - ii);
            const v_active = calcActiveMask(lane_count);
            const global_x_start = @as(i32, @intCast(ii)) - halo_i32;
            const v_observed_x = calcObservedXVec(global_x_start, step, off);
            const v_x_dist = (v_observed_x - v_x_off) * v_inv_fx;

            const v_seed_x = if (ii > 0)
                @as(VecSF, @splat(prev_x)) + (v_x_dist - @as(VecSF, @splat(prev_x_d)))
            else
                v_x_dist;
            const v_seed_y = if (ii > 0)
                @as(VecSF, @splat(prev_y))
            else
                v_y_dist;

            const solved = try cameramodels.invDistortModelWithSeedSIMD(
                camera.distort,
                v_x_dist,
                v_y_dist,
                v_seed_x,
                v_seed_y,
                v_active,
            );
            const x_arr: [S]F = solved.x;
            const y_arr: [S]F = solved.y;
            const xd_arr: [S]F = v_x_dist;
            prev_x = x_arr[lane_count - 1];
            prev_y = y_arr[lane_count - 1];
            prev_x_d = xd_arr[lane_count - 1];

            storeIdealPairs(
                cache.x_plane,
                cache.y_plane,
                row_off + ii,
                lane_count,
                solved.x * v_fx + v_x_off,
                solved.y * v_fy + v_y_off,
            );
        }
    }
}

pub fn calcPinholeRasterPoint(
    camera: *const CameraPrepared,
    observed_x_px: F,
    observed_y_px: F,
) ![2]F {
    const focal_px = camera.calcFocalPx();
    const offsets = camera.calcRasterOffsets();
    const x_dist = (observed_x_px - offsets.x_off) / focal_px.fx;
    const y_dist = (observed_y_px - offsets.y_off) / focal_px.fy;

    const solved = try cameramodels.invDistortModelScal(
        camera.distort,
        x_dist,
        y_dist,
    );
    return .{
        solved.x * focal_px.fx + offsets.x_off,
        solved.y * focal_px.fy + offsets.y_off,
    };
}

fn calcActiveMask(lane_count: usize) VecSB {
    const v_lane_idx: VecSU = std.simd.iota(usize, S);
    return v_lane_idx < @as(VecSU, @splat(lane_count));
}

fn storeIdealPairs(
    ideal_x_plane: []F,
    ideal_y_plane: []F,
    scratch_base: usize,
    lane_count: usize,
    v_x: VecSF,
    v_y: VecSF,
) void {
    if (lane_count == S) {
        simdops.storeVecSF(ideal_x_plane, scratch_base, v_x);
        simdops.storeVecSF(ideal_y_plane, scratch_base, v_y);
        return;
    }

    const x_arr: [S]F = v_x;
    const y_arr: [S]F = v_y;
    for (0..lane_count) |ll| {
        ideal_x_plane[scratch_base + ll] = x_arr[ll];
        ideal_y_plane[scratch_base + ll] = y_arr[ll];
    }
}

fn calcObservedXVec(
    global_subx_start: i32,
    step: F,
    off: F,
) VecSF {
    const v_start: VecSF = @splat(@as(F, @floatFromInt(global_subx_start)));
    const v_lane: VecSF = @floatFromInt(std.simd.iota(i32, S));
    return (v_start + v_lane) * @as(VecSF, @splat(step)) +
        @as(VecSF, @splat(off));
}
