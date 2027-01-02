// --------------------------------------------------------------------------------------
// Riley: A High Performance Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
// --------------------------------------------------------------------------------------
const std = @import("std");
const cameratypes = @import("cameratypes.zig");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const cameramodels = @import("cameramodels.zig");
const cameraprojops_common = @import("cameraprojops_common.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const CameraPrepared = cameratypes.CameraPreparedType(@This());

// --------------------------------------------------------------------------------------
// Public Entry-Point Func
// --------------------------------------------------------------------------------------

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
        const scratch_row_off = jj * subpx_tile_size;

        for (0..tile_w) |ii| {
            const global_x = start_x + @as(i32, @intCast(ii));
            const observed_x = @as(F, @floatFromInt(global_x)) *
                step + off;
            const ideal = try camera.calcPinholeRasterPoint(
                observed_x,
                observed_y,
            );
            const scratch_idx = scratch_row_off + ii;
            ideal_x_plane[scratch_idx] = ideal[0];
            ideal_y_plane[scratch_idx] = ideal[1];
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
    const halo_i32: i32 = @intCast(cache.halo_offset);

    const step: F = 1.0 / @as(F, @floatFromInt(camera.sub_sample));
    const off: F = 0.5 / @as(F, @floatFromInt(camera.sub_sample));

    for (row_start..row_end) |jj| {
        const global_y = @as(i32, @intCast(jj)) - halo_i32;
        const observed_y = @as(F, @floatFromInt(global_y)) * step + off;
        const y_dist = (observed_y - offsets.y_off) * inv_fy;
        const row_off = jj * cache.width;

        var prev_x: F = 0.0;
        var prev_y: F = 0.0;
        var prev_x_d: F = 0.0;

        for (0..cache.width) |ii| {
            const global_x = @as(i32, @intCast(ii)) - halo_i32;
            const observed_x = @as(F, @floatFromInt(global_x)) * step + off;
            const x_dist = (observed_x - offsets.x_off) * inv_fx;
            const seed_x = if (ii > 0) prev_x + (x_dist - prev_x_d) else x_dist;
            const seed_y = if (ii > 0) prev_y else y_dist;
            const solved = try cameramodels.invDistortModelScalWithSeed(
                camera.distort,
                x_dist,
                y_dist,
                seed_x,
                seed_y,
            );
            prev_x = solved.x;
            prev_y = solved.y;
            prev_x_d = x_dist;

            cache.x_plane[row_off + ii] = solved.x * focal_px.fx + offsets.x_off;
            cache.y_plane[row_off + ii] = solved.y * focal_px.fy + offsets.y_off;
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
