// --------------------------------------------------------------------------------------
// Riley: A High Performance Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
// --------------------------------------------------------------------------------------
const std = @import("std");

const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const eval_branch_quota = buildconfig.comptime_eval_branch_quota;
const cfg = buildconfig.config;
const S = buildconfig.SimdWidth;
const VecSB = buildconfig.VecSB;
const VecSF = buildconfig.VecSF;
const VecSI = buildconfig.VecSI;
const VecSU = buildconfig.VecSU;
const lut_size = cfg.interp_lut_size;
const tol = cfg.tol;

const texturetypes = @import("texturetypes.zig");
const textureops_common = @import("textureops_common.zig");

// --------------------------------------------------------------------------
// Strategy Map:
//
// PIPELINE ENTRY POINTS (Dispatched by Shader/Kernel):
// │
// ├── PATH 1: sampScal (Purely Scal)
// │   "Used when .simd = .off"
// │   ├── getPx()           (Scalar Load)
// │   ├── sampLinear()      (Scalar Linear)
// │   └── sampConvo()       (Scalar Convolution)
// │
// ├── PATH 2: sampWide (Wide SIMD - Parallel over Pixels)
// │   "Each lane is a unique pixel; processes N pixels simultaneously"
// │   ├── getPxWide()       (Wide Load: N pixels)
// │   ├── sampLinearWide()  (Wide Linear: N pixels)
// │   └── sampConvoWide()   (Wide Convolution: N pixels)
// │
// └── PATH 3: sampLanes (Lane SIMD - Serial over Pixels, SIMD over Taps)
//     "Processes N lanes serially; math inside each lane uses SIMD for taps"
//     └── sampOneLane()     (Helper: Process 1 lane)
//         ├── getPx()       (Scalar Load: 1 pixel)
//         ├── sampLinearOneLane() (Scalar Linear: 1 pixel)
//         └── sampConvoOneLane()  (SIMD-Tap Convolution: 1 pixel)
// --------------------------------------------------------------------------

// --------------------------------------------------------------------------
// Public Entry-Point Func
// --------------------------------------------------------------------------

pub inline fn sampWide(
    comptime C: usize,
    comptime config: texturetypes.TexSampConfig,
    tex: anytype,
    v_u: VecSF,
    v_v: VecSF,
) [C]VecSF {
    @setEvalBranchQuota(eval_branch_quota);
    std.debug.assert(config.isValid());
    const tex_cols_i = @as(isize, @intCast(tex.cols_num));
    const tex_rows_i = @as(isize, @intCast(tex.rows_num));
    const tex_cols_minus_1_i = tex_cols_i - 1;
    const tex_rows_minus_1_i = tex_rows_i - 1;
    const tex_cols_minus_1_f = @as(F, @floatFromInt(tex_cols_minus_1_i));
    const tex_rows_minus_1_f = @as(F, @floatFromInt(tex_rows_minus_1_i));

    const v_tex_x_f = v_u * @as(VecSF, @splat(tex_cols_minus_1_f));
    const v_tex_y_f = v_v * @as(VecSF, @splat(tex_rows_minus_1_f));

    const v_tex_x_floor = @floor(v_tex_x_f);
    const v_tex_y_floor = @floor(v_tex_y_f);
    const v_tex_x_i_vec: VecSI = @intFromFloat(v_tex_x_floor);
    const v_tex_y_i_vec: VecSI = @intFromFloat(v_tex_y_floor);
    const v_tex_x_frac = v_tex_x_f - v_tex_x_floor;
    const v_tex_y_frac = v_tex_y_f - v_tex_y_floor;

    return switch (config.sample) {
        .nearest => getPxWide(
            C,
            tex,
            @as(VecSI, @intFromFloat(@round(v_tex_x_f))),
            @as(VecSI, @intFromFloat(@round(v_tex_y_f))),
        ),
        .linear => sampLinearWide(
            C,
            tex,
            v_tex_x_i_vec,
            v_tex_y_i_vec,
            v_tex_x_frac,
            v_tex_y_frac,
        ),
        .cubic_catmull_rom,
        .cubic_mitchell_netravali,
        .cubic_bspline,
        => samp4TapWide(
            C,
            config.sample,
            config.mode,
            tex,
            v_tex_x_i_vec,
            v_tex_y_i_vec,
            v_tex_x_frac,
            v_tex_y_frac,
        ),
        .lanczos2 => samp4TapWide(
            C,
            config.sample,
            config.mode,
            tex,
            v_tex_x_i_vec,
            v_tex_y_i_vec,
            v_tex_x_frac,
            v_tex_y_frac,
        ),
        .lanczos3, .quintic_bspline => samp6TapWide(
            C,
            config.sample,
            config.mode,
            tex,
            v_tex_x_i_vec,
            v_tex_y_i_vec,
            v_tex_x_frac,
            v_tex_y_frac,
        ),
    };
}

pub inline fn sampWideMasked(
    comptime C: usize,
    comptime config: texturetypes.TexSampConfig,
    v_mask_active: VecSB,
    tex: anytype,
    v_u: VecSF,
    v_v: VecSF,
) [C]VecSF {
    if (@reduce(.And, v_mask_active)) {
        return sampWide(C, config, tex, v_u, v_v);
    }

    const first_active = std.simd.firstTrue(v_mask_active) orelse {
        return @splat(@splat(0.0));
    };
    const u_arr: [S]F = v_u;
    const v_arr: [S]F = v_v;
    const v_u_safe = @select(
        F,
        v_mask_active,
        v_u,
        @as(VecSF, @splat(u_arr[first_active])),
    );
    const v_v_safe = @select(
        F,
        v_mask_active,
        v_v,
        @as(VecSF, @splat(v_arr[first_active])),
    );
    return sampWide(C, config, tex, v_u_safe, v_v_safe);
}

pub inline fn sampLanes(
    comptime C: usize,
    comptime config: texturetypes.TexSampConfig,
    v_mask_active: VecSB,
    tex: anytype,
    v_u: VecSF,
    v_v: VecSF,
) [C]VecSF {
    @setEvalBranchQuota(eval_branch_quota);
    var samp_res_arr: [C][S]F = @splat(@as([S]F, @splat(0.0)));
    const mask_arr: [S]bool = v_mask_active;
    const u_arr: [S]F = v_u;
    const v_arr: [S]F = v_v;

    for (0..S) |ii| {
        if (mask_arr[ii]) {
            const sampd = sampOneLane(
                C,
                config,
                tex,
                u_arr[ii],
                v_arr[ii],
            );
            inline for (0..C) |ch| {
                samp_res_arr[ch][ii] = sampd[ch];
            }
        }
    }

    var samp_res: [C]VecSF = undefined;
    inline for (0..C) |ch| {
        samp_res[ch] = samp_res_arr[ch];
    }

    return samp_res;
}

pub inline fn sampLanesTri3(
    comptime C: usize,
    comptime config: texturetypes.TexSampConfig,
    v_mask_active: VecSB,
    tex: anytype,
    v_u: VecSF,
    v_v: VecSF,
) [C]VecSF {
    @setEvalBranchQuota(eval_branch_quota);
    var samp_res_arr: [C][S]F = @splat(@as([S]F, @splat(0.0)));
    const mask_arr: [S]bool = v_mask_active;
    const u_arr: [S]F = v_u;
    const v_arr: [S]F = v_v;

    var active_lanes: [S]usize = undefined;
    var active_count: usize = 0;

    const tex_cols_i = @as(isize, @intCast(tex.cols_num));
    const tex_rows_i = @as(isize, @intCast(tex.rows_num));
    const tex_cols_minus_1_i = tex_cols_i - 1;
    const tex_rows_minus_1_i = tex_rows_i - 1;
    const tex_cols_minus_1_f = @as(F, @floatFromInt(tex_cols_minus_1_i));
    const tex_rows_minus_1_f = @as(F, @floatFromInt(tex_rows_minus_1_i));

    for (0..S) |ii| {
        if (mask_arr[ii]) {
            active_lanes[active_count] = ii;
            active_count += 1;
        }
    }

    if (active_count > 1) {
        var lane_keys: [S]u64 = undefined;
        for (0..active_count) |ii| {
            const lane = active_lanes[ii];
            const xf = u_arr[lane] * tex_cols_minus_1_f;
            const yf = v_arr[lane] * tex_rows_minus_1_f;

            const tex_x_i = @as(isize, @intFromFloat(@floor(xf)));
            const tex_y_i = @as(isize, @intFromFloat(@floor(yf)));

            const tex_x_key_clamp = @max(
                @as(isize, 0),
                @min(tex_x_i, tex_cols_minus_1_i),
            );
            const tex_y_key_clamp = @max(
                @as(isize, 0),
                @min(tex_y_i, tex_rows_minus_1_i),
            );

            const x_key = @as(usize, @intCast(tex_x_key_clamp));
            const y_key = @as(usize, @intCast(tex_y_key_clamp));

            lane_keys[ii] =
                (@as(u64, @intCast(y_key)) << 32) | @as(u64, @intCast(x_key));
        }

        for (1..active_count) |ii| {
            const lane = active_lanes[ii];
            const lane_key = lane_keys[ii];
            var jj = ii;
            while (jj > 0 and lane_key < lane_keys[jj - 1]) : (jj -= 1) {
                lane_keys[jj] = lane_keys[jj - 1];
                active_lanes[jj] = active_lanes[jj - 1];
            }
            lane_keys[jj] = lane_key;
            active_lanes[jj] = lane;
        }
    }

    for (0..active_count) |ii| {
        const lane = active_lanes[ii];
        const sampd = sampOneLane(
            C,
            config,
            tex,
            u_arr[lane],
            v_arr[lane],
        );
        inline for (0..C) |ch| {
            samp_res_arr[ch][lane] = sampd[ch];
        }
    }

    var samp_res: [C]VecSF = undefined;
    inline for (0..C) |ch| {
        samp_res[ch] = samp_res_arr[ch];
    }

    return samp_res;
}

pub inline fn sampOneLane(
    comptime C: usize,
    comptime config: texturetypes.TexSampConfig,
    tex: anytype,
    u: F,
    v: F,
) [C]F {
    const tex_cols_i = @as(isize, @intCast(tex.cols_num));
    const tex_rows_i = @as(isize, @intCast(tex.rows_num));
    const tex_cols_minus_1_i = tex_cols_i - 1;
    const tex_rows_minus_1_i = tex_rows_i - 1;
    const tex_cols_minus_1_f = @as(F, @floatFromInt(tex_cols_minus_1_i));
    const tex_rows_minus_1_f = @as(F, @floatFromInt(tex_rows_minus_1_i));

    const xf = u * tex_cols_minus_1_f;
    const yf = v * tex_rows_minus_1_f;

    const tex_x_i = @as(isize, @intFromFloat(@floor(xf)));
    const tex_y_i = @as(isize, @intFromFloat(@floor(yf)));

    const tex_x_frac = xf - @as(F, @floatFromInt(tex_x_i));
    const tex_y_frac = yf - @as(F, @floatFromInt(tex_y_i));
    const tex_x_round = @as(isize, @intFromFloat(@round(xf)));
    const tex_y_round = @as(isize, @intFromFloat(@round(yf)));

    return switch (config.sample) {
        .nearest => textureops_common.getPx(
            C,
            tex,
            tex_x_round,
            tex_y_round,
        ),
        .linear => sampLinearOneLane(
            C,
            tex,
            tex_x_i,
            tex_y_i,
            tex_x_frac,
            tex_y_frac,
        ),
        .cubic_catmull_rom, .cubic_mitchell_netravali, .cubic_bspline => samp4TapOneLane(
            C,
            config.sample,
            config.mode,
            tex,
            tex_x_i,
            tex_y_i,
            tex_x_frac,
            tex_y_frac,
        ),
        .lanczos2 => samp4TapOneLane(
            C,
            config.sample,
            config.mode,
            tex,
            tex_x_i,
            tex_y_i,
            tex_x_frac,
            tex_y_frac,
        ),
        .lanczos3, .quintic_bspline => samp6TapOneLane(
            C,
            config.sample,
            config.mode,
            tex,
            tex_x_i,
            tex_y_i,
            tex_x_frac,
            tex_y_frac,
        ),
    };
}

// --------------------------------------------------------------------------
// Wide SIMD Strategy
// --------------------------------------------------------------------------

fn getPxWide(
    comptime CH: usize,
    tex: anytype,
    v_tex_x_i: VecSI,
    v_tex_y_i: VecSI,
) [CH]VecSF {
    const T = @TypeOf(tex.array.slice[0]);
    const tex_cols = @as(isize, @intCast(tex.cols_num));
    const tex_rows = @as(isize, @intCast(tex.rows_num));

    const v_splat_zero: VecSI = @splat(0);
    const v_tex_cols_m1: VecSI = @splat(tex_cols - 1);
    const v_tex_rows_m1: VecSI = @splat(tex_rows - 1);

    const v_x_clamp = @max(v_splat_zero, @min(v_tex_x_i, v_tex_cols_m1));
    const v_y_clamp = @max(v_splat_zero, @min(v_tex_y_i, v_tex_rows_m1));
    const v_xu = @as(VecSU, @intCast(v_x_clamp));
    const v_yu = @as(VecSU, @intCast(v_y_clamp));

    const stride_y = tex.array.strides[1];
    const stride_x = @as(usize, 1);

    const v_pixel_offsets = v_yu * @as(VecSU, @splat(stride_y)) +
        v_xu * @as(VecSU, @splat(stride_x));

    var samp_res: [CH]VecSF = undefined;

    const first_off = v_pixel_offsets[0];
    const v_expected = @as(VecSU, @splat(first_off)) +
        std.simd.iota(usize, S);
    const is_contiguous = @reduce(.And, v_pixel_offsets == v_expected);

    inline for (0..CH) |cc| {
        const base_slice = tex.array.getPlaneSlice(cc);
        var vals: [S]F = undefined;
        if (is_contiguous) {
            const raw_vals: @Vector(S, T) = base_slice[first_off..][0..S].*;
            samp_res[cc] = texelVecToFloat(T, raw_vals);
        } else {
            const tap_offsets_arr: [S]usize = v_pixel_offsets;
            for (0..S) |ii| {
                vals[ii] = texelScalToFloat(T, base_slice[tap_offsets_arr[ii]]);
            }
            samp_res[cc] = vals;
        }
    }

    return samp_res;
}

pub inline fn sampLinearWide(
    comptime C: usize,
    tex: anytype,
    v_tex_x_i: VecSI,
    v_tex_y_i: VecSI,
    v_tex_x_frac: VecSF,
    v_tex_y_frac: VecSF,
) [C]VecSF {
    const T = @TypeOf(tex.array.slice[0]);
    const tex_cols = @as(isize, @intCast(tex.cols_num));
    const tex_rows = @as(isize, @intCast(tex.rows_num));

    const v_splat_zero: VecSI = @splat(0);
    const v_tex_cols_m1: VecSI = @splat(tex_cols - 1);
    const v_tex_rows_m1: VecSI = @splat(tex_rows - 1);

    const v_splat_1_i: VecSI = @splat(1);
    const v_x0_clamp = @max(v_splat_zero, @min(v_tex_x_i, v_tex_cols_m1));
    const v_x1_clamp = @max(v_splat_zero, @min(v_tex_x_i + v_splat_1_i, v_tex_cols_m1));
    const v_y0_clamp = @max(v_splat_zero, @min(v_tex_y_i, v_tex_rows_m1));
    const v_y1_clamp = @max(v_splat_zero, @min(v_tex_y_i + v_splat_1_i, v_tex_rows_m1));
    const v_x0 = @as(VecSU, @intCast(v_x0_clamp));
    const v_x1 = @as(VecSU, @intCast(v_x1_clamp));
    const v_y0 = @as(VecSU, @intCast(v_y0_clamp));
    const v_y1 = @as(VecSU, @intCast(v_y1_clamp));

    const stride_y = tex.array.strides[1];
    const stride_x = @as(usize, 1);

    const v_off00 = v_y0 * @as(VecSU, @splat(stride_y)) +
        v_x0 * @as(VecSU, @splat(stride_x));
    const v_off10 = v_y0 * @as(VecSU, @splat(stride_y)) +
        v_x1 * @as(VecSU, @splat(stride_x));
    const v_off01 = v_y1 * @as(VecSU, @splat(stride_y)) +
        v_x0 * @as(VecSU, @splat(stride_x));
    const v_off11 = v_y1 * @as(VecSU, @splat(stride_y)) +
        v_x1 * @as(VecSU, @splat(stride_x));

    var samp_res: [C]VecSF = undefined;

    inline for (0..C) |cc| {
        var p00: VecSF = undefined;
        var p10: VecSF = undefined;
        var p01: VecSF = undefined;
        var p11: VecSF = undefined;

        const base_slice = tex.array.getPlaneSlice(cc);
        p00 = loadTap(T, base_slice, v_off00);
        p10 = loadTap(T, base_slice, v_off10);
        p01 = loadTap(T, base_slice, v_off01);
        p11 = loadTap(T, base_slice, v_off11);

        const v_p00_10 = p00 + v_tex_x_frac * (p10 - p00);
        const v_p01_11 = p01 + v_tex_x_frac * (p11 - p01);
        samp_res[cc] = v_p00_10 + v_tex_y_frac * (v_p01_11 - v_p00_10);
    }

    return samp_res;
}

inline fn sampConvoWide(
    comptime C: usize,
    comptime TAP: usize,
    comptime unit_sum: bool,
    tex: anytype,
    v_tex_x_i: VecSI,
    v_tex_y_i: VecSI,
    tap_offset: isize,
    v_samp_coeff_x: [TAP]VecSF,
    v_samp_coeff_y: [TAP]VecSF,
    v_samp_coeff_sum: VecSF,
) [C]VecSF {
    @setEvalBranchQuota(eval_branch_quota);
    const T = @TypeOf(tex.array.slice[0]);
    const tap_i = @as(isize, @intCast(TAP));
    const tex_cols = @as(isize, @intCast(tex.cols_num));
    const tex_rows = @as(isize, @intCast(tex.rows_num));

    const x_min = @reduce(.Min, v_tex_x_i);
    const x_max = @reduce(.Max, v_tex_x_i);
    const y_min = @reduce(.Min, v_tex_y_i);
    const y_max = @reduce(.Max, v_tex_y_i);

    const start_x_min = x_min - tap_offset;
    const start_x_max = x_max - tap_offset;
    const start_y_min = y_min - tap_offset;
    const start_y_max = y_max - tap_offset;

    const is_interior = (start_x_min >= 0) and
        (start_x_max + tap_i <= tex_cols) and
        (start_y_min >= 0) and
        (start_y_max + tap_i <= tex_rows);

    var samp_res: [C]VecSF = @splat(@splat(0.0));

    if (is_interior) {
        const stride_y = tex.array.strides[1];
        const same_y = (y_min == y_max);
        const x_span = x_max - x_min;

        if (same_y and x_span == 0) {
            const base_x_u = @as(usize, @intCast(start_x_min));
            const base_y_u = @as(usize, @intCast(start_y_min));
            inline for (0..C) |ch| {
                const plane = tex.array.getPlaneSlice(ch);
                var v_acc: VecSF = @splat(0.0);
                inline for (0..TAP) |jj| {
                    const row_off = (base_y_u + jj) * stride_y + base_x_u;
                    const raw: @Vector(TAP, T) = plane[row_off..][0..TAP].*;
                    const row_f: [TAP]F = texelBlockToFloat(TAP, T, raw);
                    var v_row_sum: VecSF = @splat(0.0);
                    inline for (0..TAP) |ii| {
                        v_row_sum = @mulAdd(
                            VecSF,
                            @as(VecSF, @splat(row_f[ii])),
                            v_samp_coeff_x[ii],
                            v_row_sum,
                        );
                    }
                    v_acc = @mulAdd(
                        VecSF,
                        v_row_sum,
                        v_samp_coeff_y[jj],
                        v_acc,
                    );
                }
                samp_res[ch] = v_acc;
            }
        } else if (same_y and x_span == 1) {
            const base_x_u = @as(usize, @intCast(start_x_min));
            const base_y_u = @as(usize, @intCast(start_y_min));
            const v_is_one = v_tex_x_i != @as(VecSI, @splat(x_min));
            inline for (0..C) |ch| {
                const plane = tex.array.getPlaneSlice(ch);
                var v_acc: VecSF = @splat(0.0);
                inline for (0..TAP) |jj| {
                    const row_off = (base_y_u + jj) * stride_y + base_x_u;
                    const raw: @Vector(TAP + 1, T) =
                        plane[row_off..][0 .. TAP + 1].*;
                    const row_f: [TAP + 1]F =
                        texelBlockToFloat(TAP + 1, T, raw);
                    var v_row_sum: VecSF = @splat(0.0);
                    inline for (0..TAP) |ii| {
                        const v_px = @select(
                            F,
                            v_is_one,
                            @as(VecSF, @splat(row_f[ii + 1])),
                            @as(VecSF, @splat(row_f[ii])),
                        );
                        v_row_sum = @mulAdd(
                            VecSF,
                            v_px,
                            v_samp_coeff_x[ii],
                            v_row_sum,
                        );
                    }
                    v_acc = @mulAdd(
                        VecSF,
                        v_row_sum,
                        v_samp_coeff_y[jj],
                        v_acc,
                    );
                }
                samp_res[ch] = v_acc;
            }
        } else if (same_y and x_span == 2) {
            const base_x_u = @as(usize, @intCast(start_x_min));
            const base_y_u = @as(usize, @intCast(start_y_min));
            const v_dx = v_tex_x_i - @as(VecSI, @splat(x_min));
            const v_is_1 = v_dx == @as(VecSI, @splat(1));
            const v_is_2 = v_dx == @as(VecSI, @splat(2));
            inline for (0..C) |ch| {
                const plane = tex.array.getPlaneSlice(ch);
                var v_acc: VecSF = @splat(0.0);
                inline for (0..TAP) |jj| {
                    const row_off = (base_y_u + jj) * stride_y + base_x_u;
                    const raw: @Vector(TAP + 2, T) =
                        plane[row_off..][0 .. TAP + 2].*;
                    const row_f: [TAP + 2]F =
                        texelBlockToFloat(TAP + 2, T, raw);
                    var v_row_sum: VecSF = @splat(0.0);
                    inline for (0..TAP) |ii| {
                        const v_01 = @select(
                            F,
                            v_is_1,
                            @as(VecSF, @splat(row_f[ii + 1])),
                            @as(VecSF, @splat(row_f[ii])),
                        );
                        const v_px = @select(
                            F,
                            v_is_2,
                            @as(VecSF, @splat(row_f[ii + 2])),
                            v_01,
                        );
                        v_row_sum = @mulAdd(
                            VecSF,
                            v_px,
                            v_samp_coeff_x[ii],
                            v_row_sum,
                        );
                    }
                    v_acc = @mulAdd(
                        VecSF,
                        v_row_sum,
                        v_samp_coeff_y[jj],
                        v_acc,
                    );
                }
                samp_res[ch] = v_acc;
            }
        } else if (same_y and x_span == 3) {
            const base_x_u = @as(usize, @intCast(start_x_min));
            const base_y_u = @as(usize, @intCast(start_y_min));
            const v_dx = v_tex_x_i - @as(VecSI, @splat(x_min));
            const v_zero: VecSI = @splat(0);
            const v_bit0 = (v_dx & @as(VecSI, @splat(1))) != v_zero;
            const v_bit1 = (v_dx & @as(VecSI, @splat(2))) != v_zero;
            inline for (0..C) |ch| {
                const plane = tex.array.getPlaneSlice(ch);
                var v_acc: VecSF = @splat(0.0);
                inline for (0..TAP) |jj| {
                    const row_off = (base_y_u + jj) * stride_y + base_x_u;
                    const raw: @Vector(TAP + 3, T) =
                        plane[row_off..][0 .. TAP + 3].*;
                    const row_f: [TAP + 3]F =
                        texelBlockToFloat(TAP + 3, T, raw);
                    var v_row_sum: VecSF = @splat(0.0);
                    inline for (0..TAP) |ii| {
                        const v_lo = @select(
                            F,
                            v_bit0,
                            @as(VecSF, @splat(row_f[ii + 1])),
                            @as(VecSF, @splat(row_f[ii])),
                        );
                        const v_hi = @select(
                            F,
                            v_bit0,
                            @as(VecSF, @splat(row_f[ii + 3])),
                            @as(VecSF, @splat(row_f[ii + 2])),
                        );
                        const v_px = @select(F, v_bit1, v_hi, v_lo);
                        v_row_sum = @mulAdd(
                            VecSF,
                            v_px,
                            v_samp_coeff_x[ii],
                            v_row_sum,
                        );
                    }
                    v_acc = @mulAdd(
                        VecSF,
                        v_row_sum,
                        v_samp_coeff_y[jj],
                        v_acc,
                    );
                }
                samp_res[ch] = v_acc;
            }
        } else {
            const v_expected_x = @as(VecSI, @splat(x_min)) +
                std.simd.iota(isize, S);
            const is_unit_stride = same_y and
                @reduce(.And, v_tex_x_i == v_expected_x);

            if (is_unit_stride) {
                const base_x_u = @as(usize, @intCast(start_x_min));
                const base_y_u = @as(usize, @intCast(start_y_min));
                inline for (0..C) |ch| {
                    const plane = tex.array.getPlaneSlice(ch);
                    var v_acc: VecSF = @splat(0.0);
                    inline for (0..TAP) |jj| {
                        const row_base =
                            (base_y_u + jj) * stride_y + base_x_u;
                        var v_row_sum: VecSF = @splat(0.0);
                        inline for (0..TAP) |ii| {
                            const raw: @Vector(S, T) =
                                plane[row_base + ii ..][0..S].*;
                            const v_px = texelVecToFloat(T, raw);
                            v_row_sum = @mulAdd(
                                VecSF,
                                v_px,
                                v_samp_coeff_x[ii],
                                v_row_sum,
                            );
                        }
                        v_acc = @mulAdd(
                            VecSF,
                            v_row_sum,
                            v_samp_coeff_y[jj],
                            v_acc,
                        );
                    }
                    samp_res[ch] = v_acc;
                }
            } else {
                const y_span = y_max - y_min;
                if (y_span <= 3 and x_span <= 2) {
                    const base_x_u = @as(usize, @intCast(start_x_min));
                    const base_y_u = @as(usize, @intCast(start_y_min));
                    if (y_span == 1 and x_span == 0) {
                        sampConvo2DPatch(
                            C,
                            TAP,
                            0,
                            1,
                            T,
                            tex,
                            stride_y,
                            base_x_u,
                            base_y_u,
                            x_min,
                            y_min,
                            v_tex_x_i,
                            v_tex_y_i,
                            v_samp_coeff_x,
                            v_samp_coeff_y,
                            &samp_res,
                        );
                    } else if (y_span == 1 and x_span == 1) {
                        sampConvo2DPatch(
                            C,
                            TAP,
                            1,
                            1,
                            T,
                            tex,
                            stride_y,
                            base_x_u,
                            base_y_u,
                            x_min,
                            y_min,
                            v_tex_x_i,
                            v_tex_y_i,
                            v_samp_coeff_x,
                            v_samp_coeff_y,
                            &samp_res,
                        );
                    } else if (y_span == 1 and x_span == 2) {
                        sampConvo2DPatch(
                            C,
                            TAP,
                            2,
                            1,
                            T,
                            tex,
                            stride_y,
                            base_x_u,
                            base_y_u,
                            x_min,
                            y_min,
                            v_tex_x_i,
                            v_tex_y_i,
                            v_samp_coeff_x,
                            v_samp_coeff_y,
                            &samp_res,
                        );
                    } else if (y_span == 2 and x_span == 0) {
                        sampConvo2DPatch(
                            C,
                            TAP,
                            0,
                            2,
                            T,
                            tex,
                            stride_y,
                            base_x_u,
                            base_y_u,
                            x_min,
                            y_min,
                            v_tex_x_i,
                            v_tex_y_i,
                            v_samp_coeff_x,
                            v_samp_coeff_y,
                            &samp_res,
                        );
                    } else if (y_span == 2 and x_span == 1) {
                        sampConvo2DPatch(
                            C,
                            TAP,
                            1,
                            2,
                            T,
                            tex,
                            stride_y,
                            base_x_u,
                            base_y_u,
                            x_min,
                            y_min,
                            v_tex_x_i,
                            v_tex_y_i,
                            v_samp_coeff_x,
                            v_samp_coeff_y,
                            &samp_res,
                        );
                    } else if (y_span == 2 and x_span == 2) {
                        sampConvo2DPatch(
                            C,
                            TAP,
                            2,
                            2,
                            T,
                            tex,
                            stride_y,
                            base_x_u,
                            base_y_u,
                            x_min,
                            y_min,
                            v_tex_x_i,
                            v_tex_y_i,
                            v_samp_coeff_x,
                            v_samp_coeff_y,
                            &samp_res,
                        );
                    } else if (y_span == 3 and x_span == 0) {
                        sampConvo2DPatch(
                            C,
                            TAP,
                            0,
                            3,
                            T,
                            tex,
                            stride_y,
                            base_x_u,
                            base_y_u,
                            x_min,
                            y_min,
                            v_tex_x_i,
                            v_tex_y_i,
                            v_samp_coeff_x,
                            v_samp_coeff_y,
                            &samp_res,
                        );
                    } else {
                        sampConvoIrregular(
                            C,
                            TAP,
                            T,
                            tex,
                            stride_y,
                            tap_offset,
                            v_tex_x_i,
                            v_tex_y_i,
                            v_samp_coeff_x,
                            v_samp_coeff_y,
                            &samp_res,
                        );
                    }
                } else {
                    sampConvoIrregular(
                        C,
                        TAP,
                        T,
                        tex,
                        stride_y,
                        tap_offset,
                        v_tex_x_i,
                        v_tex_y_i,
                        v_samp_coeff_x,
                        v_samp_coeff_y,
                        &samp_res,
                    );
                }
            }
        }
    } else {
        var v_tap_samp_coeff_planes: [TAP * TAP]VecSF = undefined;

        inline for (0..TAP) |jj| {
            const v_samp_coeff_y_val = v_samp_coeff_y[jj];
            inline for (0..TAP) |ii| {
                const v_tap_samp_coeff =
                    v_samp_coeff_x[ii] * v_samp_coeff_y_val;
                v_tap_samp_coeff_planes[jj * TAP + ii] = v_tap_samp_coeff;
            }
        }

        inline for (0..TAP) |jj| {
            inline for (0..TAP) |ii| {
                const v_tap_samp_coeff =
                    v_tap_samp_coeff_planes[jj * TAP + ii];
                const ii_i = @as(isize, @intCast(ii));
                const jj_i = @as(isize, @intCast(jj));
                const x_off = ii_i - tap_offset;
                const y_off = jj_i - tap_offset;
                const v_x_off = @as(VecSI, @splat(x_off));
                const v_y_off = @as(VecSI, @splat(y_off));

                const v_px_vecs = getPxWide(
                    C,
                    tex,
                    v_tex_x_i + v_x_off,
                    v_tex_y_i + v_y_off,
                );

                inline for (0..C) |ch| {
                    samp_res[ch] += v_px_vecs[ch] * v_tap_samp_coeff;
                }
            }
        }
    }

    if (!unit_sum) {
        const v_splat_one: VecSF = @splat(1.0);
        const v_inv_w_sum = @select(
            F,
            @abs(v_samp_coeff_sum) < @as(VecSF, @splat(tol.tex.samp_coeff_sum)),
            v_splat_one,
            v_splat_one / v_samp_coeff_sum,
        );
        inline for (0..C) |ch| {
            samp_res[ch] *= v_inv_w_sum;
        }
    }
    return samp_res;
}

noinline fn sampConvoIrregular(
    comptime C: usize,
    comptime TAP: usize,
    comptime T: type,
    tex: anytype,
    stride_y: usize,
    tap_offset: isize,
    v_tex_x_i: VecSI,
    v_tex_y_i: VecSI,
    v_samp_coeff_x: [TAP]VecSF,
    v_samp_coeff_y: [TAP]VecSF,
    samp_res: *[C]VecSF,
) void {
    const v_tap_off: VecSI = @splat(tap_offset);
    const v_start_x = @as(VecSU, @intCast(v_tex_x_i - v_tap_off));
    const v_start_y = @as(VecSU, @intCast(v_tex_y_i - v_tap_off));
    const v_base_off = v_start_y * @as(VecSU, @splat(stride_y)) + v_start_x;
    const base_off_arr: [S]usize = v_base_off;

    inline for (0..C) |ch| {
        const plane = tex.array.getPlaneSlice(ch);
        var v_acc: VecSF = @splat(0.0);
        inline for (0..TAP) |jj| {
            const row_delta = jj * stride_y;
            var v_row_sum: VecSF = @splat(0.0);
            inline for (0..TAP) |ii| {
                var px_arr: [S]F = undefined;
                for (0..S) |ll| {
                    const off = base_off_arr[ll] + row_delta + ii;
                    px_arr[ll] = texelScalToFloat(T, plane[off]);
                }
                const v_px: VecSF = px_arr;
                v_row_sum = @mulAdd(
                    VecSF,
                    v_px,
                    v_samp_coeff_x[ii],
                    v_row_sum,
                );
            }
            v_acc = @mulAdd(
                VecSF,
                v_row_sum,
                v_samp_coeff_y[jj],
                v_acc,
            );
        }
        samp_res[ch] = v_acc;
    }
}

noinline fn sampConvo2DPatch(
    comptime C: usize,
    comptime TAP: usize,
    comptime X_SPAN: usize,
    comptime Y_SPAN: usize,
    comptime T: type,
    tex: anytype,
    stride_y: usize,
    base_x_u: usize,
    base_y_u: usize,
    x_min: isize,
    y_min: isize,
    v_tex_x_i: VecSI,
    v_tex_y_i: VecSI,
    v_samp_coeff_x: [TAP]VecSF,
    v_samp_coeff_y: [TAP]VecSF,
    samp_res: *[C]VecSF,
) void {
    const v_dx = if (comptime X_SPAN > 0)
        v_tex_x_i - @as(VecSI, @splat(x_min))
    else
        undefined;
    const v_is_x1 = if (comptime X_SPAN == 1)
        v_tex_x_i != @as(VecSI, @splat(x_min))
    else if (comptime X_SPAN == 2)
        v_dx == @as(VecSI, @splat(1))
    else
        undefined;
    const v_is_x2 = if (comptime X_SPAN == 2)
        v_dx == @as(VecSI, @splat(2))
    else
        undefined;

    const v_dy = if (comptime Y_SPAN > 1)
        v_tex_y_i - @as(VecSI, @splat(y_min))
    else
        undefined;
    const v_is_y1 = if (comptime Y_SPAN == 1)
        v_tex_y_i != @as(VecSI, @splat(y_min))
    else if (comptime Y_SPAN == 2)
        v_dy == @as(VecSI, @splat(1))
    else
        undefined;
    const v_is_y2 = if (comptime Y_SPAN == 2)
        v_dy == @as(VecSI, @splat(2))
    else
        undefined;
    const v_y_bit0 = if (comptime Y_SPAN == 3)
        (v_dy & @as(VecSI, @splat(1))) != @as(VecSI, @splat(0))
    else
        undefined;
    const v_y_bit1 = if (comptime Y_SPAN == 3)
        (v_dy & @as(VecSI, @splat(2))) != @as(VecSI, @splat(0))
    else
        undefined;

    inline for (0..C) |ch| {
        const plane = tex.array.getPlaneSlice(ch);
        var v_row_sums: [TAP + Y_SPAN]VecSF = undefined;

        inline for (0..TAP + Y_SPAN) |rr| {
            const row_off = (base_y_u + rr) * stride_y + base_x_u;
            const raw: @Vector(TAP + X_SPAN, T) =
                plane[row_off..][0 .. TAP + X_SPAN].*;
            const row_f: [TAP + X_SPAN]F =
                texelBlockToFloat(TAP + X_SPAN, T, raw);

            var v_row_sum: VecSF = @splat(0.0);
            inline for (0..TAP) |ii| {
                const v_px = if (comptime X_SPAN == 0)
                    @as(VecSF, @splat(row_f[ii]))
                else if (comptime X_SPAN == 1)
                    @select(
                        F,
                        v_is_x1,
                        @as(VecSF, @splat(row_f[ii + 1])),
                        @as(VecSF, @splat(row_f[ii])),
                    )
                else blk: {
                    const v_01 = @select(
                        F,
                        v_is_x1,
                        @as(VecSF, @splat(row_f[ii + 1])),
                        @as(VecSF, @splat(row_f[ii])),
                    );
                    break :blk @select(
                        F,
                        v_is_x2,
                        @as(VecSF, @splat(row_f[ii + 2])),
                        v_01,
                    );
                };
                v_row_sum = @mulAdd(
                    VecSF,
                    v_px,
                    v_samp_coeff_x[ii],
                    v_row_sum,
                );
            }
            v_row_sums[rr] = v_row_sum;
        }

        var v_acc: VecSF = @splat(0.0);
        inline for (0..TAP) |jj| {
            const v_row_val = if (comptime Y_SPAN == 1)
                @select(
                    F,
                    v_is_y1,
                    v_row_sums[jj + 1],
                    v_row_sums[jj],
                )
            else if (comptime Y_SPAN == 2) blk: {
                const v_01 = @select(
                    F,
                    v_is_y1,
                    v_row_sums[jj + 1],
                    v_row_sums[jj],
                );
                break :blk @select(
                    F,
                    v_is_y2,
                    v_row_sums[jj + 2],
                    v_01,
                );
            } else blk: {
                const v_lo = @select(
                    F,
                    v_y_bit0,
                    v_row_sums[jj + 1],
                    v_row_sums[jj],
                );
                const v_hi = @select(
                    F,
                    v_y_bit0,
                    v_row_sums[jj + 3],
                    v_row_sums[jj + 2],
                );
                break :blk @select(F, v_y_bit1, v_hi, v_lo);
            };
            v_acc = @mulAdd(
                VecSF,
                v_row_val,
                v_samp_coeff_y[jj],
                v_acc,
            );
        }
        samp_res[ch] = v_acc;
    }
}

inline fn cubicCatmullRomWeights4SIMD(v_t: VecSF) [4]VecSF {
    const v_t2 = v_t * v_t;
    const v_half: VecSF = @splat(0.5);
    const v_half_t = v_half * v_t;
    const v_w0 = @mulAdd(
        VecSF,
        @mulAdd(VecSF, @as(VecSF, @splat(-0.5)), v_t, @as(VecSF, @splat(1.0))),
        v_t2,
        -v_half_t,
    );
    const v_w1 = @mulAdd(
        VecSF,
        @mulAdd(VecSF, @as(VecSF, @splat(1.5)), v_t, @as(VecSF, @splat(-2.5))),
        v_t2,
        @as(VecSF, @splat(1.0)),
    );
    const v_w2 = @mulAdd(
        VecSF,
        @mulAdd(VecSF, @as(VecSF, @splat(-1.5)), v_t, @as(VecSF, @splat(2.0))),
        v_t2,
        v_half_t,
    );
    const v_w3 = @mulAdd(
        VecSF,
        v_half,
        v_t,
        @as(VecSF, @splat(-0.5)),
    ) * v_t2;
    return .{ v_w0, v_w1, v_w2, v_w3 };
}

inline fn cubicMitchellNetravaliWeights4SIMD(v_t: VecSF) [4]VecSF {
    const v_t2 = v_t * v_t;
    const v_w0 = @mulAdd(
        VecSF,
        @mulAdd(
            VecSF,
            @mulAdd(
                VecSF,
                @as(VecSF, @splat(-7.0 / 18.0)),
                v_t,
                @as(VecSF, @splat(5.0 / 6.0)),
            ),
            v_t,
            @as(VecSF, @splat(-0.5)),
        ),
        v_t,
        @as(VecSF, @splat(1.0 / 18.0)),
    );
    const v_w1 = @mulAdd(
        VecSF,
        @mulAdd(
            VecSF,
            @as(VecSF, @splat(7.0 / 6.0)),
            v_t,
            @as(VecSF, @splat(-2.0)),
        ),
        v_t2,
        @as(VecSF, @splat(8.0 / 9.0)),
    );
    const v_w2 = @mulAdd(
        VecSF,
        @mulAdd(
            VecSF,
            @mulAdd(
                VecSF,
                @as(VecSF, @splat(-7.0 / 6.0)),
                v_t,
                @as(VecSF, @splat(1.5)),
            ),
            v_t,
            @as(VecSF, @splat(0.5)),
        ),
        v_t,
        @as(VecSF, @splat(1.0 / 18.0)),
    );
    const v_w3 = @mulAdd(
        VecSF,
        @as(VecSF, @splat(7.0 / 18.0)),
        v_t,
        @as(VecSF, @splat(-1.0 / 3.0)),
    ) * v_t2;
    return .{ v_w0, v_w1, v_w2, v_w3 };
}

inline fn cubicBSplineWeights4SIMD(v_t: VecSF) [4]VecSF {
    const v_t2 = v_t * v_t;
    const v_one_minus_t = @as(VecSF, @splat(1.0)) - v_t;
    const v_inv_6: VecSF = @splat(1.0 / 6.0);
    const v_w0 = v_one_minus_t * v_one_minus_t * v_one_minus_t * v_inv_6;
    const v_w1 = @mulAdd(
        VecSF,
        @mulAdd(VecSF, @as(VecSF, @splat(0.5)), v_t, @as(VecSF, @splat(-1.0))),
        v_t2,
        @as(VecSF, @splat(4.0 / 6.0)),
    );
    const v_w2 = @mulAdd(
        VecSF,
        @mulAdd(
            VecSF,
            @mulAdd(VecSF, @as(VecSF, @splat(-0.5)), v_t, @as(VecSF, @splat(0.5))),
            v_t,
            @as(VecSF, @splat(0.5)),
        ),
        v_t,
        v_inv_6,
    );
    const v_w3 = v_t2 * v_t * v_inv_6;
    return .{ v_w0, v_w1, v_w2, v_w3 };
}

fn samp4TapWide(
    comptime C: usize,
    comptime sample: texturetypes.TexSamp,
    comptime mode: texturetypes.TexSampMode,
    tex: anytype,
    v_tex_x_i: VecSI,
    v_tex_y_i: VecSI,
    v_tex_x_frac: VecSF,
    v_tex_y_frac: VecSF,
) [C]VecSF {
    const TAP = 4;
    const tap_offset = @divTrunc(@as(isize, @intCast(TAP)), 2) - 1;
    const unit_sum = (mode == .direct) and (sample == .cubic_catmull_rom or
        sample == .cubic_mitchell_netravali or
        sample == .cubic_bspline);

    const tex_x_frac_arr: [S]F = v_tex_x_frac;
    const tex_y_frac_arr: [S]F = v_tex_y_frac;

    const lut = switch (sample) {
        .cubic_catmull_rom => textureops_common.catmull_rom_lut,
        .cubic_mitchell_netravali => textureops_common.mitchell_netravali_lut,
        .cubic_bspline => textureops_common.cubic_bspline_lut,
        .lanczos2 => textureops_common.lanczos2_lut,
        else => unreachable,
    };

    var v_samp_coeff_sum: VecSF = @splat(1.0);
    const v_samp_coeffs = switch (mode) {
        .direct => blk: {
            const coeffs_x: [TAP]VecSF = switch (sample) {
                .cubic_catmull_rom => cubicCatmullRomWeights4SIMD(v_tex_x_frac),
                .cubic_mitchell_netravali => cubicMitchellNetravaliWeights4SIMD(
                    v_tex_x_frac,
                ),
                .cubic_bspline => cubicBSplineWeights4SIMD(v_tex_x_frac),
                .lanczos2 => .{
                    lanczos2CoeffSIMD(v_tex_x_frac + @as(VecSF, @splat(1.0))),
                    lanczos2CoeffSIMD(v_tex_x_frac),
                    lanczos2CoeffSIMD(v_tex_x_frac - @as(VecSF, @splat(1.0))),
                    lanczos2CoeffSIMD(v_tex_x_frac - @as(VecSF, @splat(2.0))),
                },
                else => unreachable,
            };

            const coeffs_y: [TAP]VecSF = switch (sample) {
                .cubic_catmull_rom => cubicCatmullRomWeights4SIMD(v_tex_y_frac),
                .cubic_mitchell_netravali => cubicMitchellNetravaliWeights4SIMD(
                    v_tex_y_frac,
                ),
                .cubic_bspline => cubicBSplineWeights4SIMD(v_tex_y_frac),
                .lanczos2 => .{
                    lanczos2CoeffSIMD(v_tex_y_frac + @as(VecSF, @splat(1.0))),
                    lanczos2CoeffSIMD(v_tex_y_frac),
                    lanczos2CoeffSIMD(v_tex_y_frac - @as(VecSF, @splat(1.0))),
                    lanczos2CoeffSIMD(v_tex_y_frac - @as(VecSF, @splat(2.0))),
                },
                else => unreachable,
            };

            if (!unit_sum) {
                const sum_x = (coeffs_x[0] + coeffs_x[1]) +
                    (coeffs_x[2] + coeffs_x[3]);
                const sum_y = (coeffs_y[0] + coeffs_y[1]) +
                    (coeffs_y[2] + coeffs_y[3]);
                v_samp_coeff_sum = sum_x * sum_y;
            }

            break :blk [2][TAP]VecSF{ coeffs_x, coeffs_y };
        },
        .lut => blk: {
            var coeffs_x_arr: [TAP][S]F = undefined;
            var coeffs_y_arr: [TAP][S]F = undefined;
            const lut_size_f = @as(F, @floatFromInt(lut_size - 1));

            for (0..S) |ii| {
                const tex_x_lut = tex_x_frac_arr[ii] * lut_size_f;
                const tex_y_lut = tex_y_frac_arr[ii] * lut_size_f;
                const ix = @as(usize, @intFromFloat(tex_x_lut));
                const iy = @as(usize, @intFromFloat(tex_y_lut));

                inline for (0..TAP) |kk| {
                    coeffs_x_arr[kk][ii] = lut[ix][kk];
                    coeffs_y_arr[kk][ii] = lut[iy][kk];
                }
            }

            var samp_coeff_sum_arr: [S]F = @splat(0.0);

            for (0..S) |ii| {
                var sum: F = 0.0;
                const tex_x_lut = tex_x_frac_arr[ii] * lut_size_f;
                const tex_y_lut = tex_y_frac_arr[ii] * lut_size_f;
                const ix = @as(usize, @intFromFloat(tex_x_lut));
                const iy = @as(usize, @intFromFloat(tex_y_lut));

                for (0..TAP) |jj| {
                    for (0..TAP) |kk| {
                        sum += lut[ix][kk] * lut[iy][jj];
                    }
                }
                samp_coeff_sum_arr[ii] = sum;
            }
            v_samp_coeff_sum = samp_coeff_sum_arr;

            var coeffs_x: [TAP]VecSF = undefined;
            var coeffs_y: [TAP]VecSF = undefined;

            inline for (0..TAP) |kk| {
                coeffs_x[kk] = coeffs_x_arr[kk];
                coeffs_y[kk] = coeffs_y_arr[kk];
            }

            break :blk [2][TAP]VecSF{ coeffs_x, coeffs_y };
        },
        .lut_lerp => blk: {
            var coeffs_x_arr: [TAP][S]F = undefined;
            var coeffs_y_arr: [TAP][S]F = undefined;
            var samp_coeff_sum_arr: [S]F = @splat(0.0);

            for (0..S) |ii| {
                const coeffs_x_lane = textureops_common.getLerpSampCoeffs(
                    TAP,
                    lut,
                    tex_x_frac_arr[ii],
                );
                const coeffs_y_lane = textureops_common.getLerpSampCoeffs(
                    TAP,
                    lut,
                    tex_y_frac_arr[ii],
                );

                var sum: F = 0.0;
                inline for (0..TAP) |kk| {
                    coeffs_x_arr[kk][ii] = coeffs_x_lane[kk];
                    coeffs_y_arr[kk][ii] = coeffs_y_lane[kk];
                }

                for (0..TAP) |jj| {
                    for (0..TAP) |kk| {
                        sum += coeffs_x_lane[kk] * coeffs_y_lane[jj];
                    }
                }
                samp_coeff_sum_arr[ii] = sum;
            }
            v_samp_coeff_sum = samp_coeff_sum_arr;

            var coeffs_x: [TAP]VecSF = undefined;
            var coeffs_y: [TAP]VecSF = undefined;
            inline for (0..TAP) |kk| {
                coeffs_x[kk] = coeffs_x_arr[kk];
                coeffs_y[kk] = coeffs_y_arr[kk];
            }

            break :blk [2][TAP]VecSF{ coeffs_x, coeffs_y };
        },
    };

    return sampConvoWide(
        C,
        TAP,
        unit_sum,
        tex,
        v_tex_x_i,
        v_tex_y_i,
        tap_offset,
        v_samp_coeffs[0],
        v_samp_coeffs[1],
        v_samp_coeff_sum,
    );
}

fn samp6TapWide(
    comptime C: usize,
    comptime sample: texturetypes.TexSamp,
    comptime mode: texturetypes.TexSampMode,
    tex: anytype,
    v_tex_x_i: VecSI,
    v_tex_y_i: VecSI,
    v_tex_x_frac: VecSF,
    v_tex_y_frac: VecSF,
) [C]VecSF {
    const TAP = 6;
    const tap_offset = @divTrunc(@as(isize, @intCast(TAP)), 2) - 1;
    const unit_sum = (mode == .direct) and (sample == .quintic_bspline);

    const tex_x_frac_arr: [S]F = v_tex_x_frac;
    const tex_y_frac_arr: [S]F = v_tex_y_frac;

    const lut = switch (sample) {
        .lanczos3 => textureops_common.lanczos3_lut,
        .quintic_bspline => textureops_common.quintic_bspline_lut,
        else => unreachable,
    };

    var v_samp_coeff_sum: VecSF = @splat(0.0);
    const v_samp_coeffs = switch (mode) {
        .direct => blk: {
            const v_kernel: *const fn (VecSF) VecSF = switch (sample) {
                .lanczos3 => lanczos3CoeffSIMD,
                .quintic_bspline => quinticBSplineCoeffSIMD,
                else => unreachable,
            };

            const coeffs_x = [TAP]VecSF{
                v_kernel(v_tex_x_frac + @as(VecSF, @splat(2.0))),
                v_kernel(v_tex_x_frac + @as(VecSF, @splat(1.0))),
                v_kernel(v_tex_x_frac),
                v_kernel(v_tex_x_frac - @as(VecSF, @splat(1.0))),
                v_kernel(v_tex_x_frac - @as(VecSF, @splat(2.0))),
                v_kernel(v_tex_x_frac - @as(VecSF, @splat(3.0))),
            };

            const coeffs_y = [TAP]VecSF{
                v_kernel(v_tex_y_frac + @as(VecSF, @splat(2.0))),
                v_kernel(v_tex_y_frac + @as(VecSF, @splat(1.0))),
                v_kernel(v_tex_y_frac),
                v_kernel(v_tex_y_frac - @as(VecSF, @splat(1.0))),
                v_kernel(v_tex_y_frac - @as(VecSF, @splat(2.0))),
                v_kernel(v_tex_y_frac - @as(VecSF, @splat(3.0))),
            };

            inline for (0..TAP) |jj| {
                inline for (0..TAP) |ii| {
                    v_samp_coeff_sum += coeffs_x[ii] * coeffs_y[jj];
                }
            }

            break :blk [2][TAP]VecSF{ coeffs_x, coeffs_y };
        },
        .lut => blk: {
            var coeffs_x_arr: [TAP][S]F = undefined;
            var coeffs_y_arr: [TAP][S]F = undefined;
            var samp_coeff_sum_arr: [S]F = @splat(0.0);
            const lut_size_f = @as(F, @floatFromInt(lut_size - 1));

            for (0..S) |ii| {
                const tex_x_lut = tex_x_frac_arr[ii] * lut_size_f;
                const tex_y_lut = tex_y_frac_arr[ii] * lut_size_f;
                const ix = @as(usize, @intFromFloat(tex_x_lut));
                const iy = @as(usize, @intFromFloat(tex_y_lut));
                var sum: F = 0.0;

                inline for (0..TAP) |kk| {
                    coeffs_x_arr[kk][ii] = lut[ix][kk];
                    coeffs_y_arr[kk][ii] = lut[iy][kk];
                }

                for (0..TAP) |jj| {
                    for (0..TAP) |kk| {
                        sum += lut[ix][kk] * lut[iy][jj];
                    }
                }

                samp_coeff_sum_arr[ii] = sum;
            }
            v_samp_coeff_sum = samp_coeff_sum_arr;

            var coeffs_x: [TAP]VecSF = undefined;
            var coeffs_y: [TAP]VecSF = undefined;
            inline for (0..TAP) |kk| {
                coeffs_x[kk] = coeffs_x_arr[kk];
                coeffs_y[kk] = coeffs_y_arr[kk];
            }

            break :blk [2][TAP]VecSF{ coeffs_x, coeffs_y };
        },
        .lut_lerp => blk: {
            var coeffs_x_arr: [TAP][S]F = undefined;
            var coeffs_y_arr: [TAP][S]F = undefined;
            var samp_coeff_sum_arr: [S]F = @splat(0.0);

            for (0..S) |ii| {
                const coeffs_x_lane = textureops_common.getLerpSampCoeffs(
                    TAP,
                    lut,
                    tex_x_frac_arr[ii],
                );

                const coeffs_y_lane = textureops_common.getLerpSampCoeffs(
                    TAP,
                    lut,
                    tex_y_frac_arr[ii],
                );

                var sum: F = 0.0;
                inline for (0..TAP) |kk| {
                    coeffs_x_arr[kk][ii] = coeffs_x_lane[kk];
                    coeffs_y_arr[kk][ii] = coeffs_y_lane[kk];
                }

                for (0..TAP) |jj| {
                    for (0..TAP) |kk| {
                        sum += coeffs_x_lane[kk] * coeffs_y_lane[jj];
                    }
                }

                samp_coeff_sum_arr[ii] = sum;
            }

            v_samp_coeff_sum = samp_coeff_sum_arr;

            var coeffs_x: [TAP]VecSF = undefined;
            var coeffs_y: [TAP]VecSF = undefined;

            inline for (0..TAP) |kk| {
                coeffs_x[kk] = coeffs_x_arr[kk];
                coeffs_y[kk] = coeffs_y_arr[kk];
            }

            break :blk [2][TAP]VecSF{ coeffs_x, coeffs_y };
        },
    };

    return sampConvoWide(
        C,
        TAP,
        unit_sum,
        tex,
        v_tex_x_i,
        v_tex_y_i,
        tap_offset,
        v_samp_coeffs[0],
        v_samp_coeffs[1],
        v_samp_coeff_sum,
    );
}

// --------------------------------------------------------------------------
// Lane SIMD Strategy
// --------------------------------------------------------------------------

pub inline fn sampLinearOneLane(
    comptime C: usize,
    tex: anytype,
    tex_x_i: isize,
    tex_y_i: isize,
    tex_x_frac: F,
    tex_y_frac: F,
) [C]F {
    const samp_coeff_x = [2]F{ 1.0 - tex_x_frac, tex_x_frac };
    const samp_coeff_y = [2]F{ 1.0 - tex_y_frac, tex_y_frac };
    return sampConvoOneLane(
        C,
        2,
        tex,
        tex_x_i,
        tex_y_i,
        samp_coeff_x,
        samp_coeff_y,
    );
}

inline fn sampConvoOneLane(
    comptime C: usize,
    comptime TAP: usize,
    tex: anytype,
    tex_x_i: isize,
    tex_y_i: isize,
    samp_coeff_x: [TAP]F,
    samp_coeff_y: [TAP]F,
) [C]F {
    @setEvalBranchQuota(eval_branch_quota);
    const T = @TypeOf(tex.array.slice[0]);
    const tap_offset = @as(isize, @intCast(TAP)) / 2 - 1;
    const tex_start_x = tex_x_i - tap_offset;
    const tex_start_y = tex_y_i - tap_offset;

    const tex_cols = @as(isize, @intCast(tex.cols_num));
    const tex_rows = @as(isize, @intCast(tex.rows_num));

    var samp_res: [C]F = @splat(0.0);

    if (tex_start_x >= 0 and tex_start_x + @as(isize, @intCast(TAP)) <= tex_cols and
        tex_start_y >= 0 and tex_start_y + @as(isize, @intCast(TAP)) <= tex_rows)
    {
        const v_samp_coeff_x: @Vector(TAP, F) = samp_coeff_x;
        const v_samp_coeff_y: @Vector(TAP, F) = samp_coeff_y;
        const stride_y = tex.array.strides[1];

        const samp_coeff_sum = @reduce(.Add, v_samp_coeff_x) * @reduce(.Add, v_samp_coeff_y);

        const inv_samp_coeff_sum = if (@abs(samp_coeff_sum) > tol.tex.samp_coeff_sum)
            1.0 / samp_coeff_sum
        else
            1.0;

        inline for (0..TAP) |jj| {
            const wy_val = v_samp_coeff_y[jj];
            const row_off =
                @as(usize, @intCast(tex_start_y + @as(isize, @intCast(jj)))) *
                stride_y +
                @as(usize, @intCast(tex_start_x));

            inline for (0..C) |ch| {
                const plane_slice = tex.array.getPlaneSlice(ch);
                const v_row_raw: @Vector(TAP, T) =
                    plane_slice[row_off..][0..TAP].*;

                const v_row: @Vector(TAP, F) = switch (@typeInfo(T)) {
                    .int => @floatFromInt(v_row_raw),
                    .float => @floatCast(v_row_raw),
                    else => @compileError("Unsupped tex storage type."),
                };
                const row_sum = @reduce(.Add, v_row * v_samp_coeff_x);
                samp_res[ch] += row_sum * wy_val;
            }
        }

        inline for (0..C) |ch| {
            samp_res[ch] *= inv_samp_coeff_sum;
        }
    } else {
        var samp_coeff_sum: F = 0.0;
        for (0..TAP) |jj| {
            for (0..TAP) |ii| {
                const w = samp_coeff_x[ii] * samp_coeff_y[jj];

                const px = textureops_common.getPx(
                    C,
                    tex,
                    tex_start_x + @as(isize, @intCast(ii)),
                    tex_start_y + @as(isize, @intCast(jj)),
                );

                inline for (0..C) |ch| {
                    samp_res[ch] += px[ch] * w;
                }
                samp_coeff_sum += w;
            }
        }
        if (@abs(samp_coeff_sum) > tol.tex.samp_coeff_sum) {
            inline for (0..C) |ch| {
                samp_res[ch] /= samp_coeff_sum;
            }
        }
    }

    return samp_res;
}

fn samp4TapOneLane(
    comptime C: usize,
    comptime sample: texturetypes.TexSamp,
    comptime mode: texturetypes.TexSampMode,
    tex: anytype,
    tex_x_i: isize,
    tex_y_i: isize,
    tex_x_frac: F,
    tex_y_frac: F,
) [C]F {
    const TAP = 4;

    const coeff_fun = switch (sample) {
        .cubic_catmull_rom => textureops_common.cubicCoeffCatmullRom,
        .cubic_mitchell_netravali => textureops_common.cubicCoeffMitchellNetravali,
        .cubic_bspline => textureops_common.cubicBSplineCoeff,
        .lanczos2 => textureops_common.lanczos2Coeff,
        else => unreachable,
    };

    const lut = switch (sample) {
        .cubic_catmull_rom => textureops_common.catmull_rom_lut,
        .cubic_mitchell_netravali => textureops_common.mitchell_netravali_lut,
        .cubic_bspline => textureops_common.cubic_bspline_lut,
        .lanczos2 => textureops_common.lanczos2_lut,
        else => unreachable,
    };

    return switch (mode) {
        .direct => blk: {
            const coeffs_x = .{
                coeff_fun(tex_x_frac + 1),
                coeff_fun(tex_x_frac),
                coeff_fun(tex_x_frac - 1),
                coeff_fun(tex_x_frac - 2),
            };
            const coeffs_y = .{
                coeff_fun(tex_y_frac + 1),
                coeff_fun(tex_y_frac),
                coeff_fun(tex_y_frac - 1),
                coeff_fun(tex_y_frac - 2),
            };

            break :blk sampConvoOneLane(
                C,
                TAP,
                tex,
                tex_x_i,
                tex_y_i,
                coeffs_x,
                coeffs_y,
            );
        },
        .lut => blk: {
            const lut_size_f = @as(F, @floatFromInt(lut_size - 1));
            const idx_x = @as(usize, @intFromFloat(tex_x_frac * lut_size_f));
            const idx_y = @as(usize, @intFromFloat(tex_y_frac * lut_size_f));

            break :blk sampConvoOneLane(
                C,
                TAP,
                tex,
                tex_x_i,
                tex_y_i,
                lut[idx_x],
                lut[idx_y],
            );
        },
        .lut_lerp => blk: {
            const coeffs_x = textureops_common.getLerpSampCoeffs(TAP, lut, tex_x_frac);
            const coeffs_y = textureops_common.getLerpSampCoeffs(TAP, lut, tex_y_frac);

            break :blk sampConvoOneLane(
                C,
                TAP,
                tex,
                tex_x_i,
                tex_y_i,
                coeffs_x,
                coeffs_y,
            );
        },
    };
}

fn samp6TapOneLane(
    comptime C: usize,
    comptime sample: texturetypes.TexSamp,
    comptime mode: texturetypes.TexSampMode,
    tex: anytype,
    tex_x_i: isize,
    tex_y_i: isize,
    tex_x_frac: F,
    tex_y_frac: F,
) [C]F {
    const TAP = 6;

    const coeff_fun = switch (sample) {
        .lanczos3 => textureops_common.lanczos3Coeff,
        .quintic_bspline => textureops_common.quinticBSplineCoeff,
        else => unreachable,
    };

    const lut = switch (sample) {
        .lanczos3 => textureops_common.lanczos3_lut,
        .quintic_bspline => textureops_common.quintic_bspline_lut,
        else => unreachable,
    };

    return switch (mode) {
        .direct => blk: {
            const coeffs_x = .{
                coeff_fun(tex_x_frac + 2),
                coeff_fun(tex_x_frac + 1),
                coeff_fun(tex_x_frac),
                coeff_fun(tex_x_frac - 1),
                coeff_fun(tex_x_frac - 2),
                coeff_fun(tex_x_frac - 3),
            };
            const coeffs_y = .{
                coeff_fun(tex_y_frac + 2),
                coeff_fun(tex_y_frac + 1),
                coeff_fun(tex_y_frac),
                coeff_fun(tex_y_frac - 1),
                coeff_fun(tex_y_frac - 2),
                coeff_fun(tex_y_frac - 3),
            };

            break :blk sampConvoOneLane(
                C,
                TAP,
                tex,
                tex_x_i,
                tex_y_i,
                coeffs_x,
                coeffs_y,
            );
        },
        .lut => blk: {
            const lut_size_f = @as(F, @floatFromInt(lut_size - 1));
            const idx_x = @as(usize, @intFromFloat(tex_x_frac * lut_size_f));
            const idx_y = @as(usize, @intFromFloat(tex_y_frac * lut_size_f));

            break :blk sampConvoOneLane(
                C,
                TAP,
                tex,
                tex_x_i,
                tex_y_i,
                lut[idx_x],
                lut[idx_y],
            );
        },
        .lut_lerp => blk: {
            const coeffs_x = textureops_common.getLerpSampCoeffs(TAP, lut, tex_x_frac);
            const coeffs_y = textureops_common.getLerpSampCoeffs(TAP, lut, tex_y_frac);

            break :blk sampConvoOneLane(
                C,
                TAP,
                tex,
                tex_x_i,
                tex_y_i,
                coeffs_x,
                coeffs_y,
            );
        },
    };
}

// --------------------------------------------------------------------------
// Shared Infra & Helpers
// --------------------------------------------------------------------------

inline fn texelBlockToFloat(
    comptime LEN: usize,
    comptime T: type,
    v_vals: @Vector(LEN, T),
) @Vector(LEN, F) {
    return switch (@typeInfo(T)) {
        .int => @as(@Vector(LEN, F), @floatFromInt(v_vals)),
        .float => @as(@Vector(LEN, F), @floatCast(v_vals)),
        else => @compileError("Unsupped tex storage type."),
    };
}

inline fn texelVecToFloat(comptime T: type, v_vals: @Vector(S, T)) VecSF {
    return switch (@typeInfo(T)) {
        .int => @as(VecSF, @floatFromInt(v_vals)),
        .float => @as(VecSF, @floatCast(v_vals)),
        else => @compileError("Unsupped tex storage type."),
    };
}

inline fn texelScalToFloat(comptime T: type, val: T) F {
    return switch (@typeInfo(T)) {
        .int => @as(F, @floatFromInt(val)),
        .float => @as(F, @floatCast(val)),
        else => @compileError("Unsupped tex storage type."),
    };
}

inline fn loadTap(comptime T: type, slice: []const T, v_offsets: VecSU) VecSF {
    const first_off = v_offsets[0];
    const v_expected = @as(VecSU, @splat(first_off)) + std.simd.iota(usize, S);
    const is_contiguous = @reduce(.And, v_offsets == v_expected);

    var vals: [S]F = undefined;
    if (is_contiguous) {
        const raw_vals: @Vector(S, T) = slice[first_off..][0..S].*;
        return texelVecToFloat(T, raw_vals);
    } else {
        const offsets_arr: [S]usize = v_offsets;
        for (0..S) |ii| {
            vals[ii] = texelScalToFloat(T, slice[offsets_arr[ii]]);
        }
        return vals;
    }
}

fn cubicCoeffCatmullRomSIMD(v_x: VecSF) VecSF {
    const v_ax = @abs(v_x);
    const v_splat_one: VecSF = @splat(1.0);
    const v_splat_two: VecSF = @splat(2.0);

    const v_mask_inner = v_ax <= v_splat_one;
    const v_mask_outer = (v_ax < v_splat_two) & !v_mask_inner;

    const v_w1 =
        ((@as(VecSF, @splat(1.5)) * v_ax -
            @as(VecSF, @splat(2.5))) * v_ax +
            @as(VecSF, @splat(0.0))) * v_ax +
        v_splat_one;
    const v_w2 =
        ((-@as(VecSF, @splat(0.5)) * v_ax +
            @as(VecSF, @splat(2.5))) * v_ax -
            @as(VecSF, @splat(4.0))) * v_ax +
        v_splat_two;

    var samp_res = @select(
        F,
        v_mask_inner,
        v_w1,
        @as(VecSF, @splat(0.0)),
    );
    samp_res = @select(F, v_mask_outer, v_w2, samp_res);
    return samp_res;
}

fn cubicCoeffMitchellNetravaliSIMD(v_x: VecSF) VecSF {
    const v_r = @abs(v_x);
    const B = 1.0 / 3.0;
    const C = 1.0 / 3.0;
    const v_splat_one: VecSF = @splat(1.0);
    const v_splat_two: VecSF = @splat(2.0);

    const v_mask_inner = v_r < v_splat_one;
    const v_mask_outer = (v_r < v_splat_two) & !v_mask_inner;

    const v_w1 = ((@as(VecSF, @splat(12.0 - 9.0 * B - 6.0 * C)) * v_r * v_r * v_r +
        @as(VecSF, @splat(-18.0 + 12.0 * B + 6.0 * C)) * v_r * v_r +
        @as(VecSF, @splat(6.0 - 2.0 * B))) / @as(VecSF, @splat(6.0)));

    const v_w2 = ((@as(VecSF, @splat(-B - 6.0 * C)) * v_r * v_r * v_r +
        @as(VecSF, @splat(6.0 * B + 30.0 * C)) * v_r * v_r +
        @as(VecSF, @splat(-12.0 * B - 48.0 * C)) * v_r +
        @as(VecSF, @splat(8.0 * B + 24.0 * C))) / @as(VecSF, @splat(6.0)));

    var samp_res = @select(F, v_mask_inner, v_w1, @as(VecSF, @splat(0.0)));
    samp_res = @select(F, v_mask_outer, v_w2, samp_res);
    return samp_res;
}

fn cubicBSplineCoeffSIMD(v_x: VecSF) VecSF {
    const v_r = @abs(v_x);
    const v_splat_one: VecSF = @splat(1.0);
    const v_splat_two: VecSF = @splat(2.0);

    const v_mask_inner = v_r < v_splat_one;
    const v_mask_outer = (v_r < v_splat_two) & !v_mask_inner;

    const v_w1 = (@as(VecSF, @splat(3.0)) * v_r * v_r * v_r -
        @as(VecSF, @splat(6.0)) * v_r * v_r +
        @as(VecSF, @splat(4.0))) / @as(VecSF, @splat(6.0));

    const v_t = v_splat_two - v_r;
    const v_w2 = v_t * v_t * v_t / @as(VecSF, @splat(6.0));

    var samp_res = @select(F, v_mask_inner, v_w1, @as(VecSF, @splat(0.0)));
    samp_res = @select(F, v_mask_outer, v_w2, samp_res);
    return samp_res;
}

fn lanczos3CoeffSIMD(v_x: VecSF) VecSF {
    const v_ax = @abs(v_x);
    var samp_res_arr: [S]F = undefined;
    const ax_arr: [S]F = v_ax;
    for (0..S) |ii| {
        samp_res_arr[ii] = textureops_common.lanczos3Coeff(ax_arr[ii]);
    }
    return samp_res_arr;
}

fn lanczos2CoeffSIMD(v_x: VecSF) VecSF {
    const x_arr: [S]F = v_x;
    var samp_res_arr: [S]F = undefined;
    for (0..S) |ii| {
        samp_res_arr[ii] = textureops_common.lanczos2Coeff(x_arr[ii]);
    }
    return samp_res_arr;
}

fn quinticBSplineCoeffSIMD(v_x: VecSF) VecSF {
    const v_r = @abs(v_x);
    const v_splat_zero: VecSF = @splat(0.0);
    const v_splat_one: VecSF = @splat(1.0);
    const v_splat_two: VecSF = @splat(2.0);
    const v_splat_three: VecSF = @splat(3.0);

    const v_mask_inner = v_r <= v_splat_one;
    const v_mask_middle = (v_r <= v_splat_two) & !v_mask_inner;
    const v_mask_outer = (v_r < v_splat_three) & !v_mask_inner & !v_mask_middle;

    const v_w1 = ((((-@as(VecSF, @splat(1.0 / 12.0)) * v_r +
        @as(VecSF, @splat(1.0 / 4.0))) *
        v_r + v_splat_zero) * v_r - @as(VecSF, @splat(1.0 / 2.0))) * v_r +
        v_splat_zero) * v_r + @as(VecSF, @splat(11.0 / 20.0));

    const v_t = v_r - v_splat_one;
    const v_w2 = (((((@as(VecSF, @splat(1.0 / 24.0)) * v_t -
        @as(VecSF, @splat(1.0 / 6.0))) *
        v_t + @as(VecSF, @splat(1.0 / 6.0))) *
        v_t + @as(VecSF, @splat(1.0 / 6.0))) * v_t -
        @as(VecSF, @splat(5.0 / 12.0))) * v_t + @as(VecSF, @splat(13.0 / 60.0)));

    const v_u = v_r - v_splat_two;
    const v_w3 = (((((@as(VecSF, @splat(-1.0 / 120.0)) * v_u +
        @as(VecSF, @splat(1.0 / 24.0))) * v_u - @as(VecSF, @splat(1.0 / 12.0))) * v_u +
        @as(VecSF, @splat(1.0 / 12.0))) * v_u - @as(VecSF, @splat(1.0 / 24.0))) *
        v_u + @as(VecSF, @splat(1.0 / 120.0)));

    var samp_res = @select(F, v_mask_inner, v_w1, @as(VecSF, @splat(0.0)));
    samp_res = @select(F, v_mask_middle, v_w2, samp_res);
    samp_res = @select(F, v_mask_outer, v_w3, samp_res);
    return samp_res;
}

test "sampWideMasked all 256 masks with poisoned inactive UVs" {
    const alloc = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 32;
    var img = try texturetypes.TexDataFix(u8, 1).init(alloc, rows, cols);
    defer img.deinit(alloc);
    for (0..rows) |rr| {
        for (0..cols) |cc| {
            img.setVal(0, rr, cc, @intCast((rr * 37 + cc * 17 + rr * cc * 3) % 256));
        }
    }
    const samp_cfg = comptime (texturetypes.TexSampConfig{
        .sample = .cubic_catmull_rom,
        .mode = .direct,
    }).sanitise();

    const nan_val = std.math.nan(F);
    const inf_val = std.math.inf(F);
    const poisons = [_]F{ nan_val, inf_val, -inf_val, 1.0e9, -1.0e9 };

    const mask_count: usize = @as(usize, 1) << S;
    for (0..mask_count) |mask_bits| {
        var mask_arr: [S]bool = undefined;
        var u_arr: [S]F = undefined;
        var v_arr: [S]F = undefined;
        for (0..S) |ll| {
            const active = ((mask_bits >> @intCast(ll)) & 1) != 0;
            mask_arr[ll] = active;
            if (active) {
                u_arr[ll] = (8.25 + @as(F, @floatFromInt(ll)) * 0.35) / 31.0;
                v_arr[ll] = (10.15 + @as(F, @floatFromInt(ll)) * 0.35) / 31.0;
            } else {
                u_arr[ll] = poisons[(mask_bits + ll) % poisons.len];
                v_arr[ll] = poisons[(mask_bits + ll + 2) % poisons.len];
            }
        }
        const v_mask: VecSB = mask_arr;
        const v_u: VecSF = u_arr;
        const v_v: VecSF = v_arr;
        const res = sampWideMasked(1, samp_cfg, v_mask, img, v_u, v_v);
        const res_arr: [S]F = res[0];

        for (0..S) |ll| {
            if (!mask_arr[ll]) continue;
            const ref = sampOneLane(1, samp_cfg, img, u_arr[ll], v_arr[ll]);
            try std.testing.expectApproxEqAbs(ref[0], res_arr[ll], 1.0e-12);
        }
    }
}

test "sampWide 2D shared footprints and irregular packed fallback" {
    const alloc = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 32;
    var img = try texturetypes.TexDataFix(u8, 1).init(alloc, rows, cols);
    defer img.deinit(alloc);
    for (0..rows) |rr| {
        for (0..cols) |cc| {
            img.setVal(0, rr, cc, @intCast((rr * 53 + cc * 29 + 11) % 256));
        }
    }
    const cfg_cubic = comptime (texturetypes.TexSampConfig{
        .sample = .cubic_catmull_rom,
        .mode = .direct,
    }).sanitise();
    const cfg_quintic = comptime (texturetypes.TexSampConfig{
        .sample = .quintic_bspline,
        .mode = .direct,
    }).sanitise();

    const Pattern = struct { dx_step: F, dy_step: F, base_x: F, base_y: F };
    const patterns = [_]Pattern{
        .{ .dx_step = 0.0, .dy_step = 0.20, .base_x = 10.3, .base_y = 10.1 }, // 0x1
        .{ .dx_step = 0.20, .dy_step = 0.20, .base_x = 10.1, .base_y = 10.1 }, // 1x1
        .{ .dx_step = 0.35, .dy_step = 0.20, .base_x = 10.1, .base_y = 10.1 }, // 2x1
        .{ .dx_step = 0.0, .dy_step = 0.35, .base_x = 10.3, .base_y = 10.1 }, // 0x2
        .{ .dx_step = 0.20, .dy_step = 0.35, .base_x = 10.1, .base_y = 10.1 }, // 1x2
        .{ .dx_step = 0.35, .dy_step = 0.35, .base_x = 10.1, .base_y = 10.1 }, // 2x2
        .{ .dx_step = 0.0, .dy_step = 0.50, .base_x = 10.3, .base_y = 10.1 }, // 0x3
        .{ .dx_step = 0.75, .dy_step = 0.75, .base_x = 8.1, .base_y = 8.1 }, // irregular
        .{ .dx_step = 0.0, .dy_step = 1.0, .base_x = 12.4, .base_y = 8.2 }, // 90 deg
        .{ .dx_step = 0.5, .dy_step = 0.5, .base_x = 0.2, .base_y = 0.2 }, // boundary
    };

    for (patterns) |pat| {
        var u_arr: [S]F = undefined;
        var v_arr: [S]F = undefined;
        for (0..S) |ll| {
            const lf = @as(F, @floatFromInt(ll));
            u_arr[ll] = (pat.base_x + lf * pat.dx_step) / 31.0;
            v_arr[ll] = (pat.base_y + lf * pat.dy_step) / 31.0;
        }
        const v_u: VecSF = u_arr;
        const v_v: VecSF = v_arr;

        const res4 = sampWide(1, cfg_cubic, img, v_u, v_v);
        const res6 = sampWide(1, cfg_quintic, img, v_u, v_v);
        const res4_arr: [S]F = res4[0];
        const res6_arr: [S]F = res6[0];
        for (0..S) |ll| {
            const ref4 = sampOneLane(1, cfg_cubic, img, u_arr[ll], v_arr[ll]);
            const ref6 = sampOneLane(1, cfg_quintic, img, u_arr[ll], v_arr[ll]);
            try std.testing.expectApproxEqAbs(ref4[0], res4_arr[ll], 1.0e-12);
            try std.testing.expectApproxEqAbs(ref6[0], res6_arr[ll], 1.0e-12);
        }
    }
}
