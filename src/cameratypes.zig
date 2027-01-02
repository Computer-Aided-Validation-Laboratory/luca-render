// --------------------------------------------------------------------------------------
// Riley: A High Performance Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher)
// --------------------------------------------------------------------------------------
const shadertypes = @import("shadertypes.zig");
const lagomath = @import("lagomath");
const std = @import("std");
const rotation = @import("rotation.zig");
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;
const cameramodels = @import("cameramodels.zig");
const distortbounds = @import("distortbounds.zig");
const imageio = @import("imageio.zig");
const parachunkexec = @import("parachunkexec.zig");

/// Camera geometry, sampling, optics, and output options for rendering.
pub const CameraInput = struct {
    /// Sensor width and height, in pixels.
    pixels_num: [2]u32,
    /// Physical pixel pitch in the horizontal and vertical directions.
    pixels_size: [2]F,
    /// Camera centre in world space, regardless of `coord_sys`.
    pos_world: buildconfig.Vec3F,
    /// OpenGL-style camera-to-world rotation, regardless of `coord_sys`.
    rot_world: rotation.Rotation,
    /// World-space point defining the region-of-interest projection distance.
    roi_cent_world: buildconfig.Vec3F,
    /// Focal length in the same length units as `pixels_size`.
    focal_length: F,
    /// Samples per pixel axis; render input validation rejects zero.
    sub_sample: u32,
    /// Principal point in raster pixels (+x right, +y down). Null uses the sensor centre.
    principal_point_px: ?[2]F = null,
    background_value: F = 0.0,
    distort: cameramodels.DistortParams = .none,
    psf: cameramodels.PointSpreadFunc = .{ .pixel_box = .{} },
    /// Camera CSV convention; does not change the in-memory pose used for rendering.
    coord_sys: CameraCoordSys = .opengl,
    subpixel_center_map: SubPixelCenterMap = .per_tile,
    render_format: shadertypes.RenderFormat = .mono,
    /// Per-file encoding options used when disk output is requested.
    output_files: []const imageio.ImageSaveOpts = &.{
        .{ .format = .bmp, .file_bits = 8, .scaling = .none },
    },

    pub fn calcPrincipalPoint(self: CameraInput) [2]F {
        return self.principal_point_px orelse .{
            0.5 * @as(F, @floatFromInt(self.pixels_num[0])),
            0.5 * @as(F, @floatFromInt(self.pixels_num[1])),
        };
    }
};

/// Two independently configured cameras in stereo-pair order.
pub const StereoPairInput = struct {
    cameras: [2]CameraInput,
};

/// Camera CSV pose convention. Rendering uses an OpenGL-style in-memory pose for either tag.
pub const CameraCoordSys = enum {
    /// CSV stores the camera centre and camera-to-world rotation (+x right, +y up, −z forward).
    opengl,
    /// CSV stores world-to-camera extrinsics (+x right, +y down, +z forward).
    /// Loading converts to the in-memory pose while retaining this tag; saving converts back.
    opencv,
};

/// Storage policy for undistorted subpixel centres: cache the whole image or compute
/// centres per tile.
pub const SubPixelCenterMap = enum {
    full_in_mem,
    per_tile,
};

pub const IdealCenterCache = struct {
    /// SoA X plane indexed as `[row * width + col]` in raster pixels.
    x_plane: []F,
    /// SoA Y plane indexed as `[row * width + col]` in raster pixels.
    y_plane: []F,
    width: usize,
    height: usize,
    /// Margin on each side in subpixels (`halo_px * sub_sample`).
    halo_offset: usize,

    pub fn deinit(self: IdealCenterCache, allocator: std.mem.Allocator) void {
        allocator.free(self.x_plane);
        allocator.free(self.y_plane);
    }
};

/// Field-of-view size and per-axis pixel/length conversion at a reference plane.
/// The two-element quantities are ordered horizontal, then vertical.
pub const FOVScaling = struct {
    plane_dist: F,
    plane_size: [2]F,
    leng_per_pixel: [2]F,
    pixel_per_leng: [2]F,
};

/// World-space primary camera ray with unit-normalised direction.
pub const CameraRay = struct {
    origin: buildconfig.Vec3F,
    dir: buildconfig.Vec3F,
};

pub inline fn isNoDistort(distort: anytype) bool {
    return switch (distort) {
        .none => true,
        .poly => false,
        .brown_con_poly, .brown_con_ext_poly => false,
        else => false,
    };
}

pub fn CameraPreparedType(comptime CameraBackend: type) type {
    return struct {
        const Self = @This();

        pixels_num: [2]u32,
        pixels_size: [2]F,
        pos_world: buildconfig.Vec3F,
        rot_world: rotation.Rotation,
        roi_cent_world: buildconfig.Vec3F,
        focal_length: F,
        sub_sample: u32,
        principal_point_px: [2]F,
        background_value: F,
        sensor_size: [2]F,
        image_dims: [2]F,
        image_dist: F,
        cam_to_world_mat: buildconfig.Mat44F,
        world_to_cam_mat: buildconfig.Mat44F,
        distort: cameramodels.DistortModel,
        psf: cameramodels.PointSpreadFunc,
        prep_psf: cameramodels.PreparedPSF,
        coord_sys: CameraCoordSys,
        /// Cached undistorted centres in SoA planes (with PSF halo margin).
        /// Null for pinhole cameras and in `.per_tile` mode.
        ideal_center_cache: ?IdealCenterCache = null,
        subpixel_center_map: SubPixelCenterMap,
        render_format: shadertypes.RenderFormat = .mono,
        output_files: []const imageio.ImageSaveOpts = &.{
            .{ .format = .bmp, .file_bits = 8, .scaling = .none },
        },
        ideal_sensor_bounds: ?distortbounds.DistortBounds = null,

        pub fn init(
            allocator: std.mem.Allocator,
            input: CameraInput,
        ) !Self {
            return initImpl(allocator, null, 1, input);
        }

        pub fn initParallel(
            allocator: std.mem.Allocator,
            io: std.Io,
            workers_num: u16,
            input: CameraInput,
        ) !Self {
            return initImpl(allocator, io, workers_num, input);
        }

        fn initImpl(
            allocator: std.mem.Allocator,
            maybe_io: ?std.Io,
            workers_num: u16,
            input: CameraInput,
        ) !Self {
            const principal_point_px = input.calcPrincipalPoint();
            if (!std.math.isFinite(principal_point_px[0]) or
                !std.math.isFinite(principal_point_px[1])) return error.InvalidCameraPrincipalPoint;

            const distort = try cameramodels.DistortModel.init(input.distort);
            const subpixel_center_map = input.subpixel_center_map;
            const actual_sub_sample = if (input.sub_sample == 0)
                @as(u32, 2)
            else
                input.sub_sample;
            const sensor_size = calcSensorSize(
                input.pixels_num,
                input.pixels_size,
            );

            const pos_w = input.pos_world;
            const rot_matrix = input.rot_world.matrix;
            const image_dist: F = pos_w.sub(input.roi_cent_world).vecLen();

            const image_dims = [2]F{
                (image_dist / input.focal_length) * sensor_size[0],
                (image_dist / input.focal_length) * sensor_size[1],
            };

            var cam_to_world_mat = buildconfig.Mat44F.initIdentity();
            cam_to_world_mat.insertColVec(3, 0, 3, pos_w);
            cam_to_world_mat.insertSubMat(0, 0, 3, 3, rot_matrix);

            const world_to_cam_mat = lagomath.Mat44Ops.inv(F, cam_to_world_mat);
            const prep_psf = try cameramodels.PreparedPSF.init(
                allocator,
                input.psf,
                actual_sub_sample,
            );
            errdefer {
                var psf_tmp = prep_psf;
                psf_tmp.deinit(allocator);
            }

            const ideal_center_cache: ?IdealCenterCache = if (isNoDistort(distort))
                null
            else switch (subpixel_center_map) {
                .per_tile => null,
                .full_in_mem => blk: {
                    const halo_px: usize = @intCast(prep_psf.halo_px);
                    const sub_samp_u: usize = @intCast(actual_sub_sample);
                    const full_w = (@as(usize, input.pixels_num[0]) + 2 * halo_px) * sub_samp_u;
                    const full_h = (@as(usize, input.pixels_num[1]) + 2 * halo_px) * sub_samp_u;
                    const total = full_w * full_h;
                    const x_plane = try allocator.alloc(F, total);
                    errdefer allocator.free(x_plane);
                    const y_plane = try allocator.alloc(F, total);
                    break :blk .{
                        .x_plane = x_plane,
                        .y_plane = y_plane,
                        .width = full_w,
                        .height = full_h,
                        .halo_offset = halo_px * sub_samp_u,
                    };
                },
            };

            var self = Self{
                .pixels_num = input.pixels_num,
                .render_format = input.render_format,
                .output_files = input.output_files,
                .pixels_size = input.pixels_size,
                .pos_world = input.pos_world,
                .rot_world = input.rot_world,
                .roi_cent_world = input.roi_cent_world,
                .focal_length = input.focal_length,
                .sub_sample = actual_sub_sample,
                .principal_point_px = principal_point_px,
                .background_value = input.background_value,
                .sensor_size = sensor_size,
                .image_dims = image_dims,
                .image_dist = image_dist,
                .cam_to_world_mat = cam_to_world_mat,
                .world_to_cam_mat = world_to_cam_mat,
                .distort = distort,
                .psf = input.psf,
                .prep_psf = prep_psf,
                .coord_sys = input.coord_sys,
                .ideal_center_cache = ideal_center_cache,
                .subpixel_center_map = subpixel_center_map,
                .ideal_sensor_bounds = null,
            };
            errdefer {
                if (self.ideal_center_cache) |cache| {
                    cache.deinit(allocator);
                }
            }

            if (self.ideal_center_cache) |cache| {
                try self.populateIdealCenterCache(maybe_io, workers_num, cache.height);
            }

            self.ideal_sensor_bounds = if (isNoDistort(self.distort))
                null
            else
                try distortbounds.idealSensorBounds(&self, self.prep_psf.halo_px);

            return self;
        }

        pub fn deinit(
            self: *const Self,
            allocator: std.mem.Allocator,
        ) void {
            var prep_psf = self.prep_psf;
            prep_psf.deinit(allocator);
            if (self.ideal_center_cache) |cache| {
                cache.deinit(allocator);
            }
        }

        pub inline fn calcPinholeRasterPoint(
            self: *const Self,
            observed_x_px: F,
            observed_y_px: F,
        ) ![2]F {
            return CameraBackend.calcPinholeRasterPoint(
                self,
                observed_x_px,
                observed_y_px,
            );
        }

        pub inline fn calcPinholeRasterPointSIMD(
            self: *const Self,
            v_observed_x_px: buildconfig.VecSF,
            v_observed_y_px: buildconfig.VecSF,
            v_lane_active: buildconfig.VecSB,
        ) !struct { x: buildconfig.VecSF, y: buildconfig.VecSF } {
            return CameraBackend.calcPinholeRasterPointSIMD(
                self,
                v_observed_x_px,
                v_observed_y_px,
                v_lane_active,
            );
        }

        /// Fill tile-local subpixel rows in two planes (`x` then `y`),
        /// each spanning half the scratch slice with row stride `subpx_tile_size`.
        pub inline fn fillTileIdealCentersPerTile(
            self: *const Self,
            scratch_x_px_min: i32,
            scratch_x_px_max: i32,
            scratch_y_px_min: i32,
            scratch_y_px_max: i32,
            subpx_tile_size: usize,
            ideal_pixel_centers: []F,
        ) !void {
            return CameraBackend.fillTileIdealCentersPerTile(
                self,
                scratch_x_px_min,
                scratch_x_px_max,
                scratch_y_px_min,
                scratch_y_px_max,
                subpx_tile_size,
                ideal_pixel_centers,
            );
        }

        pub inline fn fillTileIdealCentersFullInMem(
            self: *const Self,
            scratch_x_px_min: i32,
            scratch_x_px_max: i32,
            scratch_y_px_min: i32,
            scratch_y_px_max: i32,
            subpx_tile_size: usize,
            ideal_pixel_centers: []F,
        ) !void {
            return CameraBackend.fillTileIdealCentersFullInMem(
                self,
                scratch_x_px_min,
                scratch_x_px_max,
                scratch_y_px_min,
                scratch_y_px_max,
                subpx_tile_size,
                ideal_pixel_centers,
            );
        }

        fn populateIdealCenterCache(
            self: *Self,
            maybe_io: ?std.Io,
            workers_num: u16,
            total_rows: usize,
        ) !void {
            if (total_rows == 0) {
                return;
            }
            if (maybe_io) |io| {
                if (workers_num > 1) {
                    const effective_workers: u16 = @intCast(@min(
                        @as(usize, workers_num),
                        total_rows,
                    ));
                    const grain_size = (total_rows + effective_workers - 1) /
                        effective_workers;
                    var chunk_exec = parachunkexec.ParaChunkExecutor.init(
                        io,
                        effective_workers,
                    );
                    var job_ctx = PopulateCacheJobCtx{
                        .camera = self,
                    };
                    try chunk_exec.runDynRangeWithWorkerErr(
                        @ptrCast(&job_ctx),
                        populateCacheWorkerJob,
                        total_rows,
                        grain_size,
                    );
                    return;
                }
            }
            try CameraBackend.fillIdealCenterCacheRows(self, 0, total_rows);
        }

        const PopulateCacheJobCtx = struct {
            camera: *Self,
        };

        fn populateCacheWorkerJob(
            ctx_ptr: *anyopaque,
            _: usize,
            row_start: usize,
            row_end: usize,
        ) anyerror!void {
            const job_ctx: *PopulateCacheJobCtx = @ptrCast(@alignCast(ctx_ptr));
            try CameraBackend.fillIdealCenterCacheRows(
                job_ctx.camera,
                row_start,
                row_end,
            );
        }

        pub fn calcFocalPx(self: *const Self) struct { fx: F, fy: F } {
            return .{
                .fx = self.focal_length / self.pixels_size[0],
                .fy = self.focal_length / self.pixels_size[1],
            };
        }

        pub fn calcRasterOffsets(self: *const Self) struct { x_off: F, y_off: F } {
            return .{
                .x_off = self.principal_point_px[0],
                .y_off = self.principal_point_px[1],
            };
        }

        pub inline fn rayFromIdealRasterPoint(
            self: *const Self,
            ideal_x_px: F,
            ideal_y_px: F,
        ) CameraRay {
            const focal_px = self.calcFocalPx();
            const offsets = self.calcRasterOffsets();
            const x_cam = (ideal_x_px - offsets.x_off) / focal_px.fx;
            const y_cam = -(ideal_y_px - offsets.y_off) / focal_px.fy;
            const rot = self.rot_world.matrix;
            const dx = rot.get(0, 0) * x_cam + rot.get(0, 1) * y_cam - rot.get(0, 2);
            const dy = rot.get(1, 0) * x_cam + rot.get(1, 1) * y_cam - rot.get(1, 2);
            const dz = rot.get(2, 0) * x_cam + rot.get(2, 1) * y_cam - rot.get(2, 2);
            const inv_len = 1.0 / @sqrt(dx * dx + dy * dy + dz * dz);
            return .{
                .origin = self.pos_world,
                .dir = lagomath.initVec3(F, dx * inv_len, dy * inv_len, dz * inv_len),
            };
        }

        pub inline fn rayFromObservedRasterPoint(
            self: *const Self,
            obs_x_px: F,
            obs_y_px: F,
        ) !CameraRay {
            if (isNoDistort(self.distort)) {
                return self.rayFromIdealRasterPoint(obs_x_px, obs_y_px);
            }
            const ideal = try self.calcPinholeRasterPoint(obs_x_px, obs_y_px);
            return self.rayFromIdealRasterPoint(ideal[0], ideal[1]);
        }
    };
}

fn calcSensorSize(pixels_num: [2]u32, pixels_size: [2]F) [2]F {
    return .{
        @as(F, @floatFromInt(pixels_num[0])) * pixels_size[0],
        @as(F, @floatFromInt(pixels_num[1])) * pixels_size[1],
    };
}

/// Selects the limiting axis when positioning a camera to fit projected bounds.
pub const FrameFitMode = enum(u32) {
    /// Fit both axes, using the farther of the two fit distances.
    contain = 0,
    /// Fill both axes, allowing one axis to extend beyond the frame.
    cover = 1,
    /// Fit the width only.
    horizontal = 2,
    /// Fit the height only.
    vertical = 3,
};

/// World-space position and camera-to-world rotation of a camera on an orbit.
pub const OrbitCam = struct {
    pos: buildconfig.Vec3F,
    rot: rotation.Rotation,
};

/// World-space positions and camera-to-world rotations of the two cameras in a stereo pair.
pub const StereoPairPosRot = struct {
    cam0_pos: buildconfig.Vec3F,
    cam0_rot: rotation.Rotation,
    cam1_pos: buildconfig.Vec3F,
    cam1_rot: rotation.Rotation,
};

/// Sensor and projection measurements at the camera's region-of-interest plane.
pub const CameraPlaneMetrics = struct {
    sensor_size: [2]F,
    focal_px: [2]F,
    principal_point_px: [2]F,
    roi_plane_dist: F,
    roi_plane_size: [2]F,
    avg_leng_per_pixel: F,
    avg_pixel_per_leng: F,
};
