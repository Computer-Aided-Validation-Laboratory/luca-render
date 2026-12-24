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

pub const MeshHitField = enum { coords_ref, coords_def, surf_norm };
pub const MeshHitSelection = std.EnumSet(MeshHitField);

/// Culled element-node geometry shared by the selected shaders for a mesh
/// frame. Positions are in world space; vectors use `[visible_element][xyz][local_node]`.
pub const MeshHitGeomPrepared = struct {
    selection: MeshHitSelection = MeshHitSelection.empty,
    coords_ref: ?lagomath.NDArray(F) = null,
    coords_def: ?lagomath.NDArray(F) = null,
    /// Surface normals; `map` maps visible element indices to array rows.
    surf_norm: ?lagomath.MappedNDArray(F) = null,
};
