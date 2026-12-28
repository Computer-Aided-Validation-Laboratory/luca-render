// --------------------------------------------------------------------------------------
// Luca: Shared Rendering Primitives and Image Formation Models for SIM
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
//
// Authors: scepticalrabbit (Lloyd Fletcher)
// --------------------------------------------------------------------------------------

//! Public Zig API for the Luca shared rendering core library.

pub const lagomath = @import("lagomath");

// --------------------------------------------------------------------------------------
// Core Modules
// --------------------------------------------------------------------------------------

pub const buildoptions = @import("buildoptions.zig");
pub const buildconfig = @import("buildconfig.zig");
pub const simdops = @import("simdops.zig");
pub const rotation = @import("rotation.zig");
pub const meshtypes = @import("meshtypes.zig");
pub const fieldtypes = @import("fieldtypes.zig");
pub const meshhit = @import("meshhit.zig");
pub const shapefun = @import("shapefun.zig");
pub const normals = @import("normals.zig");
pub const meshsubtess = @import("meshsubtess.zig");
pub const sceneops = @import("sceneops.zig");
pub const parachunkexec = @import("parachunkexec.zig");
pub const rendergroups = @import("rendergroups.zig");
pub const sobol = @import("sobol.zig");

// --------------------------------------------------------------------------------------
// Camera, Distortion & PSF Modules
// --------------------------------------------------------------------------------------

pub const cameratypes = @import("cameratypes.zig");
pub const cameraframeops = @import("cameraframeops.zig");
pub const cameraio = @import("cameraio.zig");
pub const cameramodels = @import("cameramodels.zig");
pub const cameraprojops = @import("cameraprojops.zig");
pub const distortbounds = @import("distortbounds.zig");

// --------------------------------------------------------------------------------------
// Texture, Speckle & Shader Modules
// --------------------------------------------------------------------------------------

pub const texturetypes = @import("texturetypes.zig");
pub const textureops = @import("textureops.zig");
pub const speckleconfig = @import("speckleconfig.zig");
pub const speckleparams = @import("speckleparams.zig");
pub const specklecoverage = @import("specklecoverage.zig");
pub const specklegeom = @import("specklegeom.zig");
pub const speckleops = @import("speckleops.zig");
pub const shadertypes = @import("shadertypes.zig");
pub const shaderops = @import("shaderops.zig");
pub const shadereval = @import("shadereval.zig");
pub const shaderfunc = @import("shaderfunc.zig");
pub const shaderpipe = @import("shaderpipe.zig");

// --------------------------------------------------------------------------------------
// Data I/O, Image Ops & Validation Modules
// --------------------------------------------------------------------------------------

pub const csvio = @import("csvio.zig");
pub const meshio = @import("meshio.zig");
pub const uvtypes = @import("uvtypes.zig");
pub const UVInput = uvtypes.UVInput;
pub const createUVStaticFromInput = uvtypes.createUVStaticFromInput;
pub const uvio = @import("uvio.zig");
pub const imageops = @import("imageops.zig");
pub const clibtiff = @import("clibtiff.zig");
pub const imageio = @import("imageio.zig");
pub const validatearrays = @import("validatearrays.zig");

// --------------------------------------------------------------------------------------
// Top-Level Re-Exports
// --------------------------------------------------------------------------------------

pub const F = buildconfig.F;
pub const Vec2F = buildconfig.Vec2F;
pub const Vec3F = buildconfig.Vec3F;
pub const Mat22F = buildconfig.Mat22F;
pub const Mat33F = buildconfig.Mat33F;
pub const Mat44F = buildconfig.Mat44F;
pub const Rotation = rotation.Rotation;

pub const MeshType = meshtypes.MeshType;
pub const NormalType = normals.NormalType;
pub const NormalInput = normals.NormalInput;
pub const NormalConnect = normals.NormalConnect;
pub const NormalStatic = normals.NormalStatic;
pub const IndexTable = meshtypes.IndexTable;
pub const Coords = meshtypes.Coords;
pub const Connect = meshtypes.Connect;
pub const Field = fieldtypes.Field;
pub const MeshInput = meshtypes.MeshInput;

pub const CameraInput = cameratypes.CameraInput;
pub const CameraRay = cameratypes.CameraRay;
pub const StereoPairInput = cameratypes.StereoPairInput;
pub const CameraCoordSys = cameratypes.CameraCoordSys;
pub const SubPixelCenterMap = cameratypes.SubPixelCenterMap;
pub const FOVScaling = cameratypes.FOVScaling;
pub const FrameFitMode = cameratypes.FrameFitMode;
pub const OrbitCam = cameratypes.OrbitCam;
pub const StereoPairPosRot = cameratypes.StereoPairPosRot;
pub const CameraPlaneMetrics = cameratypes.CameraPlaneMetrics;

pub const BrownConParams = cameramodels.BrownConParams;
pub const BrownConExtParams = cameramodels.BrownConExtParams;
pub const BrownConPoly = cameramodels.BrownConPoly;
pub const BrownConExtPolyParams = cameramodels.BrownConExtPolyParams;
pub const PolyMap = cameramodels.PolyMap;
pub const PolyMode = cameramodels.PolyMode;
pub const DistortParams = cameramodels.DistortParams;
pub const DistortModel = cameramodels.DistortModel;
pub const PointSpreadFunc = cameramodels.PointSpreadFunc;
pub const SeparablePSF = cameramodels.SeparablePSF;
pub const PixelBoxPSF = cameramodels.PixelBoxPSF;
pub const GaussianPSF = cameramodels.GaussianPSF;
pub const AnisotropicGaussianPSF = cameramodels.AnisotropicGaussianPSF;
pub const PreparedPSF = cameramodels.PreparedPSF;

pub const TexSamp = texturetypes.TexSamp;
pub const TexSampMode = texturetypes.TexSampMode;
pub const TexSampConfig = texturetypes.TexSampConfig;
pub const TexDataFix = texturetypes.TexDataFix;
pub const TexDataDyn = texturetypes.TexDataDyn;

pub const MeshShaderSetInput = shadertypes.MeshShaderSetInput;
pub const ShaderMonoInput = shadertypes.ShaderMonoInput;
pub const SpeckleInput = shadertypes.SpeckleInput;
pub const SpeckleParams = speckleparams.SpeckleParams;
pub const Disk2DParams = speckleparams.Disk2DParams;
pub const Gaussian2DParams = speckleparams.Gaussian2DParams;
pub const Perlin2DParams = speckleparams.Perlin2DParams;
pub const ShaderPipeInput = shadertypes.ShaderPipeInput;
pub const ShaderPipeStageInput = shadertypes.ShaderPipeStageInput;
pub const PipeSourceInput = shadertypes.PipeSourceInput;
pub const NodalInput = shadertypes.NodalInput;
pub const ElemInput = shadertypes.ElemInput;
pub const SobolSampler = sobol.SobolSampler;
pub const FuncInput = shadertypes.FuncInput;
pub const FuncMultiInput = shadertypes.FuncMultiInput;
pub const TexInput = shadertypes.TexInput;
pub const RenderFormat = shadertypes.RenderFormat;
pub const ScaleOver = shadertypes.ScaleOver;
pub const FuncCoordMode = shaderfunc.FuncCoordMode;
pub const FuncShaderBuiltin = shaderfunc.FuncShaderBuiltin;
pub const FuncShaderParams = shaderfunc.FuncShaderParams;
pub const FuncChannel = shadertypes.FuncChannel;
pub const RegisterKind = shaderpipe.RegisterKind;
pub const Register = shaderpipe.Register;
pub const ResolverOp = shaderpipe.ResolverOp;
pub const SpectralBandResponse = shaderpipe.SpectralBandResponse;
pub const ResolverInput = shaderpipe.ResolverInput;
pub const LookupTable = shaderpipe.LookupTable;
pub const ScaleStrategy = imageops.ScaleStrategy;

pub const SimDataFiles = meshio.SimDataFiles;
pub const SimData = meshio.SimData;
pub const UVMap = uvio.UVMap;
pub const ImageFormat = imageio.ImageFormat;
pub const ImageSaveOpts = imageio.ImageSaveOpts;
pub const CodePacking = imageio.CodePacking;
pub const LoadedCamera = cameraio.LoadedCamera;
pub const LoadedStereoPair = cameraio.LoadedStereoPair;

pub const max_channels = buildconfig.config.max_image_channels;
pub const max_registers = buildconfig.config.shaderpipe.max_registers;

test {
    _ = buildconfig;
    _ = rotation;
    _ = meshtypes;
    _ = fieldtypes;
    _ = shapefun;
    _ = normals;
    _ = meshsubtess;
    _ = sceneops;
    _ = parachunkexec;
    _ = rendergroups;
    _ = sobol;
    _ = cameratypes;
    _ = cameraframeops;
    _ = cameraio;
    _ = cameramodels;
    _ = @import("cameramodels_common.zig");
    _ = @import("cameramodels_simd.zig");
    _ = cameraprojops;
    _ = @import("cameraprojops_common.zig");
    _ = distortbounds;
    _ = texturetypes;
    _ = textureops;
    _ = @import("textureops_common.zig");
    _ = @import("textureops_simd.zig");
    _ = speckleconfig;
    _ = speckleparams;
    _ = specklecoverage;
    _ = specklegeom;
    _ = speckleops;
    _ = shadertypes;
    _ = shaderops;
    _ = shadereval;
    _ = shaderfunc;
    _ = shaderpipe;
    _ = csvio;
    _ = meshio;
    _ = uvtypes;
    _ = uvio;
    _ = imageops;
    _ = imageio;
    _ = validatearrays;
}
