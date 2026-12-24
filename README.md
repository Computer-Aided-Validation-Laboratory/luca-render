<h1 align="center">Luca</h1>

<p align="center"><strong>High-performance rendering primitives for synthetic image metrology.</strong></p>

<p align="center">
  <a href="https://ziglang.org/download/"><img src="https://img.shields.io/badge/Zig-0.17.1-F7A41D?logo=zig&amp;logoColor=white" alt="Zig 0.17.1"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license"></a>
</p>

Luca is an open-source Zig library for the camera, geometry, and image
formation operations used to synthesise metrology images. It provides shared
primitives for renderers such as [Riley][riley] and Feebee. The renderer owns
scene traversal and visibility. Luca uses [Lagomath][lagomath] for shared
numerical types and operations.

## Quick start for Zig

With [Zig 0.17.1](https://ziglang.org/download/), clone Luca and run its package
example:

```shell
git clone https://github.com/Computer-Aided-Validation-Laboratory/luca-render.git
cd luca-render/integration/consumer
zig build run
```

The example checks a rotation, evaluates finite element shape functions,
prepares a distorted camera with a Gaussian point-spread function, and samples
a texture. It exits silently on success. Zig fetches the pinned Lagomath
dependency automatically. See the [example source](./integration/consumer/src/main.zig)
and its [build file](./integration/consumer/build.zig) for the complete setup.

To use Luca in your own project, add a Luca release to your `build.zig.zon`
under the dependency name `luca`. Then, in your `build.zig`, attach the public
module to your executable or library:

```zig
const luca = b.dependency("luca", .{
    .target = target,
    .optimize = optimize,
});
exe.root_module.addImport("luca", luca.module("luca"));
```

## Zig API

The public API lives in [src/luca.zig](./src/luca.zig). Import Lagomath through
Luca to use the same numerical types as its rendering operations:

```zig
const luca = @import("luca");
const lm = luca.lagomath;

const origin: luca.Vec3F = lm.initVec3(luca.F, 0.0, 0.0, 0.0);
```

| Task | API |
| --- | --- |
| Prepare a camera, distortion model, or point-spread function | `luca.CameraInput`, `luca.cameraprojops`, `luca.cameramodels` |
| Work with finite element surfaces and fields | `luca.MeshInput`, `luca.shapefun`, `luca.normals`, `luca.meshsubtess` |
| Reconstruct textures or evaluate procedural speckle and shaders | `luca.textureops`, `luca.speckleops`, `luca.shaderfunc`, `luca.shaderpipe` |
| Read scene data or work with images | `luca.cameraio`, `luca.meshio`, `luca.uvio`, `luca.imageio`, `luca.imageops` |

## Verification and regression tests

Run from the repository root. Luca defaults to f64 with SIMD enabled.
Use `zig build --help` to list available build options.

| Command | Purpose |
| --- | --- |
| `zig build test` | Run Luca's tests with the default configuration. |
| `zig build test -Doptimize=ReleaseSafe -Dsimd=off` | Exercise scalar paths in an optimised build with safety checks. |
| `zig build --build-file integration/consumer/build.zig run` | Exercise the public package boundary. |

## Editable development

For changes across Luca and Lagomath, place their checkouts side by side as
`luca-render/` and `lagomath/`. On Linux, run the shortcut from the Luca
checkout. It passes build targets and options through to Zig:

```shell
./zigdev.sh test -Doptimize=Debug -Dprecision=f64 -Dsimd=on
```

Use Zig directly on Windows, macOS, or Linux:

```shell
zig build --fork=../lagomath test
```

The override uses the current contents of the sibling Lagomath checkout,
including uncommitted edits. Ordinary builds use the manifest pin.

## Project layout

- [src/](./src/) contains the rendering primitives, public API, and unit tests.
- [integration/consumer/](./integration/consumer/) contains the Zig package example.
- [build.zig.zon](./build.zig.zon) defines the package and its dependency pin.

Luca is distributed under the [MIT license](./LICENSE).

[riley]: https://github.com/Computer-Aided-Validation-Laboratory/riley-raster
[lagomath]: https://github.com/Computer-Aided-Validation-Laboratory/lagomath
