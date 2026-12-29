# Luca — Agent Instructions

Luca (`luca-render`, imported as `luca`) is a high-performance Zig library of rendering primitives and image formation models for synthetic image metrology (SIM), shared by Riley (rasterisation) and Feebee (ray tracing). Prioritise **numerical correctness, performance, explicit memory semantics and simplicity for users** together.

## 1. Development workflow — mandatory stage gates

**Default to Stage 1. Never advance stages without explicit user direction.**

### Stage 1 — Zig extraction and development (default)

- Extract approved renderer-independent functionality from Riley into Luca. Inspect the actual source implementation, tests and numerical conventions before moving code.
- Move first, improve later. Establish behavioural and performance baselines before extraction; separate mechanical migration from algorithmic changes and optimisation.
- Develop native Zig implementation, types, interfaces, focused tests and examples within Luca. Prefer clean APIs over compatibility shims.
- Use Lagomath for shared mathematical types and operations. Do not duplicate its functionality or modify it without explicit instruction.
- Run focused tests in Debug, f64, with SIMD enabled where supported. Benchmark performance-sensitive changes in an appropriate optimised build.
- Treat Riley and Feebee as read-only references unless changes to a named consumer are explicitly authorised. Do not modify pyvale, bindings or paper reference implementations.

### Stage 2 — Zig consolidation and full verification

- Enter only when the user requests consolidation, full verification or release-readiness checks.
- Complete approved refactoring and verify shared primitives against existing Riley behaviour and independent analytical references where practical.
- Run the full relevant suite in ReleaseSafe, f64, with SIMD on and off where supported. Check representative optimised benchmarks and the public Zig package boundary.
- Investigate numerical and performance regressions without silently changing references, tolerances or supported behaviour.
- Keep implementation changes within Luca unless consumer changes are explicitly authorised.

### Stage 3 — Consumer integration and release

- Enter only when explicitly instructed to integrate Luca into a named consumer or prepare a release. An authorised Riley migration does not authorise Feebee migration or publication.
- Update only approved consumers and dependency versions. Verify consumer-specific end-to-end behaviour and performance against established baselines.
- Preserve the existing C++ Feebee paper implementation and Riley paper reference branch unless explicitly directed otherwise. The private Zig Feebee prototype may inform Luca's interfaces; production migration is a separate task.
- Luca is intended as a native Zig dependency. Do not add a C ABI, Cython or Python bindings unless explicitly requested; keep renderer-specific bindings in their respective consumers.
- Do not tag, publish or push releases without explicit instruction.

**Passing tests, completing a feature or finishing a plan does not authorise advancing stages.**

Use the actual repository build targets and options. Do not assume Riley's or Lagomath's commands exist in Luca. Inspect `build.zig`, `build.zig.zon` and available documentation; distinguish proposed commands and structure from implemented ones.

## 2. Documentation and codebase exploration

- **Project documentation:** `README.md`, `dev/README.md` and relevant documents in `dev/`, where present, define Luca's architecture, assumptions and verification procedures.
- **Organisation standards:** Follow the [CAVL Performance Oriented Software Guide](https://github.com/Computer-Aided-Validation-Laboratory/styleguides/blob/main/guides/performance_oriented_software_guide.md) and [CAVL Zig Style Guide](https://github.com/Computer-Aided-Validation-Laboratory/styleguides/blob/main/guides/zig_style_guide.md).
- **Read selectively:** For routine work, use these instructions and consult relevant documentation sections only. For substantial feature design or subsystem architecture changes, review the applicable project documents and both style guides in detail, reading the Performance Guide first.
- **Focused exploration:** Inspect user-specified reference modules or demos first. Otherwise inspect a narrowly scoped related implementation. Expand only when a concrete dependency or problem requires it.
- **Minimise context:** Use targeted searches, avoid unnecessary file reads and do not repeatedly read unchanged code or documentation already available in context.

## 3. Luca-specific engineering rules

1. **Engineering, not formal proof.** Luca supports run-and-done scientific rendering workloads. Work within documented input and numerical assumptions; do not add complexity for arbitrary mathematical pathologies outside that contract.

2. **Validate at boundaries only; assert internally.** External input and I/O validation belongs exclusively at explicit boundary functions (e.g. `validate*`, `validatearrays`, `cameraio`, parameter constructors). Internal preparation, transformation, and rendering code must use `std.debug.assert` only — never run `try validate(...)`, `isFinite` payload scans, or duplicate checks inside internal helpers or hot paths.

### Validation boundary rule (mandatory)

- **Boundary only:** Full runtime validation (bounds, shapes, indices, finiteness scans such as `std.math.isFinite`) lives **only** in explicit input/I/O validation entry points called by consumers according to their validation policy (e.g. `validatearrays.checkRenderArrs`, `uvtypes.validate`, `cameraio`).
- **No internal validation:** Internal preparation, subdivision, attribute-gathering, and rendering functions (e.g. `createUVStaticFromInput`, `interpolateUVs`, raster/ray kernels) **must not** call `validate(...)`, scan array payloads for `NaN`/`Inf`, or return validation errors for data that belongs to an upstream validation contract.
- **Asserts only internally:** Inside internal functions, express preconditions with `std.debug.assert(...)` so invariants are checked in debug/safety builds and compiled out in optimised release builds with zero runtime overhead.
- **Respect consumer validation modes:** Consumers may intentionally skip full payload scans (e.g. Riley's `ValidateInput.fast`). Unconditional validation inside Luca silently breaks that contract and causes severe performance regressions.

3. **Performance is a design requirement.** Consider data layout, cache traffic, branches, SIMD, threading and allocations from the start. Benchmark representative workloads rather than assuming precomputation or abstraction improves performance.

4. **Keep hot paths lean.** Avoid per-element, per-ray, per-sample or per-pixel allocation, I/O, logging, unnecessary indirection and repeated work. Prefer explicit ownership and predictable memory access.

5. **Respect numerical conventions.** Preserve documented coordinates, element ordering, camera/pixel conventions, tolerances, determinism and supported approximations unless explicitly changed.

6. **Prefer simple, cohesive code.** Avoid speculative generality, elaborate fallback machinery and gratuitous single-use helpers. Keep readable code together when that makes control flow clearer.

7. **Preserve subsystem boundaries.** Respect the responsibilities of camera models, geometry, distortion, texture reconstruction, shading, sampling and pixel integration. Inspect relevant interfaces before changing their responsibilities.

8. **Allow API evolution.** Luca is under active development. Prefer clean, consistent APIs over backwards compatibility. Avoid deprecated aliases, compatibility shims and legacy paths. Update affected call sites within the current development stage only.

9. **Verify numerical changes.** Add focused tests and independent references where possible. Exercise relevant element types, camera modes and edge cases within supported assumptions. Do not blindly regenerate gold outputs.

10. **Report evidence.** Run formatting and verification appropriate to the current development stage. Distinguish measured results from hypotheses and state what was not tested.

## 4. Library boundaries and extraction rules

- Dependency direction: Riley and Feebee depend on Luca; Luca depends on Lagomath. Luca must not import either renderer or depend on pyvale. Keep dependencies acyclic.
- Luca owns approved common rendering functionality: camera models and transforms, projection and distortion, textures and interpolation, shaders and shader pipelines, PSFs, subsampling and pixel integration, shared geometry and finite element utilities, and genuinely reusable execution and memory infrastructure.
- Lagomath owns general mathematical primitives. Use its existing public API and respect its scalar/SIMD contracts, ownership and layout conventions. Do not introduce parallel mathematical type hierarchies in Luca.
- Riley owns rasterisation-specific traversal, culling, projected inverse mapping and multiroot classification/recovery. Feebee owns ray traversal, acceleration structures and ray intersection algorithms. Extract shared kernels only when their semantics are genuinely common.
- Keep renderer-specific scheduling, visibility and hit-selection policies in consumers. Shared execution utilities must not impose a rasteriser-specific or ray-tracer-specific data layout or orchestration model.
- Design interfaces around concrete requirements from both renderers. Do not introduce a universal renderer interface, runtime polymorphism or speculative abstractions. Prefer compile-time dispatch and explicit data contracts where appropriate.
- Preserve provenance, attribution and applicable licensing obligations for extracted code. Do not silently change existing reference implementations.

## 5. Numerical contract, verification and performance

- Default to f64. Preserve existing precision, floating-point semantics, tolerances, coordinate systems, pixel centres, element ordering, texture conventions and sampling order. Do not silently reduce precision or enable relaxed floating-point semantics.
- Preserve distortion at the subsample level before pixel integration, and existing PSF and shader pipeline semantics. Do not replace higher-order reconstruction with lower-order approximations for speed.
- Luca must support Riley's subpixel accuracy requirements (renderer error target of 1e-4 px for DIC uncertainty quantification). This is a consumer-level requirement, not a blanket tolerance for every numerical primitive; use justified operation-specific tolerances.
- Port relevant existing tests with extracted functionality. Add deterministic standalone tests, analytical references where practical, and scalar/SIMD comparisons where supported. Do not require a renderer dependency to run Luca's own tests.
- Shared primitive verification reduces duplicated work but does not replace renderer-specific integration and end-to-end verification. Exercise camera modes, shader pipelines, sampling and geometry through authorised consumers.
- Preserve existing SIMD implementations where appropriate. Consider data layout, cache locality, vector width, generated code and thread scheduling. Do not impose Lagomath's scalar-first development gate on existing rendering SIMD kernels; respect its public API and separate approval rules for changes to Lagomath itself.
- Keep preparation separate from hot kernels. Allocate reusable buffers and per-worker scratch outside hot loops. Avoid hidden allocations, copies, logging, I/O and unnecessary indirect dispatch.
- Pass `std.Io` explicitly where needed. Prefer its concurrency facilities unless direct `std.Thread` control is justified. Preserve efficient chunk execution where shared; avoid nested parallelism and hidden thread creation.
- Benchmark before and after extraction under equivalent inputs, precision, SIMD, compiler settings, hardware and thread counts. Separate preparation and rendering timings; use repeated runs and report representative statistics and variability.
- Verify performance across the package boundary and in authorised consumers. Do not assume moving a kernel into a dependency preserves inlining or specialisation. Investigate material regressions before declaring migration complete.
- Never regenerate gold outputs, loosen tolerances or reduce work to obtain passing tests or faster benchmarks without explicit approval.

## 6. Agent execution efficiency

- Follow the task specification and implementation plan; revisit agreed architectural decisions only for concrete reasons.
- Prefer coherent implementation and refactoring batches over repeated small edits and checks.
- Use deterministic scripts for large mechanical transformations where practical.
- Capture verbose compiler, test and benchmark output in local logs. Report concise results and relevant failure details.
- Avoid unnecessary repeated checks, broad repository searches and unsolicited polishing.
- Never regenerate existing gold references without explicit approval. Follow `dev/TESTING.md` where present for reference generation and review.
- **Do not update documentation, unrelated demos or docstrings unless explicitly requested.** Documentation consolidation is a separate development activity.
- Keep communication concise. Summarise changes, verification and outstanding issues without narrating routine operations.
- Stop when the requested work is complete.

## 7. Zig Style Guide Summary

These rules summarise the [CAVL Zig Style Guide](https://github.com/Computer-Aided-Validation-Laboratory/styleguides/blob/main/guides/zig_style_guide.md). Apply them to all Zig code.

### Types and architecture

1. **Use meaningful types.** Prefer enums, optionals and tagged unions over strings, manual tags, loosely coupled flags and redundant booleans.
2. **Model variants explicitly.** Use `union(enum)` for closed runtime variants with different data representations; enums for named states and `?T` for optional values.
3. **Express ownership and mutability.** Prefer `[]const T` and `[]T` for borrowed arrays; `*const T` and `*T` for objects. Use const inputs wherever possible.
4. **Choose dispatch deliberately.** Prefer compile-time dispatch for compile-time-known implementations, tagged unions or enums for closed runtime variants, and function pointers only for genuinely dynamic implementations.
5. **Avoid unnecessary abstraction.** Do not introduce runtime interfaces, indirection or generic machinery without a concrete need. Prefer direct, explicit implementations.

### Memory and resource management

6. **Allocation must be explicit.** Pass allocators to operations that allocate, resize or free. Do not store allocators in application types or hide allocation.
7. **Respect allocator lifetimes.** Use `outer_alloc` for returned memory and `local_alloc` for scratch memory. Never return memory backed by a local allocator.
8. **Keep cleanup local.** Use `defer` and `errdefer` around resource acquisition. Make ownership transfers and cleanup responsibilities obvious.
9. **Keep hot paths allocation-free.** Avoid unnecessary copies, temporary buffers, indirect calls and unpredictable memory access in performance-critical kernels.

### Errors and correctness

10. **Distinguish failures from programming errors.** Use Zig errors for legitimate runtime failures, `std.debug.assert` for internal invariants, and `unreachable` only for impossible states.
11. **Fail explicitly.** Do not use `catch unreachable`, silent fallbacks or fabricated defaults to conceal legitimate runtime failures.
12. **Validate before expensive work.** Check cheap preconditions before allocation or computation; rely on established invariants within validated kernels.

### Performance and specialisation

13. **Use `comptime` deliberately.** Specialise types, dimensions, policies and kernels when compile-time knowledge improves generated code. Avoid excessive specialisation.
14. **Use SIMD deliberately.** Prefer `@Vector` when the data layout and algorithm suit vectorisation. Consider memory access, alignment, vector width and generated code.
15. **Restrict `inline`.** Use `inline` and `inline for` only when compile-time semantics or demonstrated performance justify expansion.
16. **Measure performance.** Do not assume an optimisation helps. Benchmark representative workloads when evaluating performance changes.

### Modules and interfaces

17. **Keep imports direct.** Follow `dev/FILESTRUCTURE.md` where present for declaration ownership, module naming, imports and public reexports. Avoid accidental reexport chains.
18. **Keep C ABI boundaries explicit.** If a C ABI is explicitly authorised, export only C-compatible representations. Keep native Zig internals behind the boundary.
19. **Use explicit I/O and concurrency.** Pass `std.Io` to I/O operations and prefer its concurrency facilities unless direct `std.Thread` control is justified.

### Naming, structure and testing

20. **Use descriptive names and simple expressions.** Functions are verbs; types are nouns. Follow `dev/ABBREVIATIONS.md` where present. Avoid ambiguous names, unnecessary casts and deeply nested expressions.
21. **Organise files consistently.** Follow `dev/FILESTRUCTURE.md` where present for file and declaration ordering. Run `zig fmt` on modified files.
22. **Test meaningful behaviour.** Use local deterministic tests, `std.testing.allocator`, `std.testing.io` when required, and tests for deliberately returned errors. Add regression tests for reproducible bugs.
