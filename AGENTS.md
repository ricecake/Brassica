# Agent Instructions

## Overview
- **Language/Tech**: C++23, Vulkan, GLSL.
- **Rendering Engine**: A declarative, pass-based rendering architecture.
- **Core Goal**: Avoid manual synchronization/boilerplate by making work structural through the graph and resource model.

## Design Principle
**Make the right thing easy, so that people focused on the fun content aren't tempted to cut corners.**
This is the driving force behind every piece of boilerplate removal and every declarative interface in this codebase: the structurally correct way should also be the easiest way. When a feature seems to require hand-written descriptor sets or barriers, that's a signal the structural layer is missing something — fix the layer, don't hand-roll the workaround.

## Architecture & Patterns
### Resource Model
- **Type-Level Tags**: Resources are identified by empty-ish tag types (e.g., `HdrColor`, `ScreenImage2D`). The `ResourceKey` concept (`include/graph/ResourceKey.hpp`) requires only a class type that is default-constructible; genuine per-frame config lives on the key instance itself (e.g., `TerrainLODImage2D::numLODs`), published by whichever node owns the sizing field.
- **Declarative Descriptors (CRTP)**: The current format is the CRTP bases in `include/resources/ResourceTypes.hpp` (`FixedImage2D`, `FixedImage3D`, `ScreenImage2D`, `ScreenMipImage2D`, `TerrainLODImage2D`, `WeatherBiomeImage2D`, `FixedBuffer`, `ConfiguredBuffer`, `ExternalImage2D`, `ExternalBuffer`, `ConfiguredExternalBuffer`, `Imported`). A derived key provides only type-level `kXxx` constants (`kWidth`, `kFormat`, `kUsage`, ...); the base template supplies `Desc()` — you do NOT hand-write a `Desc()` per key. Example (`include/resources/core.hpp`):
  ```cpp
  struct HdrColor: ScreenImage2D<HdrColor> {
      static constexpr vk::Format kFormat = vk::Format::eR16G16B16A16Sfloat;
      static constexpr vk::ImageUsageFlags kUsage = /* color|sampled|transfer */;
  };
  ```
  If a repeated resource shape has no fitting base, add one to `ResourceTypes.hpp` rather than duplicating a free `Desc()` function per key. (`ResourceCatalog.hpp`'s `HasTypeOwnedDesc` concept still accepts a key that owns its own `Desc(const FrameContext&)` — some unconverted legacy keys use that path — but new keys should use the CRTP bases.)
- **Lifetime Categories** (`graph::Lifetime` in `include/graph/ResourceKey.hpp`, declared per key as `static constexpr Lifetime kLifetime`):
    - `Transient` (default): Same frame.
    - `Persistent`: Cross-frame, same owner. **Trap**: `Persistent` makes RelationalCompiler skip its Create-before-accessor scheduling-edge logic entirely — appropriate only when "last frame's cached content is an acceptable substitute" is semantically true. Misusing it on a real same-frame producer/consumer pair silently produces unordered writers (this already broke the terrain keys once).
    - `History`: Inter-frame (last-frame) data, accessed through the `History<K>` key wrapper — a distinct key throughout validation, so PreviousFrame/NextFrame edges fall out of ordinary reachability.
    - `External`: Cross-frame, different owner/host-provided (e.g., host-uploaded textures via a `PredefinedTextureNode`).
    - `Imported`: Engine-provided (e.g., Swapchain); `Provision()` skips realization regardless of desc.
- **Persistence Nuance**: For `Transient` resources, setting `.persistent = true` in the `ResourceDesc` enables alias-pool bypass and zero-init-clear exemptions while still maintaining `Create-before-accessor` ordering rules. This is the correct narrower tool when you want a resource's content to survive frame-to-frame without changing its scheduling semantics — prefer it over `Lifetime::Persistent` unless the "last frame's content is fine" semantics genuinely apply.

### Pass & Graph Model
- **Nodes**: Every render pass is a collection of nodes that declare interactions via `SetupBuilder` (`include/graph/SetupBuilder.hpp`):
    - `Read<K>`, `Modify<K>`, `Create<K>`, `ReadPrevious<K>`: Specify access types (each returns an `AccessHandle`).
    - `AnyOrder()`: Marks writes as commutative to allow optimized barrier placement.
    - `Required()`: Marks a read as load-bearing for the node's own activity.
    - `AsAttachment()`: Marks an access as an attachment use.
- **Roles**: Use `RolePack` to group multiple resource accesses into high-level roles (e.g., `GBuffer4Role` in `include/passes/Roles.hpp`; generic role infrastructure in `include/graph/Roles.hpp`).
- **Phases & Keystone**:
    - Use `In<P>()` to group nodes into logical phases.
    - Use `Keystone<P>()` to designate a "sink" node for a phase. Downstream nodes can then depend on the entire phase via `After<KeystoneNode>()` instead of naming every node in the phase.

### Pipeline Execution
- **PipelineLibrary**: A central manager for caching and resolving `ResolvedPipeline` objects (`include/render/PipelineLibrary.hpp`).
- **BindGraphics**: The primary structural entry point for executing a graphics pass (`include/render/NodeCommands.hpp`). It automatically handles:
    - Binding `frameSet` and `globalSet` descriptor sets.
    - Resolving and binding `extra` descriptor sets (node-owned sets beyond the two free ones, appended from index 2).
    - Binding pipelines, push constants, and viewport/scissor states (viewport spans the full frame by default — bind manually if you need something else).
    - `BindCompute` is the compute-stage counterpart with the same shared shape.

## Development Rules
- **No Shortcuts**: Do not manually manage descriptor sets or barriers where the graph system provides a declarative alternative.
- **Structural Correctness**: If a feature is complex, implement it via the resource/role model to ensure it works structurally.
- **Build State**: The Windows build and unit tests are currently unstable. Stabilizing graphics is the priority before fixing build/test infrastructure.

## Key Sources
- `include/graph/`: Core graph, roles, and builder logic. `Execution.hpp` holds the Vulkan-free seam (`NodeContext`, `ResourceDesc`, `Recipe`, `ExecutionDomain`); `PhysicalRegistry.hpp`/`PhysicalExecutionBackend.hpp` are the Vulkan-aware realization layer; `ResourceKey.hpp` holds the `Lifetime` enum, `History<T>` wrapper, and `ResourceKey` concept; `RelationalCompiler.hpp` schedules accessors against resource keys.
- `include/render/`: Pipeline library (`PipelineLibrary.hpp`) and binding convenience functions (`NodeCommands.hpp`).
- `include/passes/`: Pass-specific node definitions and resource key declarations (`passes/<feature>/resources.hpp`); cross-feature keys live in `include/resources/core.hpp`.
- `include/resources/`: Declarative resource key CRTP bases (`ResourceTypes.hpp`).
- `include/types/`: Shared POD types (push constants, particle data, camera data).

## Build System
- **Toolchain**: C++23, Vulkan, GLSL.
- **Build System**: CMake + Makefile wrapper (`build/`, `RelWithDebInfo` by default).
- **Package Management**: Submodules under `external/` wired via `add_subdirectory`, plus `FetchContent` where needed.
- **Dependencies**:
    - Vulkan SDK, GLFW, fmt, spdlog, enkits, fastgltf, meshoptimizer, VMA (VulkanMemoryAllocator), efsw, argparse, geometry-central, manifold, JoltPhysics (physics engine), eigen, glm, imgui, ImGuizmo, entt, stb, lygia, miniaudio, SPIRV-Reflect, vk-bootstrap, doctest, boidish.
- **CI Pipeline** (`.github/workflows/ci.yml`):
    - Supports Windows (`windows-latest`) and Ubuntu (`ubuntu-latest`).
    - Compilers: MSVC (`cl`) on Windows, GCC/G++ on Linux.
    - Caching: `sccache` (Windows), `ccache` (Linux).
    - Testing: Uses `doctest` and `ctest`.
    - Includes a "Sandbox" app for headless testing.
- **Build Commands** (Makefile):
    - `make`: Standard build (`RelWithDebInfo`).
    - `make setup-deps`: Syncs shaderc dependencies (run once after pulling submodules).
    - `make test`: Builds and runs all unit tests.
    - `make run`: Builds and runs the `sandbox` application.
    - `make format` / `make format-shaders`: Runs clang-format on C++ / GLSL sources.
    - `make shader-check SHADER=... STAGE=comp`: Standalone GLSL syntax check for one shader (needs `make all` first, for `shaderResolver`/`glslc`).
    - `make graph-test`: Builds and runs the graph-layer test binary; `make graph-check` is the faster compile-only loop.
    - `make profile`: Builds with `-DENABLE_PROFILING=ON`.
    - `make clean-build` / `make clean`: Rebuild from scratch / remove the build dir.
- **Resource Handling**: A `sync_assets` custom target copies assets and shaders to the runtime output directory to ensure they are available in the build folder.
