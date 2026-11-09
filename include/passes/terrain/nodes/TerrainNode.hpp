#pragma once

#include <array>
#include <cstdint>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "constants.h"
#include "graph/Execution.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "graph/PhysicalResource.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/scene/resources.hpp"
#include "resources.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"
#include <cmath>
#include "ServiceLocator.hpp"
#include "passes/foliage/IFoliageManager.hpp"
#include "ServiceLocator.hpp"
#include "passes/terrain/ITerrainManager.hpp"

namespace brassica {

	class ShaderWatcher;

	// Mirrors terrain.task/terrain.mesh's shared push_constant block exactly. clipmapIndex is the
	// only field the old TerrainPushConstants didn't have -- the terrain clipmap moved from
	// TerrainPass's own set-1 combined-image-sampler binding to a bindless index here, same
	// change DeferredNode already made. terrain.task doesn't read clipmapIndex (it doesn't sample
	// the clipmap at all), but still shares this struct: a stage only needs to declare the
	// prefix of a push-constant block it actually uses, and every existing field's offset is
	// unchanged since clipmapIndex is strictly appended at the end.
	struct TerrainPushConstants {
		glm::uvec4 gridParams{
			constants::Class::Terrain::DefaultMaxLODs,
			constants::Class::Terrain::MeshletsPerRow,
			constants::Class::Terrain::TotalMeshlets,
			constants::Class::Terrain::MapDim
		}; // x = numLODs, y = meshletsPerRow, z = totalMeshlets, w = textureDim
		std::uint32_t clipmapIndex{0};
		std::uint32_t minMaxIndex{0};
		std::uint32_t terrainBiomeIndex{0};
		std::uint32_t climateBiomeIndex{0};
		std::uint32_t effectStateIndex{0};
		std::uint32_t weatherStorageIndex{0};
		std::uint32_t foliageBiomeTableIndex{0};
		float grassDensityMultiplier{1.0f};
		float grassMaxExtent{1024.0f};
	};

	static_assert(sizeof(TerrainPushConstants) == 52, "TerrainPushConstants size must be 52 bytes");

	// Replaces TerrainPass: no per-node descriptor set (UpdateClipmapDescriptor and its set-1
	// layout/pool are gone), no push-constant/descriptor mismatch between task and mesh stages --
	// every sampled input is a bindless index, resolved through NodeContext::Index<K>() below.
	//
	// Like GradientNode/DeferredNode, reconstructed fresh every frame -- pipelineLibrary/
	// taskShader/meshShader/fragShader point at Engine-owned, persistent state, and
	// ResolveCached makes re-resolving the same request every frame a cache hit.
	struct TerrainNode: render::NodeRegistrar<TerrainNode> {
		// Matches TerrainPass::InitPipeline's old hardcoded state exactly (depth test/write on,
		// eLess, eBack culling), plus attachment-only VRS (ShadingRateComputeNode) -- Terrain's
		// LOD shading is exactly the per-pixel-expensive work VRS exists to coarsen, per its own
		// design comment. This is the attachment-image story only (combinerOps[1] in
		// PipelineLibrary.cpp); honoring the mesh shader's own per-primitive
		// gl_PrimitiveShadingRateEXT writes (combinerOps[0], gated behind the still-disabled
		// primitiveFragmentShadingRateMeshShader feature, Engine.cpp) is a separate,
		// separately-validated follow-up.
		static constexpr render::GraphicsPipelineState kPipelineState{
			.cullMode = vk::CullModeFlagBits::eBack,
			.depthTest = true,
			.depthWrite = true,
			.depthCompareOp = vk::CompareOp::eGreater,
			.enableShadingRate = true,
		};

		render::PipelineLibrary*     pipelineLibrary = nullptr;
		TaskShader                   taskShader;
		MeshShader                   meshShader;
		FragmentShader               fragShader;
		const DispatchLoaderDynamic* dls = nullptr;
		TerrainPushConstants         push{};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			dls = services.dispatchLoader;
			if (!taskShader.CompileTaskFromFile(services.device, "shaders/terrain.task") ||
			    !meshShader.CompileMeshFromFile(services.device, "shaders/terrain.mesh") ||
			    !fragShader.CompileFragmentFromFile(services.device, "shaders/terrain.frag")) {
				spdlog::critical("TerrainNode shader compilation failed.");
				throw std::runtime_error("TerrainNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				RegisterShaders(*services.shaderWatcher);
			}
		}

		void RegisterShaders(ShaderWatcher& watcher) {
			watcher.RegisterShader(&taskShader);
			watcher.RegisterShader(&meshShader);
			watcher.RegisterShader(&fragShader);
		}

		void Destroy(vk::Device device) {
			taskShader.Destroy(device);
			meshShader.Destroy(device);
			fragShader.Destroy(device);
		}

		void SetFrameParams(const render::NodeFrameParams& p) {
			push.gridParams = p.terrainGridParams;
		}

		// clearColor = {0,0,0,0}, not the default opaque black: deferred.frag reads
		// albedo.a < 0.01 as "no terrain rendered at this pixel, show the gradient background
		// instead" (see ResourceRealization::clearColor's comment, Execution.hpp). Applied to
		// all four color targets, matching this node's pre-conversion Recipe exactly, even
		// though only albedo's alpha is actually read. Read<TerrainClipmapTexture/MinMaxTexture/
		// BiomeTexture/WeatherBiomeTexture>() are all safe now (the last one restored in S4 --
		// catalog-converted since batch 5, just never re-added then).
		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			bool useChunkSystem = false;
			if (ServiceLocator::Instance().Has<ITerrainManager>()) {
				useChunkSystem = ServiceLocator::Instance().Get<ITerrainManager>()->GetState().useChunkSystem;
			}
			r.Domain(graph::ExecutionDomain::Graphics).Active(!useChunkSystem);
			r.Modify<GBufferPosition>().AnyOrder();
			r.Modify<GBufferNormal>().AnyOrder();
			r.Modify<GBufferAlbedo>().AnyOrder();
			r.Modify<GBufferMaterial>().AnyOrder();
			r.Modify<GBufferDepth>().AnyOrder();
			r.Read<TerrainClipmapTexture>();
			r.Read<TerrainMinMaxTexture>();
			r.Read<TerrainBiomeTexture>();
			r.Read<ClimateBiomeTexture>();
			r.Read<WeatherEffectTexture>();
			r.Read<WeatherTexture>();
			r.Read<FoliageBiomeTableTexture>();
			r.ReadPrevious<ShadingRateMap>().ShadingRateTexelSize(
				{s_shadingRateTileWidth, s_shadingRateTileHeight}
			);
		}

		void Execute(graph::NodeContext& ctx) {
			if (ServiceLocator::Instance().Has<ITerrainManager>()) {
				if (ServiceLocator::Instance().Get<ITerrainManager>()->GetState().useChunkSystem) {
					return; // Chunk system active; skip texture-based terrain rasterization
				}
			}

			push.clipmapIndex = ctx.Index<TerrainClipmapTexture>();
			push.minMaxIndex = ctx.Index<TerrainMinMaxTexture>();
			push.terrainBiomeIndex = ctx.Index<TerrainBiomeTexture>();
			push.weatherStorageIndex = ctx.Index<WeatherTexture>();
			push.foliageBiomeTableIndex = ctx.Index<FoliageBiomeTableTexture>();
			push.climateBiomeIndex = ctx.Index<ClimateBiomeTexture>();
			push.effectStateIndex = ctx.Index<WeatherEffectTexture>();

			if (ServiceLocator::Instance().Has<IFoliageManager>()) {
				auto mgr = ServiceLocator::Instance().Get<IFoliageManager>();
				auto props = mgr->GetGlobalProperties();

				push.grassDensityMultiplier = props.enabled ? props.densityMultiplier : 0.0f;
				const float maxHalfExtent = std::min(props.baseTileSize, 6.0f) *
						std::exp2(static_cast<float>(std::max(props.maxLODs, 1u) - 1u)) *
						static_cast<float>(props.tilesPerRow) * 0.5f;
					push.grassMaxExtent = std::min(maxHalfExtent, 1500.0f);
			}

			std::array<GraphicsShader*, 3> stages{&taskShader, &meshShader, &fragShader};
			std::array<vk::Format, 4>      colorFormats{
                vk::Format::eR32G32B32A32Sfloat,
                vk::Format::eR16G16B16A16Sfloat,
                vk::Format::eR8G8B8A8Srgb,
                vk::Format::eR8G8B8A8Unorm
            };
			render::ResolvedPipeline resolved = render::BindGraphics(
				ctx,
				*pipelineLibrary,
				stages,
				kPipelineState,
				colorFormats,
				push,
				vk::ShaderStageFlagBits::eTaskEXT | vk::ShaderStageFlagBits::eMeshEXT |
					vk::ShaderStageFlagBits::eFragment,
				vk::Format::eD32SfloatS8Uint
			);
			if (!resolved.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			uint32_t          taskGroupCount = (push.gridParams.z + 31) / 32;
			if (dls && dls->vkCmdDrawMeshTasksEXT) {
				vkCmd.drawMeshTasksEXT(taskGroupCount, 1, 1, *dls);
			}
		}
	};

	BRASSICA_REGISTER_NODE(TerrainNode);

} // namespace brassica
