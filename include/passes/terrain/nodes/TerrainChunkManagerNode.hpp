#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "constants.h"
#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/foliage/IFoliageManager.hpp"
#include "passes/model/resources.hpp"
#include "passes/RenderPhases.hpp"
#include "passes/scene/nodes/SceneTlasBuildNode.hpp"
#include "passes/scene/resources.hpp"
#include "passes/terrain/ITerrainManager.hpp"
#include "passes/terrain/resources.hpp"
#include "passes/terrain/TerrainManager.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "resources.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct TerrainNode;

	namespace terrain_chunk_detail {
		inline bool IsChunkSystemEnabled() {
			if (ServiceLocator::HasInstance() && ServiceLocator::Instance().Has<ITerrainManager>()) {
				return ServiceLocator::Instance().Get<ITerrainManager>()->UseChunkSystem();
			}
			return true;
		}

		inline TerrainManager* QueryTerrainManager() {
			if (ServiceLocator::HasInstance() && ServiceLocator::Instance().Has<TerrainManager>()) {
				return ServiceLocator::Instance().Get<TerrainManager>().get();
			}
			return nullptr;
		}
	} // namespace terrain_chunk_detail

	struct TerrainChunkGeneratePush {
		std::uint32_t posBufIdx{0};
		std::uint32_t attrBufIdx{0};
		std::uint32_t metaBufIdx{0};
		std::uint32_t dirtyBufIdx{0};
		std::uint32_t dirtyCount{0};
		std::uint32_t chunkDimension{constants::Class::Terrain::ChunkManager::ChunkDimension};
		std::uint32_t maxAllocatedChunks{constants::Class::Terrain::ChunkManager::MaxAllocatedChunks};
		float         baseChunkSize{constants::Class::Terrain::ChunkManager::BaseChunkSize};
	};

	// First 52 bytes mirror TerrainPushConstants in shaders/terrain.frag EXACTLY so
	// TerrainChunkRenderNode reuses the existing terrain fragment shader unmodified.
	struct TerrainChunkRenderPushConstants {
		glm::uvec4 gridParams{
			constants::Class::Terrain::ChunkManager::NumLODs,
			constants::Class::Terrain::ChunkManager::ChunksPerRow,
			constants::Class::Terrain::ChunkManager::MaxAllocatedChunks,
			constants::Class::Terrain::ChunkManager::ChunkDimension
		};
		std::uint32_t clipmapIndex{0};
		std::uint32_t minMaxIndex{0};
		std::uint32_t terrainBiomeIndex{0};
		std::uint32_t climateBiomeIndex{0};
		std::uint32_t effectStateIndex{0};
		std::uint32_t weatherStorageIndex{0};
		std::uint32_t foliageBiomeTableIndex{0};
		float         grassDensityMultiplier{1.0f};
		float         grassMaxExtent{1024.0f};
		// Chunk-specific tail (starts at byte 52)
		std::uint32_t posBufIdx{0};
		std::uint32_t attrBufIdx{0};
		std::uint32_t metaBufIdx{0};
		std::uint32_t hizIndex{0};
		std::uint32_t tlasIndex{0};
		float         baseChunkSize{constants::Class::Terrain::ChunkManager::BaseChunkSize};
		float         waterLevel{0.0f};
	};
	static_assert(sizeof(TerrainChunkRenderPushConstants) == 80, "TerrainChunkRenderPushConstants must be 80 bytes");

	// =========================================================================
	// 1. TerrainChunkGenerateNode: Generates dirty chunks into SoA buffers
	//    Driven by CPU TerrainManager::UpdateChunks (zero GPU allocation passes,
	//    dispatches strictly dirtyCount workgroups).
	// =========================================================================
	struct TerrainChunkGenerateNode: render::NodeRegistrar<TerrainChunkGenerateNode> {
		render::PipelineLibrary* pipelineLibrary = nullptr;
		ComputeShader            genShader;

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			if (!genShader.CompileComputeFromFile(services.device, "shaders/terrain_chunk_generate.comp")) {
				spdlog::critical("TerrainChunkGenerateNode shader compilation failed.");
				throw std::runtime_error("TerrainChunkGenerateNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				RegisterShaders(*services.shaderWatcher);
			}
		}

		void RegisterShaders(ShaderWatcher& watcher) {
			watcher.RegisterShader(&genShader);
		}

		void Destroy(vk::Device device) {
			genShader.Destroy(device);
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Compute);
			r.Read<TerrainDirtyChunkBuffer>();
			r.Create<TerrainChunkPositionBuffer>();
			r.Create<TerrainChunkAttributeBuffer>();
			r.Create<TerrainChunkMetaBuffer>();
		}

		void Execute(graph::NodeContext& ctx) {
			if (!terrain_chunk_detail::IsChunkSystemEnabled()) {
				return;
			}
			auto* terrainMgr = terrain_chunk_detail::QueryTerrainManager();
			if (!terrainMgr) {
				return;
			}

			const std::uint32_t dirtyCount = terrainMgr->GetDirtyChunkCount();
			if (dirtyCount == 0u) {
				return;
			}

			TerrainChunkGeneratePush push{
				.posBufIdx = ctx.BufferIndex<TerrainChunkPositionBuffer>(),
				.attrBufIdx = ctx.BufferIndex<TerrainChunkAttributeBuffer>(),
				.metaBufIdx = ctx.BufferIndex<TerrainChunkMetaBuffer>(),
				.dirtyBufIdx = ctx.BufferIndex<TerrainDirtyChunkBuffer>(),
				.dirtyCount = dirtyCount,
				.chunkDimension = constants::Class::Terrain::ChunkManager::ChunkDimension,
				.maxAllocatedChunks = constants::Class::Terrain::ChunkManager::MaxAllocatedChunks,
				.baseChunkSize = constants::Class::Terrain::ChunkManager::BaseChunkSize
			};

			render::ResolvedPipeline resolved = render::BindCompute(ctx, *pipelineLibrary, genShader, push);
			if (!resolved.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			vkCmd.dispatch(dirtyCount, 1, 1);
		}
	};

	// =========================================================================
	// 2. TerrainChunkRenderNode: Task & Mesh shader culling and rasterization
	//    Reuses shaders/terrain.frag directly with reverse-Z depth and VRS.
	// =========================================================================
	struct TerrainChunkRenderNode: render::NodeRegistrar<TerrainChunkRenderNode> {
		static constexpr render::GraphicsPipelineState kPipelineState{
			.cullMode = vk::CullModeFlagBits::eBack,
			.depthTest = true,
			.depthWrite = true,
			.depthCompareOp = vk::CompareOp::eGreater, // Reverse-Z, matching TerrainNode
			.enableShadingRate = true,
		};

		render::PipelineLibrary*              pipelineLibrary = nullptr;
		TaskShader                             taskShader;
		MeshShader                             meshShader;
		FragmentShader                         fragShader;
		const brassica::DispatchLoaderDynamic* dls = nullptr;
		TerrainChunkRenderPushConstants        push{};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			dls = services.dispatchLoader;
			if (!taskShader.CompileTaskFromFile(services.device, "shaders/terrain_chunk.task") ||
			    !meshShader.CompileMeshFromFile(services.device, "shaders/terrain_chunk.mesh") ||
			    !fragShader.CompileFragmentFromFile(services.device, "shaders/terrain.frag")) {
				spdlog::critical("TerrainChunkRenderNode shader compilation failed.");
				throw std::runtime_error("TerrainChunkRenderNode shader compilation failed.");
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
			push.waterLevel = p.waterLevel;
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Graphics);
			r.Modify<GBufferPosition>().AnyOrder();
			r.Modify<GBufferNormal>().AnyOrder();
			r.Modify<GBufferAlbedo>().AnyOrder();
			r.Modify<GBufferMaterial>().AnyOrder();
			r.Modify<GBufferDepth>().AnyOrder();
			r.Read<TerrainChunkPositionBuffer>();
			r.Read<TerrainChunkAttributeBuffer>();
			r.Read<TerrainChunkMetaBuffer>();
			r.Read<DecorTLAS>();
			r.Read<ClimateBiomeTexture>();
			r.Read<WeatherEffectTexture>();
			r.Read<WeatherTexture>();
			r.Read<FoliageBiomeTableTexture>();
			r.Read<graph::History<HiZTexture>>();
			r.ReadPrevious<ShadingRateMap>().ShadingRateTexelSize(
				{s_shadingRateTileWidth, s_shadingRateTileHeight}
			);
			r.After<TerrainChunkGenerateNode>();
			r.After<SceneTlasBuildNode>();
			r.After<TerrainNode>();
		}

		void Execute(graph::NodeContext& ctx) {
			if (!terrain_chunk_detail::IsChunkSystemEnabled()) {
				return;
			}

			push.climateBiomeIndex = ctx.Index<ClimateBiomeTexture>();
			push.effectStateIndex = ctx.Index<WeatherEffectTexture>();
			push.weatherStorageIndex = ctx.Index<WeatherTexture>();
			push.foliageBiomeTableIndex = ctx.Index<FoliageBiomeTableTexture>();
			push.posBufIdx = ctx.BufferIndex<TerrainChunkPositionBuffer>();
			push.attrBufIdx = ctx.BufferIndex<TerrainChunkAttributeBuffer>();
			push.metaBufIdx = ctx.BufferIndex<TerrainChunkMetaBuffer>();
			push.hizIndex = ctx.Index<graph::History<HiZTexture>>();
			push.tlasIndex = ctx.Index<DecorTLAS>();
			push.baseChunkSize = constants::Class::Terrain::ChunkManager::BaseChunkSize;

			if (ServiceLocator::HasInstance() && ServiceLocator::Instance().Has<IFoliageManager>()) {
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
			// 1 task thread per chunk slot (each visible chunk emits 4 quadrant mesh workgroups).
			const std::uint32_t taskGroupCount =
				(constants::Class::Terrain::ChunkManager::MaxAllocatedChunks + 31u) / 32u;
			if (dls && dls->vkCmdDrawMeshTasksEXT) {
				vkCmd.drawMeshTasksEXT(taskGroupCount, 1, 1, *dls);
			}
		}
	};

	BRASSICA_REGISTER_NODE(TerrainChunkGenerateNode);
	BRASSICA_REGISTER_NODE(TerrainChunkRenderNode);

} // namespace brassica
