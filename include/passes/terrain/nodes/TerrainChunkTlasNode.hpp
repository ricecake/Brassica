#pragma once

#include <cstdint>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"

#include "constants.h"
#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/model/nodes/DecorTlasNode.hpp"
#include "passes/model/resources.hpp"
#include "passes/terrain/nodes/TerrainChunkBlasNode.hpp"
#include "passes/terrain/resources.hpp"
#include "passes/terrain/TerrainChunkAccelerationStructure.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct TerrainChunkTlasPushConstants {
		std::uint32_t chunkMetaBufIdx{0};
		std::uint32_t blasAddressBufIdx{0};
		std::uint32_t outInstanceBufIdx{0};
		std::uint32_t instanceOffset{0};
		std::uint32_t chunkCapacity{0};
		std::uint32_t chunksPerRow{0};
		float         baseChunkSize{0.0f};
		std::uint32_t pad0{0};
	};

	// Populates the terrain tail [kDecorCapacity, kDecorCapacity + chunkCapacity) of
	// SceneTLASInstanceBuffer every frame so SceneTlasBuildNode builds one unified TLAS.
	// Camera position is read globally from FrameUBO (frame_data.glsl) rather than push constants.
	struct TerrainChunkTlasNode : render::NodeRegistrar<TerrainChunkTlasNode> {
		render::PipelineLibrary* pipelineLibrary = nullptr;
		ComputeShader            instanceShader;

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			if (!instanceShader.CompileComputeFromFile(
					services.device,
					"shaders/terrain_chunk_tlas_instances.comp"
				)) {
				spdlog::critical("TerrainChunkTlasNode shader compilation failed.");
				throw std::runtime_error("TerrainChunkTlasNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				services.shaderWatcher->RegisterShader(&instanceShader);
			}
		}

		void Destroy(vk::Device d) { instanceShader.Destroy(d); }

		[[nodiscard]] static TerrainChunkAccelerationStructure* QueryTerrainAS() {
			if (ServiceLocator::HasInstance()
				&& ServiceLocator::Instance().Has<TerrainChunkAccelerationStructure>()) {
				return ServiceLocator::Instance().Get<TerrainChunkAccelerationStructure>().get();
			}
			return nullptr;
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			auto* terrainAS = QueryTerrainAS();
			r.Domain(graph::ExecutionDomain::Compute).Active(terrainAS != nullptr);
			r.Read<TerrainChunkMetaBuffer>();
			r.Read<TerrainChunkBlasAddressBuffer>();
			r.Modify<SceneTLASInstanceBuffer>();
			r.After<DecorTlasNode>();
			r.After<TerrainChunkBlasNode>();
		}

		void Execute(graph::NodeContext& ctx) {
			auto* terrainAS = QueryTerrainAS();
			if (!terrainAS) {
				return;
			}

			const std::uint32_t capacity = terrainAS->Capacity();

			TerrainChunkTlasPushConstants push{};
			push.chunkMetaBufIdx = ctx.BufferIndex<TerrainChunkMetaBuffer>();
			push.blasAddressBufIdx = ctx.BufferIndex<TerrainChunkBlasAddressBuffer>();
			push.outInstanceBufIdx = ctx.BufferIndex<SceneTLASInstanceBuffer>();
			push.instanceOffset = kDecorCapacity;
			push.chunkCapacity = capacity;
			push.chunksPerRow = constants::Class::Terrain::ChunkManager::ChunksPerRow;
			push.baseChunkSize = constants::Class::Terrain::ChunkManager::BaseChunkSize;

			render::ResolvedPipeline resolved = render::BindCompute(ctx, *pipelineLibrary, instanceShader, push);
			if (!resolved.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			vkCmd.dispatch((capacity + 63u) / 64u, 1, 1);
		}
	};

	BRASSICA_REGISTER_NODE(TerrainChunkTlasNode);

} // namespace brassica
