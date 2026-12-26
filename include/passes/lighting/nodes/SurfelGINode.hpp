#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "constants.h"
#include "graph/Execution.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/atmosphere/resources.hpp"
#include "passes/biome/resources.hpp"
#include "passes/clouds/resources.hpp"
#include "passes/lighting/ILightManager.hpp"
#include "passes/lighting/resources.hpp"
#include "passes/lighting/SurfelConfig.hpp"
#include "passes/model/resources.hpp"
#include "passes/terrain/resources.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "resources/core.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct SurfelInitPushConstants {
		std::uint32_t surfelPoolIndex{0};
		std::uint32_t poolStateIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t pad0{0};
	};

	struct SurfelMaintainPushConstants {
		glm::vec4     spawnParams{0.0f}; // x: targetScreenRadiusPx, y: fovScale, z: screenHeight, w: 0
		std::uint32_t surfelPoolIndex{0};
		std::uint32_t poolStateIndex{0};
		std::uint32_t gridCountsIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t maxActiveSurfels{65536u};
		std::uint32_t frameIndex{0};
		std::uint32_t pad0{0};
		std::uint32_t pad1{0};
	};

	struct SurfelGridScanPushConstants {
		std::uint32_t gridCountsIndex{0};
		std::uint32_t gridOffsetsIndex{0};
		std::uint32_t gridCursorsIndex{0};
		std::uint32_t scanScratchIndex{0};
		std::uint32_t stage{0};
	};

	struct SurfelGridScatterPushConstants {
		std::uint32_t surfelPoolIndex{0};
		std::uint32_t gridOffsetsIndex{0};
		std::uint32_t gridCursorsIndex{0};
		std::uint32_t gridListsIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t maxGridListEntries{constants::Class::Lighting::SurfelMaxGridListEntries};
		std::uint32_t pad0{0};
		std::uint32_t pad1{0};
	};

	struct SurfelSpawnPushConstants {
		glm::vec4     spawnParams{0.0f}; // x: targetScreenRadiusPx, y: fovScale, z: coverageThreshold, w: 0
		glm::uvec2    screenSize{0, 0};
		std::uint32_t surfelPoolIndex{0};
		std::uint32_t momentsIndex{0};
		std::uint32_t poolStateIndex{0};
		std::uint32_t gridCountsIndex{0};
		std::uint32_t gridOffsetsIndex{0};
		std::uint32_t gridListsIndex{0};
		std::uint32_t gPositionIndex{0};
		std::uint32_t gNormalIndex{0};
		std::uint32_t gAlbedoIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t maxActiveSurfels{65536u};
		std::uint32_t maxGridListEntries{constants::Class::Lighting::SurfelMaxGridListEntries};
		std::uint32_t ambientProbeIndex{0};
	};

	struct SurfelIntegratePushConstants {
		glm::uvec4    terrainGridParams{0};
		float         maxTraceDistScale{12.0f};
		std::uint32_t surfelPoolIndex{0};
		std::uint32_t momentsIndex{0};
		std::uint32_t gridCountsIndex{0};
		std::uint32_t gridOffsetsIndex{0};
		std::uint32_t gridListsIndex{0};
		std::uint32_t decorTlasIndex{0};
		std::uint32_t cpuLightsIndex{0};
		std::uint32_t minMaxIndex{0};
		std::uint32_t clipmapIndex{0};
		std::uint32_t weatherStorageIndex{0};
		std::uint32_t skyViewIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t frameIndex{0};
		std::uint32_t raysPerSurfel{8u};
		std::uint32_t integrateStride{2u};
		std::uint32_t integrateOffset{0u};
		std::uint32_t maxBounceGather{16u};
		std::uint32_t maxGridListEntries{constants::Class::Lighting::SurfelMaxGridListEntries};
		// Cloud integration (36 bytes -> total = 128 bytes exact)
		std::uint32_t cloudProbeIndex{0};
		std::uint32_t cloudShadowIndex{0};
		float         cloudBaseAlt{5000.0f};
		float         cloudTopAlt{20000.0f};
		float         cloudExtinction{1.8f};
		float         cloudMaxDist{40000.0f};
		float         cloudProbeFadeStart{1500.0f};
		float         cloudProbeFadeEnd{4500.0f};
		float         cloudAlbedoScale{0.6f};
	};

	struct SurfelResolvePushConstants {
		glm::uvec2    screenSize{0, 0};
		std::uint32_t surfelPoolIndex{0};
		std::uint32_t momentsIndex{0};
		std::uint32_t gridCountsIndex{0};
		std::uint32_t gridOffsetsIndex{0};
		std::uint32_t gridListsIndex{0};
		std::uint32_t gPositionIndex{0};
		std::uint32_t gNormalIndex{0};
		std::uint32_t gAlbedoIndex{0};
		std::uint32_t outIndirectIndex{0};
		std::uint32_t frameIndex{0};
		std::uint32_t maxResolveGather{32u};
		std::uint32_t maxGridListEntries{constants::Class::Lighting::SurfelMaxGridListEntries};
	};

	static_assert(sizeof(SurfelIntegratePushConstants) <= 128, "SurfelIntegratePushConstants exceeds 128-byte minimum push limit");

	struct SurfelGINode: render::NodeRegistrar<SurfelGINode> {
		render::PipelineLibrary* pipelineLibrary = nullptr;
		ComputeShader            initShader;
		ComputeShader            maintainShader;
		ComputeShader            gridScanShader;
		ComputeShader            gridScatterShader;
		ComputeShader            spawnShader;
		ComputeShader            integrateShader;
		ComputeShader            resolveShader;

		std::uint32_t width{0};
		std::uint32_t height{0};
		std::uint32_t frameIndex{0};
		bool          initialized{false};
		bool          enabled{constants::Class::Lighting::DefaultSurfelGIEnabled};
		float         effort{constants::Class::Lighting::DefaultSurfelGIEffort};
		glm::vec3     cameraPos{0.0f};
		float         fov{1.2f};
		glm::uvec4    terrainGridParams{
            constants::Class::Terrain::DefaultMaxLODs,
            constants::Class::Terrain::MeshletsPerRow,
            constants::Class::Terrain::TotalMeshlets,
            constants::Class::Terrain::MapDim
        };

		void SetFrameParams(const render::NodeFrameParams& p) {
			cameraPos = p.cameraPosition;
			fov = p.fov;
			terrainGridParams = p.terrainGridParams;
			if (ServiceLocator::Instance().Has<ILightManager>()) {
				auto lightManager = ServiceLocator::Instance().Get<ILightManager>();
				enabled = lightManager->IsSurfelGIEnabled();
				effort = lightManager->GetSurfelGIEffort();
			}
		}

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			auto compile = [&](ComputeShader& shader, const char* path) {
				if (!shader.CompileComputeFromFile(services.device, path)) {
					spdlog::critical("SurfelGINode shader compilation failed: {}", path);
					throw std::runtime_error(std::string("SurfelGINode shader compilation failed: ") + path);
				}
				if (services.shaderWatcher) {
					services.shaderWatcher->RegisterShader(&shader);
				}
			};
			compile(initShader, "shaders/surfel_init.comp");
			compile(maintainShader, "shaders/surfel_maintain.comp");
			compile(gridScanShader, "shaders/surfel_grid_scan.comp");
			compile(gridScatterShader, "shaders/surfel_grid_scatter.comp");
			compile(spawnShader, "shaders/surfel_spawn.comp");
			compile(integrateShader, "shaders/surfel_integrate.comp");
			compile(resolveShader, "shaders/surfel_resolve.comp");
		}

		void Destroy(vk::Device device) {
			initShader.Destroy(device);
			maintainShader.Destroy(device);
			gridScanShader.Destroy(device);
			gridScatterShader.Destroy(device);
			spawnShader.Destroy(device);
			integrateShader.Destroy(device);
			resolveShader.Destroy(device);
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext& ctx) {
			width = ctx.width;
			height = ctx.height;

			const bool active = enabled && (effort > 0.001f);
			r.Domain(graph::ExecutionDomain::Compute).Active(active);

			r.Read<GBufferPosition>();
			r.Read<GBufferNormal>();
			r.Read<GBufferAlbedo>();
			r.Read<DecorTLAS>();
			r.Read<CpuLightsBuffer>();
			r.Read<TerrainMinMaxTexture>();
			r.Read<TerrainClipmapTexture>();
			r.Read<WeatherTexture>();
			r.Read<SkyViewLUT>();
			r.Read<CloudOverheadProbe>();
			r.Read<CloudShadowMap>();
			r.Read<AmbientProbeBuffer>();

			r.Create<SurfelIndirectTexture>();

			r.Modify<SurfelPoolBuffer>();
			r.Modify<SurfelMomentsBuffer>();
			r.Modify<SurfelPoolStateBuffer>();
			r.Modify<SurfelGridCountsBuffer>();
			r.Modify<SurfelGridOffsetsBuffer>();
			r.Modify<SurfelGridCursorsBuffer>();
			r.Modify<SurfelGridListsBuffer>();
			r.Modify<SurfelScanScratchBuffer>();
		}

		static void ComputeBarrier(
			vk::CommandBuffer      cmd,
			vk::PipelineStageFlags srcStage = vk::PipelineStageFlagBits::eComputeShader,
			vk::AccessFlags        srcAccess = vk::AccessFlagBits::eShaderWrite,
			vk::AccessFlags        dstAccess = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
		) {
			vk::MemoryBarrier barrier{srcAccess, dstAccess};
			cmd.pipelineBarrier(
				srcStage,
				vk::PipelineStageFlagBits::eComputeShader,
				vk::DependencyFlags{},
				barrier,
				nullptr,
				nullptr
			);
		}

		void Execute(graph::NodeContext& ctx) {
			if (width == 0 || height == 0) {
				return;
			}

			constexpr std::uint32_t kMaxSurfels = constants::Class::Lighting::SurfelMaxCount;
			constexpr std::uint32_t kTotalCells = constants::Class::Lighting::SurfelTotalCells;
			constexpr std::uint32_t kScanBlockSize = constants::Class::Lighting::SurfelScanBlockSize;
			constexpr std::uint32_t kNumScanBlocks = constants::Class::Lighting::SurfelNumScanBlocks;
			constexpr std::uint32_t kMaxGridListEntries = constants::Class::Lighting::SurfelMaxGridListEntries;

			const SurfelEffortParams ep = ComputeSurfelEffortParams(effort);

			const std::uint32_t surfelPoolIdx = ctx.BufferIndex<SurfelPoolBuffer>();
			const std::uint32_t momentsIdx = ctx.BufferIndex<SurfelMomentsBuffer>();
			const std::uint32_t poolStateIdx = ctx.BufferIndex<SurfelPoolStateBuffer>();
			const std::uint32_t gridCountsIdx = ctx.BufferIndex<SurfelGridCountsBuffer>();
			const std::uint32_t gridOffsetsIdx = ctx.BufferIndex<SurfelGridOffsetsBuffer>();
			const std::uint32_t gridCursorsIdx = ctx.BufferIndex<SurfelGridCursorsBuffer>();
			const std::uint32_t gridListsIdx = ctx.BufferIndex<SurfelGridListsBuffer>();
			const std::uint32_t scanScratchIdx = ctx.BufferIndex<SurfelScanScratchBuffer>();

			const std::uint32_t gPosIdx = ctx.Index<GBufferPosition>();
			const std::uint32_t gNormIdx = ctx.Index<GBufferNormal>();
			const std::uint32_t gAlbedoIdx = ctx.Index<GBufferAlbedo>();
			const std::uint32_t decorTlasIdx = ctx.Index<DecorTLAS>();
			const std::uint32_t cpuLightsIdx = ctx.BufferIndex<CpuLightsBuffer>();
			const std::uint32_t minMaxIdx = ctx.Index<TerrainMinMaxTexture>();
			const std::uint32_t clipmapIdx = ctx.Index<TerrainClipmapTexture>();
			const std::uint32_t weatherIdx = ctx.Index<WeatherTexture>();
			const std::uint32_t skyViewIdx = ctx.Index<SkyViewLUT>();
			const std::uint32_t cloudProbeIdx = ctx.Index<CloudOverheadProbe>();
			const std::uint32_t cloudShadowIdx = ctx.Index<CloudShadowMap>();
			const std::uint32_t outIndirectIdx = ctx.StorageIndex<SurfelIndirectTexture>();
			const std::uint32_t ambientIdx = initialized ? ctx.BufferIndex<AmbientProbeBuffer>() : 0u;

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));

			const float fovScale = 2.0f * std::tan(std::max(fov, 0.1f) * 0.5f);

			// Pass 0: One-time GPU pool initialization (freeList = [0..MAX_SURFELS-1], freeCount = MAX_SURFELS)
			if (!initialized) {
				SurfelInitPushConstants initPush{
					.surfelPoolIndex = surfelPoolIdx,
					.poolStateIndex = poolStateIdx,
					.maxSurfels = kMaxSurfels,
					.pad0 = 0u,
				};
				render::ResolvedPipeline initRes = render::BindCompute(ctx, *pipelineLibrary, initShader, initPush);
				if (!initRes.pipeline) {
					return;
				}
				vkCmd.dispatch((kMaxSurfels + 63u) / 64u, 1, 1);
				ComputeBarrier(vkCmd);
				initialized = true;
			}

			// Clear cellCounts to 0 before Pass 1
			if (auto* physReg = dynamic_cast<graph::PhysicalResourceRegistry*>(ctx.resources)) {
				if (auto countsBuf = physReg->GetBuffer<SurfelGridCountsBuffer>()) {
					vkCmd.fillBuffer(countsBuf->GetBuffer(), 0, SurfelGridCountsBuffer::kByteSize, 0);
					ComputeBarrier(
						vkCmd,
						vk::PipelineStageFlagBits::eTransfer,
						vk::AccessFlagBits::eTransferWrite,
						vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
					);
				} else {
					spdlog::error("SurfelGINode: GetBuffer<SurfelGridCountsBuffer>() returned null — cellCounts not cleared!");
				}
			} else {
				spdlog::error("SurfelGINode: ctx.resources is not PhysicalResourceRegistry — cellCounts not cleared!");
			}

			const std::uint32_t curFrame = ++frameIndex;

			// Pass 1: Aging, recycling & grid cell counting
			{
				SurfelMaintainPushConstants maintainPush{
					.spawnParams = glm::vec4(ep.targetScreenRadiusPx, fovScale, static_cast<float>(height), 0.0f),
					.surfelPoolIndex = surfelPoolIdx,
					.poolStateIndex = poolStateIdx,
					.gridCountsIndex = gridCountsIdx,
					.maxSurfels = kMaxSurfels,
					.maxActiveSurfels = ep.maxActiveSurfels,
					.frameIndex = curFrame,
				};
				render::ResolvedPipeline res = render::BindCompute(ctx, *pipelineLibrary, maintainShader, maintainPush);
				if (!res.pipeline) {
					return;
				}
				vkCmd.dispatch((kMaxSurfels + 63u) / 64u, 1, 1);
				ComputeBarrier(vkCmd);
			}

			// Pass 2: 3-stage exclusive prefix sum over grid cell counts + cursor clear
			{
				SurfelGridScanPushConstants scanPush{
					.gridCountsIndex = gridCountsIdx,
					.gridOffsetsIndex = gridOffsetsIdx,
					.gridCursorsIndex = gridCursorsIdx,
					.scanScratchIndex = scanScratchIdx,
					.stage = 0u,
				};
				render::ResolvedPipeline res0 = render::BindCompute(ctx, *pipelineLibrary, gridScanShader, scanPush);
				if (!res0.pipeline) {
					return;
				}
				vkCmd.dispatch(kNumScanBlocks, 1, 1);
				ComputeBarrier(vkCmd);

				scanPush.stage = 1u;
				render::BindCompute(ctx, *pipelineLibrary, gridScanShader, scanPush);
				vkCmd.dispatch(1, 1, 1);
				ComputeBarrier(vkCmd);

				scanPush.stage = 2u;
				render::BindCompute(ctx, *pipelineLibrary, gridScanShader, scanPush);
				vkCmd.dispatch((kTotalCells + kScanBlockSize - 1u) / kScanBlockSize, 1, 1);
				ComputeBarrier(vkCmd);
			}

			// Pass 3: Scatter active surfels into overlapping GIBS grid cells
			{
				SurfelGridScatterPushConstants scatterPush{
					.surfelPoolIndex = surfelPoolIdx,
					.gridOffsetsIndex = gridOffsetsIdx,
					.gridCursorsIndex = gridCursorsIdx,
					.gridListsIndex = gridListsIdx,
					.maxSurfels = kMaxSurfels,
					.maxGridListEntries = kMaxGridListEntries,
				};
				render::ResolvedPipeline res = render::BindCompute(ctx, *pipelineLibrary, gridScatterShader, scatterPush);
				if (!res.pipeline) {
					return;
				}
				vkCmd.dispatch((kMaxSurfels + 63u) / 64u, 1, 1);
				ComputeBarrier(vkCmd);
			}

			// Pass 4: Screen-space coverage evaluation & surfel spawning
			{
				SurfelSpawnPushConstants spawnPush{
					.spawnParams = glm::vec4(ep.targetScreenRadiusPx, fovScale, ep.coverageThreshold, 0.0f),
					.screenSize = glm::uvec2(width, height),
					.surfelPoolIndex = surfelPoolIdx,
					.momentsIndex = momentsIdx,
					.poolStateIndex = poolStateIdx,
					.gridCountsIndex = gridCountsIdx,
					.gridOffsetsIndex = gridOffsetsIdx,
					.gridListsIndex = gridListsIdx,
					.gPositionIndex = gPosIdx,
					.gNormalIndex = gNormIdx,
					.gAlbedoIndex = gAlbedoIdx,
					.maxSurfels = kMaxSurfels,
					.maxActiveSurfels = ep.maxActiveSurfels,
					.maxGridListEntries = kMaxGridListEntries,
					.ambientProbeIndex = ambientIdx,
				};
				render::ResolvedPipeline res = render::BindCompute(ctx, *pipelineLibrary, spawnShader, spawnPush);
				if (!res.pipeline) {
					return;
				}
				vkCmd.dispatch((width + 15u) / 16u, (height + 15u) / 16u, 1);
				ComputeBarrier(vkCmd);
			}

			// Pass 5: Hemispherical ray integration & multi-scale temporal filtering
			{
				const std::uint32_t integrateGroups = (kMaxSurfels + ep.integrateStride - 1u) / ep.integrateStride;
				SurfelIntegratePushConstants integratePush{
					.terrainGridParams = terrainGridParams,
					.maxTraceDistScale = ep.maxTraceDistScale,
					.surfelPoolIndex = surfelPoolIdx,
					.momentsIndex = momentsIdx,
					.gridCountsIndex = gridCountsIdx,
					.gridOffsetsIndex = gridOffsetsIdx,
					.gridListsIndex = gridListsIdx,
					.decorTlasIndex = decorTlasIdx,
					.cpuLightsIndex = cpuLightsIdx,
					.minMaxIndex = minMaxIdx,
					.clipmapIndex = clipmapIdx,
					.weatherStorageIndex = weatherIdx,
					.skyViewIndex = skyViewIdx,
					.maxSurfels = kMaxSurfels,
					.frameIndex = curFrame,
					.raysPerSurfel = ep.raysPerSurfel,
					.integrateStride = ep.integrateStride,
					.integrateOffset = curFrame % ep.integrateStride,
					.maxBounceGather = ep.maxBounceGather,
					.maxGridListEntries = kMaxGridListEntries,
					.cloudProbeIndex = cloudProbeIdx,
					.cloudShadowIndex = cloudShadowIdx,
					.cloudBaseAlt = 5000.0f,
					.cloudTopAlt = 20000.0f,
					.cloudExtinction = 1.8f,
					.cloudMaxDist = 40000.0f,
					.cloudProbeFadeStart = 1500.0f,
					.cloudProbeFadeEnd = 4500.0f,
					.cloudAlbedoScale = 0.6f,
				};
				render::ResolvedPipeline res =
					render::BindCompute(ctx, *pipelineLibrary, integrateShader, integratePush);
				if (!res.pipeline) {
					return;
				}
				vkCmd.dispatch(integrateGroups, 1, 1);
				ComputeBarrier(vkCmd);
			}

			// Pass 6: Screen-space resolve with Chebyshev leak filtering
			{
				SurfelResolvePushConstants resolvePush{
					.screenSize = glm::uvec2(width, height),
					.surfelPoolIndex = surfelPoolIdx,
					.momentsIndex = momentsIdx,
					.gridCountsIndex = gridCountsIdx,
					.gridOffsetsIndex = gridOffsetsIdx,
					.gridListsIndex = gridListsIdx,
					.gPositionIndex = gPosIdx,
					.gNormalIndex = gNormIdx,
					.gAlbedoIndex = gAlbedoIdx,
					.outIndirectIndex = outIndirectIdx,
					.frameIndex = curFrame,
					.maxResolveGather = ep.maxResolveGather,
					.maxGridListEntries = kMaxGridListEntries,
				};
				render::ResolvedPipeline res = render::BindCompute(ctx, *pipelineLibrary, resolveShader, resolvePush);
				if (!res.pipeline) {
					return;
				}
				vkCmd.dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1);
			}
		}
	};

	BRASSICA_REGISTER_NODE(SurfelGINode);

} // namespace brassica
