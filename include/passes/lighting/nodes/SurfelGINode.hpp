#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>
#include <glm/packing.hpp>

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
		std::uint32_t surfelMetaIndex{0};
		std::uint32_t coverageIndex{0};
		std::uint32_t cellDirtyIndex{0};
		std::uint32_t priorityHistIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t maxActiveSurfels{65536u};
		std::uint32_t frameIndex{0};
		std::uint32_t reservoirIndex{0};
		std::uint32_t fadeDormantPacked{0}; // low16: evictFadeFrames, high16: dormantFrames
	};

	struct SurfelGridScanPushConstants {
		std::uint32_t gridCountsIndex{0};
		std::uint32_t gridOffsetsIndex{0};
		std::uint32_t gridCursorsIndex{0};
		std::uint32_t scanScratchIndex{0};
		std::uint32_t guidingIndex{0};
		std::uint32_t stage{0};
		float         guidingDecay{constants::Class::Lighting::DefaultSurfelGuidingDecay};
		std::uint32_t pad1{0};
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
		std::uint32_t surfelMetaIndex{0};
	};

	struct SurfelRayBudgetPushConstants {
		std::uint32_t priorityHistIndex{0};
		std::uint32_t taskHeaderIndex{0};
		std::uint32_t rayBudget{49152u};
		std::uint32_t maxTasks{8192u};
		std::uint32_t baseRays{8u};
		std::uint32_t stage{0};
		float         maintenanceFloor{constants::Class::Lighting::DefaultSurfelMaintenanceFloor};
		std::uint32_t pad1{0};
	};

	struct SurfelRayCompactPushConstants {
		std::uint32_t surfelMetaIndex{0};
		std::uint32_t taskHeaderIndex{0};
		std::uint32_t rayTasksIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t maxTasks{8192u};
		std::uint32_t baseRays{8u};
		std::uint32_t frameIndex{0};
		std::uint32_t pad0{0};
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
		std::uint32_t lightsPacked{0}; // low16: cpuLightsIndex, high16: gpuLightsIndex
		std::uint32_t minMaxIndex{0};
		std::uint32_t clipmapIndex{0};
		std::uint32_t weatherStorageIndex{0};
		std::uint32_t skyViewIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t frameIndex{0};
		std::uint32_t maxBounceGather{16u};
		std::uint32_t maxGridListEntries{constants::Class::Lighting::SurfelMaxGridListEntries};
		std::uint32_t surfelMetaIndex{0};
		std::uint32_t cellDirtyIndex{0};
		std::uint32_t guidingIndex{0};
		std::uint32_t rayTasksIndex{0};
		std::uint32_t reservoirIndex{0};
		std::uint32_t reservoirScratchIndex{0};
		std::uint32_t cloudProbeShadowPacked{0}; // low16: cloudProbeIndex, high16: cloudShadowIndex
		std::uint32_t cloudBaseTopPacked{0};     // glm::packHalf2x16(vec2(cloudBaseAlt, cloudTopAlt))
		std::uint32_t cloudExtAlbedoPacked{0};   // glm::packHalf2x16(vec2(cloudExtinction, cloudAlbedoScale))
		std::uint32_t cloudFadePacked{0};        // glm::packHalf2x16(vec2(cloudProbeFadeStart, cloudProbeFadeEnd))
		std::uint32_t restirConfigPacked{0};     // bit0: enableRestir, bit1: enableLocalRIS, [8..15]: maxTemporalM, [16..23]: maxAgeFrames, [24..31]: fireflyScale*32
		float         cloudMaxDist{40000.0f};
	};

	struct SurfelRestirSpatialPushConstants {
		glm::uvec4    terrainGridParams{0};
		std::uint32_t surfelPoolIndex{0};
		std::uint32_t surfelMetaIndex{0};
		std::uint32_t gridCountsIndex{0};
		std::uint32_t gridOffsetsIndex{0};
		std::uint32_t gridListsIndex{0};
		std::uint32_t cellDirtyIndex{0};
		std::uint32_t rayTasksIndex{0};
		std::uint32_t reservoirIndex{0};
		std::uint32_t reservoirScratchIndex{0};
		std::uint32_t decorTlasIndex{0};
		std::uint32_t minMaxIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t maxGridListEntries{constants::Class::Lighting::SurfelMaxGridListEntries};
		std::uint32_t frameIndex{0};
		std::uint32_t restirFlagsAndAge{0}; // bit0: enableRestir, [8..15]: maxAgeFrames
		float         spatialMaxCamDist{constants::Class::Lighting::SurfelRestirSpatialMaxCamDist};
		float         maxJacobian{constants::Class::Lighting::SurfelRestirMaxJacobian};
		float         restirBlendWeight{constants::Class::Lighting::DefaultSurfelRestirBlendWeight};
		float         fireflyClampScale{constants::Class::Lighting::DefaultSurfelFireflyClampScale};
		float         dirtyReactivity{constants::Class::Lighting::DefaultSurfelDirtyReactivity};
	};

	struct SurfelRestirCommitPushConstants {
		std::uint32_t taskHeaderIndex{0};
		std::uint32_t rayTasksIndex{0};
		std::uint32_t reservoirScratchIndex{0};
		std::uint32_t reservoirIndex{0};
		std::uint32_t maxSurfels{constants::Class::Lighting::SurfelMaxCount};
		std::uint32_t pad0{0};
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
		std::uint32_t maxResolveGather{160u};
		std::uint32_t maxGridListEntries{constants::Class::Lighting::SurfelMaxGridListEntries};
		std::uint32_t surfelMetaIndex{0};
		std::uint32_t coverageIndex{0};
		std::uint32_t fadeDormantPacked{0}; // low16: evictFadeFrames, high16: dormantFrames
	};

	static_assert(sizeof(SurfelMaintainPushConstants) <= 128, "SurfelMaintainPushConstants exceeds 128-byte minimum push limit");
	static_assert(sizeof(SurfelGridScanPushConstants) <= 128, "SurfelGridScanPushConstants exceeds 128-byte minimum push limit");
	static_assert(sizeof(SurfelRayBudgetPushConstants) <= 128, "SurfelRayBudgetPushConstants exceeds 128-byte minimum push limit");
	static_assert(sizeof(SurfelRayCompactPushConstants) <= 128, "SurfelRayCompactPushConstants exceeds 128-byte minimum push limit");
	static_assert(sizeof(SurfelIntegratePushConstants) <= 128, "SurfelIntegratePushConstants exceeds 128-byte minimum push limit");
	static_assert(sizeof(SurfelRestirSpatialPushConstants) <= 128, "SurfelRestirSpatialPushConstants exceeds 128-byte minimum push limit");
	static_assert(sizeof(SurfelRestirCommitPushConstants) <= 128, "SurfelRestirCommitPushConstants exceeds 128-byte minimum push limit");
	static_assert(sizeof(SurfelResolvePushConstants) <= 128, "SurfelResolvePushConstants exceeds 128-byte minimum push limit");

	struct SurfelGINode: render::NodeRegistrar<SurfelGINode> {
		render::PipelineLibrary* pipelineLibrary = nullptr;
		ComputeShader            initShader;
		ComputeShader            maintainShader;
		ComputeShader            gridScanShader;
		ComputeShader            gridScatterShader;
		ComputeShader            spawnShader;
		ComputeShader            rayBudgetShader;
		ComputeShader            rayCompactShader;
		ComputeShader            integrateShader;
		ComputeShader            restirSpatialShader;
		ComputeShader            restirCommitShader;
		ComputeShader            resolveShader;

		std::uint32_t         width{0};
		std::uint32_t         height{0};
		std::uint32_t         frameIndex{0};
		bool                  initialized{false};
		bool                  enabled{constants::Class::Lighting::DefaultSurfelGIEnabled};
		float                 effort{constants::Class::Lighting::DefaultSurfelGIEffort};
		SurfelCadenceSettings cadence{};
		SurfelRestirSettings  restir{};
		glm::vec3             cameraPos{0.0f};
		float                 fov{1.2f};
		glm::uvec4            terrainGridParams{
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
				cadence = lightManager->GetSurfelCadenceSettings();
				restir = lightManager->GetSurfelRestirSettings();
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
			compile(rayBudgetShader, "shaders/surfel_ray_budget.comp");
			compile(rayCompactShader, "shaders/surfel_ray_compact.comp");
			compile(integrateShader, "shaders/surfel_integrate.comp");
			compile(restirSpatialShader, "shaders/surfel_restir_spatial.comp");
			compile(restirCommitShader, "shaders/surfel_restir_commit.comp");
			compile(resolveShader, "shaders/surfel_resolve.comp");
		}

		void Destroy(vk::Device device) {
			initShader.Destroy(device);
			maintainShader.Destroy(device);
			gridScanShader.Destroy(device);
			gridScatterShader.Destroy(device);
			spawnShader.Destroy(device);
			rayBudgetShader.Destroy(device);
			rayCompactShader.Destroy(device);
			integrateShader.Destroy(device);
			restirSpatialShader.Destroy(device);
			restirCommitShader.Destroy(device);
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
			r.Read<GpuLightsBuffer>();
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
			r.Modify<SurfelMetaBuffer>();
			r.Modify<SurfelCoverageBuffer>();
			r.Modify<SurfelCellDirtyBuffer>();
			r.Modify<SurfelPriorityHistBuffer>();
			r.Modify<SurfelTaskHeaderBuffer>();
			r.Modify<SurfelRayTasksBuffer>();
			r.Modify<SurfelGuidingBuffer>();
			r.Modify<SurfelReservoirBuffer>();
			r.Modify<SurfelReservoirScratchBuffer>();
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
			constexpr std::uint32_t kDirtySideBytes = constants::Class::Lighting::SurfelDirtyWordsPerSide * 4u;

			const SurfelEffortParams ep = ComputeSurfelEffortParams(effort);
			const std::uint32_t      effectiveRayBudget = std::clamp(
				static_cast<std::uint32_t>(std::lround(static_cast<float>(ep.rayBudget) * std::clamp(cadence.rayBudgetScale, 0.25f, 4.0f))),
				4096u,
				524288u
			);
			const std::uint32_t fadeDormantPacked =
				(std::clamp(cadence.evictFadeFrames, 1u, 32u) & 0xFFFFu) |
				((std::clamp(cadence.dormantFrames, 4u, 120u) & 0xFFFFu) << 16u);

			const std::uint32_t surfelPoolIdx = ctx.BufferIndex<SurfelPoolBuffer>();
			const std::uint32_t momentsIdx = ctx.BufferIndex<SurfelMomentsBuffer>();
			const std::uint32_t poolStateIdx = ctx.BufferIndex<SurfelPoolStateBuffer>();
			const std::uint32_t gridCountsIdx = ctx.BufferIndex<SurfelGridCountsBuffer>();
			const std::uint32_t gridOffsetsIdx = ctx.BufferIndex<SurfelGridOffsetsBuffer>();
			const std::uint32_t gridCursorsIdx = ctx.BufferIndex<SurfelGridCursorsBuffer>();
			const std::uint32_t gridListsIdx = ctx.BufferIndex<SurfelGridListsBuffer>();
			const std::uint32_t scanScratchIdx = ctx.BufferIndex<SurfelScanScratchBuffer>();
			const std::uint32_t surfelMetaIdx = ctx.BufferIndex<SurfelMetaBuffer>();
			const std::uint32_t coverageIdx = ctx.BufferIndex<SurfelCoverageBuffer>();
			const std::uint32_t cellDirtyIdx = ctx.BufferIndex<SurfelCellDirtyBuffer>();
			const std::uint32_t priorityHistIdx = ctx.BufferIndex<SurfelPriorityHistBuffer>();
			const std::uint32_t taskHeaderIdx = ctx.BufferIndex<SurfelTaskHeaderBuffer>();
			const std::uint32_t rayTasksIdx = ctx.BufferIndex<SurfelRayTasksBuffer>();
			const std::uint32_t guidingIdx = ctx.BufferIndex<SurfelGuidingBuffer>();
			const std::uint32_t reservoirIdx = ctx.BufferIndex<SurfelReservoirBuffer>();
			const std::uint32_t reservoirScratchIdx = ctx.BufferIndex<SurfelReservoirScratchBuffer>();

			const std::uint32_t gPosIdx = ctx.Index<GBufferPosition>();
			const std::uint32_t gNormIdx = ctx.Index<GBufferNormal>();
			const std::uint32_t gAlbedoIdx = ctx.Index<GBufferAlbedo>();
			const std::uint32_t decorTlasIdx = ctx.Index<DecorTLAS>();
			const std::uint32_t cpuLightsIdx = ctx.BufferIndex<CpuLightsBuffer>();
			const std::uint32_t gpuLightsIdx = ctx.BufferIndex<GpuLightsBuffer>();
			const std::uint32_t minMaxIdx = ctx.Index<TerrainMinMaxTexture>();
			const std::uint32_t clipmapIdx = ctx.Index<TerrainClipmapTexture>();
			const std::uint32_t weatherIdx = ctx.Index<WeatherTexture>();
			const std::uint32_t skyViewIdx = ctx.Index<SkyViewLUT>();
			const std::uint32_t cloudProbeIdx = ctx.Index<CloudOverheadProbe>();
			const std::uint32_t cloudShadowIdx = ctx.Index<CloudShadowMap>();
			const std::uint32_t outIndirectIdx = ctx.StorageIndex<SurfelIndirectTexture>();
			const std::uint32_t ambientIdx = initialized ? ctx.BufferIndex<AmbientProbeBuffer>() : 0u;

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			auto*             physReg = dynamic_cast<graph::PhysicalResourceRegistry*>(ctx.resources);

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

				if (physReg) {
					if (auto b = physReg->GetBuffer<SurfelMetaBuffer>()) {
						vkCmd.fillBuffer(b->GetBuffer(), 0, SurfelMetaBuffer::kByteSize, 0);
					}
					if (auto b = physReg->GetBuffer<SurfelCoverageBuffer>()) {
						vkCmd.fillBuffer(b->GetBuffer(), 0, SurfelCoverageBuffer::kByteSize, 0);
					}
					if (auto b = physReg->GetBuffer<SurfelCellDirtyBuffer>()) {
						vkCmd.fillBuffer(b->GetBuffer(), 0, SurfelCellDirtyBuffer::kByteSize, 0);
					}
					if (auto b = physReg->GetBuffer<SurfelGuidingBuffer>()) {
						vkCmd.fillBuffer(b->GetBuffer(), 0, SurfelGuidingBuffer::kByteSize, 0);
					}
					if (auto b = physReg->GetBuffer<SurfelReservoirBuffer>()) {
						vkCmd.fillBuffer(b->GetBuffer(), 0, SurfelReservoirBuffer::kByteSize, 0);
					}
				}
				ComputeBarrier(
					vkCmd,
					vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer,
					vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite,
					vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
				);
				initialized = true;
			}

			// Advance frameIndex before clearing so parity matches all passes this frame
			const std::uint32_t curFrame = ++frameIndex;
			const std::uint32_t currDirtyOffset = (curFrame & 1u) * kDirtySideBytes;

			// Batched clear: gridCounts, priorityHist, and current cellDirty parity side
			if (physReg) {
				bool cleared = false;
				if (auto countsBuf = physReg->GetBuffer<SurfelGridCountsBuffer>()) {
					vkCmd.fillBuffer(countsBuf->GetBuffer(), 0, SurfelGridCountsBuffer::kByteSize, 0);
					cleared = true;
				} else {
					spdlog::error("SurfelGINode: GetBuffer<SurfelGridCountsBuffer>() returned null — cellCounts not cleared!");
				}
				if (auto histBuf = physReg->GetBuffer<SurfelPriorityHistBuffer>()) {
					vkCmd.fillBuffer(histBuf->GetBuffer(), 0, SurfelPriorityHistBuffer::kByteSize, 0);
					cleared = true;
				}
				if (auto dirtyBuf = physReg->GetBuffer<SurfelCellDirtyBuffer>()) {
					vkCmd.fillBuffer(dirtyBuf->GetBuffer(), currDirtyOffset, kDirtySideBytes, 0);
					cleared = true;
				}
				if (cleared) {
					ComputeBarrier(
						vkCmd,
						vk::PipelineStageFlagBits::eTransfer,
						vk::AccessFlagBits::eTransferWrite,
						vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite
					);
				}
			} else {
				spdlog::error("SurfelGINode: ctx.resources is not PhysicalResourceRegistry — cellCounts not cleared!");
			}

			// Pass 1: Fade-out eviction, coverage[prev] read+clear, dirty check, cell counting, priority histogram
			{
				SurfelMaintainPushConstants maintainPush{
					.spawnParams = glm::vec4(ep.targetScreenRadiusPx, fovScale, static_cast<float>(height), 0.0f),
					.surfelPoolIndex = surfelPoolIdx,
					.poolStateIndex = poolStateIdx,
					.gridCountsIndex = gridCountsIdx,
					.surfelMetaIndex = surfelMetaIdx,
					.coverageIndex = coverageIdx,
					.cellDirtyIndex = cellDirtyIdx,
					.priorityHistIndex = priorityHistIdx,
					.maxSurfels = kMaxSurfels,
					.maxActiveSurfels = ep.maxActiveSurfels,
					.frameIndex = curFrame,
					.reservoirIndex = reservoirIdx,
					.fadeDormantPacked = fadeDormantPacked,
				};
				render::ResolvedPipeline res = render::BindCompute(ctx, *pipelineLibrary, maintainShader, maintainPush);
				if (!res.pipeline) {
					return;
				}
				vkCmd.dispatch((kMaxSurfels + 63u) / 64u, 1, 1);
				ComputeBarrier(vkCmd);
			}

			// Pass 2: 3-stage exclusive prefix sum over grid cell counts + cursor clear + guiding decay
			{
				SurfelGridScanPushConstants scanPush{
					.gridCountsIndex = gridCountsIdx,
					.gridOffsetsIndex = gridOffsetsIdx,
					.gridCursorsIndex = gridCursorsIdx,
					.scanScratchIndex = scanScratchIdx,
					.guidingIndex = guidingIdx,
					.stage = 0u,
					.guidingDecay = std::clamp(cadence.guidingDecay, 0.5f, 0.999f),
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

			// Pass 4: Screen-space coverage evaluation & surfel spawning (with metadata init)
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
					.surfelMetaIndex = surfelMetaIdx,
				};
				render::ResolvedPipeline res = render::BindCompute(ctx, *pipelineLibrary, spawnShader, spawnPush);
				if (!res.pipeline) {
					return;
				}
				vkCmd.dispatch((width + 15u) / 16u, (height + 15u) / 16u, 1);
				ComputeBarrier(vkCmd);
			}

			// Pass 4b (stage 0): Priority cutoff calculation
			SurfelRayBudgetPushConstants budgetPush{
				.priorityHistIndex = priorityHistIdx,
				.taskHeaderIndex = taskHeaderIdx,
				.rayBudget = effectiveRayBudget,
				.maxTasks = ep.maxRayTasks,
				.baseRays = ep.raysPerSurfel,
				.stage = 0u,
				.maintenanceFloor = std::clamp(cadence.maintenanceFloor, 0.0f, 0.90f),
			};
			if (!render::BindCompute(ctx, *pipelineLibrary, rayBudgetShader, budgetPush).pipeline) {
				return;
			}
			vkCmd.dispatch(1, 1, 1);
			ComputeBarrier(vkCmd);

			// Pass 4c: Workgroup-batched compaction into SurfelRayTasksBuffer
			SurfelRayCompactPushConstants compactPush{
				.surfelMetaIndex = surfelMetaIdx,
				.taskHeaderIndex = taskHeaderIdx,
				.rayTasksIndex = rayTasksIdx,
				.maxSurfels = kMaxSurfels,
				.maxTasks = ep.maxRayTasks,
				.baseRays = ep.raysPerSurfel,
				.frameIndex = curFrame,
			};
			if (!render::BindCompute(ctx, *pipelineLibrary, rayCompactShader, compactPush).pipeline) {
				return;
			}
			vkCmd.dispatch((kMaxSurfels + 63u) / 64u, 1, 1);
			ComputeBarrier(vkCmd);

			// Pass 4b (stage 1): Clamp indirect dispatchX
			budgetPush.stage = 1u;
			render::BindCompute(ctx, *pipelineLibrary, rayBudgetShader, budgetPush);
			vkCmd.dispatch(1, 1, 1);

			vk::MemoryBarrier indBarrier{
				vk::AccessFlagBits::eShaderWrite,
				vk::AccessFlagBits::eIndirectCommandRead | vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
			};
			vkCmd.pipelineBarrier(
				vk::PipelineStageFlagBits::eComputeShader,
				vk::PipelineStageFlagBits::eDrawIndirect | vk::PipelineStageFlagBits::eComputeShader,
				vk::DependencyFlags{},
				indBarrier,
				nullptr,
				nullptr
			);

			auto headerBuf = physReg ? physReg->GetBuffer<SurfelTaskHeaderBuffer>() : nullptr;

			const std::uint32_t lightsPacked = (cpuLightsIdx & 0xFFFFu) | ((gpuLightsIdx & 0xFFFFu) << 16u);
			const std::uint32_t cloudProbeShadowPacked = (cloudProbeIdx & 0xFFFFu) | ((cloudShadowIdx & 0xFFFFu) << 16u);
			const std::uint32_t fireflyPackedByte =
				std::clamp(static_cast<std::uint32_t>(std::lround(cadence.fireflyClampScale * 32.0f)), 8u, 255u);
			const std::uint32_t restirFlags =
				(restir.enabled ? 1u : 0u) |
				((restir.enabled && restir.enableLocalRIS) ? 2u : 0u);
			const std::uint32_t restirConfigPacked =
				restirFlags |
				((std::clamp(restir.maxTemporalM, 1u, 64u) & 0xFFu) << 8u) |
				((std::clamp(restir.maxAgeFrames, 1u, 64u) & 0xFFu) << 16u) |
				((fireflyPackedByte & 0xFFu) << 24u);

			// Pass 5: Indirect task-queue integration, guiding, local-light RIS & temporal ReSTIR
			{
				SurfelIntegratePushConstants integratePush{
					.terrainGridParams = terrainGridParams,
					.maxTraceDistScale = ep.maxTraceDistScale,
					.surfelPoolIndex = surfelPoolIdx,
					.momentsIndex = momentsIdx,
					.gridCountsIndex = gridCountsIdx,
					.gridOffsetsIndex = gridOffsetsIdx,
					.gridListsIndex = gridListsIdx,
					.decorTlasIndex = decorTlasIdx,
					.lightsPacked = lightsPacked,
					.minMaxIndex = minMaxIdx,
					.clipmapIndex = clipmapIdx,
					.weatherStorageIndex = weatherIdx,
					.skyViewIndex = skyViewIdx,
					.maxSurfels = kMaxSurfels,
					.frameIndex = curFrame,
					.maxBounceGather = ep.maxBounceGather,
					.maxGridListEntries = kMaxGridListEntries,
					.surfelMetaIndex = surfelMetaIdx,
					.cellDirtyIndex = cellDirtyIdx,
					.guidingIndex = guidingIdx,
					.rayTasksIndex = rayTasksIdx,
					.reservoirIndex = reservoirIdx,
					.reservoirScratchIndex = reservoirScratchIdx,
					.cloudProbeShadowPacked = cloudProbeShadowPacked,
					.cloudBaseTopPacked = glm::packHalf2x16(glm::vec2(5000.0f, 20000.0f)),
					.cloudExtAlbedoPacked = glm::packHalf2x16(glm::vec2(1.8f, 0.6f)),
					.cloudFadePacked = glm::packHalf2x16(glm::vec2(1500.0f, 4500.0f)),
					.restirConfigPacked = restirConfigPacked,
					.cloudMaxDist = 40000.0f,
				};
				if (!render::BindCompute(ctx, *pipelineLibrary, integrateShader, integratePush).pipeline) {
					return;
				}
				if (headerBuf) {
					vkCmd.dispatchIndirect(headerBuf->GetBuffer(), 0);
				}
				ComputeBarrier(vkCmd);
			}

			// Pass 5b: Read-only spatial ReSTIR reuse (skipped internally if disabled) + MSME + dirty broadcast
			{
				const std::uint32_t restirFlagsAndAge =
					(restir.enabled ? 1u : 0u) |
					((std::clamp(restir.maxAgeFrames, 1u, 64u) & 0xFFu) << 8u);
				SurfelRestirSpatialPushConstants spPush{
					.terrainGridParams = terrainGridParams,
					.surfelPoolIndex = surfelPoolIdx,
					.surfelMetaIndex = surfelMetaIdx,
					.gridCountsIndex = gridCountsIdx,
					.gridOffsetsIndex = gridOffsetsIdx,
					.gridListsIndex = gridListsIdx,
					.cellDirtyIndex = cellDirtyIdx,
					.rayTasksIndex = rayTasksIdx,
					.reservoirIndex = reservoirIdx,
					.reservoirScratchIndex = reservoirScratchIdx,
					.decorTlasIndex = decorTlasIdx,
					.minMaxIndex = minMaxIdx,
					.maxSurfels = kMaxSurfels,
					.maxGridListEntries = kMaxGridListEntries,
					.frameIndex = curFrame,
					.restirFlagsAndAge = restirFlagsAndAge,
					.spatialMaxCamDist = std::clamp(restir.spatialMaxCamDist, 4.0f, 512.0f),
					.maxJacobian = std::clamp(restir.maxJacobian, 1.5f, 16.0f),
					.restirBlendWeight = std::clamp(restir.blendWeight, 0.0f, 1.0f),
					.fireflyClampScale = std::clamp(cadence.fireflyClampScale, 0.25f, 8.0f),
					.dirtyReactivity = std::clamp(cadence.dirtyReactivity, 0.1f, 1.0f),
				};
				if (!render::BindCompute(ctx, *pipelineLibrary, restirSpatialShader, spPush).pipeline) {
					return;
				}
				if (headerBuf) {
					vkCmd.dispatchIndirect(headerBuf->GetBuffer(), 0);
				}
				ComputeBarrier(vkCmd);
			}

			// Pass 5c: Commit temporal reservoirs back into persistent pool (only when ReSTIR is enabled)
			if (restir.enabled) {
				SurfelRestirCommitPushConstants cmPush{
					.taskHeaderIndex = taskHeaderIdx,
					.rayTasksIndex = rayTasksIdx,
					.reservoirScratchIndex = reservoirScratchIdx,
					.reservoirIndex = reservoirIdx,
					.maxSurfels = kMaxSurfels,
				};
				if (!render::BindCompute(ctx, *pipelineLibrary, restirCommitShader, cmPush).pipeline) {
					return;
				}
				vkCmd.dispatch((ep.maxRayTasks + 63u) / 64u, 1, 1);
				ComputeBarrier(vkCmd);
			}

			// Pass 6: Screen-space resolve with plane-distance, fade ramps, sparse votes & re-entry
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
					.surfelMetaIndex = surfelMetaIdx,
					.coverageIndex = coverageIdx,
					.fadeDormantPacked = fadeDormantPacked,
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
