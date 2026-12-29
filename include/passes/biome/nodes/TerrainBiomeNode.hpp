#pragma once

#include <algorithm>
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
#include "passes/RenderPhases.hpp"
#include "resources.hpp"
#include "resources/core.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct ClimateInitialPushConstants {
		std::uint32_t outStaticStorageIdx{0};
		std::uint32_t outStorageIdx1{0};
		std::uint32_t outStorageIdx2{0};
		std::uint32_t textureDim{constants::Weather::kCoverageTextureDim};
	};

	struct ClimateCAPushConstants {
		std::uint32_t staticMapStorageIdx{0};
		std::uint32_t inMapStorageIdx1{0};
		std::uint32_t inMapStorageIdx2{0};
		std::uint32_t outMapStorageIdx1{0};
		std::uint32_t outMapStorageIdx2{0};
		std::uint32_t weatherOutStorageIdx{0};
		std::uint32_t climateBiomeIndex{0};
		std::uint32_t effectStateIndex{0};
		std::uint32_t textureDim{constants::Weather::kCoverageTextureDim};
		std::uint32_t cellOffset{0};
		std::uint32_t cellsPerUpdate{constants::Weather::kCellsPerUpdate};
		std::uint32_t cpuLightsIndex{0};
	};

	struct TerrainBiomeNode: render::NodeRegistrar<TerrainBiomeNode> {
		render::PipelineLibrary* pipelineLibrary = nullptr;
		ComputeShader            initialShader;
		ComputeShader            caShader;

		bool          forceRegeneration{true};
		bool          hasEverGenerated{false};
		bool          pingPongState{false};
		std::uint32_t frameCounter{0};
		std::uint32_t cellOffset{0};
		std::uint32_t cellsPerUpdate{constants::Weather::kCellsPerUpdate};
		bool          paused{false};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			if (!initialShader.CompileComputeFromFile(services.device, "shaders/climate_initial.comp") ||
			    !caShader.CompileComputeFromFile(services.device, "shaders/climate_ca.comp")) {
				spdlog::critical("TerrainBiomeNode shader compilation failed.");
				throw std::runtime_error("TerrainBiomeNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				RegisterShaders(*services.shaderWatcher);
			}
		}

		void RegisterShaders(ShaderWatcher& watcher) {
			watcher.RegisterShader(&initialShader);
			watcher.RegisterShader(&caShader);
		}

		void Destroy(vk::Device device) {
			initialShader.Destroy(device);
			caShader.Destroy(device);
		}

		void SetFrameParams(const render::NodeFrameParams& p) {
			forceRegeneration = p.forceRegeneration;
			paused            = p.pauseState;
			if (!paused) {
				++frameCounter;
			}
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Compute);
			r.Modify<TerrainClimateStaticTexture>();
			r.Modify<WeatherTexture>();
			r.Modify<TerrainWeatherMapATexture>();
			r.Modify<TerrainWeatherMapBTexture>();
			r.Modify<ClimateBiomeTexture>();
			r.Modify<TerrainBiomeMapATexture>();
			r.Modify<TerrainBiomeMapBTexture>();
			r.Modify<WeatherEffectTexture>();
			r.Read<CpuLightsBuffer>();
			r.Modify<LightningStrikePool>();
		}

		template <typename PushT>
		void DispatchCompute2D(
			graph::NodeContext& ctx,
			ComputeShader&      shader,
			const PushT&        push,
			std::uint32_t       dispatchDimX,
			std::uint32_t       dispatchDimY
		) {
			render::ResolvedPipeline resolved = render::BindCompute(ctx, *pipelineLibrary, shader, push);
			if (!resolved.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			std::uint32_t     groupCountX = (dispatchDimX + 15) / 16;
			std::uint32_t     groupCountY = (dispatchDimY + 15) / 16;
			vkCmd.dispatch(groupCountX, groupCountY, 1);
		}

		template <typename PushT>
		void DispatchCompute(
			graph::NodeContext& ctx,
			ComputeShader&      shader,
			const PushT&        push,
			std::uint32_t       dispatchDim
		) {
			DispatchCompute2D(ctx, shader, push, dispatchDim, dispatchDim);
		}

		void Execute(graph::NodeContext& ctx) {
			if (paused) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));

			std::uint32_t staticMapIdx      = ctx.StorageIndex<TerrainClimateStaticTexture>();
			std::uint32_t mainWeatherIdx    = ctx.StorageIndex<WeatherTexture>();
			std::uint32_t weatherMapAIdx    = ctx.StorageIndex<TerrainWeatherMapATexture>();
			std::uint32_t weatherMapBIdx    = ctx.StorageIndex<TerrainWeatherMapBTexture>();
			std::uint32_t biomeMapAIdx      = ctx.StorageIndex<TerrainBiomeMapATexture>();
			std::uint32_t biomeMapBIdx      = ctx.StorageIndex<TerrainBiomeMapBTexture>();
			std::uint32_t climateBiomeIndex = ctx.StorageIndex<ClimateBiomeTexture>();
			std::uint32_t effectIdx         = ctx.StorageIndex<WeatherEffectTexture>();

			auto insertComputeBarrier = [&](vk::CommandBuffer cmd) {
				vk::MemoryBarrier2 barrier{};
				barrier.setSrcStageMask(vk::PipelineStageFlagBits2::eComputeShader)
					.setSrcAccessMask(vk::AccessFlagBits2::eShaderStorageWrite)
					.setDstStageMask(vk::PipelineStageFlagBits2::eComputeShader)
					.setDstAccessMask(
						vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite
					);

				vk::DependencyInfo depInfo{};
				depInfo.setMemoryBarriers(barrier);
				cmd.pipelineBarrier2(depInfo);
			};

			const std::uint32_t textureDim = constants::Weather::kCoverageTextureDim;

			if (!hasEverGenerated || forceRegeneration) {
				DispatchCompute(
					ctx,
					initialShader,
					ClimateInitialPushConstants{
						.outStaticStorageIdx = staticMapIdx,
						.outStorageIdx1      = weatherMapAIdx,
						.outStorageIdx2      = biomeMapAIdx,
						.textureDim          = textureDim
					},
					textureDim
				);
				insertComputeBarrier(vkCmd);

				cellOffset = 0;
				std::uint32_t cellsToProcess = std::min(cellsPerUpdate, textureDim - cellOffset);

				DispatchCompute2D(
					ctx,
					caShader,
					ClimateCAPushConstants{
						.staticMapStorageIdx  = staticMapIdx,
						.inMapStorageIdx1     = weatherMapAIdx,
						.inMapStorageIdx2     = biomeMapAIdx,
						.outMapStorageIdx1    = weatherMapBIdx,
						.outMapStorageIdx2    = biomeMapBIdx,
						.weatherOutStorageIdx = mainWeatherIdx,
						.climateBiomeIndex    = climateBiomeIndex,
						.effectStateIndex     = effectIdx,
						.textureDim           = textureDim,
						.cellOffset           = cellOffset,
						.cellsPerUpdate       = cellsToProcess,
						.cpuLightsIndex       = ctx.BufferIndex<CpuLightsBuffer>(),
					},
					textureDim,
					cellsToProcess
				);

				cellOffset += cellsToProcess;
				if (cellOffset >= textureDim) {
					cellOffset    = 0;
					pingPongState = true;
				} else {
					pingPongState = false;
				}
				hasEverGenerated = true;
			} else {
				std::uint32_t inStateIdx1  = pingPongState ? weatherMapBIdx : weatherMapAIdx;
				std::uint32_t inStateIdx2  = pingPongState ? biomeMapBIdx   : biomeMapAIdx;
				std::uint32_t outStateIdx1 = pingPongState ? weatherMapAIdx : weatherMapBIdx;
				std::uint32_t outStateIdx2 = pingPongState ? biomeMapAIdx   : biomeMapBIdx;

				std::uint32_t cellsToProcess = std::min(cellsPerUpdate, textureDim - cellOffset);

				DispatchCompute2D(
					ctx,
					caShader,
					ClimateCAPushConstants{
						.staticMapStorageIdx  = staticMapIdx,
						.inMapStorageIdx1     = inStateIdx1,
						.inMapStorageIdx2     = inStateIdx2,
						.outMapStorageIdx1    = outStateIdx1,
						.outMapStorageIdx2    = outStateIdx2,
						.weatherOutStorageIdx = mainWeatherIdx,
						.climateBiomeIndex    = climateBiomeIndex,
						.effectStateIndex     = effectIdx,
						.textureDim           = textureDim,
						.cellOffset           = cellOffset,
						.cellsPerUpdate       = cellsToProcess,
						.cpuLightsIndex       = ctx.BufferIndex<CpuLightsBuffer>(),
					},
					textureDim,
					cellsToProcess
				);

				cellOffset += cellsToProcess;
				if (cellOffset >= textureDim) {
					cellOffset    = 0;
					pingPongState = !pingPongState;
				}
			}
		}
	};

	BRASSICA_REGISTER_NODE(TerrainBiomeNode);

} // namespace brassica
