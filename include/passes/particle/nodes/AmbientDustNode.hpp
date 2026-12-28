#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/particle/StatelessParticleCommon.hpp"
#include "resources.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"
#include "VulkanCompat.hpp"

namespace brassica {

	struct AmbientDustNode: render::NodeRegistrar<AmbientDustNode> {
		// Frustum-biased 2D toroidal terrain grid: 12x12 cells of 6m -> 72m x 72m active footprint
		static constexpr std::uint32_t kGridCellsX           = 12u;
		static constexpr std::uint32_t kGridCellsZ           = 12u;
		static constexpr std::uint32_t kTotalCells           = kGridCellsX * kGridCellsZ; // 144 cells (5 task workgroups)
		static constexpr std::uint32_t kParticlesPerCell     = 64u;
		static constexpr float         kCellSizeMeters       = 6.0f;
		static constexpr float         kMaxHeightAboveGround = 8.0f;

		render::PipelineLibrary*               pipelineLibrary = nullptr;
		TaskShader                             taskShader;
		MeshShader                             meshShader;
		FragmentShader                         fragShader;
		const brassica::DispatchLoaderDynamic* dls = nullptr;
		StatelessParticlePushConstants         push{};
		std::uint32_t                          emitterFlags{
			kEmitterFlagSubpixelClamp | kEmitterFlagStochasticThin | kEmitterFlagTerrainHeightFade
		};
		std::uint32_t                          terrainTextureDim{1024u};
		std::uint32_t                          terrainNumLevels{8u};
		std::uint32_t                          froxelScat0Index{0xFFFFu};
		std::uint32_t                          froxelExt0Index{0xFFFFu};
		float                                  prevTime{0.0f};
		bool                                   enabled{true};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			dls = services.dispatchLoader;
			if (!taskShader.CompileTaskFromFile(services.device, "shaders/ambient_dust.task") ||
			    !meshShader.CompileMeshFromFile(services.device, "shaders/ambient_dust.mesh") ||
			    !fragShader.CompileFragmentFromFile(services.device, "shaders/ambient_dust.frag")) {
				spdlog::critical("AmbientDustNode shader compilation failed.");
				throw std::runtime_error("AmbientDustNode shader compilation failed.");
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

		void SetFroxelCascade0Indices(std::uint32_t scat0Idx, std::uint32_t ext0Idx) noexcept {
			froxelScat0Index = scat0Idx;
			froxelExt0Index = ext0Idx;
		}

		void SetFrameParams(const render::NodeFrameParams& p) {
			const float dt = (prevTime > 0.0f) ? std::clamp(p.time - prevTime, 1e-4f, 0.1f) : (1.0f / 60.0f);
			prevTime = p.time;

			push.particleParams.x = dt;
			push.simParams.z = p.waterLevel;
			terrainNumLevels = p.terrainGridParams.x;
			terrainTextureDim = p.terrainGridParams.w;

			push.emitterOrigin.w = kCellSizeMeters;
			push.emitterExtents = glm::vec4(
				static_cast<float>(kGridCellsX),
				static_cast<float>(kGridCellsZ),
				kMaxHeightAboveGround,
				static_cast<float>(kParticlesPerCell)
			);
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Graphics).Active(enabled);
			r.Modify<GBufferDepth>().AnyOrder();
			r.Modify<HdrColor>();
			r.Read<TerrainPageTableSlotBuffer>();
			r.Read<TerrainChunkPositionBuffer>();
			r.Read<TerrainChunkMetaBuffer>();
			r.Read<WeatherTexture>();
			r.Read<VolumetricCascade0Scattering>();
			r.Read<VolumetricCascade0Extinction>();
			r.After<WaterNode>();
			r.Before<CirrusNode>();
			r.Before<CloudCompositeNode>();
		}

		void Execute(graph::NodeContext& ctx) {
			froxelScat0Index = ctx.Index<VolumetricCascade0Scattering>();
			froxelExt0Index  = ctx.Index<VolumetricCascade0Extinction>();

			push.indicesAndViewport = glm::uvec4(
				PackIndices16(0u, ctx.Index<WeatherTexture>()),
				PackIndices16(froxelScat0Index, froxelExt0Index),
				PackTerrainDimsAndFlags(terrainTextureDim, terrainNumLevels, emitterFlags),
				PackViewportSize(ctx.width, ctx.height)
			);

			std::array<GraphicsShader*, 3> stages{&taskShader, &meshShader, &fragShader};
			std::array<vk::Format, 1>      colorFormats{vk::Format::eR16G16B16A16Sfloat};

			render::ResolvedPipeline resolved = render::BindGraphics(
				ctx,
				*pipelineLibrary,
				stages,
				kStatelessParticlePipelineState,
				colorFormats,
				push,
				vk::ShaderStageFlagBits::eTaskEXT | vk::ShaderStageFlagBits::eMeshEXT,
				vk::Format::eD32SfloatS8Uint
			);
			if (!resolved.pipeline) {
				return;
			}

			const std::uint32_t taskGroups = (kTotalCells + 31u) / 32u;

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			if (dls && dls->vkCmdDrawMeshTasksEXT && taskGroups > 0u) {
				vkCmd.drawMeshTasksEXT(taskGroups, 1u, 1u, *dls);
			}
		}
	};

	BRASSICA_REGISTER_NODE(AmbientDustNode);

} // namespace brassica