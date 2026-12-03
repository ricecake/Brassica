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
		// Toroidal grid around camera: 8x4x8 cells of 8m -> 64m x 32m x 64m active volume
		static constexpr std::uint32_t kGridCellsX       = 8u;
		static constexpr std::uint32_t kGridCellsY       = 4u;
		static constexpr std::uint32_t kGridCellsZ       = 8u;
		static constexpr std::uint32_t kTotalCells       = kGridCellsX * kGridCellsY * kGridCellsZ; // 256 cells
		static constexpr std::uint32_t kParticlesPerCell = 32u; // 16,384 candidate dust motes
		static constexpr float         kCellSizeMeters   = 8.0f;

		render::PipelineLibrary*               pipelineLibrary = nullptr;
		TaskShader                             taskShader;
		MeshShader                             meshShader;
		FragmentShader                         fragShader;
		const brassica::DispatchLoaderDynamic* dls = nullptr;
		StatelessParticlePushConstants         push{};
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

		void SetFrameParams(const render::NodeFrameParams& p) {
			const float dt = (prevTime > 0.0f) ? std::clamp(p.time - prevTime, 1e-4f, 0.1f) : (1.0f / 60.0f);
			prevTime = p.time;

			push.particleParams.x = dt;
			push.simParams.z = p.waterLevel;
			push.simParams.w = p.terrainGridParams.w;

			push.emitterOrigin.w = kCellSizeMeters;
			push.emitterExtents = glm::vec4(
				static_cast<float>(kGridCellsX),
				static_cast<float>(kGridCellsY),
				static_cast<float>(kGridCellsZ),
				static_cast<float>(kParticlesPerCell)
			);
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Graphics).Active(enabled);
			r.Modify<GBufferDepth>().AnyOrder();
			r.Modify<HdrColor>();
			r.After<WaterNode>();
			r.Before<CirrusNode>();
			r.Before<CloudCompositeNode>();
		}

		void Execute(graph::NodeContext& ctx) {
			push.viewportSize = glm::vec2(
				static_cast<float>(ctx.width),
				static_cast<float>(ctx.height)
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