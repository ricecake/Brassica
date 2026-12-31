#pragma once

#include <cstdint>
#include <stdexcept>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"

#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/atmosphere/resources.hpp"
#include "passes/biome/resources.hpp"
#include "passes/clouds/resources.hpp"
#include "passes/lighting/resources.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct AmbientProbeReducePushConstants {
		std::uint32_t cloudProbeIndex{0};
		std::uint32_t skyViewIndex{0};
		std::uint32_t weatherIndex{0};
		std::uint32_t cpuLightsIndex{0};
		std::uint32_t ambientProbeIndex{0};
		std::uint32_t probeDim{CloudOverheadProbe::kWidth};
		std::uint32_t frameIndex{0};
		float         cloudBaseAlt{5000.0f};
		float         cloudTopAlt{20000.0f};
		float         cloudExtinction{1.8f};
		float         cloudMaxDist{40000.0f};
		float         cloudAlbedoScale{0.6f};
		float         cloudBaseReflectance{0.58f};
		float         groundBounceScale{1.0f};
		float         airglowStrength{0.0016f}; // mirrors sky.frag kAirglowStrength
		float         auroraStrength{0.032f};  // mirrors sky.frag kAuroraStrength
	};

	static_assert(sizeof(AmbientProbeReducePushConstants) == 64, "AmbientProbeReducePushConstants must be 64 bytes");

	// Single-workgroup (16x8 = 128 threads) reduction of CloudOverheadProbe + SkyViewLUT
	// + closed-form two-slab ground upwelling into the 96-byte AmbientProbeBuffer.
	struct AmbientProbeReduceNode: render::NodeRegistrar<AmbientProbeReduceNode> {
		render::PipelineLibrary* pipelineLibrary = nullptr;
		ComputeShader            reduceShader;
		std::uint32_t            frameIndex{0};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			if (!reduceShader.CompileComputeFromFile(services.device, "shaders/ambient_probe_reduce.comp")) {
				spdlog::critical("AmbientProbeReduceNode shader compilation failed: shaders/ambient_probe_reduce.comp");
				throw std::runtime_error("AmbientProbeReduceNode shader compilation failed");
			}
			if (services.shaderWatcher) {
				services.shaderWatcher->RegisterShader(&reduceShader);
			}
		}

		void Destroy(vk::Device device) { reduceShader.Destroy(device); }

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Compute);
			r.Read<CloudOverheadProbe>();
			r.Read<SkyViewLUT>();
			r.Read<WeatherTexture>();
			r.Read<CpuLightsBuffer>();
			r.Modify<AmbientProbeBuffer>();
		}

		void Execute(graph::NodeContext& ctx) {
			const std::uint32_t curFrame = ++frameIndex;
			AmbientProbeReducePushConstants push{
				.cloudProbeIndex = ctx.Index<CloudOverheadProbe>(),
				.skyViewIndex = ctx.Index<SkyViewLUT>(),
				.weatherIndex = ctx.Index<WeatherTexture>(),
				.cpuLightsIndex = ctx.BufferIndex<CpuLightsBuffer>(),
				.ambientProbeIndex = ctx.BufferIndex<AmbientProbeBuffer>(),
				.probeDim = CloudOverheadProbe::kWidth,
				.frameIndex = curFrame,
				.cloudBaseAlt = 5000.0f,
				.cloudTopAlt = 20000.0f,
				.cloudExtinction = 1.8f,
				.cloudMaxDist = 40000.0f,
				.cloudAlbedoScale = 0.6f,
				.cloudBaseReflectance = 0.58f,
				.groundBounceScale = 1.0f,
				.airglowStrength = 0.0016f, // mirrors sky.frag kAirglowStrength
				.auroraStrength = 0.032f,  // mirrors sky.frag kAuroraStrength
			};

			render::ResolvedPipeline res = render::BindCompute(ctx, *pipelineLibrary, reduceShader, push);
			if (!res.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			vkCmd.dispatch(1u, 1u, 1u);
		}
	};

	BRASSICA_REGISTER_NODE(AmbientProbeReduceNode);

} // namespace brassica
