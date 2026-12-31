#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/biome/resources.hpp"
#include "passes/clouds/resources.hpp"
#include "passes/lighting/resources.hpp"
#include "resources/core.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct CloudProbePushConstants {
		std::uint32_t probeReadIndex{0};
		std::uint32_t probeWriteIndex{0};
		std::uint32_t weatherIndex{0};
		std::uint32_t ambientProbeIndex{0};
		std::uint32_t probeDim{CloudOverheadProbe::kWidth};
		std::uint32_t frameIndex{0};
		std::uint32_t sliceCount{4u};
		std::uint32_t forceReset{0u};
		float         cloudBaseAlt{5000.0f};
		float         cloudTopAlt{20000.0f};
		float         cloudExtinction{1.8f};
		float         cloudMaxDist{40000.0f};
		float         blendAlpha{0.25f};
		float         albedoScale{0.6f};
		float         cloudBaseReflectance{0.58f};
		std::uint32_t cpuLightsIndex{0u}; // repurposed from pad0 (zero struct size change)
	};

	static_assert(sizeof(CloudProbePushConstants) == 64, "CloudProbePushConstants must be 64 bytes");

	// Updates the persistent 64x64 RGBA16F full-sphere octahedral CloudOverheadProbe
	// (rgb = L_cloud, a = T_cloud), time-sliced across 4 frames.
	struct CloudProbeNode: render::NodeRegistrar<CloudProbeNode> {
		render::PipelineLibrary* pipelineLibrary = nullptr;
		ComputeShader            updateShader;

		std::uint32_t frameIndex{0};
		bool          initialized{false};
		glm::vec3     lastCameraPos{0.0f};
		glm::vec3     lastSunDir{0.0f, 1.0f, 0.0f};
		glm::vec3     cameraPos{0.0f};
		glm::vec3     sunDir{0.0f, 1.0f, 0.0f};
		std::uint32_t lastDominantIndex{0}; // 0 = sun, 1 = moon; mirrors the shader's pick
		bool          dominantFlipped{false};

		void SetFrameParams(const render::NodeFrameParams& p) {
			cameraPos = p.cameraPosition;
			sunDir = p.sunDir;

			// Mirror the shader's dominant-light pick (lighting.glsl getDominantDirectionalLight)
			// so a sun<->moon handoff triggers a full probe reset (blended probe would otherwise
			// smear the old dominant light across the blend window).
			constexpr glm::vec3 kLumWeights{0.2126f, 0.7152f, 0.0722f};
			float sunLum  = glm::dot(glm::max(p.sunRadiance, glm::vec3(0.0f)), kLumWeights);
			float moonLum = glm::dot(glm::max(p.moonRadiance, glm::vec3(0.0f)), kLumWeights);
			std::uint32_t dominant = (moonLum > sunLum) ? 1u : 0u;
			dominantFlipped = (dominant != lastDominantIndex);
			lastDominantIndex = dominant;
		}

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			if (!updateShader.CompileComputeFromFile(services.device, "shaders/cloud_probe_update.comp")) {
				spdlog::critical("CloudProbeNode shader compilation failed: shaders/cloud_probe_update.comp");
				throw std::runtime_error("CloudProbeNode shader compilation failed");
			}
			if (services.shaderWatcher) {
				services.shaderWatcher->RegisterShader(&updateShader);
			}
		}

		void Destroy(vk::Device device) { updateShader.Destroy(device); }

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Compute);
			r.Read<WeatherTexture>();
			r.Read<AmbientProbeBuffer>();
			r.Read<CpuLightsBuffer>();
			r.Modify<CloudOverheadProbe>();
		}

		void Execute(graph::NodeContext& ctx) {
			const std::uint32_t probeStorageIdx = ctx.StorageIndex<CloudOverheadProbe>();
			const std::uint32_t weatherIdx = ctx.Index<WeatherTexture>();
			// Use 0 on first frame or when not yet initialized; AmbientProbeReduceNode writes
			// AmbientProbeBuffer after this pass so we read the prior frame's buffer index cleanly
			// when available (without declaring a write-before-read cycle).
			const std::uint32_t ambientIdx = initialized ? ctx.BufferIndex<AmbientProbeBuffer>() : 0u;

			const float altJump = std::abs(cameraPos.y - lastCameraPos.y);
			const float sunDot = glm::dot(glm::normalize(sunDir), glm::normalize(lastSunDir));
			const bool  forceReset = !initialized || (altJump > 2000.0f) || (sunDot < 0.995f) || dominantFlipped;

			const std::uint32_t curFrame = ++frameIndex;
			CloudProbePushConstants push{
				.probeReadIndex = forceReset ? 0u : probeStorageIdx,
				.probeWriteIndex = probeStorageIdx,
				.weatherIndex = weatherIdx,
				.ambientProbeIndex = ambientIdx,
				.probeDim = CloudOverheadProbe::kWidth,
				.frameIndex = curFrame,
				.sliceCount = 4u,
				.forceReset = forceReset ? 1u : 0u,
				.cloudBaseAlt = 5000.0f,
				.cloudTopAlt = 20000.0f,
				.cloudExtinction = 1.8f,
				.cloudMaxDist = 40000.0f,
				.blendAlpha = 0.25f,
				.albedoScale = 0.6f,
				.cloudBaseReflectance = 0.58f,
				.cpuLightsIndex = ctx.BufferIndex<CpuLightsBuffer>(),
			};

			render::ResolvedPipeline res = render::BindCompute(ctx, *pipelineLibrary, updateShader, push);
			if (!res.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			const std::uint32_t groups = (CloudOverheadProbe::kWidth + 7u) / 8u;
			vkCmd.dispatch(groups, groups, 1u);

			lastCameraPos = cameraPos;
			lastSunDir = sunDir;
			initialized = true;
		}
	};

	BRASSICA_REGISTER_NODE(CloudProbeNode);

} // namespace brassica
