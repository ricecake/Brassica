#pragma once

#include <cstdint>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "graph/Execution.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "graph/PhysicalResource.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/lighting/resources.hpp"
#include "passes/RenderPhases.hpp"
#include "resources.hpp"
#include "resources/core.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct alignas(16) CloudRaymarchPushConstants {
		alignas(16) glm::vec4 sunRadianceAndSkyExp{3.0f, 2.94f, 2.76f, 1.0f};
		std::uint32_t gPositionIndex{0};
		std::uint32_t gAlbedoIndex{0};
		std::uint32_t transmittanceLUTIndex{0};
		std::uint32_t skyViewIndex{0};
		std::uint32_t weatherStorageIndex{0};
		std::uint32_t  climateBiomeIndex{0};
		std::uint32_t  effectStateIndex{0};
		std::uint32_t cloudShadowIndex{0};
		std::uint32_t volumeIndex{0};
		std::uint32_t azimuthGuideIndex{0}; // sampled bindless index for CloudAzimuthGuideTexture
		std::uint32_t colorStorageIdx{0};
		std::uint32_t transmittanceStorageIdx{0};
		std::uint32_t depthStorageIdx{0};
		std::uint32_t velocityStorageIdx{0};
		std::uint32_t outputWidth{0};
		std::uint32_t outputHeight{0};

		std::uint32_t ambientProbeIndex{0};
		std::uint32_t cpuLightsIdx{0};
		std::uint32_t gpuLightsIdx{0};
	};

	// Struct-level alignas(16) rounds sizeof up: 16 + 19*4 = 92 -> 96.
	static_assert(
		sizeof(CloudRaymarchPushConstants) == 96,
		"CloudRaymarchPushConstants must be exactly 96 bytes"
	);

	// Raymarches CloudDetailVolume into CloudColor/CloudTransmittance (the visible result) and
	// CloudDepth/CloudVelocity (reprojection data for the tile-based temporal-accumulation
	// plan's Stage B). Now a compute pass, not a graphics/fragment pass -- a prerequisite for
	// Stage D's indirect per-tile dispatch -- so it no longer touches HdrColor directly;
	// CloudCompositeNode does that blend instead, and has taken over this node's old position in
	// the HdrColor writer chain (After<CirrusNode>() etc.) since it's the one actually Modifying
	// that resource now.
	struct CloudRenderNode: render::NodeRegistrar<CloudRenderNode> {
		render::PipelineLibrary*     pipelineLibrary = nullptr;
		ComputeShader                raymarchShader; // shaders/cloud_raymarch.comp
		CloudRaymarchPushConstants   push{};
		std::uint32_t                width{0};
		std::uint32_t                height{0};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			if (!raymarchShader.CompileComputeFromFile(services.device, "shaders/cloud_raymarch.comp")) {
				spdlog::critical("CloudRenderNode shader compilation failed.");
				throw std::runtime_error("CloudRenderNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				services.shaderWatcher->RegisterShader(&raymarchShader);
			}
		}

		void Destroy(vk::Device device) { raymarchShader.Destroy(device); }

		void SetFrameParams(const render::NodeFrameParams& p) {
			push.sunRadianceAndSkyExp = glm::vec4(p.sunRadiance, p.skyExposure);
		}

		// No After<CirrusNode>() here anymore -- that ordering existed only because this node
		// used to Modify<HdrColor>() alongside Cirrus/Water/Particle/Lightning. CloudCompositeNode
		// inherits that position now; this node's only real dependencies are its own reads below.
		void Setup(graph::SetupBuilder& r, const graph::FrameContext& ctx) {
			width = ctx.width;
			height = ctx.height;

			r.Domain(graph::ExecutionDomain::Compute);
			r.Read<GBufferPosition>();
			r.Read<GBufferAlbedo>();
			r.Read<CloudDetailVolume>();
			r.Read<TransmittanceLUT>();
			r.Read<SkyViewLUT>();
			r.Read<CloudShadowMap>();
			r.Read<WeatherTexture>();
			r.Read<CpuLightsBuffer>();
			r.Read<GpuLightsBuffer>();
			// Reads shaders/lighting.glsl's LightningStrikePool directly now (ray-distance-based
			// glow localization, climate_ca.comp/cloud_raymarch.comp), not the reserved
			// GpuLightsBuffer light-slot range -- those are for terrain/fog lighting instead.
			r.Read<LightningStrikePool>();
			r.Read<CloudAzimuthGuideTexture>();
			r.Read<ClimateBiomeTexture>();
			r.Read<WeatherEffectTexture>();
			r.Read<AmbientProbeBuffer>();
			r.Create<CloudColor>();
			r.Create<CloudTransmittance>();
			r.Create<CloudDepth>();
			r.Create<CloudVelocity>();
		}

		void Execute(graph::NodeContext& ctx) {
			push.gPositionIndex = ctx.Index<GBufferPosition>();
			push.gAlbedoIndex = ctx.Index<GBufferAlbedo>();
			push.volumeIndex = ctx.Index<CloudDetailVolume>();
			push.transmittanceLUTIndex = ctx.Index<TransmittanceLUT>();
			push.skyViewIndex = ctx.Index<SkyViewLUT>();
			push.weatherStorageIndex = ctx.Index<WeatherTexture>();
			push.cloudShadowIndex = ctx.Index<CloudShadowMap>();
			push.azimuthGuideIndex = ctx.Index<CloudAzimuthGuideTexture>();
			push.colorStorageIdx = ctx.StorageIndex<CloudColor>();
			push.transmittanceStorageIdx = ctx.StorageIndex<CloudTransmittance>();
			push.depthStorageIdx = ctx.StorageIndex<CloudDepth>();
			push.velocityStorageIdx = ctx.StorageIndex<CloudVelocity>();
			push.climateBiomeIndex     = ctx.Index<ClimateBiomeTexture>();
			push.effectStateIndex    = ctx.Index<WeatherEffectTexture>();
			push.ambientProbeIndex   = ctx.BufferIndex<AmbientProbeBuffer>();
			push.cpuLightsIdx = ctx.BufferIndex<CpuLightsBuffer>();
			push.gpuLightsIdx = ctx.BufferIndex<GpuLightsBuffer>();

			push.outputWidth = width;
			push.outputHeight = height;

			render::ResolvedPipeline resolved = render::BindCompute(ctx, *pipelineLibrary, raymarchShader, push);
			if (!resolved.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			vkCmd.dispatch((width + 31) / 32, (height + 31) / 32, 1);
		}
	};

	BRASSICA_REGISTER_NODE(CloudRenderNode);

} // namespace brassica
