#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include "render/PipelineLibrary.hpp"

namespace brassica {

	enum StatelessEmitterFlags : std::uint32_t {
		kEmitterFlagNone              = 0u,
		kEmitterFlagOcclusionCulling  = 1u << 0u,
		kEmitterFlagSubpixelClamp     = 1u << 1u,
		kEmitterFlagStochasticThin    = 1u << 2u,
		kEmitterFlagTerrainHeightFade = 1u << 3u,
	};

	// Exact 128-byte std430 layout shared across AmbientDustNode, GlitterNode, and future
	// stateless emitters. Global camera/time data comes from FrameUBO in shaders/bindless.glsl.
	struct StatelessParticlePushConstants {
		glm::vec4     emitterOrigin{0.0f, 0.0f, 0.0f, 8.0f};         // xyz = burst origin (glitter), w = cellSize (dust)
		glm::vec4     emitterExtents{8.0f, 4.0f, 8.0f, 64.0f};       // xyz = grid dims or box extents, w = particlesPerChunk
		glm::vec4     gravityAndDrag{0.0f, -0.08f, 0.0f, 1.5f};      // xyz = accel (m/s^2), w = linear drag k (1/s)
		glm::vec4     colorAndIntensity{1.0f, 0.97f, 0.90f, 2.5f};   // rgb = base tint, a = radiance scale
		glm::vec4     sunDirAndAmbient{0.45f, 0.78f, 0.43f, 0.45f};  // xyz = normalized sun dir, w = ambient sky weight
		glm::vec4     particleParams{1.0f / 60.0f, 0.016f, 0.75f, 0.08f}; // x = shutterDt, y = baseScale, z = minPxRadius, w = minSurvivalProb
		glm::vec4     simParams{1.0f, 0.35f, 0.0f, 1024.0f};         // x = windMult, y = turbFreq, z = waterLevel, w = terrainTexelScale
		glm::vec2     viewportSize{1920.0f, 1080.0f};
		std::uint32_t emitterFlags{
			kEmitterFlagSubpixelClamp | kEmitterFlagStochasticThin | kEmitterFlagTerrainHeightFade
		};
		std::uint32_t seed{0x1337C0DEu};
	};

	static_assert(sizeof(StatelessParticlePushConstants) == 128, "Push constants must fit within 128 bytes");

	inline constexpr render::GraphicsPipelineState kStatelessParticlePipelineState{
		.cullMode = vk::CullModeFlagBits::eNone,
		.depthTest = true,
		.depthWrite = false,
		.depthCompareOp = vk::CompareOp::eLess,
		.blendMode = render::BlendMode::AlphaBlend,
		.stencilMode = render::StencilMode::Disabled,
		.enableShadingRate = false,
	};

} // namespace brassica