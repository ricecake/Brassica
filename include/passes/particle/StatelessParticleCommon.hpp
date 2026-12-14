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

	// Exact 128-byte std430 push-constant block shared across AmbientDustNode, GlitterNode,
	// and future stateless emitters. Global camera/time data comes from FrameUBO (bindless.glsl).
	struct StatelessParticlePushConstants {
		glm::vec4     emitterOrigin{0.0f, 0.0f, 0.0f, 6.0f};         // xyz = burst origin (glitter), w = cellSize (dust)
		glm::vec4     emitterExtents{12.0f, 12.0f, 8.0f, 64.0f};     // xy = grid cell dims, z = maxHeightAboveGround, w = particlesPerChunk
		glm::vec4     gravityAndDrag{0.0f, -0.03f, 0.0f, 1.5f};      // xyz = settling/gravity accel (m/s^2), w = linear drag k (1/s)
		glm::vec4     colorAndIntensity{1.0f, 1.0f, 1.0f, 3.0f};     // rgb = tint multiplier, a = scattering albedo boost
		glm::vec4     sunDirAndAmbient{0.45f, 0.78f, 0.43f, 0.45f};  // xyz = fallback sun dir, w = fallback ambient (used if froxel unbound)
		glm::vec4     particleParams{1.0f / 60.0f, 0.015f, 0.75f, 0.02f}; // x = shutterDt, y = baseScale, z = minPxRadius, w = minSurvivalProb
		glm::vec4     simParams{3.5f, 0.55f, 0.0f, 2.6f};            // x = windSpeedScale, y = turbFreq, z = waterLevel, w = heightExponent
		glm::uvec4    indicesAndViewport{0u, 0xFFFFFFFFu, 0u, 0u};   // x = clipmap|weatherBiome, y = froxelScat0|froxelExt0, z = terrain/flags, w = viewport
	};

	static_assert(sizeof(StatelessParticlePushConstants) == 128, "Push constants must fit within 128 bytes");

	[[nodiscard]] inline std::uint32_t PackIndices16(std::uint32_t lo, std::uint32_t hi) noexcept {
		return (lo & 0xFFFFu) | ((hi & 0xFFFFu) << 16u);
	}

	[[nodiscard]] inline std::uint32_t PackTerrainDimsAndFlags(
		std::uint32_t terrainTextureDim,
		std::uint32_t terrainNumLevels,
		std::uint32_t emitterFlags
	) noexcept {
		return (terrainTextureDim & 0xFFFFu) |
		       ((terrainNumLevels & 0xFFu) << 16u) |
		       ((emitterFlags & 0xFFu) << 24u);
	}

	[[nodiscard]] inline std::uint32_t PackViewportSize(std::uint32_t width, std::uint32_t height) noexcept {
		return (width & 0xFFFFu) | ((height & 0xFFFFu) << 16u);
	}

	inline constexpr render::GraphicsPipelineState kStatelessParticlePipelineState{
		.cullMode = vk::CullModeFlagBits::eNone,
		.depthTest = true,
		.depthWrite = false,
		.depthCompareOp = vk::CompareOp::eGreater,
		.blendMode = render::BlendMode::AlphaBlend,
		.stencilMode = render::StencilMode::Disabled,
		.enableShadingRate = false,
	};

} // namespace brassica