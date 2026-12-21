#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "constants.h"

namespace brassica {

	struct SurfelEffortParams {
		std::uint32_t maxActiveSurfels{65536u};
		std::uint32_t raysPerSurfel{8u};
		std::uint32_t integrateStride{2u};
		std::uint32_t maxResolveGather{32u};
		std::uint32_t maxBounceGather{16u};
		float         targetScreenRadiusPx{48.0f};
		float         coverageThreshold{0.40f};
		float         maxTraceDistScale{12.0f};
	};

	// Maps the runtime [0..1] Surfel GI effort slider to concrete collection and evaluation budgets.
	// At effort == 0 the caller disables/skips the passes entirely; for (0, 1] every stage scales
	// smoothly so the slider visibly trades GPU cost against density, ray count, update rate,
	// and per-pixel gather quality without reallocating GPU buffers or corrupting the free list.
	inline SurfelEffortParams ComputeSurfelEffortParams(float effort) {
		const float e = std::clamp(effort, 0.0f, 1.0f);
		const float e2 = e * e;

		constexpr std::uint32_t kMaxSurfels = constants::Class::Lighting::SurfelMaxCount;
		SurfelEffortParams      p{};

		// Active surfel target: ~8k at low effort up to full 128k at effort = 1.0
		const float targetFrac = 0.0625f + (1.0f - 0.0625f) * e2;
		std::uint32_t targetCount = static_cast<std::uint32_t>(std::lround(targetFrac * static_cast<float>(kMaxSurfels)));
		targetCount = (targetCount + 63u) & ~63u;
		p.maxActiveSurfels = std::clamp(targetCount, 4096u, kMaxSurfels);

		// Rays per integrated surfel: 2..16
		p.raysPerSurfel = std::clamp(
			static_cast<std::uint32_t>(std::lround(2.0f + 14.0f * e)),
			2u,
			constants::Class::Lighting::SurfelRaysPerSurfel
		);

		// Time-slicing stride for integration pass:
		// low effort integrates 1/8 of surfels/frame, mid integrates 1/2, high integrates 1/1
		if (e >= 0.85f) {
			p.integrateStride = 1u;
		} else if (e >= 0.55f) {
			p.integrateStride = 2u;
		} else if (e >= 0.25f) {
			p.integrateStride = 4u;
		} else {
			p.integrateStride = 8u;
		}

		// Per-pixel resolve & bounce gather caps (kept high enough to avoid cell truncation flicker)
		p.maxResolveGather = std::clamp(static_cast<std::uint32_t>(std::lround(16.0f + 112.0f * e)), 16u, 128u);
		p.maxBounceGather = std::clamp(static_cast<std::uint32_t>(std::lround(8.0f + 24.0f * e)), 8u, 32u);

		// Spawn density control: larger screen radius = fewer, coarser surfels at low effort
		p.targetScreenRadiusPx = 96.0f + (36.0f - 96.0f) * e;
		p.coverageThreshold = 0.35f + (0.60f - 0.35f) * e;
		p.maxTraceDistScale = 6.0f + (12.0f - 6.0f) * e;
		return p;
	}

} // namespace brassica
