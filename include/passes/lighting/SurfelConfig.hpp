#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "constants.h"

namespace brassica {

	struct SurfelEffortParams {
		std::uint32_t maxActiveSurfels{65536u};
		std::uint32_t raysPerSurfel{8u};   // base rays for normal visible surfels
		std::uint32_t rayBudget{49152u};   // total rays/frame across the whole scene
		std::uint32_t maxRayTasks{8192u};  // hard indirect workgroup cap
		std::uint32_t maxResolveGather{160u};
		std::uint32_t maxBounceGather{16u};
		float         targetScreenRadiusPx{48.0f};
		float         coverageThreshold{0.40f};
		float         maxTraceDistScale{12.0f};
	};

	struct SurfelCadenceSettings {
		std::uint32_t evictFadeFrames{constants::Class::Lighting::SurfelEvictFadeFrames};
		std::uint32_t dormantFrames{constants::Class::Lighting::SurfelDormantFrames};
		float         rayBudgetScale{constants::Class::Lighting::DefaultSurfelRayBudgetScale};
		float         maintenanceFloor{constants::Class::Lighting::DefaultSurfelMaintenanceFloor};
		float         guidingDecay{constants::Class::Lighting::DefaultSurfelGuidingDecay};
		float         fireflyClampScale{constants::Class::Lighting::DefaultSurfelFireflyClampScale};
		float         dirtyReactivity{constants::Class::Lighting::DefaultSurfelDirtyReactivity};
	};

	struct SurfelRestirSettings {
		bool          enabled{constants::Class::Lighting::DefaultSurfelRestirEnabled};
		bool          enableLocalRIS{constants::Class::Lighting::DefaultSurfelRestirLocalRISEnabled};
		std::uint32_t maxTemporalM{constants::Class::Lighting::SurfelRestirMaxTemporalM};
		std::uint32_t maxAgeFrames{constants::Class::Lighting::SurfelRestirMaxAgeFrames};
		float         spatialMaxCamDist{constants::Class::Lighting::SurfelRestirSpatialMaxCamDist};
		float         maxJacobian{constants::Class::Lighting::SurfelRestirMaxJacobian};
		float         blendWeight{constants::Class::Lighting::DefaultSurfelRestirBlendWeight};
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

		// Base rays per normal surfel: 4..10 (hot dirty bins double up to 16; calm bins halve down to 2)
		p.raysPerSurfel = std::clamp(
			static_cast<std::uint32_t>(std::lround(4.0f + 6.0f * e)),
			4u,
			10u
		);

		// Global per-frame ray budget: ~16k at low effort, ~55k at 0.5, ~196k at 1.0
		const float budget = 16384.0f + (196608.0f - 16384.0f) * e2;
		p.rayBudget = std::clamp(static_cast<std::uint32_t>(std::lround(budget)), 8192u, 262144u);
		p.maxRayTasks = std::clamp(
			static_cast<std::uint32_t>(std::lround(4096.0f + (16384.0f - 4096.0f) * e)),
			4096u,
			constants::Class::Lighting::SurfelMaxRayTasks
		);

		// Per-pixel resolve & bounce gather caps (kept high enough to avoid cell truncation flicker)
		p.maxResolveGather = std::clamp(static_cast<std::uint32_t>(std::lround(64.0f + 192.0f * e)), 64u, 256u);
		p.maxBounceGather = std::clamp(static_cast<std::uint32_t>(std::lround(8.0f + 24.0f * e)), 8u, 32u);

		// Spawn density control: larger screen radius = fewer, coarser surfels at low effort
		p.targetScreenRadiusPx = 96.0f + (36.0f - 96.0f) * e;
		p.coverageThreshold = 0.35f + (0.60f - 0.35f) * e;
		p.maxTraceDistScale = 6.0f + (12.0f - 6.0f) * e;
		return p;
	}

} // namespace brassica
