#pragma once

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>
#include <manifold/manifold.h>

namespace brassica {

	manifold::Manifold BuildLeafCluster(
		float leafSize, int leafCount, std::uint32_t seed, float widthRatio = 0.45f, float attachRadius = 0.0f
	);

	manifold::Manifold BuildLeafBallCluster(
		float leafSize, int leafCount, std::uint32_t seed, float widthRatio = 0.45f, float attachRadius = 0.0f
	);

	// Builds a contiguous, watertight union of overlapping oblate spheres around terminal
	// branch tips, bridging wide gaps and culling redundant overlapping spheres.
	manifold::Manifold BuildGlobalCanopyHull(
		const std::vector<glm::vec3>& terminalPoints, float leafSize, std::uint32_t seed
	);

} // namespace brassica