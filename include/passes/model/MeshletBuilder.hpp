#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "passes/model/GltfTypes.hpp"

namespace brassica {

struct LodLevelSpec {
		float indexRatio{1.0f};   // target fraction of LOD 0 indices
		float targetError{0.02f}; // normalized quadric error ceiling
		float normalWeight{0.8f}; // higher preserves round trunk/branch shading
		float skinWeight{1.0f};   // higher preserves joint weight transitions
	};

	// Welds identical GltfVertex entries (matching position, normal, uv, joints, weights) so
	// meshopt_simplify sees connected manifold topology rather than duplicate CSG run vertices.
	void WeldVertices(
		std::span<const GltfVertex>    vertices,
		std::span<const std::uint32_t> indices,
		std::vector<GltfVertex>&       outWeldedVertices,
		std::vector<std::uint32_t>&    outWeldedIndices
	);

	// Produces a simplified index buffer referencing `weldedVertices` using normal- and
	// skin-weight-aware quadric error metrics. Returns an empty vector if the mesh cannot be
	// meaningfully reduced within `spec.targetError`.
	std::vector<std::uint32_t> SimplifyMeshLod(
		std::span<const GltfVertex>    weldedVertices,
		std::span<const std::uint32_t> baseIndices,
		const LodLevelSpec&            spec
	);

	// Builds meshlets referencing vertices already appended at `vertexBase` in `outVertices`.
	void BuildMeshletsSharedVertices(
		std::span<const GltfVertex>    primVertices,
		std::uint32_t                  vertexBase,
		std::span<const std::uint32_t> primIndices,
		std::uint32_t                  materialIndex,
		std::vector<std::uint32_t>&    outMeshletVertices,
		std::vector<std::uint8_t>&     triangleBytes,
		std::vector<GltfMeshlet>&      outMeshlets
	);

	void BuildMeshlets(
		std::span<const GltfVertex>    primVertices,
		std::span<const std::uint32_t> primIndices,
		std::uint32_t                  materialIndex,
		std::vector<GltfVertex>&       outVertices,
		std::vector<std::uint32_t>&    outMeshletVertices,
		std::vector<std::uint8_t>&     triangleBytes,
		std::vector<GltfMeshlet>&      outMeshlets
	);

} // namespace brassica