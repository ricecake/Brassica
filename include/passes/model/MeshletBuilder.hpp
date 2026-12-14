#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "passes/model/GltfTypes.hpp"

namespace brassica {

	struct LodLevelSpec {
		float indexRatio{1.0f};
		float targetError{0.02f};
		float normalWeight{0.8f};
		float skinWeight{1.0f};
		bool  sloppy{false};
		bool  smoothNormals{false};
	};

	struct SimplifiedLodMesh {
		std::vector<GltfVertex>    vertices;
		std::vector<std::uint32_t> indices;
	};

	void WeldVertices(
		std::span<const GltfVertex>    vertices,
		std::span<const std::uint32_t> indices,
		std::vector<GltfVertex>&       outWeldedVertices,
		std::vector<std::uint32_t>&    outWeldedIndices
	);

	// Optimizes vertex cache locality, front-to-back overdraw, and vertex fetch order in place.
	void OptimizeMeshGeometry(
		std::vector<GltfVertex>&    vertices,
		std::vector<std::uint32_t>& indices
	);

	// Simplifies on watertight (position + skin) topology and recomputes crease-aware normals
	// for the resulting triangles. Returns an empty mesh if reduction stalls.
	SimplifiedLodMesh SimplifyMeshLod(
		std::span<const GltfVertex>    weldedVertices,
		std::span<const std::uint32_t> baseIndices,
		const LodLevelSpec&            spec
	);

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
