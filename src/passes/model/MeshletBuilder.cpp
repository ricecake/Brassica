#include "passes/model/MeshletBuilder.hpp"

#include <algorithm>
#include <array>

#include "meshoptimizer.h"

namespace brassica {

	namespace {
		constexpr std::size_t kMaxMeshletVerts = 128;
		constexpr std::size_t kMaxMeshletTris = 128;

		struct SimplifyAttributes {
			glm::vec3 normal;
			glm::vec4 weights;
		};
	} // namespace

	void WeldVertices(
		std::span<const GltfVertex>    vertices,
		std::span<const std::uint32_t> indices,
		std::vector<GltfVertex>&       outWeldedVertices,
		std::vector<std::uint32_t>&    outWeldedIndices
	) {
		if (vertices.empty() || indices.empty()) {
			outWeldedVertices.clear();
			outWeldedIndices.clear();
			return;
		}

		std::vector<unsigned int> remap(vertices.size());
		std::size_t               uniqueCount = meshopt_generateVertexRemap(
			remap.data(),
			indices.data(),
			indices.size(),
			vertices.data(),
			vertices.size(),
			sizeof(GltfVertex)
		);

		outWeldedIndices.resize(indices.size());
		meshopt_remapIndexBuffer(outWeldedIndices.data(), indices.data(), indices.size(), remap.data());

		outWeldedVertices.resize(uniqueCount);
		meshopt_remapVertexBuffer(
			outWeldedVertices.data(), vertices.data(), vertices.size(), sizeof(GltfVertex), remap.data()
		);
	}

	std::vector<std::uint32_t> SimplifyMeshLod(
		std::span<const GltfVertex>    weldedVertices,
		std::span<const std::uint32_t> baseIndices,
		const LodLevelSpec&            spec
	) {
		if (weldedVertices.empty() || baseIndices.size() < 12) {
			return {};
		}

		std::size_t targetIndexCount =
			static_cast<std::size_t>(static_cast<float>(baseIndices.size()) * spec.indexRatio);
		targetIndexCount = (targetIndexCount / 3u) * 3u;
		if (targetIndexCount < 12 || targetIndexCount >= baseIndices.size()) {
			return {};
		}

		std::vector<SimplifyAttributes> attrs(weldedVertices.size());
		for (std::size_t i = 0; i < weldedVertices.size(); ++i) {
			attrs[i].normal = weldedVertices[i].normal;
			attrs[i].weights = weldedVertices[i].weights;
		}

		const std::array<float, 7> attrWeights{
			spec.normalWeight, spec.normalWeight, spec.normalWeight,
			spec.skinWeight,   spec.skinWeight,   spec.skinWeight,   spec.skinWeight
		};

		std::vector<std::uint32_t> simplified(baseIndices.size());
		float                      resultError = 0.0f;
		std::size_t                newIndexCount = meshopt_simplifyWithAttributes(
			simplified.data(),
			baseIndices.data(),
			baseIndices.size(),
			&weldedVertices[0].position.x,
			weldedVertices.size(),
			sizeof(GltfVertex),
			&attrs[0].normal.x,
			sizeof(SimplifyAttributes),
			attrWeights.data(),
			attrWeights.size(),
			nullptr,
			targetIndexCount,
			spec.targetError,
			0u,
			&resultError
		);

		// Require at least 10% triangle reduction to count as a distinct LOD step
		if (newIndexCount == 0 || newIndexCount > (baseIndices.size() * 90u) / 100u) {
			return {};
		}

		simplified.resize(newIndexCount);
		meshopt_optimizeVertexCache(simplified.data(), simplified.data(), simplified.size(), weldedVertices.size());
		return simplified;
	}

	void BuildMeshletsSharedVertices(
		std::span<const GltfVertex>    primVertices,
		std::uint32_t                  vertexBase,
		std::span<const std::uint32_t> primIndices,
		std::uint32_t                  materialIndex,
		std::vector<std::uint32_t>&    outMeshletVertices,
		std::vector<std::uint8_t>&     triangleBytes,
		std::vector<GltfMeshlet>&      outMeshlets
	) {
		if (primVertices.empty() || primIndices.empty()) {
			return;
		}

		std::size_t                  maxMeshlets = meshopt_buildMeshletsBound(primIndices.size(), kMaxMeshletVerts, kMaxMeshletTris);
		std::vector<meshopt_Meshlet> rawMeshlets(maxMeshlets);
		std::vector<unsigned int>    rawMeshletVertices(maxMeshlets * kMaxMeshletVerts);
		std::vector<unsigned char>   rawMeshletTriangles(maxMeshlets * kMaxMeshletTris * 3);

		std::size_t meshletCount = meshopt_buildMeshlets(
			rawMeshlets.data(),
			rawMeshletVertices.data(),
			rawMeshletTriangles.data(),
			primIndices.data(),
			primIndices.size(),
			&primVertices[0].position.x,
			primVertices.size(),
			sizeof(GltfVertex),
			kMaxMeshletVerts,
			kMaxMeshletTris,
			0.0f
		);
		rawMeshlets.resize(meshletCount);
		if (meshletCount > 0) {
			const meshopt_Meshlet& last = rawMeshlets.back();
			rawMeshletVertices.resize(last.vertex_offset + last.vertex_count);
			rawMeshletTriangles.resize(last.triangle_offset + last.triangle_count * 3);
		} else {
			rawMeshletVertices.clear();
			rawMeshletTriangles.clear();
		}

		for (const meshopt_Meshlet& m : rawMeshlets) {
			meshopt_optimizeMeshlet(
				&rawMeshletVertices[m.vertex_offset], &rawMeshletTriangles[m.triangle_offset], m.triangle_count, m.vertex_count
			);
		}

		const auto meshletVertexBase = static_cast<std::uint32_t>(outMeshletVertices.size());
		const auto triangleByteBase = static_cast<std::uint32_t>(triangleBytes.size());

		outMeshletVertices.reserve(outMeshletVertices.size() + rawMeshletVertices.size());
		for (unsigned int localVertexIndex : rawMeshletVertices) {
			outMeshletVertices.push_back(vertexBase + localVertexIndex);
		}

		triangleBytes.insert(triangleBytes.end(), rawMeshletTriangles.begin(), rawMeshletTriangles.end());

		outMeshlets.reserve(outMeshlets.size() + rawMeshlets.size());
		for (const meshopt_Meshlet& m : rawMeshlets) {
			meshopt_Bounds bounds = meshopt_computeMeshletBounds(
				&rawMeshletVertices[m.vertex_offset],
				&rawMeshletTriangles[m.triangle_offset],
				m.triangle_count,
				&primVertices[0].position.x,
				primVertices.size(),
				sizeof(GltfVertex)
			);

			GltfMeshlet gpuMeshlet{};
			gpuMeshlet.vertexOffset = meshletVertexBase + m.vertex_offset;
			gpuMeshlet.triangleOffset = (triangleByteBase + m.triangle_offset) / 3u;
			gpuMeshlet.vertexCount = m.vertex_count;
			gpuMeshlet.triangleCount = m.triangle_count;
			gpuMeshlet.boundsCenter = glm::vec3(bounds.center[0], bounds.center[1], bounds.center[2]);
			gpuMeshlet.boundsRadius = bounds.radius;
			gpuMeshlet.coneAxis = glm::vec3(bounds.cone_axis[0], bounds.cone_axis[1], bounds.cone_axis[2]);
			gpuMeshlet.coneCutoff = bounds.cone_cutoff;
			gpuMeshlet.materialIndex = materialIndex;
			outMeshlets.push_back(gpuMeshlet);
		}
	}

	void BuildMeshlets(
		std::span<const GltfVertex>    primVertices,
		std::span<const std::uint32_t> primIndices,
		std::uint32_t                  materialIndex,
		std::vector<GltfVertex>&       outVertices,
		std::vector<std::uint32_t>&    outMeshletVertices,
		std::vector<std::uint8_t>&     triangleBytes,
		std::vector<GltfMeshlet>&      outMeshlets
	) {
		if (primVertices.empty() || primIndices.empty()) {
			return;
		}
		const auto vertexBase = static_cast<std::uint32_t>(outVertices.size());
		outVertices.insert(outVertices.end(), primVertices.begin(), primVertices.end());
		BuildMeshletsSharedVertices(
			primVertices, vertexBase, primIndices, materialIndex, outMeshletVertices, triangleBytes, outMeshlets
		);
	}

} // namespace brassica
