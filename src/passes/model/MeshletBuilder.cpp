#include "passes/model/MeshletBuilder.hpp"

#include <algorithm>
#include <array>

#include "meshoptimizer.h"

namespace brassica {

	namespace {
		// 64v / 96p maps cleanly onto a 32-lane mesh shader workgroup (<= 2 verts & 3 tris per lane)
		constexpr std::size_t kMaxMeshletVerts = 64;
		constexpr std::size_t kMaxMeshletTris = 96;
		constexpr float       kMeshletConeWeight = 0.35f;

		struct SimplifyAttributes {
			glm::vec3 normal;
			glm::vec4 weights;
		};

		struct TopologyWeldKey {
			glm::vec3  position;
			glm::uvec4 joints;
			glm::vec4  weights;
		};

		// Recomputes normals for simplified triangles, keeping smooth shading across angles
		// <= ~56 deg (cylindrical trunks/branches) while splitting sharp creases (rocks/cones),
		// or fully welding normals when smoothNormals is set (organic sphere canopies).
		SimplifiedLodMesh RebuildLodNormals(
			std::span<const GltfVertex>    topoVertices,
			std::span<const std::uint32_t> indices,
			bool                           smoothNormals
		) {
			const float       creaseCosThreshold = smoothNormals ? -1.0f : 0.55f;
			const std::size_t triCount = indices.size() / 3u;

			std::vector<glm::vec3>                  faceWeightedNormals(triCount, glm::vec3(0.0f));
			std::vector<glm::vec3>                  faceUnitNormals(triCount, glm::vec3(0.0f, 1.0f, 0.0f));
			std::vector<std::vector<std::uint32_t>> vertTris(topoVertices.size());

			for (std::size_t t = 0; t < triCount; ++t) {
				std::uint32_t i0 = indices[t * 3u + 0u];
				std::uint32_t i1 = indices[t * 3u + 1u];
				std::uint32_t i2 = indices[t * 3u + 2u];
				glm::vec3     e1 = topoVertices[i1].position - topoVertices[i0].position;
				glm::vec3     e2 = topoVertices[i2].position - topoVertices[i0].position;
				glm::vec3     fn = glm::cross(e1, e2);
				float         len = glm::length(fn);
				if (len > 1e-8f) {
					faceWeightedNormals[t] = fn;
					faceUnitNormals[t] = fn / len;
				}
				vertTris[i0].push_back(static_cast<std::uint32_t>(t));
				vertTris[i1].push_back(static_cast<std::uint32_t>(t));
				vertTris[i2].push_back(static_cast<std::uint32_t>(t));
			}

			SimplifiedLodMesh out;
			out.vertices.reserve(topoVertices.size());
			out.indices.resize(indices.size());

			std::vector<std::vector<std::pair<glm::vec3, std::uint32_t>>> emittedPerTopoVert(topoVertices.size());

			for (std::size_t t = 0; t < triCount; ++t) {
				const glm::vec3 refN = faceUnitNormals[t];
				for (std::size_t c = 0; c < 3u; ++c) {
					std::uint32_t tv = indices[t * 3u + c];
					glm::vec3     accum(0.0f);
					for (std::uint32_t adjT : vertTris[tv]) {
						if (glm::dot(refN, faceUnitNormals[adjT]) >= creaseCosThreshold) {
							accum += faceWeightedNormals[adjT];
						}
					}
					float     nLen = glm::length(accum);
					glm::vec3 finalN = (nLen > 1e-8f) ? (accum / nLen) : refN;

					std::uint32_t outVertIdx = 0xFFFFFFFFu;
					for (const auto& [existingN, existingIdx] : emittedPerTopoVert[tv]) {
						if (glm::dot(existingN, finalN) > 0.9995f) {
							outVertIdx = existingIdx;
							break;
						}
					}
					if (outVertIdx == 0xFFFFFFFFu) {
						outVertIdx = static_cast<std::uint32_t>(out.vertices.size());
						GltfVertex v = topoVertices[tv];
						v.normal = finalN;
						out.vertices.push_back(v);
						emittedPerTopoVert[tv].emplace_back(finalN, outVertIdx);
					}
					out.indices[t * 3u + c] = outVertIdx;
				}
			}

			OptimizeMeshGeometry(out.vertices, out.indices);
			return out;
		}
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

	void OptimizeMeshGeometry(
		std::vector<GltfVertex>&    vertices,
		std::vector<std::uint32_t>& indices
	) {
		if (vertices.empty() || indices.size() < 3) {
			return;
		}
		meshopt_optimizeVertexCache(indices.data(), indices.data(), indices.size(), vertices.size());
		meshopt_optimizeOverdraw(
			indices.data(),
			indices.data(),
			indices.size(),
			&vertices[0].position.x,
			vertices.size(),
			sizeof(GltfVertex),
			1.05f
		);
		vertices.resize(meshopt_optimizeVertexFetch(
			vertices.data(),
			indices.data(),
			indices.size(),
			vertices.data(),
			vertices.size(),
			sizeof(GltfVertex)
		));
	}

	SimplifiedLodMesh SimplifyMeshLod(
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

		std::vector<TopologyWeldKey> keys(weldedVertices.size());
		for (std::size_t i = 0; i < weldedVertices.size(); ++i) {
			keys[i].position = weldedVertices[i].position;
			keys[i].joints = weldedVertices[i].joints;
			keys[i].weights = weldedVertices[i].weights;
		}

		std::vector<unsigned int> topoRemap(weldedVertices.size());
		std::size_t               topoVertCount = meshopt_generateVertexRemap(
			topoRemap.data(), baseIndices.data(), baseIndices.size(), keys.data(), keys.size(), sizeof(TopologyWeldKey)
		);

		std::vector<std::uint32_t> topoIndices(baseIndices.size());
		meshopt_remapIndexBuffer(topoIndices.data(), baseIndices.data(), baseIndices.size(), topoRemap.data());

		std::vector<GltfVertex> topoVertices(topoVertCount);
		meshopt_remapVertexBuffer(
			topoVertices.data(), weldedVertices.data(), weldedVertices.size(), sizeof(GltfVertex), topoRemap.data()
		);

		std::vector<std::uint32_t> simplified(topoIndices.size());
		float                      resultError = 0.0f;
		std::size_t                newIndexCount = 0;

		if (spec.sloppy) {
			newIndexCount = meshopt_simplifySloppy(
				simplified.data(),
				topoIndices.data(),
				topoIndices.size(),
				&topoVertices[0].position.x,
				topoVertCount,
				sizeof(GltfVertex),
				nullptr,
				targetIndexCount,
				spec.targetError,
				&resultError
			);
		} else {
			std::vector<SimplifyAttributes> attrs(topoVertCount);
			for (std::size_t i = 0; i < topoVertCount; ++i) {
				attrs[i].normal = topoVertices[i].normal;
				attrs[i].weights = topoVertices[i].weights;
			}

			const std::array<float, 7> attrWeights{
				spec.normalWeight, spec.normalWeight, spec.normalWeight,
				spec.skinWeight,   spec.skinWeight,   spec.skinWeight,   spec.skinWeight
			};

			newIndexCount = meshopt_simplifyWithAttributes(
				simplified.data(),
				topoIndices.data(),
				topoIndices.size(),
				&topoVertices[0].position.x,
				topoVertCount,
				sizeof(GltfVertex),
				&attrs[0].normal.x,
				sizeof(SimplifyAttributes),
				attrWeights.data(),
				attrWeights.size(),
				nullptr,
				targetIndexCount,
				spec.targetError,
				meshopt_SimplifyLockBorder,
				&resultError
			);
		}

		if (newIndexCount == 0 || newIndexCount > (topoIndices.size() * 90u) / 100u) {
			return {};
		}

		simplified.resize(newIndexCount);
		return RebuildLodNormals(topoVertices, simplified, spec.smoothNormals);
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
			kMeshletConeWeight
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
		std::vector<GltfVertex>    optVerts(primVertices.begin(), primVertices.end());
		std::vector<std::uint32_t> optIndices(primIndices.begin(), primIndices.end());
		OptimizeMeshGeometry(optVerts, optIndices);

		const auto vertexBase = static_cast<std::uint32_t>(outVertices.size());
		outVertices.insert(outVertices.end(), optVerts.begin(), optVerts.end());
		BuildMeshletsSharedVertices(
			optVerts, vertexBase, optIndices, materialIndex, outMeshletVertices, triangleBytes, outMeshlets
		);
	}

} // namespace brassica
