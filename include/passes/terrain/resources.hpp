#pragma once

// Terrain-feature graph resource-key tags -- split out of the old monolithic
// passes/ResourceKeys.hpp (S1, design plan's restructure). No logic changes from that split;
// retrofitted onto the declarative CRTP bases (resources/ResourceTypes.hpp) in a later pass --
// see passes/clouds/resources.hpp's identical comment for why.

#include "vulkan/vulkan.hpp"

#include "graph/PhysicalResource.hpp"
#include "resources/ResourceTypes.hpp"

namespace brassica {

	// TerrainManager's host-visible readback staging buffer (TerrainReadbackNode's Modify<>,
	// passes/terrain/TerrainManager.hpp) -- imported, same reasoning as AutoExposureBuffer/
	// LightsBuffer (resources/core.hpp): the real allocation is owned and sized by
	// TerrainManager itself (1MB, comfortably covering the 128x128 RGBA32F window this is
	// actually used for), registered once at Engine::InitVulkan time since (unlike those
	// per-FRAME_OVERLAP-slot buffers) this one handle never changes.
	struct TerrainReadbackStaging: ImportedBuffer {};

	struct TerrainShadowMap: FixedImage2D<TerrainShadowMap, graph::Lifetime::Persistent> {
		static constexpr std::uint32_t kWidth = 1024;
		static constexpr std::uint32_t kHeight = 1024;
		static constexpr std::uint32_t kLayers = 3;
		static constexpr vk::Format    kFormat = vk::Format::eR32G32B32A32Sfloat;
		static constexpr vk::ImageUsageFlags kUsage = vk::ImageUsageFlagBits::eStorage |
			vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst;
	};

	// GPU Chunk SoA Vertex Buffers:
	// Splitting position (16B) from attributes (32B) gives better BVH build cache locality
	// and feeds acceleration structure triangles directly with 16-byte stride.
	struct TerrainChunkAttributeGPU {
		glm::vec4 normalAndBiome;     // xyz = normal, w = biome [0..1]
		glm::vec4 materialAndVar;     // x = waterLevel (planar), y = ridgeMap, z = substrate, w = variance
	};
	static_assert(sizeof(TerrainChunkAttributeGPU) == 32, "TerrainChunkAttributeGPU size must be 32 bytes");

	// Legacy AoS vertex struct kept for backward compatibility if referenced elsewhere
	struct TerrainChunkVertexGPU {
		glm::vec4 position; // xyz = chunk-local pos (baked dropOff), w = planar height
		glm::vec4 normal;   // xyz = normal, w = biome
		glm::vec4 material; // x = waterLevel, y = ridgeMap, z = substrate, w = variance
	};
	static_assert(sizeof(TerrainChunkVertexGPU) == 48, "TerrainChunkVertexGPU size must be 48 bytes");

	// Per-chunk metadata flags
	inline constexpr std::uint32_t kTerrainChunkResidentBit   = 1u << 0;
	inline constexpr std::uint32_t kTerrainChunkBlasValidBit  = 1u << 1;
	inline constexpr std::uint32_t kTerrainChunkActiveRingBit = 1u << 2; // Not covered by a finer inner LOD ring

	// Terrain Page Table entry: maps a virtual chunk slot to a physical pool slot
	struct TerrainPageTableEntryGPU {
		std::uint32_t physicalSlot{0xFFFFFFFFu};
		std::int32_t  coordX{0x7FFFFFFF};
		std::int32_t  coordZ{0x7FFFFFFF};
		std::uint32_t lod{0xFFFFFFFFu};
		float         minHeight{0.0f};
		float         maxHeight{0.0f};
	};
	static_assert(sizeof(TerrainPageTableEntryGPU) == 24, "TerrainPageTableEntryGPU size must be 24 bytes");

	// Terrain Chunk Metadata entry (indexed by physicalSlot): consumed by TLAS instance builder,
	// task shader culling, and future CBTv2 node traversal.
	struct TerrainChunkMetaGPU {
		glm::vec2     worldOriginXZ{0.0f};
		float         minHeight{0.0f};
		float         maxHeight{0.0f};
		std::int32_t  coordX{0};
		std::int32_t  coordZ{0};
		std::uint32_t lod{0};
		std::uint32_t flags{0}; // kTerrainChunkResidentBit | kTerrainChunkBlasValidBit | kTerrainChunkActiveRingBit
	};
	static_assert(sizeof(TerrainChunkMetaGPU) == 32, "TerrainChunkMetaGPU size must be 32 bytes");

	// Dirty chunk generation descriptor uploaded from CPU TerrainManager each frame
	struct TerrainDirtyChunkGPU {
		std::uint32_t physicalSlot{0};
		std::int32_t  coordX{0};
		std::int32_t  coordZ{0};
		std::uint32_t lod{0};
		glm::vec2     worldOriginXZ{0.0f};
		glm::vec2     anchorXZ{0.0f}; // Camera XZ at bake time for pseudo-spherical dropOff
	};
	static_assert(sizeof(TerrainDirtyChunkGPU) == 32, "TerrainDirtyChunkGPU size must be 32 bytes");

	// Terrain Page Table buffer: maps virtual chunk IDs (maxVirtualChunks) to physical slot indices and coordinates
	struct TerrainPageTableBuffer {
		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			graph::ResourceDesc desc = graph::StorageBufferDesc(
				static_cast<std::uint64_t>(constants::Class::Terrain::ChunkManager::MaxVirtualChunks) * sizeof(TerrainPageTableEntryGPU)
			);
			desc.usageMask |= static_cast<std::uint32_t>(vk::BufferUsageFlagBits::eShaderDeviceAddress);
			desc.persistent = true;
			return desc;
		}
	};

	// Terrain Chunk Metadata buffer: indexed by physicalSlot (MaxAllocatedChunks)
	struct TerrainChunkMetaBuffer {
		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			graph::ResourceDesc desc = graph::StorageBufferDesc(
				static_cast<std::uint64_t>(constants::Class::Terrain::ChunkManager::MaxAllocatedChunks) * sizeof(TerrainChunkMetaGPU)
			);
			desc.usageMask |= static_cast<std::uint32_t>(vk::BufferUsageFlagBits::eShaderDeviceAddress);
			desc.persistent = true;
			return desc;
		}
	};

	// CPU-uploaded list of dirty chunks to generate this frame
	struct TerrainDirtyChunkBuffer: ConfiguredExternalBuffer<TerrainDirtyChunkBuffer> {
		static constexpr vk::BufferUsageFlags kUsage =
			vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst |
			vk::BufferUsageFlagBits::eShaderDeviceAddress;
	};

	// Flat O(1) toroidal lookup table: virtualChunkId -> physicalSlot (0xFFFFFFFF if not resident).
	// Only 12 KB (3072 * 4B), lets any shader sample TerrainChunkPositionBuffer / AttributeBuffer
	// by arbitrary worldXZ without push-constant churn.
	struct TerrainPageTableSlotBuffer: ConfiguredExternalBuffer<TerrainPageTableSlotBuffer> {
		static constexpr vk::BufferUsageFlags kUsage =
			vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst;
	};

	// Immutable table of (lo, hi) uint64_t BLAS device addresses indexed by physicalSlot
	struct TerrainChunkBlasAddressBuffer: ConfiguredExternalBuffer<TerrainChunkBlasAddressBuffer> {
		static constexpr vk::BufferUsageFlags kUsage =
			vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst;
	};

	// SoA Chunk Position Buffer: vec4(localX, yBaked, localZ, planarHeight) per vertex
	// Used directly by both hardware BLAS builds (16B stride) and mesh shader rasterization.
	struct TerrainChunkPositionBuffer {
		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			const std::uint64_t byteSize = static_cast<std::uint64_t>(constants::Class::Terrain::ChunkManager::MaxAllocatedChunks) *
				constants::Class::Terrain::ChunkManager::VerticesPerChunk * sizeof(glm::vec4);
			graph::ResourceDesc desc = graph::StorageBufferDesc(byteSize);
			desc.usageMask |= static_cast<std::uint32_t>(
				vk::BufferUsageFlagBits::eShaderDeviceAddress |
				vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR |
				vk::BufferUsageFlagBits::eTransferSrc
			);
			desc.persistent = true;
			return desc;
		}
	};

	// SoA Chunk Attribute Buffer: TerrainChunkAttributeGPU (32B) per vertex
	struct TerrainChunkAttributeBuffer {
		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			const std::uint64_t byteSize = static_cast<std::uint64_t>(constants::Class::Terrain::ChunkManager::MaxAllocatedChunks) *
				constants::Class::Terrain::ChunkManager::VerticesPerChunk * sizeof(TerrainChunkAttributeGPU);
			graph::ResourceDesc desc = graph::StorageBufferDesc(byteSize);
			desc.usageMask |= static_cast<std::uint32_t>(
				vk::BufferUsageFlagBits::eShaderDeviceAddress |
				vk::BufferUsageFlagBits::eTransferSrc
			);
			desc.persistent = true;
			return desc;
		}
	};

	// Legacy buffers kept for compile compatibility during transition
	struct TerrainChunkLodBuffer {
		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			graph::ResourceDesc desc = graph::StorageBufferDesc(
				static_cast<std::uint64_t>(constants::Class::Terrain::ChunkManager::MaxVirtualChunks) * sizeof(std::uint32_t)
			);
			desc.usageMask |= static_cast<std::uint32_t>(vk::BufferUsageFlagBits::eShaderDeviceAddress);
			desc.persistent = true;
			return desc;
		}
	};

	struct TerrainIndirectionBuffer {
		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			const std::uint64_t byteSize = 64 +
				static_cast<std::uint64_t>(constants::Class::Terrain::ChunkManager::MaxAllocatedChunks) * sizeof(std::uint32_t) * 2;
			graph::ResourceDesc desc = graph::StorageBufferDesc(byteSize);
			desc.usageMask |= static_cast<std::uint32_t>(
				vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eTransferSrc
			);
			desc.persistent = true;
			return desc;
		}
	};

	struct TerrainChunkRequirementsBuffer {
		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			const std::uint64_t byteSize = 16 +
				static_cast<std::uint64_t>(constants::Class::Terrain::ChunkManager::MaxVirtualChunks) * sizeof(std::uint32_t);
			graph::ResourceDesc desc = graph::StorageBufferDesc(byteSize);
			desc.usageMask |= static_cast<std::uint32_t>(vk::BufferUsageFlagBits::eShaderDeviceAddress);
			desc.persistent = true;
			return desc;
		}
	};

	struct TerrainChunkVertexBuffer {
		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			const std::uint64_t byteSize = static_cast<std::uint64_t>(constants::Class::Terrain::ChunkManager::MaxAllocatedChunks) *
				constants::Class::Terrain::ChunkManager::VerticesPerChunk * sizeof(TerrainChunkVertexGPU);
			graph::ResourceDesc desc = graph::StorageBufferDesc(byteSize);
			desc.usageMask |= static_cast<std::uint32_t>(vk::BufferUsageFlagBits::eShaderDeviceAddress);
			desc.persistent = true;
			return desc;
		}
	};

} // namespace brassica
