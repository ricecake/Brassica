#pragma once

// Lighting-feature graph resource-key tags -- split out of the old monolithic
// passes/ResourceKeys.hpp (S1, design plan's restructure). No logic changes from that split;
// retrofitted onto the declarative CRTP bases (resources/ResourceTypes.hpp) in a later pass --
// see passes/clouds/resources.hpp's identical comment for why.

#include <cstdint>

#include "vulkan/vulkan.hpp"

#include "constants.h"
#include "resources/ResourceTypes.hpp"

namespace brassica {

	struct GTAOTexture: ScreenImage2D<GTAOTexture> {
		static constexpr vk::Format kFormat = vk::Format::eR16Sfloat;
		// eTransferDst: lets ZeroInitializeInactiveReads (PhysicalExecutionBackend.hpp, S5)
		// clear this texture via vkCmdClearColorImage when GTAO is disabled -- found via a
		// real hardware test: a GTAO-off frame hit a real "image not compatible with
		// VK_IMAGE_USAGE_TRANSFER_DST_BIT" validation warning on this exact clear, since
		// nothing before S5 ever needed to transfer-write into this texture.
		static constexpr vk::ImageUsageFlags kUsage = vk::ImageUsageFlagBits::eSampled |
			vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferDst;
	};

	// Resolved screen-space indirect GI irradiance from SurfelGINode (rgb = irradiance, a = confidence).
	// eTransferDst lets ZeroInitializeInactiveReads clear it cleanly when Surfel GI is disabled.
	struct SurfelIndirectTexture: ScreenImage2D<SurfelIndirectTexture> {
		static constexpr vk::Format kFormat = vk::Format::eR16G16B16A16Sfloat;
		static constexpr vk::ImageUsageFlags kUsage = vk::ImageUsageFlagBits::eSampled |
			vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferDst;
	};

	// Persistent fixed-size GPU storage buffer base for Surfel GI. Lifetime::Transient preserves
	// RelationalCompiler's same-frame Create/Modify ordering edges while `.persistent = true`
	// bypasses alias pooling and zero-init clearing across frames (same pattern as ConfiguredBuffer).
	template <class Derived>
	struct SurfelPersistentBuffer {
		static constexpr graph::Lifetime   kLifetime = graph::Lifetime::Persistent;
		static constexpr graph::HostAccess kHostAccess = graph::HostAccess::None;
		static constexpr vk::BufferUsageFlags kUsage =
			vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst;

		[[nodiscard]] graph::ResourceDesc Desc(const graph::FrameContext&) const {
			return graph::ResourceDesc{
				.kind = graph::ResourceDesc::Kind::Buffer,
				.usageMask = static_cast<std::uint32_t>(Derived::kUsage),
				.byteSize = Derived::kByteSize,
				.hostAccess = kHostAccess,
				.persistent = true,
			};
		}
	};

	// struct Surfel { vec4 posRadius; vec4 normalAge; vec4 irradianceShort; vec4 irradianceLong; } = 64 bytes
	struct SurfelPoolBuffer: SurfelPersistentBuffer<SurfelPoolBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxCount) * 64ull;
	};

	// 16 hemi-octahedral cells per surfel: vec2(meanDepth, meanDepthSq) = 8 bytes each
	struct SurfelMomentsBuffer: SurfelPersistentBuffer<SurfelMomentsBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxCount) * 16ull * 8ull;
	};

	// Header (int freeCount, uint activeCount, uint initialized, uint pad) + uint freeList[MAX_SURFELS]
	struct SurfelPoolStateBuffer: SurfelPersistentBuffer<SurfelPoolStateBuffer> {
		static constexpr std::uint64_t kByteSize =
			16ull + static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxCount) * 4ull;
	};

	struct SurfelGridCountsBuffer: SurfelPersistentBuffer<SurfelGridCountsBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelTotalCells) * 4ull;
	};

	struct SurfelGridOffsetsBuffer: SurfelPersistentBuffer<SurfelGridOffsetsBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelTotalCells) * 4ull;
	};

	struct SurfelGridCursorsBuffer: SurfelPersistentBuffer<SurfelGridCursorsBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelTotalCells) * 4ull;
	};

	struct SurfelGridListsBuffer: SurfelPersistentBuffer<SurfelGridListsBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxGridListEntries) * 4ull;
	};

	struct SurfelScanScratchBuffer: SurfelPersistentBuffer<SurfelScanScratchBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelNumScanBlocks) * 4ull;
	};

	// Per-surfel metadata: { lastIntegratedFrame, integratedCount, flagsAndBin, reserved } = 16 bytes
	struct SurfelMetaBuffer: SurfelPersistentBuffer<SurfelMetaBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxCount) * 16ull;
	};

	// Ping-pong sparse screen-space coverage votes (prev/curr)
	struct SurfelCoverageBuffer: SurfelPersistentBuffer<SurfelCoverageBuffer> {
		static constexpr std::uint64_t kByteSize =
			2ull * static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxCount) * 4ull;
	};

	// Ping-pong 1-bit cell dirty bitset
	struct SurfelCellDirtyBuffer: SurfelPersistentBuffer<SurfelCellDirtyBuffer> {
		static constexpr std::uint64_t kByteSize =
			2ull * static_cast<std::uint64_t>(constants::Class::Lighting::SurfelDirtyWordsPerSide) * 4ull;
	};

	// Workgroup priority histogram (16 bins)
	struct SurfelPriorityHistBuffer: SurfelPersistentBuffer<SurfelPriorityHistBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelPriorityBins) * 4ull;
	};

	// Indirect dispatch command + budget cutoffs header (32 bytes)
	struct SurfelTaskHeaderBuffer: SurfelPersistentBuffer<SurfelTaskHeaderBuffer> {
		static constexpr vk::BufferUsageFlags kUsage = vk::BufferUsageFlagBits::eStorageBuffer |
			vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eTransferDst;
		static constexpr std::uint64_t kByteSize = 32ull;
	};

	// Compacted ray integration tasks: packed (surfelIdx | ((rayCount - 1) << 27))
	struct SurfelRayTasksBuffer: SurfelPersistentBuffer<SurfelRayTasksBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxRayTasks) * 4ull;
	};

	// Per-cell 16-bin octahedral directional guiding weights
	struct SurfelGuidingBuffer: SurfelPersistentBuffer<SurfelGuidingBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelTotalCells) * 16ull * 4ull;
	};

	// Persistent temporal-only ReSTIR GI reservoir pool (64 bytes per surfel)
	struct SurfelReservoirBuffer: SurfelPersistentBuffer<SurfelReservoirBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxCount) * 64ull;
	};

	// Per-frame active task scratch reservoirs for read-only spatial reuse (64 bytes per task)
	struct SurfelReservoirScratchBuffer: SurfelPersistentBuffer<SurfelReservoirScratchBuffer> {
		static constexpr std::uint64_t kByteSize =
			static_cast<std::uint64_t>(constants::Class::Lighting::SurfelMaxRayTasks) * 64ull;
	};

	// 96-byte persistent GPU ambient probe (AmbientProbeData: L1 SH R/G/B + skySummary + groundUpwelling + cloudMeta)
	// written by AmbientProbeReduceNode and consumed by SurfelGI, Deferred, Froxels, Clouds, etc.
	struct AmbientProbeBuffer: SurfelPersistentBuffer<AmbientProbeBuffer> {
		static constexpr std::uint64_t kByteSize = 96ull;
	};

	// Frame set binding 7 (shaders/lighting.glsl's LightningStrikePool) -- a persistent,
	// 100%-GPU-owned strike pool. climate_ca.comp claims a ring-buffer slot and writes a fresh
	// strike's origin/seed/lifetime when weather conditions trigger one; lightning_age.comp ages
	// every slot and writes its reserved light-slot entry; lightning.task reads it to plot/cull.
	// Imported once at Engine init (include/types/LightningStrike.hpp's LightningStrikePoolLayout
	// sizes the allocation) -- its handle never changes, same as TerrainReadbackStaging below, not
	// AutoExposureBuffer/LightsBuffer's "different real handle per FRAME_OVERLAP slot" case.
	struct LightningStrikePool: ImportedBuffer {};

} // namespace brassica
