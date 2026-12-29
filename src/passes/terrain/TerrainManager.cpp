#include "passes/terrain/TerrainManager.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "graph/Graph.hpp"
#include "graph/ResourceCatalog.hpp"
#include "spdlog/spdlog.h"

namespace {
	inline glm::vec2 octWrap(glm::vec2 v) {
		return (glm::vec2(1.0f) - glm::abs(glm::vec2(v.y, v.x))) *
			glm::vec2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
	}

	inline glm::vec3 octahedralUVToDirection(glm::vec2 uv) {
		glm::vec2 oct = uv * 2.0f - 1.0f;
		glm::vec3 dir = glm::vec3(oct.x, 1.0f - std::abs(oct.x) - std::abs(oct.y), oct.y);
		if (dir.y < 0.0f) {
			glm::vec2 wrapped = octWrap(glm::vec2(dir.x, dir.z));
			dir.x = wrapped.x;
			dir.z = wrapped.y;
		}
		float len = glm::length(dir);
		return len > 1e-6f ? dir / len : glm::vec3(0.0f, 1.0f, 0.0f);
	}
} // namespace

namespace brassica {

	void TerrainManager::Init(
		vk::Device                     dev,
		VmaAllocator                   alloc,
		uint32_t                       lods,
		float                          baseTexel,
		std::span<const std::uint32_t> concurrentFamilies
	) {
		device = dev;
		allocator = alloc;
		numLODs = lods;
		baseTexelSize = baseTexel;

		if (!device) {
			return;
		}

		// Comfortably covers the 128x128 RGBA32F (256KB) ground-height-and-normal window this is
		// actually used for -- generous rather than tight-fitted, matching the staging buffers
		// elsewhere in this codebase.
		VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
		bufferInfo.size = kReadbackStagingBytes;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		if (concurrentFamilies.size() > 1) {
			bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
			bufferInfo.queueFamilyIndexCount = static_cast<std::uint32_t>(concurrentFamilies.size());
			bufferInfo.pQueueFamilyIndices = concurrentFamilies.data();
		}

		VmaAllocationCreateInfo allocCreateInfo{};
		allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
		// RANDOM, not SEQUENTIAL_WRITE: the CPU *reads* this buffer (PollReadbackData's
		// vmaInvalidateAllocation + memcpy) -- SEQUENTIAL_WRITE is a hint for CPU writes, and
		// could steer VMA toward uncached or write-combined (BAR) memory, which is fine for a
		// write-only staging buffer but actively bad for one the CPU reads back from every
		// time a readback lands.
		allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

		VkBuffer          buf{VK_NULL_HANDLE};
		VmaAllocationInfo allocationInfo{};
		if (vmaCreateBuffer(
				allocator,
				&bufferInfo,
				&allocCreateInfo,
				&buf,
				&readbackStagingAllocation,
				&allocationInfo
			) == VK_SUCCESS) {
			readbackStagingBuffer = buf;
			readbackStagingMapped = allocationInfo.pMappedData;
		} else {
			spdlog::error("TerrainManager: failed to allocate readback staging buffer.");
		}
	}

	void TerrainManager::Cleanup() {
		if (!device) {
			return;
		}
		if (readbackStagingBuffer && readbackStagingAllocation) {
			vmaDestroyBuffer(allocator, readbackStagingBuffer, readbackStagingAllocation);
			readbackStagingBuffer = nullptr;
			readbackStagingAllocation = VK_NULL_HANDLE;
			readbackStagingMapped = nullptr;
		}
	}

	void TerrainManager::PlanReadback(glm::vec2 camPos2D) {
		hasPendingReadback = false;

		if (readbackInFlight || !m_chunkResidencyInitialized) {
			return;
		}
		if (hasReadbackData) {
			float distFromLastTrigger = glm::distance(camPos2D, cachedReadbackCamPos);
			if (distFromLastTrigger < 4.0f) {
				return;
			}
		}

		namespace CM = constants::Class::Terrain::ChunkManager;
		const float        chunkSize = CM::BaseChunkSize;
		const std::int32_t cellX = static_cast<std::int32_t>(std::floor(camPos2D.x / chunkSize));
		const std::int32_t cellZ = static_cast<std::int32_t>(std::floor(camPos2D.y / chunkSize));
		const std::int32_t rowMask = static_cast<std::int32_t>(CM::ChunksPerRowMask);
		const std::uint32_t tx = static_cast<std::uint32_t>(cellX & rowMask);
		const std::uint32_t tz = static_cast<std::uint32_t>(cellZ & rowMask);
		const std::uint32_t virtualId = tz * CM::ChunksPerRow + tx; // LOD 0 base is 0

		if (virtualId >= m_virtualTable.size()) {
			return;
		}
		const VirtualChunkSlot& slot = m_virtualTable[virtualId];
		if (!slot.resident || slot.physicalSlot == 0xFFFFFFFFu || slot.coordX != cellX || slot.coordZ != cellZ) {
			return;
		}

		const std::uint32_t vertsPerChunk = CM::VerticesPerChunk;
		const std::uint32_t posBytes = vertsPerChunk * sizeof(glm::vec4);
		const std::uint32_t attrBytes = vertsPerChunk * sizeof(TerrainChunkAttributeGPU);
		if (posBytes + attrBytes > kReadbackStagingBytes) {
			spdlog::warn("TerrainManager: chunk readback size {} bytes exceeds staging capacity.", posBytes + attrBytes);
			return;
		}

		pendingRegion = TerrainReadbackRegion{
			.physicalSlot = slot.physicalSlot,
			.vertsPerSide = CM::ChunkDimension,
			.posByteOffset = slot.physicalSlot * posBytes,
			.attrByteOffset = slot.physicalSlot * attrBytes,
			.originWorld = glm::vec2(static_cast<float>(cellX) * chunkSize, static_cast<float>(cellZ) * chunkSize),
			.chunkSize = chunkSize,
			.texelSize = chunkSize / static_cast<float>(CM::ChunkDimension - 1u),
			.camPos = camPos2D,
		};
		hasPendingReadback = true;
	}

	void TerrainManager::PollReadbackData(vk::Device dev) {
		if (!readbackInFlight || !pendingCompletionSemaphore) {
			return;
		}

		uint64_t currentValue = dev.getSemaphoreCounterValue(pendingCompletionSemaphore);
		if (currentValue >= pendingCompletionValue) {
			readbackInFlight = false;

			cachedReadbackWidth = pendingRegion.vertsPerSide;
			cachedReadbackHeight = pendingRegion.vertsPerSide;
			const size_t vertCount = static_cast<size_t>(cachedReadbackWidth) * cachedReadbackHeight;
			const size_t posBytes = vertCount * sizeof(glm::vec4);
			const size_t attrBytes = vertCount * sizeof(TerrainChunkAttributeGPU);

			cachedReadbackData.resize(vertCount);
			if (readbackStagingMapped) {
				vmaInvalidateAllocation(allocator, readbackStagingAllocation, 0, posBytes + attrBytes);
				const auto* posPtr = reinterpret_cast<const glm::vec4*>(readbackStagingMapped);
				const auto* attrPtr = reinterpret_cast<const TerrainChunkAttributeGPU*>(
					static_cast<const std::uint8_t*>(readbackStagingMapped) + posBytes
				);
				for (size_t i = 0; i < vertCount; ++i) {
					// .x = planar height, .yzw = unit surface normal
					cachedReadbackData[i] = glm::vec4(
						posPtr[i].w,
						attrPtr[i].normalAndBiome.x,
						attrPtr[i].normalAndBiome.y,
						attrPtr[i].normalAndBiome.z
					);
				}
			}
			cachedReadbackOriginWorld = pendingRegion.originWorld;
			cachedReadbackTexelSize = pendingRegion.texelSize;
			cachedReadbackCamPos = pendingRegion.camPos;
			hasReadbackData = true;
		}
	}

	float TerrainManager::GetInterpolatedGroundHeight(glm::vec2 worldXZ, float fallback) const {
		if (!hasReadbackData || cachedReadbackData.empty() || cachedReadbackWidth < 1 || cachedReadbackHeight < 1) {
			return fallback;
		}

		if (cachedReadbackWidth == 1 && cachedReadbackHeight == 1) {
			return cachedReadbackData[0].x;
		}

		float ts = (cachedReadbackTexelSize > 1e-5f) ? cachedReadbackTexelSize : 0.5f;
		float gx = (worldXZ.x - cachedReadbackOriginWorld.x) / ts;
		float gz = (worldXZ.y - cachedReadbackOriginWorld.y) / ts;

		int i0 = static_cast<int>(std::floor(gx));
		int j0 = static_cast<int>(std::floor(gz));

		float fx = gx - static_cast<float>(i0);
		float fz = gz - static_cast<float>(j0);

		int maxI = static_cast<int>(cachedReadbackWidth) - 1;
		int maxJ = static_cast<int>(cachedReadbackHeight) - 1;

		int i0_clamped = std::clamp(i0, 0, std::max(0, maxI - 1));
		int j0_clamped = std::clamp(j0, 0, std::max(0, maxJ - 1));

		int i1 = std::min(i0_clamped + 1, maxI);
		int j1 = std::min(j0_clamped + 1, maxJ);

		float fx_clamped = std::clamp(fx, 0.0f, 1.0f);
		float fz_clamped = std::clamp(fz, 0.0f, 1.0f);

		uint32_t w = cachedReadbackWidth;
		float    h00 = cachedReadbackData[j0_clamped * w + i0_clamped].x;
		float    h10 = cachedReadbackData[j0_clamped * w + i1].x;
		float    h01 = cachedReadbackData[j1 * w + i0_clamped].x;
		float    h11 = cachedReadbackData[j1 * w + i1].x;

		float top = glm::mix(h00, h10, fx_clamped);
		float bot = glm::mix(h01, h11, fx_clamped);
		return glm::mix(top, bot, fz_clamped);
	}

	float TerrainManager::GetInterpolatedGroundHeight(float fallback) const {
		return GetInterpolatedGroundHeight(cachedReadbackCamPos, fallback);
	}

	// Same grid/weights as GetInterpolatedGroundHeight above, just reading normal.xyz (.yzw)
	// instead of height (.x) and renormalizing afterward -- bilinear-blending four unit normals
	// doesn't generally stay unit length.
	glm::vec3 TerrainManager::GetInterpolatedGroundNormal(glm::vec2 worldXZ, glm::vec3 fallback) const {
		if (!hasReadbackData || cachedReadbackData.empty() || cachedReadbackWidth < 1 || cachedReadbackHeight < 1) {
			return fallback;
		}

		if (cachedReadbackWidth == 1 && cachedReadbackHeight == 1) {
			const glm::vec4& p = cachedReadbackData[0];
			glm::vec3        n(p.y, p.z, p.w);
			return glm::length(n) > 1e-6f ? glm::normalize(n) : fallback;
		}

		float ts = (cachedReadbackTexelSize > 1e-5f) ? cachedReadbackTexelSize : 0.5f;
		float gx = (worldXZ.x - cachedReadbackOriginWorld.x) / ts;
		float gz = (worldXZ.y - cachedReadbackOriginWorld.y) / ts;

		int i0 = static_cast<int>(std::floor(gx));
		int j0 = static_cast<int>(std::floor(gz));

		float fx = gx - static_cast<float>(i0);
		float fz = gz - static_cast<float>(j0);

		int maxI = static_cast<int>(cachedReadbackWidth) - 1;
		int maxJ = static_cast<int>(cachedReadbackHeight) - 1;

		int i0_clamped = std::clamp(i0, 0, std::max(0, maxI - 1));
		int j0_clamped = std::clamp(j0, 0, std::max(0, maxJ - 1));

		int i1 = std::min(i0_clamped + 1, maxI);
		int j1 = std::min(j0_clamped + 1, maxJ);

		float fx_clamped = std::clamp(fx, 0.0f, 1.0f);
		float fz_clamped = std::clamp(fz, 0.0f, 1.0f);

		uint32_t  w = cachedReadbackWidth;
		auto      normalOf = [](const glm::vec4& p) {
			glm::vec3 n(p.y, p.z, p.w);
			float     len = glm::length(n);
			return len > 1e-6f ? n / len : glm::vec3(0.0f, 1.0f, 0.0f);
		};
		glm::vec3 n00 = normalOf(cachedReadbackData[j0_clamped * w + i0_clamped]);
		glm::vec3 n10 = normalOf(cachedReadbackData[j0_clamped * w + i1]);
		glm::vec3 n01 = normalOf(cachedReadbackData[j1 * w + i0_clamped]);
		glm::vec3 n11 = normalOf(cachedReadbackData[j1 * w + i1]);

		glm::vec3 top = glm::mix(n00, n10, fx_clamped);
		glm::vec3 bot = glm::mix(n01, n11, fx_clamped);
		glm::vec3 blended = glm::mix(top, bot, fz_clamped);
		return glm::length(blended) > 1e-6f ? glm::normalize(blended) : fallback;
	}

	glm::vec3 TerrainManager::GetInterpolatedGroundNormal(glm::vec3 fallback) const {
		return GetInterpolatedGroundNormal(cachedReadbackCamPos, fallback);
	}

	float TerrainManager::GetCachedGroundHeight(float fallback) const {
		return GetInterpolatedGroundHeight(cachedReadbackCamPos, fallback);
	}

	float TerrainManager::GetCachedGroundHeight(glm::vec2 worldXZ, float fallback) const {
		return GetInterpolatedGroundHeight(worldXZ, fallback);
	}

	void TerrainManager::InitChunkResidency() {
		namespace CM = constants::Class::Terrain::ChunkManager;
		m_virtualTable.assign(CM::MaxVirtualChunks, VirtualChunkSlot{});
		m_pageTableSlots.assign(CM::MaxVirtualChunks, 0xFFFFFFFFu);
		m_pageTableDirty = true;
		m_freeSlots.clear();
		m_freeSlots.reserve(CM::MaxAllocatedChunks);
		// Push in reverse order so slot 0 is allocated first.
		for (std::uint32_t i = CM::MaxAllocatedChunks; i > 0; --i) {
			m_freeSlots.push_back(i - 1u);
		}
		m_deferredFrees.clear();
		m_dirtyChunks.clear();
		m_dirtyBlasSlots.clear();
		m_rebakeCursor = 0;
		m_chunkResidencyInitialized = true;
	}

	std::uint32_t TerrainManager::AllocatePhysicalSlot(std::uint64_t currentFrame) {
		while (!m_deferredFrees.empty() && m_deferredFrees.front().readyFrame <= currentFrame) {
			m_freeSlots.push_back(m_deferredFrees.front().physicalSlot);
			m_deferredFrees.pop_front();
		}
		if (m_freeSlots.empty()) {
			return 0xFFFFFFFFu;
		}
		const std::uint32_t slot = m_freeSlots.back();
		m_freeSlots.pop_back();
		return slot;
	}

	void TerrainManager::DeferFreePhysicalSlot(std::uint32_t slot, std::uint64_t currentFrame) {
		if (slot == 0xFFFFFFFFu) {
			return;
		}
		m_deferredFrees.push_back(PendingFreeSlot{
			.physicalSlot = slot,
			.readyFrame = currentFrame + static_cast<std::uint64_t>(constants::Engine::FrameOverlap) + 1u
		});
	}

	void TerrainManager::UpdateChunks(glm::vec2 cameraXZ, glm::vec2 camForwardXZ, std::uint64_t frameIndex, bool forceRegen) {
		namespace CM = constants::Class::Terrain::ChunkManager;
		if (!m_chunkResidencyInitialized) {
			InitChunkResidency();
		}

		// Recycle any slots whose in-flight frames have retired.
		while (!m_deferredFrees.empty() && m_deferredFrees.front().readyFrame <= frameIndex) {
			m_freeSlots.push_back(m_deferredFrees.front().physicalSlot);
			m_deferredFrees.pop_front();
		}

		m_dirtyChunks.clear();
		m_dirtyBlasSlots.clear();
		m_lastAnchorXZ = cameraXZ;

		const float fwdLen = glm::length(camForwardXZ);
		const glm::vec2 fwdXZ = (fwdLen > 1e-4f) ? (camForwardXZ / fwdLen) : glm::vec2(0.0f, -1.0f);

		const std::int32_t chunksPerRow = static_cast<std::int32_t>(CM::ChunksPerRow);
		const std::int32_t halfGrid = chunksPerRow / 2;
		const std::int32_t rowMask = static_cast<std::int32_t>(CM::ChunksPerRowMask);
		const float        baseSize = CM::BaseChunkSize;
		const float        planetR = constants::Engine::FakePlanetRadius;

		constexpr std::uint32_t kMaxDriftRebakesPerFrame = 16u;
		constexpr float         kCurvatureDriftTolerance = 1.5f; // meters

		struct NewChunkReq {
			std::uint32_t virtualId;
			std::uint32_t oldPhysSlot; // Kept resident until newPhys is allocated (zero empty squares)
			std::int32_t  worldCellX;
			std::int32_t  worldCellZ;
			std::uint32_t lod;
			glm::vec2     originXZ;
			float         priority;
		};
		struct DriftCandidate {
			std::uint32_t virtualId;
			std::uint32_t physicalSlot;
			std::int32_t  worldCellX;
			std::int32_t  worldCellZ;
			std::uint32_t lod;
			glm::vec2     originXZ;
			float         priority;
		};

		auto computeVisibilityWeight = [&](glm::vec2 centerXZ) -> float {
			const glm::vec2 delta = centerXZ - cameraXZ;
			const float     dist = glm::length(delta);
			if (dist < 1e-3f) {
				return 4.0f;
			}
			const float inFront = glm::dot(delta / dist, fwdXZ);
			if (inFront > 0.2f) {
				return 4.0f; // Directly in front of camera
			}
			if (inFront > -0.2f) {
				return 1.5f; // Peripheral
			}
			return 0.4f; // Behind camera
		};

		std::vector<NewChunkReq>    newReqs;
		std::vector<DriftCandidate> driftCandidates;

		for (std::uint32_t lod = 0; lod < CM::NumLODs; ++lod) {
			const float         chunkSize = baseSize * std::ldexp(1.0f, static_cast<int>(lod));
			const std::int32_t  camCellX = static_cast<std::int32_t>(std::floor(cameraXZ.x / chunkSize));
			const std::int32_t  camCellZ = static_cast<std::int32_t>(std::floor(cameraXZ.y / chunkSize));
			const std::uint32_t lodBase = lod * CM::ChunksPerRow * CM::ChunksPerRow;
			const float         lodWeight = 1.0f / (1.0f + 0.25f * static_cast<float>(lod));

			for (std::int32_t dz = -halfGrid; dz < halfGrid; ++dz) {
				for (std::int32_t dx = -halfGrid; dx < halfGrid; ++dx) {
					const std::int32_t  worldCellX = camCellX + dx;
					const std::int32_t  worldCellZ = camCellZ + dz;
					// O(1) bitwise-AND toroidal indexing
					const std::uint32_t tx = static_cast<std::uint32_t>(worldCellX & rowMask);
					const std::uint32_t tz = static_cast<std::uint32_t>(worldCellZ & rowMask);
					const std::uint32_t virtualId = lodBase + tz * CM::ChunksPerRow + tx;

					const glm::vec2 originXZ(
						static_cast<float>(worldCellX) * chunkSize,
						static_cast<float>(worldCellZ) * chunkSize
					);
					const glm::vec2 centerXZ = originXZ + glm::vec2(chunkSize * 0.5f);

					VirtualChunkSlot& slot = m_virtualTable[virtualId];
					const bool needsNewSlot = !slot.resident || forceRegen ||
						slot.coordX != worldCellX || slot.coordZ != worldCellZ || slot.lod != lod;

					if (needsNewSlot) {
						const std::uint32_t oldPhys = slot.resident ? slot.physicalSlot : 0xFFFFFFFFu;
						const float visW = computeVisibilityWeight(centerXZ);
						const float dist = glm::length(centerXZ - cameraXZ);
						const float prio = visW * lodWeight / (1.0f + dist * 0.002f);
						newReqs.push_back(NewChunkReq{
							.virtualId = virtualId,
							.oldPhysSlot = oldPhys,
							.worldCellX = worldCellX,
							.worldCellZ = worldCellZ,
							.lod = lod,
							.originXZ = originXZ,
							.priority = prio
						});
					} else {
						// Check baked dropOff drift: approx (D * |cam - anchor|) / R
						const float dist = glm::length(centerXZ - cameraXZ);
						const float camDrift = glm::length(cameraXZ - slot.anchorXZ);
						const float approxErr = (dist * camDrift) / planetR;
						if (approxErr > kCurvatureDriftTolerance) {
							const float visW = computeVisibilityWeight(centerXZ);
							driftCandidates.push_back(DriftCandidate{
								.virtualId = virtualId,
								.physicalSlot = slot.physicalSlot,
								.worldCellX = worldCellX,
								.worldCellZ = worldCellZ,
								.lod = lod,
								.originXZ = originXZ,
								.priority = approxErr * visW * lodWeight
							});
						}
					}
				}
			}
		}

		// Allocate and generate visible/close newly entered chunks first.
		std::sort(newReqs.begin(), newReqs.end(), [](const NewChunkReq& a, const NewChunkReq& b) {
			return a.priority > b.priority;
		});
		for (const NewChunkReq& req : newReqs) {
			const std::uint32_t newPhys = AllocatePhysicalSlot(frameIndex);
			if (newPhys == 0xFFFFFFFFu) {
				break; // Pool temporarily exhausted; keep old resident slots intact until next frame
			}
			// Atomic swap-on-allocate: only evict/recycle the old slot once its replacement is ready.
			if (req.oldPhysSlot != 0xFFFFFFFFu) {
				m_dirtyChunks.push_back(TerrainDirtyChunkGPU{
					.physicalSlot = req.oldPhysSlot,
					.coordX = 0,
					.coordZ = 0,
					.lod = 0xFFFFFFFFu,
					.worldOriginXZ = glm::vec2(0.0f),
					.anchorXZ = cameraXZ
				});
				DeferFreePhysicalSlot(req.oldPhysSlot, frameIndex);
			}
			VirtualChunkSlot& slot = m_virtualTable[req.virtualId];
			slot.physicalSlot = newPhys;
			slot.coordX = req.worldCellX;
			slot.coordZ = req.worldCellZ;
			slot.lod = req.lod;
			slot.anchorXZ = cameraXZ;
			slot.resident = true;
			m_pageTableSlots[req.virtualId] = newPhys;
			m_pageTableDirty = true;

			m_dirtyChunks.push_back(TerrainDirtyChunkGPU{
				.physicalSlot = newPhys,
				.coordX = req.worldCellX,
				.coordZ = req.worldCellZ,
				.lod = req.lod,
				.worldOriginXZ = req.originXZ,
				.anchorXZ = cameraXZ
			});
			m_dirtyBlasSlots.push_back(newPhys);
		}

		// Prioritize visible + highest-drift chunks for curvature re-bake under per-frame budget.
		if (!driftCandidates.empty()) {
			std::sort(driftCandidates.begin(), driftCandidates.end(), [](const DriftCandidate& a, const DriftCandidate& b) {
				return a.priority > b.priority;
			});
			const std::size_t count = std::min<std::size_t>(driftCandidates.size(), kMaxDriftRebakesPerFrame);
			for (std::size_t i = 0; i < count; ++i) {
				const DriftCandidate& cand = driftCandidates[i];
				m_virtualTable[cand.virtualId].anchorXZ = cameraXZ;
				m_dirtyChunks.push_back(TerrainDirtyChunkGPU{
					.physicalSlot = cand.physicalSlot,
					.coordX = cand.worldCellX,
					.coordZ = cand.worldCellZ,
					.lod = cand.lod,
					.worldOriginXZ = cand.originXZ,
					.anchorXZ = cameraXZ
				});
				m_dirtyBlasSlots.push_back(cand.physicalSlot);
			}
		}

		if (!m_dirtyChunks.empty()) {
			m_dirtyChunkBufNode.SetData(m_dirtyChunks);
		}
		if (m_pageTableDirty && !m_pageTableSlots.empty()) {
			m_pageTableSlotBufNode.SetData(m_pageTableSlots);
			m_pageTableDirty = false;
		}
	}

	void TerrainManager::RegisterChunkBufferNodes(graph::Graph& frameGraph, graph::ResourceCatalog& catalog) {
		const std::size_t count = std::max<std::size_t>(1, m_dirtyChunks.size());
		catalog.Get<TerrainDirtyChunkBuffer>().byteSize = count * sizeof(TerrainDirtyChunkGPU);
		frameGraph.RegisterRef(m_dirtyChunkBufNode);

		catalog.Get<TerrainPageTableSlotBuffer>().byteSize =
			constants::Class::Terrain::ChunkManager::MaxVirtualChunks * sizeof(std::uint32_t);
		frameGraph.RegisterRef(m_pageTableSlotBufNode);
	}

} // namespace brassica
