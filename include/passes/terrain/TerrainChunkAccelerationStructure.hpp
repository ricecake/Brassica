#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "graph/Graph.hpp"
#include "graph/Node.hpp"
#include "graph/ResourceCatalog.hpp"
#include "passes/RenderPhases.hpp"
#include "passes/terrain/resources.hpp"
#include "vk_mem_alloc.h"
#include "VulkanCompat.hpp"

namespace brassica {

	// Manages one triangle BLAS per physical terrain chunk slot. All chunks share a single static
	// grid index buffer; vertex positions are read directly via device address from
	// TerrainChunkPositionBuffer at (baseAddress + slotIndex * vertsPerChunk * 16).
	//
	// All pool BLAS handles are created up-front with fixed sizes, so the GPU table of (lo, hi)
	// BLAS device addresses is immutable and uploaded once. A multi-slot scratch ring lets
	// BuildChunkBlases batch builds with far fewer pipeline barriers than a single scratch buffer.
	class TerrainChunkAccelerationStructure {
	public:
		TerrainChunkAccelerationStructure() = default;
		~TerrainChunkAccelerationStructure() { Destroy(); }

		TerrainChunkAccelerationStructure(const TerrainChunkAccelerationStructure&) = delete;
		TerrainChunkAccelerationStructure& operator=(const TerrainChunkAccelerationStructure&) = delete;

		void Init(
			vk::Device                     device,
			VmaAllocator                   allocator,
			const DispatchLoaderDynamic*   dls,
			std::span<const std::uint32_t> concurrentFamilies,
			std::uint32_t                  chunkCapacity,
			std::uint32_t                  vertsPerSide
		) {
			m_device = device;
			m_allocator = allocator;
			m_dls = dls;
			m_concurrentFamilies.assign(concurrentFamilies.begin(), concurrentFamilies.end());
			m_chunkCapacity = chunkCapacity;
			m_vertsPerSide = vertsPerSide;

			m_slots.resize(m_chunkCapacity);
			m_blasAddressesForGpu.assign(m_chunkCapacity, glm::uvec2(0u, 0u));

			CreateSharedIndexBuffer();
			AllocateBlasPool();

			// BLAS addresses are immutable for the lifetime of the pool; upload once.
			m_blasAddressBufNode.SetData(m_blasAddressesForGpu);
		}

		void Destroy() {
			if (!m_device) {
				return;
			}
			for (auto& slot : m_slots) {
				if (slot.blas) {
					m_device.destroyAccelerationStructureKHR(slot.blas, nullptr, *m_dls);
					slot.blas = nullptr;
				}
				DestroyBuffer(slot.blasBuffer);
				slot.blasAddress = 0;
			}
			m_slots.clear();
			DestroyBuffer(m_sharedIndexBuffer);
			DestroyBuffer(m_scratchRingBuffer);
			m_device = nullptr;
		}

		// Rebuilds BLASes in-place for the listed physical chunk slots using a multi-slot scratch ring.
		// TerrainChunkPositionBuffer must already be transitioned to eAccelerationStructureReadKHR.
		void BuildChunkBlases(
			vk::CommandBuffer              cmd,
			vk::DeviceAddress              chunkPosBufferBase,
			vk::DeviceSize                 chunkPosBufferStride,
			vk::DeviceSize                 vertexElementStride,
			std::span<const std::uint32_t> dirtySlots
		) {
			if (dirtySlots.empty() || !chunkPosBufferBase || m_scratchRingSlots == 0u) {
				return;
			}

			const std::uint32_t vertsPerChunk = m_vertsPerSide * m_vertsPerSide;
			const std::uint32_t primitiveCount = (m_vertsPerSide - 1u) * (m_vertsPerSide - 1u) * 2u;

			std::vector<vk::AccelerationStructureGeometryKHR>       geometries;
			std::vector<vk::AccelerationStructureBuildGeometryInfoKHR> buildInfos;
			std::vector<vk::AccelerationStructureBuildRangeInfoKHR> ranges;
			std::vector<const vk::AccelerationStructureBuildRangeInfoKHR*> rangePtrs;

			const std::size_t batchCap = m_scratchRingSlots;
			geometries.reserve(batchCap);
			buildInfos.reserve(batchCap);
			ranges.reserve(batchCap);
			rangePtrs.reserve(batchCap);

			std::size_t cursor = 0;
			bool firstBatch = true;
			while (cursor < dirtySlots.size()) {
				geometries.clear();
				buildInfos.clear();
				ranges.clear();
				rangePtrs.clear();

				std::uint32_t scratchSlot = 0;
				while (cursor < dirtySlots.size() && scratchSlot < m_scratchRingSlots) {
					const std::uint32_t slot = dirtySlots[cursor++];
					if (slot >= m_chunkCapacity) {
						continue;
					}

					vk::AccelerationStructureGeometryTrianglesDataKHR triangles{};
					triangles.setVertexFormat(vk::Format::eR32G32B32Sfloat);
					triangles.setVertexData(chunkPosBufferBase + vk::DeviceSize(slot) * chunkPosBufferStride);
					triangles.setVertexStride(vertexElementStride);
					triangles.setMaxVertex(vertsPerChunk - 1u);
					triangles.setIndexType(vk::IndexType::eUint32);
					triangles.setIndexData(m_sharedIndexBuffer.deviceAddress);

					vk::AccelerationStructureGeometryDataKHR geomData{};
					geomData.setTriangles(triangles);

					vk::AccelerationStructureGeometryKHR geometry{};
					geometry.setGeometryType(vk::GeometryTypeKHR::eTriangles);
					geometry.setFlags(vk::GeometryFlagBitsKHR::eOpaque);
					geometry.setGeometry(geomData);
					geometries.push_back(geometry);

					vk::AccelerationStructureBuildRangeInfoKHR range{};
					range.setPrimitiveCount(primitiveCount);
					range.setPrimitiveOffset(0);
					range.setFirstVertex(0);
					range.setTransformOffset(0);
					ranges.push_back(range);

					vk::AccelerationStructureBuildGeometryInfoKHR buildInfo{};
					buildInfo.setType(vk::AccelerationStructureTypeKHR::eBottomLevel);
					buildInfo.setFlags(vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace);
					buildInfo.setMode(vk::BuildAccelerationStructureModeKHR::eBuild);
					buildInfo.setDstAccelerationStructure(m_slots[slot].blas);
					buildInfo.setScratchData(
						m_scratchRingBuffer.deviceAddress + vk::DeviceSize(scratchSlot) * m_scratchSlotStride
					);
					buildInfos.push_back(buildInfo);

					++scratchSlot;
				}

				if (buildInfos.empty()) {
					break;
				}

				if (!firstBatch) {
					vk::MemoryBarrier scratchBarrier{
						vk::AccessFlagBits::eAccelerationStructureWriteKHR,
						vk::AccessFlagBits::eAccelerationStructureReadKHR
							| vk::AccessFlagBits::eAccelerationStructureWriteKHR
					};
					cmd.pipelineBarrier(
						vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
						vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
						vk::DependencyFlags{},
						scratchBarrier,
						nullptr,
						nullptr
					);
				}
				firstBatch = false;

				for (std::size_t i = 0; i < buildInfos.size(); ++i) {
					buildInfos[i].setGeometries(geometries[i]);
					rangePtrs.push_back(&ranges[i]);
				}

				cmd.buildAccelerationStructuresKHR(
					static_cast<std::uint32_t>(buildInfos.size()),
					buildInfos.data(),
					rangePtrs.data(),
					*m_dls
				);
			}
		}

		void RegisterBufferNode(graph::Graph& frameGraph, graph::ResourceCatalog& catalog) {
			catalog.Get<TerrainChunkBlasAddressBuffer>().byteSize =
				m_blasAddressesForGpu.size() * sizeof(glm::uvec2);
			frameGraph.RegisterRef(m_blasAddressBufNode);
		}

		[[nodiscard]] std::uint32_t Capacity() const { return m_chunkCapacity; }

	private:
		static constexpr std::uint32_t kScratchRingCount = 16u;

		struct BufferResource {
			vk::Buffer        buffer{nullptr};
			VmaAllocation     allocation{VK_NULL_HANDLE};
			vk::DeviceAddress deviceAddress{0};
			void*             mapped{nullptr};
		};

		struct ChunkSlotEntry {
			vk::AccelerationStructureKHR blas{nullptr};
			BufferResource               blasBuffer;
			vk::DeviceAddress            blasAddress{0};
		};

		static vk::DeviceSize AlignUp(vk::DeviceSize value, vk::DeviceSize alignment) {
			return alignment > 0 ? (value + alignment - 1u) & ~(alignment - 1u) : value;
		}

		void CreateSharedIndexBuffer() {
			const std::uint32_t quadsPerSide = m_vertsPerSide - 1u;
			std::vector<std::uint32_t> indices;
			indices.reserve(quadsPerSide * quadsPerSide * 6u);

			for (std::uint32_t z = 0; z < quadsPerSide; ++z) {
				for (std::uint32_t x = 0; x < quadsPerSide; ++x) {
					const std::uint32_t i0 = z * m_vertsPerSide + x;
					const std::uint32_t i1 = i0 + 1u;
					const std::uint32_t i2 = i0 + m_vertsPerSide;
					const std::uint32_t i3 = i2 + 1u;

					indices.push_back(i0);
					indices.push_back(i2);
					indices.push_back(i1);

					indices.push_back(i1);
					indices.push_back(i2);
					indices.push_back(i3);
				}
			}

			const vk::DeviceSize byteSize = indices.size() * sizeof(std::uint32_t);
			void* dst = CreateBuffer(
				byteSize,
				vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR
					| vk::BufferUsageFlagBits::eShaderDeviceAddress,
				m_sharedIndexBuffer,
				true
			);
			if (dst) {
				std::memcpy(dst, indices.data(), static_cast<std::size_t>(byteSize));
			}
		}

		void AllocateBlasPool() {
			const std::uint32_t vertsPerChunk = m_vertsPerSide * m_vertsPerSide;
			const std::uint32_t primitiveCount = (m_vertsPerSide - 1u) * (m_vertsPerSide - 1u) * 2u;

			vk::AccelerationStructureGeometryTrianglesDataKHR triangles{};
			triangles.setVertexFormat(vk::Format::eR32G32B32Sfloat);
			triangles.setVertexStride(sizeof(glm::vec4)); // Matches TerrainChunkPositionBuffer (16B/vert)
			triangles.setMaxVertex(vertsPerChunk - 1u);
			triangles.setIndexType(vk::IndexType::eUint32);
			triangles.setIndexData(m_sharedIndexBuffer.deviceAddress);

			vk::AccelerationStructureGeometryDataKHR geomData{};
			geomData.setTriangles(triangles);

			vk::AccelerationStructureGeometryKHR geometry{};
			geometry.setGeometryType(vk::GeometryTypeKHR::eTriangles);
			geometry.setFlags(vk::GeometryFlagBitsKHR::eOpaque);
			geometry.setGeometry(geomData);

			vk::AccelerationStructureBuildGeometryInfoKHR sizeQueryInfo{};
			sizeQueryInfo.setType(vk::AccelerationStructureTypeKHR::eBottomLevel);
			sizeQueryInfo.setFlags(vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace);
			sizeQueryInfo.setMode(vk::BuildAccelerationStructureModeKHR::eBuild);
			sizeQueryInfo.setGeometries(geometry);

			vk::AccelerationStructureBuildSizesInfoKHR sizes{};
			m_device.getAccelerationStructureBuildSizesKHR(
				vk::AccelerationStructureBuildTypeKHR::eDevice,
				&sizeQueryInfo,
				&primitiveCount,
				&sizes,
				*m_dls
			);

			// Align each scratch slot to 256 bytes (covers typical minAccelerationStructureScratchOffsetAlignment)
			m_scratchRingSlots = kScratchRingCount;
			m_scratchSlotStride = AlignUp(sizes.buildScratchSize, 256u);

			CreateBuffer(
				m_scratchSlotStride * vk::DeviceSize(m_scratchRingSlots),
				vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
				m_scratchRingBuffer,
				false
			);

			for (std::uint32_t i = 0; i < m_chunkCapacity; ++i) {
				CreateBuffer(
					sizes.accelerationStructureSize,
					vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR
						| vk::BufferUsageFlagBits::eShaderDeviceAddress,
					m_slots[i].blasBuffer,
					false
				);

				vk::AccelerationStructureCreateInfoKHR createInfo{};
				createInfo.setBuffer(m_slots[i].blasBuffer.buffer);
				createInfo.setSize(sizes.accelerationStructureSize);
				createInfo.setType(vk::AccelerationStructureTypeKHR::eBottomLevel);

				m_slots[i].blas = m_device.createAccelerationStructureKHR(createInfo, nullptr, *m_dls);

				vk::AccelerationStructureDeviceAddressInfoKHR addrInfo{};
				addrInfo.setAccelerationStructure(m_slots[i].blas);
				m_slots[i].blasAddress = m_device.getAccelerationStructureAddressKHR(addrInfo, *m_dls);

				const std::uint64_t addr = static_cast<std::uint64_t>(m_slots[i].blasAddress);
				m_blasAddressesForGpu[i] = glm::uvec2(
					static_cast<std::uint32_t>(addr & 0xFFFFFFFFull),
					static_cast<std::uint32_t>(addr >> 32ull)
				);
			}
		}

		void* CreateBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage, BufferResource& res, bool hostMapped) {
			VkBufferCreateInfo bufInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
			bufInfo.size = size;
			bufInfo.usage = static_cast<VkBufferUsageFlags>(usage);
			if (m_concurrentFamilies.size() > 1) {
				bufInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
				bufInfo.queueFamilyIndexCount = static_cast<std::uint32_t>(m_concurrentFamilies.size());
				bufInfo.pQueueFamilyIndices = m_concurrentFamilies.data();
			}

			VmaAllocationCreateInfo allocInfo{};
			allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
			if (hostMapped) {
				allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
					| VMA_ALLOCATION_CREATE_MAPPED_BIT;
			}

			VkBuffer          rawBuf = VK_NULL_HANDLE;
			VmaAllocationInfo outInfo{};
			if (vmaCreateBuffer(m_allocator, &bufInfo, &allocInfo, &rawBuf, &res.allocation, &outInfo) != VK_SUCCESS) {
				return nullptr;
			}
			res.buffer = rawBuf;
			res.mapped = outInfo.pMappedData;

			if (usage & vk::BufferUsageFlagBits::eShaderDeviceAddress) {
				vk::BufferDeviceAddressInfo addrInfo{};
				addrInfo.setBuffer(res.buffer);
				res.deviceAddress = m_device.getBufferAddress(addrInfo);
			}
			return res.mapped;
		}

		void DestroyBuffer(BufferResource& res) {
			if (res.buffer && res.allocation) {
				vmaDestroyBuffer(m_allocator, res.buffer, res.allocation);
			}
			res = BufferResource{};
		}

		vk::Device                   m_device{nullptr};
		VmaAllocator                 m_allocator{VK_NULL_HANDLE};
		const DispatchLoaderDynamic* m_dls{nullptr};
		std::vector<std::uint32_t>   m_concurrentFamilies;

		std::uint32_t                m_chunkCapacity{0};
		std::uint32_t                m_vertsPerSide{0};
		std::uint32_t                m_scratchRingSlots{0};
		vk::DeviceSize               m_scratchSlotStride{0};

		BufferResource               m_sharedIndexBuffer;
		BufferResource               m_scratchRingBuffer;
		std::vector<ChunkSlotEntry>  m_slots;

		std::vector<glm::uvec2>      m_blasAddressesForGpu;
		graph::PredefinedBufferNode<TerrainChunkBlasAddressBuffer, glm::uvec2, SubPhase::Prepare>
			m_blasAddressBufNode;
	};

} // namespace brassica
