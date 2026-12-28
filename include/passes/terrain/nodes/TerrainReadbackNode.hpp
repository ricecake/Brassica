#pragma once

#include <cstdint>

#include "vulkan/vulkan.hpp"

#include "constants.h"
#include "graph/Execution.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "graph/PhysicalResource.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/terrain/nodes/TerrainChunkManagerNode.hpp"
#include "passes/terrain/resources.hpp"
#include "passes/terrain/TerrainManager.hpp"
#include "render/NodeLifecycle.hpp"
#include "ServiceLocator.hpp"

namespace brassica {

	// Async GPU -> CPU readback of the LOD-0 terrain chunk containing the camera.
	// Copies directly from the SoA SSBOs (TerrainChunkPositionBuffer + TerrainChunkAttributeBuffer)
	// into TerrainReadbackStaging (only ~13.9 KB per 17x17 chunk) with no image layout transitions.
	struct TerrainReadbackNode: render::NodeRegistrar<TerrainReadbackNode> {
		graph::PhysicalResourceRegistry* physicalRegistry = nullptr;
		TerrainManager*                  terrainManager = nullptr;
		TerrainReadbackRegion            planned{};
		bool                             active = false;

		void Init(const render::NodeServices& services) { physicalRegistry = services.physicalRegistry; }
		void Destroy(vk::Device) {}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Transfer);

			if (ServiceLocator::HasInstance() && ServiceLocator::Instance().Has<TerrainManager>()) {
				terrainManager = ServiceLocator::Instance().Get<TerrainManager>().get();
			}

			active = false;
			if (terrainManager && terrainManager->HasPendingReadback() && physicalRegistry) {
				auto posBuf = physicalRegistry->GetBuffer<TerrainChunkPositionBuffer>();
				auto attrBuf = physicalRegistry->GetBuffer<TerrainChunkAttributeBuffer>();
				if (posBuf && attrBuf) {
					planned = terrainManager->GetPendingReadback();
					active = (planned.physicalSlot != 0xFFFFFFFFu);
				}
			}
			r.Active(active);

			r.Read<TerrainChunkPositionBuffer>();
			r.Read<TerrainChunkAttributeBuffer>();
			r.Modify<TerrainReadbackStaging>();
			r.After<TerrainChunkGenerateNode>();
		}

		void Execute(graph::NodeContext& ctx) {
			if (!terrainManager || !physicalRegistry || planned.physicalSlot == 0xFFFFFFFFu) {
				return;
			}
			auto posBuf = physicalRegistry->GetBuffer<TerrainChunkPositionBuffer>();
			auto attrBuf = physicalRegistry->GetBuffer<TerrainChunkAttributeBuffer>();
			auto dstBuf = physicalRegistry->GetBuffer<TerrainReadbackStaging>();
			if (!posBuf || !attrBuf || !dstBuf) {
				return;
			}

			const std::uint32_t vertsPerChunk = planned.vertsPerSide * planned.vertsPerSide;
			const vk::DeviceSize posBytes = vk::DeviceSize(vertsPerChunk) * sizeof(glm::vec4);
			const vk::DeviceSize attrBytes = vk::DeviceSize(vertsPerChunk) * sizeof(TerrainChunkAttributeGPU);
			if (posBytes + attrBytes > TerrainManager::kReadbackStagingBytes) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));

			const vk::BufferCopy posCopy{
				vk::DeviceSize(planned.posByteOffset),
				0,
				posBytes
			};
			vkCmd.copyBuffer(posBuf->GetBuffer(), dstBuf->GetBuffer(), posCopy);

			const vk::BufferCopy attrCopy{
				vk::DeviceSize(planned.attrByteOffset),
				posBytes,
				attrBytes
			};
			vkCmd.copyBuffer(attrBuf->GetBuffer(), dstBuf->GetBuffer(), attrCopy);

			// Make the copy writes visible to TerrainManager::PollReadbackData's CPU read.
			vk::BufferMemoryBarrier2 toHostRead{
				vk::PipelineStageFlagBits2::eAllTransfer,
				vk::AccessFlagBits2::eTransferWrite,
				vk::PipelineStageFlagBits2::eHost,
				vk::AccessFlagBits2::eHostRead,
				VK_QUEUE_FAMILY_IGNORED,
				VK_QUEUE_FAMILY_IGNORED,
				dstBuf->GetBuffer(),
				0,
				VK_WHOLE_SIZE,
			};
			vk::DependencyInfo dep{};
			dep.setBufferMemoryBarriers(toHostRead);
			vkCmd.pipelineBarrier2(dep);
			dstBuf->SetLastStageAccess(vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead);

			terrainManager->MarkReadbackSubmitted(ctx.placedQueue);
		}
	};

	BRASSICA_REGISTER_NODE(TerrainReadbackNode);

} // namespace brassica
