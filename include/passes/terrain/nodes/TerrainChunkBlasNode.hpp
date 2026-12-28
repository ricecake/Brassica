#pragma once

#include <cstdint>
#include <vector>

#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "graph/Execution.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "graph/PhysicalResource.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/terrain/resources.hpp"
#include "passes/terrain/TerrainChunkAccelerationStructure.hpp"
#include "passes/terrain/TerrainManager.hpp"
#include "render/NodeLifecycle.hpp"
#include "ServiceLocator.hpp"

namespace brassica {

	// Rebuilds BLASes for newly generated or curvature-drifted terrain chunk slots
	// after TerrainChunkGenerateNode populates TerrainChunkPositionBuffer.
	struct TerrainChunkBlasNode : render::NodeRegistrar<TerrainChunkBlasNode> {
		vk::Device device{};

		void Init(const render::NodeServices& services) { device = services.device; }
		void Destroy(vk::Device) {}

		[[nodiscard]] static TerrainManager* QueryTerrainManager() {
			if (ServiceLocator::HasInstance() && ServiceLocator::Instance().Has<TerrainManager>()) {
				return ServiceLocator::Instance().Get<TerrainManager>().get();
			}
			return nullptr;
		}

		[[nodiscard]] static TerrainChunkAccelerationStructure* QueryTerrainAS() {
			if (ServiceLocator::HasInstance()
				&& ServiceLocator::Instance().Has<TerrainChunkAccelerationStructure>()) {
				return ServiceLocator::Instance().Get<TerrainChunkAccelerationStructure>().get();
			}
			return nullptr;
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			auto* terrainAS = QueryTerrainAS();
			r.Domain(graph::ExecutionDomain::Compute).Active(terrainAS != nullptr);
			r.Read<TerrainChunkPositionBuffer>();
		}

		void Execute(graph::NodeContext& ctx) {
			auto* terrainMgr = QueryTerrainManager();
			auto* terrainAS = QueryTerrainAS();
			if (!terrainMgr || !terrainAS) {
				return;
			}

			std::vector<std::uint32_t> dirtySlots = terrainMgr->ConsumeDirtyBlasSlots();
			if (dirtySlots.empty()) {
				return;
			}

			auto* physReg = dynamic_cast<graph::PhysicalResourceRegistry*>(ctx.resources);
			if (!physReg) {
				return;
			}
			auto posBuf = physReg->GetBuffer<TerrainChunkPositionBuffer>();
			if (!posBuf) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));

			vk::MemoryBarrier barrier{
				vk::AccessFlagBits::eShaderWrite,
				vk::AccessFlagBits::eAccelerationStructureReadKHR
			};
			vkCmd.pipelineBarrier(
				vk::PipelineStageFlagBits::eComputeShader,
				vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
				vk::DependencyFlags{},
				barrier,
				nullptr,
				nullptr
			);

			vk::BufferDeviceAddressInfo addrInfo{};
			addrInfo.setBuffer(posBuf->GetBuffer());
			const vk::DeviceAddress baseAddr = device.getBufferAddress(addrInfo);

			const std::uint32_t  vertsPerSide = terrainMgr->ChunkVertsPerSide();
			const vk::DeviceSize vertexElementStride = sizeof(glm::vec4);
			const vk::DeviceSize chunkStride = vk::DeviceSize(vertsPerSide) * vertsPerSide * vertexElementStride;

			terrainAS->BuildChunkBlases(vkCmd, baseAddr, chunkStride, vertexElementStride, dirtySlots);
		}
	};

	BRASSICA_REGISTER_NODE(TerrainChunkBlasNode);

} // namespace brassica
