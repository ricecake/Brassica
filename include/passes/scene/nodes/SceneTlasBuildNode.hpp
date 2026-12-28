#pragma once

#include "vulkan/vulkan.hpp"

#include "graph/Execution.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "graph/PhysicalResource.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/model/DecorAccelerationStructure.hpp"
#include "passes/model/nodes/DecorTlasNode.hpp"
#include "passes/model/resources.hpp"
#include "passes/terrain/nodes/TerrainChunkTlasNode.hpp"
#include "render/NodeLifecycle.hpp"
#include "ServiceLocator.hpp"

namespace brassica {

	// Runs after both DecorTlasNode and TerrainChunkTlasNode populate their disjoint slices of
	// SceneTLASInstanceBuffer, issuing one barrier and one TLAS build for the unified scene.
	struct SceneTlasBuildNode : render::NodeRegistrar<SceneTlasBuildNode> {
		vk::Device device{};

		void Init(const render::NodeServices& services) { device = services.device; }
		void Destroy(vk::Device) {}

		[[nodiscard]] static DecorAccelerationStructure* QuerySceneAS() {
			if (ServiceLocator::HasInstance() && ServiceLocator::Instance().Has<DecorAccelerationStructure>()) {
				return ServiceLocator::Instance().Get<DecorAccelerationStructure>().get();
			}
			return nullptr;
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Compute);
			r.Read<SceneTLASInstanceBuffer>();
			r.Modify<DecorTLAS>();
			r.After<DecorTlasNode>();
			r.After<TerrainChunkTlasNode>();
		}

		void Execute(graph::NodeContext& ctx) {
			auto* sceneAS = QuerySceneAS();
			if (!sceneAS) {
				return;
			}

			auto* physReg = dynamic_cast<graph::PhysicalResourceRegistry*>(ctx.resources);
			if (!physReg) {
				return;
			}
			auto instBuf = physReg->GetBuffer<SceneTLASInstanceBuffer>();
			if (!instBuf) {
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
			addrInfo.setBuffer(instBuf->GetBuffer());
			sceneAS->BuildTLAS(vkCmd, device.getBufferAddress(addrInfo));
		}
	};

	BRASSICA_REGISTER_NODE(SceneTlasBuildNode);

} // namespace brassica
