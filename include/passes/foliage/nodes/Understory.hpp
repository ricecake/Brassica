#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

#include "spdlog/spdlog.h"
#include <glm/glm.hpp>

#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/foliage/IFoliageManager.hpp"
#include "passes/foliage/nodes/FoliageNode.hpp"
#include "passes/foliage/resources.hpp"
#include "passes/foliage/roles.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "resources.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"
#include "VulkanCompat.hpp"

namespace brassica {
	struct UnderstorySpec {
		std::uint32_t typeId;
		float GlobalGrassProperties::* ratio;
		render::FixedString<64>        meshShader;
	};

	template <UnderstorySpec Spec>
	struct UnderstoryNode: render::NodeRegistrar<UnderstoryNode<Spec>> {
		static constexpr UnderstorySpec kSpec = Spec;

		using Roles = graph::RolePack<FoliageRenderRoles, FoliageGlobalParamsRole>;

		static constexpr render::GraphicsPipelineState kPipelineState{
			.cullMode = vk::CullModeFlagBits::eNone,
			.depthTest = true,
			.depthWrite = true,
			.depthCompareOp = vk::CompareOp::eGreater,
			.enableShadingRate = false,
		};

		render::NodeServices services{};
		render::ShaderSet<
			render::ShaderStage<TaskShader, "shaders/understory.task">,
			render::ShaderStage<MeshShader, Spec.meshShader>,
			render::ShaderStage<FragmentShader, "shaders/foliage.frag">>
			shaders{};

		FoliagePushConstants push{};
		bool                 enabled{true};

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Graphics).Active(enabled);
		}

		void Execute(graph::NodeContext& ctx) {
			auto resolved = render::BindGraphics(
				ctx,
				*services.pipelineLibrary,
				shaders,
				kPipelineState,
				*this,
				vk::ShaderStageFlagBits::eTaskEXT | vk::ShaderStageFlagBits::eMeshEXT
			);
			if (!resolved.pipeline) {
				return;
			}

			const std::uint32_t activeLODs = std::min(push.gridParams.x, 6u);
			const std::uint32_t activeTiles = activeLODs * push.gridParams.y * push.gridParams.y;
			const std::uint32_t taskGroups = ((activeTiles * 4u) + 31u) / 32u;

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			if (services.dispatchLoader && services.dispatchLoader->vkCmdDrawMeshTasksEXT && taskGroups > 0u) {
				vkCmd.drawMeshTasksEXT(taskGroups, 1, 1, *services.dispatchLoader);
			}
		}
	};

	using FernNode = UnderstoryNode<{1u, &GlobalGrassProperties::fernRatio, "shaders/fern.mesh"}>;
	using FlowerNode = UnderstoryNode<{2u, &GlobalGrassProperties::flowerRatio, "shaders/flower.mesh"}>;

	BRASSICA_REGISTER_NODE(FernNode);
	BRASSICA_REGISTER_NODE(FlowerNode);

}; // namespace brassica