#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

#include "spdlog/spdlog.h"
#include <glm/glm.hpp>

#include "graph/Execution.hpp"
#include "graph/Roles.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/foliage/IFoliageManager.hpp"
#include "passes/foliage/nodes/FoliageNode.hpp"
#include "passes/foliage/resources.hpp"
#include "passes/Roles.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "resources/core.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"
#include "VulkanCompat.hpp"

namespace brassica {

	struct FoliageBiomeTableRole {
		static void Setup(graph::SetupBuilder& r) {
			r.Read<FoliageBiomeTableTexture>();
		}

		template <typename PushT>
			requires requires(PushT& p) {
				{ p.foliageBiomeTableIndex } -> std::same_as<std::uint32_t&>;
			}
		static void Populate(graph::NodeContext& ctx, PushT& push) {
			push.foliageBiomeTableIndex = ctx.Index<FoliageBiomeTableTexture>();
		}
	};

	using FoliageRenderRoles =
		graph::RolePack<render::GBuffer4Role, HiZHistoryRole, TerrainSamplingRole, FoliageBiomeTableRole, BiomeReader>;

	struct FoliageGlobalParamsRole {
		template <typename NodeT>
			requires requires(NodeT& n) {
				{ n.push } -> std::same_as<FoliagePushConstants&>;
				{ n.enabled } -> std::same_as<bool&>;
			}
		static void SetFrameParams(const render::NodeFrameParams& p, NodeT& node) {
			node.push.windTime = p.time;
			node.push.gridParams.w = p.terrainGridParams.w;
			node.push.terrainNumLevels = p.terrainGridParams.x;
			node.push.waterLevel = p.waterLevel;

			if (!ServiceLocator::Instance().Has<IFoliageManager>()) {
				return;
			}

			auto mgr = ServiceLocator::Instance().Get<IFoliageManager>();
			auto props = mgr->GetGlobalProperties();

			node.push.lodBaseRange = props.lodBaseRange;
			node.push.lodScaleFactor = props.lodScaleFactor;
			node.push.baseTileSize = props.baseTileSize;
			node.push.flowerRatio = props.flowerRatio;
			node.push.fernRatio = props.fernRatio;
			node.push.rockRatio = props.rockRatio;
			node.push.seaweedRatio = props.seaweedRatio;
			node.push.bushRatio = props.bushRatio;
			node.push.treeRatio = props.treeRatio;
			node.push.lengthMultiplier = props.lengthMultiplier;
			node.push.widthMultiplier = props.widthMultiplier;
			node.push.densityMultiplier = props.densityMultiplier;
			node.push.windMultiplier = props.windMultiplier;
			node.push.rigidityMultiplier = props.rigidityMultiplier;
			node.push.baseScale = props.baseScale;

			const float maxHalfExtent = std::min(props.baseTileSize, 6.0f) *
					std::exp2(static_cast<float>(std::max(props.maxLODs, 1u) - 1u)) *
					static_cast<float>(props.tilesPerRow) * 0.5f;
			node.push.grassMaxExtent = std::min(maxHalfExtent, 1500.0f);


			node.push.gridParams.x = props.maxLODs;
			node.push.gridParams.y = props.tilesPerRow;
			node.push.gridParams.z = props.maxLODs * props.tilesPerRow * props.tilesPerRow;

			const std::uint32_t occBit = (props.enableOcclusionCulling != 0u) ? 1u : 0u;
			if constexpr (requires { NodeT::kSpec; }) {
				node.push.foliageFlags = occBit | (NodeT::kSpec.typeId << 1u);
				node.enabled = mgr->IsEnabled() && (props.*(NodeT::kSpec.ratio) > 0.001f) &&
					(props.densityMultiplier > 0.001f);
			} else {
				node.push.foliageFlags = occBit;
				node.enabled = mgr->IsEnabled();
			}
		}
	};
}; // namespace brassica