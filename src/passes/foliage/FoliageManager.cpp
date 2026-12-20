#include "passes/foliage/FoliageManager.hpp"

#include <algorithm>
#include <array>
#include <span>

#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "graph/Graph.hpp"

namespace brassica {

	FoliageManager::FoliageManager() {
		m_state = FoliageState{};
		PopulateDefaults();
		SyncTableNode();
	}

	bool FoliageManager::IsEnabled() const {
		return m_state.enabled;
	}

	void FoliageManager::SetEnabled(bool enabled) {
		m_state.enabled = enabled;
	}

	const GrassProperties& FoliageManager::GetBiomeProperties(uint32_t biomeIdx) const {
		uint32_t idx = std::min(biomeIdx, static_cast<uint32_t>(m_biomeProps.size() - 1));
		return m_biomeProps[idx];
	}

	void FoliageManager::SetBiomeProperties(uint32_t biomeIdx, const GrassProperties& props) {
		if (biomeIdx < m_biomeProps.size()) {
			m_biomeProps[biomeIdx] = props;
			SyncTableNode();
		}
	}

	GlobalGrassProperties FoliageManager::GetGlobalProperties() const {
		return GlobalGrassProperties{
			.lengthMultiplier = m_state.lengthMultiplier,
			.widthMultiplier = m_state.widthMultiplier,
			.densityMultiplier = m_state.densityMultiplier,
			.rigidityMultiplier = m_state.rigidityMultiplier,
			.windMultiplier = m_state.windMultiplier,
			.enabled = m_state.enabled ? 1u : 0u,
			.lodScaleFactor = m_state.lodScaleFactor,
			.lodBaseRange = m_state.lodBaseRange,
			.baseScale = m_state.baseScale,
			.flowerRatio = m_state.flowerRatio,
			.fernRatio = m_state.fernRatio,
			.rockRatio = m_state.rockRatio,
			.seaweedRatio = m_state.seaweedRatio,
			.bushRatio = m_state.bushRatio,
			.treeRatio = m_state.treeRatio,
			.baseTileSize = m_state.baseTileSize,
			.maxLODs = m_state.maxLODs,
			.tilesPerRow = m_state.tilesPerRow,
			.enableOcclusionCulling = m_state.enableOcclusionCulling ? 1u : 0u
		};
	}

	void FoliageManager::SetGlobalProperties(const GlobalGrassProperties& props) {
		m_state.lengthMultiplier = props.lengthMultiplier;
		m_state.widthMultiplier = props.widthMultiplier;
		m_state.densityMultiplier = props.densityMultiplier;
		m_state.rigidityMultiplier = props.rigidityMultiplier;
		m_state.windMultiplier = props.windMultiplier;
		m_state.enabled = (props.enabled != 0);
		m_state.lodScaleFactor = props.lodScaleFactor;
		m_state.lodBaseRange = props.lodBaseRange;
		m_state.baseScale = props.baseScale;
		m_state.flowerRatio = props.flowerRatio;
		m_state.fernRatio = props.fernRatio;
		m_state.rockRatio = props.rockRatio;
		m_state.seaweedRatio = props.seaweedRatio;
		m_state.bushRatio = props.bushRatio;
		m_state.treeRatio = props.treeRatio;
		m_state.baseTileSize = props.baseTileSize;
		m_state.maxLODs = props.maxLODs;
		m_state.tilesPerRow = props.tilesPerRow;
		m_state.enableOcclusionCulling = (props.enableOcclusionCulling != 0);
	}

	FoliageState FoliageManager::GetState() const {
		return m_state;
	}

	void FoliageManager::SetState(const FoliageState& state) {
		m_state = state;
	}

	void FoliageManager::PopulateDefaults() {
		// Indexed by shaders/helpers/whittaker.glsl (0..15)
		m_biomeProps[0] = GrassProperties{
			// Ice / Glacier / Snow
			.colorTop = {0.80f, 0.85f, 0.80f, 1.0f},
			.colorBottom = {0.55f, 0.60f, 0.55f, 1.0f},
			.height = 0.30f,
			.width = 0.04f,
			.rigidity = 0.70f,
			.heightVariance = 0.20f,
			.widthVariance = 0.05f,
			.density = 0.10f,
			.colorVariability = 0.10f,
			.windInfluence = 0.60f,
			.enabled = 1u,
			.flowerRatio = 0.00f,
			.fernRatio = 0.00f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[1] = GrassProperties{
			// Tundra
			.colorTop = {0.45f, 0.48f, 0.30f, 1.0f},
			.colorBottom = {0.20f, 0.22f, 0.12f, 1.0f},
			.height = 0.35f,
			.width = 0.05f,
			.rigidity = 0.60f,
			.heightVariance = 0.30f,
			.widthVariance = 0.10f,
			.density = 0.45f,
			.colorVariability = 0.20f,
			.windInfluence = 0.90f,
			.enabled = 1u,
			.flowerRatio = 0.12f,
			.fernRatio = 0.02f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[2] = GrassProperties{
			// Taiga / Boreal Forest
			.colorTop = {0.18f, 0.40f, 0.18f, 1.0f},
			.colorBottom = {0.07f, 0.20f, 0.08f, 1.0f},
			.height = 0.80f,
			.width = 0.08f,
			.rigidity = 0.55f,
			.heightVariance = 0.30f,
			.widthVariance = 0.08f,
			.density = 0.85f,
			.colorVariability = 0.20f,
			.windInfluence = 0.80f,
			.enabled = 1u,
			.flowerRatio = 0.18f,
			.fernRatio = 0.35f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[3] = GrassProperties{
			// Cold Desert / Temperate Grassland
			.colorTop = {0.62f, 0.58f, 0.32f, 1.0f},
			.colorBottom = {0.30f, 0.26f, 0.12f, 1.0f},
			.height = 0.70f,
			.width = 0.07f,
			.rigidity = 0.50f,
			.heightVariance = 0.35f,
			.widthVariance = 0.10f,
			.density = 0.75f,
			.colorVariability = 0.25f,
			.windInfluence = 1.10f,
			.enabled = 1u,
			.flowerRatio = 0.65f,
			.fernRatio = 0.05f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[4] = GrassProperties{
			// Temperate Woodland / Shrubland
			.colorTop = {0.32f, 0.52f, 0.20f, 1.0f},
			.colorBottom = {0.12f, 0.28f, 0.08f, 1.0f},
			.height = 0.90f,
			.width = 0.09f,
			.rigidity = 0.50f,
			.heightVariance = 0.30f,
			.widthVariance = 0.10f,
			.density = 1.00f,
			.colorVariability = 0.20f,
			.windInfluence = 1.00f,
			.enabled = 1u,
			.flowerRatio = 0.60f,
			.fernRatio = 0.25f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[5] = GrassProperties{
			// Temperate Deciduous Forest
			.colorTop = {0.22f, 0.55f, 0.18f, 1.0f},
			.colorBottom = {0.08f, 0.30f, 0.06f, 1.0f},
			.height = 1.10f,
			.width = 0.10f,
			.rigidity = 0.45f,
			.heightVariance = 0.30f,
			.widthVariance = 0.10f,
			.density = 1.10f,
			.colorVariability = 0.20f,
			.windInfluence = 1.00f,
			.enabled = 1u,
			.flowerRatio = 0.55f,
			.fernRatio = 0.45f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[6] = GrassProperties{
			// Temperate Rainforest
			.colorTop = {0.10f, 0.48f, 0.14f, 1.0f},
			.colorBottom = {0.04f, 0.26f, 0.08f, 1.0f},
			.height = 1.30f,
			.width = 0.11f,
			.rigidity = 0.40f,
			.heightVariance = 0.35f,
			.widthVariance = 0.12f,
			.density = 1.25f,
			.colorVariability = 0.15f,
			.windInfluence = 0.70f,
			.enabled = 1u,
			.flowerRatio = 0.35f,
			.fernRatio = 1.00f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[7] = GrassProperties{
			// Subtropical Desert
			.colorTop = {0.72f, 0.60f, 0.35f, 1.0f},
			.colorBottom = {0.40f, 0.32f, 0.16f, 1.0f},
			.height = 0.40f,
			.width = 0.05f,
			.rigidity = 0.65f,
			.heightVariance = 0.40f,
			.widthVariance = 0.10f,
			.density = 0.18f,
			.colorVariability = 0.30f,
			.windInfluence = 1.20f,
			.enabled = 1u,
			.flowerRatio = 0.06f,
			.fernRatio = 0.00f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[8] = GrassProperties{
			// Savanna / Tropical Seasonal Forest
			.colorTop = {0.58f, 0.56f, 0.22f, 1.0f},
			.colorBottom = {0.28f, 0.28f, 0.10f, 1.0f},
			.height = 1.00f,
			.width = 0.09f,
			.rigidity = 0.45f,
			.heightVariance = 0.35f,
			.widthVariance = 0.10f,
			.density = 0.80f,
			.colorVariability = 0.25f,
			.windInfluence = 1.10f,
			.enabled = 1u,
			.flowerRatio = 0.42f,
			.fernRatio = 0.06f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[9] = GrassProperties{
			// Tropical Rainforest
			.colorTop = {0.08f, 0.46f, 0.12f, 1.0f},
			.colorBottom = {0.03f, 0.24f, 0.06f, 1.0f},
			.height = 1.40f,
			.width = 0.12f,
			.rigidity = 0.35f,
			.heightVariance = 0.40f,
			.widthVariance = 0.15f,
			.density = 1.35f,
			.colorVariability = 0.15f,
			.windInfluence = 0.60f,
			.enabled = 1u,
			.flowerRatio = 0.48f,
			.fernRatio = 0.95f,
			.seaweedRatio = 0.00f,
		};
		m_biomeProps[10] = GrassProperties{
			// Coastal Beach / Rocky Shore
			.colorTop = {0.76f, 0.70f, 0.54f, 1.0f},
			.colorBottom = {0.48f, 0.44f, 0.34f, 1.0f},
			.height = 0.55f,
			.width = 0.07f,
			.rigidity = 0.58f,
			.heightVariance = 0.40f,
			.widthVariance = 0.10f,
			.density = 0.25f,
			.colorVariability = 0.20f,
			.windInfluence = 1.25f,
			.enabled = 1u,
			.flowerRatio = 0.14f,
			.fernRatio = 0.02f,
			.seaweedRatio = 0.05f,
		};
		m_biomeProps[11] = GrassProperties{
			// Wetland / Marsh / Swamp
			.colorTop = {0.26f, 0.44f, 0.16f, 1.0f},
			.colorBottom = {0.10f, 0.22f, 0.08f, 1.0f},
			.height = 1.20f,
			.width = 0.10f,
			.rigidity = 0.42f,
			.heightVariance = 0.35f,
			.widthVariance = 0.10f,
			.density = 1.05f,
			.colorVariability = 0.18f,
			.windInfluence = 0.95f,
			.enabled = 1u,
			.flowerRatio = 0.55f,
			.fernRatio = 0.75f,
			.seaweedRatio = 0.22f,
		};
		m_biomeProps[12] = GrassProperties{
			// Freshwater Shallows / Pond / Riverbed
			.colorTop = {0.14f, 0.40f, 0.22f, 1.0f},
			.colorBottom = {0.06f, 0.18f, 0.10f, 1.0f},
			.height = 0.95f,
			.width = 0.09f,
			.rigidity = 0.30f,
			.heightVariance = 0.35f,
			.widthVariance = 0.10f,
			.density = 0.42f,
			.colorVariability = 0.18f,
			.windInfluence = 0.50f,
			.enabled = 1u,
			.flowerRatio = 0.30f,
			.fernRatio = 0.22f,
			.seaweedRatio = 0.32f,
		};
		m_biomeProps[13] = GrassProperties{
			// Estuary / Seagrass Meadow
			.colorTop = {0.10f, 0.34f, 0.20f, 1.0f},
			.colorBottom = {0.05f, 0.16f, 0.11f, 1.0f},
			.height = 1.00f,
			.width = 0.10f,
			.rigidity = 0.25f,
			.heightVariance = 0.35f,
			.widthVariance = 0.12f,
			.density = 0.45f,
			.colorVariability = 0.15f,
			.windInfluence = 0.45f,
			.enabled = 1u,
			.flowerRatio = 0.00f,
			.fernRatio = 0.00f,
			.seaweedRatio = 0.55f,
		};
		m_biomeProps[14] = GrassProperties{
			// Kelp Forest
			.colorTop = {0.18f, 0.30f, 0.12f, 1.0f},
			.colorBottom = {0.04f, 0.14f, 0.10f, 1.0f},
			.height = 1.15f,
			.width = 0.11f,
			.rigidity = 0.20f,
			.heightVariance = 0.40f,
			.widthVariance = 0.12f,
			.density = 0.38f,
			.colorVariability = 0.18f,
			.windInfluence = 0.40f,
			.enabled = 1u,
			.flowerRatio = 0.00f,
			.fernRatio = 0.00f,
			.seaweedRatio = 0.65f,
		};
		m_biomeProps[15] = GrassProperties{
			// Deep / Polar Ocean
			.colorTop = {0.06f, 0.14f, 0.22f, 1.0f},
			.colorBottom = {0.02f, 0.05f, 0.10f, 1.0f},
			.height = 0.60f,
			.width = 0.08f,
			.rigidity = 0.20f,
			.heightVariance = 0.30f,
			.widthVariance = 0.10f,
			.density = 0.05f,
			.colorVariability = 0.10f,
			.windInfluence = 0.35f,
			.enabled = 0u,
			.flowerRatio = 0.00f,
			.fernRatio = 0.00f,
			.seaweedRatio = 0.04f,
		};
	}

	void FoliageManager::RegisterTableNode(graph::Graph& frameGraph) {
		frameGraph.RegisterRef(m_biomeTableNode);
	}

	void FoliageManager::SyncTableNode() {
		// 5 texels wide x kFoliageBiomeCount (16) rows, RGBA32F
		constexpr std::uint32_t                                     kTexelsPerBiome = 5;
		std::array<glm::vec4, kTexelsPerBiome * kFoliageBiomeCount> texels{};

		for (std::uint32_t i = 0; i < kFoliageBiomeCount; ++i) {
			const GrassProperties& p = m_biomeProps[i];
			glm::vec4*             row = &texels[i * kTexelsPerBiome];
			row[0] = p.colorTop;
			row[1] = p.colorBottom;
			row[2] = glm::vec4(p.height, p.width, p.density, p.flowerRatio);
			row[3] = glm::vec4(p.rigidity, p.heightVariance, p.widthVariance, p.windInfluence);
			row[4] = glm::vec4(p.colorVariability, p.enabled != 0u ? 1.0f : 0.0f, p.fernRatio, p.seaweedRatio);
		}

		std::span<const std::uint8_t> bytes(
			reinterpret_cast<const std::uint8_t*>(texels.data()),
			texels.size() * sizeof(glm::vec4)
		);
		m_biomeTableNode.SetData(bytes);
	}

} // namespace brassica
