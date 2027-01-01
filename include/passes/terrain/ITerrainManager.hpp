#pragma once

#include "constants.h"
#include "IManager.hpp"

namespace brassica {

	struct TerrainManagerState {
		// numLODs is NOT here: the terrain LOD count is compile-time (constants::Class::Terrain::
		// DefaultMaxLODs, baked into shaders as [[TERRAIN_LOD_LEVELS]]), not a runtime-mutable
		// setting -- a slider for it would silently disagree with the compiled pipelines.
		float baseTexelSize{constants::Class::Terrain::BaseTexelSize};

		auto GetReflection() const {
			return std::make_tuple(
				MakeField(
					"baseTexelSize",
					"Base Texel Size",
					&TerrainManagerState::baseTexelSize,
					0.01f,
					10.0f,
					UIHint::Slider
				)
			);
		}
	};

	class ITerrainManager: public ManagerBase<ITerrainManager, TerrainManagerState> {
	public:
		using State = TerrainManagerState;

		~ITerrainManager() override = default;

		std::string GetManagerName() const override { return "TerrainManager"; }

		State GetState() const override { return State{}; }

		void SetState(const State& state) override { (void)state; }

		virtual void Regenerate() = 0;
	};

} // namespace brassica
