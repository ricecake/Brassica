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
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "resources/core.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"
#include "VulkanCompat.hpp"

namespace brassica {

	struct HiZHistoryRole {
		static void Setup(graph::SetupBuilder& r) { r.ReadPrevious<HiZTexture>(); }

		template <typename PushT>
			requires requires(PushT& p) {
				{ p.hizIndex } -> std::same_as<std::uint32_t&>;
			}
		static void Populate(graph::NodeContext& ctx, PushT& push) {
			push.hizIndex = ctx.Index<graph::History<HiZTexture>>();
		}
	};

	struct TerrainSamplingRole {
		static void Setup(graph::SetupBuilder& r) {
			r.Read<TerrainClipmapTexture>();
			r.Read<TerrainMinMaxTexture>();
			r.Read<TerrainBiomeTexture>();
			r.Read<WeatherTexture>();
		}

		template <typename PushT>
			requires requires(PushT& p) {
				{ p.clipmapIndex } -> std::same_as<std::uint32_t&>;
				{ p.minMaxIndex } -> std::same_as<std::uint32_t&>;
				{ p.terrainBiomeIndex } -> std::same_as<std::uint32_t&>;
				{ p.weatherStorageIndex } -> std::same_as<std::uint32_t&>;
			}
		static void Populate(graph::NodeContext& ctx, PushT& push) {
			push.clipmapIndex = ctx.Index<TerrainClipmapTexture>();
			push.minMaxIndex = ctx.Index<TerrainMinMaxTexture>();
			push.terrainBiomeIndex = ctx.Index<TerrainBiomeTexture>();
			push.weatherStorageIndex = ctx.Index<WeatherTexture>();
		}
	};

	struct ClimateSamplingRole {
		static void Setup(graph::SetupBuilder& r) {
			r.Read<TerrainBiomeTexture>();
			r.Modify<WeatherTexture>();
			r.Modify<ClimateBiomeTexture>();
			r.Modify<WeatherEffectTexture>();
		}

		template <typename PushT>
			requires requires(PushT& p) {
				{ p.terrainBiomeIndex } -> std::same_as<std::uint32_t&>;
				{ p.climateBiomeIndex } -> std::same_as<std::uint32_t&>;
				{ p.weatherStateIndex } -> std::same_as<std::uint32_t&>;
				{ p.effectStateIndex } -> std::same_as<std::uint32_t&>;
			}
		static void Populate(graph::NodeContext& ctx, PushT& push) {
			push.terrainBiomeIndex = ctx.Index<TerrainBiomeTexture>();
			push.climateBiomeIndex = ctx.StorageIndex<ClimateBiomeTexture>();
			push.weatherStateIndex = ctx.StorageIndex<WeatherTexture>();
			push.effectStateIndex = ctx.StorageIndex<WeatherEffectTexture>();
		}
	};

}; // namespace brassica

namespace brassica::render {

	enum class TargetAccess { Read, Modify, ModifyAnyOrder };

	template <TargetAccess Access, typename Key>
	void ApplyTargetAccess(graph::SetupBuilder& r) {
		if constexpr (Access == TargetAccess::Read) {
			r.Read<Key>();
		} else if constexpr (Access == TargetAccess::Modify) {
			r.Modify<Key>();
		} else {
			r.Modify<Key>().AnyOrder();
		}
	}

	template <TargetAccess Access, typename... ColorKeys>
	struct ColorAttachmentRole {
		static constexpr std::array<vk::Format, sizeof...(ColorKeys)> kColorFormats{ColorKeys::kFormat...};

		static void Setup(graph::SetupBuilder& r) { (ApplyTargetAccess<Access, ColorKeys>(r), ...); }
	};

	template <TargetAccess Access, typename DepthKey>
	struct DepthAttachmentRole {
		static constexpr vk::Format kDepthFormat = DepthKey::kFormat;

		static void Setup(graph::SetupBuilder& r) { ApplyTargetAccess<Access, DepthKey>(r); }
	};

	// Canonical GBuffer roles derived directly from core.hpp's kFormat constants
	using GBuffer4Role = graph::RolePack<
		ColorAttachmentRole<TargetAccess::ModifyAnyOrder, GBufferPosition, GBufferNormal, GBufferAlbedo>,
		DepthAttachmentRole<TargetAccess::ModifyAnyOrder, GBufferDepth>>;

	using GBuffer5Role = graph::RolePack<
		ColorAttachmentRole<
			TargetAccess::ModifyAnyOrder,
			GBufferPosition,
			GBufferNormal,
			GBufferAlbedo,
			GBufferMaterial>,
		DepthAttachmentRole<TargetAccess::ModifyAnyOrder, GBufferDepth>>;
} // namespace brassica::render
