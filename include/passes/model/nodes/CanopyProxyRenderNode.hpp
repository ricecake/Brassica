#pragma once

#include <array>
#include <cstdint>

#include "spdlog/spdlog.h"

#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/material/resources.hpp"
#include "passes/model/ProceduralArchetypeCatalog.hpp"
#include "passes/scene/resources.hpp"
#include "render/NodeCommands.hpp"
#include "passes/terrain/nodes/TerrainChunkManagerNode.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"
#include "passes/biome/resources.hpp"

namespace brassica {

constexpr float kTileSize = 32.0f; // FoliagePushConstants' own default baseTileSize

	struct CanopyProxyPushConstants {
		std::uint32_t materialBufferIndex{0};
		std::uint32_t leafMaterialIndex{0};
		std::uint32_t needleMaterialIndex{0};
		std::uint32_t clipmapIndex{0};
		std::uint32_t terrainBiomeIndex{0};
		std::uint32_t weatherStorageIndex{0};
		std::uint32_t climateBiomeIndex{0};
		std::uint32_t effectStateIndex{0};
		std::uint32_t terrainTextureDim{0};
		std::uint32_t terrainNumLods{1};
		float         tileSize{32.0f};
		float         macroTileSize{176.0f};
		std::int32_t  gridHalfTiles{28};
		float         detailInnerStart{105.0f};
		float         detailInnerEnd{124.0f};
		float         detailOuterStart{500.0f};
		float         detailOuterEnd{800.0f};
		float         macroOuterStart{4100.0f};
		float         macroOuterEnd{4850.0f};
		float         treeRatio{0.1f};
		float         bushRatio{0.1f};
		float         rockRatio{0.05f};
		float         density{0.65f};
	};

	static_assert(sizeof(CanopyProxyPushConstants) == 92, "CanopyProxyPushConstants size must be 80 bytes");

	struct CanopyProxyRenderNode: render::NodeRegistrar<CanopyProxyRenderNode> {
		static constexpr render::GraphicsPipelineState kPipelineState{
			.cullMode = vk::CullModeFlagBits::eBack,
			.depthTest = true,
			.depthWrite = true,
			.depthCompareOp = vk::CompareOp::eGreater,
			.enableShadingRate = true,
		};

		using Roles = graph::RolePack<BiomeReader>;

		render::PipelineLibrary*               pipelineLibrary = nullptr;
		TaskShader                              taskShader;
		MeshShader                              meshShader;
		FragmentShader                          fragShader;
		std::uint32_t terrainTextureDim{2048u};
		std::uint32_t terrainNumLods{1u};
		CanopyProxyPushConstants push{};

		const brassica::DispatchLoaderDynamic* dls = nullptr;

		void SetFrameParams(const render::NodeFrameParams& p) {
			terrainTextureDim = p.terrainGridParams.w;
			terrainNumLods = p.terrainGridParams.x;
		}

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			dls = services.dispatchLoader;
			if (!taskShader.CompileTaskFromFile(services.device, "shaders/canopy_proxy.task") ||
			    !meshShader.CompileMeshFromFile(services.device, "shaders/canopy_proxy.mesh") ||
			    !fragShader.CompileFragmentFromFile(services.device, "shaders/gltf.frag")) {
				spdlog::critical("CanopyProxyRenderNode shader compilation failed.");
				throw std::runtime_error("CanopyProxyRenderNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				services.shaderWatcher->RegisterShader(&taskShader);
				services.shaderWatcher->RegisterShader(&meshShader);
				services.shaderWatcher->RegisterShader(&fragShader);
			}
		}

		void Destroy(vk::Device device) {
			taskShader.Destroy(device);
			meshShader.Destroy(device);
			fragShader.Destroy(device);
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Graphics);
			r.After<TerrainChunkRenderNode>();
			r.Modify<GBufferPosition>().AnyOrder();
			r.Modify<GBufferNormal>().AnyOrder();
			r.Modify<GBufferAlbedo>().AnyOrder();
			r.Modify<GBufferMaterial>().AnyOrder();
			r.Modify<GBufferDepth>().AnyOrder();
			r.Read<MaterialBuffer>();
			r.Read<TerrainPageTableSlotBuffer>();
			r.Read<TerrainChunkPositionBuffer>();
			r.Read<TerrainChunkAttributeBuffer>();
			r.Read<TerrainChunkMetaBuffer>();
			r.Read<WeatherTexture>();
			r.ReadPrevious<ShadingRateMap>().ShadingRateTexelSize({s_shadingRateTileWidth, s_shadingRateTileHeight});
		}

		void Execute(graph::NodeContext& ctx) {
			std::shared_ptr<brassica::ProceduralArchetypeIndices> archetypeIndices;
			if (ServiceLocator::HasInstance() && ServiceLocator::Instance().Has<ProceduralArchetypeIndices>()) {
				archetypeIndices = ServiceLocator::Instance().Get<ProceduralArchetypeIndices>();
			}
			if (!archetypeIndices) {
				return;
			}

			push.materialBufferIndex = ctx.BufferIndex<MaterialBuffer>();
			push.leafMaterialIndex = archetypeIndices->leafMaterialIndex;
			push.needleMaterialIndex = archetypeIndices->needleMaterialIndex;
			push.clipmapIndex = 0u;
			push.weatherStorageIndex = ctx.Index<WeatherTexture>();
			push.terrainTextureDim = terrainTextureDim;
			push.terrainNumLods = terrainNumLods;
			push.tileSize = kTileSize;

			std::array<GraphicsShader*, 3> stages{&taskShader, &meshShader, &fragShader};
			std::array<vk::Format, 4>      colorFormats{
                vk::Format::eR32G32B32A32Sfloat,
                vk::Format::eR16G16B16A16Sfloat,
                vk::Format::eR8G8B8A8Srgb,
                vk::Format::eR8G8B8A8Unorm
            };
			render::ResolvedPipeline resolved = render::BindGraphics(
				ctx,
				*pipelineLibrary,
				stages,
				kPipelineState,
				colorFormats,
				push,
				vk::ShaderStageFlagBits::eTaskEXT | vk::ShaderStageFlagBits::eMeshEXT,
				vk::Format::eD32SfloatS8Uint
			);
			if (!resolved.pipeline) {
				return;
			}

			const auto gridDim = static_cast<std::uint32_t>(push.gridHalfTiles * 2 + 1);
			if (dls && dls->vkCmdDrawMeshTasksEXT) {
				// z = 0: detail tier (32 m tiles, 105..740 m)
				// z = 1: macro mountain-forest tier (176 m tiles, 600..4850 m)
				dls->vkCmdDrawMeshTasksEXT(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd), gridDim, gridDim, 2);
			}
		}
	};

	BRASSICA_REGISTER_NODE(CanopyProxyRenderNode);

} // namespace brassica
