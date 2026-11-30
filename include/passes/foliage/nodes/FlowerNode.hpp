#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

#include "spdlog/spdlog.h"
#include <glm/glm.hpp>

#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/foliage/nodes/FoliageNode.hpp"
#include "passes/foliage/IFoliageManager.hpp"
#include "passes/foliage/resources.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"
#include "VulkanCompat.hpp"

namespace brassica {

	struct FlowerNode: render::NodeRegistrar<FlowerNode> {
		static constexpr std::uint32_t kFoliageTypeFlower = 2u;

		static constexpr render::GraphicsPipelineState kPipelineState{
			.cullMode = vk::CullModeFlagBits::eNone,
			.depthTest = true,
			.depthWrite = true,
			.depthCompareOp = vk::CompareOp::eLess,
			.enableShadingRate = false,
		};

		render::PipelineLibrary*               pipelineLibrary = nullptr;
		TaskShader                             taskShader;
		MeshShader                             meshShader;
		FragmentShader                         fragShader;
		const brassica::DispatchLoaderDynamic* dls = nullptr;
		FoliagePushConstants                   push{};
		bool                                   enabled{true};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			dls = services.dispatchLoader;
			if (!taskShader.CompileTaskFromFile(services.device, "shaders/understory.task") ||
			    !meshShader.CompileMeshFromFile(services.device, "shaders/flower.mesh") ||
			    !fragShader.CompileFragmentFromFile(services.device, "shaders/foliage.frag")) {
				spdlog::critical("FlowerNode shader compilation failed.");
				throw std::runtime_error("FlowerNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				RegisterShaders(*services.shaderWatcher);
			}
		}

		void RegisterShaders(ShaderWatcher& watcher) {
			watcher.RegisterShader(&taskShader);
			watcher.RegisterShader(&meshShader);
			watcher.RegisterShader(&fragShader);
		}

		void Destroy(vk::Device device) {
			taskShader.Destroy(device);
			meshShader.Destroy(device);
			fragShader.Destroy(device);
		}

		void SetFrameParams(const render::NodeFrameParams& p) {
			push.windTime = p.time;
			push.gridParams.w = p.terrainGridParams.w;
			push.terrainNumLevels = p.terrainGridParams.x;
			push.waterLevel = p.waterLevel;
			if (ServiceLocator::Instance().Has<IFoliageManager>()) {
				auto mgr = ServiceLocator::Instance().Get<IFoliageManager>();
				auto props = mgr->GetGlobalProperties();
				enabled = mgr->IsEnabled() && (props.flowerRatio > 0.001f) && (props.densityMultiplier > 0.001f);

				push.lodBaseRange = props.lodBaseRange;
				push.lodScaleFactor = props.lodScaleFactor;
				push.baseTileSize = props.baseTileSize;
				push.flowerRatio = props.flowerRatio;
				push.fernRatio = props.fernRatio;
				push.rockRatio = props.rockRatio;
				push.seaweedRatio = props.seaweedRatio;
				push.bushRatio = props.bushRatio;
				push.treeRatio = props.treeRatio;
				push.lengthMultiplier = props.lengthMultiplier;
				push.widthMultiplier = props.widthMultiplier;
				push.densityMultiplier = props.densityMultiplier;
				push.windMultiplier = props.windMultiplier;
				push.rigidityMultiplier = props.rigidityMultiplier;
				push.baseScale = props.baseScale;

				const std::uint32_t occBit = (props.enableOcclusionCulling != 0u) ? 1u : 0u;
				push.foliageFlags = occBit | (kFoliageTypeFlower << 1u);

				push.gridParams.x = props.maxLODs;
				push.gridParams.y = props.tilesPerRow;
				push.gridParams.z = props.maxLODs * props.tilesPerRow * props.tilesPerRow;
			}
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Graphics).Active(enabled);
			r.Modify<GBufferPosition>().AnyOrder();
			r.Modify<GBufferNormal>().AnyOrder();
			r.Modify<GBufferAlbedo>().AnyOrder();
			r.Modify<GBufferDepth>().AnyOrder();
			r.ReadPrevious<HiZTexture>();
			r.Read<TerrainClipmapTexture>();
			r.Read<TerrainMinMaxTexture>();
			r.Read<TerrainBiomeTexture>();
			r.Read<TerrainWeatherBiomeTexture>();
			r.Read<FoliageBiomeTableTexture>();
		}

		void Execute(graph::NodeContext& ctx) {
			push.hizIndex = ctx.Index<graph::History<HiZTexture>>();
			push.clipmapIndex = ctx.Index<TerrainClipmapTexture>();
			push.minMaxIndex = ctx.Index<TerrainMinMaxTexture>();
			push.biomeIndex = ctx.Index<TerrainBiomeTexture>();
			push.weatherBiomeIndex = ctx.Index<TerrainWeatherBiomeTexture>();
			push.biomeTableIndex = ctx.Index<FoliageBiomeTableTexture>();

			std::array<GraphicsShader*, 3> stages{&taskShader, &meshShader, &fragShader};
			std::array<vk::Format, 3>      colorFormats{
				vk::Format::eR32G32B32A32Sfloat,
				vk::Format::eR16G16B16A16Sfloat,
				vk::Format::eR8G8B8A8Srgb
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

			// understory.task evaluates 2x2 = 4 patches per tile over min(maxLODs, 6) rings
			const std::uint32_t activeLODs  = std::min(push.gridParams.x, 6u);
			const std::uint32_t activeTiles = activeLODs * push.gridParams.y * push.gridParams.y;
			const std::uint32_t taskGroups  = ((activeTiles * 4u) + 31u) / 32u;

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			if (dls && dls->vkCmdDrawMeshTasksEXT && taskGroups > 0u) {
				vkCmd.drawMeshTasksEXT(taskGroups, 1, 1, *dls);
			}
		}
	};

	BRASSICA_REGISTER_NODE(FlowerNode);

} // namespace brassica
