#pragma once

#include <array>
#include <cstdint>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "constants.h"
#include "graph/Execution.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "graph/PhysicalResource.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/lighting/ILightManager.hpp"
#include "passes/RenderPhases.hpp"
#include "passes/scene/resources.hpp"
#include "resources.hpp"
#include "resources/core.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	class ShaderWatcher;

	struct DeferredPushConstants {
		glm::uvec4 gridParams{
			constants::Class::Terrain::DefaultMaxLODs,
			constants::Class::Terrain::MeshletsPerRow,
			constants::Class::Terrain::TotalMeshlets,
			constants::Class::Terrain::MapDim
		}; // x = numLODs, y = meshletsPerRow, z = totalMeshlets, w = textureDim
		std::uint32_t gPositionIndex{0};
		std::uint32_t gNormalIndex{0};
		std::uint32_t gAlbedoIndex{0};
		std::uint32_t backgroundIndex{0};
		std::uint32_t clipmapIndex{0};
		std::uint32_t gDepthIndex{0};
		std::uint32_t minMaxIndex{0};
		std::uint32_t terrainBiomeIndex{0};
		std::uint32_t weatherStorageIndex{0};
		std::uint32_t gMaterialIndex{0};
		std::uint32_t skyViewIndex{0};
		std::uint32_t gtaoIndex{0};
		float         aoDirectInfluence{0.0f};
		std::uint32_t debugVisualizeGTAO{0};
		std::uint32_t cloudShadowIndex{0};
		std::uint32_t shadowMapIndex{0};
		std::uint32_t cpuLightsIndex{0};
		std::uint32_t gpuLightsIndex{0};
		// Appended, not interleaved -- see feedback_push_constant_struct_editing. Decor shadow
		// ray query (model-shadows Stage 3): DecorTLAS is always registered unconditionally at
		// Engine::Init, so this index is never a "not provisioned yet" sentinel the way a lazily-
		// written buffer's index can be -- no validity check needed before using it.
		std::uint32_t decorTlasIndex{0};
		std::uint32_t surfelGIIndex{0};
		float         surfelGIIntensity{1.0f};
		std::uint32_t debugVisualizeSurfelGI{0};
		std::uint32_t ambientProbeIndex{0};
	};

	struct DeferredNode: render::NodeRegistrar<DeferredNode> {
		static constexpr render::GraphicsPipelineState kPipelineState{
			.cullMode = vk::CullModeFlagBits::eNone,
			.enableShadingRate = true,
		};

		render::PipelineLibrary* pipelineLibrary = nullptr;
		VertexShader             vertShader;
		FragmentShader           fragShader;
		vk::Format               swapchainFormat = vk::Format::eUndefined;
		DeferredPushConstants    push{};
		bool                     enableGTAO{true};
		bool                     enableSurfelGI{constants::Class::Lighting::DefaultSurfelGIEnabled};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			swapchainFormat = services.swapchainFormat;
			if (!vertShader.CompileVertexFromFile(services.device, "shaders/deferred.vert") ||
			    !fragShader.CompileFragmentFromFile(services.device, "shaders/deferred.frag")) {
				spdlog::critical("DeferredNode shader compilation failed.");
				throw std::runtime_error("DeferredNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				RegisterShaders(*services.shaderWatcher);
			}
		}

		void RegisterShaders(ShaderWatcher& watcher) {
			watcher.RegisterShader(&vertShader);
			watcher.RegisterShader(&fragShader);
		}

		void Destroy(vk::Device device) {
			vertShader.Destroy(device);
			fragShader.Destroy(device);
		}

		void SetFrameParams(const render::NodeFrameParams& p) {
			push.gridParams = p.terrainGridParams;
			if (ServiceLocator::Instance().Has<ILightManager>()) {
				auto lightManager = ServiceLocator::Instance().Get<ILightManager>();
				enableGTAO = lightManager->IsGTAOEnabled();
				push.aoDirectInfluence = enableGTAO ? lightManager->GetGTAODirectInfluence() : 0.0f;
				push.debugVisualizeGTAO = (enableGTAO && lightManager->IsGTAODebugVisualizeEnabled()) ? 1u : 0u;
				enableSurfelGI = lightManager->IsSurfelGIEnabled() && (lightManager->GetSurfelGIEffort() > 0.001f);
				push.surfelGIIntensity = enableSurfelGI ? lightManager->GetSurfelGIIntensity() : 0.0f;
				push.debugVisualizeSurfelGI =
					(enableSurfelGI && lightManager->IsSurfelGIDebugVisualizeEnabled()) ? 1u : 0u;
			}
		}

		// Reads every GBuffer key (genuinely, unlike AtmosphereCompositeNode/CirrusNode/
		// CloudRenderNode/VolumetricRenderNode below -- this is the one real exception lesson
		// #2's writeup calls out). AtmosphereRadiance is catalog-converted (S2) now -- no
		// .Desc() needed on its Read<>() below.
		// Read<TerrainWeatherBiomeTexture>() restored (S4): catalog-converted since batch 5, so
		// the lesson #10 hazard that justified omitting it is gone -- this was simply never
		// re-added when that batch landed, found and fixed empirically while migrating this
		// node's phase.
		// S4: DeferredNode is the Lighting phase's designated keystone (design plan's §D table) --
		// everything it reads (GTAO/ClusterLight/CloudShadow/SkyView/terrain/GBuffer) already
		// gives it a real Create-before-accessor edge from each producer, and it's the sole
		// Create<> of HdrColor, which already orders it before every HdrColor accessor
		// downstream (Composite phase and beyond) -- so Keystone<Lighting>() changes nothing
		// about *this* node's own schedule position today. What it does is give any future node
		// that needs "after the whole Lighting phase, whatever that ends up including" a single,
		// real name to say After<DeferredNode>() against, instead of enumerating producers.
		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Graphics);
			r.Keystone<brassica::phase::Lighting>();
			r.Read<GBufferPosition>();
			r.Read<GBufferNormal>();
			r.Read<GBufferAlbedo>();
			r.Read<GBufferMaterial>();
			r.Read<GBufferDepth>();
			r.Read<ClusteredLighting>();
			r.Read<CpuLightsBuffer>();
			r.Read<GpuLightsBuffer>();
			r.Read<TerrainClipmapTexture>();
			r.Read<TerrainMinMaxTexture>();
			r.Read<TerrainBiomeTexture>();
			r.Read<WeatherTexture>();
			r.Read<SkyViewLUT>();
			r.Read<GTAOTexture>();
			r.Read<SurfelIndirectTexture>();
			r.Read<AmbientProbeBuffer>();
			r.Read<CloudShadowMap>();
			r.Read<AtmosphereRadiance>();
			r.Read<TerrainShadowMap>();
			r.Read<DecorTLAS>();
			// Attachment-only VRS (ShadingRateComputeNode) -- a reasonable candidate per its own
			// design comment (Deferred's ray-query shadows are exactly the per-pixel-expensive
			// work VRS exists to coarsen). TileWidth/TileHeight match ShadingRateComputeNode's own
			// output tile size (also AccessHandle's default -- explicit here per the design plan).
			r.ReadPrevious<ShadingRateMap>().ShadingRateTexelSize(
				{s_shadingRateTileWidth, s_shadingRateTileHeight}
			);
			r.Create<HdrColor>();
		}

		void Execute(graph::NodeContext& ctx) {
			push.gPositionIndex = ctx.Index<GBufferPosition>();
			push.gNormalIndex = ctx.Index<GBufferNormal>();
			push.gAlbedoIndex = ctx.Index<GBufferAlbedo>();
			push.gMaterialIndex = ctx.Index<GBufferMaterial>();
			push.gDepthIndex = ctx.Index<GBufferDepth>();
			push.backgroundIndex = ctx.Index<AtmosphereRadiance>();
			push.clipmapIndex = ctx.Index<TerrainClipmapTexture>();
			push.minMaxIndex = ctx.Index<TerrainMinMaxTexture>();
			push.terrainBiomeIndex = ctx.Index<TerrainBiomeTexture>();
			push.weatherStorageIndex = ctx.Index<WeatherTexture>();
			push.skyViewIndex = ctx.Index<SkyViewLUT>();
			push.gtaoIndex = enableGTAO ? ctx.Index<GTAOTexture>() : 0u;
			push.cloudShadowIndex = ctx.Index<CloudShadowMap>();
			push.shadowMapIndex = ctx.Index<TerrainShadowMap>();
			push.cpuLightsIndex = ctx.BufferIndex<CpuLightsBuffer>();
			push.gpuLightsIndex = ctx.BufferIndex<GpuLightsBuffer>();
			push.decorTlasIndex = ctx.Index<DecorTLAS>();
			push.surfelGIIndex = enableSurfelGI ? ctx.Index<SurfelIndirectTexture>() : 0u;
			push.ambientProbeIndex = ctx.BufferIndex<AmbientProbeBuffer>();

			std::array<GraphicsShader*, 2> stages{&vertShader, &fragShader};
			std::array<vk::Format, 1>      colorFormats{vk::Format::eR16G16B16A16Sfloat};
			render::ResolvedPipeline       resolved = render::BindGraphics(
                ctx,
                *pipelineLibrary,
                stages,
                kPipelineState,
                colorFormats,
                push,
                vk::ShaderStageFlagBits::eFragment
            );
			if (!resolved.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			vkCmd.draw(3, 1, 0, 0);
		}
	};

	BRASSICA_REGISTER_NODE(DeferredNode);

} // namespace brassica
