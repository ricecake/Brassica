#pragma once

#include <array>
#include <cmath>
#include <cstdint>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "graph/Execution.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "graph/PhysicalResource.hpp"
#include "graph/SetupBuilder.hpp"
#include "passes/RenderPhases.hpp"
#include "passes/scene/resources.hpp"
#include "resources.hpp"
#include "resources/core.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct VolumetricNoiseGenPushConstants {
		std::uint32_t noiseStorageIdx{0xFFFFFFFFu};
		float         time{0.0f};
		float         _pad[2]{0.0f, 0.0f};
	};

	struct VolumetricFroxelGenPushConstants {
		alignas(16) glm::vec4 cameraPos{0.0f};                     // xyz = cameraPos, w = time
		alignas(16) glm::vec4 camForward{0.0f, 0.0f, -1.0f, 1.0f}; // xyz = camForward, w = tanHalfFov
		alignas(16) glm::vec4 camUp{0.0f, 1.0f, 0.0f, 1.777f};     // xyz = camUp, w = aspect
		alignas(16) glm::vec4 sunDir{0.0f, 1.0f, 0.0f, 1.0f};      // xyz = sunDir, w = sunIntensity
		alignas(16) glm::vec4 sunColor{3.0f, 2.94f, 2.76f, 0.6f};  // rgb = sunColor, w = phase anisotropy g
		// x = scat0|1, y = scat2|ext0, z = ext1|2, w = numTerrainLevels|skyView (low 16 bits used
		// to be a dead 0xFFFF placeholder -- now carries terrainGridParams.x for
		// makeTerrainOcclusionContext's early-occlusion trace, S3).
		alignas(16) glm::uvec4 indices0{0xFFFFFFFFu};
		// x = clipmap|minMax, y = cloudShadow|weatherBiome, z = shadowMap|gridTextureDim, w = unused
		// (previously held a bit-cast float mieHumidityBoost; that and fogParams's
		// density/falloff/base now live on VolumetricLightingManager/AtmosphereUBO instead).
		alignas(16) glm::uvec4 indices1{0xFFFFFFFFu};
		// Bindless sampled index for HiZTexture (S3's early-occlusion skip) -- a plain unpacked
		// slot since indices0/1 are already fully packed; y/z/w reserved for now.
		alignas(16) glm::uvec4 indices2{0xFFFFFFFFu};
	};

	// fogParams (density/falloff/base) dropped entirely -- VolumetricLightingManager's settings
	// now live on the shared AtmosphereUBO (u_fogDensity etc., shaders/atmosphere/common.glsl),
	// not here. gridTextureDim moved into indices1.z's previously-unused high 16 bits.
	static_assert(
		sizeof(VolumetricFroxelGenPushConstants) == 128,
		"VolumetricFroxelGenPushConstants must be exactly 128 bytes"
	);

	// Manages 3 froxel grid cascades for volumetric fog, scattering, and god rays.
	// S4: no kPhase -- Read<SkyViewLUT>()/Read<CloudShadowMap>() already order it after each
	// key's sole Create via ordinary resource edges, so the SubPhase::LightPreparation
	// placement was redundant.
	struct VolumetricFroxelGenNode: render::NodeRegistrar<VolumetricFroxelGenNode> {
		render::PipelineLibrary*         pipelineLibrary = nullptr;
		ComputeShader                    noiseShader;
		ComputeShader                    genShader;
		VolumetricNoiseGenPushConstants  noisePush{};
		VolumetricFroxelGenPushConstants genPush{};
		glm::vec3                        cameraPos{0.0f};
		float                            time{0.0f};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			if (!noiseShader.CompileComputeFromFile(services.device, "shaders/volumetric_noise_gen.comp") ||
			    !genShader.CompileComputeFromFile(services.device, "shaders/volumetric_froxel_gen.comp")) {
				spdlog::critical("VolumetricFroxelGenNode shader compilation failed.");
				throw std::runtime_error("VolumetricFroxelGenNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				RegisterShaders(*services.shaderWatcher);
			}
		}

		void RegisterShaders(ShaderWatcher& watcher) {
			watcher.RegisterShader(&noiseShader);
			watcher.RegisterShader(&genShader);
		}

		void Destroy(vk::Device device) {
			noiseShader.Destroy(device);
			genShader.Destroy(device);
		}

		std::uint32_t gridTextureDim{0};
		std::uint32_t numTerrainLevels{0};

		void SetFrameParams(const render::NodeFrameParams& p) {
			cameraPos = p.cameraPosition;
			time = p.time;

			genPush.cameraPos = glm::vec4(cameraPos, time);
			genPush.camForward = glm::vec4(p.cameraForward, std::tan(p.fov * 0.5f));
			genPush.camUp = glm::vec4(p.cameraUp, p.aspectRatio);
			genPush.sunDir = glm::vec4(p.sunDir, 1.0f);
			genPush.sunColor = glm::vec4(p.sunRadiance, 0.6f); // w = anisotropy g
			gridTextureDim = p.terrainGridParams.w;
			numTerrainLevels = p.terrainGridParams.x;
		}

		// TerrainClipmapTexture/TerrainMinMaxTexture are now both catalog-converted (own
		// Desc(FrameContext) methods, ResourceKeys.hpp) -- the empty-desc/last-writer-wins
		// corruption risk this comment used to warn about was specifically a pre-conversion
		// hazard (Provision() prefers a converted key's own catalog desc over a realization's,
		// SetupBuilder.hpp), which closed once conversion landed. DeferredNode/FoliageNode/
		// ParticleSystemNode/TerrainNode/WaterNode already Read<> both with no .Desc() override;
		// this node was the one straggler still reading them undeclared via ctx.Index<>() below
		// (NodeContext's undeclared-access guard, Execution.hpp, is what caught it).
		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Compute);
			r.Create<VolumetricCascade0Scattering>();
			r.Create<VolumetricCascade0Extinction>();
			r.Create<VolumetricCascade1Scattering>();
			r.Create<VolumetricCascade1Extinction>();
			r.Create<VolumetricCascade2Scattering>();
			r.Create<VolumetricCascade2Extinction>();
			r.Read<SkyViewLUT>();
			r.Read<CloudShadowMap>();
			r.Read<TerrainWeatherBiomeTexture>();
			r.Read<TerrainClipmapTexture>();
			r.Read<TerrainMinMaxTexture>();
			// shaders/volumetric_froxel_gen.comp reads both light buffers for the Light data
			// itself, indexed via ClusteredLighting's per-cluster lists -- Read<ClusteredLighting>()
			// gives the real RAW edge against ClusterLightAssignmentNode's Modify<>() (same
			// pattern as that node's own Read<CpuLightsBuffer>()/Read<GpuLightsBuffer>() against
			// LightManager's CPU upload and ParticleBehaviorNode/LightningAgeNode's GPU writes).
			r.Read<CpuLightsBuffer>();
			r.Read<GpuLightsBuffer>();
			r.Read<ClusteredLighting>();
			r.Read<TerrainShadowMap>();
			// S3: this frame's HiZ, not ReadPrevious -- unlike FoliageNode's genuine chicken-and-
			// egg case (culling happens before this frame's opaque draws exist), nothing this node
			// produces is consumed until CloudCompositeNode's fog-compositing half, well after HiZDownsampleNode has
			// already built this frame's real pyramid from this frame's GBufferDepth.
			r.Read<HiZTexture>();
			r.Read<TransmittanceLUT>();
		}

		void Execute(graph::NodeContext& ctx) {
			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));

			auto pack16 = [](std::uint32_t low, std::uint32_t high) -> std::uint32_t {
				return (low & 0xFFFFu) | ((high & 0xFFFFu) << 16u);
			};

			std::uint32_t scat0 = ctx.StorageIndex<VolumetricCascade0Scattering>();
			std::uint32_t scat1 = ctx.StorageIndex<VolumetricCascade1Scattering>();
			std::uint32_t scat2 = ctx.StorageIndex<VolumetricCascade2Scattering>();

			std::uint32_t ext0 = ctx.StorageIndex<VolumetricCascade0Extinction>();
			std::uint32_t ext1 = ctx.StorageIndex<VolumetricCascade1Extinction>();
			std::uint32_t ext2 = ctx.StorageIndex<VolumetricCascade2Extinction>();

			std::uint32_t skyViewIndex = ctx.Index<SkyViewLUT>();
			std::uint32_t clipmapIndex = ctx.Index<TerrainClipmapTexture>();
			std::uint32_t minMaxIndex = ctx.Index<TerrainMinMaxTexture>();
			std::uint32_t cloudShadowIndex = ctx.Index<CloudShadowMap>();
			std::uint32_t weatherBiomeIndex = ctx.Index<TerrainWeatherBiomeTexture>();
			std::uint32_t shadowMapIndex = ctx.Index<TerrainShadowMap>();
			std::uint32_t cpuLightsIndex = ctx.BufferIndex<CpuLightsBuffer>();
			std::uint32_t gpuLightsIndex = ctx.BufferIndex<GpuLightsBuffer>();
			std::uint32_t hizIndex = ctx.Index<HiZTexture>();
			std::uint32_t transmittanceLUTIndex = ctx.Index<TransmittanceLUT>();


			genPush.indices0.x = pack16(scat0, scat1);
			genPush.indices0.y = pack16(scat2, ext0);
			genPush.indices0.z = pack16(ext1, ext2);
			genPush.indices0.w = pack16(numTerrainLevels, skyViewIndex);
			genPush.indices2.x = pack16(hizIndex, transmittanceLUTIndex);

			genPush.indices1.x = pack16(clipmapIndex, minMaxIndex);
			genPush.indices1.y = pack16(cloudShadowIndex, weatherBiomeIndex);
			genPush.indices1.z = pack16(shadowMapIndex, gridTextureDim);
			genPush.indices1.w = pack16(cpuLightsIndex, gpuLightsIndex);

			render::ResolvedPipeline genResolved = render::BindCompute(ctx, *pipelineLibrary, genShader, genPush);
			if (genResolved.pipeline) {
				// 128 / 8 = 16, 96 / 8 = 12 workgroups (z is integrated in shader column)
				vkCmd.dispatch(16, 12, 1);
			}
		}
	};

	BRASSICA_REGISTER_NODE(VolumetricFroxelGenNode);

} // namespace brassica
