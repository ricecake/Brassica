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
		alignas(16) glm::vec4 camForward{0.0f, 0.0f, -1.0f, 1.0f}; // xyz = camForward, w = tanHalfFov
		alignas(16) glm::vec4 camUp{0.0f, 1.0f, 0.0f, 1.777f};     // xyz = camUp, w = aspect
		alignas(16) glm::vec4 sunDir{0.0f, 1.0f, 0.0f, 1.0f};      // xyz = sunDir, w = sunIntensity
		alignas(16) glm::vec4 sunColor{3.0f, 2.94f, 2.76f, 0.6f};  // rgb = sunColor, w = phase anisotropy g
		// x = scat0|1, y = scat2|ext0, z = ext1|2, w = numTerrainLevels|skyView
		alignas(16) glm::uvec4 indices0{0xFFFFFFFFu};
		// x = clipmap|minMax, y = cloudShadow|weatherBiome, z = shadowMap|gridTextureDim, w = cpuLights|gpuLights
		alignas(16) glm::uvec4 indices1{0xFFFFFFFFu};
		// x = hiz|transmittanceLUT, y = multiScatteringLUT|climateBiome, z = weatherEffect|terrainBiome
		alignas(16) glm::uvec4 indices2{0xFFFFFFFFu};
	};

	// fogParams (density/falloff/base) dropped entirely -- VolumetricLightingManager's settings
	// now live on the shared AtmosphereUBO (u_fogDensity etc., shaders/atmosphere/common.glsl),
	// not here. gridTextureDim moved into indices1.z's previously-unused high 16 bits.
	static_assert(
		sizeof(VolumetricFroxelGenPushConstants) == 112,
		"VolumetricFroxelGenPushConstants must be exactly 112 bytes"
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
			// r.ReadPrevious<VolumetricCascade0Scattering>();
			// r.ReadPrevious<VolumetricCascade0Extinction>();
			// r.ReadPrevious<VolumetricCascade1Scattering>();
			// r.ReadPrevious<VolumetricCascade1Extinction>();
			// r.ReadPrevious<VolumetricCascade2Scattering>();
			// r.ReadPrevious<VolumetricCascade2Extinction>();
			r.Read<SkyViewLUT>();
			r.Read<CloudShadowMap>();
			r.Read<WeatherTexture>();
			r.Read<ClimateBiomeTexture>();
			r.Read<WeatherEffectTexture>();
			r.Read<TerrainClipmapTexture>();
			r.Read<TerrainMinMaxTexture>();
			r.Read<CpuLightsBuffer>();
			r.Read<GpuLightsBuffer>();
			r.Read<ClusteredLighting>();
			r.Read<TerrainShadowMap>();
			r.Read<HiZTexture>();
			r.Read<TransmittanceLUT>();
			r.Read<MultiScatteringLUT>();
			r.Read<TerrainBiomeTexture>();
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

			// std::uint32_t prevScat0 = ctx.Index<graph::History<VolumetricCascade0Scattering>>();
			// std::uint32_t prevScat1 = ctx.Index<graph::History<VolumetricCascade1Scattering>>();
			// std::uint32_t prevScat2 = ctx.Index<graph::History<VolumetricCascade2Scattering>>();

			// std::uint32_t prevExt0 = ctx.Index<graph::History<VolumetricCascade0Extinction>>();
			// std::uint32_t prevExt1 = ctx.Index<graph::History<VolumetricCascade1Extinction>>();
			// std::uint32_t prevExt2 = ctx.Index<graph::History<VolumetricCascade2Extinction>>();

			std::uint32_t skyViewIndex          = ctx.Index<SkyViewLUT>();
			std::uint32_t clipmapIndex          = ctx.Index<TerrainClipmapTexture>();
			std::uint32_t minMaxIndex           = ctx.Index<TerrainMinMaxTexture>();
			std::uint32_t cloudShadowIndex      = ctx.Index<CloudShadowMap>();
			std::uint32_t weatherStorageIndex   = ctx.Index<WeatherTexture>();
			std::uint32_t climateBiomeIndex     = ctx.Index<ClimateBiomeTexture>();
			std::uint32_t weatherEffectIndex    = ctx.Index<WeatherEffectTexture>();
			std::uint32_t shadowMapIndex        = ctx.Index<TerrainShadowMap>();
			std::uint32_t cpuLightsIndex        = ctx.BufferIndex<CpuLightsBuffer>();
			std::uint32_t gpuLightsIndex        = ctx.BufferIndex<GpuLightsBuffer>();
			std::uint32_t hizIndex              = ctx.Index<HiZTexture>();
			std::uint32_t transmittanceLUTIndex = ctx.Index<TransmittanceLUT>();
			std::uint32_t multiScatteringIndex  = ctx.Index<MultiScatteringLUT>();
			std::uint32_t terrainBiomeTexture   = ctx.Index<TerrainBiomeTexture>();

			genPush.indices0.x = pack16(scat0, scat1);
			genPush.indices0.y = pack16(scat2, ext0);
			genPush.indices0.z = pack16(ext1, ext2);
			genPush.indices0.w = pack16(numTerrainLevels, skyViewIndex);

			genPush.indices1.x = pack16(clipmapIndex, minMaxIndex);
			genPush.indices1.y = pack16(cloudShadowIndex, weatherStorageIndex);
			genPush.indices1.z = pack16(shadowMapIndex, gridTextureDim);
			genPush.indices1.w = pack16(cpuLightsIndex, gpuLightsIndex);

			genPush.indices2.x = pack16(hizIndex, transmittanceLUTIndex);
			genPush.indices2.y = pack16(multiScatteringIndex, climateBiomeIndex);
			genPush.indices2.z = pack16(weatherEffectIndex, terrainBiomeTexture);
			// genPush.indices2.w = pack16(prevScat0, prevScat1);

			// genPush.indices3.x = pack16(prevScat2, prevExt0);
			// genPush.indices3.y = pack16(prevExt1, prevExt2);

			render::ResolvedPipeline genResolved = render::BindCompute(ctx, *pipelineLibrary, genShader, genPush);
			if (genResolved.pipeline) {
				// 128 / 8 = 16, 96 / 8 = 12 workgroups (z is integrated in shader column)
				vkCmd.dispatch(16, 12, 1);
			}
		}
	};

	BRASSICA_REGISTER_NODE(VolumetricFroxelGenNode);

} // namespace brassica
