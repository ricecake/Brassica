#pragma once

#include <cmath>
#include <cstdint>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "constants.h"
#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"
#include "resources.hpp"
#include "resources/core.hpp"
#include "render/NodeCommands.hpp"
#include "render/NodeLifecycle.hpp"
#include "render/PipelineLibrary.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica {

	struct alignas(16) CloudAzimuthGuidePushConstants {
		alignas(8) glm::vec2 cellCenterXZ{0.0f, 0.0f};
		std::uint32_t weatherBiomeIndex{0};
		std::uint32_t guideOutStorageIdx{0};
		std::uint32_t weatherDim{constants::Weather::kCoverageTextureDim};
		float         minCoverage{0.01f};
	};

	struct CloudAzimuthGuideNode: render::NodeRegistrar<CloudAzimuthGuideNode> {
		render::PipelineLibrary*       pipelineLibrary = nullptr;
		ComputeShader                  guideShader; // shaders/cloud_azimuth_guide.comp
		CloudAzimuthGuidePushConstants push{};

		glm::vec3     cameraPos{0.0f};
		glm::ivec2    lastBuiltCell{std::numeric_limits<int>::max()};
		std::uint32_t framesSinceBuild{0};
		bool          forceRegeneration{true};
		bool          hasEverBuilt{false};

		void Init(const render::NodeServices& services) {
			pipelineLibrary = services.pipelineLibrary;
			if (!guideShader.CompileComputeFromFile(services.device, "shaders/cloud_azimuth_guide.comp")) {
				spdlog::critical("CloudAzimuthGuideNode shader compilation failed.");
				throw std::runtime_error("CloudAzimuthGuideNode shader compilation failed.");
			}
			if (services.shaderWatcher) {
				services.shaderWatcher->RegisterShader(&guideShader);
			}
		}

		void Destroy(vk::Device device) { guideShader.Destroy(device); }

		void SetFrameParams(const render::NodeFrameParams& p) {
			cameraPos         = p.cameraPosition;
			forceRegeneration = p.forceRegeneration;
		}

		void Setup(graph::SetupBuilder& r, const graph::FrameContext&) {
			r.Domain(graph::ExecutionDomain::Compute);
			r.Read<TerrainWeatherBiomeTexture>();
			r.Modify<CloudAzimuthGuideTexture>();
		}

		void Execute(graph::NodeContext& ctx) {
			constexpr std::uint32_t kDim         = constants::Weather::kCoverageTextureDim;
			constexpr float         kTwoPi       = 6.28318530718f;
			// Match FAKE_PLANET_RADIUS (600000.0f) from constants.h
			const float worldExtent = 2.0f * constants::Engine::FakePlanetRadius * kTwoPi;
			const float cellSize    = worldExtent / static_cast<float>(kDim);

			glm::vec2  uvCoord     = (glm::vec2(cameraPos.x, cameraPos.z) / worldExtent) + 0.5f;
			glm::ivec2 currentCell = glm::ivec2(glm::floor(uvCoord * static_cast<float>(kDim)));
			glm::vec2  cellCenter  = ((glm::vec2(currentCell) + 0.5f) / static_cast<float>(kDim) - 0.5f) * worldExtent;

			// Rebuild at most once per full CA sweep unless the camera crosses a CA cell boundary
			constexpr std::uint32_t kSweepInterval =
				std::max(1u, kDim / constants::Weather::kCellsPerUpdate);

			++framesSinceBuild;
			bool cellChanged = (currentCell != lastBuiltCell);
			bool sweepDue    = (framesSinceBuild >= kSweepInterval);

			if (hasEverBuilt && !forceRegeneration && !cellChanged && !sweepDue) {
				return;
			}

			push.cellCenterXZ       = cellCenter;
			push.weatherBiomeIndex  = ctx.Index<TerrainWeatherBiomeTexture>();
			push.guideOutStorageIdx = ctx.StorageIndex<CloudAzimuthGuideTexture>();
			push.weatherDim         = kDim;
			push.minCoverage        = 0.01f;

			render::ResolvedPipeline resolved = render::BindCompute(ctx, *pipelineLibrary, guideShader, push);
			if (!resolved.pipeline) {
				return;
			}

			vk::CommandBuffer vkCmd(static_cast<VkCommandBuffer>(ctx.cmd.vkCmd));
			vkCmd.dispatch(1024 / 64, 1, 1);

			lastBuiltCell    = currentCell;
			framesSinceBuild = 0;
			hasEverBuilt     = true;
		}
	};

	BRASSICA_REGISTER_NODE(CloudAzimuthGuideNode);

} // namespace brassica
