#pragma once

#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "vulkan/vulkan.hpp"

#include "VulkanCompat.hpp"
#include "ArgparseManager.hpp"
#include "AtmosphereManager.hpp"
#include "audio/AudioManager.hpp"
#include "CloudLightingManager.hpp"
#include "ConfigManager.hpp"
#include "EngineConstants.hpp"
#include "passes/foliage/FoliageManager.hpp"
#include "GLFW/glfw3.h"
#include "graph/MultiQueueExecutionBackend.hpp"
#include "graph/PhysicalRegistry.hpp"
#include "ImGuiManager.hpp"
#include "InputHandler.hpp"
#include "passes/lighting/LightManager.hpp"
#include "passes/lighting/LightningManager.hpp"
#include "passes/model/DecorAccelerationStructure.hpp"
#include "passes/model/GltfModelManager.hpp"
#include "passes/model/ModelInstanceManager.hpp"
#include "passes/model/ModelRegistry.hpp"
#include "passes/model/ProceduralArchetypeCatalog.hpp"
#include "passes/particle/ParticleManager.hpp"
#include "passes/AllNodes.hpp"
#include "passes/material/MaterialManager.hpp"
#include "render/PipelineLibrary.hpp"
#include "ServiceLocator.hpp"
#include "Shader.hpp"
#include "ShaderWatcher.hpp"
#include "SystemHandler.hpp"
#include "TaskScheduler.h"
#include "TextureDumpService.hpp"
#include "passes/terrain/TerrainChunkAccelerationStructure.hpp"
#include "passes/terrain/TerrainManager.hpp"
#include "types/AtmospherePushConstants.hpp"
#include "types/CameraData.hpp"
#include "types/FrameDetails.hpp"
#include "types/LightningStrike.hpp"
#include "types/TransformComponent.hpp"
#include "types/ubo/FrameUBO.hpp"
#include "types/ubo/LightingUBO.hpp"
#include "vk_mem_alloc.h"
#include "VolumetricLightingManager.hpp"
#include "VkBootstrap.h"
#include <entt/entity/registry.hpp>

namespace brassica {

	struct EngineOptions {
		bool        headless{false};
		uint32_t    maxFrames{0};
		std::string configFile{"config.ini"};
		std::string appName{"Sandbox"};
		bool        renderTerrainMap{false};
		std::string terrainMapPath{"terrain_map.png"};
		bool        aggressiveValidation{false};
		bool        printRenderGraph{false};

		// Design plan's S4: which queue(s) DrawFrame's per-frame graph compiles/executes onto.
		// GraphicsOnly is the literal pre-existing single-queue path (PhysicalExecutionBackend);
		// ForceDomain/Heft run through MultiQueueExecutionBackend's QueueRecorder instead. Default
		// is Heft as of the plan's S5 capture comparison (2026-10-21, real hardware: higher
		// framerate than GraphicsOnly, clean validation/syncval after the acquire-wait and
		// ClearImageToZero/Provision fixes). EffectiveQueuePlacement() still silently downgrades
		// to GraphicsOnly on a device whose
		// queueSet collapses to one real queue family (this Mac's MoltenVK today), where Heft buys
		// zero actual overlap and only adds overhead.
		graph::QueuePlacementMode queuePlacement{graph::QueuePlacementMode::Heft};

		// When queuePlacement != GraphicsOnly but the device's queueSet collapses to a single
		// real queue family (DistinctQueueFamilies, Execution.hpp -- this Mac's MoltenVK today),
		// ForceDomain/Heft buy zero actual overlap and only add overhead (extra barriers,
		// same-queue semaphore waits that are trivially satisfied but still cost a wait). Engine
		// silently downgrades to GraphicsOnly in that case unless this is set -- it exists purely
		// to let this Mac still exercise QueueRecorder's segment-splitting machinery on request.
		bool splitAliasedQueues{false};

		static EngineOptions FromArgs(int argc, char** argv) {
			ArgparseManager argManager;
			argManager.Initialize();
			argManager.Parse(argc, argv);

			EngineOptions opts;
			opts.headless = argManager.GetHeadless();
			opts.maxFrames = argManager.GetMaxFrames();
			opts.configFile = argManager.GetConfigFile();
			opts.appName = argManager.GetAppName();
			opts.renderTerrainMap = argManager.GetRenderTerrainMap();
			opts.terrainMapPath = argManager.GetTerrainMapPath();
			opts.aggressiveValidation = argManager.GetAggressiveValidation();
			opts.printRenderGraph = argManager.GetPrintRenderGraph();
			opts.queuePlacement = argManager.GetQueuePlacement();
			opts.splitAliasedQueues = argManager.GetSplitAliasedQueues();
			if (opts.renderTerrainMap || opts.printRenderGraph) {
				opts.headless = true;
			}
			return opts;
		}
	};

	// Double-buffering data to prevent CPU/GPU stalling
	struct FrameData {
		vk::CommandPool   commandPool;
		vk::CommandBuffer commandBuffer;
		vk::Semaphore     swapchainSemaphore; // Signaled when image is acquired
		vk::Semaphore     renderSemaphore;    // Signaled when rendering finishes
	};

	class Engine {
	public:
		void Init(const EngineOptions& opts = {});
		void Run();
		void Cleanup();

		const EngineOptions& GetOptions() const { return options; }

		uint32_t GetValidationErrorCount() const { return validationErrorCount; }

		uint32_t GetValidationWarningCount() const { return validationWarningCount; }

		static VKAPI_ATTR VkBool32 VKAPI_CALL VulkanDebugCallback(
			VkDebugUtilsMessageSeverityFlagBitsEXT      messageSeverity,
			VkDebugUtilsMessageTypeFlagsEXT             messageType,
			const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
			void*                                       pUserData
		);

		vk::Instance GetInstance() const { return instance; }

		vk::PhysicalDevice GetPhysicalDevice() const { return chosenGPU; }

		vk::Device GetDevice() const { return device; }

		vk::Queue GetGraphicsQueue() const { return graphicsQueue; }

		uint32_t GetGraphicsQueueFamily() const { return graphicsQueueFamily; }

		vk::Queue GetComputeQueue() const { return computeQueue; }

		uint32_t GetComputeQueueFamily() const { return computeQueueFamily; }

		vk::Queue GetTransferQueue() const { return transferQueue; }

		uint32_t GetTransferQueueFamily() const { return transferQueueFamily; }

		// What TerrainManager::PollReadbackData compares a pending readback's frame index
		// against -- exposed so a caller outside Engine (tests, mainly) can poll it the same
		// way UpdateCamera does internally.
		vk::Semaphore GetFrameTimelineSemaphore() const { return frameTimelineSemaphore; }

		const graph::QueueSet& GetQueueSet() const { return queueSet; }

		VmaAllocator GetAllocator() const { return allocator; }

		vk::Extent2D GetSwapchainExtent() const {
			return vk::Extent2D{vkbSwapchain.extent.width, vkbSwapchain.extent.height};
		}

		vk::Format GetSwapchainFormat() const { return static_cast<vk::Format>(vkbSwapchain.image_format); }

		vk::PipelineCache GetPipelineCache() const { return pipelineCache; }

		ShaderWatcher& GetShaderWatcher() { return shaderWatcher; }

		ImGuiManager& GetImGuiManager() { return imguiManager; }

		const ImGuiManager& GetImGuiManager() const { return imguiManager; }

		ConfigManager& GetConfigManager() { return configManager; }

		const ConfigManager& GetConfigManager() const { return configManager; }

		ServiceLocator& GetServiceLocator() { return serviceLocator; }

		const ServiceLocator& GetServiceLocator() const { return serviceLocator; }

		template <typename T>
		std::shared_ptr<T> GetService() {
			return serviceLocator.Get<T>();
		}

		void SetFov(float fov) {
			camera.baseFov = fov;
			if (camera.mode == CameraMode::Instant) {
				camera.fov = fov;
			}
		}

		float GetFov() const { return camera.baseFov; }

		CameraData& GetCamera() { return camera; }

		const CameraData& GetCamera() const { return camera; }

		LightManager& GetLightManager() { return lightManager; }

		const LightManager& GetLightManager() const { return lightManager; }

		MaterialManager& GetMaterialManager() { return materialManager; }

		const MaterialManager& GetMaterialManager() const { return materialManager; }

		LightningManager& GetLightningManager() { return lightningManager; }

		const LightningManager& GetLightningManager() const { return lightningManager; }

		AudioManager& GetAudioManager() { return audioManager; }

		const AudioManager& GetAudioManager() const { return audioManager; }

		FoliageManager& GetFoliageManager() { return foliageManager; }

		const FoliageManager& GetFoliageManager() const { return foliageManager; }

		ParticleManager& GetParticleManager() { return particleManager; }

		const ParticleManager& GetParticleManager() const { return particleManager; }

		AtmosphereManager& GetAtmosphereManager() { return atmosphereManager; }

		const AtmosphereManager& GetAtmosphereManager() const { return atmosphereManager; }

		VolumetricLightingManager& GetVolumetricLightingManager() { return volumetricLightingManager; }

		const VolumetricLightingManager& GetVolumetricLightingManager() const { return volumetricLightingManager; }

		CloudLightingManager& GetCloudLightingManager() { return cloudLightingManager; }

		const CloudLightingManager& GetCloudLightingManager() const { return cloudLightingManager; }

		void UpdateCamera(float deltaTime);

		void SetInputHandler(std::shared_ptr<IInputHandler> handler) { inputHandler = std::move(handler); }

		template <InputHandlerConcept T, typename... Args>
		void SetInputHandler(Args&&... args) {
			if constexpr (std::derived_from<T, IInputHandler>) {
				inputHandler = std::make_shared<T>(std::forward<Args>(args)...);
			} else {
				inputHandler = std::make_shared<InputHandlerAdapter<T>>(T(std::forward<Args>(args)...));
			}
		}

		std::shared_ptr<IInputHandler> GetInputHandler() const { return inputHandler; }

		template <InputHandlerConcept T, typename... Args>
		static void SetDefaultInputHandlerType(Args&&... args) {
			brassica::SetDefaultInputHandlerType<T>(std::forward<Args>(args)...);
		}

		void OnFramebufferResize(int width, int height);

		entt::registry& GetRegistry() { return registry; }

		const entt::registry& GetRegistry() const { return registry; }

		void AddSystemHandler(std::shared_ptr<SystemHandler> handler);

		template <typename T, typename... Args>
		std::shared_ptr<T> AddSystemHandler(Args&&... args) {
			auto handler = std::make_shared<T>(std::forward<Args>(args)...);
			AddSystemHandler(handler);
			return handler;
		}

		const std::vector<std::shared_ptr<SystemHandler>>& GetSystemHandlers() const { return systemHandlers; }

		graph::PhysicalResourceRegistry& GetPhysicalRegistry() { return physicalRegistry; }

		const graph::PhysicalResourceRegistry& GetPhysicalRegistry() const { return physicalRegistry; }

		TerrainManager& GetTerrainManager() { return terrainManager; }

		const TerrainManager& GetTerrainManager() const { return terrainManager; }

	private:
		void InitWindow();
		bool InitVulkan();
		void InitSwapchain();
		void InitCommands();
		void InitSyncStructures();

		void RecreateSwapchain();
		void DrawFrame();

		// options.queuePlacement, downgraded to GraphicsOnly when the device's queue families
		// collapse to one real queue and options.splitAliasedQueues wasn't set to override that
		// -- see EngineOptions::splitAliasedQueues' own comment. Computed fresh each call rather
		// than cached: queueSet never changes after InitVulkan, so this is cheap and avoids a
		// second piece of state that could drift from options.queuePlacement itself.
		[[nodiscard]] graph::QueuePlacementMode EffectiveQueuePlacement() const;

		GLFWwindow* window{nullptr};
		uint32_t    frameNumber{0};
		vk::Extent2D lastSwapchainExtent{0, 0};
		bool         hasRenderedFrame{false};
		FrameData   frames[FRAME_OVERLAP]; // brassica::FRAME_OVERLAP, EngineConstants.hpp

		// Vulkan Core
		vkb::Instance              vkbInst{};
		vkb::Device                vkbDevice{};
		vk::Instance               instance{nullptr};
		vk::PhysicalDevice         chosenGPU{nullptr};
		vk::Device                 device{nullptr};
		vk::PipelineCache          pipelineCache{nullptr};
		vk::SurfaceKHR             surface{nullptr};
		vk::Queue                  graphicsQueue{nullptr};
		uint32_t                   graphicsQueueFamily{0};
		vk::Queue                  computeQueue{nullptr};
		uint32_t                   computeQueueFamily{0};
		vk::Queue                  transferQueue{nullptr};
		uint32_t                   transferQueueFamily{0};
		graph::QueueSet            queueSet{};
		vkb::Swapchain             vkbSwapchain{};
		std::vector<vk::Image>     swapchainImages;
		std::vector<vk::ImageView> swapchainImageViews;
		std::vector<vk::Semaphore> swapchainRenderSemaphores;
		vk::Semaphore              frameTimelineSemaphore{nullptr};

		bool windowResized{false};
		// Set by DrawFrame on an unrecoverable failure (frame graph compile/execute throwing, or a
		// real swapchain acquire error -- not the routine eOutOfDateKHR/eSuboptimalKHR cases, which
		// RecreateSwapchain already handles). These are deterministic bugs, not transient hiccups:
		// retrying next frame just reproduces the identical failure and logs it again forever, so
		// Run() checks this to stop cleanly instead of spamming the same error every frame.
		bool       fatalErrorEncountered{false};
		CameraData camera{};
		double     lastFrameTime{0.0};
		double     simulationTime{0.0};
		double     lastMouseX{0.0};
		double     lastMouseY{0.0};
		bool       firstMouse{true};
		bool       pauseState{false};

		std::shared_ptr<IInputHandler> inputHandler{nullptr};

		LightManager      lightManager;
		LightningManager  lightningManager;
		AudioManager      audioManager;
		FoliageManager    foliageManager;
		MaterialManager   materialManager;
		ParticleManager   particleManager;
		GltfModelManager  gltfModelManager;
		ModelRegistry     modelRegistry;
		DecorAccelerationStructure decorAS;
		TerrainChunkAccelerationStructure terrainAS;
		ModelInstanceManager modelInstanceManager;
		TextureDumpService   textureDumpService;
		// Populated from RegisterProceduralArchetypes()'s return value -- Stage 5.2's
		// DecorPopulationNode needs these base model indices and queries them via ServiceLocator
		// (ProceduralArchetypeCatalog.hpp), same pattern as modelRegistry/modelInstanceManager
		// below.
		ProceduralArchetypeIndices proceduralArchetypeIndices;
		AtmosphereManager         atmosphereManager;
		VolumetricLightingManager volumetricLightingManager;
		CloudLightingManager      cloudLightingManager;

		// Live atmosphere tuning values: per-frame source of truth for the AtmosphereUBO (set 0,
		// binding 4) and for the 3 LUT nodes' AtmosphereRegenerationState throttle
		// (NodeFrameParams::atmosphere). atmosphereManager.ApplyTo(atmosphere) (DrawFrame) is
		// the UI-editable hook into this struct's cloud/sky-optics subset; water-specific
		// fields here are untouched by that and keep their derived defaults.
		AtmospherePushConstants atmosphere{};

		// Loaded once in Init() via dls.init(instance, device) -- the shared source of every
		// dynamically-loaded extension function pointer (e.g. vkCmdDrawMeshTasksEXT) handed to
		// nodes through NodeServices::dispatchLoader, not owned by any one feature.
		DispatchLoaderDynamic dls;

		TerrainManager terrainManager;

		uint32_t     globalSeed{0};
		std::mt19937 rng;

		// Vulkan Memory Allocator
		VmaAllocator allocator{VK_NULL_HANDLE};

		// Frame set (set 0): persistent engine-wide bindings for FrameUBO, LightingUBO, ClusterGridBuffer
		// (CpuLightsBuffer/GpuLightsBuffer moved to the bindless catalog, binding 6 -- see
		// resources/core.hpp's comment on the split)
		vk::DescriptorSetLayout frameSetLayout{nullptr};
		vk::DescriptorPool      frameDescriptorPool{nullptr};

		vk::Buffer    frameUboBuffers[FRAME_OVERLAP]{nullptr, nullptr};
		VmaAllocation frameUboAllocations[FRAME_OVERLAP]{nullptr, nullptr};
		void*         frameUboMapped[FRAME_OVERLAP]{nullptr, nullptr};

		vk::Buffer    lightingUboBuffers[FRAME_OVERLAP]{nullptr, nullptr};
		VmaAllocation lightingUboAllocations[FRAME_OVERLAP]{nullptr, nullptr};
		void*         lightingUboMapped[FRAME_OVERLAP]{nullptr, nullptr};

		vk::Buffer    atmosphereUboBuffers[FRAME_OVERLAP]{nullptr, nullptr};
		VmaAllocation atmosphereUboAllocations[FRAME_OVERLAP]{nullptr, nullptr};
		void*         atmosphereUboMapped[FRAME_OVERLAP]{nullptr, nullptr};

		vk::Buffer    clusterGridBuffers[FRAME_OVERLAP]{nullptr, nullptr};
		VmaAllocation clusterGridAllocations[FRAME_OVERLAP]{nullptr, nullptr};

		vk::Buffer    autoExposureBuffers[FRAME_OVERLAP]{nullptr, nullptr};
		VmaAllocation autoExposureAllocations[FRAME_OVERLAP]{nullptr, nullptr};
		void*         autoExposureMapped[FRAME_OVERLAP]{nullptr, nullptr};

		vk::Buffer    cdlGradingBuffers[FRAME_OVERLAP]{nullptr, nullptr};
		VmaAllocation cdlGradingAllocations[FRAME_OVERLAP]{nullptr, nullptr};
		void*         cdlGradingMapped[FRAME_OVERLAP]{nullptr, nullptr};

		// LightningStrikePool (frame set binding 7): a single persistent allocation, NOT one per
		// FRAME_OVERLAP slot like every buffer above -- it's 100% GPU-owned state that must
		// survive across frames unmodified by anything on the CPU side, same reasoning as
		// TerrainReadbackStaging's single handle. Every frameDescriptorSets[i] below points its
		// binding 7 at this same buffer.
		vk::Buffer    lightningStrikePoolBuffer{nullptr};
		VmaAllocation lightningStrikePoolAllocation{nullptr};

		// AutoExposureStateBuffer (frame set binding 8): same single-persistent-allocation
		// reasoning as lightningStrikePoolBuffer above -- bloom_downsample.comp's update_layer_ae
		// owns this (adaptedLuminance/stats/EMAs/autoUchimura*/histogram) and it must evolve as
		// one continuous sequence across frames, not get split per FRAME_OVERLAP slot the way
		// autoExposureBuffers[] (now tunables-only) still is. mapped so Engine::DrawFrame can
		// cheaply copy it into s_exposureStateReadback for the Lighting widget's live display.
		vk::Buffer    autoExposureStateBuffer{nullptr};
		VmaAllocation autoExposureStateAllocation{nullptr};
		void*         autoExposureStateMapped{nullptr};

		vk::DescriptorSet frameDescriptorSets[FRAME_OVERLAP]{nullptr, nullptr};

		void InitFrameSet();
		void CleanupFrameSet();
		static constexpr std::uint32_t kBindlessSamplerCount = 6;

		vk::DescriptorSetLayout bindlessSetLayout{nullptr};
		vk::DescriptorPool      bindlessDescriptorPool{nullptr};
		vk::DescriptorSet       bindlessDescriptorSet{nullptr};
		vk::Sampler                    bindlessSamplers[kBindlessSamplerCount]{};
		std::uint32_t           maxBindlessSampledImages{0};

		void InitGlobalDescriptors();
		void CleanupGlobalDescriptors();

		FrameData& GetCurrentFrame() { return frames[frameNumber % FRAME_OVERLAP]; }

		graph::PhysicalResourceRegistry physicalRegistry;
		render::PipelineLibrary         pipelineLibrary;

		// Only Init()'d/used once options.queuePlacement != GraphicsOnly actually takes effect
		// (EffectiveQueuePlacement(), Engine.cpp) -- GraphicsOnly's PhysicalExecutionBackend path
		// never reads this at all. Persistent across frames by design: its three QueueLanes each
		// own FRAME_OVERLAP-bounded pools and one globally-monotonic timeline that must survive
		// frame-to-frame, unlike physicalRegistry's per-frame Provision() calls.
		graph::QueueRecorder queueRecorder;

		ImGuiManager        imguiManager;
		ServiceLocator      serviceLocator;
		EngineOptions       options{};
		uint32_t            validationErrorCount{0};
		uint32_t            validationWarningCount{0};
		ArgparseManager     argparseManager;
		ConfigManager       configManager;
		ShaderWatcher       shaderWatcher;
		enki::TaskScheduler taskScheduler;

		entt::registry                              registry;
		std::vector<std::shared_ptr<SystemHandler>> systemHandlers;
	};

} // namespace brassica
