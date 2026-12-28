#include "Engine.hpp"
#include "passes/scene/resources.hpp"
#include "render/DebugLabel.hpp"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

#include "spdlog/spdlog.h"

#include "graph/Dot.hpp"
#include "graph/PhysicalExecutionBackend.hpp"
#include "graph/Util.hpp"
#include "passes/biome/resources.hpp"
#include "passes/clouds/resources.hpp"
#include "passes/model/ManifoldTreeAsset.hpp"
#include "passes/model/ModelAsset.hpp"
#include "passes/model/ProceduralArchetypeCatalog.hpp"
#include "passes/model/ProceduralTreeAsset.hpp"
#include "passes/terrain/resources.hpp"
#include "passes/terrain/TerrainMapExporter.hpp"
#include "types/AutoExposureData.hpp"
#include "types/CdlGradingData.hpp"
#include <glm/gtc/matrix_transform.hpp>

namespace brassica {

	void Engine::OnFramebufferResize(int width, int height) {
		windowResized = true;
		if (inputHandler) {
			inputHandler->OnFramebufferSize(window, width, height);
		}
	}

	VKAPI_ATTR VkBool32 VKAPI_CALL Engine::VulkanDebugCallback(
		VkDebugUtilsMessageSeverityFlagBitsEXT      messageSeverity,
		VkDebugUtilsMessageTypeFlagsEXT             messageType,
		const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
		void*                                       pUserData
	) {
		auto* engine = static_cast<Engine*>(pUserData);

		if (messageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
			spdlog::error("[Vulkan Validation Error] {}", pCallbackData->pMessage);
			if (engine)
				engine->validationErrorCount++;
		} else if (messageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
			spdlog::warn("[Vulkan Validation Warning] {}", pCallbackData->pMessage);
			if (engine)
				engine->validationWarningCount++;
		} else if (messageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
			spdlog::info("[Vulkan Validation Info] {}", pCallbackData->pMessage);
		} else {
			spdlog::debug("[Vulkan Validation Debug] {}", pCallbackData->pMessage);
		}

		return VK_FALSE;
	}

	void Engine::InitWindow() {
		if (options.headless) {
			window = nullptr;
			return;
		}

		// unsetenv("WAYLAND_DISPLAY");

		if (!glfwInit()) {
			const char* desc;
			glfwGetError(&desc);
			spdlog::critical("glfwInit failed: {}", desc ? desc : "Unknown");
			std::exit(-1);
		}

		glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
		glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
		window = glfwCreateWindow(1280, 720, "Brassica Engine", nullptr, nullptr);

		if (!window) {
			const char* desc;
			glfwGetError(&desc);
			spdlog::critical("glfwCreateWindow failed: {}", desc ? desc : "Unknown");
			std::exit(-1);
		}

		glfwSetWindowUserPointer(window, this);

		glfwSetFramebufferSizeCallback(window, [](GLFWwindow* w, int width, int height) {
			auto* engine = static_cast<Engine*>(glfwGetWindowUserPointer(w));
			if (engine) {
				engine->OnFramebufferResize(width, height);
			}
		});

		glfwSetKeyCallback(window, [](GLFWwindow* w, int key, int scancode, int action, int mods) {
			auto* engine = static_cast<Engine*>(glfwGetWindowUserPointer(w));
			if (engine) {
				engine->GetImGuiManager().OnKey(key, action);
				if (engine->GetInputHandler()) {
					engine->GetInputHandler()->OnKey(w, key, scancode, action, mods);
				}
			}
		});

		glfwSetMouseButtonCallback(window, [](GLFWwindow* w, int button, int action, int mods) {
			auto* engine = static_cast<Engine*>(glfwGetWindowUserPointer(w));
			if (engine && engine->GetInputHandler()) {
				engine->GetInputHandler()->OnMouseButton(w, button, action, mods);
			}
		});

		glfwSetCursorPosCallback(window, [](GLFWwindow* w, double xpos, double ypos) {
			auto* engine = static_cast<Engine*>(glfwGetWindowUserPointer(w));
			if (engine && engine->GetInputHandler()) {
				engine->GetInputHandler()->OnCursorPos(w, xpos, ypos);
			}
		});

		glfwSetScrollCallback(window, [](GLFWwindow* w, double xoffset, double yoffset) {
			auto* engine = static_cast<Engine*>(glfwGetWindowUserPointer(w));
			if (engine && engine->GetInputHandler()) {
				engine->GetInputHandler()->OnScroll(w, xoffset, yoffset);
			}
		});
	}

	void Engine::InitSwapchain() {
		vkb::SwapchainBuilder swapchainBuilder{chosenGPU, device, surface};
		auto                  swap_ret = swapchainBuilder
							.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
							.set_desired_present_mode(VK_PRESENT_MODE_MAILBOX_KHR)
							.add_fallback_present_mode(VK_PRESENT_MODE_IMMEDIATE_KHR)
							.add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR)
							.set_desired_extent(1280, 720)
							.add_image_usage_flags(
								VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
							)
							.build();

		if (!swap_ret) {
			spdlog::error("Failed to create swapchain: {}", swap_ret.error().message());
			return;
		}

		vkbSwapchain = swap_ret.value();

		auto raw_images = vkbSwapchain.get_images().value();
		swapchainImages.assign(raw_images.begin(), raw_images.end());

		auto raw_image_views = vkbSwapchain.get_image_views().value();
		swapchainImageViews.assign(raw_image_views.begin(), raw_image_views.end());

		for (auto sem : swapchainRenderSemaphores) {
			if (sem)
				device.destroySemaphore(sem);
		}
		swapchainRenderSemaphores.clear();

		vk::SemaphoreCreateInfo semaphoreCreateInfo{};
		for (size_t i = 0; i < swapchainImages.size(); i++) {
			swapchainRenderSemaphores.push_back(device.createSemaphore(semaphoreCreateInfo));
		}
	}

	void Engine::RecreateSwapchain() {
		int width = 0, height = 0;
		glfwGetFramebufferSize(window, &width, &height);
		while (width == 0 || height == 0) {
			glfwGetFramebufferSize(window, &width, &height);
			glfwWaitEvents();
		}

		device.waitIdle();

		for (auto view : swapchainImageViews) {
			device.destroyImageView(view);
		}
		swapchainImageViews.clear();
		swapchainImages.clear();

		vkb::SwapchainBuilder swapchainBuilder{chosenGPU, device, surface};
		auto                  swap_ret = swapchainBuilder
							.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
							.set_desired_present_mode(VK_PRESENT_MODE_MAILBOX_KHR)
							.add_fallback_present_mode(VK_PRESENT_MODE_IMMEDIATE_KHR)
							.add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR)
							.set_desired_extent(static_cast<uint32_t>(width), static_cast<uint32_t>(height))
							.set_old_swapchain(vkbSwapchain)
							.add_image_usage_flags(
								VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
							)
							.build();

		if (!swap_ret) {
			spdlog::error("Failed to recreate swapchain: {}", swap_ret.error().message());
			return;
		}

		if (vkbSwapchain.swapchain != VK_NULL_HANDLE) {
			vkb::destroy_swapchain(vkbSwapchain);
		}
		vkbSwapchain = swap_ret.value();

		auto raw_images = vkbSwapchain.get_images().value();
		swapchainImages.assign(raw_images.begin(), raw_images.end());

		auto raw_image_views = vkbSwapchain.get_image_views().value();
		swapchainImageViews.assign(raw_image_views.begin(), raw_image_views.end());

		windowResized = false;
	}

	void Engine::InitCommands() {
		vk::CommandPoolCreateInfo commandPoolCreateInfo{};
		commandPoolCreateInfo.setQueueFamilyIndex(graphicsQueueFamily);
		commandPoolCreateInfo.setFlags(vk::CommandPoolCreateFlagBits::eResetCommandBuffer);

		for (int i = 0; i < FRAME_OVERLAP; i++) {
			frames[i].commandPool = device.createCommandPool(commandPoolCreateInfo);

			vk::CommandBufferAllocateInfo cmdAllocInfo{};
			cmdAllocInfo.setCommandPool(frames[i].commandPool);
			cmdAllocInfo.setCommandBufferCount(1);
			cmdAllocInfo.setLevel(vk::CommandBufferLevel::ePrimary);

			frames[i].commandBuffer = device.allocateCommandBuffers(cmdAllocInfo).front();
		}
	}

	void Engine::InitSyncStructures() {
		vk::SemaphoreTypeCreateInfo typeInfo{};
		typeInfo.setSemaphoreType(vk::SemaphoreType::eTimeline);
		typeInfo.setInitialValue(0);

		vk::SemaphoreCreateInfo timelineCreateInfo{};
		timelineCreateInfo.setPNext(&typeInfo);
		frameTimelineSemaphore = device.createSemaphore(timelineCreateInfo);

		vk::SemaphoreCreateInfo semaphoreCreateInfo{};

		for (int i = 0; i < FRAME_OVERLAP; i++) {
			frames[i].swapchainSemaphore = device.createSemaphore(semaphoreCreateInfo);
		}
	}

	void Engine::AddSystemHandler(std::shared_ptr<SystemHandler> handler) {
		if (!handler) {
			return;
		}
		systemHandlers.push_back(handler);
		if (device) {
			render::NodeServices nodeServices{
				.device = device,
				.pipelineLibrary = &pipelineLibrary,
				.shaderWatcher = &shaderWatcher,
				.dispatchLoader = &dls,
				.physicalRegistry = &physicalRegistry,
				.swapchainFormat = GetSwapchainFormat(),
			};
			handler->InitNode(nodeServices);

			FrameDetails details{
				.deltaTime = 0.0f,
				.totalTime = glfwGetTime(),
				.frameIndex = frameNumber,
				.camera = &camera,
			};
			handler->Setup(*this, details);
		}
	}

	void Engine::Cleanup() {
		if (device) {
			device.waitIdle();
		}

		for (auto& handler : systemHandlers) {
			if (handler) {
				if (device) {
					handler->DestroyNode(device);
				}
				handler->Cleanup(*this);
			}
		}
		systemHandlers.clear();
		registry.clear();

		if (device) {
			audioManager.Shutdown();
			particleManager.Shutdown();
			imguiManager.Shutdown();
			shaderWatcher.StopWatching();

			// Must run before vmaDestroyAllocator/device.destroy() below -- PhysicalTexture's
			// destructor calls device.destroyImageView and vmaDestroyImage on whatever the
			// registry still owns (G-buffer textures, the gradient background, ...).
			physicalRegistry.Reset();
			queueRecorder.Destroy();

			decorAS.Destroy();
			terrainAS.Destroy();

			pipelineLibrary.Reset();
			render::EngineNodeRegistry::Instance().DestroyAll(device);

			CleanupFrameSet();
			CleanupGlobalDescriptors();

			for (int i = 0; i < FRAME_OVERLAP; i++) {
				device.destroySemaphore(frames[i].swapchainSemaphore);
				device.destroyCommandPool(frames[i].commandPool);
			}

			if (frameTimelineSemaphore) {
				device.destroySemaphore(frameTimelineSemaphore);
				frameTimelineSemaphore = nullptr;
			}

			terrainManager.Cleanup();

			for (auto sem : swapchainRenderSemaphores) {
				if (sem)
					device.destroySemaphore(sem);
			}
			swapchainRenderSemaphores.clear();

			for (auto view : swapchainImageViews) {
				device.destroyImageView(view);
			}
			if (vkbSwapchain.swapchain != VK_NULL_HANDLE) {
				vkb::destroy_swapchain(vkbSwapchain);
				vkbSwapchain = {};
			}

			if (allocator != VK_NULL_HANDLE) {
				vmaDestroyAllocator(allocator);
				allocator = VK_NULL_HANDLE;
			}

			if (pipelineCache) {
				size_t cacheSize = 0;
				if (device.getPipelineCacheData(pipelineCache, &cacheSize, nullptr) == vk::Result::eSuccess &&
				    cacheSize > 0) {
					std::vector<char> cacheData(cacheSize);
					if (device.getPipelineCacheData(pipelineCache, &cacheSize, cacheData.data()) ==
					    vk::Result::eSuccess) {
						std::ofstream outFile("pipeline_cache.bin", std::ios::binary);
						if (outFile.is_open()) {
							outFile.write(cacheData.data(), static_cast<std::streamsize>(cacheData.size()));
							spdlog::info("Saved pipeline cache data ({} bytes).", cacheSize);
						}
					}
				}
				device.destroyPipelineCache(pipelineCache);
				pipelineCache = nullptr;
			}

			render::DebugLabels::Reset();
			device.destroy();
			instance.destroySurfaceKHR(surface);
			vkb::destroy_instance(vkbInst);
		}

		if (window) {
			glfwDestroyWindow(window);
			glfwTerminate();
		}
	}

	void Engine::Init(const EngineOptions& opts) {
		ServiceLocator::SetInstance(&serviceLocator);

		options = opts;

		if (!inputHandler) {
			inputHandler = CreateDefaultInputHandler();
		}

		taskScheduler.Initialize();

		InitWindow();
		if (!InitVulkan()) {
			spdlog::error("Vulkan initialization failed; engine cannot start.");
			return;
		}
		InitSwapchain();
		InitCommands();
		InitSyncStructures();

		std::random_device rd;
		globalSeed = rd();
		rng.seed(globalSeed);

		InitFrameSet();
		InitGlobalDescriptors();

		std::string shaderDir = "shaders";
		if (!std::filesystem::exists(shaderDir)) {
			if (std::filesystem::exists("bin/shaders")) {
				shaderDir = "bin/shaders";
			} else if (std::filesystem::exists(std::string(BRASSICA_BUILD_DIR) + "/bin/shaders")) {
				shaderDir = std::string(BRASSICA_BUILD_DIR) + "/bin/shaders";
			} else if (std::filesystem::exists(std::string(BRASSICA_BUILD_DIR) + "/../shaders")) {
				shaderDir = std::string(BRASSICA_BUILD_DIR) + "/../shaders";
			}
		}
		shaderWatcher.WatchDirectory(shaderDir);

		dls.init(instance, device);
		render::DebugLabels::Init(&dls);

		decorAS.Init(device, allocator, &dls, physicalRegistry.ConcurrentFamilies());
		terrainAS.Init(
			device,
			allocator,
			&dls,
			physicalRegistry.ConcurrentFamilies(),
			constants::Class::Terrain::ChunkManager::MaxAllocatedChunks,
			constants::Class::Terrain::ChunkManager::ChunkDimension
		);
		// Registered once, here -- unlike TerrainTLAS's old every-frame re-registration (needed
		// pre-update-after-bind to guarantee the descriptor write landed before any command
		// buffer read it), DecorTLAS's handle never changes after this (same object, rebuilt in
		// place every frame by DecorTlasNode), and descriptorBindingAccelerationStructureUpdateAfterBind
		// is now enabled for this binding, so one registration suffices.
		physicalRegistry.RegisterImportedAccelerationStructure<DecorTLAS>(decorAS.GetTLAS());

		// Simple constant seed, not a real terrain query -- no node/pipeline exists yet at this
		// point in Init, so there's no cheap way to ask the GPU what's actually there. The
		// existing per-frame readback-driven ground snap (UpdateCamera, via TerrainManager::
		// GetCachedGroundHeight) corrects this within the first frame or two, the same way
		// free-fly ground clamping already behaves reactively.
		constexpr float kInitialTerrainHeight = 0.0f;
		camera.position.y = kInitialTerrainHeight + 2.0f;

		float altitude = std::max(10.0, camera.position.y);
		float horizonDist = std::sqrt(altitude * (2.0f * FAKE_PLANET_RADIUS + altitude));
		camera.farPlane = std::max(32768.0f, horizonDist + 20000.0f);

		terrainManager.Init(
			device,
			allocator,
			constants::Class::Terrain::DefaultMaxLODs,
			constants::Class::Terrain::BaseTexelSize,
			physicalRegistry.ConcurrentFamilies()
		);
		// One-time: unlike AutoExposureBuffer (a different real handle per FRAME_OVERLAP slot,
		// re-imported every frame), this staging buffer's handle never changes once
		// TerrainManager::Init allocates it, so there's nothing to refresh.
		physicalRegistry.RegisterImportedBuffer<TerrainReadbackStaging>(
			terrainManager.GetReadbackStagingBuffer(),
			graph::ResourceDesc{
				.kind = graph::ResourceDesc::Kind::Buffer,
				.usageMask = static_cast<std::uint32_t>(vk::BufferUsageFlagBits::eTransferDst),
				.byteSize = TerrainManager::kReadbackStagingBytes,
			},
			false
		);

		render::NodeServices nodeServices{
			.device = device,
			.pipelineLibrary = &pipelineLibrary,
			.shaderWatcher = &shaderWatcher,
			.dispatchLoader = &dls,
			.physicalRegistry = &physicalRegistry,
			.swapchainFormat = GetSwapchainFormat(),
		};
		// Concrete evidence the CRTP registrar (render::NodeRegistrar<T>, include/render/
		// NodeLifecycle.hpp) actually survived static-library linking under this build's LTO
		// (CMAKE_INTERPROCEDURAL_OPTIMIZATION) rather than being silently stripped -- not just
		// "it compiled." One entry per node listed in include/passes/AllNodes.hpp.
		spdlog::info(
			"EngineNodeRegistry: {} auto-registered node type(s)",
			render::EngineNodeRegistry::Instance().RegisteredTypeCount()
		);
		render::EngineNodeRegistry::Instance().CreateAll();
		render::EngineNodeRegistry::Instance().InitAll(nodeServices);

		{
			float altitude = std::max(10.0, camera.position.y);
			float horizonDist = std::sqrt(altitude * (2.0f * FAKE_PLANET_RADIUS + altitude));
			camera.farPlane = std::max(32768.0f, horizonDist + 20000.0f);
		}
		camera.UpdateMatrices(16.0f / 9.0f);
		lastFrameTime = glfwGetTime();

		shaderWatcher.Initialize();
		pipelineLibrary.Initialize();
		terrainManager.Initialize();
		physicalRegistry.Initialize();

		imguiManager.InitVulkanAndGlfw(
			window,
			instance,
			chosenGPU,
			device,
			graphicsQueueFamily,
			graphicsQueue,
			GetSwapchainFormat(),
			static_cast<uint32_t>(swapchainImages.size())
		);

		argparseManager.Initialize();
		serviceLocator.Provide<ArgparseManager>(
			std::shared_ptr<ArgparseManager>(&argparseManager, [](ArgparseManager*) {})
		);

		configManager.SetApplicationName(options.appName);
		configManager.Initialize();
		if (!options.configFile.empty()) {
			configManager.LoadFromFile(options.configFile);
		}
		serviceLocator.Provide<ConfigManager>(std::shared_ptr<ConfigManager>(&configManager, [](ConfigManager*) {}));
		serviceLocator.Provide<CameraData>(std::shared_ptr<CameraData>(&camera, [](CameraData*) {}));

		audioManager.Initialize();
		serviceLocator.Provide<IAudioManager>(std::shared_ptr<IAudioManager>(&audioManager, [](IAudioManager*) {}));
		serviceLocator.Provide<AudioManager>(std::shared_ptr<AudioManager>(&audioManager, [](AudioManager*) {}));

		lightManager.Initialize();
		serviceLocator.Provide<ILightManager>(std::shared_ptr<ILightManager>(&lightManager, [](ILightManager*) {}));
		serviceLocator.Provide<LightManager>(std::shared_ptr<LightManager>(&lightManager, [](LightManager*) {}));

		foliageManager.Initialize();
		serviceLocator.Provide<IFoliageManager>(std::shared_ptr<IFoliageManager>(&foliageManager, [](IFoliageManager*) {
		}));
		serviceLocator.Provide<FoliageManager>(std::shared_ptr<FoliageManager>(&foliageManager, [](FoliageManager*) {
		}));

		materialManager.Initialize();
		serviceLocator.Provide<IMaterialManager>(
			std::shared_ptr<IMaterialManager>(&materialManager, [](IMaterialManager*) {})
		);
		serviceLocator.Provide<MaterialManager>(
			std::shared_ptr<MaterialManager>(&materialManager, [](MaterialManager*) {})
		);

		// Stage 2: ModelRegistry is producer-agnostic -- GltfModelManager (a real glTF/GLB file)
		// is one producer, BuildProceduralTreeAsset() (a hand-built asset, no file/textures at
		// all) is another, proving the registry doesn't secretly assume glTF. Registered
		// unconditionally regardless of the glTF load's success: a failed load just leaves
		// cowAsset empty (0 meshlets), which registers as a harmless no-op model. Failed load
		// result intentionally unchecked here, same as the old single-model call -- a model
		// with GetTotalMeshletCount() == 0 already keeps ModelRenderNode inactive on its own.
		ModelAsset cowAsset;
		gltfModelManager.LoadFromFile("assets/cow.glb", physicalRegistry, materialManager, cowAsset);
		modelRegistry.RegisterAsset(cowAsset, "Cow");
		modelRegistry.RegisterAsset(BuildProceduralTreeAsset(), "Procedural Tree");
		modelRegistry.RegisterAsset(BuildManifoldTestTree(), "Manifold Test Tree");
		proceduralArchetypeIndices = RegisterProceduralArchetypes(modelRegistry, materialManager);
		serviceLocator.Provide<ModelRegistry>(std::shared_ptr<ModelRegistry>(&modelRegistry, [](ModelRegistry*) {}));
		serviceLocator.Provide<DecorAccelerationStructure>(
			std::shared_ptr<DecorAccelerationStructure>(&decorAS, [](DecorAccelerationStructure*) {})
		);
		serviceLocator.Provide<TerrainChunkAccelerationStructure>(
			std::shared_ptr<TerrainChunkAccelerationStructure>(&terrainAS, [](TerrainChunkAccelerationStructure*) {})
		);
		serviceLocator.Provide<ModelInstanceManager>(
			std::shared_ptr<ModelInstanceManager>(&modelInstanceManager, [](ModelInstanceManager*) {})
		);

		// Debug texture dump: click-a-button GPU->CPU copy + PNG export for world-state
		// textures (TextureDumpWidget, "Debug" category). Pre-registered, fixed list -- add
		// the next one as one more RegisterDumpable<K>() call. ClimateBiomeTexture/
		// TerrainWeatherBiomeTexture are TerrainBiomeNode's stable resolved outputs; the A/B
		// suffixed keys are its internal CA ping-pong state (either side is "real," neither is
		// uniquely "current" from outside that node), exposed separately rather than guessed at.
		textureDumpService.Init(device, graphicsQueue, graphicsQueueFamily, allocator, physicalRegistry);
		textureDumpService.RegisterDumpable<ClimateBiomeTexture>("Biome Map");
		textureDumpService.RegisterDumpable<WeatherTexture>("Weather/Cloud Coverage Map");
		textureDumpService.RegisterDumpable<TerrainWeatherMapATexture>("Weather CA State (A)");
		textureDumpService.RegisterDumpable<TerrainWeatherMapBTexture>("Weather CA State (B)");
		textureDumpService.RegisterDumpable<TerrainBiomeMapATexture>("Biome CA State (A)");
		textureDumpService.RegisterDumpable<TerrainBiomeMapBTexture>("Biome CA State (B)");
		textureDumpService.RegisterDumpable<TerrainShadowMap>("Terrain Shadow Map");
		textureDumpService.RegisterDumpable<CloudShadowMap>("Cloud Shadow Map");
		textureDumpService.RegisterDumpable<ShadingRateMap>("Shading Rate Map");
		serviceLocator.Provide<TextureDumpService>(
			std::shared_ptr<TextureDumpService>(&textureDumpService, [](TextureDumpService*) {})
		);
		serviceLocator.Provide<ProceduralArchetypeIndices>(
			std::shared_ptr<ProceduralArchetypeIndices>(&proceduralArchetypeIndices, [](ProceduralArchetypeIndices*) {})
		);

		particleManager.Initialize();
		serviceLocator.Provide<IParticleManager>(
			std::shared_ptr<IParticleManager>(&particleManager, [](IParticleManager*) {})
		);
		serviceLocator.Provide<ParticleManager>(
			std::shared_ptr<ParticleManager>(&particleManager, [](ParticleManager*) {})
		);

		atmosphereManager.Initialize();
		serviceLocator.Provide<AtmosphereManager>(
			std::shared_ptr<AtmosphereManager>(&atmosphereManager, [](AtmosphereManager*) {})
		);

		volumetricLightingManager.Initialize();
		serviceLocator.Provide<VolumetricLightingManager>(
			std::shared_ptr<VolumetricLightingManager>(&volumetricLightingManager, [](VolumetricLightingManager*) {})
		);

		cloudLightingManager.Initialize();
		serviceLocator.Provide<CloudLightingManager>(
			std::shared_ptr<CloudLightingManager>(&cloudLightingManager, [](CloudLightingManager*) {})
		);

		lightningManager.Initialize();
		serviceLocator.Provide<LightningManager>(
			std::shared_ptr<LightningManager>(&lightningManager, [](LightningManager*) {})
		);

		serviceLocator.Provide<ShaderWatcher>(std::shared_ptr<ShaderWatcher>(&shaderWatcher, [](ShaderWatcher*) {}));
		serviceLocator.Provide<render::PipelineLibrary>(
			std::shared_ptr<render::PipelineLibrary>(&pipelineLibrary, [](render::PipelineLibrary*) {})
		);
		serviceLocator.Provide<ITerrainManager>(std::shared_ptr<ITerrainManager>(&terrainManager, [](ITerrainManager*) {
		}));
		serviceLocator.Provide<TerrainManager>(std::shared_ptr<TerrainManager>(&terrainManager, [](TerrainManager*) {
		}));
		serviceLocator.Provide<graph::PhysicalResourceRegistry>(
			std::shared_ptr<graph::PhysicalResourceRegistry>(&physicalRegistry, [](graph::PhysicalResourceRegistry*) {})
		);
		serviceLocator.Provide<ImGuiManager>(std::shared_ptr<ImGuiManager>(&imguiManager, [](ImGuiManager*) {}));

		audioManager.LoadState(configManager);
		lightManager.LoadState(configManager);
		terrainManager.LoadState(configManager);
		particleManager.LoadState(configManager);
		atmosphereManager.LoadState(configManager);
		volumetricLightingManager.LoadState(configManager);
		cloudLightingManager.LoadState(configManager);
		lightningManager.LoadState(configManager);
		shaderWatcher.LoadState(configManager);
		pipelineLibrary.LoadState(configManager);
		physicalRegistry.LoadState(configManager);
		imguiManager.LoadState(configManager);

		FrameDetails initialDetails{
			.deltaTime = 0.0f,
			.totalTime = glfwGetTime(),
			.frameIndex = 0,
			.camera = &camera,
		};
		for (auto& handler : systemHandlers) {
			if (handler) {
				handler->InitNode(nodeServices);
				handler->Setup(*this, initialDetails);
			}
		}

		spdlog::info("Brassica Engine Initialized (headless: {}).", options.headless);
	}

	void Engine::UpdateCamera(float deltaTime) {
		// Poll GPU readback data first
		terrainManager.PollReadbackData(device);

		// Top of UpdateCamera:
		camera.lastWrapShiftX = 0.0;
		camera.pendingFlags   = kFrameFlagNone;

		terrainManager.PollReadbackData(device);
		glm::vec2 camPos2D(static_cast<float>(camera.position.x), static_cast<float>(camera.position.z));
		float     currentGroundHeight = terrainManager.GetInterpolatedGroundHeight(camPos2D, -1024.0f);

		auto* defaultHandler = dynamic_cast<DefaultInputHandler*>(inputHandler.get());

		if (defaultHandler) {
			if (defaultHandler->IsKeyJustPressed(GLFW_KEY_0)) {
				camera.isCaptured = !camera.isCaptured;
				if (window) {
					glfwSetInputMode(
						window,
						GLFW_CURSOR,
						camera.isCaptured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL
					);
				}
				firstMouse = true;
			}

			if (defaultHandler->IsKeyJustPressed(GLFW_KEY_EQUAL)) {
				camera.pendingFlags |= kFrameFlagModeChanged;

				camera.CycleMode();
				if (camera.mode == CameraMode::FirstPerson) {
					float groundSurfaceHeight = terrainManager.HasReadbackData() ? currentGroundHeight
																				 : std::max(currentGroundHeight, 0.0f);
					camera.position.y = groundSurfaceHeight + 3.0f;
					camera.velocity = glm::vec3(0.0f);
				}
				spdlog::info(
					"Camera mode switched to: {}",
					camera.mode == CameraMode::FirstPerson
						? "FirstPerson"
						: (camera.mode == CameraMode::Accelerated ? "Accelerated" : "Instant")
				);
			}

			if (defaultHandler->IsKeyJustPressed(GLFW_KEY_MINUS)) {
				camera.pendingFlags |= kFrameFlagModeChanged;
				if (camera.mode == CameraMode::FirstPerson) {
					camera.mode = CameraMode::Accelerated;
				} else {
					camera.mode = CameraMode::FirstPerson;
					float groundSurfaceHeight = terrainManager.HasReadbackData() ? currentGroundHeight
																				 : std::max(currentGroundHeight, 0.0f);
					camera.position.y = groundSurfaceHeight + 3.0f;
					camera.velocity = glm::vec3(0.0f);
				}
				spdlog::info(
					"Camera mode switched to: {}",
					camera.mode == CameraMode::FirstPerson
						? "FirstPerson"
						: (camera.mode == CameraMode::Accelerated ? "Accelerated" : "Instant")
				);
			}

			if (defaultHandler->IsKeyJustPressed(GLFW_KEY_PAGE_UP)) {
				camera.speed = std::min(camera.maxSpeed, camera.speed + camera.speedStep);
			}
			if (defaultHandler->IsKeyJustPressed(GLFW_KEY_PAGE_DOWN)) {
				camera.speed = std::max(camera.minSpeed, camera.speed - camera.speedStep);
			}
			if (defaultHandler->IsKeyJustPressed(GLFW_KEY_HOME)) {
				camera.speed = camera.defaultSpeed;
			}
			if (defaultHandler->IsKeyJustPressed(GLFW_KEY_END)) {
				camera.speed = camera.maxSpeed;
			}
		}

		glm::vec3 moveDir{0.0f};

		if (camera.isCaptured && defaultHandler) {
			auto [mx, my] = defaultHandler->GetCursorPos();
			if (firstMouse) {
				lastMouseX = mx;
				lastMouseY = my;
				firstMouse = false;
			}
			double dx = mx - lastMouseX;
			double dy = my - lastMouseY;
			lastMouseX = mx;
			lastMouseY = my;

			constexpr float sensitivity = 0.002f;
			constexpr float rollSpeed = 1.5f;

			camera.yaw  -= static_cast<float>(dx) * sensitivity;
			camera.pitch = std::clamp(camera.pitch - static_cast<float>(dy) * sensitivity, -1.55f, 1.55f);
			if (defaultHandler->IsKeyPressed(GLFW_KEY_Q)) camera.roll += rollSpeed * deltaTime;
			if (defaultHandler->IsKeyPressed(GLFW_KEY_E)) camera.roll -= rollSpeed * deltaTime;
			camera.UpdateOrientation(); // eliminates 1-frame orientation lag on moveDir

			if (defaultHandler->IsKeyPressed(GLFW_KEY_W)) {
				moveDir += camera.GetForward();
			}
			if (defaultHandler->IsKeyPressed(GLFW_KEY_S)) {
				moveDir -= camera.GetForward();
			}
			if (defaultHandler->IsKeyPressed(GLFW_KEY_A)) {
				moveDir -= camera.GetRight();
			}
			if (defaultHandler->IsKeyPressed(GLFW_KEY_D)) {
				moveDir += camera.GetRight();
			}

			if (defaultHandler->IsKeyPressed(GLFW_KEY_SPACE)) {
				moveDir += glm::vec3(0.0f, 1.0f, 0.0f);
			}
			if (defaultHandler->IsKeyPressed(GLFW_KEY_LEFT_SHIFT) ||
			    defaultHandler->IsKeyPressed(GLFW_KEY_RIGHT_SHIFT)) {
				moveDir -= glm::vec3(0.0f, 1.0f, 0.0f);
			}
		} else if (defaultHandler) {
			auto [mx, my] = defaultHandler->GetCursorPos();
			lastMouseX = mx;
			lastMouseY = my;
		}

		if (camera.mode == CameraMode::FirstPerson) {
			float terrainHeight = currentGroundHeight;
			bool  isUnderwater = (camera.position.y < 0.0f) && (terrainHeight < 0.0f);

			bool isCtrlHeld = defaultHandler &&
				(defaultHandler->IsKeyPressed(GLFW_KEY_LEFT_CONTROL) ||
			     defaultHandler->IsKeyPressed(GLFW_KEY_RIGHT_CONTROL));
			bool isShiftHeld = defaultHandler &&
				(defaultHandler->IsKeyPressed(GLFW_KEY_LEFT_SHIFT) ||
			     defaultHandler->IsKeyPressed(GLFW_KEY_RIGHT_SHIFT));
			bool isSpacePressed = defaultHandler && defaultHandler->IsKeyPressed(GLFW_KEY_SPACE);

			if (isUnderwater) {
				// Ignore gravity and move in 3D direction for swimming
				float     targetMaxSpeed = 5.0f; // Swimming speed ~5 m/s (~twice peak swimmer)
				glm::vec3 targetVelocity{0.0f};
				if (glm::length(moveDir) > 0.0001f) {
					targetVelocity = glm::normalize(moveDir) * targetMaxSpeed;
				}

				if (glm::length(targetVelocity) > 0.0001f) {
					float blend = 1.0f - std::exp(-camera.accelerationRate * deltaTime);
					camera.velocity = glm::mix(camera.velocity, targetVelocity, blend);
				} else {
					float blend = 1.0f - std::exp(-camera.decelerationRate * deltaTime);
					camera.velocity = glm::mix(camera.velocity, glm::vec3(0.0f), blend);
				}

				camera.currentSpeed = glm::length(camera.velocity);
				camera.position += camera.velocity * deltaTime;
				// Position integration (apply to FirstPerson underwater, FirstPerson land/air, Accelerated, and Instant):
				camera.position += glm::dvec3(camera.velocity) * static_cast<double>(deltaTime);
				// (In Instant mode: camera.position += glm::dvec3(dir) * static_cast<double>(camera.speed * deltaTime);)

			} else {
				// On land / in air
				float targetMaxSpeed = 12.0f; // Standard run (~12 m/s)
				if (isCtrlHeld) {
					targetMaxSpeed = 4.0f; // Brisk walk (~4 m/s)
				} else if (isShiftHeld) {
					targetMaxSpeed = 24.0f; // Hard sprint (~24 m/s)
				}

				float targetEyeHeight = isCtrlHeld ? 1.5f : 3.0f; // Crouching vs standing height
				float groundSurfaceHeight = terrainManager.HasReadbackData() ? terrainHeight
																			 : std::max(terrainHeight, 0.0f);
				float groundLevel = groundSurfaceHeight + targetEyeHeight;

				// Horizontal movement directions
				glm::vec3 fwd = camera.GetForward();
				glm::vec3 fwdXZ = (glm::length(glm::vec2(fwd.x, fwd.z)) > 0.0001f)
					? glm::normalize(glm::vec3(fwd.x, 0.0f, fwd.z))
					: glm::vec3(0.0f, 0.0f, -1.0f);

				glm::vec3 right = camera.GetRight();
				glm::vec3 rightXZ = (glm::length(glm::vec2(right.x, right.z)) > 0.0001f)
					? glm::normalize(glm::vec3(right.x, 0.0f, right.z))
					: glm::vec3(1.0f, 0.0f, 0.0f);

				glm::vec3 horizMoveDir{0.0f};
				if (camera.isCaptured && defaultHandler) {
					if (defaultHandler->IsKeyPressed(GLFW_KEY_W))
						horizMoveDir += fwdXZ;
					if (defaultHandler->IsKeyPressed(GLFW_KEY_S))
						horizMoveDir -= fwdXZ;
					if (defaultHandler->IsKeyPressed(GLFW_KEY_D))
						horizMoveDir += rightXZ;
					if (defaultHandler->IsKeyPressed(GLFW_KEY_A))
						horizMoveDir -= rightXZ;
				}

				glm::vec3 targetHorizVel{0.0f};
				if (glm::length(horizMoveDir) > 0.0001f) {
					targetHorizVel = glm::normalize(horizMoveDir) * targetMaxSpeed;
				}

				glm::vec3 currentHorizVel{camera.velocity.x, 0.0f, camera.velocity.z};
				if (glm::length(targetHorizVel) > 0.0001f) {
					float blend = 1.0f - std::exp(-camera.accelerationRate * deltaTime);
					currentHorizVel = glm::mix(currentHorizVel, targetHorizVel, blend);
				} else {
					float blend = 1.0f - std::exp(-camera.decelerationRate * deltaTime);
					currentHorizVel = glm::mix(currentHorizVel, glm::vec3(0.0f), blend);
				}

				camera.velocity.x = currentHorizVel.x;
				camera.velocity.z = currentHorizVel.z;

				bool isGrounded = (camera.position.y <= groundLevel + 0.1f);
				if (isGrounded) {
					if (camera.isCaptured && isSpacePressed) {
						camera.velocity.y = 9.5f; // Jump impulse (~9.5 m/s)
					} else {
						camera.velocity.y = 0.0f;
						camera.position.y = groundLevel;
					}
				} else {
					// Earth gravity acceleration
					camera.velocity.y -= 9.81f * deltaTime;
				}

				// Position integration (apply to FirstPerson underwater, FirstPerson land/air, Accelerated, and Instant):
				camera.position += glm::dvec3(camera.velocity) * static_cast<double>(deltaTime);
				// (In Instant mode: camera.position += glm::dvec3(dir) * static_cast<double>(camera.speed * deltaTime);)

				// Collision check with ground using basketball radius (~0.15m)
				constexpr float kBasketballRadius = 0.25f;
				float           minGroundHeight = groundSurfaceHeight + kBasketballRadius;
				if (camera.position.y <= groundLevel) {
					camera.position.y = groundLevel;
					camera.velocity.y = 0.0f;
				} else if (camera.position.y < minGroundHeight) {
					camera.position.y = minGroundHeight;
					camera.velocity.y = std::max(0.0f, camera.velocity.y);
				}

				camera.currentSpeed = glm::length(camera.velocity);
			}

			float speedRatio = std::clamp(camera.currentSpeed / 24.0f, 0.0f, 1.0f);
			camera.fov = camera.baseFov + speedRatio * camera.maxFovBoost;
		} else if (camera.mode == CameraMode::Accelerated) {
			glm::vec3 targetVelocity{0.0f};
			if (glm::length(moveDir) > 0.0001f) {
				targetVelocity = glm::normalize(moveDir) * camera.speed;
			}

			if (glm::length(targetVelocity) > 0.0001f) {
				float blend = 1.0f - std::exp(-camera.accelerationRate * deltaTime);
				camera.velocity = glm::mix(camera.velocity, targetVelocity, blend);
			} else {
				float blend = 1.0f - std::exp(-camera.decelerationRate * deltaTime);
				camera.velocity = glm::mix(camera.velocity, glm::vec3(0.0f), blend);
			}

			float speedLen = glm::length(camera.velocity);
			if (speedLen > camera.speed) {
				camera.velocity = (camera.velocity / speedLen) * camera.speed;
				speedLen = camera.speed;
			}
			if (speedLen < 0.01f) {
				camera.velocity = glm::vec3(0.0f);
				speedLen = 0.0f;
			}

			camera.currentSpeed = speedLen;
			// Position integration (apply to FirstPerson underwater, FirstPerson land/air, Accelerated, and Instant):
			camera.position += glm::dvec3(camera.velocity) * static_cast<double>(deltaTime);
			// (In Instant mode: camera.position += glm::dvec3(dir) * static_cast<double>(camera.speed * deltaTime);)

			float speedRatio = (camera.speed > 0.001f) ? std::clamp(camera.currentSpeed / camera.speed, 0.0f, 1.0f)
													   : 0.0f;
			camera.fov = camera.baseFov + speedRatio * camera.maxFovBoost;
		} else { // Instant mode
			camera.velocity = glm::vec3(0.0f);
			camera.fov = camera.baseFov;

			if (glm::length(moveDir) > 0.0001f) {
				glm::vec3 dir = glm::normalize(moveDir);
				camera.position += glm::dvec3(dir) * static_cast<double>(camera.speed * deltaTime);
				camera.currentSpeed = camera.speed;
			} else {
				camera.currentSpeed = 0.0f;
			}
		}
		if (camera.position.y > 32000.0f) {
			camera.position.y = 32000.0f;
		}
		if (camera.position.y < -1024.0f) {
			camera.position.y = -1024.0f;
		}

		// Apply world wrapping for 600km radius planet
		constexpr float R = FAKE_PLANET_RADIUS;            // 600,000 m
		constexpr double X_max = world::kWorldHalfSpanX;
		constexpr double Z_max = world::kWorldHalfSpanZ;

		if (camera.position.z > Z_max || camera.position.z < -Z_max) {
			const double sign     = (camera.position.z > Z_max) ? 1.0 : -1.0;
			const double overstep = std::abs(camera.position.z) - Z_max;
			camera.position.z     = std::clamp(sign * (Z_max - overstep), -Z_max, Z_max);
			camera.yaw           += glm::pi<float>();
			while (camera.yaw > glm::pi<float>())  camera.yaw -= glm::two_pi<float>();
			while (camera.yaw < -glm::pi<float>()) camera.yaw += glm::two_pi<float>();
			camera.velocity.x = -camera.velocity.x;
			camera.velocity.z = -camera.velocity.z;
			camera.position.x += X_max;
			camera.pendingFlags |= kFrameFlagPoleFlipped;
			camera.UpdateOrientation();
		}

		while (camera.position.x > X_max) {
			camera.position.x     -= world::kWorldSpanX;
			camera.lastWrapShiftX -= world::kWorldSpanX;
			camera.pendingFlags   |= kFrameFlagXWrapped;
		}
		while (camera.position.x < -X_max) {
			camera.position.x     += world::kWorldSpanX;
			camera.lastWrapShiftX += world::kWorldSpanX;
			camera.pendingFlags   |= kFrameFlagXWrapped;
		}

		// Plans (but doesn't record) a new ground-height-and-normal readback -- the real copy
		// now happens through TerrainReadbackNode (passes/TerrainReadbackNode.hpp), as part of
		// this frame's graph execution, not here. PlanReadback carries the same cooldown/region
		// math this used to do inline (see its own comment, terrain/TerrainManager.cpp).
		terrainManager.PlanReadback(camPos2D);

		// Apply camera height constraint with basketball collision radius for free-fly modes
		if (camera.mode != CameraMode::FirstPerson) {
			constexpr float kBasketballRadius = 0.25f;
			float           groundSurfaceHeight = terrainManager.HasReadbackData() ? currentGroundHeight
																				   : std::max(currentGroundHeight, 0.0f);
			float           minHeight = groundSurfaceHeight + kBasketballRadius;
			if (camera.position.y < minHeight) {
				camera.position.y = minHeight;
			}
		}
	}

	bool Engine::InitVulkan() {
		// Query maximum available Vulkan API version from the system
		uint32_t systemVersion = VK_API_VERSION_1_0;
		if (vk::enumerateInstanceVersion(&systemVersion) != vk::Result::eSuccess) {
			systemVersion = VK_API_VERSION_1_0;
		}

		constexpr uint32_t targetMajor = 1;
		constexpr uint32_t targetMinor = 3;
		const uint32_t     targetVersion = VK_MAKE_API_VERSION(0, targetMajor, targetMinor, 0);

		uint32_t chosenMajor = targetMajor;
		uint32_t chosenMinor = targetMinor;

		if (systemVersion < targetVersion) {
			chosenMajor = VK_API_VERSION_MAJOR(systemVersion);
			chosenMinor = VK_API_VERSION_MINOR(systemVersion);
			spdlog::warn(
				"Requested Vulkan API version {}.{} is higher than maximum supported version {}.{}. Using version "
				"{}.{}.",
				targetMajor,
				targetMinor,
				chosenMajor,
				chosenMinor,
				chosenMajor,
				chosenMinor
			);
		}

		// 1. Instance
		vkb::InstanceBuilder builder;
		builder.set_app_name("Brassica")
			.require_api_version(chosenMajor, chosenMinor, 0)
			.set_debug_callback(Engine::VulkanDebugCallback)
			.set_debug_callback_user_data_pointer(this)
			.enable_extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

		if (options.headless) {
			builder.set_headless(true);

			uint32_t count = 0;
			if (vk::enumerateInstanceExtensionProperties(nullptr, &count, nullptr) == vk::Result::eSuccess &&
			    count > 0) {
				std::vector<vk::ExtensionProperties> exts(count);
				if (vk::enumerateInstanceExtensionProperties(nullptr, &count, exts.data()) == vk::Result::eSuccess) {
					for (const auto& ext : exts) {
						std::string extName(ext.extensionName.data());
						if (extName == VK_KHR_SURFACE_EXTENSION_NAME) {
							builder.enable_extension(VK_KHR_SURFACE_EXTENSION_NAME);
						}
						if (extName == VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME) {
							builder.enable_extension(VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME);
						}
					}
				}
			}
		} else {
			uint32_t     count = 0;
			const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&count);
			if (glfwExtensions) {
				for (int i = 0; i < count; i++) {
					builder.enable_extension(glfwExtensions[i]);
				}
			} else {
				spdlog::critical("glfw initialization error!");
				std::exit(-1);
			}
		}

		// GPU-assisted validation catches out-of-bounds buffer/image access and use of
		// uninitialized descriptors at the point they happen, naming the exact shader/binding --
		// synchronization validation catches missing/incorrect barriers between passes. Both are
		// expensive (GPU-AV instruments every shader), so this stays opt-in via --aggressive-
		// validation rather than always on.
		if (options.aggressiveValidation) {
			spdlog::warn(
				"Engine: --aggressive-validation enabled (GPU-assisted + synchronization "
				"validation) -- rendering will be significantly slower."
			);
			builder.add_validation_feature_enable(VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT)
				.add_validation_feature_enable(VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT)
				.add_validation_feature_enable(VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT);
		}

		auto inst_res = builder.request_validation_layers(true).build();
		if (!inst_res) {
			auto fallback_res = builder.request_validation_layers(false).build();
			if (!fallback_res) {
				spdlog::critical("Failed to create Vulkan instance: {}", fallback_res.error().message());
				return false;
			}
			vkbInst = fallback_res.value();
		} else {
			vkbInst = inst_res.value();
		}
		instance = vkbInst.instance;

		if (options.headless) {
			auto vkCreateHeadlessSurfaceEXT = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
				vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT")
			);
			if (!vkCreateHeadlessSurfaceEXT) {
				spdlog::critical("Failed to load vkCreateHeadlessSurfaceEXT function pointer.");
				return false;
			}
			VkHeadlessSurfaceCreateInfoEXT createInfo{};
			createInfo.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
			VkSurfaceKHR c_surface = VK_NULL_HANDLE;
			VkResult     res = vkCreateHeadlessSurfaceEXT(instance, &createInfo, nullptr, &c_surface);
			if (res != VK_SUCCESS) {
				spdlog::critical("Failed to create headless surface: {}", static_cast<int>(res));
				return false;
			}
			surface = c_surface;
		} else {
			VkSurfaceKHR c_surface = VK_NULL_HANDLE;
			VkResult     res = glfwCreateWindowSurface(instance, window, nullptr, &c_surface);
			if (res != VK_SUCCESS) {
				spdlog::critical("Failed to create GLFW surface: {}", static_cast<int>(res));
				return false;
			}
			surface = c_surface;
		}

		// 2. Physical Device (Enable Dynamic Rendering & Sync2)
		VkPhysicalDeviceVulkan13Features features13{};
		features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
		features13.dynamicRendering = VK_TRUE;
		features13.synchronization2 = VK_TRUE;

		// Bindless set 0 (PhysicalRegistry.hpp's bindless index machinery, Engine::InitGlobalDescriptors):
		// runtimeDescriptorArray + shaderSampledImageArrayNonUniformIndexing/
		// shaderStorageImageArrayNonUniformIndexing/shaderStorageBufferArrayNonUniformIndexing let a
		// shader index an unsized texture2D[]/image2D[]/buffer[] with nonuniformEXT; the matching
		// UpdateAfterBind bits let the registry write a new resource's descriptor without
		// invalidating command buffers that reference the same set but a different index. Each
		// resource kind (sampled image, storage image, storage buffer) has its own independent pair
		// of these two feature bits -- enabling one kind's doesn't imply another's, confirmed the
		// hard way when storageBufferBinding (binding 6, PhysicalRegistry's bindless buffer arena)
		// shipped without shaderStorageBufferArrayNonUniformIndexing/
		// descriptorBindingStorageBufferUpdateAfterBind and every device that actually validates
		// them (unlike this Mac's MoltenVK, which resolves them for free) rejected it.
		// descriptorBindingAccelerationStructureUpdateAfterBind (requested below, on asFeatures)
		// is also enabled now -- it lets the decor TLAS's binding-4 slot be rewritten every frame
		// without the strict "write the descriptor before recording any command buffer that reads
		// it" discipline terrain's TLAS needed. descriptorBindingVariableDescriptorCount stays
		// unused -- see ShadingRateAttachmentDesc-style fixed-size arrays in InitGlobalDescriptors.
		VkPhysicalDeviceVulkan12Features features12{};
		features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
		features12.descriptorIndexing = VK_TRUE;
		features12.descriptorBindingPartiallyBound = VK_TRUE;
		features12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
		features12.runtimeDescriptorArray = VK_TRUE;
		features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
		features12.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
		features12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
		features12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
		features12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
		features12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
		features12.timelineSemaphore = VK_TRUE;
		features12.bufferDeviceAddress = VK_TRUE;

		VkPhysicalDeviceMeshShaderFeaturesEXT meshFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
		meshFeatures.meshShader = VK_TRUE;
		meshFeatures.taskShader = VK_TRUE;
		meshFeatures.primitiveFragmentShadingRateMeshShader = VK_FALSE;

		VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR
		};
		asFeatures.accelerationStructure = VK_TRUE;
		asFeatures.descriptorBindingAccelerationStructureUpdateAfterBind = VK_TRUE;

		VkPhysicalDeviceRayQueryFeaturesKHR rqFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
		rqFeatures.rayQuery = VK_TRUE;

		// Attachment-only VRS (ShadingRateComputeNode/shading_rate.comp derives a per-tile rate
		// image from last frame's data): only attachmentFragmentShadingRate is requested --
		// primitiveFragmentShadingRate/pipelineFragmentShadingRate stay false, matching
		// PipelineLibrary.cpp's fixed {KEEP, REPLACE} combiner ops (REPLACE there needs only this
		// feature, not fragmentShadingRateNonTrivialCombinerOps).
		VkPhysicalDeviceFragmentShadingRateFeaturesKHR shadingRateFeatures{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR
		};
		shadingRateFeatures.attachmentFragmentShadingRate = VK_TRUE;

		// shading_rate.comp derives its per-tile rate from this frame's own HdrColor via real
		// dFdx/dFdy (GL_KHR_compute_shader_derivatives), not a depth-based proxy -- quad-grouped
		// (derivative_group_quadsKHR), one workgroup per tile, 16x16 invocations (one per pixel).
		// Newly added 2026-11-13; unlike every other extension requested here, this one has no
		// prior confirmation of real support on sgreenhusted's test hardware -- the engine will
		// simply fail device selection if it's missing, same as any other hard requirement here.
		VkPhysicalDeviceComputeShaderDerivativesFeaturesNV computeDerivativeFeatures{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV
		};
		computeDerivativeFeatures.computeDerivativeGroupQuads = VK_TRUE;

		VkPhysicalDeviceFeatures features1{};
		features1.shaderInt64 = VK_TRUE;
		features1.fragmentStoresAndAtomics = VK_TRUE;
		// Formatless bindless storage-image *writes* (bindless.glsl's uImagesGenericWrite/
		// uImageArraysGenericWrite/uImages3DGenericWrite): lets a shader imageStore a storage image
		// declared with no format qualifier, so its real format doesn't have to match whatever the
		// declaration happens to hardcode -- see bindless.glsl's comment for the validation-error
		// history this fixes, and why there's no formatless *read* counterpart yet (this glslang
		// version's GLSL frontend only accepts formatless for writeonly, confirmed empirically, not
		// a choice). Requesting Read too even though nothing can express it in GLSL yet -- harmless
		// to have enabled, and removes one thing to revisit if that ever changes. Both optional
		// core Vulkan 1.0 features, near-universal on desktop GPUs (confirmed true via vulkaninfo
		// even on this Mac's MoltenVK); set_required_features below will fail device selection
		// loudly if a target GPU genuinely lacks one, not silently misbehave.
		features1.shaderStorageImageReadWithoutFormat = VK_TRUE;
		features1.shaderStorageImageWriteWithoutFormat = VK_TRUE;
		// render::BlendMode::WeightedOit (PipelineLibrary.hpp) needs genuinely different blend
		// state per color attachment (accum vs. revealage) -- without this, the spec leaves
		// per-attachment-differing pAttachments undefined, and a real device validation error
		// confirmed MoltenVK does NOT fall back to applying attachment 0's state everywhere; it
		// silently breaks both attachments' blend math instead. Also near-universal on desktop
		// GPUs, same confidence as the two formatless-storage features above.
		features1.independentBlend = VK_TRUE;

		vkb::PhysicalDeviceSelector selector{vkbInst};
		selector.set_surface(surface)
			.set_minimum_version(chosenMajor, chosenMinor)
			.set_required_features(features1)
			.set_required_features_13(features13)
			.set_required_features_12(features12)
			.add_required_extension(VK_EXT_MESH_SHADER_EXTENSION_NAME)
			.add_required_extension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
			.add_required_extension(VK_KHR_RAY_QUERY_EXTENSION_NAME)
			.add_required_extension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)
			.add_required_extension(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME)
			.add_required_extension(VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)
			.add_required_extension_features(meshFeatures)
			.add_required_extension_features(asFeatures)
			.add_required_extension_features(rqFeatures)
			.add_required_extension_features(shadingRateFeatures)
			.add_required_extension_features(computeDerivativeFeatures);

		auto phys_ret = selector.select();
		if (!phys_ret) {
			spdlog::critical("Failed to select physical device: {}", phys_ret.error().message());
			return false;
		}

		chosenGPU = phys_ret.value().physical_device;

		// Bindless sampled-image array size: clamp to a generous fixed default rather than the
		// device's real (often absurdly high, e.g. 1000000+ on this Mac's MoltenVK) limit --
		// descriptorBindingVariableDescriptorCount is deliberately not used (PhysicalRegistry.hpp),
		// so this is a real, if small, chunk of descriptor memory reserved up front regardless of
		// how many textures actually exist. Logged so a future device swap with a *lower* limit
		// than 4096 doesn't silently truncate.
		{
			auto chain =
				chosenGPU
					.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceDescriptorIndexingProperties>();
			const auto& descIndexingProps = chain.get<vk::PhysicalDeviceDescriptorIndexingProperties>();
			maxBindlessSampledImages = std::min<std::uint32_t>(
				4096,
				descIndexingProps.maxPerStageDescriptorUpdateAfterBindSampledImages
			);
			spdlog::info(
				"Bindless sampled-image array size: {} (device max {})",
				maxBindlessSampledImages,
				descIndexingProps.maxPerStageDescriptorUpdateAfterBindSampledImages
			);
		}

		// Clamp s_shadingRateTileWidth/Height (passes/scene/resources.hpp, default
		// constants::Class::ShadingRate::TileWidth/TileHeight = 16x16) into this device's real
		// reported min/maxFragmentShadingRateAttachmentTexelSize. This used to be a log-only
		// check on the assumption that a device outside the default range would silently clamp
		// its own behavior -- confirmed wrong on real hardware (a GPU reporting an 8x8-only
		// range, i.e. min == max == 8, rejects a 16x16 attachment outright at
		// vkCmdBeginRendering, VUID-VkRenderingFragmentShadingRateAttachmentInfoKHR-imageView-
		// 06150/06153). Every consumer of the tile size (ShadingRateMap's own Desc(),
		// ShadingRateComputeNode's dispatch grid, every ReadPrevious<ShadingRateMap>().
		// ShadingRateTexelSize() call) reads these globals, not the bare constants, so clamping
		// here once is sufficient -- no per-consumer fix needed.
		{
			auto chain = chosenGPU.getProperties2<
				vk::PhysicalDeviceProperties2,
				vk::PhysicalDeviceFragmentShadingRatePropertiesKHR>();
			const auto& shadingRateProps = chain.get<vk::PhysicalDeviceFragmentShadingRatePropertiesKHR>();
			const std::uint32_t requestedWidth = s_shadingRateTileWidth;
			const std::uint32_t requestedHeight = s_shadingRateTileHeight;
			s_shadingRateTileWidth = std::clamp(
				requestedWidth,
				shadingRateProps.minFragmentShadingRateAttachmentTexelSize.width,
				shadingRateProps.maxFragmentShadingRateAttachmentTexelSize.width
			);
			s_shadingRateTileHeight = std::clamp(
				requestedHeight,
				shadingRateProps.minFragmentShadingRateAttachmentTexelSize.height,
				shadingRateProps.maxFragmentShadingRateAttachmentTexelSize.height
			);
			if (s_shadingRateTileWidth != requestedWidth || s_shadingRateTileHeight != requestedHeight) {
				spdlog::warn(
					"ShadingRateMap's default {}x{} tile size is outside this device's reported "
					"VK_KHR_fragment_shading_rate texel-size range ({}x{} .. {}x{}); clamped to "
					"{}x{}.",
					requestedWidth,
					requestedHeight,
					shadingRateProps.minFragmentShadingRateAttachmentTexelSize.width,
					shadingRateProps.minFragmentShadingRateAttachmentTexelSize.height,
					shadingRateProps.maxFragmentShadingRateAttachmentTexelSize.width,
					shadingRateProps.maxFragmentShadingRateAttachmentTexelSize.height,
					s_shadingRateTileWidth,
					s_shadingRateTileHeight
				);
			} else {
				spdlog::info(
					"ShadingRateMap tile size {}x{} is within the device's reported range ({}x{} .. {}x{}).",
					s_shadingRateTileWidth,
					s_shadingRateTileHeight,
					shadingRateProps.minFragmentShadingRateAttachmentTexelSize.width,
					shadingRateProps.minFragmentShadingRateAttachmentTexelSize.height,
					shadingRateProps.maxFragmentShadingRateAttachmentTexelSize.width,
					shadingRateProps.maxFragmentShadingRateAttachmentTexelSize.height
				);
			}

			// shading_rate.comp's local_size_x/y (and its shared-memory reduction array size)
			// have to equal the real clamped tile size exactly -- one workgroup per tile, one
			// invocation per pixel, for its derivative_group_quadsKHR-based gradient measurement
			// -- but GLSL local_size must be a compile-time literal, and this value isn't known
			// until the clamp above runs. Baked in via the same [[CONSTANT]] text-substitution
			// Shader::RegisterDefaultConstants() already uses for sampler indices, registered
			// here (before any node's Init() compiles a shader, confirmed by this running inside
			// InitVulkan(), itself called before EngineNodeRegistry::InitAll() in Engine::Init)
			// rather than waiting for InitGlobalDescriptors' own RegisterDefaultConstants() call.
			Shader::RegisterConstant("SHADING_RATE_TILE_WIDTH", s_shadingRateTileWidth);
			Shader::RegisterConstant("SHADING_RATE_TILE_HEIGHT", s_shadingRateTileHeight);

			Shader::RegisterConstant("TERRAIN_TEXTURE_DIMENSION", constants::Class::Terrain::MapDim );
			Shader::RegisterConstant("TERRAIN_LOD_LEVELS", constants::Class::Terrain::DefaultMaxLODs );

		}

		// 3. Logical Device
		vkb::DeviceBuilder deviceBuilder{phys_ret.value()};
		auto               dev_ret = deviceBuilder.build();
		if (!dev_ret) {
			spdlog::critical("Failed to create logical device: {}", dev_ret.error().message());
			return false;
		}
		vkbDevice = dev_ret.value();
		device = vkbDevice.device;

		graphicsQueue = vkbDevice.get_queue(vkb::QueueType::graphics).value();
		graphicsQueueFamily = vkbDevice.get_queue_index(vkb::QueueType::graphics).value();

		auto compQ = vkbDevice.get_queue(vkb::QueueType::compute);
		auto compIdx = vkbDevice.get_queue_index(vkb::QueueType::compute);
		if (compQ && compIdx) {
			computeQueue = compQ.value();
			computeQueueFamily = compIdx.value();
		} else {
			computeQueue = graphicsQueue;
			computeQueueFamily = graphicsQueueFamily;
		}

		auto transQ = vkbDevice.get_queue(vkb::QueueType::transfer);
		auto transIdx = vkbDevice.get_queue_index(vkb::QueueType::transfer);
		if (transQ && transIdx) {
			transferQueue = transQ.value();
			transferQueueFamily = transIdx.value();
		} else {
			transferQueue = graphicsQueue;
			transferQueueFamily = graphicsQueueFamily;
		}

		queueSet.graphics = graph::QueueInfo{
			.queue = static_cast<void*>(static_cast<VkQueue>(graphicsQueue)),
			.familyIndex = graphicsQueueFamily
		};
		queueSet.compute = graph::QueueInfo{
			.queue = static_cast<void*>(static_cast<VkQueue>(computeQueue)),
			.familyIndex = computeQueueFamily
		};
		queueSet.transfer = graph::QueueInfo{
			.queue = static_cast<void*>(static_cast<VkQueue>(transferQueue)),
			.familyIndex = transferQueueFamily
		};

		// S0 data-gathering only (design plan's restructure, "zippy-seeking-hanrahan"): the real
		// numbers S7a's set-0-storage spike needs (ring-slice alignment) and S8's queue
		// introspection needs (how many queues of each type the device can actually give us),
		// logged once at startup so they're on hand without re-querying by hand on whatever
		// machine ends up running those stages. Not read by anything yet.
		{
			const auto queueFamilyProps = chosenGPU.getQueueFamilyProperties();
			for (std::size_t i = 0; i < queueFamilyProps.size(); ++i) {
				const auto& props = queueFamilyProps[i];
				spdlog::info(
					"Queue family {}: count={} flags={} timestampValidBits={}",
					i,
					props.queueCount,
					vk::to_string(props.queueFlags),
					props.timestampValidBits
				);
			}

			const vk::PhysicalDeviceLimits& limits = chosenGPU.getProperties().limits;
			spdlog::info(
				"Device limits: minUniformBufferOffsetAlignment={} minStorageBufferOffsetAlignment={} "
				"nonCoherentAtomSize={}",
				limits.minUniformBufferOffsetAlignment,
				limits.minStorageBufferOffsetAlignment,
				limits.nonCoherentAtomSize
			);

			spdlog::info("std::thread::hardware_concurrency() = {}", std::thread::hardware_concurrency());
		}

		// Initialize VMA
		VmaAllocatorCreateInfo allocatorInfo{};
		allocatorInfo.physicalDevice = chosenGPU;
		allocatorInfo.device = device;
		allocatorInfo.instance = instance;
		allocatorInfo.vulkanApiVersion = VK_MAKE_API_VERSION(0, chosenMajor, chosenMinor, 0);
		allocatorInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;

		if (vmaCreateAllocator(&allocatorInfo, &allocator) != VK_SUCCESS) {
			spdlog::critical("Failed to create Vulkan Memory Allocator.");
			return false;
		}

		physicalRegistry.SetDeviceAndAllocator(device, allocator);
		// Must follow queueSet's own population just above: every resource this registry
		// provisions from here on picks CONCURRENT vs. EXCLUSIVE sharing off this snapshot
		// (PhysicalResourceRegistry::ConcurrentFamilies, design plan's S4 "Queue-family
		// ownership"). On this Mac (MoltenVK, one queue family) DistinctQueueFamilies collapses
		// to size <= 1 and every resource stays EXCLUSIVE exactly as before this call existed.
		physicalRegistry.SetQueueSet(queueSet);

		// Always Init()'d regardless of options.queuePlacement -- cheap (three command pools plus
		// three timeline semaphores) and lets EffectiveQueuePlacement's splitAliasedQueues
		// override apply without having to re-Init a backend mid-run. GpuQueueIndex (QueueHazard-
		// Tracker.hpp) maps ExecutionDomain::{Graphics,Compute,Transfer} to {0,1,2}, so these
		// arrays must be in that exact order.
		queueRecorder.Init(
			device,
			chosenGPU,
			{graphicsQueue, computeQueue, transferQueue},
			{graphicsQueueFamily, computeQueueFamily, transferQueueFamily}
		);

		// Initialize Pipeline Cache
		std::vector<char> pipelineCacheData;
		std::ifstream     cacheFile("pipeline_cache.bin", std::ios::binary | std::ios::ate);
		if (cacheFile.is_open()) {
			std::streamsize size = cacheFile.tellg();
			cacheFile.seekg(0, std::ios::beg);
			pipelineCacheData.resize(static_cast<size_t>(size));
			if (cacheFile.read(pipelineCacheData.data(), size)) {
				spdlog::info("Loaded pipeline cache data ({} bytes).", size);
			} else {
				pipelineCacheData.clear();
			}
		}

		vk::PipelineCacheCreateInfo cacheCreateInfo{};
		if (!pipelineCacheData.empty()) {
			cacheCreateInfo.setInitialDataSize(pipelineCacheData.size());
			cacheCreateInfo.setPInitialData(pipelineCacheData.data());
		}

		pipelineCache = device.createPipelineCache(cacheCreateInfo);
		pipelineLibrary.SetDeviceAndCache(device, pipelineCache);

		return true;
	}

	void Engine::Run() {
		spdlog::info(
			"Engine::Run options.renderTerrainMap = {}, path = '{}'",
			options.renderTerrainMap,
			options.terrainMapPath
		);

		if (!device) {
			spdlog::warn("Engine::Run called but Vulkan device is null.");
			return;
		}

		if (options.renderTerrainMap) {
			spdlog::info("Terrain map export requested: output path '{}'...", options.terrainMapPath);
			bool success = TerrainMapExporter::ExportGPU(*this, options.terrainMapPath, 4096, 2048);
			if (success) {
				spdlog::info("Terrain map export complete: '{}'. Exiting.", options.terrainMapPath);
			} else {
				spdlog::error("Failed to export terrain map to '{}'.", options.terrainMapPath);
			}
			return;
		}

		if (options.printRenderGraph) {
			spdlog::info("Render graph export requested.");

			render::NodeFrameParams frameParams{
				.cameraPosition = camera.position,
				.previousCameraPosition = camera.position,
				.cameraForward = camera.GetForward(),
				.cameraUp = camera.GetUp(),
				.cameraRight = camera.GetRight(),
				.fov = camera.fov,
				.aspectRatio = camera.aspectRatio,
				.forceRegeneration = false,
				.waterColor = glm::vec3(0.05f, 0.45f, 0.85f),
				.waterLevel = 0.0f,
				.sunDir = glm::vec3(0.0f, 1.0f, 0.0f),
				.sunRadiance = glm::vec3(3.0f, 2.94f, 2.76f),
				.moonDir = glm::vec3(0.0f, -1.0f, 0.0f),
				.moonRadiance = glm::vec3(0.1f, 0.12f, 0.16f),
				.time = 0.0f,
				.worldScale = 1.0f,
				.multiScatScale = atmosphereManager.GetMultiScatScale(),
				.cloudShadowIntensity = 0.5f,
				.skyExposure = lightManager.GetSkyExposure(),
				.registry = &registry,
				.atmosphere = atmosphere,
			};
			auto& nodeRegistry = render::EngineNodeRegistry::Instance();
			nodeRegistry.SetFrameParamsAll(frameParams);

			graph::Graph frameGraph;
			frameGraph.Register<graph::Import<Swapchain>>();
			frameGraph.Register<graph::Import<AutoExposureBuffer>>();
			frameGraph.Register<graph::Import<ClusteredLighting>>();
			materialManager.RegisterBufferNode(frameGraph, physicalRegistry.Catalog());
			lightManager.RegisterBufferNode(frameGraph);
			foliageManager.RegisterTableNode(frameGraph);
			modelRegistry.RegisterBufferNodes(frameGraph, physicalRegistry.Catalog());
			decorAS.RegisterBufferNode(frameGraph, physicalRegistry.Catalog(), modelRegistry);
			terrainAS.RegisterBufferNode(frameGraph, physicalRegistry.Catalog());
			terrainManager.RegisterChunkBufferNodes(frameGraph, physicalRegistry.Catalog());
			modelInstanceManager.RegisterBufferNodes(frameGraph, physicalRegistry.Catalog());
			nodeRegistry.RegisterAllInto(frameGraph);
			vk::Extent2D        extent = GetSwapchainExtent();
			graph::FrameContext ctx{
				.width = extent.width > 0 ? extent.width : 1280u,
				.height = extent.height > 0 ? extent.height : 720u,
				.frameIndex = 0
			};
			frameGraph.Setup(ctx);
			(void)frameGraph.Compile();
			std::cout << brassica::graph::ToDot(frameGraph) << std::endl;
			return;
		}

		if (options.headless || options.maxFrames > 0) {
			auto props2 = chosenGPU.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceDriverProperties>();
			if (props2.get<vk::PhysicalDeviceDriverProperties>().driverID == vk::DriverId::eMesaLlvmpipe) {
				spdlog::warn("Mesa LLVMpipe software driver detected; skipping GPU dispatches in headless mode.");
				return;
			}
			uint32_t targetFrames = (options.maxFrames > 0) ? options.maxFrames : 10;
			spdlog::info("Running engine in headless mode for {} frames...", targetFrames);
			for (uint32_t i = 0; i < targetFrames && !fatalErrorEncountered; ++i) {
				DrawFrame();
			}
			if (fatalErrorEncountered) {
				spdlog::critical("Engine: stopped headless run early after a fatal frame error.");
			} else {
				spdlog::info("Completed {} frames.", targetFrames);
			}
			return;
		}

		while (window && !glfwWindowShouldClose(window) && !fatalErrorEncountered) {
			glfwPollEvents();

			// Wrap the frame in an enkiTS task so the main thread remains free
			// for OS event pumping and window resizing.
			enki::TaskSet frameTask(1, [this](enki::TaskSetPartition range, uint32_t threadnum) { DrawFrame(); });

			taskScheduler.AddTaskSetToPipe(&frameTask);
			taskScheduler.WaitforTask(&frameTask);
		}

		if (fatalErrorEncountered) {
			spdlog::critical("Engine: shutting down after a fatal frame error.");
		}
	}

	graph::QueuePlacementMode Engine::EffectiveQueuePlacement() const {
		if (options.queuePlacement == graph::QueuePlacementMode::GraphicsOnly) {
			return graph::QueuePlacementMode::GraphicsOnly;
		}
		if (!options.splitAliasedQueues && graph::DistinctQueueFamilies(queueSet).size() <= 1) {
			return graph::QueuePlacementMode::GraphicsOnly;
		}
		return options.queuePlacement;
	}

	void Engine::DrawFrame() {
		if (windowResized) {
			RecreateSwapchain();
		}

		shaderWatcher.ProcessPendingReloads(device);

		FrameData& frame = GetCurrentFrame();

		// Decided once per frame: GraphicsOnly uses the original single-command-buffer path
		// below unchanged (byte-identical to before queuePlacement existed); anything else runs
		// through queueRecorder instead, which owns its own frame pacing, submission and
		// (via externalSync) the swapchain semaphore contract -- design plan's S4.
		const graph::QueuePlacementMode effectivePlacement = EffectiveQueuePlacement();
		const bool                      useQueueRecorder = true;//effectivePlacement != graph::QueuePlacementMode::GraphicsOnly;

		// 1. Wait for GPU to finish the last time this frame context was used
		if (useQueueRecorder) {
			queueRecorder.BeginFrame(frameNumber); // each lane does its own FRAME_OVERLAP-bounded wait
		} else if (frameNumber >= FRAME_OVERLAP) {
			uint64_t              waitValue = frameNumber - FRAME_OVERLAP + 1;
			vk::SemaphoreWaitInfo waitInfo{};
			waitInfo.setSemaphores(frameTimelineSemaphore);
			waitInfo.setValues(waitValue);
			(void)device.waitSemaphores(waitInfo, 1000000000);
		}

		// 2. Acquire Swapchain Image
		auto acquireResult = device.acquireNextImageKHR(vkbSwapchain.swapchain, 1000000000, frame.swapchainSemaphore);
		if (acquireResult.result == vk::Result::eErrorOutOfDateKHR) {
			RecreateSwapchain();
			return;
		} else if (acquireResult.result != vk::Result::eSuccess && acquireResult.result != vk::Result::eSuboptimalKHR) {
			spdlog::critical(
				"Failed to acquire swapchain image: {} -- shutting down.",
				vk::to_string(acquireResult.result)
			);
			fatalErrorEncountered = true;
			return;
		}
		uint32_t swapchainImageIndex = acquireResult.value;

		// 3. Record Commands
		if (!useQueueRecorder) {
			frame.commandBuffer.reset();
			vk::CommandBufferBeginInfo cmdBeginInfo{vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
			frame.commandBuffer.begin(cmdBeginInfo);
		}

		vk::Extent2D extent{vkbSwapchain.extent.width, vkbSwapchain.extent.height};
		vk::Format   format = GetSwapchainFormat();

		// Re-imported fresh every frame: a freshly constructed PhysicalTexture always starts
		// {eUndefined, hasDefinedContents=false}, which is correct here -- DeferredNode's
		// Modify<Swapchain> fully overwrites every pixel via a fullscreen triangle, so there is
		// nothing worth preserving from whatever the driver left behind after the last present.
		//
		// Unlike an Owning resource (where usageMask drives real image creation and is therefore
		// always accurate), an Imported one's desc is just metadata describing an image this
		// registry didn't create -- it must match what the image was *actually* created with, not
		// what would be generically convenient. ColorAttachmentDesc() claims eSampled (correct for
		// G-buffer-style targets the bindless array is meant to hold), but vk-bootstrap's
		// SwapchainBuilder here never requests VK_IMAGE_USAGE_SAMPLED_BIT (Engine.cpp's swapchain
		// creation has no set_image_usage_flags call, so it's the vk-bootstrap default of
		// eColorAttachment | eTransferDst only) -- so claiming eSampled made
		// AssignAndWriteBindlessIndices try to write an invalid SAMPLED_IMAGE descriptor pointing
		// at a view that was never created with that usage. Stripped here rather than fixed at the
		// preset: every *other* ColorAttachmentDesc consumer is Owning and does want eSampled.
		graph::ResourceDesc swapchainDesc = graph::ColorAttachmentDesc(extent.width, extent.height, format);
		swapchainDesc.usageMask &= ~static_cast<std::uint32_t>(vk::ImageUsageFlagBits::eSampled);

		physicalRegistry.RegisterImportedTexture<Swapchain>(
			swapchainImages[swapchainImageIndex],
			swapchainImageViews[swapchainImageIndex],
			swapchainDesc,
			vk::ImageLayout::eUndefined,
			false,
			frameNumber
		);

		uint32_t activeFrame = frameNumber % FRAME_OVERLAP;

		auto* defaultHandler = dynamic_cast<DefaultInputHandler*>(inputHandler.get());

		if (defaultHandler) {
			if (defaultHandler->IsKeyJustPressed(GLFW_KEY_P)) {
				pauseState = !pauseState;
			}
		}

// Fixed timing guard (lastFrameTime was previously overwritten before checking == 0.0)
const double currentTime = glfwGetTime();
float        realDeltaTime = (lastFrameTime > 0.0) ? static_cast<float>(currentTime - lastFrameTime) : (1.0f / 60.0f);
lastFrameTime = currentTime;
if (realDeltaTime <= 0.0f || realDeltaTime > 1.0f) {
	realDeltaTime = 1.0f / 60.0f;
}
const float deltaTime = pauseState ? 0.0001f : realDeltaTime;
simulationTime += deltaTime;

const float aspect = (extent.height > 0)
	? static_cast<float>(extent.width) / static_cast<float>(extent.height)
	: (16.0f / 9.0f);

std::uint32_t frameFlags = kFrameFlagNone;
if (!hasRenderedFrame) {
	frameFlags |= kFrameFlagFirstFrame;
} else if (extent.width != lastSwapchainExtent.width || extent.height != lastSwapchainExtent.height) {
	frameFlags |= kFrameFlagResized;
}
if (pauseState) {
	frameFlags |= kFrameFlagPaused;
}
lastSwapchainExtent = extent;

camera.CapturePreviousState();
UpdateCamera(deltaTime);

// Narrowed casts for downstream float32 managers / NodeFrameParams until Pass 2
const glm::vec3 currCamPosF = glm::vec3(camera.position);
const glm::vec3 prevCamPosF = glm::vec3(camera.prevPosition);
// Update audioState.listenerPos = currCamPosF; audioState.altitude = std::max(0.0f, currCamPosF.y);
// lightManager.Update(deltaTime, currCamPosF);
// frameParams.cameraPosition = currCamPosF; frameParams.previousCameraPosition = prevCamPosF;
// (Also cast camera.position in Engine::Run()'s printRenderGraph branch.)

		AudioState audioState{};
		audioState.listenerPos = currCamPosF;
		audioState.listenerFront = camera.GetForward();
		audioState.listenerUp = camera.GetUp();
		audioState.listenerSpeed = camera.GetDisplayedSpeed();
		audioState.listenerFov = glm::degrees(camera.fov);
		audioState.altitude = std::max(0.0f, currCamPosF.y);
		audioState.speed = camera.GetDisplayedSpeed();
		audioState.windStrength = 0.5f;
		audioState.windVelocity = glm::vec3(5.0f, 0.0f, 0.0f) * audioState.windStrength;
		audioManager.UpdateState(audioState);
		audioManager.Update(deltaTime);

		lightManager.Update(deltaTime, currCamPosF);

		// Sync UI-tunable settings into the live push-constant struct before anything below
		// reads it (the AtmosphereUBO upload and this frame's NodeFrameParams.atmosphere, used
		// by the 3 LUT nodes' regen-on-change throttle). Previously `atmosphere` was just
		// default-constructed once in Engine.hpp with no runtime surface at all. `atmosphere`/
		// AtmosphereUBO is now the common settings UBO, not atmosphere-only -- cloud and
		// volumetric settings land in the same struct/buffer instead of per-node push constants.
		atmosphereManager.ApplyTo(atmosphere);
		cloudLightingManager.ApplyTo(atmosphere);
		volumetricLightingManager.ApplyTo(atmosphere);
		lightningManager.ApplyTo(atmosphere);

		FrameDetails frameDetails{
			.deltaTime = deltaTime,
			.totalTime = currentTime,
			.frameIndex = frameNumber,
			.camera = &camera,
		};

		for (auto& handler : systemHandlers) {
			if (handler) {
				handler->PreFrame(*this, frameDetails);
				handler->Update(*this, frameDetails);
			}
		}

		imguiManager.NewFrame(camera);


{
	const double altitude    = std::max(10.0, camera.position.y);
	const double horizonDist = std::sqrt(altitude * (2.0 * world::kPlanetRadius + altitude));
	camera.farPlane          = static_cast<float>(std::max(32768.0, horizonDist + 20000.0));
}
camera.UpdateMatrices(aspect);

if (!hasRenderedFrame) {
	camera.SyncPreviousToCurrent();
	hasRenderedFrame = true;
}
frameFlags |= camera.pendingFlags;

const bool hardDiscontinuity = (frameFlags & (kFrameFlagFirstFrame | kFrameFlagTeleported |
                                              kFrameFlagPoleFlipped | kFrameFlagModeChanged)) != 0u;

const glm::dvec3 unwrappedDelta = hardDiscontinuity
	? glm::dvec3(0.0)
	: (camera.position - camera.prevPosition) - glm::dvec3(camera.lastWrapShiftX, 0.0, 0.0);

// Transforms a point relative to the current camera (w=1) or a direction (w=0) into last frame's clip space.
const glm::dmat4 prevViewProjRelCurrD = hardDiscontinuity
	? (camera.projD * camera.camRelViewD)
	: (camera.prevProjD * camera.prevCamRelViewD * glm::translate(glm::dmat4(1.0), unwrappedDelta));

FrameUBO ubo{};
ubo.viewMatrix              = camera.viewMatrix;
ubo.invViewMatrix           = camera.invViewMatrix;
ubo.projMatrix              = camera.projMatrix;
ubo.invProjMatrix           = camera.invProjMatrix;
ubo.viewProjMatrix          = camera.viewProjMatrix;
ubo.invViewProjMatrix       = camera.invViewProjMatrix;

ubo.camRelViewMatrix        = camera.camRelViewMatrix;
ubo.camRelViewProjMatrix    = camera.camRelViewProjMatrix;
ubo.invCamRelViewProjMatrix = camera.invCamRelViewProjMatrix;

ubo.prevCamRelViewMatrix    = camera.prevCamRelViewMatrix;
ubo.prevProjMatrix          = camera.prevProjMatrix;
ubo.prevInvProjMatrix       = camera.prevInvProjMatrix;
ubo.previousViewProjMatrix  = camera.prevViewProjMatrix;
ubo.prevViewProjRelCurr     = glm::mat4(prevViewProjRelCurrD);

ubo.cameraOffset            = glm::vec4(camera.cellAnchor.offset, terrainManager.GetBaseTexelSize());
ubo.previousCameraOffset    = glm::vec4(camera.prevCellAnchor.offset, 0.0f);
ubo.cameraDelta             = glm::vec4(glm::vec3(unwrappedDelta), 0.0f);
ubo.cameraWorldUV           = glm::vec4(camera.cellAnchor.uv, camera.prevCellAnchor.uv);
ubo.worldGridParams         = glm::vec4(
	static_cast<float>(world::kCellSize),
	static_cast<float>(world::kInvCellSize),
	static_cast<float>(world::kInvWorldSpanX),
	static_cast<float>(world::kInvWorldSpanZ)
);

const float invW            = (extent.width > 0)  ? (1.0f / static_cast<float>(extent.width))  : 0.0f;
const float invH            = (extent.height > 0) ? (1.0f / static_cast<float>(extent.height)) : 0.0f;
ubo.viewportSize            = glm::vec4(static_cast<float>(extent.width), static_cast<float>(extent.height), invW, invH);
ubo.projParams              = camera.projParams;
ubo.prevProjParams          = camera.prevProjParams;
ubo.jitter                  = glm::vec4(camera.jitter, camera.prevJitter);
ubo.zBufferParams           = glm::vec4(camera.zBufferParams, camera.prevZBufferParams);

ubo.cameraCellMorton         = camera.cellAnchor.morton;
ubo.previousCameraCellMorton = camera.prevCellAnchor.morton;
ubo.farPlane                 = camera.farPlane;
ubo.prevFarPlane             = camera.prevFarPlane;

ubo.frameIndex              = frameNumber;
ubo.globalSeed              = globalSeed;
ubo.frameRandom             = static_cast<std::uint32_t>(rng());
ubo.frameFlags              = frameFlags;

ubo.time                    = static_cast<float>(simulationTime);
ubo.timeMs                  = static_cast<std::uint32_t>(simulationTime * 1000.0);
ubo.terrainSSBOIndices      = glm::uvec4(
	physicalRegistry.BufferIndexOf(graph::IdOf<TerrainPageTableSlotBuffer>()),
	physicalRegistry.BufferIndexOf(graph::IdOf<TerrainChunkPositionBuffer>()),
	physicalRegistry.BufferIndexOf(graph::IdOf<TerrainChunkAttributeBuffer>()),
	physicalRegistry.BufferIndexOf(graph::IdOf<TerrainChunkMetaBuffer>())
);
ubo.deltaTime               = deltaTime;
ubo.realDeltaTime           = realDeltaTime;

		if (frameUboMapped[activeFrame]) {
			std::memcpy(frameUboMapped[activeFrame], &ubo, sizeof(FrameUBO));
			vmaFlushAllocation(allocator, frameUboAllocations[activeFrame], 0, sizeof(FrameUBO));
		}

		LightingUBO lightingUbo = lightManager.GetLightingUBO();
		if (lightingUboMapped[activeFrame]) {
			std::memcpy(lightingUboMapped[activeFrame], &lightingUbo, sizeof(LightingUBO));
			vmaFlushAllocation(allocator, lightingUboAllocations[activeFrame], 0, sizeof(LightingUBO));
		}

		if (atmosphereUboMapped[activeFrame]) {
			std::memcpy(atmosphereUboMapped[activeFrame], &atmosphere, sizeof(AtmospherePushConstants));
			vmaFlushAllocation(allocator, atmosphereUboAllocations[activeFrame], 0, sizeof(AtmospherePushConstants));
		}
		// autoExposureBuffers[] is tunables-only now (LayerDataHost no longer holds any of
		// bloom_downsample.comp's update_layer_ae-owned fields -- see AutoExposureStateBuffer
		// below for those), so there's nothing left here that a full overwrite could stomp. Kept
		// as an explicit per-field sync (SyncAutoExposureTunables) rather than a bulk memcpy
		// anyway -- see that function's own comment.
		if (autoExposureMapped[activeFrame]) {
			auto* mappedExposure = static_cast<ExposureDataHost*>(autoExposureMapped[activeFrame]);
			mappedExposure->numLayers = s_exposureData.numLayers;
			for (std::int32_t i = 0; i < s_exposureData.numLayers; ++i) {
				ApplyExposureEV100Bounds(static_cast<std::size_t>(i), s_exposureData.layers[i].data);
				SyncAutoExposureTunables(mappedExposure->layers[i].data, s_exposureData.layers[i].data);
				mappedExposure->layers[i].targetDepth = s_exposureData.layers[i].targetDepth;
				mappedExposure->layers[i].falloffWidth = s_exposureData.layers[i].falloffWidth;
				mappedExposure->layers[i].falloffRate = s_exposureData.layers[i].falloffRate;
				mappedExposure->layers[i].priority = s_exposureData.layers[i].priority;
				mappedExposure->layers[i].enabled = s_exposureData.layers[i].enabled;
				mappedExposure->layers[i].isMain = s_exposureData.layers[i].isMain;
				mappedExposure->layers[i].isSky = s_exposureData.layers[i].isSky;
				mappedExposure->layers[i].isCloud = s_exposureData.layers[i].isCloud;
			}
			vmaFlushAllocation(allocator, autoExposureAllocations[activeFrame], 0, sizeof(ExposureDataHost));
		}
		// AutoExposureStateBuffer is the single persistent buffer bloom_downsample.comp's
		// update_layer_ae actually accumulates into (see its own Engine.cpp creation comment) --
		// read it directly into the debug-display copy every frame. No frame-overlap delay
		// needed here (unlike the old per-slot s_exposureReadback this replaces): there's only
		// one real buffer now, so there's no "wait for a slot to cycle back around" to reason
		// about, just a live read of whatever the GPU wrote last.
		if (autoExposureStateMapped) {
			// Invalidate before reading -- unlike every other mapped buffer in this file (CPU
			// only ever writes those, never reads), this is the one place the CPU reads back
			// data the GPU wrote, every frame. VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
			// (used to pick this allocation's memory type, same flag LightningStrikePool's
			// write-only allocation uses) only promises the memory type is good for host
			// *writes* -- nothing guarantees it's HOST_COHERENT for a GPU-write-then-CPU-read,
			// so skip relying on whatever coherency the picked memory type happens to have.
			vmaInvalidateAllocation(allocator, autoExposureStateAllocation, 0, sizeof(AutoExposureStateHost));
			std::memcpy(&s_exposureStateReadback, autoExposureStateMapped, sizeof(AutoExposureStateHost));
		}
		physicalRegistry.RegisterImportedBuffer<AutoExposureBuffer>(
			autoExposureBuffers[activeFrame],
			graph::StorageBufferDesc(sizeof(ExposureDataHost)),
			true
		);

		// CdlGradingLayers (frameSet binding 6, cdl_grading.glsl) has no shader-owned state to
		// preserve -- unlike ExposureDataHost, nothing on the GPU ever writes it, so a full
		// overwrite here is safe every frame.
		if (cdlGradingMapped[activeFrame]) {
			std::memcpy(cdlGradingMapped[activeFrame], &s_cdlGradingLayers, sizeof(CdlGradingLayersHost));
			vmaFlushAllocation(allocator, cdlGradingAllocations[activeFrame], 0, sizeof(CdlGradingLayersHost));
		}

		// CpuLightsBuffer/GpuLightsBuffer are real catalog-provisioned, bindless-indexed graph
		// resources now (resources/core.hpp) -- CpuLightsBuffer's sole producer is
		// LightManager's own PredefinedBufferNode (registered below, inside frameGraph's
		// Register<>() block, via LightManager::RegisterBufferNode), GpuLightsBuffer's is
		// GpuLightsResetNode. Neither needs an Engine-owned raw VMA buffer or a RegisterImportedBuffer
		// call the way the old hybrid LightsBuffer did.

		// ClusteredLighting (frame set binding 3, shaders/lighting.glsl's uClusters) -- S0 fix,
		// design plan's restructure: this used to be a Create()'d transient graph buffer with
		// its own Desc() while the real data lived here, in clusterGridBuffers[], imported
		// separately into set 0 -- the graph's buffer barriers named the wrong VkBuffer
		// entirely, a phantom resource. Imported right after InitFrameSet's binding setup
		// covers it, and ClusterLightAssignmentNode's Setup() now does a real Modify<>()
		// against it.
		physicalRegistry.RegisterImportedBuffer<ClusteredLighting>(
			clusterGridBuffers[activeFrame],
			graph::StorageBufferDesc(TOTAL_CLUSTERS * sizeof(ClusterGPU)),
			true
		);

		// bindlessBindings.set/layout (set 1) never change frame to frame -- only frameSet
		// actually varies here, since it's the only piece that's genuinely double-buffered. This
		// still runs every frame rather than once at init because activeFrame does.
		graph::PhysicalResourceRegistry::BindlessBindings bindlessBindings{};
		bindlessBindings.set = bindlessDescriptorSet;
		bindlessBindings.layout = bindlessSetLayout;
		bindlessBindings.sampledImage2DBinding = 0;
		bindlessBindings.sampledImage2DArrayBinding = 1;
		bindlessBindings.samplerBinding = 2;
		bindlessBindings.storageImageBinding = 3;
		bindlessBindings.accelerationStructureBinding = 4;
		bindlessBindings.sampledImage3DBinding = 5;
		bindlessBindings.storageBufferBinding = 6;
		bindlessBindings.stencilImage2DBinding = 7;
		bindlessBindings.frameSet = frameDescriptorSets[activeFrame];
		bindlessBindings.frameSetLayout = frameSetLayout;
		physicalRegistry.SetGlobalDescriptorSet(bindlessBindings);

		uint32_t lods = terrainManager.GetNumLODs();
		uint32_t meshletsPerRow = constants::Class::Terrain::MeshletsPerRow;
		uint32_t totalMeshlets = lods * meshletsPerRow * meshletsPerRow;

		glm::uvec4 terrainGridParams(lods, meshletsPerRow, totalMeshlets, constants::Class::Terrain::MapDim);

		bool forceRegeneration = terrainManager.ShouldForceRegeneration();

		// SetFrameParams is a data-flow concern (this frame's camera/water-level/LOD data),
		// deliberately kept separate from NodeServices/InitAll -- see the CRTP auto-registration
		// plan's Context section. Unlike Init (once, heterogeneous per node type), every node
		// that has per-frame data at all shares this one bundle and pulls out whichever fields
		// it needs (render::HasSetFrameParams, include/render/NodeLifecycle.hpp) -- nodes with no
		// per-frame data (GradientNode, the atmosphere LUT nodes, ParticleSystemNode) are silently
		// skipped, so Engine builds exactly one NodeFrameParams and hands it to every registered
		// node uniformly, the same shape as InitAll/DestroyAll/RegisterAllInto.
		const auto& lights = lightManager.GetLights();
		glm::vec3   sunDirGlobal = (lights.size() > 0) ? glm::normalize(-lights[0].direction)
													   : glm::vec3(0.0f, 1.0f, 0.0f);
		glm::vec3   sunRadiance = (lights.size() > 0) ? (lights[0].color * lights[0].intensity)
													  : glm::vec3(3.0f, 2.94f, 2.76f);
		glm::vec3   moonDirGlobal = (lights.size() > 1) ? glm::normalize(-lights[1].direction)
														: glm::vec3(0.0f, -1.0f, 0.0f);
		glm::vec3   moonRadiance = (lights.size() > 1) ? (lights[1].color * lights[1].intensity)
													   : glm::vec3(0.1f, 0.12f, 0.16f);

		glm::vec3 sunDir = sunDirGlobal;
		glm::vec3 moonDir = moonDirGlobal;

		render::NodeFrameParams frameParams{
			.cameraPosition = currCamPosF,
			.previousCameraPosition = prevCamPosF,
			.cameraForward = camera.GetForward(),
			.cameraUp = camera.GetUp(),
			.cameraRight = camera.GetRight(),
			.fov = camera.fov,
			.aspectRatio = camera.aspectRatio,
			.terrainGridParams = terrainGridParams,
			.forceRegeneration = forceRegeneration,
			.waterColor = glm::vec3(0.05f, 0.45f, 0.85f),
			.waterLevel = 0.0f,
			.sunDir = sunDir,
			.sunRadiance = sunRadiance,
			.moonDir = moonDir,
			.moonRadiance = moonRadiance,
			.time = ubo.time,
			.deltaTime = deltaTime,
			.timeMs = ubo.timeMs,
			.worldScale = 1.0f,
			.multiScatScale = atmosphereManager.GetMultiScatScale(),
			.cloudShadowIntensity = 0.5f,
			.skyExposure = lightManager.GetSkyExposure(),
			.registry = &registry,
			.atmosphere = atmosphere,
			.pauseState = pauseState,
		};
		auto& nodeRegistry = render::EngineNodeRegistry::Instance();
		nodeRegistry.SetFrameParamsAll(frameParams);

		graph::Graph frameGraph;
		// CpuLightsBuffer/GpuLightsBuffer need no Import<> fallback the way the old hybrid
		// LightsBuffer did: GpuLightsResetNode (CpuLightsBuffer's analogue is LightManager's own
		// PredefinedBufferNode, registered via RegisterBufferNode below) is never gated by
		// IParticleManager::IsEnabled() or anything else, so it's always a real, active
		// producer. CpuLightsBuffer's Lifetime::External (ExternalBuffer<>, same mechanism
		// ParticleTypeBuffer already relies on) means a frame where LightManager's upload node
		// goes inactive (nothing changed) still leaves every reader seeing the last real
		// upload, not a "no producer this frame" validation error.
		frameGraph.Register<graph::Import<ClusteredLighting>>();
		materialManager.RegisterBufferNode(frameGraph, physicalRegistry.Catalog());
		lightManager.RegisterBufferNode(frameGraph);
		foliageManager.RegisterTableNode(frameGraph);
		modelRegistry.RegisterBufferNodes(frameGraph, physicalRegistry.Catalog());
		decorAS.RegisterBufferNode(frameGraph, physicalRegistry.Catalog(), modelRegistry);
		terrainAS.RegisterBufferNode(frameGraph, physicalRegistry.Catalog());
		const glm::vec3 camFwd3 = -glm::vec3(ubo.invViewMatrix[2]);
		terrainManager.UpdateChunks(
			glm::vec2(camera.position.x, camera.position.z),
			glm::vec2(camFwd3.x, camFwd3.z),
			frameNumber,
			forceRegeneration
		);
		terrainManager.RegisterChunkBufferNodes(frameGraph, physicalRegistry.Catalog());
		modelInstanceManager.SetCurrentTimeMs(ubo.timeMs);
		modelInstanceManager.RegisterBufferNodes(frameGraph, physicalRegistry.Catalog());
		nodeRegistry.RegisterAllInto(frameGraph);

		graph::FrameContext ctx{.width = extent.width, .height = extent.height, .frameIndex = frameNumber};

		// Shared between both paths below -- the single-queue path appends this directly to
		// frame.commandBuffer; the multi-queue path passes it as ExternalGraphicsSync::beforeClose,
		// run on the Graphics lane's last segment right before QueueRecorder::Execute closes and
		// submits it.
		auto recordPresentBarrier = [&](vk::CommandBuffer cmd) {
			// Transition swapchain image layout to PRESENT_SRC_KHR for presentation. oldLayout/
			// srcStage/srcAccess come from the registry's tracked state rather than being
			// hardcoded -- DeferredNode's Modify<Swapchain> always leaves it at exactly
			// {eColorAttachmentOptimal, eColorAttachmentOutput, eColorAttachmentWrite|Read} today
			// (see tests/test_resource_state.cpp's swapchain-chain case), but reading it instead of
			// assuming it means this stays correct the day a different node becomes the last writer.
			auto                    swapchainTex = physicalRegistry.GetTexture<Swapchain>();
			vk::ImageMemoryBarrier2 presentBarrier{};
			presentBarrier.setSrcStageMask(
				swapchainTex ? swapchainTex->GetLastStage() : vk::PipelineStageFlagBits2::eColorAttachmentOutput
			);
			presentBarrier.setSrcAccessMask(
				swapchainTex ? swapchainTex->GetLastAccess() : vk::AccessFlagBits2::eColorAttachmentWrite
			);
			presentBarrier.setDstStageMask(vk::PipelineStageFlagBits2::eBottomOfPipe);
			presentBarrier.setDstAccessMask(vk::AccessFlagBits2::eNone);
			presentBarrier.setOldLayout(
				swapchainTex ? swapchainTex->GetCurrentLayout() : vk::ImageLayout::eColorAttachmentOptimal
			);
			presentBarrier.setNewLayout(vk::ImageLayout::ePresentSrcKHR);
			presentBarrier.setSubresourceRange(vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
			presentBarrier.setImage(swapchainImages[swapchainImageIndex]);

			vk::DependencyInfo presentDepInfo{};
			presentDepInfo.setImageMemoryBarriers(presentBarrier);
			cmd.pipelineBarrier2(presentDepInfo);
		};

		try {
			if (useQueueRecorder) {
				// Mirrors PhysicalExecutionBackend::Execute's own NodeContext construction
				// (PhysicalExecutionBackend.hpp) -- frameSet/globalSet/width/height/frameIndex/
				// resources are the backend-level handles every node needs regardless of which
				// backend records it; .cmd is left default here since QueueRecorder's own
				// RunQueueBatch sets it fresh per node.
				graph::NodeContext nodeCtx{};
				nodeCtx.width = extent.width;
				nodeCtx.height = extent.height;
				nodeCtx.frameIndex = frameNumber;
				nodeCtx.resources = &physicalRegistry;
				nodeCtx.frameSet =
					static_cast<void*>(static_cast<VkDescriptorSet>(physicalRegistry.GetFrameDescriptorSet()));
				nodeCtx.frameSetLayout = static_cast<void*>(
					static_cast<VkDescriptorSetLayout>(physicalRegistry.GetFrameDescriptorSetLayout())
				);
				nodeCtx.globalSet =
					static_cast<void*>(static_cast<VkDescriptorSet>(physicalRegistry.GetBindlessDescriptorSet()));
				nodeCtx.globalSetLayout = static_cast<void*>(
					static_cast<VkDescriptorSetLayout>(physicalRegistry.GetBindlessDescriptorSetLayout())
				);

				graph::ExternalGraphicsSync externalSync{};
				externalSync.waitSemaphore = frame.swapchainSemaphore;
				// eAllCommands, not eColorAttachmentOutput (unverified attempt #2 at a real
				// hardware WRITE_AFTER_READ-against-vkAcquireNextImageKHR hazard, reported every
				// frame under both GraphicsOnly and Heft -- attempt #1, swapping BarrierTranslator's
				// first-touch src fallback from eTopOfPipe to eNone, made no observable difference
				// at all, confirming the issue isn't on that side). Strictly safer than a narrower
				// mask regardless of whether it's the actual fix: broadening a wait can only add
				// synchronization, never remove any, so every batch's own real dependency on this
				// semaphore still holds either way.
				externalSync.waitStage = vk::PipelineStageFlagBits2::eAllCommands;
				externalSync.signalSemaphore = swapchainRenderSemaphores[swapchainImageIndex];
				externalSync.signalStage = vk::PipelineStageFlagBits2::eAllCommands;
				externalSync.beforeClose = recordPresentBarrier;

				queueRecorder.Execute(frameGraph, ctx, physicalRegistry, nodeCtx, effectivePlacement, externalSync);
			} else {
				graph::PhysicalExecutionBackend backend(physicalRegistry);
				backend.SetQueueSet(queueSet);
				graph::CommandBuffer graphCmd{static_cast<void*>(static_cast<VkCommandBuffer>(frame.commandBuffer))};
				// enableAliasing=false: ImageAliasPool/BufferAliasPool's block bookkeeping
				// (PhysicalResource.hpp) records neither an occupant's identity nor its liveness,
				// only the schedule stage its lifetime last touched -- and that bookkeeping is
				// never refreshed for a key that keeps hitting ProvisionTexture's desc-match early
				// return (PhysicalRegistry.hpp), which every steady-state resource here does every
				// frame. A window resize (or any new/changed key) can then bind a fresh image onto
				// a block a live resource still occupies. See FRAME_GRAPH_MIGRATION_TODO.md for the
				// full writeup; this was already the migration plan's own recommendation before
				// shipping true.
				backend.Execute(frameGraph, ctx, graphCmd, false);
			}
		} catch (const std::exception& e) {
			// A frame graph compile/execute failure is a deterministic structural bug (a phase
			// violation, a circular dependency, a missing producer), not a transient one -- next
			// frame's graph is built the same way and throws the identical exception. Flagged fatal
			// below so Run() stops calling DrawFrame instead of retrying and re-logging this every
			// frame forever; the rest of this catch block still finishes cleaning up *this* frame's
			// already-acquired swapchain image/semaphore before returning.
			spdlog::critical("Frame graph execution failed: {} -- shutting down.", e.what());
			fatalErrorEncountered = true;

			if (useQueueRecorder) {
				// Mirrors the GraphicsOnly branch below: consume the acquire semaphore, advance
				// (only) the Graphics lane's own timeline, present nothing -- design plan's S4
				// catch path. See QueueRecorder::AbandonFrame's own comment for why nothing any
				// lane partially recorded this frame is ever submitted.
				queueRecorder.AbandonFrame(frame.swapchainSemaphore, vk::PipelineStageFlagBits2::eAllCommands);
			} else {
				frame.commandBuffer.end();

				// backend.Execute throws before recording anything into frame.commandBuffer
				// (Provision, which is where this can fail, runs before the command buffer is ever
				// touched) -- so this is submitting an empty but valid begin/end pair, purely to
				// consume frame.swapchainSemaphore's signal from the acquire above. Skipping the
				// submit entirely would leave that semaphore signaled, and the next time this frame
				// slot's semaphore is reused for acquireNextImageKHR (FRAME_OVERLAP frames from now),
				// the validation layer correctly flags "Semaphore must not be currently signaled".
				// presentKHR is skipped on purpose: the swapchain image's layout was never
				// transitioned to ePresentSrcKHR (the graph never ran), so presenting it now would be
				// invalid -- this frame is simply dropped, not shown with stale/undefined content.
				vk::CommandBufferSubmitInfo cmdSubmitInfo{};
				cmdSubmitInfo.setCommandBuffer(frame.commandBuffer);

				vk::SemaphoreSubmitInfo waitInfo{};
				waitInfo.setSemaphore(frame.swapchainSemaphore);
				waitInfo.setStageMask(vk::PipelineStageFlagBits2::eAllCommands);

				vk::SemaphoreSubmitInfo frameTimelineSignalInfo{};
				frameTimelineSignalInfo.setSemaphore(frameTimelineSemaphore);
				frameTimelineSignalInfo.setValue(frameNumber + 1);
				frameTimelineSignalInfo.setStageMask(vk::PipelineStageFlagBits2::eAllCommands);

				vk::SubmitInfo2 recoverySubmitInfo{};
				recoverySubmitInfo.setWaitSemaphoreInfos(waitInfo);
				recoverySubmitInfo.setSignalSemaphoreInfos(frameTimelineSignalInfo);
				recoverySubmitInfo.setCommandBufferInfos(cmdSubmitInfo);
				graphicsQueue.submit2(recoverySubmitInfo, nullptr);
			}

			frameNumber++;
			return;
		}

		terrainManager.ResetForceRegeneration();

		// Completion capture for a pending terrain readback, now that this frame's real
		// (semaphore, value) completion pair is known -- design plan's S4 TerrainManager
		// completion hookup. Must run after Execute() returns in both branches: under
		// useQueueRecorder, PendingReadbackQueue()'s lane has only just closed+submitted inside
		// Execute() itself; under GraphicsOnly, frameNumber+1 is the value the submit below is
		// about to signal (deterministic in advance, so order relative to that submit doesn't
		// matter for this case).
		if (terrainManager.HasPendingCompletionCapture()) {
			if (useQueueRecorder) {
				graph::QueueLane& lane = queueRecorder.Lane(terrainManager.PendingReadbackQueue());
				terrainManager.CaptureReadbackCompletion(lane.Timeline(), lane.LastSubmittedValue());
			} else {
				terrainManager.CaptureReadbackCompletion(frameTimelineSemaphore, frameNumber + 1);
			}
		}

		if (!useQueueRecorder) {
			recordPresentBarrier(frame.commandBuffer);
			frame.commandBuffer.end();

			// 4. Submit to GPU (Using Vulkan 1.4 / Sync2 API)
			vk::CommandBufferSubmitInfo cmdSubmitInfo{};
			cmdSubmitInfo.setCommandBuffer(frame.commandBuffer);

			std::vector<vk::SemaphoreSubmitInfo> waitInfos;

			// eAllCommands, not eColorAttachmentOutput -- see the matching comment on
			// externalSync.waitStage above for why (unverified attempt #2 at a real-hardware
			// WRITE_AFTER_READ hazard against vkAcquireNextImageKHR, reported under both
			// GraphicsOnly and Heft equally; this is GraphicsOnly's own copy of that same wait).
			vk::SemaphoreSubmitInfo waitInfo{};
			waitInfo.setSemaphore(frame.swapchainSemaphore);
			waitInfo.setStageMask(vk::PipelineStageFlagBits2::eAllCommands);

			waitInfos.push_back(waitInfo);

			std::vector<vk::SemaphoreSubmitInfo> signalInfos;

			// eAllCommands, not eAllGraphics: a compute dispatch recorded into this same command
			// buffer sits outside eAllGraphics' scope, so a signal there would let the CPU reset
			// this slot's command pool (frameTimelineSemaphore) or let the presentation engine read
			// the swapchain image (swapchainRenderSemaphores) while trailing compute work is still
			// in flight.
			vk::SemaphoreSubmitInfo renderSignalInfo{};
			renderSignalInfo.setSemaphore(swapchainRenderSemaphores[swapchainImageIndex]);
			renderSignalInfo.setStageMask(vk::PipelineStageFlagBits2::eAllCommands);
			signalInfos.push_back(renderSignalInfo);

			vk::SemaphoreSubmitInfo frameTimelineSignalInfo{};
			frameTimelineSignalInfo.setSemaphore(frameTimelineSemaphore);
			frameTimelineSignalInfo.setValue(frameNumber + 1);
			frameTimelineSignalInfo.setStageMask(vk::PipelineStageFlagBits2::eAllCommands);
			signalInfos.push_back(frameTimelineSignalInfo);

			vk::SubmitInfo2 submitInfo{};
			submitInfo.setWaitSemaphoreInfos(waitInfos);
			submitInfo.setSignalSemaphoreInfos(signalInfos);
			submitInfo.setCommandBufferInfos(cmdSubmitInfo);

			graphicsQueue.submit2(submitInfo, nullptr);
		}
		// useQueueRecorder: the present-layout barrier, the Graphics lane's close+submit, and its
		// extra signal on swapchainRenderSemaphores[swapchainImageIndex] all already happened
		// inside queueRecorder.Execute() above (recordPresentBarrier as its beforeClose hook,
		// externalSync.signalSemaphore as its extra CloseAndSubmit signal) -- nothing left to
		// record or submit manually here.

		// 5. Present
		vk::PresentInfoKHR presentInfo{};
		presentInfo.setWaitSemaphores(swapchainRenderSemaphores[swapchainImageIndex]);
		vk::SwapchainKHR swapchain = vkbSwapchain.swapchain;
		presentInfo.setSwapchains(swapchain);
		presentInfo.setImageIndices(swapchainImageIndex);

		vk::Result presentResult = graphicsQueue.presentKHR(presentInfo);
		if (presentResult == vk::Result::eErrorOutOfDateKHR || presentResult == vk::Result::eSuboptimalKHR ||
		    windowResized) {
			windowResized = false;
			RecreateSwapchain();
		}

		for (auto& handler : systemHandlers) {
			if (handler) {
				handler->PostFrame(*this, frameDetails);
			}
		}

		frameNumber++;
	}

	void Engine::InitFrameSet() {
		if (frameSetLayout) {
			return;
		}

		// Binding 2 (formerly LightsBuffer) is deliberately absent, not renumbered into --
		// CpuLightsBuffer/GpuLightsBuffer moved to the bindless storage-buffer catalog (binding
		// 6 of set 1), so every other binding here keeps its original number rather than
		// cascading a renumber through every shader that hardcodes one of them.
		std::array<vk::DescriptorSetLayoutBinding, 8> bindings{};
		// Binding 0: FrameUBO
		bindings[0]
			.setBinding(0)
			.setDescriptorType(vk::DescriptorType::eUniformBuffer)
			.setDescriptorCount(1)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 1: LightingUBO
		bindings[1]
			.setBinding(1)
			.setDescriptorType(vk::DescriptorType::eUniformBuffer)
			.setDescriptorCount(1)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 3: ClusterGridBuffer
		bindings[2]
			.setBinding(3)
			.setDescriptorType(vk::DescriptorType::eStorageBuffer)
			.setDescriptorCount(1)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 4: AtmosphereUBO
		bindings[3]
			.setBinding(4)
			.setDescriptorType(vk::DescriptorType::eUniformBuffer)
			.setDescriptorCount(1)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 5: AutoExposureBuffer
		bindings[4]
			.setBinding(5)
			.setDescriptorType(vk::DescriptorType::eStorageBuffer)
			.setDescriptorCount(1)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 6: CdlGradingLayers
		bindings[5]
			.setBinding(6)
			.setDescriptorType(vk::DescriptorType::eStorageBuffer)
			.setDescriptorCount(1)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 7: LightningStrikePool
		bindings[6]
			.setBinding(7)
			.setDescriptorType(vk::DescriptorType::eStorageBuffer)
			.setDescriptorCount(1)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 8: AutoExposureStateBuffer
		bindings[7]
			.setBinding(8)
			.setDescriptorType(vk::DescriptorType::eStorageBuffer)
			.setDescriptorCount(1)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);

		vk::DescriptorSetLayoutCreateInfo layoutInfo{};
		layoutInfo.setBindings(bindings);
		frameSetLayout = device.createDescriptorSetLayout(layoutInfo);

		std::array<vk::DescriptorPoolSize, 2> poolSizes{
			vk::DescriptorPoolSize{vk::DescriptorType::eUniformBuffer, 4 * FRAME_OVERLAP},
			vk::DescriptorPoolSize{vk::DescriptorType::eStorageBuffer, 5 * FRAME_OVERLAP}
		};
		vk::DescriptorPoolCreateInfo poolInfo{};
		poolInfo.setPoolSizes(poolSizes);
		poolInfo.setMaxSets(FRAME_OVERLAP);
		frameDescriptorPool = device.createDescriptorPool(poolInfo);

		// LightningStrikePool: one persistent allocation, not per-FRAME_OVERLAP-slot like
		// everything else here -- see the member comment in Engine.hpp. Zeroed once so
		// ringCounter starts at 0 and every slot's lifetime starts at 0 (nothing renders until a
		// real climate_ca.comp trigger claims a slot).
		{
			VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
			bufferInfo.size = sizeof(LightningStrikePoolLayout);
			bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
			const auto concurrentFamilies = physicalRegistry.ConcurrentFamilies();
			if (concurrentFamilies.size() > 1) {
				bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
				bufferInfo.queueFamilyIndexCount = static_cast<std::uint32_t>(concurrentFamilies.size());
				bufferInfo.pQueueFamilyIndices = concurrentFamilies.data();
			}
			VmaAllocationCreateInfo allocCreateInfo{};
			allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
			allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
				VMA_ALLOCATION_CREATE_MAPPED_BIT;
			VkBuffer          rawBuffer = VK_NULL_HANDLE;
			VmaAllocationInfo allocResultInfo{};
			if (vmaCreateBuffer(
					allocator, &bufferInfo, &allocCreateInfo, &rawBuffer, &lightningStrikePoolAllocation, &allocResultInfo
				) != VK_SUCCESS) {
				spdlog::critical("Failed to create LightningStrikePool buffer with VMA");
				throw std::runtime_error("Failed to create LightningStrikePool buffer with VMA");
			}
			lightningStrikePoolBuffer = rawBuffer;
			if (allocResultInfo.pMappedData) {
				std::memset(allocResultInfo.pMappedData, 0, sizeof(LightningStrikePoolLayout));
			}
			// One-time: this handle never changes, same as TerrainReadbackStaging's own
			// RegisterImportedBuffer call (also outside the per-frame DrawFrame loop).
			physicalRegistry.RegisterImportedBuffer<LightningStrikePool>(
				lightningStrikePoolBuffer,
				graph::ResourceDesc{
					.kind = graph::ResourceDesc::Kind::Buffer,
					.usageMask = static_cast<std::uint32_t>(vk::BufferUsageFlagBits::eStorageBuffer),
					.byteSize = sizeof(LightningStrikePoolLayout),
				},
				false
			);
		}

		// AutoExposureStateBuffer: one persistent allocation, not per-FRAME_OVERLAP-slot --
		// bloom_downsample.comp's update_layer_ae owns this (adaptedLuminance/stats/EMAs/
		// autoUchimura*/histogram), and splitting it across FRAME_OVERLAP(=2) separate real
		// buffers meant two independent, half-frame-rate-sampled EMA sequences interleaving
		// every displayed frame -- each only ever updated every *other* frame, so they'd diverge
		// from each other whenever the scene brightness changed between consecutive frames,
		// visible as flashing/alternating brightness. Worst right at startup, before either
		// sequence has converged to the real scene value, and during fast swings (lightning)
		// where the two sequences sample the changing signal differently. Seeded from
		// AutoExposureStateHost's own field defaults (not zeroed) so the very first frame
		// doesn't start adaptedLuminance from 0 either -- same reasoning as autoExposureBuffers[i]'s
		// s_exposureData seed below, just for the half of this data that isn't per-slot anymore.
		{
			VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
			bufferInfo.size = sizeof(AutoExposureStateHost);
			bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
			const auto concurrentFamilies = physicalRegistry.ConcurrentFamilies();
			if (concurrentFamilies.size() > 1) {
				bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
				bufferInfo.queueFamilyIndexCount = static_cast<std::uint32_t>(concurrentFamilies.size());
				bufferInfo.pQueueFamilyIndices = concurrentFamilies.data();
			}
			VmaAllocationCreateInfo allocCreateInfo{};
			allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
			allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
				VMA_ALLOCATION_CREATE_MAPPED_BIT;
			VkBuffer          rawBuffer = VK_NULL_HANDLE;
			VmaAllocationInfo allocResultInfo{};
			if (vmaCreateBuffer(
					allocator, &bufferInfo, &allocCreateInfo, &rawBuffer, &autoExposureStateAllocation, &allocResultInfo
				) != VK_SUCCESS) {
				spdlog::critical("Failed to create AutoExposureStateBuffer with VMA");
				throw std::runtime_error("Failed to create AutoExposureStateBuffer with VMA");
			}
			autoExposureStateBuffer = rawBuffer;
			autoExposureStateMapped = allocResultInfo.pMappedData;
			if (autoExposureStateMapped) {
				AutoExposureStateHost seed{};
				std::memcpy(autoExposureStateMapped, &seed, sizeof(AutoExposureStateHost));
			}
			physicalRegistry.RegisterImportedBuffer<AutoExposureStateBuffer>(
				autoExposureStateBuffer,
				graph::ResourceDesc{
					.kind = graph::ResourceDesc::Kind::Buffer,
					.usageMask = static_cast<std::uint32_t>(vk::BufferUsageFlagBits::eStorageBuffer),
					.byteSize = sizeof(AutoExposureStateHost),
					// This genuinely is a resource meant to live indefinitely once allocated,
					// surviving any frame TonemapComputeNode is inactive (ResourceDesc::persistent's
					// own comment, Execution.hpp) -- unlike LightningStrikePool, which is zeroed
					// (not meaningfully seeded) at creation, this buffer is seeded with real,
					// meaningful default values just above, so hasDefinedContents=true is the
					// accurate statement too.
					.persistent = true,
				},
				true
			);
		}

		std::vector<vk::DescriptorSetLayout> layouts(FRAME_OVERLAP, frameSetLayout);
		vk::DescriptorSetAllocateInfo        allocInfo{};
		allocInfo.setDescriptorPool(frameDescriptorPool);
		allocInfo.setSetLayouts(layouts);

		auto allocatedSets = device.allocateDescriptorSets(allocInfo);
		for (size_t i = 0; i < FRAME_OVERLAP; ++i) {
			frameDescriptorSets[i] = allocatedSets[i];

			auto createBufferHelper = [&](VkDeviceSize       size,
			                              VkBufferUsageFlags usage,
			                              vk::Buffer&        buf,
			                              VmaAllocation&     alloc,
			                              void**             mapped) {
				VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
				bufferInfo.size = size;
				bufferInfo.usage = usage;
				// These frame-set buffers (FrameUBO, AutoExposureBuffer, etc.) live
				// outside the registry, so they don't get PhysicalResource.hpp's
				// BuildBufferCreateInfo treatment -- but they're read and written by real graph
				// nodes (ClusterLightAssignmentNode, ExposureNode, ...) just like any registry
				// resource, so the same CONCURRENT-vs-EXCLUSIVE call applies, design plan's S4.
				const auto concurrentFamilies = physicalRegistry.ConcurrentFamilies();
				if (concurrentFamilies.size() > 1) {
					bufferInfo.sharingMode = VK_SHARING_MODE_CONCURRENT;
					bufferInfo.queueFamilyIndexCount = static_cast<std::uint32_t>(concurrentFamilies.size());
					bufferInfo.pQueueFamilyIndices = concurrentFamilies.data();
				}

				VmaAllocationCreateInfo allocCreateInfo{};
				allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
				if (mapped) {
					allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
						VMA_ALLOCATION_CREATE_MAPPED_BIT;
				}

				VkBuffer          rawBuffer = VK_NULL_HANDLE;
				VmaAllocationInfo allocResultInfo{};
				if (vmaCreateBuffer(allocator, &bufferInfo, &allocCreateInfo, &rawBuffer, &alloc, &allocResultInfo) !=
				    VK_SUCCESS) {
					spdlog::error("Failed to create buffer with VMA");
					return false;
				}
				buf = rawBuffer;
				if (mapped) {
					*mapped = allocResultInfo.pMappedData;
				}
				return true;
			};

			createBufferHelper(
				sizeof(FrameUBO),
				VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
				frameUboBuffers[i],
				frameUboAllocations[i],
				&frameUboMapped[i]
			);
			createBufferHelper(
				sizeof(LightingUBO),
				VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
				lightingUboBuffers[i],
				lightingUboAllocations[i],
				&lightingUboMapped[i]
			);
			createBufferHelper(
				TOTAL_CLUSTERS * sizeof(ClusterGPU),
				VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
				clusterGridBuffers[i],
				clusterGridAllocations[i],
				nullptr
			);
			createBufferHelper(
				sizeof(AtmospherePushConstants),
				VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
				atmosphereUboBuffers[i],
				atmosphereUboAllocations[i],
				&atmosphereUboMapped[i]
			);
			createBufferHelper(
				sizeof(ExposureDataHost),
				VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
				autoExposureBuffers[i],
				autoExposureAllocations[i],
				&autoExposureMapped[i]
			);
			// Seed sane defaults once, before any frame runs: nothing else ever writes this
			// buffer's tunable fields for slot i until DrawFrame's per-frame sync below, and the
			// compute shader's own histogram/adaptedLuminance/EMA accumulation only makes sense
			// starting from s_exposureData's zeroed statistics, not whatever VMA handed back.
			if (autoExposureMapped[i]) {
				for (std::int32_t layerIdx = 0; layerIdx < s_exposureData.numLayers; ++layerIdx) {
					ApplyExposureEV100Bounds(
						static_cast<std::size_t>(layerIdx),
						s_exposureData.layers[static_cast<std::size_t>(layerIdx)].data
					);
				}
				std::memcpy(autoExposureMapped[i], &s_exposureData, sizeof(ExposureDataHost));
			}
			createBufferHelper(
				sizeof(CdlGradingLayersHost),
				VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
				cdlGradingBuffers[i],
				cdlGradingAllocations[i],
				&cdlGradingMapped[i]
			);
			if (cdlGradingMapped[i]) {
				std::memcpy(cdlGradingMapped[i], &s_cdlGradingLayers, sizeof(CdlGradingLayersHost));
			}
			// Binding 2 (formerly LightsBuffer) deliberately absent -- see InitFrameSet's
			// identical comment. Array positions below no longer match binding numbers 1:1;
			// each write's own .setDstBinding() call is what actually matters.
			std::array<vk::DescriptorBufferInfo, 8> bufferDescs{};
			bufferDescs[0].setBuffer(frameUboBuffers[i]).setOffset(0).setRange(sizeof(FrameUBO));
			bufferDescs[1].setBuffer(lightingUboBuffers[i]).setOffset(0).setRange(sizeof(LightingUBO));
			bufferDescs[2].setBuffer(clusterGridBuffers[i]).setOffset(0).setRange(TOTAL_CLUSTERS * sizeof(ClusterGPU));
			bufferDescs[3].setBuffer(atmosphereUboBuffers[i]).setOffset(0).setRange(sizeof(AtmospherePushConstants));
			bufferDescs[4].setBuffer(autoExposureBuffers[i]).setOffset(0).setRange(sizeof(ExposureDataHost));
			bufferDescs[5].setBuffer(cdlGradingBuffers[i]).setOffset(0).setRange(sizeof(CdlGradingLayersHost));
			// Same single buffer for every i -- see lightningStrikePoolBuffer's member comment.
			bufferDescs[6]
				.setBuffer(lightningStrikePoolBuffer)
				.setOffset(0)
				.setRange(sizeof(LightningStrikePoolLayout));
			// Same single buffer for every i -- see autoExposureStateBuffer's member comment.
			bufferDescs[7]
				.setBuffer(autoExposureStateBuffer)
				.setOffset(0)
				.setRange(sizeof(AutoExposureStateHost));

			std::array<vk::WriteDescriptorSet, 8> writes{};
			writes[0]
				.setDstSet(frameDescriptorSets[i])
				.setDstBinding(0)
				.setDescriptorType(vk::DescriptorType::eUniformBuffer)
				.setBufferInfo(bufferDescs[0]);
			writes[1]
				.setDstSet(frameDescriptorSets[i])
				.setDstBinding(1)
				.setDescriptorType(vk::DescriptorType::eUniformBuffer)
				.setBufferInfo(bufferDescs[1]);
			writes[2]
				.setDstSet(frameDescriptorSets[i])
				.setDstBinding(3)
				.setDescriptorType(vk::DescriptorType::eStorageBuffer)
				.setBufferInfo(bufferDescs[2]);
			writes[3]
				.setDstSet(frameDescriptorSets[i])
				.setDstBinding(4)
				.setDescriptorType(vk::DescriptorType::eUniformBuffer)
				.setBufferInfo(bufferDescs[3]);
			writes[4]
				.setDstSet(frameDescriptorSets[i])
				.setDstBinding(5)
				.setDescriptorType(vk::DescriptorType::eStorageBuffer)
				.setBufferInfo(bufferDescs[4]);
			writes[5]
				.setDstSet(frameDescriptorSets[i])
				.setDstBinding(6)
				.setDescriptorType(vk::DescriptorType::eStorageBuffer)
				.setBufferInfo(bufferDescs[5]);
			writes[6]
				.setDstSet(frameDescriptorSets[i])
				.setDstBinding(7)
				.setDescriptorType(vk::DescriptorType::eStorageBuffer)
				.setBufferInfo(bufferDescs[6]);
			writes[7]
				.setDstSet(frameDescriptorSets[i])
				.setDstBinding(8)
				.setDescriptorType(vk::DescriptorType::eStorageBuffer)
				.setBufferInfo(bufferDescs[7]);

			device.updateDescriptorSets(writes, nullptr);
		}
	}

	void Engine::CleanupFrameSet() {
		for (size_t i = 0; i < FRAME_OVERLAP; i++) {
			if (frameUboBuffers[i] && frameUboAllocations[i]) {
				vmaDestroyBuffer(allocator, frameUboBuffers[i], frameUboAllocations[i]);
				frameUboBuffers[i] = nullptr;
				frameUboAllocations[i] = nullptr;
				frameUboMapped[i] = nullptr;
			}
			if (lightingUboBuffers[i] && lightingUboAllocations[i]) {
				vmaDestroyBuffer(allocator, lightingUboBuffers[i], lightingUboAllocations[i]);
				lightingUboBuffers[i] = nullptr;
				lightingUboAllocations[i] = nullptr;
				lightingUboMapped[i] = nullptr;
			}
			if (atmosphereUboBuffers[i] && atmosphereUboAllocations[i]) {
				vmaDestroyBuffer(allocator, atmosphereUboBuffers[i], atmosphereUboAllocations[i]);
				atmosphereUboBuffers[i] = nullptr;
				atmosphereUboAllocations[i] = nullptr;
				atmosphereUboMapped[i] = nullptr;
			}
			if (autoExposureBuffers[i] && autoExposureAllocations[i]) {
				vmaDestroyBuffer(allocator, autoExposureBuffers[i], autoExposureAllocations[i]);
				autoExposureBuffers[i] = nullptr;
				autoExposureAllocations[i] = nullptr;
				autoExposureMapped[i] = nullptr;
			}
			if (cdlGradingBuffers[i] && cdlGradingAllocations[i]) {
				vmaDestroyBuffer(allocator, cdlGradingBuffers[i], cdlGradingAllocations[i]);
				cdlGradingBuffers[i] = nullptr;
				cdlGradingAllocations[i] = nullptr;
				cdlGradingMapped[i] = nullptr;
			}
			if (clusterGridBuffers[i] && clusterGridAllocations[i]) {
				vmaDestroyBuffer(allocator, clusterGridBuffers[i], clusterGridAllocations[i]);
				clusterGridBuffers[i] = nullptr;
				clusterGridAllocations[i] = nullptr;
			}
		}
		if (lightningStrikePoolBuffer && lightningStrikePoolAllocation) {
			vmaDestroyBuffer(allocator, lightningStrikePoolBuffer, lightningStrikePoolAllocation);
			lightningStrikePoolBuffer = nullptr;
			lightningStrikePoolAllocation = nullptr;
		}
		if (autoExposureStateBuffer && autoExposureStateAllocation) {
			vmaDestroyBuffer(allocator, autoExposureStateBuffer, autoExposureStateAllocation);
			autoExposureStateBuffer = nullptr;
			autoExposureStateAllocation = nullptr;
			autoExposureStateMapped = nullptr;
		}
		if (frameDescriptorPool) {
			device.destroyDescriptorPool(frameDescriptorPool);
			frameDescriptorPool = nullptr;
		}
		if (frameSetLayout) {
			device.destroyDescriptorSetLayout(frameSetLayout);
			frameSetLayout = nullptr;
		}
	}

	void Engine::InitGlobalDescriptors() {
		if (bindlessSetLayout) {
			return;
		}
		std::array<vk::DescriptorSetLayoutBinding, 8> bindings{};
		// Binding 0: uTextures2D
		bindings[0]
			.setBinding(0)
			.setDescriptorType(vk::DescriptorType::eSampledImage)
			.setDescriptorCount(maxBindlessSampledImages)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 1: uTextureArrays
		bindings[1]
			.setBinding(1)
			.setDescriptorType(vk::DescriptorType::eSampledImage)
			.setDescriptorCount(64)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 2: uSamplers
		bindings[2]
			.setBinding(2)
			.setDescriptorType(vk::DescriptorType::eSampler)
			.setDescriptorCount(kBindlessSamplerCount)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 3: uImagesRGBA32F
		bindings[3]
			.setBinding(3)
			.setDescriptorType(vk::DescriptorType::eStorageImage)
			.setDescriptorCount(256)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 4: uTLAS
		bindings[4]
			.setBinding(4)
			.setDescriptorType(vk::DescriptorType::eAccelerationStructureKHR)
			.setDescriptorCount(4)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 5: uTextures3D
		bindings[5]
			.setBinding(5)
			.setDescriptorType(vk::DescriptorType::eSampledImage)
			.setDescriptorCount(32)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 6: bindless storage buffers (no single canonical GLSL declaration -- each
		// consumer aliases its own struct at this binding, same idiom as uImagesRGBA32F's
		// image2D/image2DArray/image3D aliases at binding 3). AssignAndWriteBindlessBufferIndex
		// (PhysicalRegistry.hpp) auto-registers *every* eStorageBuffer-usage buffer here the
		// moment it's provisioned, regardless of whether anything actually reads its index --
		// confirmed on real hardware that 20+ distinct keys are live today (entity, material,
		// clustered lighting, 5x foliage archetype/instance, 5x gltf geometry, the full
		// Model*/decor buffer set, 7x particle buffers now that the cluster's reactivated), and
		// BindlessArena's own index 0 is never handed out (see its own comment), so 16 slots
		// only ever gave 15 usable ones -- confirmed overflowing on real hardware as a
		// "vkUpdateDescriptorSets ... oversteps the bounds of this binding" validation error
		// (same fix landed independently on both the main-unified and model-work branches once
		// each side's own buffer growth pushed the same pre-existing 16-slot cap over). 64 gives
		// real headroom beyond today's count.
		bindings[6]
			.setBinding(6)
			.setDescriptorType(vk::DescriptorType::eStorageBuffer)
			.setDescriptorCount(128)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);
		// Binding 7: uUTextures2D -- stencil-aspect-only sampled catalog (bindless.glsl). Small
		// count: only a combined depth-stencil format with real eSampled usage registers here
		// (PhysicalRegistry::AssignAndWriteBindlessIndices), which today is just GBufferDepth.
		bindings[7]
			.setBinding(7)
			.setDescriptorType(vk::DescriptorType::eSampledImage)
			.setDescriptorCount(16)
			.setStageFlags(vk::ShaderStageFlagBits::eAll);

		std::array<vk::DescriptorBindingFlags, 8> bindingFlags{
			vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind,
			vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind,
			vk::DescriptorBindingFlags{},
			vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind,
			vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind,
			vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind,
			vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind,
			vk::DescriptorBindingFlagBits::ePartiallyBound | vk::DescriptorBindingFlagBits::eUpdateAfterBind,
		};
		vk::DescriptorSetLayoutBindingFlagsCreateInfo bindingFlagsInfo{};
		bindingFlagsInfo.setBindingFlags(bindingFlags);

		vk::DescriptorSetLayoutCreateInfo layoutInfo{};
		layoutInfo.setBindings(bindings);
		layoutInfo.setFlags(vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool);
		layoutInfo.pNext = &bindingFlagsInfo;
		bindlessSetLayout = device.createDescriptorSetLayout(layoutInfo);

		// Single instance -- never duplicated per frame, unlike the frame set above: a
		// resource's descriptor is written once at creation and read for the rest of its life,
		// so there is no in-flight copy to keep separate the way the per-frame UBO needs.
		std::array<vk::DescriptorPoolSize, 5> poolSizes{
			// +16 for binding 7 (uUTextures2D, the stencil-only sampled catalog)
			vk::DescriptorPoolSize{vk::DescriptorType::eSampledImage, maxBindlessSampledImages + 64 + 32 + 16},
			vk::DescriptorPoolSize{vk::DescriptorType::eSampler, kBindlessSamplerCount},
			vk::DescriptorPoolSize{vk::DescriptorType::eStorageImage, 256},
			vk::DescriptorPoolSize{vk::DescriptorType::eAccelerationStructureKHR, 4},
			vk::DescriptorPoolSize{vk::DescriptorType::eStorageBuffer, 128}, // matches binding 6's descriptorCount above
		};
		vk::DescriptorPoolCreateInfo poolInfo{};
		poolInfo.setPoolSizes(poolSizes);
		poolInfo.setMaxSets(1);
		poolInfo.setFlags(vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind);
		bindlessDescriptorPool = device.createDescriptorPool(poolInfo);

		vk::DescriptorSetAllocateInfo allocInfo{};
		allocInfo.setDescriptorPool(bindlessDescriptorPool);
		allocInfo.setSetLayouts(bindlessSetLayout);
		bindlessDescriptorSet = device.allocateDescriptorSets(allocInfo).front();

		// Sampler catalog: engine-owned entries
		auto makeSampler = [&](vk::Filter filter,
							vk::SamplerAddressMode addrU,
							vk::SamplerAddressMode addrV,
							bool mipmap) {
			vk::SamplerCreateInfo info{};
			info.setMagFilter(filter)
				.setMinFilter(filter)
				.setAddressModeU(addrU)
				.setAddressModeV(addrV)
				.setAddressModeW(addrV)
				.setMipmapMode(mipmap ? vk::SamplerMipmapMode::eLinear : vk::SamplerMipmapMode::eNearest)
				.setMinLod(0.0f)
				.setMaxLod(mipmap ? VK_LOD_CLAMP_NONE : 0.25f);
			return device.createSampler(info);
		};
		bindlessSamplers[0] = makeSampler(vk::Filter::eNearest, vk::SamplerAddressMode::eClampToEdge, vk::SamplerAddressMode::eClampToEdge, false);
		bindlessSamplers[1] = makeSampler(vk::Filter::eLinear,  vk::SamplerAddressMode::eClampToEdge, vk::SamplerAddressMode::eClampToEdge, false);
		bindlessSamplers[2] = makeSampler(vk::Filter::eLinear,  vk::SamplerAddressMode::eRepeat,      vk::SamplerAddressMode::eRepeat,      true);
		bindlessSamplers[3] = makeSampler(vk::Filter::eNearest, vk::SamplerAddressMode::eRepeat,      vk::SamplerAddressMode::eRepeat,      false);
		bindlessSamplers[4] = makeSampler(vk::Filter::eLinear,  vk::SamplerAddressMode::eRepeat,      vk::SamplerAddressMode::eClampToEdge, false);
		bindlessSamplers[5] = makeSampler(vk::Filter::eNearest, vk::SamplerAddressMode::eRepeat,      vk::SamplerAddressMode::eClampToEdge, false);

		Shader::RegisterDefaultConstants();

		std::array<vk::DescriptorImageInfo, kBindlessSamplerCount> samplerInfos{};
		for (std::uint32_t i = 0; i < kBindlessSamplerCount; ++i) {
			samplerInfos[i].setSampler(bindlessSamplers[i]);
		}
		vk::WriteDescriptorSet samplerWrite{};
		samplerWrite.setDstSet(bindlessDescriptorSet);
		samplerWrite.setDstBinding(2);
		samplerWrite.setDstArrayElement(0);
		samplerWrite.setDescriptorType(vk::DescriptorType::eSampler);
		samplerWrite.setImageInfo(samplerInfos);
		device.updateDescriptorSets(samplerWrite, {});

		// Seeds the registry immediately (rather than waiting for the first DrawFrame) so that
		// Init()'s own RegisterImportedTexture calls (terrain clipmap/min-max/biome/visibility,
		// below) have a real set to write their bindless descriptors into -- a texture only gets
		// AssignAndWriteBindlessIndices'd once at registration, so missing this window here would
		// leave it with an assigned index number but a never-written descriptor. DrawFrame
		// rebuilds this every frame regardless (frameSet is the only piece that actually varies
		// frame to frame), so frame 0 here is just a placeholder.
		graph::PhysicalResourceRegistry::BindlessBindings bindlessBindings{};
		bindlessBindings.set = bindlessDescriptorSet;
		bindlessBindings.layout = bindlessSetLayout;
		bindlessBindings.sampledImage2DBinding = 0;
		bindlessBindings.sampledImage2DArrayBinding = 1;
		bindlessBindings.samplerBinding = 2;
		bindlessBindings.storageImageBinding = 3;
		bindlessBindings.accelerationStructureBinding = 4;
		bindlessBindings.sampledImage3DBinding = 5;
		bindlessBindings.storageBufferBinding = 6;
		bindlessBindings.stencilImage2DBinding = 7;
		bindlessBindings.frameSet = frameDescriptorSets[0];
		bindlessBindings.frameSetLayout = frameSetLayout;
		physicalRegistry.SetGlobalDescriptorSet(bindlessBindings);
	}

	void Engine::CleanupGlobalDescriptors() {
		for (vk::Sampler& sampler : bindlessSamplers) {
			if (sampler) {
				device.destroySampler(sampler);
				sampler = nullptr;
			}
		}
		if (bindlessDescriptorPool) {
			device.destroyDescriptorPool(bindlessDescriptorPool);
			bindlessDescriptorPool = nullptr;
		}
		if (bindlessSetLayout) {
			device.destroyDescriptorSetLayout(bindlessSetLayout);
			bindlessSetLayout = nullptr;
		}
	}

} // namespace brassica
