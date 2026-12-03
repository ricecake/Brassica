#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "vulkan/vulkan.hpp"
#include <glm/glm.hpp>

#include "constants.h"
#include "graph/Graph.hpp"
#include "render/ShaderSet.hpp"
#include "types/AtmospherePushConstants.hpp"
#include "VulkanCompat.hpp"
#include <entt/entity/registry.hpp>

namespace brassica {
	class ShaderWatcher;

	namespace graph {
		class PhysicalResourceRegistry;
	}
} // namespace brassica

namespace brassica::render {

	class PipelineLibrary;

	struct NodeServices {
		vk::Device                       device;
		PipelineLibrary*                 pipelineLibrary = nullptr;
		ShaderWatcher*                   shaderWatcher = nullptr;
		const DispatchLoaderDynamic*     dispatchLoader = nullptr;
		graph::PhysicalResourceRegistry* physicalRegistry = nullptr;
		vk::Format                       swapchainFormat = vk::Format::eUndefined;
	};

	struct NodeFrameParams {
		glm::vec3  cameraPosition{0.0f};
		glm::vec3  previousCameraPosition{-9999.0f};
		glm::vec3  cameraForward{0.0f, 0.0f, -1.0f};
		glm::vec3  cameraUp{0.0f, 1.0f, 0.0f};
		glm::vec3  cameraRight{1.0f, 0.0f, 0.0f};
		float      fov{1.2f};
		float      aspectRatio{1.7777778f};
		glm::uvec4 terrainGridParams{
			constants::Class::Terrain::DefaultMaxLODs,
			constants::Class::Terrain::MeshletsPerRow,
			constants::Class::Terrain::TotalMeshlets,
			constants::Class::Terrain::MapDim
		};
		bool      forceRegeneration{true};
		glm::vec3 waterColor{0.05f, 0.45f, 0.85f};
		float     waterLevel{0.0f};
		glm::vec3 sunDir{0.0f, 1.0f, 0.0f};
		glm::vec3 sunRadiance{3.0f, 2.94f, 2.76f};
		glm::vec3 moonDir{0.0f, -1.0f, 0.0f};
		glm::vec3 moonRadiance{0.1f, 0.12f, 0.16f};
		float     time{0.0f};
		// Real per-frame delta time (Engine::DrawFrame's own clamped deltaTime local) -- most
		// nodes assume a fixed 60fps step instead of reading this (see e.g. LightningAgeNode.hpp's
		// comment), but TonemapComputeNode's auto-exposure EMA adaptation genuinely needs it to
		// stay framerate-independent.
		float deltaTime{1.0f / 60.0f};
		// Model-instance wind-sway gust phase (model_live_eval.comp's uTimeMs) -- a plain
		// millisecond counter, independent of deltaTime's framerate-adaptation role above.
		std::uint32_t   timeMs{0};
		float           worldScale{1.0f};
		float           multiScatScale{1.0f};
		float           cloudShadowIntensity{0.5f};
		float           skyExposure{1.0f};
		entt::registry* registry = nullptr;
		// Not for shader delivery -- shaders read the real values from the global AtmosphereUBO
		// (atmosphere/common.glsl, set 0 binding 4). This is here purely so
		// AtmosphereRegenerationState::ShouldRegenerate (the 3 LUT nodes) has a current value to
		// byte-compare against each frame.
		AtmospherePushConstants atmosphere{};
	};

	template <typename T>
	concept HasSetFrameParams = requires(T t, const NodeFrameParams& p) { t.SetFrameParams(p); };

	template <typename T>
	concept HasRoles = requires { typename T::Roles; };

	template <typename T>
	concept HasPushMember = requires(T& t) { t.push; };

	template <typename T>
	concept HasShaderSetMember = requires(T& t, const NodeServices& s, vk::Device d) {
		t.shaders.Init(s);
		t.shaders.Destroy(d);
	};

	template <typename T>
	concept HasServicesMember = requires(T& t, const NodeServices& s) {
		{ t.services } -> std::same_as<NodeServices&>;
	};

	template <typename T>
	concept HasInit = requires(T& t, const NodeServices& s) { t.Init(s); };

	template <typename T>
	concept HasDestroy = requires(T& t, vk::Device d) { t.Destroy(d); };

	struct INodeLifecycle {
		virtual ~INodeLifecycle() = default;
		virtual void Init(const NodeServices&) = 0;
		virtual void Destroy(vk::Device) = 0;
		virtual void RegisterInto(graph::Graph&) = 0;
		virtual void SetFrameParams(const NodeFrameParams&) = 0;
	};

	template <graph::BuilderNode T>
	struct NodeLifecycle final: INodeLifecycle {
		T value{};

		void Init(const NodeServices& s) override {
			if constexpr (HasServicesMember<T>) {
				value.services = s;
			}
			if constexpr (HasShaderSetMember<T>) {
				value.shaders.Init(s, detail::TypeDebugName<T>());
			}
			if constexpr (HasInit<T>) {
				value.Init(s);
			}
		}

		void Destroy(vk::Device d) override {
			if constexpr (HasDestroy<T>) {
				value.Destroy(d);
			}
			if constexpr (HasShaderSetMember<T>) {
				value.shaders.Destroy(d);
			}
		}

		void RegisterInto(graph::Graph& g) override { g.RegisterRef(value); }

		void SetFrameParams(const NodeFrameParams& p) override {
			if constexpr (HasRoles<T>) {
				T::Roles::SetFrameParams(p, value);
			}
			if constexpr (HasSetFrameParams<T>) {
				value.SetFrameParams(p);
			}
		}
	};

	class EngineNodeRegistry {
	public:
		static EngineNodeRegistry& Instance() {
			static EngineNodeRegistry instance;
			return instance;
		}

		template <typename T>
		void RegisterType() {
			m_factories.push_back([] { return std::make_unique<NodeLifecycle<T>>(); });
		}

		void CreateAll() {
			m_instances.clear();
			m_instances.reserve(m_factories.size());
			for (auto& factory : m_factories) {
				m_instances.push_back(factory());
			}
		}

		void InitAll(const NodeServices& services) {
			for (auto& node : m_instances) {
				node->Init(services);
			}
		}

		void DestroyAll(vk::Device device) {
			for (auto& node : m_instances) {
				node->Destroy(device);
			}
		}

		void RegisterAllInto(graph::Graph& graph) {
			for (auto& node : m_instances) {
				node->RegisterInto(graph);
			}
		}

		void SetFrameParamsAll(const NodeFrameParams& params) {
			for (auto& node : m_instances) {
				node->SetFrameParams(params);
			}
		}

		template <typename T>
		T* GetNode() {
			for (auto& node : m_instances) {
				if (auto* lifecycle = dynamic_cast<NodeLifecycle<T>*>(node.get())) {
					return &lifecycle->value;
				}
			}
			return nullptr;
		}

		[[nodiscard]] std::size_t RegisteredTypeCount() const { return m_factories.size(); }

	private:
		std::vector<std::function<std::unique_ptr<INodeLifecycle>()>> m_factories;
		std::vector<std::unique_ptr<INodeLifecycle>>                  m_instances;
	};

	template <typename Derived>
	struct NodeRegistrar {
		static bool _registered;
	};

	template <typename Derived>
	bool NodeRegistrar<Derived>::_registered = [] {
		EngineNodeRegistry::Instance().RegisterType<Derived>();
		return true;
	}();

} // namespace brassica::render

#define BRASSICA_REGISTER_NODE(Type) template bool ::brassica::render::NodeRegistrar<Type>::_registered
