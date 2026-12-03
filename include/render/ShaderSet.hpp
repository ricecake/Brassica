#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "spdlog/spdlog.h"
#include "vulkan/vulkan.hpp"

#include "Shader.hpp"
#include "ShaderWatcher.hpp"

namespace brassica::render {

	template <std::size_t N>
	struct FixedString {
		char value[N]{};
		constexpr FixedString() = default;

		template <std::size_t M>
			requires(M <= N)
		constexpr FixedString(const char (&str)[M]) {
			std::copy_n(str, M, value);
		}

		constexpr const char* c_str() const noexcept { return value; }

		constexpr operator std::string_view() const noexcept { return std::string_view{value}; }
	};

	template <std::size_t N>
	FixedString(const char (&)[N]) -> FixedString<N>;

	template <typename ShaderT, FixedString Path>
	struct ShaderStage {
		using Shader = ShaderT;
		static constexpr auto kPath = Path;
	};

	namespace detail {

		template <typename ShaderT>
		bool CompileStageFile(ShaderT& shader, vk::Device device, const char* path) {
			if constexpr (requires { shader.CompileFromFile(device, path); }) {
				return shader.CompileFromFile(device, path);
			} else if constexpr (requires { shader.CompileTaskFromFile(device, path); }) {
				return shader.CompileTaskFromFile(device, path);
			} else if constexpr (requires { shader.CompileMeshFromFile(device, path); }) {
				return shader.CompileMeshFromFile(device, path);
			} else if constexpr (requires { shader.CompileVertexFromFile(device, path); }) {
				return shader.CompileVertexFromFile(device, path);
			} else if constexpr (requires { shader.CompileFragmentFromFile(device, path); }) {
				return shader.CompileFragmentFromFile(device, path);
			} else if constexpr (requires { shader.CompileComputeFromFile(device, path); }) {
				return shader.CompileComputeFromFile(device, path);
			} else {
				static_assert(sizeof(ShaderT) == 0, "Unsupported shader type in ShaderSet");
			}
		}

		template <typename T>
		constexpr std::string_view TypeDebugName() noexcept {
			return std::source_location::current().function_name();
		}

	} // namespace detail

	template <typename... Stages>
		requires(sizeof...(Stages) > 0)
	struct ShaderSet {
		static constexpr bool kIsCompute = (sizeof...(Stages) == 1) &&
			(std::derived_from<typename Stages::Shader, ComputeShader> && ...);

		static constexpr bool kIsGraphics = (std::derived_from<typename Stages::Shader, GraphicsShader> && ...);

		static_assert(
			kIsCompute || kIsGraphics,
			"ShaderSet must contain either a single ComputeShader or one or more GraphicsShaders."
		);

		std::tuple<typename Stages::Shader...> shaders{};

		void Init(vk::Device device, ShaderWatcher* watcher = nullptr, std::string_view label = "ShaderSet") {
			if (!CompileAll(device, std::index_sequence_for<Stages...>{})) {
				spdlog::critical("{} shader compilation failed.", label);
				throw std::runtime_error(std::string(label) + " shader compilation failed.");
			}
			if (watcher) {
				RegisterShaders(*watcher);
			}
		}

		template <typename ServicesT>
			requires requires(const ServicesT& s) {
				s.device;
				s.shaderWatcher;
			}
		void Init(const ServicesT& services, std::string_view label = "ShaderSet") {
			Init(services.device, services.shaderWatcher, label);
		}

		void RegisterShaders(ShaderWatcher& watcher) { RegisterAll(watcher, std::index_sequence_for<Stages...>{}); }

		void Destroy(vk::Device device) { DestroyAll(device, std::index_sequence_for<Stages...>{}); }

		[[nodiscard]] auto GraphicsStages()
			requires kIsGraphics {
			return GraphicsArrayImpl(std::index_sequence_for<Stages...>{});
		}

		[[nodiscard]] ComputeShader& ComputeStage()
			requires kIsCompute {
			return std::get<0>(shaders);
		}

	private:
		template <std::size_t... Is>
		bool CompileAll(vk::Device device, std::index_sequence<Is...>) {
			return (detail::CompileStageFile(std::get<Is>(shaders), device, Stages::kPath.c_str()) && ...);
		}

		template <std::size_t... Is>
		void RegisterAll(ShaderWatcher& watcher, std::index_sequence<Is...>) {
			(watcher.RegisterShader(&std::get<Is>(shaders)), ...);
		}

		template <std::size_t... Is>
		void DestroyAll(vk::Device device, std::index_sequence<Is...>) {
			(std::get<Is>(shaders).Destroy(device), ...);
		}

		template <std::size_t... Is>
		auto GraphicsArrayImpl(std::index_sequence<Is...>) {
			return std::array<GraphicsShader*, sizeof...(Stages)>{
				static_cast<GraphicsShader*>(&std::get<Is>(shaders))...
			};
		}
	};

} // namespace brassica::render