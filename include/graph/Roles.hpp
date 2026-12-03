// graph/Roles.hpp
#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include "vulkan/vulkan.hpp"

#include "graph/Execution.hpp"
#include "graph/SetupBuilder.hpp"

namespace brassica::graph {

	template <typename R>
	concept HasColorFormats = requires { R::kColorFormats; };

	template <typename R>
	concept HasDepthFormat = requires { R::kDepthFormat; };

	namespace detail {

		template <typename... Roles>
		consteval auto ExtractColorFormats() {
			constexpr std::size_t kCount = (0u + ... + (HasColorFormats<Roles> ? 1u : 0u));
			static_assert(kCount <= 1, "RolePack cannot combine multiple color-attachment roles.");
			if constexpr (kCount == 0) {
				return std::array<vk::Format, 0>{};
			} else {
				auto found = std::tuple_cat([]<typename R>() {
					if constexpr (HasColorFormats<R>)
						return std::tuple{R::kColorFormats};
					else
						return std::tuple<>{};
				}.template operator()<Roles>()...);
				return std::get<0>(found);
			}
		}

		template <typename... Roles>
		consteval vk::Format ExtractDepthFormat() {
			constexpr std::size_t kCount = (0u + ... + (HasDepthFormat<Roles> ? 1u : 0u));
			static_assert(kCount <= 1, "RolePack cannot combine multiple depth-attachment roles.");
			if constexpr (kCount == 0) {
				return vk::Format::eUndefined;
			} else {
				auto found = std::tuple_cat([]<typename R>() {
					if constexpr (HasDepthFormat<R>)
						return std::tuple{R::kDepthFormat};
					else
						return std::tuple<>{};
				}.template operator()<Roles>()...);
				return std::get<0>(found);
			}
		}

	} // namespace detail

	template <typename... Roles>
	struct RolePack {
		static constexpr auto       kColorFormats = detail::ExtractColorFormats<Roles...>();
		static constexpr vk::Format kDepthFormat = detail::ExtractDepthFormat<Roles...>();

		template <typename ParamsT, typename NodeT>
		static void SetFrameParams(const ParamsT& p, NodeT& node) {
			(
				[&]<typename R>() {
					if constexpr (requires { R::SetFrameParams(p, node); }) {
						R::SetFrameParams(p, node);
					} else if constexpr (requires { R::SetFrameParams(p); }) {
						R::SetFrameParams(p);
					}
				}.template operator()<Roles>(),
				...);
		}

		static void Setup(SetupBuilder& r, const FrameContext& frame) {
			(
				[&]<typename R>() {
					if constexpr (requires { R::Setup(r, frame); }) {
						R::Setup(r, frame);
					} else if constexpr (requires { R::Setup(r); }) {
						R::Setup(r);
					}
				}.template operator()<Roles>(),
				...);
		}

		template <typename PushT>
		static void Populate(NodeContext& ctx, PushT& push) {
			(
				[&]<typename R>() {
					if constexpr (requires { R::Populate(ctx, push); }) {
						R::Populate(ctx, push);
					}
				}.template operator()<Roles>(),
				...);
		}
	};
} // namespace brassica::graph
