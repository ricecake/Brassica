// include/render/DebugLabel.hpp
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <string_view>

#include "VulkanCompat.hpp"
#include "vulkan/vulkan.hpp"

namespace brassica::render {

	namespace LabelColor {
		inline constexpr std::array<float, 4> Frame    {0.85f, 0.85f, 0.85f, 1.0f};
		inline constexpr std::array<float, 4> Graphics {0.30f, 0.65f, 1.00f, 1.0f};
		inline constexpr std::array<float, 4> Compute  {0.35f, 0.90f, 0.45f, 1.0f};
		inline constexpr std::array<float, 4> Transfer {1.00f, 0.65f, 0.25f, 1.0f};
		inline constexpr std::array<float, 4> ZeroInit {0.75f, 0.45f, 0.95f, 1.0f};
		inline constexpr std::array<float, 4> Present  {0.95f, 0.35f, 0.35f, 1.0f};

		inline constexpr std::array<float, 4> DomainLabelColor(const brassica::graph::ExecutionDomain& domain){
			if (domain == brassica::graph::ExecutionDomain::Graphics) {
				return Graphics;
			}
			if (domain == brassica::graph::ExecutionDomain::Compute) {
				return Compute;
			}
			if (domain == brassica::graph::ExecutionDomain::Transfer) {
				return Transfer;
			}
		}
	} // namespace LabelColor

	class DebugLabels {
	public:
		static void Init(const DispatchLoaderDynamic* loader, bool enabled = true) {
			s_loader = enabled ? loader : nullptr;
		}
		static void Reset() { s_loader = nullptr; }

		static bool Available() {
			return s_loader &&
			       s_loader->vkCmdBeginDebugUtilsLabelEXT &&
			       s_loader->vkCmdEndDebugUtilsLabelEXT;
		}

		// Copies into a stack buffer because vkCmdBeginDebugUtilsLabelEXT reads pLabelName
		// synchronously; safe for non-null-terminated string_view (e.g. TypeName<T>()).
		static void Begin(vk::CommandBuffer cmd, std::string_view name,
		                  const std::array<float, 4>& color = LabelColor::Frame) {
			if (!cmd || !Available()) {
				return;
			}
			char buf[256];
			const std::size_t len = std::min(name.size(), sizeof(buf) - 1);
			std::memcpy(buf, name.data(), len);
			buf[len] = '\0';

			VkDebugUtilsLabelEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
			info.pLabelName = buf;
			std::memcpy(info.color, color.data(), sizeof(info.color));
			s_loader->vkCmdBeginDebugUtilsLabelEXT(static_cast<VkCommandBuffer>(cmd), &info);
		}

		static void End(vk::CommandBuffer cmd) {
			if (!cmd || !Available()) {
				return;
			}
			s_loader->vkCmdEndDebugUtilsLabelEXT(static_cast<VkCommandBuffer>(cmd));
		}

		static void Insert(vk::CommandBuffer cmd, std::string_view name,
		                   const std::array<float, 4>& color = LabelColor::Frame) {
			if (!cmd || !s_loader || !s_loader->vkCmdInsertDebugUtilsLabelEXT) {
				return;
			}
			char buf[256];
			const std::size_t len = std::min(name.size(), sizeof(buf) - 1);
			std::memcpy(buf, name.data(), len);
			buf[len] = '\0';

			VkDebugUtilsLabelEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
			info.pLabelName = buf;
			std::memcpy(info.color, color.data(), sizeof(info.color));
			s_loader->vkCmdInsertDebugUtilsLabelEXT(static_cast<VkCommandBuffer>(cmd), &info);
		}

		template <typename VkHppHandle>
		static void SetObjectName(vk::Device device, VkHppHandle handle, std::string_view name) {
			if (!device || !handle || !s_loader || !s_loader->vkSetDebugUtilsObjectNameEXT) {
				return;
			}
			char buf[256];
			const std::size_t len = std::min(name.size(), sizeof(buf) - 1);
			std::memcpy(buf, name.data(), len);
			buf[len] = '\0';

			VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
			info.objectType = static_cast<VkObjectType>(VkHppHandle::objectType);
			info.objectHandle = reinterpret_cast<std::uint64_t>(static_cast<typename VkHppHandle::CType>(handle));
			info.pObjectName = buf;
			s_loader->vkSetDebugUtilsObjectNameEXT(static_cast<VkDevice>(device), &info);
		}

	private:
		static inline const DispatchLoaderDynamic* s_loader = nullptr;
	};

	class ScopedDebugLabel {
	public:
		ScopedDebugLabel() = default;

		ScopedDebugLabel(vk::CommandBuffer cmd, std::string_view name,
		                 const std::array<float, 4>& color = LabelColor::Frame,
		                 bool supported = true)
			: m_cmd(supported ? cmd : vk::CommandBuffer{}) {
			if (m_cmd && DebugLabels::Available()) {
				DebugLabels::Begin(m_cmd, name, color);
				m_active = true;
			}
		}

		ScopedDebugLabel(const ScopedDebugLabel&) = delete;
		ScopedDebugLabel& operator=(const ScopedDebugLabel&) = delete;

		ScopedDebugLabel(ScopedDebugLabel&& other) noexcept
			: m_cmd(other.m_cmd), m_active(other.m_active) {
			other.m_cmd = nullptr;
			other.m_active = false;
		}

		ScopedDebugLabel& operator=(ScopedDebugLabel&& other) noexcept {
			if (this != &other) {
				End();
				m_cmd = other.m_cmd;
				m_active = other.m_active;
				other.m_cmd = nullptr;
				other.m_active = false;
			}
			return *this;
		}

		~ScopedDebugLabel() { End(); }

		void End() {
			if (m_active) {
				DebugLabels::End(m_cmd);
				m_active = false;
			}
		}

	private:
		vk::CommandBuffer m_cmd{};
		bool              m_active = false;
	};

} // namespace brassica::render
