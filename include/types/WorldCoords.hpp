#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

#include "EngineConstants.hpp" // FAKE_PLANET_RADIUS
#include <glm/gtc/constants.hpp>

namespace brassica::world {

	inline constexpr double        kPlanetRadius = static_cast<double>(FAKE_PLANET_RADIUS); // 600,000.0 m
	inline constexpr double        kWorldSpanX = 2.0 * glm::pi<double>() * kPlanetRadius;   // ~3,769,911.184 m
	inline constexpr double        kWorldSpanZ = glm::pi<double>() * kPlanetRadius;         // ~1,884,955.592 m
	inline constexpr double        kWorldHalfSpanX = 0.5 * kWorldSpanX;
	inline constexpr double        kWorldHalfSpanZ = 0.5 * kWorldSpanZ;
	inline constexpr std::uint32_t kGridResX = 65536u; // 2^16, wraps cleanly mod 65536
	inline constexpr std::uint32_t kGridResZ = 32768u; // 2^15, square cells matching kGridResX
	inline constexpr double        kCellSize = kWorldSpanX / static_cast<double>(kGridResX); // ~57.5243 m
	inline constexpr double        kInvCellSize = 1.0 / kCellSize;
	inline constexpr double        kInvWorldSpanX = 1.0 / kWorldSpanX;
	inline constexpr double        kInvWorldSpanZ = 1.0 / kWorldSpanZ;

	[[nodiscard]] constexpr std::uint32_t MortonPart1By1(std::uint32_t v) {
		v &= 0x0000FFFFu;
		v = (v | (v << 8u)) & 0x00FF00FFu;
		v = (v | (v << 4u)) & 0x0F0F0F0Fu;
		v = (v | (v << 2u)) & 0x33333333u;
		v = (v | (v << 1u)) & 0x55555555u;
		return v;
	}

	[[nodiscard]] constexpr std::uint32_t MortonCompact1By1(std::uint32_t v) {
		v &= 0x55555555u;
		v = (v | (v >> 1u)) & 0x33333333u;
		v = (v | (v >> 2u)) & 0x0F0F0F0Fu;
		v = (v | (v >> 4u)) & 0x00FF00FFu;
		v = (v | (v >> 8u)) & 0x0000FFFFu;
		return v;
	}

	// Horizontal plane is X/Z (Y is altitude). Even bits = ix, odd bits = iz.
	[[nodiscard]] constexpr std::uint32_t MortonEncode2D(std::uint32_t ix, std::uint32_t iz) {
		return MortonPart1By1(ix) | (MortonPart1By1(iz) << 1u);
	}

	[[nodiscard]] constexpr glm::uvec2 MortonDecode2D(std::uint32_t code) {
		return {MortonCompact1By1(code), MortonCompact1By1(code >> 1u)};
	}

	struct CellAnchor {
		std::uint32_t morton{0};
		glm::vec3     offset{0.0f}; // xz in [-kCellSize/2, +kCellSize/2], y = absolute altitude
		glm::vec2     uv{0.0f};     // normalized [0, 1] world UV computed in double
	};

	[[nodiscard]] inline CellAnchor EncodeWorldPosition(const glm::dvec3& pos) {
		const double gx = (pos.x + kWorldHalfSpanX) * kInvCellSize;
		const double gz = (pos.z + kWorldHalfSpanZ) * kInvCellSize;

		const std::int64_t rawCellX = static_cast<std::int64_t>(std::floor(gx));
		const std::int64_t rawCellZ = static_cast<std::int64_t>(std::floor(gz));

		const std::uint32_t ix = static_cast<std::uint32_t>(rawCellX) & 0xFFFFu;
		const std::uint32_t iz = static_cast<std::uint32_t>(std::clamp<std::int64_t>(rawCellZ, 0, kGridResZ - 1));

		// Offset from unwrapped rawCellX prevents a 2*X_max jump at pos.x == +X_max.
		const double offsetX = (pos.x + kWorldHalfSpanX) - (static_cast<double>(rawCellX) + 0.5) * kCellSize;
		const double offsetZ = (pos.z + kWorldHalfSpanZ) - (static_cast<double>(iz) + 0.5) * kCellSize;

		const double rawU = (pos.x + kWorldHalfSpanX) * kInvWorldSpanX;
		const double u = rawU - std::floor(rawU);
		const double v = std::clamp((pos.z + kWorldHalfSpanZ) * kInvWorldSpanZ, 0.0, 1.0);

		return CellAnchor{
			.morton = MortonEncode2D(ix, iz),
			.offset = glm::vec3(static_cast<float>(offsetX), static_cast<float>(pos.y), static_cast<float>(offsetZ)),
			.uv = glm::vec2(static_cast<float>(u), static_cast<float>(v)),
		};
	}

	[[nodiscard]] inline glm::dvec3 DecodeWorldPosition(std::uint32_t morton, const glm::vec3& offset) {
		const glm::uvec2 cell = MortonDecode2D(morton);
		const double     x = -kWorldHalfSpanX + (static_cast<double>(cell.x) + 0.5) * kCellSize + offset.x;
		const double     z = -kWorldHalfSpanZ + (static_cast<double>(cell.y) + 0.5) * kCellSize + offset.z;
		return glm::dvec3(x, static_cast<double>(offset.y), z);
	}

	[[nodiscard]] inline glm::dvec3 ComputeDelta(const CellAnchor& a, const CellAnchor& b) {
		const glm::uvec2 ca = MortonDecode2D(a.morton);
		const glm::uvec2 cb = MortonDecode2D(b.morton);

		// Sign-extend 16-bit X delta to wrap seamlessly across the antimeridian.
		std::int32_t dx = static_cast<std::int32_t>((ca.x - cb.x) & 0xFFFFu);
		if (dx >= 32768) {
			dx -= 65536;
		}
		const std::int32_t dz = static_cast<std::int32_t>(ca.y) - static_cast<std::int32_t>(cb.y);

		return glm::dvec3(
			static_cast<double>(dx) * kCellSize + (static_cast<double>(a.offset.x) - b.offset.x),
			static_cast<double>(a.offset.y) - b.offset.y,
			static_cast<double>(dz) * kCellSize + (static_cast<double>(a.offset.z) - b.offset.z)
		);
	}

	[[nodiscard]] inline glm::mat4 MakeCamRelModelMatrix(const glm::dmat4& worldModel, const glm::dvec3& camPos) {
		glm::dmat4 rel = worldModel;
		rel[3] -= glm::dvec4(camPos, 0.0);
		return glm::mat4(rel);
	}
} // namespace brassica::world
