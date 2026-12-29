#pragma once

#include "resources/ResourceTypes.hpp"

namespace brassica {

	namespace constants::Weather {
		constexpr std::uint32_t kSimTextureDim      = 2048;
		constexpr std::uint32_t kCoverageTextureDim = 2048;
		constexpr std::uint32_t kBiomeTextureDim    = 2048;
		constexpr std::uint32_t kBlendDitherDivisor = 8;
		constexpr std::uint32_t kUpdateInterval     = 300;
		constexpr std::uint32_t kCellsPerUpdate     = 512;

		constexpr float kCloudVolumePeriod = 20000.0f;
	} // namespace constants::Weather

	// Static terrain/hydrology input for climate_ca.comp (written once by climate_initial.comp):
	//   .r  signed elevation  (rawElevation / max_height; 0.0 = sea level, < 0.0 = seafloor)
	//   .g  signed waterLevel (waterLevel / max_height)
	//   .ba octahedral-encoded unit terrain normal (directionToOctahedralUV)
	struct TerrainClimateStaticTexture: WeatherBiomeImage2D<TerrainClimateStaticTexture> {
		static constexpr std::uint32_t kDim = constants::Weather::kSimTextureDim;
	};

	// Output: (.r biomeIndex/15 [point-sample only], .g livingVeg, .b snowCover, .a normTemp)
	struct ClimateBiomeTexture: WeatherBiomeImage2D<ClimateBiomeTexture> {
		static constexpr std::uint32_t kDim = constants::Weather::kBiomeTextureDim;
	};

	// Output: (.r cloudCoverage, .g precipRate, .b airMoisture, .a aerosol)
	struct WeatherTexture: WeatherBiomeImage2D<WeatherTexture> {
		static constexpr std::uint32_t kDim = constants::Weather::kCoverageTextureDim;
	};

	// Output: (.r fireIntensity, .g burnScar, .b activeFrontIntensity, .a lightningPropensity)
	struct WeatherEffectTexture: WeatherBiomeImage2D<WeatherEffectTexture> {
		static constexpr std::uint32_t kDim = constants::Weather::kCoverageTextureDim;
	};

	// Dynamic ping-pong 1: (.r airMoisture, .g groundwater, .b vegetation, .a aerosol)
	struct TerrainWeatherMapATexture: WeatherBiomeImage2D<TerrainWeatherMapATexture> {
		static constexpr std::uint32_t kDim = constants::Weather::kCoverageTextureDim;
	};

	struct TerrainWeatherMapBTexture: WeatherBiomeImage2D<TerrainWeatherMapBTexture> {
		static constexpr std::uint32_t kDim = constants::Weather::kCoverageTextureDim;
	};

	// Dynamic ping-pong 2: (.rg octahedral windDir, .b windSpeed, .a substrate)
	struct TerrainBiomeMapATexture: WeatherBiomeImage2D<TerrainBiomeMapATexture> {
		static constexpr std::uint32_t kDim = constants::Weather::kBiomeTextureDim;
	};

	struct TerrainBiomeMapBTexture: WeatherBiomeImage2D<TerrainBiomeMapBTexture> {
		static constexpr std::uint32_t kDim = constants::Weather::kBiomeTextureDim;
	};

} // namespace brassica
