#ifndef HELPERS_CLIMATE_SAMPLE_GLSL
#define HELPERS_CLIMATE_SAMPLE_GLSL

#include "bindless.glsl"

// Must match constants::Weather::kBiomeTextureDim (power-of-two keeps texel-center snapping exact in float32).
#define CLIMATE_BIOME_TEX_DIM 2048.0

struct ClimateState {
	bool  hasClimate;
	float cloudCoverage;
	float precipRate;
	float airMoisture;
	float aerosol;
	float biomeIndex;
	float livingVeg;
	float snowCover;
	float tempC;
	float fireIntensity;
	float burnScar;
	float stormFront;
	float lightningPropensity;
};

ClimateState sampleClimateState(
	uint weatherIdx,
	uint biomeIdx,
	uint effectsIdx,
	vec2 worldXZ
) {
	float worldExtent = 2.0 * FAKE_PLANET_RADIUS * 3.14159265359;
	vec2  uv          = fract((worldXZ / worldExtent) + 0.5);

	bool hasW = (weatherIdx > 0u && weatherIdx != 0xFFFFFFFFu);
	bool hasB = (biomeIdx   > 0u && biomeIdx   != 0xFFFFFFFFu);
	bool hasE = (effectsIdx > 0u && effectsIdx != 0xFFFFFFFFu);

	vec4 w = hasW ? SAMPLE_LINEAR(weatherIdx, uv) : vec4(0.0, 0.0, 0.5, 0.0);
	vec4 b = hasB ? SAMPLE_LINEAR(biomeIdx,   uv) : vec4(2.0 / WHITTAKER_MAX_BIOME_INDEX, 0.75, 0.0, 0.5);
	vec4 e = hasE ? SAMPLE_LINEAR(effectsIdx, uv) : vec4(0.0);

	// Point-sample discrete biomeIndex (.r) to avoid interpolating intermediate biomes (e.g. Ice 0 <-> Ocean 15 -> Desert 7).
	// Prefer a dedicated nearest sampler / texelFetch if bindless.glsl exposes one.
	vec2  biomeNearestUV = (floor(uv * CLIMATE_BIOME_TEX_DIM) + 0.5) / CLIMATE_BIOME_TEX_DIM;
	float biomeIndexRaw  = hasB ? SAMPLE_LINEAR(biomeIdx, biomeNearestUV).r : (2.0 / WHITTAKER_MAX_BIOME_INDEX);

	ClimateState s;
	s.hasClimate          = (hasW || hasB);
	s.cloudCoverage       = w.r;
	s.precipRate          = w.g;
	s.airMoisture         = w.b; // Now matches WeatherTexture.b written by climate_ca.comp
	s.aerosol             = w.a;
	s.biomeIndex          = round(biomeIndexRaw * WHITTAKER_MAX_BIOME_INDEX);
	s.livingVeg           = b.g;
	s.snowCover           = b.b;
	s.tempC               = mix(-20.0, 35.0, b.a);
	s.fireIntensity       = e.r;
	s.burnScar            = e.g;
	s.stormFront          = e.b;
	s.lightningPropensity = e.a;
	return s;
}

#endif // HELPERS_CLIMATE_SAMPLE_GLSL
