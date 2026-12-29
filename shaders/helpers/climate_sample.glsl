#ifndef HELPERS_CLIMATE_SAMPLE_GLSL
#define HELPERS_CLIMATE_SAMPLE_GLSL

#include "bindless.glsl"
#include "helpers/whittaker.glsl"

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

// Breaks up the 2048^2 (~1.84 km/texel) CA grid boundaries with organic multi-octave warping.
// Use for surface biomes, snowlines, vegetation, ice edges, and debris; keep raw sampleClimateState
// unwarped for cloud-shadow alignment.
vec2 warpClimateWorldXZ(vec2 worldXZ) {
	vec2 macro = vec2(
		dot_noise_fbm(vec3(worldXZ * 0.00022, 1.7), 2, 0.0),
		dot_noise_fbm(vec3(worldXZ * 0.00022 + vec2(7.3, 4.1), 3.1), 2, 0.0)
	) * 900.0;
	vec2 meso = vec2(
		dot_noise_fbm(vec3(worldXZ * 0.0011 + vec2(2.9, 8.7), 5.3), 2, 0.0),
		dot_noise_fbm(vec3(worldXZ * 0.0011 + vec2(11.4, 1.8), 6.9), 2, 0.0)
	) * 240.0;
	return worldXZ + macro + meso;
}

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

	// Point-sample discrete biomeIndex (.r) so boundaries never fabricate unrelated middle biomes.
	vec2  biomeNearestUV = (floor(uv * CLIMATE_BIOME_TEX_DIM) + 0.5) / CLIMATE_BIOME_TEX_DIM;
	float biomeIndexRaw  = hasB ? SAMPLE_LINEAR(biomeIdx, biomeNearestUV).r : (2.0 / WHITTAKER_MAX_BIOME_INDEX);

	ClimateState s;
	s.hasClimate          = (hasW || hasB);
	s.cloudCoverage       = w.r;
	s.precipRate          = w.g;
	s.airMoisture         = w.b;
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

// Domain-warped climate sampling for ground, water-ice, grass, and debris consumers.
ClimateState sampleClimateStateOrganic(
	uint weatherIdx,
	uint biomeIdx,
	uint effectsIdx,
	vec2 worldXZ
) {
	return sampleClimateState(weatherIdx, biomeIdx, effectsIdx, warpClimateWorldXZ(worldXZ));
}

// Shared freezing state for water.mesh (wave damping) and water.frag (ice floes/shading).
// Freshwater freezes around 0 C; seawater freezes around -1.8 C; shallows lock up first.
void evaluateWaterIceState(
	vec2         worldXZ,
	float        waterDepth,
	bool         isOcean,
	ClimateState climate,
	out float    iceFactor,
	out float    iceSnowCover
) {
	if (!climate.hasClimate) {
		iceFactor    = 0.0;
		iceSnowCover = 0.0;
		return;
	}

	float shoreBias = (1.0 - smoothstep(0.0, 6.0, max(waterDepth, 0.0))) * (isOcean ? 1.0 : 1.5);
	float freezeOn  = (isOcean ? -1.2 : 0.8)  + shoreBias;
	float freezeOff = (isOcean ? -8.0 : -5.2) + shoreBias * 0.6;

	float tempFreeze = smoothstep(freezeOn, freezeOff, climate.tempC);

	// Organic edge breakup so bays/shallows form slush shelves instead of straight contour lines
	float edgeNoise = clamp(dot_noise_fbm(vec3(worldXZ * 0.012, 2.3), 2, 0.0) * 0.5 + 0.5, 0.0, 1.0);
	float warped    = tempFreeze + (edgeNoise - 0.5) * 0.30 * (1.0 - abs(2.0 * tempFreeze - 1.0));
	iceFactor       = clamp(warped, 0.0, 1.0);

	// Snow settles once ice is thick enough to support it
	iceSnowCover = clamp(climate.snowCover * smoothstep(0.45, 0.88, iceFactor), 0.0, 1.0);
}

#endif // HELPERS_CLIMATE_SAMPLE_GLSL
