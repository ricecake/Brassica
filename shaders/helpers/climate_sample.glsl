#ifndef HELPERS_CLIMATE_SAMPLE_GLSL
#define HELPERS_CLIMATE_SAMPLE_GLSL

#include "bindless.glsl"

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
	vec2 worldSpanXZ = vec2(2.0 * FAKE_PLANET_RADIUS * 3.14159265359, FAKE_PLANET_RADIUS * 3.14159265359);
	vec2 uv          = (worldXZ / worldSpanXZ) + 0.5;
	uv.x             = fract(uv.x);
	uv.y             = clamp(uv.y, 0.0, 1.0);

	bool hasW = (weatherIdx > 0u && weatherIdx != 0xFFFFFFFFu);
	bool hasB = (biomeIdx   > 0u && biomeIdx   != 0xFFFFFFFFu);
	bool hasE = (effectsIdx > 0u && effectsIdx != 0xFFFFFFFFu);

	vec4  w     = hasW ? SAMPLE_LINEAR_EQUIR(weatherIdx, uv) : vec4(0.0, 0.0, 0.5, 0.0);
	vec4  bCont = hasB ? SAMPLE_LINEAR_EQUIR(biomeIdx,   uv) : vec4(2.0 / WHITTAKER_MAX_BIOME_INDEX, 0.75, 0.0, 0.5);
	float bId   = hasB ? SAMPLE_NEAREST_EQUIR(biomeIdx,  uv).r : (2.0 / WHITTAKER_MAX_BIOME_INDEX);
	vec4  e     = hasE ? SAMPLE_LINEAR_EQUIR(effectsIdx, uv) : vec4(0.0);

	ClimateState s;
	s.hasClimate          = (hasW || hasB);
	s.cloudCoverage       = w.r;
	s.precipRate          = w.g;
	s.airMoisture         = w.b;
	s.aerosol             = w.a;
	s.biomeIndex          = round(bId * WHITTAKER_MAX_BIOME_INDEX);
	s.livingVeg           = bCont.g;
	s.snowCover           = bCont.b;
	s.tempC               = mix(-20.0, 35.0, bCont.a);
	s.fireIntensity       = e.r;
	s.burnScar            = e.g;
	s.stormFront          = e.b;
	s.lightningPropensity = e.a;
	return s;
}

#endif // HELPERS_CLIMATE_SAMPLE_GLSL