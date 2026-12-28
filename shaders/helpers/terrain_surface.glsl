#ifndef HELPERS_TERRAIN_SURFACE_GLSL
#define HELPERS_TERRAIN_SURFACE_GLSL

#include "bindless.glsl"
#include "terrain.glsl"
#include "helpers/octahedral.glsl"
#include "helpers/climate_sample.glsl"

struct TerrainSurface {
	// Heights in both un-curved (physical) and curved (render) space
	float rawHeight;
	float curvedHeight;
	float rawWaterLevel;
	float curvedWaterLevel;
	float waterDepth;       // > 0.0 = submerged by N meters; < 0.0 = height above local water

	// Geometry & static geological fields
	vec3  normal;
	float horizSlope;       // length(normal.xz) = sin(theta)
	float geoBiome;
	float ridgeMap;
	float substrate;        // [-1, 1]: -1 = scoured channel/bedrock, +1 = depositional plain/bar

	// Dynamic climate & hazard state
	ClimateState climate;

	// Unified ecological suitability masks [0..1]
	float dryLandMask;      // 0 underwater/swash, 1 safely above local water table
	float snowSuppression;  // 1 = buried in snow, 0 = snow-free
	float burnSuppression;  // 1 = active fire or fresh char, 0 = unburned
};

uint resolveTerrainClipmapLOD(vec2 worldXZ, uint requestedLOD, uint textureDim, uint numLevels) {
	float baseTexel       = (getBaseTexelSize() > 0.0) ? getBaseTexelSize() : 0.5;
	float clipHalfExtent0 = 0.5 * float(max(textureDim, 1u)) * baseTexel;
	float chebyshevDist   = max(abs(worldXZ.x - getCameraPos().x), abs(worldXZ.y - getCameraPos().z));
	uint  minValidLOD     = uint(ceil(max(0.0, log2(max(chebyshevDist / max(clipHalfExtent0, 1.0), 1e-6)))));
	return clamp(max(requestedLOD, minValidLOD), 0u, max(numLevels, 1u) - 1u);
}

TerrainSurface sampleTerrainSurface(
	uint  clipmapIndex,
	uint  biomeIndex,
	uint  weatherIndex,
	uint  weatherBiomeIndex,
	uint  climateEffectsIndex,
	float globalWaterLevel,
	vec2  worldXZ,
	uint  requestedLOD,
	uint  textureDim,
	uint  numLevels
) {
	TerrainSurface s;
	uint  mip     = resolveTerrainClipmapLOD(worldXZ, requestedLOD, textureDim, numLevels);
	float dropOff = terrainDropOff(worldXZ);

	// 1. Elevation & normal
	vec4 clipSample = ((clipmapIndex > 0u && clipmapIndex != 0xFFFFFFFFu) || uTerrainSSBOIndices.x > 0u)
		? sampleTerrainClipmap(clipmapIndex, worldXZ, mip, textureDim)
		: vec4(0.0);
	s.rawHeight    = clipSample.r;
	s.curvedHeight = s.rawHeight - dropOff;

	vec3 n = octahedralUVToDirection(clipSample.ba);
	s.normal     = (any(isnan(n)) || dot(n, n) < 0.01) ? vec3(0.0, 1.0, 0.0) : normalize(n);
	s.horizSlope = length(s.normal.xz);

	// 2. Static geology & local hydrology (rivers, lakes, canyons, ocean)
	if (biomeIndex > 0u && biomeIndex != 0xFFFFFFFFu) {
		vec4 bio = sampleTerrainBiome(biomeIndex, worldXZ, mip, textureDim);
		s.geoBiome      = bio.r;
		s.rawWaterLevel = max(globalWaterLevel, bio.g);
		s.ridgeMap      = bio.b;
		s.substrate     = bio.a;
	} else {
		s.geoBiome      = 0.5;
		s.rawWaterLevel = globalWaterLevel;
		s.ridgeMap      = 0.0;
		s.substrate     = 0.0;
	}
	s.curvedWaterLevel = s.rawWaterLevel - dropOff;
	s.waterDepth       = s.rawWaterLevel - s.rawHeight;

	// 3. Climate & active hazards
	s.climate = sampleClimateState(weatherIndex, weatherBiomeIndex, climateEffectsIndex, worldXZ);

	// 4. Shared ecological masks
	s.dryLandMask     = smoothstep(0.05, -0.35, s.waterDepth) * smoothstep(-55.0, -45.0, s.rawHeight);
	s.snowSuppression = smoothstep(0.35, 0.85, s.climate.snowCover);
	s.burnSuppression = smoothstep(0.15, 0.65, max(s.climate.burnScar, s.climate.fireIntensity));
	return s;
}

#endif // HELPERS_TERRAIN_SURFACE_GLSL
