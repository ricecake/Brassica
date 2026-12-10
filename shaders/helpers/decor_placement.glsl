#ifndef BRASSICA_DECOR_PLACEMENT_GLSL
#define BRASSICA_DECOR_PLACEMENT_GLSL

#include "bindless.glsl"
#include "terrain.glsl"

const uint kDecorAnchorNone = 0u;
const uint kDecorAnchorTree = 1u;
const uint kDecorAnchorBush = 2u;
const uint kDecorAnchorRock = 3u;

uint ComputeDecorTileSeed(ivec2 tileCoord) {
	return hashUint(uint(tileCoord.x) * 73856093u ^ uint(tileCoord.y) * 19349663u ^ 0x9e3779b9u);
}

float DecorHash2D(ivec2 p) {
	uint h = hashUint(uint(p.x) * 1973u ^ uint(p.y) * 9277u ^ 0x68bc21ebu);
	return pcg_hash(h);
}

float DecorValueNoise2D(vec2 p) {
	ivec2 i = ivec2(floor(p));
	vec2  f = fract(p);
	vec2  u = f * f * (3.0 - 2.0 * f);

	float a = DecorHash2D(i + ivec2(0, 0));
	float b = DecorHash2D(i + ivec2(1, 0));
	float c = DecorHash2D(i + ivec2(0, 1));
	float d = DecorHash2D(i + ivec2(1, 1));
	return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float FbmGrove2D(vec2 worldXZ) {
	vec2  p   = worldXZ * 0.015;
	float sum = 0.0;
	float amp = 0.55;
	for (int i = 0; i < 3; ++i) {
		sum += amp * DecorValueNoise2D(p);
		p    = p * 2.07 + vec2(17.3, -29.1);
		amp *= 0.45;
	}
	return sum;
}

void SampleDecorTerrainSurface(
	uint      clipmapIndex,
	uint      terrainTextureDim,
	uint      terrainNumLods,
	vec2      worldXZ,
	out float height,
	out float slope,
	out vec3  normal
) {
	uint  numLevels = max(terrainNumLods, 1u);
	uint  mip       = min(terrainClipmapLevelFor(worldXZ, terrainTextureDim, numLevels), numLevels - 1u);

	vec4 clipVal = sampleTerrainClipmap(clipmapIndex, worldXZ, mip, terrainTextureDim);
	height = clipVal.r - terrainDropOff(worldXZ);
	normal    = octahedralUVToDirection(clipVal.ba);
	slope     = length(normal.xz);
}

struct DecorClumpEval {
	uint  anchorType;
	uint  treeType;      // 0: Pine, 2: Palm, 3: Cactus, else Deciduous
	uint  decidVariant;  // 0: Small, 1: Medium, 2: Large
	uint  biomeIdx;
	vec2  anchorXZ;
	float anchorHeight;
	float anchorSlope;
	vec3  anchorNormal;
	float anchorScale;
	float groveFactor;
	float temp;
	float moisture;
};

DecorClumpEval EvaluateDecorClump(
	vec2  tileOriginXZ,
	float tileSize,
	uint  tileSeed,
	uint  clumpIndex,
	uint  clipmapIndex,
	uint  weatherBiomeIndex,
	uint  terrainTextureDim,
	uint  terrainNumLods,
	float treeRatio,
	float bushRatio,
	float rockRatio,
	float density
) {
	DecorClumpEval outEval;
	outEval.anchorType   = kDecorAnchorNone;
	outEval.treeType     = 1u;
	outEval.decidVariant = 1u;
	outEval.biomeIdx     = 0u;
	outEval.anchorScale  = 1.0;

	uint  cx       = clumpIndex % 4u;
	uint  cz       = clumpIndex / 4u;
	float cellStep = tileSize * 0.25;

	uint clumpSeed = hashUint(tileSeed + clumpIndex * 17u + 1000u);
	vec2 jitter    = vec2(
		0.15 + 0.70 * pcg_hash(clumpSeed ^ 0x3c6ef372u),
		0.15 + 0.70 * pcg_hash(clumpSeed ^ 0xbb67ae85u)
	);
	outEval.anchorXZ = tileOriginXZ + (vec2(float(cx), float(cz)) + jitter) * cellStep;

	SampleDecorTerrainSurface(
		clipmapIndex,
		terrainTextureDim,
		terrainNumLods,
		outEval.anchorXZ,
		outEval.anchorHeight,
		outEval.anchorSlope,
		outEval.anchorNormal
	);

	float temp     = 0.5;
	float moisture = 0.5;
	float severity = 0.0;
	if (weatherBiomeIndex > 0u && weatherBiomeIndex != 0xFFFFFFFFu) {
		vec4 weatherSample = sampleTerrainWeatherBiome(
			weatherBiomeIndex, vec3(outEval.anchorXZ.x, outEval.anchorHeight, outEval.anchorXZ.y)
		);
		temp     = weatherSample.g;
		moisture = weatherSample.b;
		severity = weatherSample.a;
	}
	outEval.temp     = temp;
	outEval.moisture = moisture;

	float          precipType = (temp < 0.25) ? 1.0 : ((temp < 0.35) ? 0.5 : 0.0);
	WhittakerBiome wb         = evaluateWhittakerBiome(temp, moisture, severity, precipType);
	outEval.biomeIdx          = uint(clamp(wb.biomeIndex, 0.0, 9.0));

	float groveNoise    = FbmGrove2D(outEval.anchorXZ);
	outEval.groveFactor = smoothstep(0.32, 0.68, groveNoise);

	float effectiveDensity = density * mix(0.15, 1.35, outEval.groveFactor);
	if (outEval.biomeIdx == 7u || moisture < 0.25) {
		effectiveDensity *= clamp(0.35 + moisture * 0.8, 0.2, 0.7);
	} else if (outEval.biomeIdx == 0u) {
		effectiveDensity *= 0.1;
	} else {
		effectiveDensity *= clamp(0.5 + moisture * 0.6, 0.4, 1.0);
	}

	if (outEval.anchorSlope > 1.1) {
		effectiveDensity *= 0.25;
	}

	if (pcg_hash(clumpSeed) <= effectiveDensity) {
		float wTree = treeRatio * (1.0 - smoothstep(0.45, 0.95, outEval.anchorSlope));
		float wBush = bushRatio * (1.0 - smoothstep(0.65, 1.10, outEval.anchorSlope));
		float wRock = rockRatio * (1.0 + smoothstep(0.35, 0.90, outEval.anchorSlope) * 2.5);
		float wSum  = wTree + wBush + wRock;

		if (wSum > 1e-4) {
			float r = pcg_hash(clumpSeed ^ 0x9e3779b9u) * wSum;
			if (r < wTree) {
				outEval.anchorType  = kDecorAnchorTree;
				outEval.anchorScale = mix(0.85, 1.25, outEval.groveFactor) * (0.85 + 0.30 * pcg_hash(clumpSeed ^ 0x8da6b343u));
				uint itemSeed       = hashUint(clumpSeed ^ 0x165667b1u);
				outEval.treeType    = getWhittakerTreeType(outEval.biomeIdx, temp, moisture);
				float vRoll         = pcg_hash(itemSeed ^ 0x85ebca6bu);
				outEval.decidVariant = (vRoll < 0.25) ? 0u : ((vRoll < 0.70) ? 1u : 2u);
			} else if (r < wTree + wBush) {
				outEval.anchorType  = kDecorAnchorBush;
				outEval.anchorScale = 0.85 + 0.40 * pcg_hash(clumpSeed ^ 0x8da6b343u);
			} else {
				outEval.anchorType  = kDecorAnchorRock;
				outEval.anchorScale = 0.95 + 0.55 * pcg_hash(clumpSeed ^ 0x8da6b343u);
			}
		}
	}

	return outEval;
}

#endif // BRASSICA_DECOR_PLACEMENT_GLSL
