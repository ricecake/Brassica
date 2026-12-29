#ifndef WHITTAKER_GLSL
#define WHITTAKER_GLSL

#define WHITTAKER_BIOME_COUNT     16u
#define WHITTAKER_MAX_BIOME_INDEX 15.0

// Terrestrial (0..9)
#define BIOME_ICE                   0u
#define BIOME_TUNDRA                1u
#define BIOME_TAIGA                 2u
#define BIOME_GRASSLAND             3u
#define BIOME_TEMPERATE_WOODLAND    4u
#define BIOME_TEMPERATE_DECIDUOUS   5u
#define BIOME_TEMPERATE_RAINFOREST  6u
#define BIOME_DESERT                7u
#define BIOME_SAVANNA               8u
#define BIOME_TROPICAL_RAINFOREST   9u

// Shoreline & Aquatic (10..15)
#define BIOME_COASTAL_SHORE         10u
#define BIOME_WETLAND_MARSH         11u
#define BIOME_FRESHWATER_SHALLOWS   12u
#define BIOME_SEAGRASS_ESTUARY      13u
#define BIOME_KELP_FOREST           14u
#define BIOME_DEEP_OCEAN            15u

struct WhittakerBiome {
	vec3  color;
	float roughness;
	float biomeIndex; // 0..15 index
	float snowCover;
	vec3  palA;
	vec3  palB;
	vec3  palC;
	vec3  palD;
};

struct WhittakerBiomeBlend {
	uint  indices[4]; // Up to 4 active terrestrial biomes
	float weights[4]; // Exact partition of unity (sum == 1.0)
	vec3  palA;
	vec3  palB;
	vec3  palC;
	vec3  palD;
	float roughness;
	float snowCover;
	uint  dominantIdx;
};

struct WhittakerWaterContext {
	float waterDepth;      // Normalized (waterSurface - elevation); > 0 submerged
	bool  isOcean;         // Marine (elevation <= sea level)
	bool  isInlandWater;   // Inland lake/river (waterLevel > elevation && !isOcean)
	bool  nearOcean;       // Land adjacent to ocean or just above sea level
	bool  nearInlandWater; // Flat riparian land bordering inland water table
	bool  hasLandNeighbor; // Ocean cell adjacent to land (coastal shelf fallback)
	float slope;           // [0, 1] terrain steepness
	float substrate;       // [0, 1] nutrients / sediment
};

bool isWhittakerSubmergedBiome(uint biomeIdx) {
	return biomeIdx >= BIOME_FRESHWATER_SHALLOWS;
}

bool isWhittakerMarineBiome(uint biomeIdx) {
	return biomeIdx >= BIOME_SEAGRASS_ESTUARY;
}

bool isWhittakerWaterEdgeBiome(uint biomeIdx) {
	return biomeIdx == BIOME_COASTAL_SHORE || biomeIdx == BIOME_WETLAND_MARSH;
}

bool isWhittakerFreshwaterBiome(uint biomeIdx) {
	return biomeIdx == BIOME_WETLAND_MARSH || biomeIdx == BIOME_FRESHWATER_SHALLOWS;
}

vec3 evalCosinePalette(vec3 a, vec3 b, vec3 c, vec3 d, float t) {
	return clamp(a + b * cos(6.28318530718 * (c * t + d)), 0.0, 1.0);
}

void getWhittakerBiomePalette(uint biomeIdx, out vec3 a, out vec3 b, out vec3 c, out vec3 d) {
	uint idx = min(biomeIdx, WHITTAKER_BIOME_COUNT - 1u);
	if (idx == 0u) { // Ice / Glacier / Snow
		a = vec3(0.675, 0.725, 0.675); b = vec3(0.125, 0.125, 0.125);
		c = vec3(0.50);                d = vec3(0.50, 0.48, 0.44);
	} else if (idx == 1u) { // Tundra
		a = vec3(0.325, 0.350, 0.210); b = vec3(0.125, 0.130, 0.090);
		c = vec3(0.50);                d = vec3(0.48, 0.54, 0.46);
	} else if (idx == 2u) { // Taiga / Boreal Forest
		a = vec3(0.125, 0.300, 0.130); b = vec3(0.055, 0.100, 0.050);
		c = vec3(0.50);                d = vec3(0.52, 0.55, 0.48);
	} else if (idx == 3u) { // Cold Desert / Temperate Grassland
		a = vec3(0.460, 0.420, 0.220); b = vec3(0.160, 0.160, 0.100);
		c = vec3(0.50);                d = vec3(0.48, 0.52, 0.44);
	} else if (idx == 4u) { // Temperate Woodland / Shrubland
		a = vec3(0.220, 0.400, 0.140); b = vec3(0.100, 0.120, 0.060);
		c = vec3(0.50);                d = vec3(0.50, 0.55, 0.45);
	} else if (idx == 5u) { // Temperate Deciduous Forest
		a = vec3(0.150, 0.425, 0.120); b = vec3(0.070, 0.125, 0.060);
		c = vec3(0.50);                d = vec3(0.52, 0.56, 0.46);
	} else if (idx == 6u) { // Temperate Rainforest
		a = vec3(0.070, 0.370, 0.110); b = vec3(0.030, 0.110, 0.030);
		c = vec3(0.50);                d = vec3(0.53, 0.55, 0.47);
	} else if (idx == 7u) { // Subtropical Desert
		a = vec3(0.560, 0.460, 0.255); b = vec3(0.160, 0.140, 0.095);
		c = vec3(0.50);                d = vec3(0.46, 0.50, 0.42);
	} else if (idx == 8u) { // Savanna / Tropical Seasonal Forest
		a = vec3(0.430, 0.420, 0.160); b = vec3(0.150, 0.140, 0.060);
		c = vec3(0.50);                d = vec3(0.48, 0.53, 0.45);
	} else if (idx == 9u) { // Tropical Rainforest
		a = vec3(0.055, 0.350, 0.090); b = vec3(0.025, 0.110, 0.030);
		c = vec3(0.50);                d = vec3(0.52, 0.56, 0.46);
	} else if (idx == 10u) { // Coastal Beach / Rocky Shore
		a = vec3(0.620, 0.570, 0.440); b = vec3(0.140, 0.130, 0.100);
		c = vec3(0.50);                d = vec3(0.47, 0.49, 0.43);
	} else if (idx == 11u) { // Wetland / Marsh / Swamp
		a = vec3(0.180, 0.330, 0.120); b = vec3(0.080, 0.110, 0.040);
		c = vec3(0.50);                d = vec3(0.51, 0.54, 0.46);
	} else if (idx == 12u) { // Freshwater Shallows / Pond
		a = vec3(0.100, 0.290, 0.160); b = vec3(0.040, 0.110, 0.060);
		c = vec3(0.50);                d = vec3(0.52, 0.55, 0.49);
	} else if (idx == 13u) { // Estuary / Seagrass Meadow
		a = vec3(0.075, 0.250, 0.155); b = vec3(0.025, 0.090, 0.045);
		c = vec3(0.50);                d = vec3(0.52, 0.54, 0.50);
	} else if (idx == 14u) { // Kelp Forest
		a = vec3(0.110, 0.220, 0.110); b = vec3(0.070, 0.080, 0.010);
		c = vec3(0.50);                d = vec3(0.50, 0.52, 0.48);
	} else { // 15u: Deep / Polar Ocean
		a = vec3(0.040, 0.095, 0.160); b = vec3(0.020, 0.045, 0.060);
		c = vec3(0.50);                d = vec3(0.52, 0.52, 0.55);
	}
}

void getWhittakerBiomePalette(uint biomeIdx, out vec3 colorTop, out vec3 colorBottom) {
	vec3 a, b, c, d;
	getWhittakerBiomePalette(biomeIdx, a, b, c, d);
	colorTop    = a + b;
	colorBottom = a - b;
}

uint getWhittakerTreeType(uint biomeIdx, float temp, float moisture) {
	if (biomeIdx == BIOME_COASTAL_SHORE) {
		return (temp > 0.68) ? 2u : ((temp < 0.36) ? 0u : 3u);
	} else if (biomeIdx == BIOME_WETLAND_MARSH) {
		return (temp > 0.72) ? 2u : ((temp < 0.38) ? 0u : 1u);
	} else if (isWhittakerSubmergedBiome(biomeIdx)) {
		return 0u;
	} else if (biomeIdx == BIOME_DESERT || moisture < 0.25) {
		return 3u;
	} else if (biomeIdx == BIOME_SAVANNA || biomeIdx == BIOME_TROPICAL_RAINFOREST || (temp > 0.70 && moisture > 0.60)) {
		return 2u;
	} else if (biomeIdx == BIOME_ICE || biomeIdx == BIOME_TUNDRA || biomeIdx == BIOME_TAIGA || temp < 0.38) {
		return 0u;
	}
	return 1u;
}

float getWhittakerBaseRoughness(uint idx, float moisture) {
	if (idx == 0u)  return 0.30;
	if (idx == 1u)  return 0.85;
	if (idx == 2u)  return (moisture < 0.6) ? 0.75 : 0.70;
	if (idx == 3u)  return 0.80;
	if (idx == 4u)  return 0.75;
	if (idx == 5u)  return 0.70;
	if (idx == 6u)  return 0.65;
	if (idx == 7u)  return 0.90;
	if (idx == 8u)  return 0.80;
	if (idx == 9u)  return 0.60;
	if (idx == 10u) return 0.78;
	if (idx == 11u) return 0.42;
	if (idx == 12u) return 0.25;
	if (idx == 13u) return 0.22;
	if (idx == 14u) return 0.20;
	return 0.16;
}

// Merge a weighted biome index into up to 4 unique slots (used by separable blend below).
void accumulateWhittakerSlot(inout uint indices[4], inout float weights[4], uint idx, float w) {
	if (w <= 1e-5) {
		return;
	}
	for (int i = 0; i < 4; ++i) {
		if (weights[i] > 0.0 && indices[i] == idx) {
			weights[i] += w;
			return;
		}
	}
	for (int i = 0; i < 4; ++i) {
		if (weights[i] <= 0.0) {
			indices[i] = idx;
			weights[i] = w;
			return;
		}
	}
}

// Standardized C1-smooth partition of unity over the terrestrial Whittaker domain.
// Clamping half-widths to <= 0.095 (temp) and <= 0.12 (moisture) guarantees at most
// 2 temp bands x 2 moisture bands = 4 active biomes everywhere with exact sum == 1.0.
WhittakerBiomeBlend evaluateWhittakerBiomeBlend(
	float temp,
	float moisture,
	float severity,
	float precipType,
	float tempHalfWidth,
	float moistHalfWidth
) {
	float t  = clamp(temp, 0.0, 1.0);
	float m  = clamp(moisture, 0.0, 1.0);
	float wt = clamp(tempHalfWidth, 0.001, 0.095);
	float wm = clamp(moistHalfWidth, 0.001, 0.120);

	WhittakerBiomeBlend b;
	for (int i = 0; i < 4; ++i) {
		b.indices[i] = 0u;
		b.weights[i] = 0.0;
	}

	float sT2 = smoothstep(0.2 - wt, 0.2 + wt, t);
	float sT4 = smoothstep(0.4 - wt, 0.4 + wt, t);
	float sT7 = smoothstep(0.7 - wt, 0.7 + wt, t);

	float wT0 = 1.0 - sT2;
	float wT1 = sT2 * (1.0 - sT4);
	float wT2 = sT4 * (1.0 - sT7);
	float wT3 = sT7;

	if (wT0 > 1e-5) {
		float m30 = smoothstep(0.30 - wm, 0.30 + wm, m);
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_TUNDRA, wT0 * (1.0 - m30));
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_ICE,    wT0 * m30);
	}
	if (wT1 > 1e-5) {
		float m30 = smoothstep(0.30 - wm, 0.30 + wm, m);
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_GRASSLAND, wT1 * (1.0 - m30));
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_TAIGA,     wT1 * m30);
	}
	if (wT2 > 1e-5) {
		float m25 = smoothstep(0.25 - wm, 0.25 + wm, m);
		float m50 = smoothstep(0.50 - wm, 0.50 + wm, m);
		float m75 = smoothstep(0.75 - wm, 0.75 + wm, m);
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_GRASSLAND,            wT2 * (1.0 - m25));
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_TEMPERATE_WOODLAND,   wT2 * m25 * (1.0 - m50));
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_TEMPERATE_DECIDUOUS,  wT2 * m50 * (1.0 - m75));
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_TEMPERATE_RAINFOREST, wT2 * m75);
	}
	if (wT3 > 1e-5) {
		float m20 = smoothstep(0.20 - wm, 0.20 + wm, m);
		float m55 = smoothstep(0.55 - wm, 0.55 + wm, m);
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_DESERT,              wT3 * (1.0 - m20));
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_SAVANNA,             wT3 * m20 * (1.0 - m55));
		accumulateWhittakerSlot(b.indices, b.weights, BIOME_TROPICAL_RAINFOREST, wT3 * m55);
	}

	b.palA        = vec3(0.0);
	b.palB        = vec3(0.0);
	b.palC        = vec3(0.0);
	b.palD        = vec3(0.0);
	b.roughness   = 0.0;
	b.snowCover   = clamp((0.35 - t) * 3.0 + (precipType > 0.5 ? 0.3 : 0.0), 0.0, 1.0);
	b.dominantIdx = BIOME_GRASSLAND;

	float wSum = 0.0;
	float bestW = -1.0;
	for (int i = 0; i < 4; ++i) {
		float w = b.weights[i];
		if (w <= 1e-5) continue;
		vec3 pa, pb, pc, pd;
		getWhittakerBiomePalette(b.indices[i], pa, pb, pc, pd);
		b.palA      += pa * w;
		b.palB      += pb * w;
		b.palC      += pc * w;
		b.palD      += pd * w;
		b.roughness += getWhittakerBaseRoughness(b.indices[i], m) * w;
		wSum        += w;
		if (w > bestW) {
			bestW = w;
			b.dominantIdx = b.indices[i];
		}
	}

	if (wSum > 1e-5) {
		float inv = 1.0 / wSum;
		b.palA      *= inv;
		b.palB      *= inv;
		b.palC      *= inv;
		b.palD      *= inv;
		b.roughness *= inv;
		for (int i = 0; i < 4; ++i) {
			b.weights[i] *= inv;
		}
	}

	// Mild storm darkening matching finalizeWhittakerBiome
	b.palA = mix(b.palA, b.palA * 0.75 + vec3(0.02, 0.05, 0.08), clamp(severity, 0.0, 1.0) * 0.4);
	return b;
}

WhittakerBiomeBlend evaluateWhittakerBiomeBlend(float temp, float moisture, float severity, float precipType) {
	return evaluateWhittakerBiomeBlend(temp, moisture, severity, precipType, 0.065, 0.075);
}

bool inExpandedBiomeDomain(uint prevIdx, float temp, float moisture, float margin) {
	if (prevIdx == 0u)      return (temp < 0.2 + margin) && (moisture >= 0.3 - margin);
	else if (prevIdx == 1u) return (temp < 0.2 + margin) && (moisture < 0.3 + margin);
	else if (prevIdx == 2u) return (temp >= 0.2 - margin) && (temp < 0.4 + margin) && (moisture >= 0.3 - margin);
	else if (prevIdx == 3u) {
		bool condA = (temp >= 0.2 - margin) && (temp < 0.4 + margin) && (moisture < 0.3 + margin);
		bool condB = (temp >= 0.4 - margin) && (temp < 0.7 + margin) && (moisture < 0.25 + margin);
		return condA || condB;
	}
	else if (prevIdx == 4u) return (temp >= 0.4 - margin) && (temp < 0.7 + margin) && (moisture >= 0.25 - margin) && (moisture < 0.5 + margin);
	else if (prevIdx == 5u) return (temp >= 0.4 - margin) && (temp < 0.7 + margin) && (moisture >= 0.5 - margin) && (moisture < 0.75 + margin);
	else if (prevIdx == 6u) return (temp >= 0.4 - margin) && (temp < 0.7 + margin) && (moisture >= 0.75 - margin);
	else if (prevIdx == 7u) return (temp >= 0.7 - margin) && (moisture < 0.2 + margin);
	else if (prevIdx == 8u) return (temp >= 0.7 - margin) && (moisture >= 0.2 - margin) && (moisture < 0.55 + margin);
	else if (prevIdx == 9u) return (temp >= 0.7 - margin) && (moisture >= 0.55 - margin);
	return false;
}

WhittakerBiome finalizeWhittakerBiome(uint idx, float roughness, float snowCover, float severity) {
	WhittakerBiome b;
	b.biomeIndex = float(idx);
	b.roughness  = roughness;
	b.snowCover  = snowCover;
	getWhittakerBiomePalette(idx, b.palA, b.palB, b.palC, b.palD);
	b.color = evalCosinePalette(b.palA, b.palB, b.palC, b.palD, 0.65);
	b.color = mix(b.color, b.color * 0.75 + vec3(0.02, 0.05, 0.08), severity * 0.4);
	if (b.snowCover > 0.01) {
		b.color     = mix(b.color, vec3(0.92, 0.95, 0.98), b.snowCover);
		b.roughness = mix(b.roughness, 0.35, b.snowCover);
	}
	return b;
}

uint classifyTerrestrialBiome(float temp, float moisture) {
	if (temp < 0.2)      return (moisture < 0.3) ? BIOME_TUNDRA : BIOME_ICE;
	else if (temp < 0.4) return (moisture < 0.3) ? BIOME_GRASSLAND : BIOME_TAIGA;
	else if (temp < 0.7) {
		if (moisture < 0.25) return BIOME_GRASSLAND;
		if (moisture < 0.50) return BIOME_TEMPERATE_WOODLAND;
		if (moisture < 0.75) return BIOME_TEMPERATE_DECIDUOUS;
		return BIOME_TEMPERATE_RAINFOREST;
	}
	if (moisture < 0.20) return BIOME_DESERT;
	if (moisture < 0.55) return BIOME_SAVANNA;
	return BIOME_TROPICAL_RAINFOREST;
}

WhittakerBiome evaluateWhittakerBiome(float temp, float moisture, float severity, float precipType) {
	float snow = clamp((0.35 - temp) * 3.0 + (precipType > 0.5 ? 0.3 : 0.0), 0.0, 1.0);
	uint  idx  = classifyTerrestrialBiome(temp, moisture);
	return finalizeWhittakerBiome(idx, getWhittakerBaseRoughness(idx, moisture), snow, severity);
}

WhittakerBiome evaluateWhittakerBiomeWithHysteresis(
	float temp, float moisture, float severity, float precipType, float prevBiomeIndex
) {
	const float HYSTERESIS_MARGIN = 0.035;
	if (prevBiomeIndex >= 0.0 && prevBiomeIndex <= WHITTAKER_MAX_BIOME_INDEX) {
		uint prevIdx = uint(round(prevBiomeIndex));
		if (inExpandedBiomeDomain(prevIdx, temp, moisture, HYSTERESIS_MARGIN)) {
			float snow = clamp((0.35 - temp) * 3.0 + (precipType > 0.5 ? 0.3 : 0.0), 0.0, 1.0);
			return finalizeWhittakerBiome(prevIdx, getWhittakerBaseRoughness(prevIdx, moisture), snow, severity);
		}
	}
	return evaluateWhittakerBiome(temp, moisture, severity, precipType);
}

WhittakerBiome evaluateWhittakerBiomeForWaterWithHysteresis(
	float                 temp,
	float                 moisture,
	float                 severity,
	float                 precipType,
	float                 prevBiomeIndex,
	WhittakerWaterContext wctx
) {
	const float HYSTERESIS_MARGIN = 0.035;
	uint        prevIdx = (prevBiomeIndex >= 0.0 && prevBiomeIndex <= WHITTAKER_MAX_BIOME_INDEX)
		? uint(round(prevBiomeIndex))
		: 255u;

	// Align freeze ramp with water.frag: tempC = mix(-20, 35, temp), so 0 C = 0.364, -1.8 C = 0.331
	bool  isSubmerged = wctx.isOcean || wctx.isInlandWater;
	float snow        = isSubmerged
		? clamp(((wctx.isOcean ? 0.33 : 0.36) - temp) / 0.14, 0.0, 1.0)
		: clamp((0.35 - temp) * 3.0 + (precipType > 0.5 ? 0.3 : 0.0), 0.0, 1.0);

	// 1. Marine regime (ocean)
	if (wctx.isOcean) {
		uint idx = BIOME_DEEP_OCEAN;
		if (temp < 0.24) {
			idx = BIOME_DEEP_OCEAN;
		} else if (wctx.waterDepth < 0.008 || wctx.hasLandNeighbor) {
			idx = BIOME_SEAGRASS_ESTUARY;
		} else if (wctx.waterDepth < 0.017 && wctx.substrate > 0.18 && wctx.slope < 0.45) {
			float tMin = (prevIdx == BIOME_KELP_FOREST) ? 0.21 : 0.24;
			float tMax = (prevIdx == BIOME_KELP_FOREST) ? 0.75 : 0.72;
			idx = (temp >= tMin && temp <= tMax) ? BIOME_KELP_FOREST : BIOME_SEAGRASS_ESTUARY;
		}
		return finalizeWhittakerBiome(idx, getWhittakerBaseRoughness(idx, 1.0), snow, severity);
	}

	// 2. Inland lake / river regime (freezes slightly below 0 C with hysteresis)
	if (wctx.isInlandWater) {
		float iceCutoff = (prevIdx == BIOME_ICE) ? 0.37 : 0.34;
		uint  idx;
		if (temp < iceCutoff) {
			idx = BIOME_ICE;
		} else if (wctx.waterDepth < 0.012) {
			idx = (prevIdx == BIOME_FRESHWATER_SHALLOWS && wctx.waterDepth > 0.009)
				? BIOME_FRESHWATER_SHALLOWS
				: BIOME_WETLAND_MARSH;
		} else {
			idx = BIOME_FRESHWATER_SHALLOWS;
		}
		return finalizeWhittakerBiome(idx, getWhittakerBaseRoughness(idx, 1.0), snow, severity);
	}

	// 3. Shoreline / riparian edges
	if (wctx.nearOcean && temp >= 0.22 && wctx.slope < 0.38) {
		uint idx = (moisture > 0.68 && temp >= 0.26 && wctx.slope < 0.15)
			? BIOME_WETLAND_MARSH
			: BIOME_COASTAL_SHORE;
		return finalizeWhittakerBiome(idx, getWhittakerBaseRoughness(idx, moisture), snow, severity);
	}
	if (wctx.nearInlandWater && temp >= 0.24 && wctx.slope < 0.30) {
		return finalizeWhittakerBiome(
			BIOME_WETLAND_MARSH,
			getWhittakerBaseRoughness(BIOME_WETLAND_MARSH, moisture),
			snow,
			severity
		);
	}

	// 4. Terrestrial regime (0..9)
	if (prevIdx <= 9u && inExpandedBiomeDomain(prevIdx, temp, moisture, HYSTERESIS_MARGIN)) {
		return finalizeWhittakerBiome(prevIdx, getWhittakerBaseRoughness(prevIdx, moisture), snow, severity);
	}
	uint idx = classifyTerrestrialBiome(temp, moisture);
	return finalizeWhittakerBiome(idx, getWhittakerBaseRoughness(idx, moisture), snow, severity);
}

#endif // WHITTAKER_GLSL