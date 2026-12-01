#version 460
#include "bindless.glsl"
#include "common.glsl"
#include "terrain.glsl"
#include "helpers/wind.glsl"
#include "lygia/generative/psrdnoise.glsl"
#include "lygia/color/space.glsl"
#include "lygia/color/hueShift.glsl"

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inAlbedo;
layout(location = 3) in vec4 inMaterial;
layout(location = 4) in vec4 inMaterialWeights; // x=grass, y=rock, z=sand, w=snow
layout(location = 5) in float inWaterLevel;

layout(push_constant) uniform TerrainPushConstants {
	uvec4 gridParams; // x = numLODs, y = meshletsPerRow, z = totalMeshlets, w = textureDim
	uint  clipmapIndex;
	uint  minMaxIndex;
	uint  biomeIndex;
	float waterLevel;
	uint  weatherBiomeIndex;
	uint  biomeTableIndex;
	float grassDensityMultiplier;
	float grassMaxExtent;
} params;

layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outAlbedo;
layout(location = 3) out vec4 outMaterial;

vec4 fetchFoliageBiomeTexel(uint biomeTableIndex, uint biomeIdx, uint texelX) {
	return texelFetch(
		sampler2D(uTextures2D[nonuniformEXT(biomeTableIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
		ivec2(int(texelX), int(biomeIdx)),
		0
	);
}

// Integer hash immune to large planetary worldXZ precision loss
vec4 pebbleHash24(ivec2 p) {
	uvec4 q = uvec4(ivec4(p.x, p.y, p.x * 1597334677, p.y * 3812015801));
	q = (q ^ (q.yxwz >> 16u)) * 2246822519u;
	q = (q ^ (q.zwxy >> 13u)) * 3266489917u;
	q ^= (q >> 16u);
	return vec4(q) * (1.0 / 4294967295.0);
}


struct VegGroundSample {
	float height;       // [0..1] tussock / root-heave / soil clod height
	vec2  gradXZ;       // Analytical dH/d(worldXZ)
	float bareSoilMask; // [0..1] winding trails & eroded dirt pockets
	float mossMask;     // [0..1] damp mossy humps on forest floor / shaded turf
	float cavityAO;     // [0..1] darkening in inter-tussock channels
	float microGrain;   // [0..1] soil clod or needle-duff texture
};

VegGroundSample evalVegetatedGroundField(
	vec2  worldXZ,
	float moisture,
	float forestWeight,
	float coniferWeight,
	float fineOctaveFade
) {
	// 1. Undulating root-heave / trail carrier (~0.55m wavelength)
	vec3 g1;
	float n1 = psrdnoise(vec3(worldXZ.x * 1.8, 11.3, worldXZ.y * 1.8), vec3(0.0), 0.0, g1);
	vec2 grad1 = g1.xz * 1.8;

	// 2. Grass tussocks / forest root mounds (~18cm wavelength)
	vec3 g2;
	float n2 = psrdnoise(vec3(worldXZ.x * 5.5, 27.1, worldXZ.y * 5.5), vec3(0.0), 0.0, g2);
	vec2 grad2 = g2.xz * 5.5;

	// Smooth dome profile for tussock clumps & root humps
	float uTussock  = clamp((n2 + 0.35) / 1.05, 0.0, 1.0);
	float tussockH  = uTussock * uTussock * (3.0 - 2.0 * uTussock);
	float dTuss_dn2 = (6.0 * uTussock * (1.0 - uTussock)) / 1.05;

	// Winding game trails (thin ridge along n1 == 0) + broader trampled/eroded dirt pockets
	float trailRidge  = 1.0 - smoothstep(0.03, 0.16, abs(n1));
	float dirtPocket  = smoothstep(0.56, 0.84, n1 * 0.70 + n2 * 0.30);
	float bareSoil    = clamp(max(trailRidge * 0.85, dirtPocket), 0.0, 1.0);

	// Flatten tussocks where trails/pockets are compacted bare earth
	float clumpRelief = mix(1.0, 0.25, bareSoil);
	float height      = mix(0.5 + 0.5 * n1, tussockH, 0.65 * clumpRelief);
	vec2  gradXZ      = (0.5 * grad1) * (1.0 - 0.65 * clumpRelief)
	                  + (dTuss_dn2 * grad2) * (0.65 * clumpRelief) * 0.055;

	// 3. Close-up crumbly soil clods & conifer needle-duff micro-grain (< 8.5m)
	float microGrain = 0.5;
	if (fineOctaveFade > 0.01) {
		vec3 g3;
		float n3 = psrdnoise(vec3(worldXZ.x * 23.0, 43.7, worldXZ.y * 23.0), vec3(0.0), 0.0, g3);
		vec2 grad3 = g3.xz * 23.0;

		float clodAmp = mix(0.014, 0.024, bareSoil) * fineOctaveFade;
		height       += n3 * 0.12 * fineOctaveFade;
		gradXZ       += grad3 * clodAmp;
		microGrain    = 0.5 + 0.5 * n3;

		// Fine matted needle/fibrous texture on conifer forest floors
		if (coniferWeight > 0.05) {
			ivec2 duffCell = ivec2(floor(worldXZ * 72.0));
			vec4  dh       = pebbleHash24(duffCell + ivec2(131, 47));
			float ang      = dh.x * 3.1415926;
			vec2  f        = fract(worldXZ * 72.0) - 0.5;
			float along    = abs(f.x * cos(ang) + f.y * sin(ang));
			float across   = abs(-f.x * sin(ang) + f.y * cos(ang));
			float needle   = (1.0 - smoothstep(0.06, 0.16, across)) * (1.0 - smoothstep(0.30, 0.48, along));
			microGrain     = mix(microGrain, mix(0.28, 0.92, needle * dh.y), coniferWeight * fineOctaveFade * 0.75);
		}
	}

	// Damp moss favors raised mounds in moist forests and shaded meadows
	float mossNoise = n1 * 0.55 + n2 * 0.45;
	float mossMask  = smoothstep(0.32, 0.72, moisture)
	                * smoothstep(0.10, 0.62, mossNoise + 0.25 * forestWeight)
	                * (1.0 - bareSoil * 0.85);

	VegGroundSample outVeg;
	outVeg.height       = clamp(height, 0.0, 1.0);
	outVeg.gradXZ       = gradXZ;
	outVeg.bareSoilMask = bareSoil;
	outVeg.mossMask     = mossMask;
	outVeg.cavityAO     = mix(0.68, 1.0, smoothstep(0.05, 0.55, tussockH)) * mix(1.0, 0.86, bareSoil);
	outVeg.microGrain   = microGrain;
	return outVeg;
}

struct PebbleSample {
	float height;      // [0..1] normalized relief height
	vec2  gradXZ;      // Analytical dH/d(worldXZ)
	float mask;        // [0..1] stone coverage vs interstitial soil/sand
	float cavityAO;    // [0..1] contact shadow / crevice darkening
	vec3  mineralSeed; // Sharp per-stone mineral ID (type, value, speckle)
};

void blendPebbleSmax(
	inout PebbleSample a,
	PebbleSample       b,
	float              k
) {
	float overlap = min(a.mask, b.mask);
	float diff = b.height - a.height;
	float w = clamp(0.5 + 0.5 * diff / k, 0.0, 1.0);
	w = mix(step(a.height, b.height), w, overlap);

	float smoothCorr = k * w * (1.0 - w) * overlap;
	a.height      = mix(a.height, b.height, w) + smoothCorr;
	a.gradXZ      = mix(a.gradXZ, b.gradXZ, w);
	// Keep the winning stone's mineral identity sharp so adjacent stones contrast
	a.mineralSeed = (w > 0.5) ? b.mineralSeed : a.mineralSeed;
	a.cavityAO    = min(a.cavityAO, b.cavityAO);

	float contact = (1.0 - clamp(abs(diff) / (k * 1.6), 0.0, 1.0)) * overlap;
	a.cavityAO *= mix(1.0, 0.52, contact);
	a.mask = max(a.mask, b.mask);
}

PebbleSample evalPebbleOctave(
	vec2  worldXZ,
	float freq,
	float density,
	float heightScale,
	float angularity,
	uint  seedOffset
) {
	vec2 uv = worldXZ * freq;
	ivec2 baseCell = ivec2(floor(uv));
	vec2 f = fract(uv);

	PebbleSample acc;
	acc.height      = 0.0;
	acc.gradXZ      = vec2(0.0);
	acc.mask        = 0.0;
	acc.cavityAO    = 1.0;
	acc.mineralSeed = vec3(0.5);

	const float eps = 0.14;
	const float normFactor = 1.0 / (sqrt(1.0 + eps * eps) - eps);

	for (int dy = -1; dy <= 1; ++dy) {
		for (int dx = -1; dx <= 1; ++dx) {
			ivec2 cellOffset = ivec2(dx, dy);
			ivec2 id = baseCell + cellOffset;
			vec4 r1 = pebbleHash24(id + ivec2(int(seedOffset) * 37, int(seedOffset) * 91));

			if (r1.z > density) {
				continue;
			}

			vec4 r2 = pebbleHash24(id * 3 + ivec2(17, 53));
			vec2 center = vec2(cellOffset) + mix(vec2(0.18), vec2(0.82), r1.xy);
			vec2 d = f - center;

			float radius = mix(0.24, 0.52, r1.w);
			float aspect = mix(1.0, mix(0.56, 0.92, r2.x), angularity);
			float ang    = r2.y * 6.2831853;
			float ca     = cos(ang);
			float sa     = sin(ang);
			mat2 rot     = mat2(ca, -sa, sa, ca);

			vec2 invAxes = vec2(1.0, 1.0 / aspect) / radius;
			vec2 q = (rot * d) * invAxes;
			float r2Dist = dot(q, q);

			if (r2Dist < 1.0) {
				float stoneH = heightScale * mix(0.55, 1.0, r2.z);
				float s = sqrt(max(0.0, 1.0 - r2Dist) + eps * eps);

				PebbleSample stone;
				stone.height      = stoneH * (s - eps) * normFactor;
				stone.mask        = smoothstep(1.0, 0.86, r2Dist);
				stone.cavityAO    = mix(0.68, 1.0, smoothstep(1.0, 0.65, r2Dist));
				stone.mineralSeed = vec3(r2.w, fract(r1.w * 7.13 + r2.x * 3.71), r1.z / max(density, 1e-4));

				float dh_dr2  = -0.5 * stoneH * normFactor / s;
				vec2 dr2_dd   = 2.0 * (transpose(rot) * (q * invAxes));
				stone.gradXZ  = freq * dh_dr2 * dr2_dd * stone.mask;

				blendPebbleSmax(acc, stone, 0.06 * heightScale);
			}
		}
	}

	return acc;
}

vec3 evalPebbleMineralAlbedo(
	vec3  mineralSeed,
	vec3  groundAlbedo,
	vec3  biomePaletteCol,
	float shoreMask,
	float microGrain
) {
	float archetype = mineralSeed.x;
	float shade     = mineralSeed.y;
	float grain     = clamp(0.5 + 0.5 * microGrain, 0.0, 1.0);

	vec3 stoneCol;
	if (archetype < 0.24) {
		// Pale quartz / calcite / light limestone
		stoneCol = mix(vec3(0.46, 0.44, 0.40), vec3(0.70, 0.67, 0.61), shade);
	} else if (archetype < 0.50) {
		// Dark basalt / slate / mafic cobbles
		stoneCol = mix(vec3(0.09, 0.10, 0.12), vec3(0.22, 0.23, 0.26), shade);
	} else if (archetype < 0.76) {
		// Iron-stained sandstone / ochre / warm siltstone
		stoneCol = mix(vec3(0.36, 0.24, 0.15), vec3(0.56, 0.40, 0.25), shade);
	} else {
		// Mid-tone speckled granite / feldspar, gently tied to local geology
		vec3 granite = mix(vec3(0.27, 0.26, 0.26), vec3(0.43, 0.39, 0.37), shade);
		stoneCol = mix(granite, biomePaletteCol * (0.75 + 0.50 * shade), 0.35);
	}

	// Intra-stone crystalline/sedimentary grain variation
	stoneCol *= mix(0.88, 1.12, grain * mineralSeed.z);

	// Light dust coating from surrounding soil (washed cleaner near shorelines)
	float dustCoat = mix(0.26, 0.06, shoreMask);
	return mix(stoneCol, groundAlbedo, dustCoat);
}

PebbleSample samplePebbleField(
	vec2  worldXZ,
	float density,
	float angularity,
	float fineOctaveFade
) {
	// Layer 1: Coarse cobbles / larger pebbles (~5.5 cells/m)
	PebbleSample field = evalPebbleOctave(worldXZ, 5.5, density * 0.85, 0.62, angularity, 1u);

	// Layer 2: Medium gravel nestled into gaps (~13 cells/m)
	PebbleSample med = evalPebbleOctave(worldXZ, 13.0, min(1.0, density * 1.15), 0.38, angularity, 2u);
	blendPebbleSmax(field, med, 0.045);

	// Layer 3: Fine grit / coarse sand grains (~31 cells/m, close range only)
	if (fineOctaveFade > 0.01) {
		PebbleSample fine = evalPebbleOctave(worldXZ, 31.0, min(1.0, density * 1.25), 0.18 * fineOctaveFade, angularity, 3u);
		blendPebbleSmax(field, fine, 0.025);
	}

	return field;
}

struct SandSample {
	float height;    // [0..1] ripple + grain relief
	vec2  gradXZ;    // Analytical dH/d(worldXZ)
	float troughAO;  // [0..1] subtle darkening in ripple troughs
	float grain;     // [0..1] granular sand variation
	float sparkle;   // [0..1] sparse quartz crystal micro-glints
};

SandSample evalSandOctave(
	vec2  worldXZ,
	vec2  rippleDir,
	float freq,
	float amplitude,
	float skew,
	float warpVal,
	vec2  warpGradXZ
) {
	// Spatial phase warp creates natural Y-junction bifurcations in ripple trains
	float phase = dot(worldXZ, rippleDir) * freq + warpVal;
	vec2  gradPhase = rippleDir * freq + warpGradXZ;

	// Skewed sine wave: shallow windward/seaward slope, steeper leeward slip-face
	float warpedPhase = phase + skew * sin(phase);
	float height      = 0.5 + 0.5 * sin(warpedPhase);

	float dWarped_dPhase = 1.0 + skew * cos(phase);
	float dh_dPhase      = 0.5 * cos(warpedPhase) * dWarped_dPhase;

	SandSample s;
	s.height   = height;
	s.gradXZ   = amplitude * dh_dPhase * gradPhase;
	s.troughAO = mix(0.84, 1.0, smoothstep(0.0, 0.65, height));
	s.grain    = 0.5;
	s.sparkle  = 0.0;
	return s;
}

SandSample sampleSandField(
	vec2  worldXZ,
	vec2  rippleDir,
	float fineOctaveFade,
	float mediumVal,
	float microVal,
	vec2  mediumGrad,
	vec2  microGrad
) {
	// Primary ripple train (~6.2 crests/m, ~16cm wavelength)
	float warp1 = mediumVal * 2.1 + microVal * 0.55;
	vec2  grad1 = mediumGrad * 2.1 + microGrad * 0.55;
	SandSample sand = evalSandOctave(worldXZ, rippleDir, 6.2, 0.042, 0.44, warp1, grad1);

	// Secondary cross-ripples & fine micro-grains inside 8.5m
	if (fineOctaveFade > 0.01) {
		vec2 orthoDir = vec2(-rippleDir.y, rippleDir.x);
		vec2 subDir   = normalize(mix(rippleDir, orthoDir, 0.28));
		float warp2   = microVal * 1.6 - mediumVal * 0.7;
		vec2  grad2   = microGrad * 1.6 - mediumGrad * 0.7;

		SandSample fine = evalSandOctave(
			worldXZ, subDir, 21.0, 0.014 * fineOctaveFade, 0.30, warp2, grad2
		);

		sand.height    = mix(sand.height, fine.height, 0.24 * fineOctaveFade);
		sand.gradXZ   += fine.gradXZ;
		sand.troughAO *= mix(1.0, fine.troughAO, 0.5 * fineOctaveFade);

		// Sub-centimeter sand grains & sparse quartz crystal glints
		ivec2 grainCell = ivec2(floor(worldXZ * 135.0));
		vec4  gh        = pebbleHash24(grainCell + ivec2(71, 19));
		sand.grain      = mix(0.5, gh.x, fineOctaveFade);
		sand.sparkle    = step(0.92, gh.y) * (0.4 + 0.6 * gh.z) * fineOctaveFade;
	}

	return sand;
}

struct MudCrackSample {
	float height;    // [0..1] 0 = deep fissure floor, ~0.78 = plate center, 1.0 = curled rim
	vec2  gradXZ;    // Analytical dH/d(worldXZ)
	float crackMask; // [0..1] 1 inside primary/secondary fissures
	float rimMask;   // [0..1] raised/curled clay lip adjacent to fissure
	float cavityAO;  // [0..1] deep shadow inside cracks
	float plateTint; // Per-polygon clay drying variation
};

MudCrackSample evalMudCrackOctave(
	vec2  worldXZ,
	float freq,
	float crackWidth,
	float curlAmount,
	vec2  warpOffset,
	vec2  warpGradX, // d(warpOffset.x)/d(worldXZ)
	vec2  warpGradY, // d(warpOffset.y)/d(worldXZ)
	uint  seedOffset
) {
	vec2 u = worldXZ * freq + warpOffset;
	ivec2 baseCell = ivec2(floor(u));
	vec2 f = fract(u);

	float dist1 = 1e6;
	float dist2 = 1e6;
	vec2  r1    = vec2(0.0);
	vec2  r2    = vec2(0.1, 0.0);
	ivec2 id1   = baseCell;

	for (int dy = -1; dy <= 1; ++dy) {
		for (int dx = -1; dx <= 1; ++dx) {
			ivec2 cellOffset = ivec2(dx, dy);
			ivec2 id = baseCell + cellOffset;
			vec4 h = pebbleHash24(id + ivec2(int(seedOffset) * 59, int(seedOffset) * 113));

			vec2 site = vec2(cellOffset) + mix(vec2(0.14), vec2(0.86), h.xy);
			vec2 r = site - f;
			float d2 = dot(r, r);

			if (d2 < dist1) {
				dist2 = dist1;
				r2    = r1;
				dist1 = d2;
				r1    = r;
				id1   = id;
			} else if (d2 < dist2) {
				dist2 = d2;
				r2    = r;
			}
		}
	}

	// Exact Euclidean perpendicular distance to the Voronoi bisector
	vec2 edgeVec  = r2 - r1;
	float edgeLen = max(length(edgeVec), 1e-4);
	vec2 edgeDir  = edgeVec / edgeLen; // Points from plate center toward crack
	float dEdge   = max(0.0, dot(0.5 * (r1 + r2), edgeDir));

	// Irregular crack width modulation per plate
	vec4 plateHash = pebbleHash24(id1 * 7 + ivec2(11, 29));
	float w = crackWidth * mix(0.75, 1.30, plateHash.x);

	// 1. Fissure wall profile: 0 at crack center -> 1 at crack edge
	float wallT = clamp(dEdge / max(w, 1e-4), 0.0, 1.0);
	float wallProfile = wallT * wallT * (3.0 - 2.0 * wallT);
	float dWall_dd = (6.0 * wallT * (1.0 - wallT)) / max(w, 1e-4);

	// 2. Curled upward clay lip just outside the fissure, cupping slightly toward plate center
	float rimRiseT = clamp((dEdge - w) / max(w * 2.2, 1e-4), 0.0, 1.0);
	float rimFallT = clamp((dEdge - w * 3.2) / max(w * 5.0, 1e-4), 0.0, 1.0);
	float rimRise  = rimRiseT * rimRiseT * (3.0 - 2.0 * rimRiseT);
	float rimFall  = rimFallT * rimFallT * (3.0 - 2.0 * rimFallT);

	float dRim_dd = (6.0 * rimRiseT * (1.0 - rimRiseT)) / max(w * 2.2, 1e-4)
	              - (6.0 * rimFallT * (1.0 - rimFallT)) / max(w * 5.0, 1e-4);

	float baseHeight = 0.76;
	float height = baseHeight * wallProfile + curlAmount * (rimRise - 0.35 * rimFall);
	float dH_dd  = baseHeight * dWall_dd + curlAmount * dRim_dd;

	// grad_u(dEdge) = -edgeDir, so grad_u(H) = -dH_dd * edgeDir
	vec2 gradU = -dH_dd * edgeDir;

	// Chain rule through domain warp J = d(u)/d(worldXZ)
	mat2 J = mat2(
		freq + warpGradX.x, warpGradY.x,
		warpGradX.y,        freq + warpGradY.y
	);

	MudCrackSample outMud;
	outMud.height    = clamp(height, 0.0, 1.0);
	outMud.gradXZ    = gradU * J; // Equivalent to transpose(J) * gradU in GLSL
	outMud.crackMask = 1.0 - smoothstep(w * 0.25, w * 1.05, dEdge);
	outMud.rimMask   = clamp(rimRise - rimFall, 0.0, 1.0);
	outMud.cavityAO  = mix(0.16, 1.0, smoothstep(0.0, w * 1.15, dEdge));
	outMud.plateTint = plateHash.y;
	return outMud;
}

MudCrackSample sampleMudCrackField(
	vec2  worldXZ,
	float severity,
	float fineOctaveFade,
	float mediumVal,
	float microVal,
	vec2  mediumGrad,
	vec2  microGrad
) {
	// Primary desiccation plates (~2.6 plates/m, ~38cm diameter)
	vec2 warp1 = vec2(mediumVal, microVal) * 0.26;
	MudCrackSample primary = evalMudCrackOctave(
		worldXZ,
		2.6,
		mix(0.032, 0.072, severity),
		mix(0.10, 0.24, severity),
		warp1,
		mediumGrad * 0.26,
		microGrad * 0.26,
		4u
	);

	// Secondary hairline sub-fractures inside larger plates (~6.8 plates/m)
	if (fineOctaveFade > 0.01) {
		vec2 warp2 = vec2(microVal, -mediumVal) * 0.22;
		MudCrackSample sub = evalMudCrackOctave(
			worldXZ,
			6.8,
			mix(0.025, 0.050, severity),
			0.05 * fineOctaveFade,
			warp2,
			microGrad * 0.22,
			-mediumGrad * 0.22,
			5u
		);

		float interiorMask = (1.0 - primary.crackMask) * fineOctaveFade * 0.65;
		float subCrack     = sub.crackMask * interiorMask;

		primary.height    = min(primary.height, mix(primary.height, sub.height, interiorMask));
		primary.gradXZ   += sub.gradXZ * interiorMask;
		primary.crackMask = max(primary.crackMask, subCrack);
		primary.cavityAO *= mix(1.0, sub.cavityAO, interiorMask);
	}

	return primary;
}

void applyDistantGrassCover(
	vec3        worldPos,
	vec3        worldNormal,
	float       waterLevel,
	uint        weatherBiomeIndex,
	uint        biomeTableIndex,
	float       grassMaxExtent,
	float       grassDensityMult,
	float       macroVal,
	float       mediumVal,
	float       microVal,
	float       shoreSuppress,
	float       grassCoverCutout,
	inout vec3  albedo,
	inout float metallic,
	inout float roughness,
	inout float glint,
	out float   outGrassFade
) {
	outGrassFade = 0.0;
	if (grassDensityMult <= 0.001 || biomeTableIndex == 0u) {
		return;
	}

	// Feather slope and shoreline cutoffs with terrain noise so grass edges blend organically
	float edgeJitter = macroVal * 0.55 + mediumVal * 0.45;
	float slopeMask  = smoothstep(0.48, 0.64, worldNormal.y + edgeJitter * 0.04);
	float waterMask  = smoothstep(waterLevel - 0.15, waterLevel + 0.45, worldPos.y + edgeJitter * 0.15);
	float heightMask = smoothstep(-55.0, -45.0, worldPos.y);
	// float envMask    = slopeMask * waterMask * heightMask;
	float envMask = slopeMask * waterMask * heightMask * (1.0-grassCoverCutout) * (1.0 - shoreSuppress);
	if (envMask <= 0.001) {
		return;
	}

	vec4 weatherSample = sampleTerrainWeatherBiome(weatherBiomeIndex, worldPos);
	float temp         = weatherSample.g;
	float moisture     = weatherSample.b;
	float severity     = weatherSample.a;
	float precipType   = (temp < 0.25) ? 1.0 : ((temp < 0.35) ? 0.5 : 0.0);
	WhittakerBiome wb  = evaluateWhittakerBiome(temp, moisture, severity, precipType);
	uint biomeIdx      = uint(clamp(wb.biomeIndex, 0.0, 9.0));

	vec4 bColorTop    = fetchFoliageBiomeTexel(biomeTableIndex, biomeIdx, 0u);
	vec4 bColorBottom = fetchFoliageBiomeTexel(biomeTableIndex, biomeIdx, 1u);
	vec4 bHWDF        = fetchFoliageBiomeTexel(biomeTableIndex, biomeIdx, 2u); // height, width, density, flowerRatio
	vec4 bCVE         = fetchFoliageBiomeTexel(biomeTableIndex, biomeIdx, 4u); // colorVariability, enabled, _, _

	if (bCVE.y < 0.5) {
		return;
	}

	float noiseDensityMod = clamp(0.85 + 0.30 * (macroVal * 0.6 + mediumVal * 0.4), 0.35, 1.25);
	float coverage        = clamp(bHWDF.z * grassDensityMult * noiseDensityMod, 0.0, 1.0) * envMask;
	if (coverage <= 0.001) {
		return;
	}

	float distToCam      = length(worldPos.xz - uCameraPosition.xz);
	// Tracks 3D blade density falloff across mid/far LOD rings, vanishing at grassMaxExtent
	float near3DPresence = 1.0 - smoothstep(grassMaxExtent * 0.18, grassMaxExtent * 0.96, distToCam);
	float outerRingFade  = 1.0 - smoothstep(grassMaxExtent * 0.78, grassMaxExtent, distToCam);
	outGrassFade         = outerRingFade * coverage;

	// 1. Under-grass root/humus base: dark soil + tuft/cavity micro-AO + matte roughness
	vec3 humusBase     = mix(vec3(0.045, 0.038, 0.026), bColorBottom.rgb * 0.34, 0.55);
	float tuftAO       = clamp(0.42 + 0.32 * (mediumVal * 0.5 + 0.5) + 0.26 * (microVal * 0.5 + 0.5), 0.30, 1.0);
	float rootAO       = mix(1.0, tuftAO, coverage * 0.85);
	vec3 underGrassCol = humusBase * rootAO;
	float underRough   = mix(0.92, 0.98, coverage);

	// 2. Distant grass canopy: pronounced biome coloration modulated by terrain relief & meadow mottling
	float meadowMottle   = clamp(macroVal * 0.65 + mediumVal * 0.35, -1.0, 1.0);
	vec3 vibrantTop      = clamp(bColorTop.rgb * vec3(1.05, 1.12, 0.95) + meadowMottle * (bCVE.x * 0.55), 0.0, 1.0);
	vec3 canopyBase      = mix(bColorBottom.rgb * 0.85, vibrantTop, 0.78);

	float baseLuma       = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
	float terrainRelief  = clamp(baseLuma / 0.18, 0.65, 1.35);
	float detailMod      = mix(1.0, terrainRelief * (0.85 + 0.30 * (macroVal * 0.5 + 0.5)), 0.45);
	vec3 distantGrassCol = canopyBase * detailMod;

	vec3 groundGrass   = mix(distantGrassCol, underGrassCol, near3DPresence);
	float targetRough  = mix(0.84, underRough, near3DPresence);

	float smoothCov    = smoothstep(0.05, 0.85, coverage);
	float blendWeight  = smoothCov * mix(0.84, 0.78, near3DPresence);

	albedo    = mix(albedo, groundGrass, blendWeight);
	roughness = mix(roughness, targetRough, blendWeight);
	glint     = mix(glint, 0.0, blendWeight);
	metallic  = mix(metallic, 0.0, blendWeight);
}

void main() {
	vec3 worldPos = inPosition + uCameraPosition.xyz;
	vec2 worldXZ = worldPos.xz;
	float camDist = length(inPosition);

	// OrganicMacroCell mCell = generateOrganicMacroCell(worldXZ, 0.5, 3);
	// OrganicPlateData mCell = getOrganicPlate(worldXZ*(0.5+0.5*cross_noise_fbm(worldPos*0.00005, 2, sin(uTime*0.001+0.5*dot_noise(worldPos*0.0005, 0.01*uTime))*0.1).xz), 0.00025, 3.0);
	// OrganicPlateData mCell = getOrganicPlate(worldXZ+abs(100*cross_noise_fbm(0.05*worldPos, 2, 0.0).xz), 0.005, 3.0);


	vec3 N = normalize(inNormal);
	vec3 finalAlbedo = inAlbedo.rgb;
	float metallic = inMaterial.r;
	float roughness = inMaterial.g;
	float glint = inMaterial.b;

	vec4 weights = inMaterialWeights;
	float grassW = weights.x;
	float rockW  = weights.y;
	float sandW  = weights.z;
	float snowW  = weights.w;

	// Sample climate weather biome parameters if available
	float cloudCoverage = 0.0;
	float temp = 0.5;
	float moisture = 0.5;
	float severity = 0.0;
	bool hasWeather = false;

	if (params.weatherBiomeIndex > 0u) {
		vec4 weatherSample = sampleTerrainWeatherBiome(params.weatherBiomeIndex, worldPos);
		cloudCoverage = weatherSample.r;
		temp = weatherSample.g;
		moisture = weatherSample.b;
		severity = weatherSample.a;
		hasWeather = true;
	}

	WhittakerBiome wb;
	vec3 palA, palB, palC, palD;
	if (hasWeather) {
		float precipType = (temp < 0.25) ? 1.0 : ((temp < 0.35) ? 0.5 : 0.0);
		wb = evaluateWhittakerBiome(temp, moisture, severity, precipType);
		palA = wb.palA;
		palB = wb.palB;
		palC = wb.palC;
		palD = wb.palD;
	} else {
		uint bIdx = params.biomeIndex;
		wb.biomeIndex = float(bIdx);
		wb.roughness = 0.75;
		wb.snowCover = 0.0;
		getWhittakerBiomePalette(bIdx, palA, palB, palC, palD);
		wb.palA = palA;
		wb.palB = palB;
		wb.palC = palC;
		wb.palD = palD;
		wb.color = evalCosinePalette(palA, palB, palC, palD, 0.65);
	}


	// View vector and grazing angle for screen-space footprint:
	vec3 viewDir = -normalize(inPosition);
	float NdotV = clamp(abs(dot(N, viewDir)), 0.20, 1.0);
	float effDist = camDist / NdotV;

	// 1. Construct the TBN frame & shared stationary wave orientation
	vec3 referenceUp = abs(N.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
	vec3 T = normalize(cross(referenceUp, N));

	mat3 warpNoiseGrad;
	vec3 warpNoise = cross_noise_fbm(worldPos * 0.00125, 3, 12.0, warpNoiseGrad);
	vec3 warpCurl = get_curl(warpNoiseGrad);

	float lat = clamp(worldPos.z / (FAKE_PLANET_RADIUS * 1.5707963), -1.0, 1.0);
	vec2 pWind = getPrevailingWind(lat);
	vec3 windDir3D = vec3(pWind.x, 0.0, pWind.y);
	float windLen = length(windDir3D);
	windDir3D = (windLen > 1e-4) ? (windDir3D / windLen) : vec3(1.0, 0.0, 0.0);
	// windDir3D = getLocalWind(worldPos, uTimeMs);


	vec3 windTangent = windDir3D - N * dot(windDir3D, N);
	windTangent = (length(windTangent) > 1e-4) ? normalize(windTangent) : T;

	vec3 waveF = normalize(windTangent + warpCurl);
	vec3 warpedPos = warpNoise + worldPos;

	// -------------------------------------------------------------------------
	// Stationary 3-Tier Dynamic LOD Base Noises (aligned with generation.glsl)
	// -------------------------------------------------------------------------
	float lodDistanceScale = 0.001;
	float baseFrequency = 0.25;
	float growthFactor = 1.550;

	NoiseCascade cascade = calculateDynamicLOD(
		effDist * lodDistanceScale,
		baseFrequency,
		growthFactor
	);

	vec3 noisePosL = warpedPos * cascade.frequencies.x; // Macro (20m close up)
	vec3 noisePosM = warpedPos * cascade.frequencies.y; // Medium (10m close up)
	vec3 noisePosS = warpedPos * cascade.frequencies.z; // Micro (5m close up)

	vec3 macroGrad3D;
	float macroVal = psrdnoise(noisePosL, vec3(0.0), 0.0, macroGrad3D);
	// vec2 macroValPhase = phasorNoise3DGrad(noisePosL, 1.0, waveF, windTangent, 0.68, 0.0, macroGrad3D);
	// float macroVal = macroValPhase.x / max(length(macroValPhase), 0.0001);

	vec3 mediumGrad3D;
	float mediumVal = psrdnoise(noisePosM, vec3(0.0), 0.0, mediumGrad3D);
	// vec2 mediumValPhase = phasorNoise3DGrad(noisePosM, 1.0, waveF, windTangent, 0.68, 0.0, mediumGrad3D);
	// float mediumVal = mediumValPhase.x / max(length(mediumValPhase), 0.0001);

	vec3 microGrad3D;
	float microVal = psrdnoise(noisePosS, vec3(0.0), 0.0, microGrad3D);
	// vec2 microValPhase = phasorNoise3DGrad(noisePosS, 1.0, waveF, windTangent, 0.68, 0.0, microGrad3D);
	// float microVal = microValPhase.x / max(length(microValPhase), 0.0001);

	vec2 macroGrad  = macroGrad3D.xz * cascade.frequencies.x;
	vec2 mediumGrad = mediumGrad3D.xz * cascade.frequencies.y;
	vec2 microGrad  = microGrad3D.xz * cascade.frequencies.z;

	// macroGrad  /= (1.0 + length(macroGrad));
	// mediumGrad /= (1.0 + length(mediumGrad));
	// microGrad  /= (1.0 + length(microGrad));

	float wMacroColor  = cascade.weights.x;
	float wMediumColor = cascade.weights.y;
	float wMicroColor  = cascade.weights.z;

	float wMacroNorm  = cascade.weights.x;
	float wMediumNorm = cascade.weights.y;
	float wMicroNorm  = cascade.weights.z;

	vec2 perturbedGradSum = vec2(0.0);

	float palNoise = (macroVal * wMacroColor) + (mediumVal * wMediumColor) + (microVal * wMicroColor);
	float palT = clamp(0.60 + 0.25 * palNoise + 0.15 * (moisture - 0.5) + 0.10 * (N.y - 0.7), 0.0, 1.0);
	vec3 paletteColor = evalCosinePalette(palA, palB, palC, palD, palT);

// -------------------------------------------------------------------------
	// 0.5. Ocean Coast vs. Inland River/Lake Shoreline Substrate Classification
	// -------------------------------------------------------------------------
	float seaLevel       = params.waterLevel;
	bool  isOceanWater   = (inWaterLevel <= seaLevel + 0.35);
	float heightAboveH2O = worldPos.y - inWaterLevel;
	float slopeFlat      = smoothstep(0.45, 0.88, N.y);

	// Shore band narrows on steep cliffs and widens across gentle beaches/bars
	float maxShoreHeight = mix(0.45, 3.1, slopeFlat) + 0.45 * macroVal;
	float shoreBand = smoothstep(-1.6, -0.15, heightAboveH2O)
	                * (1.0 - smoothstep(0.15, max(0.35, maxShoreHeight), heightAboveH2O));

	float shoreSandWeight = 0.0;
	float shoreMudWeight  = 0.0;
	float shoreRockWeight = 0.0;
	float shoreWetness    = 0.0;

	if (shoreBand > 0.001) {
		float coastSelector = clamp(0.5 + 0.35 * warpNoise.x + 0.25 * macroVal, 0.0, 1.0);

		if (isOceanWater) {
			// Ocean coasts: strictly sandy beaches or rocky headlands (never mud)
			float rockyCoast = clamp((1.0 - smoothstep(0.58, 0.82, N.y)) * 0.85
			                       + rockW * 0.65
			                       + smoothstep(0.58, 0.82, coastSelector) * 0.70, 0.0, 1.0);
			shoreRockWeight = shoreBand * rockyCoast;
			shoreSandWeight = shoreBand * (1.0 - rockyCoast);
		} else {
			// Rivers & lakes: vary along banks between rocky, sandy, muddy, or vegetated
			float bankSelector = clamp(0.5 + 0.38 * warpNoise.y + 0.22 * macroVal, 0.0, 1.0);
			float steepBank    = 1.0 - smoothstep(0.60, 0.82, N.y);

			// Keep some lush banks grassy so not every river/lake edge is bare
			float vegetatedBank = smoothstep(0.45, 0.80, moisture)
			                    * smoothstep(0.66, 0.88, bankSelector)
			                    * (1.0 - steepBank);
			float exposedBank   = shoreBand * (1.0 - vegetatedBank * 0.85);

			float rockShare = clamp(steepBank * 0.90 + rockW * 0.65 + (1.0 - smoothstep(0.14, 0.32, bankSelector)) * 0.75, 0.0, 1.0);
			float remShare  = 1.0 - rockShare;

			// Wetter/silty reaches favor mud; drier/higher-energy reaches favor sandbars
			float mudBias   = clamp(smoothstep(0.22, 0.62, moisture) * 0.65 + smoothstep(0.30, 0.62, bankSelector) * 0.55, 0.0, 1.0);
			shoreRockWeight = exposedBank * rockShare;
			shoreMudWeight  = exposedBank * remShare * mudBias;
			shoreSandWeight = exposedBank * remShare * (1.0 - mudBias);
		}

		// Suppress grass over bare beaches, mudbanks, and rocky shores
		float bareShore = clamp(shoreSandWeight + shoreMudWeight + shoreRockWeight, 0.0, 1.0);
		grassW *= (1.0 - bareShore * 0.92);
		sandW   = max(sandW, shoreSandWeight);
		rockW   = max(rockW, shoreRockWeight);

		// Macro beach sand tint
		if (shoreSandWeight > 0.001) {
			vec3 warmBeachSand = mix(vec3(0.56, 0.49, 0.37), paletteColor * vec3(1.25, 1.15, 0.95), 0.30);
			finalAlbedo = mix(finalAlbedo, warmBeachSand, shoreSandWeight * 0.85);
			roughness   = mix(roughness, 0.82, shoreSandWeight * 0.70);
		}

		// Macro river/lake alluvial mud tint
		if (shoreMudWeight > 0.001) {
			vec3 bankMudCol = mix(vec3(0.17, 0.14, 0.11), paletteColor * 0.45, 0.35);
			finalAlbedo = mix(finalAlbedo, bankMudCol, shoreMudWeight * 0.88);
			roughness   = mix(roughness, 0.68, shoreMudWeight * 0.70);
		}

		// Macro coastal/riverbed rock tint
		if (shoreRockWeight > 0.001) {
			vec3 shoreStoneCol = mix(vec3(0.22, 0.22, 0.23), paletteColor * 0.65, 0.35);
			finalAlbedo = mix(finalAlbedo, shoreStoneCol, shoreRockWeight * 0.80);
			roughness   = mix(roughness, 0.76, shoreRockWeight * 0.60);
		}

		// Wet swash zone right at the waterline (-0.35m to +0.48m)
		float swashJitter = mediumVal * 0.12 + microVal * 0.05;
		shoreWetness = bareShore
		             * smoothstep(-0.65, -0.05, heightAboveH2O + swashJitter)
		             * (1.0 - smoothstep(0.12, 0.52, heightAboveH2O + swashJitter));
	}

	// 1. Climate biome color blending: enhance greenness in moist regions
	if (grassW > 0.01) {
		vec3 lushGreen = mix(paletteColor, vec3(0.12, 0.48, 0.10), smoothstep(0.35, 0.75, moisture) * 0.5);
		finalAlbedo = mix(finalAlbedo, lushGreen, grassW * 0.70);
		roughness = mix(roughness, clamp(wb.roughness + 0.08 * (mediumVal * wMediumColor + microVal * wMicroColor), 0.25, 0.95), grassW * 0.5);
		perturbedGradSum += (macroGrad * wMacroNorm + mediumGrad * wMediumNorm + microGrad * wMicroNorm) * (0.18 * grassW);
	}

	// 2. Patches of green moss / damp vegetation on wet cliff ledges and crevices
	if (rockW > 0.01 && moisture > 0.20 && (wMediumColor > 0.001 || wMacroColor > 0.001)) {
		float ledgeFactor = smoothstep(0.25, 0.75, N.y);
		float mossAmount = rockW * ledgeFactor * smoothstep(0.25, 0.65, moisture) * smoothstep(-0.3, 0.4, mediumVal) * (wMediumColor * 0.7 + wMacroColor * 0.3);
		vec3 mossBase = evalCosinePalette(palA, palB, palC, palD, 0.35 + 0.20 * mediumVal);
		vec3 mossColor = mix(mossBase, vec3(0.10, 0.52, 0.12), moisture * 0.7);
		finalAlbedo = mix(finalAlbedo, mossColor, mossAmount * 0.75);
		roughness = mix(roughness, 0.85, mossAmount * 0.5);
		perturbedGradSum += mediumGrad * (0.15 * mossAmount * wMediumNorm);
	}

	// 3. Procedural Tree Forest Canopy Proxy & Feature-Size Normal Perturbation
	if (hasWeather && grassW > 0.02 && N.y > 0.50 && worldPos.y > params.waterLevel - 0.5) {
		uint biomeIdx = uint(clamp(wb.biomeIndex, 0.0, 9.0));
		uint treeType = getWhittakerTreeType(biomeIdx, temp, moisture);
		float forestDensity = smoothstep(0.25, 0.75, moisture) * smoothstep(0.50, 0.88, N.y);
		vec3 leafColor = vec3(0.18, 0.48, 0.14);

		if (treeType == 3u) {
			forestDensity = smoothstep(0.10, 0.35, moisture) * 0.4 * smoothstep(0.50, 0.88, N.y);
			leafColor = vec3(0.22, 0.45, 0.24);
		} else if (treeType == 2u) {
			forestDensity = smoothstep(0.30, 0.80, moisture) * smoothstep(0.50, 0.88, N.y);
			leafColor = vec3(0.15, 0.55, 0.20);
		} else if (treeType == 0u) {
			forestDensity = smoothstep(0.20, 0.65, moisture) * smoothstep(0.50, 0.88, N.y);
			leafColor = vec3(0.08, 0.30, 0.12);
		}

		if (forestDensity > 0.01) {
			float proxyDistFade = smoothstep(100.0, 1800.0, camDist);
			float proxyAmount = grassW * forestDensity * proxyDistFade;

			vec2 forestGrad = vec2(0.0);
			if (treeType == 0u) {
				forestGrad = macroGrad * (1.3 * 0.50 * wMacroNorm) +
				             mediumGrad * (0.35 * wMediumNorm) +
				             microGrad * (0.15 * wMicroNorm);
			} else if (treeType == 2u) {
				forestGrad = macroGrad * (0.50 * wMacroNorm) +
				             mediumGrad * (0.35 * wMediumNorm) +
				             microGrad * (0.20 * wMicroNorm);
			} else if (treeType == 3u) {
				forestGrad = mediumGrad * (0.60 * wMediumNorm) +
				             microGrad * (0.40 * wMicroNorm);
			} else {
				forestGrad = macroGrad * (0.45 * wMacroNorm) +
				             mediumGrad * (0.35 * wMediumNorm) +
				             microGrad * (0.20 * wMicroNorm);
			}

			perturbedGradSum += forestGrad * proxyAmount;

			vec3 canopyHighlight = evalCosinePalette(palA, palB, palC, palD, 0.80 + 0.20 * mediumVal);
			leafColor = mix(leafColor, canopyHighlight, 0.40);
			float crownCrevice = smoothstep(-0.4, 0.4, macroVal * 0.65 + mediumVal * 0.35);
			vec3 canopyColor = mix(leafColor * 0.55, leafColor * 1.15, crownCrevice);

			finalAlbedo = mix(finalAlbedo, canopyColor, proxyAmount * 0.70);
			roughness = mix(roughness, clamp(roughness + 0.22, 0.75, 0.95), proxyAmount);
		}
	}

	// 4. Macro Tier
	if (wMacroColor > 0.001 || wMacroNorm > 0.001) {
		if (rockW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (0.8 + 0.35 * smoothstep(-0.5, 0.5, macroVal)), rockW * wMacroColor * 0.35);
			perturbedGradSum += macroGrad * 0.35 * rockW * wMacroNorm;
		}
		if (grassW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (0.9 + 0.2 * macroVal), grassW * wMacroColor * 0.35);
		}
	}

	// 5. Medium Tier
	if (wMediumColor > 0.001 || wMediumNorm > 0.001) {
		if (grassW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.15 * mediumVal), grassW * wMediumColor * 0.45);
			perturbedGradSum += mediumGrad * 0.22 * grassW * wMediumNorm;
		}
		if (rockW > 0.001) {
			perturbedGradSum += mediumGrad * 0.35 * rockW * wMediumNorm;
			float crevice = smoothstep(-0.5, 0.5, mediumVal);
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (0.75 + 0.25 * crevice), rockW * wMediumColor * 0.45);
		}
		if (sandW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.08 * mediumVal), sandW * wMediumColor * 0.45);
			perturbedGradSum += mediumGrad * 0.15 * sandW * wMediumNorm;
		}
	}

	// 6. Micro Tier
	if (wMicroColor > 0.001 || wMicroNorm > 0.001) {
		if (grassW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.1 * microVal), grassW * wMicroColor);
			roughness = mix(roughness, clamp(roughness + 0.1 * microVal, 0.4, 0.95), grassW * wMicroColor);
			perturbedGradSum += microGrad * 0.25 * grassW * wMicroNorm;
		}
		if (rockW > 0.001) {
			perturbedGradSum += microGrad * 0.25 * rockW * wMicroNorm;
		}
		if (sandW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.05 * microVal), sandW * wMicroColor);
		}
		if (snowW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.05 * microVal), snowW * wMicroColor);
			glint = mix(glint, clamp(glint + 0.3 * step(0.7, microVal), 0.0, 1.0), snowW * wMicroColor);
		}
	}

	// -------------------------------------------------------------------------
	// 5. Dynamic Rain Wetness, Darkening, Glossiness & Glint
	// -------------------------------------------------------------------------
	if (hasWeather) {
		float rainFactor = clamp(cloudCoverage * 1.2 * smoothstep(0.15, 0.55, moisture) + severity * 0.5, 0.0, 1.0);
		if (rainFactor > 0.01) {
			// Porous wet surfaces darken when rained on
			float wetDarkening = mix(1.0, 0.65, rainFactor * (1.0 - snowW));
			finalAlbedo *= wetDarkening;

			// Wet surfaces become glossy and glisten in the rain
			roughness = mix(roughness, 0.08, rainFactor * 0.80);
			glint = mix(glint, 0.95, rainFactor * 0.85);
		}
	}


	// -------------------------------------------------------------------------
	// 5.5. Close-Range Biome Substrate: Sand Ripples, Mud & Multi-Mineral Pebbles
	// -------------------------------------------------------------------------
	float microDetailFade  = 1.0 - smoothstep(10.0, 22.0, camDist);
	float grassCoverCutout = clamp(shoreSandWeight + shoreMudWeight + shoreRockWeight, 0.0, 1.0);

	if (microDetailFade > 0.001) {
		float flatMask     = smoothstep(0.60, 0.86, N.y);
		float snowSuppress = 1.0 - smoothstep(0.15, 0.55, snowW);
		float turfSuppress = 1.0 - smoothstep(0.35, 0.80, grassW * smoothstep(0.28, 0.68, moisture));
		float baseSurface  = flatMask * snowSuppress * microDetailFade;
		float openSurface  = baseSurface * turfSuppress;

		float fineFade  = 1.0 - smoothstep(3.5, 8.5, camDist);
		float paraFade  = 1.0 - smoothstep(6.0, 13.0, camDist);
		vec2  offsetDir = viewDir.xz / (max(viewDir.y, 0.0) + 0.45);

		// A. Wind & Wave-Rippled Sand (dry dunes + ocean/river/lake beaches)
		float sandCoverage = clamp(max(sandW, shoreSandWeight) * baseSurface, 0.0, 1.0);
		if (sandCoverage > 0.005) {
			// Waves refract parallel to shoreline (along N.xz); wind drives inland ripples
			vec2 shoreNormalXZ = (length(N.xz) > 1e-3) ? normalize(N.xz) : windTangent.xz;
			vec2 windDirXZ     = (length(windTangent.xz) > 1e-3) ? normalize(windTangent.xz) : vec2(1.0, 0.0);
			vec2 rippleDir     = normalize(mix(windDirXZ, shoreNormalXZ, shoreSandWeight));

			SandSample sand = sampleSandField(
				worldXZ, rippleDir, fineFade, mediumVal, microVal, mediumGrad, microGrad
			);

			if (paraFade > 0.001) {
				float sandDepth   = 0.018 * paraFade * sandCoverage * (1.0 - shoreWetness * 0.7);
				vec2  shiftedSand = worldXZ - offsetDir * (1.0 - sand.height) * sandDepth;
				sand = sampleSandField(
					shiftedSand, rippleDir, fineFade, mediumVal, microVal, mediumGrad, microGrad
				);
			}

			// Wave swash washes ripples flatter near the waterline
			float rippleRelief = mix(1.0, 0.25, shoreWetness);
			vec3  sandBase     = mix(finalAlbedo, vec3(0.60, 0.52, 0.39), 0.30);
			vec3  sandAlbedo   = sandBase * mix(0.90, 1.10, sand.grain) * mix(1.0, sand.troughAO, rippleRelief);

			finalAlbedo = mix(finalAlbedo, sandAlbedo, sandCoverage);
			roughness   = mix(roughness, 0.84, sandCoverage * (1.0 - shoreWetness));
			// Dry sand gets sparse quartz crystal glints
			glint       = mix(glint, max(glint, sand.sparkle * 0.65), sandCoverage * (1.0 - shoreWetness));

			perturbedGradSum += sand.gradXZ * (0.48 * sandCoverage * rippleRelief);
		}

		// B. Cracked & Wet Bank Mud (dry clay flats + inland river/lake mudbanks)
		float dryClayBand  = smoothstep(0.04, 0.16, moisture) * (1.0 - smoothstep(0.32, 0.52, moisture));
		float siltSoilMask = (1.0 - smoothstep(0.45, 0.85, rockW)) * (1.0 - smoothstep(0.55, 0.90, sandW));
		float mudPatch     = smoothstep(-0.30, 0.40, macroVal * 0.65 + mediumVal * 0.35);
		float inlandMud    = dryClayBand * siltSoilMask * (0.45 + 0.55 * mudPatch);
		float mudCoverage  = clamp(max(inlandMud, shoreMudWeight) * baseSurface, 0.0, 1.0);
		if (isOceanWater && shoreBand > 0.25) {
			mudCoverage = 0.0;
		}

		float mudCrackMask = 0.0;
		if (mudCoverage > 0.005) {
			// Wet bank mud near the waterline stays cohesive; higher banks & dry flats crack open
			float bankDryness = mix(1.0, smoothstep(0.25, 1.6, heightAboveH2O), shoreMudWeight);
			float desiccation = clamp((1.0 - smoothstep(0.10, 0.42, moisture)) * bankDryness, 0.12, 1.0);

			MudCrackSample mud = sampleMudCrackField(
				worldXZ, desiccation, fineFade, mediumVal, microVal, mediumGrad, microGrad
			);

			if (paraFade > 0.001) {
				float mudDepth    = 0.038 * paraFade * mudCoverage * bankDryness;
				vec2  shiftedMudXZ = worldXZ - offsetDir * (1.0 - mud.height) * mudDepth;
				mud = sampleMudCrackField(
					shiftedMudXZ, desiccation, fineFade, mediumVal, microVal, mediumGrad, microGrad
				);
			}

			float crackStrength = mud.crackMask * bankDryness;
			mudCrackMask = crackStrength * mudCoverage;

			vec3 clayBase  = mix(finalAlbedo, vec3(0.32, 0.26, 0.20), 0.35);
			vec3 driedCap  = clayBase * mix(0.94, 1.16, mud.plateTint) + vec3(0.035, 0.030, 0.022) * mud.rimMask * bankDryness;
			vec3 crackFill = clayBase * 0.30;

			vec3 mudAlbedo = mix(driedCap, crackFill, crackStrength) * mix(1.0, mud.cavityAO, bankDryness);
			finalAlbedo    = mix(finalAlbedo, mudAlbedo, mudCoverage);

			float mudRough = mix(0.92, 0.68, crackStrength * smoothstep(0.12, 0.38, moisture));
			roughness      = mix(roughness, mudRough, mudCoverage);

			if (hasWeather && cloudCoverage > 0.25) {
				float puddlePool = mudCrackMask * smoothstep(0.25, 0.75, cloudCoverage);
				finalAlbedo *= mix(1.0, 0.62, puddlePool);
				roughness    = mix(roughness, 0.06, puddlePool * 0.90);
				glint        = mix(glint, 0.95, puddlePool * 0.90);
			}

			perturbedGradSum += mud.gradXZ * (0.55 * mudCoverage * bankDryness);
		}

		// D. Grassland & Forest Floor (Tussocks, Root Mounds, Trails, Duff & Moss)
		float vegCoverage = clamp(grassW * (1.0 - grassCoverCutout) * baseSurface, 0.0, 1.0);
		float vegBareMask = 0.0;
		float vegMossMask = 0.0;

		if (vegCoverage > 0.005) {
			uint biomeIdx      = uint(clamp(wb.biomeIndex, 0.0, 9.0));
			uint treeType      = getWhittakerTreeType(biomeIdx, temp, moisture);
			float coniferW     = (treeType == 0u) ? 1.0 : 0.0;
			float savannaW     = (treeType == 3u) ? 1.0 : 0.0;
			float forestWeight = clamp(smoothstep(0.22, 0.68, moisture) * (1.0 - savannaW * 0.75), 0.0, 1.0);

			VegGroundSample veg = evalVegetatedGroundField(
				worldXZ, moisture, forestWeight, coniferW, fineFade
			);

			if (paraFade > 0.001) {
				float vegDepth   = 0.026 * paraFade * vegCoverage;
				vec2  shiftedVeg = worldXZ - offsetDir * (1.0 - veg.height) * vegDepth;
				veg = evalVegetatedGroundField(
					shiftedVeg, moisture, forestWeight, coniferW, fineFade
				);
			}

			vegBareMask = veg.bareSoilMask * vegCoverage;
			vegMossMask = veg.mossMask * vegCoverage;

			// Soil/duff palette: warm russet needle-duff in conifer forests, dark loam in broadleaf/meadows
			vec3 meadowLoam   = mix(vec3(0.16, 0.12, 0.08), paletteColor * 0.42, 0.35);
			vec3 coniferDuff  = mix(vec3(0.21, 0.13, 0.07), paletteColor * 0.48, 0.25);
			vec3 soilSubstrate = mix(meadowLoam, coniferDuff, forestWeight * coniferW);
			soilSubstrate     *= mix(0.84, 1.18, veg.microGrain);

			// Damp velvet moss on raised forest humps and moist meadow tussocks
			vec3 mossCol = mix(vec3(0.08, 0.24, 0.06), vec3(0.14, 0.34, 0.09), veg.microGrain);

			// Blend bare trail/pocket loam and moss onto ground, plus inter-tussock cavity AO
			float soilBlend = clamp(vegBareMask * 0.90 + forestWeight * 0.35 * vegCoverage, 0.0, 1.0);
			finalAlbedo = mix(finalAlbedo, soilSubstrate, soilBlend);
			finalAlbedo = mix(finalAlbedo, mossCol, vegMossMask * 0.65);
			finalAlbedo *= mix(1.0, veg.cavityAO, vegCoverage);

			roughness = mix(roughness, 0.94, soilBlend * 0.75);
			roughness = mix(roughness, 0.88, vegMossMask * 0.50);

			// Feed tussock & root-heave gradients into Toksvig normal pipeline
			perturbedGradSum += veg.gradXZ * (0.45 * vegCoverage);

			// Carve winding trails & bare dirt pockets through applyDistantGrassCover
			grassCoverCutout = max(grassCoverCutout, vegBareMask * 0.88);
		}

		// C. Multi-Mineral Pebbles (shorelines, scree, arid flats + woodland/meadow pockets)
		float shorePebbleMask = max(shoreRockWeight, shoreSandWeight * 0.28);
		float dryAridMask     = smoothstep(0.55, 0.08, moisture) * (0.35 + 0.65 * max(rockW, sandW));
		float screeMask       = rockW * smoothstep(0.55, 0.85, N.y);
		float patchClump      = smoothstep(-0.35, 0.45, macroVal * 0.6 + mediumVal * 0.4);

		// Sparse pebbles in grasslands/forests, concentrated in bare soil trails/pockets
		float vegPebbleMask   = vegCoverage * mix(0.14, 0.58, vegBareMask) * smoothstep(-0.15, 0.55, patchClump);

		float pebbleCoverage  = clamp(
			max(max(max(shorePebbleMask, dryAridMask), screeMask) * (0.35 + 0.65 * patchClump), vegPebbleMask),
			0.0, 1.0
		);
		pebbleCoverage       *= baseSurface;
		pebbleCoverage       *= mix(1.0 - mudCoverage * 0.85, 0.55, mudCrackMask);

		if (pebbleCoverage > 0.005) {
			float angularity = clamp(mix(0.85, 0.14, shoreBand) * (0.5 + 0.5 * rockW), 0.1, 1.0);
			PebbleSample peb = samplePebbleField(worldXZ, pebbleCoverage, angularity, fineFade);

			if (paraFade > 0.001) {
				float depthScale = 0.032 * paraFade * pebbleCoverage;
				vec2  shiftedXZ  = worldXZ - offsetDir * (1.0 - clamp(peb.height, 0.0, 1.0)) * depthScale;
				peb = samplePebbleField(shiftedXZ, pebbleCoverage, angularity, fineFade);
			}

			float stoneBlend = peb.mask * pebbleCoverage;
			vec3 stoneAlbedo = evalPebbleMineralAlbedo(
				peb.mineralSeed, finalAlbedo, paletteColor, shoreBand, microVal
			);

			// In forests & meadows, sink stone edges into dark soil and cap damp stone tops with moss
			if (vegCoverage > 0.01) {
				float soilRim = 1.0 - smoothstep(0.15, 0.55, peb.height);
				stoneAlbedo   = mix(stoneAlbedo, finalAlbedo * 0.72, soilRim * vegCoverage * 0.55);

				float stoneMoss = vegMossMask * smoothstep(0.30, 0.75, peb.height) * step(0.35, peb.mineralSeed.z);
				stoneAlbedo     = mix(stoneAlbedo, vec3(0.09, 0.25, 0.06), stoneMoss * 0.70);
			}

			float gapAO = mix(0.72, 1.0, peb.mask) * peb.cavityAO;
			finalAlbedo = mix(finalAlbedo, stoneAlbedo, stoneBlend) * mix(1.0, gapAO, pebbleCoverage);

			float stoneRough = mix(0.84, 0.40, shoreBand * (1.0 - angularity * 0.5));
			roughness = mix(roughness, stoneRough, stoneBlend);
			glint     = mix(glint, 0.24 * (1.0 - angularity), stoneBlend * step(0.76, peb.mineralSeed.y) * (1.0 - vegCoverage * 0.7));

			perturbedGradSum += peb.gradXZ * (0.42 * pebbleCoverage);

			// Let exposed pebble tops punch cleanly through the under-grass humus mat
			grassCoverCutout = max(grassCoverCutout, stoneBlend * 0.85);
		}
	}

	// Apply wet waterline darkening & specular sheen after all close-up substrates
	if (shoreWetness > 0.001) {
		finalAlbedo *= mix(1.0, 0.56, shoreWetness);
		roughness    = mix(roughness, 0.10, shoreWetness * 0.88);
		glint        = mix(glint, 0.88, shoreWetness * 0.85);
	}

	// -------------------------------------------------------------------------
	// 6. Toksvig Roughness Filtering & Normal Perturbation Derivation
	// -------------------------------------------------------------------------
	float maxGradLen = mix(0.45, 0.85, 1.0 - smoothstep(6.0, 16.0, camDist));
	float gradLen = length(perturbedGradSum);
	if (gradLen > maxGradLen) {
		perturbedGradSum *= maxGradLen / gradLen;
	}
	if (length(perturbedGradSum) > 0.0001) {
		vec3 grad3D = vec3(perturbedGradSum.x, 0.0, perturbedGradSum.y);

		// Subtract the gradient and project out the component parallel to the original normal
		vec3 unnormalizedN = N - (grad3D - N * dot(grad3D, N));

		float lenN = length(unnormalizedN);
		N = unnormalizedN / max(lenN, 0.001);

		// Toksvig roughness filtering for perturbed normals:
		// Converts micro-facet normal variance into specular roughness increase
		float toksvigVariance = (1.0 - clamp(1.0 / max(lenN, 0.001), 0.0, 1.0)) / max(lenN, 0.001);
		roughness = sqrt(clamp(roughness * roughness + toksvigVariance, 0.0, 1.0));
	}

	// float wiggleMask = smoothstep(-0.05, 1.5, roughness);
	// float wiggle = wiggleMask*dot_noise_fbm(worldPos*cascade.frequencies.y, 3, mediumVal);
	// // float wiggle = wiggleMask*dot_noise_fbm(worldPos*(0.5+mCell.regionID)*cascade.frequencies.y, 3, mediumVal);
	// // finalAlbedo = wiggleMask*hueShift(vec4(finalAlbedo, 1.0), wiggle).rgb;
	// finalAlbedo = wiggleMask*hueShift(finalAlbedo, wiggle);

	// finalAlbedo *= 5*mCell.regionID;
	// finalAlbedo.r = mCell.regionID;
	// finalAlbedo *= smoothstep(0, 0.1, mCell.edgeDist);
	// finalAlbedo = vec3(0.5+0.5*(dot_noise_dir(worldPos*0.25, uTime, normalize(cross(vec3(sin(uTime*0.1),1,0), normalize(N))))*0.25), 0, 0);
	// finalAlbedo = vec3(0.5+0.5*(dot_noise(worldPos*0.25, uTime)*0.25), 0, 0);
	// finalAlbedo = worldPos;
	// finalAlbedo = mCellS.barycentric;
	// finalAlbedo = getLocalWind(worldPos, uTimeMs);
	// roughness *= 1.0+dot(N, getLocalWind(worldPos, uTimeMs));


	float grassCoverFade = 0.0;
	applyDistantGrassCover(
		worldPos,
		N,
		inWaterLevel,
		params.weatherBiomeIndex,
		params.biomeTableIndex,
		params.grassMaxExtent,
		params.grassDensityMultiplier,
		macroVal,
		mediumVal,
		microVal,
		clamp(shoreSandWeight + shoreMudWeight + shoreRockWeight, 0.0, 1.0),
		grassCoverCutout,
		finalAlbedo,
		metallic,
		roughness,
		glint,
		grassCoverFade
	);

	// Only apply the wind-sheen proxy where 3D grass blades have faded out
	float windProxyMask = (1.0 - grassCoverFade) * (1.0 - smoothstep(5000.0, 10000.0, effDist));
	if (windProxyMask > 0.001) {
		vec3 wind     = getLocalWind(worldPos, uTimeMs);
		float windVal = length(wind);
		if (windVal > 1e-4) {
			vec3 windDir     = wind / windVal;
			vec3 windTangent = windDir - N * dot(windDir, N);
			float gustLean   = clamp(windVal, 0.0, 1.5) * grassW * windProxyMask;

			if (length(windTangent) > 0.01) {
				N = normalize(N + normalize(windTangent) * (0.22 * gustLean));
			}
			finalAlbedo *= 1.0 + (0.15 * clamp(windVal, 0.0, 1.0)) * windProxyMask;
			roughness    = clamp(roughness - 0.12 * gustLean, 0.25, 0.98);
		}
	}

	float waterDepth = max(0.0, inWaterLevel - worldPos.y);
	if (waterDepth > 0 && (uCameraPosition.y - inWaterLevel) <= 50.0) {
		vec3 caustic = band(-0.1, 0.1, 0.1*waterDepth/4.0, pow(dot_noise_fbm(worldPos+normalize(N*vec3(sin(uTime), 1.0, -cos(uTime))), 3, uTime*0.125),2)) * vec3(10.0) * exp(-waterDepth * 0.135);
		finalAlbedo *= max(vec3(1.0), caustic);
	}

	outPosition = vec4(inPosition, 0.0);
	outNormal   = vec4(normalize(N), 1.0);
	outAlbedo   = vec4(finalAlbedo, inAlbedo.a > 0.0 ? inAlbedo.a : 1.0);
	outMaterial = vec4(metallic, roughness, glint, inMaterial.a);
}
