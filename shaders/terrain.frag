#version 460
#include "bindless.glsl"
#include "common.glsl"
#include "terrain.glsl"
#include "helpers/whittaker.glsl"
#include "helpers/wind.glsl"
#include "helpers/decor_placement.glsl"

#include "lygia/generative/psrdnoise.glsl"
#include "lygia/color/space.glsl"
#include "lygia/color/hueShift.glsl"

layout(location = 0) in vec4  inPosAndWater;
layout(location = 1) in vec4  inNormalAndTree;
layout(location = 2) in vec4  inAlbedo;
layout(location = 3) in vec4  inMaterial;
layout(location = 4) in vec4  inMaterialWeights;      // x=grass, y=rock, z=sand, w=snow
layout(location = 5) in vec4  inWeather;              // x=cloudCoverage, y=precipRate, z=normMoisture, w=aerosol
layout(location = 6) in vec4  inShoreWeights;         // x=shoreSand, y=shoreMud, z=shoreRock, w=shoreBand
layout(location = 7) in vec4  inGrassTopAndDensity;
layout(location = 8) in vec4  inGrassBotAndVar;
layout(location = 9) in vec3  inPrevailingWindAndRidge; // xy=prevailingWind, z=ridgeMap
layout(location = 10) in vec4 inClimateEffects;       // x=fireIntensity, y=burnScar, z=stormFront, w=lightningPropensity

layout(push_constant) uniform TerrainPushConstants {
	uvec4 gridParams; // x = numLODs, y = meshletsPerRow, z = totalMeshlets, w = textureDim
	uint  clipmapIndex;
	uint  minMaxIndex;
	uint  terrainBiomeIndex;
	uint  climateBiomeIndex;
	uint  effectStateIndex;
	uint  weatherStorageIndex;
	uint  foliageBiomeTableIndex;
	float grassDensityMultiplier;
	float grassMaxExtent;
} params;

layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outAlbedo;
layout(location = 3) out vec4 outMaterial;

// Integer hash immune to large planetary worldXZ precision loss
vec4 pebbleHash24(ivec2 p) {
	uvec4 q = uvec4(ivec4(p.x, p.y, p.x * 1597334677, p.y * 3812015801));
	q = (q ^ (q.yxwz >> 16u)) * 2246822519u;
	q = (q ^ (q.zwxy >> 13u)) * 3266489917u;
	q ^= (q >> 16u);
	return vec4(q) * (1.0 / 4294967295.0);
}

// Identical clump noise helpers to foliage.task so underwater meadow/kelp patches align 1:1
float hash2D(ivec2 p, uint salt) {
	return pcg_hash(hashUint(uint(p.x) * 374761393u ^ uint(p.y) * 668265263u ^ salt));
}

float valueNoise2D(vec2 p, uint salt) {
	vec2  i  = floor(p);
	vec2  f  = p - i;
	vec2  u  = f * f * (3.0 - 2.0 * f);
	ivec2 c  = ivec2(i);
	float a  = hash2D(c, salt);
	float b  = hash2D(c + ivec2(1, 0), salt);
	float c0 = hash2D(c + ivec2(0, 1), salt);
	float d  = hash2D(c + ivec2(1, 1), salt);
	return mix(mix(a, b, u.x), mix(c0, d, u.x), u.y);
}

float clusterFbm2D(vec2 worldXZ, float scale, uint salt) {
	return valueNoise2D(worldXZ * scale, salt) * 0.65
	     + valueNoise2D(worldXZ * (scale * 2.17) + vec2(17.3, -9.1), salt ^ 0x9E3779B9u) * 0.35;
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
	vec3  g1;
	float n1    = psrdnoise(vec3(worldXZ.x * 1.8, 11.3, worldXZ.y * 1.8), vec3(0.0), 0.0, g1);
	vec2  grad1 = g1.xz * 1.8;

	// 2. Grass tussocks / forest root mounds (~18cm wavelength)
	vec3  g2;
	float n2    = psrdnoise(vec3(worldXZ.x * 5.5, 27.1, worldXZ.y * 5.5), vec3(0.0), 0.0, g2);
	vec2  grad2 = g2.xz * 5.5;

	float uTussock  = clamp((n2 + 0.35) / 1.05, 0.0, 1.0);
	float tussockH  = uTussock * uTussock * (3.0 - 2.0 * uTussock);
	float dTuss_dn2 = (6.0 * uTussock * (1.0 - uTussock)) / 1.05;

	float trailRidge = 1.0 - smoothstep(0.03, 0.16, abs(n1));
	float dirtPocket = smoothstep(0.56, 0.84, n1 * 0.70 + n2 * 0.30);
	float bareSoil   = clamp(max(trailRidge * 0.85, dirtPocket), 0.0, 1.0);

	float clumpRelief = mix(1.0, 0.25, bareSoil);
	float height      = mix(0.5 + 0.5 * n1, tussockH, 0.65 * clumpRelief);
	vec2  gradXZ      = (0.5 * grad1) * (1.0 - 0.65 * clumpRelief)
	                  + (dTuss_dn2 * grad2) * (0.65 * clumpRelief) * 0.055;

	// 3. Close-up crumbly soil clods & conifer needle-duff micro-grain (< 8.5m)
	float microGrain = 0.5;
	if (fineOctaveFade > 0.01) {
		vec3  g3;
		float n3    = psrdnoise(vec3(worldXZ.x * 23.0, 43.7, worldXZ.y * 23.0), vec3(0.0), 0.0, g3);
		vec2  grad3 = g3.xz * 23.0;

		float clodAmp = mix(0.014, 0.024, bareSoil) * fineOctaveFade;
		height       += n3 * 0.12 * fineOctaveFade;
		gradXZ       += grad3 * clodAmp;
		microGrain    = 0.5 + 0.5 * n3;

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
	float height;
	vec2  gradXZ;
	float mask;
	float cavityAO;
	vec3  mineralSeed;
};

void blendPebbleSmax(inout PebbleSample a, PebbleSample b, float k) {
	float overlap = min(a.mask, b.mask);
	float diff    = b.height - a.height;
	float w       = clamp(0.5 + 0.5 * diff / k, 0.0, 1.0);
	w = mix(step(a.height, b.height), w, overlap);

	float smoothCorr = k * w * (1.0 - w) * overlap;
	a.height      = mix(a.height, b.height, w) + smoothCorr;
	a.gradXZ      = mix(a.gradXZ, b.gradXZ, w);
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
	vec2  uv       = worldXZ * freq;
	ivec2 baseCell = ivec2(floor(uv));
	vec2  f        = fract(uv);

	PebbleSample acc;
	acc.height      = 0.0;
	acc.gradXZ      = vec2(0.0);
	acc.mask        = 0.0;
	acc.cavityAO    = 1.0;
	acc.mineralSeed = vec3(0.5);

	const float eps        = 0.14;
	const float normFactor = 1.0 / (sqrt(1.0 + eps * eps) - eps);

	for (int dy = -1; dy <= 1; ++dy) {
		for (int dx = -1; dx <= 1; ++dx) {
			ivec2 cellOffset = ivec2(dx, dy);
			ivec2 id         = baseCell + cellOffset;
			vec4  r1         = pebbleHash24(id + ivec2(int(seedOffset) * 37, int(seedOffset) * 91));
			if (r1.z > density) {
				continue;
			}

			vec4  r2     = pebbleHash24(id * 3 + ivec2(17, 53));
			vec2  center = vec2(cellOffset) + mix(vec2(0.18), vec2(0.82), r1.xy);
			vec2  d      = f - center;
			float radius = mix(0.24, 0.52, r1.w);
			float aspect = mix(1.0, mix(0.56, 0.92, r2.x), angularity);
			float ang    = r2.y * 6.2831853;
			float ca     = cos(ang);
			float sa     = sin(ang);
			mat2  rot    = mat2(ca, -sa, sa, ca);

			vec2  invAxes = vec2(1.0, 1.0 / aspect) / radius;
			vec2  q       = (rot * d) * invAxes;
			float r2Dist  = dot(q, q);

			if (r2Dist < 1.0) {
				float stoneH = heightScale * mix(0.55, 1.0, r2.z);
				float s      = sqrt(max(0.0, 1.0 - r2Dist) + eps * eps);

				PebbleSample stone;
				stone.height      = stoneH * (s - eps) * normFactor;
				stone.mask        = 1.0 - smoothstep(0.86, 1.0, r2Dist);
				stone.cavityAO    = mix(0.68, 1.0, 1.0 - smoothstep(0.65, 1.0, r2Dist));
				stone.mineralSeed = vec3(r2.w, fract(r1.w * 7.13 + r2.x * 3.71), r1.z / max(density, 1e-4));

				float dh_dr2 = -0.5 * stoneH * normFactor / s;
				vec2  dr2_dd = 2.0 * (transpose(rot) * (q * invAxes));
				stone.gradXZ = freq * dh_dr2 * dr2_dd * stone.mask;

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
		stoneCol = mix(vec3(0.46, 0.44, 0.40), vec3(0.70, 0.67, 0.61), shade);
	} else if (archetype < 0.50) {
		stoneCol = mix(vec3(0.09, 0.10, 0.12), vec3(0.22, 0.23, 0.26), shade);
	} else if (archetype < 0.76) {
		stoneCol = mix(vec3(0.36, 0.24, 0.15), vec3(0.56, 0.40, 0.25), shade);
	} else {
		vec3 granite = mix(vec3(0.27, 0.26, 0.26), vec3(0.43, 0.39, 0.37), shade);
		stoneCol = mix(granite, biomePaletteCol * (0.75 + 0.50 * shade), 0.35);
	}

	stoneCol *= mix(0.88, 1.12, grain * mineralSeed.z);
	float dustCoat = mix(0.26, 0.06, shoreMask);
	return mix(stoneCol, groundAlbedo, dustCoat);
}

PebbleSample samplePebbleField(vec2 worldXZ, float density, float angularity, float fineOctaveFade) {
	PebbleSample field = evalPebbleOctave(worldXZ, 5.5, density * 0.85, 0.62, angularity, 1u);
	PebbleSample med   = evalPebbleOctave(worldXZ, 13.0, min(1.0, density * 1.15), 0.38, angularity, 2u);
	blendPebbleSmax(field, med, 0.045);

	if (fineOctaveFade > 0.01) {
		PebbleSample fine = evalPebbleOctave(worldXZ, 31.0, min(1.0, density * 1.25), 0.18 * fineOctaveFade, angularity, 3u);
		blendPebbleSmax(field, fine, 0.025);
	}
	return field;
}

struct SandSample {
	float height;
	vec2  gradXZ;
	float troughAO;
	float grain;
	float sparkle;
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
	float phase          = dot(worldXZ, rippleDir) * freq + warpVal;
	vec2  gradPhase      = rippleDir * freq + warpGradXZ;
	float warpedPhase    = phase + skew * sin(phase);
	float height         = 0.5 + 0.5 * sin(warpedPhase);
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
	float      warp1 = mediumVal * 2.1 + microVal * 0.55;
	vec2       grad1 = mediumGrad * 2.1 + microGrad * 0.55;
	SandSample sand  = evalSandOctave(worldXZ, rippleDir, 6.2, 0.042, 0.44, warp1, grad1);

	if (fineOctaveFade > 0.01) {
		vec2       orthoDir = vec2(-rippleDir.y, rippleDir.x);
		vec2       subDir   = normalize(mix(rippleDir, orthoDir, 0.28));
		float      warp2    = microVal * 1.6 - mediumVal * 0.7;
		vec2       grad2    = microGrad * 1.6 - mediumGrad * 0.7;
		SandSample fine     = evalSandOctave(worldXZ, subDir, 21.0, 0.014 * fineOctaveFade, 0.30, warp2, grad2);

		sand.height    = mix(sand.height, fine.height, 0.24 * fineOctaveFade);
		sand.gradXZ   += fine.gradXZ;
		sand.troughAO *= mix(1.0, fine.troughAO, 0.5 * fineOctaveFade);

		ivec2 grainCell = ivec2(floor(worldXZ * 135.0));
		vec4  gh        = pebbleHash24(grainCell + ivec2(71, 19));
		sand.grain      = mix(0.5, gh.x, fineOctaveFade);
		sand.sparkle    = step(0.92, gh.y) * (0.4 + 0.6 * gh.z) * fineOctaveFade;
	}
	return sand;
}

struct MudCrackSample {
	float height;
	vec2  gradXZ;
	float crackMask;
	float rimMask;
	float cavityAO;
	float plateTint;
};

MudCrackSample evalMudCrackOctave(
	vec2  worldXZ,
	float freq,
	float crackWidth,
	float curlAmount,
	vec2  warpOffset,
	vec2  warpGradX,
	vec2  warpGradY,
	uint  seedOffset
) {
	vec2  u        = worldXZ * freq + warpOffset;
	ivec2 baseCell = ivec2(floor(u));
	vec2  f        = fract(u);

	float dist1 = 1e6;
	float dist2 = 1e6;
	vec2  r1    = vec2(0.0);
	vec2  r2    = vec2(0.1, 0.0);
	ivec2 id1   = baseCell;

	for (int dy = -1; dy <= 1; ++dy) {
		for (int dx = -1; dx <= 1; ++dx) {
			ivec2 cellOffset = ivec2(dx, dy);
			ivec2 id         = baseCell + cellOffset;
			vec4  h          = pebbleHash24(id + ivec2(int(seedOffset) * 59, int(seedOffset) * 113));
			vec2  site       = vec2(cellOffset) + mix(vec2(0.14), vec2(0.86), h.xy);
			vec2  r          = site - f;
			float d2         = dot(r, r);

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

	vec2  edgeVec = r2 - r1;
	float edgeLen = max(length(edgeVec), 1e-4);
	vec2  edgeDir = edgeVec / edgeLen;
	float dEdge   = max(0.0, dot(0.5 * (r1 + r2), edgeDir));

	vec4  plateHash   = pebbleHash24(id1 * 7 + ivec2(11, 29));
	float w           = crackWidth * mix(0.75, 1.30, plateHash.x);
	float wallT       = clamp(dEdge / max(w, 1e-4), 0.0, 1.0);
	float wallProfile = wallT * wallT * (3.0 - 2.0 * wallT);
	float dWall_dd    = (6.0 * wallT * (1.0 - wallT)) / max(w, 1e-4);

	float rimRiseT = clamp((dEdge - w) / max(w * 2.2, 1e-4), 0.0, 1.0);
	float rimFallT = clamp((dEdge - w * 3.2) / max(w * 5.0, 1e-4), 0.0, 1.0);
	float rimRise  = rimRiseT * rimRiseT * (3.0 - 2.0 * rimRiseT);
	float rimFall  = rimFallT * rimFallT * (3.0 - 2.0 * rimFallT);
	float dRim_dd  = (6.0 * rimRiseT * (1.0 - rimRiseT)) / max(w * 2.2, 1e-4)
	               - (6.0 * rimFallT * (1.0 - rimFallT)) / max(w * 5.0, 1e-4);

	float baseHeight = 0.76;
	float height     = baseHeight * wallProfile + curlAmount * (rimRise - 0.35 * rimFall);
	float dH_dd      = baseHeight * dWall_dd + curlAmount * dRim_dd;
	vec2  gradU      = -dH_dd * edgeDir;

	mat2 J = mat2(
		freq + warpGradX.x, warpGradY.x,
		warpGradX.y,        freq + warpGradY.y
	);

	MudCrackSample outMud;
	outMud.height    = clamp(height, 0.0, 1.0);
	outMud.gradXZ    = gradU * J;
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
	vec2           warp1   = vec2(mediumVal, microVal) * 0.26;
	MudCrackSample primary = evalMudCrackOctave(
		worldXZ, 2.6, mix(0.032, 0.072, severity), mix(0.10, 0.24, severity),
		warp1, mediumGrad * 0.26, microGrad * 0.26, 4u
	);

	if (fineOctaveFade > 0.01) {
		vec2           warp2 = vec2(microVal, -mediumVal) * 0.22;
		MudCrackSample sub   = evalMudCrackOctave(
			worldXZ, 6.8, mix(0.025, 0.050, severity), 0.05 * fineOctaveFade,
			warp2, microGrad * 0.22, -mediumGrad * 0.22, 5u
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

// Expects effectiveGrassGrowth already gated with the exact same climate/biome/depth/slope/ridge
// masks as foliage.task, so ground shading matches 1:1 with where 3D grass spawns.
void applyDistantGrassCover(
	float       camDist,
	float       altAboveGround,
	float       effectiveGrassGrowth,
	vec3        grassTopCol,
	vec3        grassBotCol,
	float       colorVariability,
	float       grassMaxExtent,
	float       macroVal,
	float       mediumVal,
	float       microVal,
	float       grassCoverCutout,
	inout vec3  albedo,
	inout float metallic,
	inout float roughness,
	inout float glint,
	inout float ao,
	out float   outGrassFade
) {
	outGrassFade = 0.0;
	if (effectiveGrassGrowth <= 0.001) {
		return;
	}

	float noiseDensityMod = clamp(0.88 + 0.24 * (macroVal * 0.6 + mediumVal * 0.4), 0.45, 1.20);
	float coverage        = clamp(effectiveGrassGrowth * noiseDensityMod, 0.0, 1.0) * (1.0 - grassCoverCutout);
	if (coverage <= 0.001) {
		return;
	}

	// Fade humus -> distant canopy by 3D camera distance and altitude above the surface so
	// elevated cameras don't project a dark humus ring directly beneath them.
	float maxExt        = max(grassMaxExtent, 1.0);
	float distFade      = 1.0 - smoothstep(maxExt * 0.72, maxExt, camDist);
	float altFade       = 1.0 - smoothstep(min(maxExt * 0.12, 60.0), min(maxExt * 0.35, 160.0), max(0.0, altAboveGround));
	float bladePresence = distFade * altFade;
	outGrassFade        = bladePresence * coverage;

	// 1. Dark humus/thatch base underneath active 3D grass blades (tuftAO goes to outNormal.a)
	vec3  humusBase     = mix(vec3(0.045, 0.038, 0.026), grassBotCol * 0.34, 0.55);
	float tuftAO        = clamp(0.42 + 0.32 * (mediumVal * 0.5 + 0.5) + 0.26 * (microVal * 0.5 + 0.5), 0.30, 1.0);
	vec3  underGrassCol = humusBase;
	float underRough    = mix(0.92, 0.98, coverage);

	// 2. Distant canopy color beyond grassMaxExtent / elevated views
	float meadowMottle    = clamp(macroVal * 0.65 + mediumVal * 0.35, -1.0, 1.0);
	vec3  canopyTop       = clamp(grassTopCol * 0.92 + meadowMottle * (colorVariability * 0.45), 0.0, 1.0);
	vec3  canopyBase      = mix(grassBotCol * 0.78, canopyTop, 0.65);

	float baseLuma        = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
	float terrainRelief   = clamp(baseLuma / 0.5, 0.70, 1.30);
	float detailMod       = mix(1.0, terrainRelief * (0.88 + 0.24 * (macroVal * 0.5 + 0.5)), 0.40);
	vec3  distantGrassCol = canopyBase * detailMod;

	vec3  groundGrass = mix(distantGrassCol, underGrassCol, bladePresence);
	float targetRough = mix(0.86, underRough, bladePresence);
	float grassAO     = mix(1.0, mix(1.0, tuftAO, coverage * 0.85), bladePresence);
	float blendWeight = smoothstep(0.04, 0.48, coverage) * mix(0.88, 0.80, bladePresence);

	albedo    = mix(albedo, groundGrass, blendWeight);
	roughness = mix(roughness, targetRough, blendWeight);
	glint     = mix(glint, 0.0, blendWeight);
	metallic  = mix(metallic, 0.0, blendWeight);
	ao        = mix(ao, grassAO, blendWeight);
}

void main() {
	vec3  inPosition     = inPosAndWater.xyz;
	float inWaterLevel   = inPosAndWater.w;
	vec3  worldPos       = inPosition + getCameraPos();
	vec2  worldXZ        = worldPos.xz;
	float camDist        = length(inPosition);
	float altAboveGround = max(0.0, -inPosition.y);

	vec3  macroN      = normalize(inNormalAndTree.xyz);
	vec3  N           = macroN;
	uint  treeType    = uint(inNormalAndTree.w + 0.5);
	vec3  finalAlbedo = inAlbedo.rgb;
	float metallic    = inMaterial.r;
	float roughness   = inMaterial.g;
	float glint       = inMaterial.b;
	float ao          = 1.0;

	float grassW = inMaterialWeights.x;
	float rockW  = inMaterialWeights.y;
	float sandW  = inMaterialWeights.z;
	float snowW  = inMaterialWeights.w;

	float cloudCoverage = inWeather.x;
	float precipRate    = inWeather.y;
	float moisture      = inWeather.z; // normMoisture from CA (1.0 when submerged)
	float aerosol       = inWeather.w;

	float stormFront      = inClimateEffects.z;
	bool  hasClimate      = (params.climateBiomeIndex > 0u);
	bool  hasWeather      = (params.weatherStorageIndex > 0u || hasClimate);
	bool  hasFoliageTable = (params.foliageBiomeTableIndex > 0u);

	float shoreSandWeight = inShoreWeights.x;
	float shoreMudWeight  = inShoreWeights.y;
	float shoreRockWeight = inShoreWeights.z;
	float shoreBand       = inShoreWeights.w;
	float bareShore       = clamp(shoreSandWeight + shoreMudWeight + shoreRockWeight, 0.0, 1.0);

	float substrate = inMaterial.w;
	float ridgeMap  = inPrevailingWindAndRidge.z;

	vec2  prevailingWind2D = inPrevailingWindAndRidge.xy;
	float pwLen            = length(prevailingWind2D);
	prevailingWind2D       = (pwLen > 1e-4) ? (prevailingWind2D / pwLen) : vec2(1.0, 0.0);

	// Water geometry relative to exact clipmap surface
	float signedWaterDepth = inWaterLevel - worldPos.y; // > 0 submerged, < 0 dry land
	float waterDepth       = max(0.0, signedWaterDepth);
	bool  isSubmerged      = (signedWaterDepth > 0.15);
	bool  isDeepSubmerged  = (signedWaterDepth >= 0.45); // foliage.task terrestrial -> aquatic transition
	float submergeFade     = smoothstep(0.0, 0.25, signedWaterDepth);
	float dryMask          = 1.0 - submergeFade;

	// ------------------------------------------------------------------
	// 0. Per-fragment climate, biome (0..15) & foliage density sync
	// ------------------------------------------------------------------
	float fireIntensity = inClimateEffects.x;
	float burnScar      = inClimateEffects.y;
	float livingVeg     = clamp(grassW, 0.0, 1.0);
	float snowCoverEff  = snowW;
	uint  biomeIdx      = isDeepSubmerged ? BIOME_DEEP_OCEAN : BIOME_TEMPERATE_DECIDUOUS;

	if (hasClimate) {
		ClimateState climate = sampleClimateState(
			params.weatherStorageIndex,
			params.climateBiomeIndex,
			params.effectStateIndex,
			worldXZ
		);
		biomeIdx      = uint(clamp(round(climate.biomeIndex), 0.0, WHITTAKER_MAX_BIOME_INDEX));
		livingVeg     = climate.livingVeg;
		snowCoverEff  = climate.snowCover;
		burnScar      = climate.burnScar;
		fireIntensity = climate.fireIntensity;
	}

	// Identical coarse-CA -> clipmap waterDepth refinement as foliage.task
	bool wasMarine    = (biomeIdx == BIOME_COASTAL_SHORE) || isWhittakerMarineBiome(biomeIdx);
	bool wasSubmerged = isWhittakerSubmergedBiome(biomeIdx);
	if (signedWaterDepth > 0.25 && (!wasSubmerged || biomeIdx == BIOME_DEEP_OCEAN)) {
		if (wasMarine || biomeIdx == BIOME_DEEP_OCEAN) {
			biomeIdx = (signedWaterDepth < 2.2) ? BIOME_SEAGRASS_ESTUARY
			         : (signedWaterDepth < 22.0) ? BIOME_KELP_FOREST
			         : BIOME_DEEP_OCEAN;
		} else {
			biomeIdx = (signedWaterDepth < 4.5) ? BIOME_FRESHWATER_SHALLOWS : BIOME_DEEP_OCEAN;
		}
	} else if (signedWaterDepth < -0.05 && wasSubmerged) {
		biomeIdx = wasMarine ? BIOME_COASTAL_SHORE : BIOME_WETLAND_MARSH;
	}

	bool isMarine     = isWhittakerMarineBiome(biomeIdx);
	bool isShoreBiome = (biomeIdx == BIOME_COASTAL_SHORE);
	bool isWetland    = (biomeIdx == BIOME_WETLAND_MARSH);
	bool isFreshBed   = (biomeIdx == BIOME_FRESHWATER_SHALLOWS);
	bool isSeagrass   = (biomeIdx == BIOME_SEAGRASS_ESTUARY);
	bool isKelp       = (biomeIdx == BIOME_KELP_FOREST);
	bool isDeepOcean  = (biomeIdx == BIOME_DEEP_OCEAN);

	// Per-biome foliage table lookup matching foliage.task rows 0..4
	vec3  grassTopCol      = inGrassTopAndDensity.rgb;
	vec3  grassBotCol      = inGrassBotAndVar.rgb;
	float grassBaseDensity = inGrassTopAndDensity.a;
	float grassColorVar    = inGrassBotAndVar.a;
	float foliageEnabled   = 1.0;
	float seaweedRatio     = 0.0;

	if (hasFoliageTable) {
		vec4 bColorTop    = fetchBiomeTexel(params.foliageBiomeTableIndex, biomeIdx, 0u);
		vec4 bColorBottom = fetchBiomeTexel(params.foliageBiomeTableIndex, biomeIdx, 1u);
		vec4 bHWDF        = fetchBiomeTexel(params.foliageBiomeTableIndex, biomeIdx, 2u); // height, width, density, flowerRatio
		vec4 bCVE         = fetchBiomeTexel(params.foliageBiomeTableIndex, biomeIdx, 4u); // colorVar, enabled, fernRatio, seaweedRatio
		grassTopCol      = bColorTop.rgb;
		grassBotCol      = bColorBottom.rgb;
		grassBaseDensity = bHWDF.z;
		grassColorVar    = bCVE.x;
		foliageEnabled   = bCVE.y;
		seaweedRatio     = bCVE.w;
	}

	// Keep polar pack-ice / frozen lakes white even on submerged biomes
	float surfaceSnow = max(snowW, isSubmerged ? snowCoverEff : 0.0);

	// Shared ridge, slope, climate & water masks (match foliage.task)
	float ridgeSlopeMask = 1.0 - smoothstep(0.70, 0.90, macroN.y);
	float ridgeExposure  = smoothstep(0.25, 0.85, ridgeMap) * ridgeSlopeMask;
	float grassSlopeMask = smoothstep(0.58, 0.76, macroN.y);
	float grassRidgeMask = 1.0 - ridgeExposure * 0.85;
	float landGrassZone  = 1.0 - smoothstep(0.30, 0.50, signedWaterDepth);

	float vegHealth     = smoothstep(0.08, 0.65, livingVeg);
	float aqHealth      = smoothstep(0.05, 0.55, livingVeg);
	float fireMask      = isSubmerged ? 1.0 : (1.0 - smoothstep(0.12, 0.55, max(burnScar, fireIntensity)));
	float grassSnowMask = 1.0 - smoothstep(0.35, 0.85, snowCoverEff);
	float aqSnowMask    = 1.0 - smoothstep(0.30, 0.80, snowCoverEff);

	float biomeEnabled = (foliageEnabled >= 0.5) ? 1.0 : 0.0;
	float effectiveGrassGrowth = clamp(
		biomeEnabled
		* max(grassBaseDensity, 0.0)
		* params.grassDensityMultiplier
		* vegHealth
		* fireMask
		* grassSnowMask
		* grassSlopeMask
		* grassRidgeMask
		* landGrassZone,
		0.0,
		1.0
	);

	// Unified grass weight drives tonal tinting, tussocks, pebble gating, and wind sheen
	float effectiveGrassW = isDeepSubmerged ? 0.0
	                      : (hasClimate ? effectiveGrassGrowth
	                                    : clamp(grassW * fireMask * grassSnowMask * grassRidgeMask * landGrassZone, 0.0, 1.0));
	float landMoisture    = isSubmerged ? 0.0 : moisture;

	vec3  viewDir = -normalize(inPosition);
	float NdotV   = clamp(abs(dot(N, viewDir)), 0.20, 1.0);
	float effDist = camDist / NdotV;

	vec3 warpNoise = cross_noise_fbm(worldPos * 0.00125, 3, 12.0);
	vec3 warpedPos = warpNoise + worldPos;

	NoiseCascade cascade = calculateDynamicLOD(effDist * 0.001, 0.25, 1.550);

	vec3  macroGrad3D, mediumGrad3D, microGrad3D;
	float macroVal  = psrdnoise(warpedPos * cascade.frequencies.x, vec3(0.0), 0.0, macroGrad3D);
	float mediumVal = psrdnoise(warpedPos * cascade.frequencies.y, vec3(0.0), 0.0, mediumGrad3D);
	float microVal  = psrdnoise(warpedPos * cascade.frequencies.z, vec3(0.0), 0.0, microGrad3D);

	vec2 macroGrad  = macroGrad3D.xz  * cascade.frequencies.x;
	vec2 mediumGrad = mediumGrad3D.xz * cascade.frequencies.y;
	vec2 microGrad  = microGrad3D.xz  * cascade.frequencies.z;

	float wMacro  = cascade.weights.x;
	float wMedium = cascade.weights.y;
	float wMicro  = cascade.weights.z;

	vec2  perturbedGradSum = vec2(0.0);
	float strataGradY      = 0.0;

	// ------------------------------------------------------------------
	// 0b. Shoreline & aquatic biome substrate coloring (biomes 10..15)
	// ------------------------------------------------------------------
	float iceClear = 1.0 - smoothstep(0.25, 0.70, surfaceSnow);
	if (isShoreBiome && iceClear > 0.01) {
		float flatBeach = smoothstep(0.72, 0.90, macroN.y);
		vec3  beachCol  = mix(vec3(0.32, 0.31, 0.29), vec3(0.56, 0.50, 0.38), flatBeach);
		finalAlbedo = mix(finalAlbedo, beachCol, 0.55 * iceClear * (1.0 - effectiveGrassW * 0.65));
		roughness   = mix(roughness, mix(0.84, 0.78, flatBeach), 0.50 * iceClear);
	} else if (isWetland && iceClear > 0.01) {
		float puddleMask = smoothstep(-0.08, -0.32, macroVal * 0.55 + mediumVal * 0.45)
		                 * smoothstep(0.80, 0.95, macroN.y) * dryMask;
		vec3  peatCol    = mix(vec3(0.11, 0.12, 0.07), vec3(0.16, 0.14, 0.09), 0.5 + 0.5 * mediumVal);
		finalAlbedo = mix(finalAlbedo, peatCol, 0.62 * iceClear * (1.0 - effectiveGrassW * 0.35));
		roughness   = mix(roughness, 0.34, 0.60 * iceClear);
		if (puddleMask > 0.01) {
			finalAlbedo *= mix(1.0, 0.58, puddleMask * 0.7);
			roughness    = mix(roughness, 0.09, puddleMask * 0.85);
			glint        = mix(glint, 0.72, puddleMask * 0.80);
		}
	} else if (isFreshBed && iceClear > 0.01) {
		vec3 siltCol = mix(vec3(0.09, 0.10, 0.07), vec3(0.18, 0.16, 0.11), 0.5 + 0.5 * macroVal);
		finalAlbedo = mix(finalAlbedo, siltCol, 0.72 * iceClear);
		roughness   = mix(roughness, 0.52, 0.60 * iceClear);
	} else if (isSeagrass && iceClear > 0.01) {
		vec3 shelfSand = mix(vec3(0.24, 0.25, 0.20), vec3(0.38, 0.35, 0.26), 0.5 + 0.5 * mediumVal);
		finalAlbedo = mix(finalAlbedo, shelfSand, 0.72 * iceClear);
		roughness   = mix(roughness, 0.58, 0.55 * iceClear);
	} else if (isKelp && iceClear > 0.01) {
		vec3 reefBase = mix(vec3(0.07, 0.09, 0.08), vec3(0.14, 0.16, 0.12), 0.5 + 0.5 * macroVal);
		finalAlbedo = mix(finalAlbedo, reefBase, 0.76 * iceClear);
		roughness   = mix(roughness, 0.62, 0.50 * iceClear);
	} else if (isDeepOcean && iceClear > 0.01) {
		vec3 abyssCol = mix(vec3(0.032, 0.048, 0.068), vec3(0.058, 0.076, 0.096), 0.5 + 0.5 * macroVal);
		finalAlbedo = mix(finalAlbedo, abyssCol, 0.85 * iceClear);
		roughness   = mix(roughness, 0.65, 0.55 * iceClear);
	}

	// ------------------------------------------------------------------
	// 1. High-frequency tonal & normal detail across tiers
	// ------------------------------------------------------------------
	if (effectiveGrassW > 0.01) {
		// Tint toward the active biome's palette instead of hardcoded neon green
		vec3 biomeTint = mix(finalAlbedo, grassTopCol, smoothstep(0.30, 0.78, landMoisture) * 0.35);
		finalAlbedo = mix(finalAlbedo, biomeTint, effectiveGrassW * 0.48);
		roughness   = mix(roughness, clamp(roughness + 0.08 * (mediumVal * wMedium + microVal * wMicro), 0.25, 0.95), effectiveGrassW * 0.5);
		perturbedGradSum += (macroGrad * wMacro + mediumGrad * wMedium + microGrad * wMicro) * (0.18 * effectiveGrassW);
	}

	if (rockW > 0.01 && landMoisture > 0.20 && !isDeepOcean && (wMedium > 0.001 || wMacro > 0.001)) {
		float ledgeFactor = smoothstep(0.25, 0.75, N.y);
		float mossAmount  = rockW * ledgeFactor * smoothstep(0.25, 0.65, landMoisture) * smoothstep(-0.3, 0.4, mediumVal) * (wMedium * 0.7 + wMacro * 0.3) * dryMask;
		vec3  mossColor   = mix(finalAlbedo * 0.85, vec3(0.10, 0.46, 0.12), landMoisture * 0.7);
		finalAlbedo = mix(finalAlbedo, mossColor, mossAmount * 0.75);
		roughness   = mix(roughness, 0.85, mossAmount * 0.5);
		perturbedGradSum += mediumGrad * (0.15 * mossAmount * wMedium);
	}

	if (wMacro > 0.001) {
		if (rockW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (0.8 + 0.35 * smoothstep(-0.5, 0.5, macroVal)), rockW * wMacro * 0.35);
			perturbedGradSum += macroGrad * 0.35 * rockW * wMacro;
		}
		if (effectiveGrassW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (0.9 + 0.2 * macroVal), effectiveGrassW * wMacro * 0.35);
		}
	}
	if (wMedium > 0.001) {
		if (effectiveGrassW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.15 * mediumVal), effectiveGrassW * wMedium * 0.45);
			perturbedGradSum += mediumGrad * 0.22 * effectiveGrassW * wMedium;
		}
		if (rockW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (0.75 + 0.25 * smoothstep(-0.5, 0.5, mediumVal)), rockW * wMedium * 0.45);
			perturbedGradSum += mediumGrad * 0.35 * rockW * wMedium;
		}
		if (sandW > 0.001 || isShoreBiome || isSeagrass) {
			float sW = max(sandW, max(float(isShoreBiome) * 0.5, float(isSeagrass) * 0.6));
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.08 * mediumVal), sW * wMedium * 0.45);
			perturbedGradSum += mediumGrad * 0.15 * sW * wMedium;
		}
	}
	if (wMicro > 0.001) {
		if (effectiveGrassW > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.1 * microVal), effectiveGrassW * wMicro);
			roughness   = mix(roughness, clamp(roughness + 0.1 * microVal, 0.4, 0.95), effectiveGrassW * wMicro);
			perturbedGradSum += microGrad * 0.25 * effectiveGrassW * wMicro;
		}
		if (rockW > 0.001) {
			perturbedGradSum += microGrad * 0.25 * rockW * wMicro;
		}
		if (sandW > 0.001 || isShoreBiome) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.05 * microVal), max(sandW, float(isShoreBiome) * 0.5) * wMicro);
		}
		if (surfaceSnow > 0.001) {
			finalAlbedo = mix(finalAlbedo, finalAlbedo * (1.0 + 0.05 * microVal), surfaceSnow * wMicro);
			glint       = mix(glint, clamp(glint + 0.3 * step(0.7, microVal), 0.0, 1.0), surfaceSnow * wMicro * dryMask);
		}
	}

	// 2. Direct precipitation wetness (dry land above water only, masked off snow)
	if (hasWeather && dryMask > 0.01) {
		float rainFactor = clamp(precipRate * 1.35 + stormFront * smoothstep(0.45, 0.85, landMoisture) * 0.35, 0.0, 1.0) * dryMask;
		if (rainFactor > 0.01) {
			finalAlbedo *= mix(1.0, 0.62, rainFactor * (1.0 - surfaceSnow));
			roughness    = mix(roughness, 0.07, rainFactor * 0.85);
			glint        = mix(glint, 0.95, rainFactor * 0.88);
		}
	}

	// 2b. Wildfire burn scars (dry land only)
	float effectiveBurnScar = 0.0;
	if (!isSubmerged && (burnScar > 0.01 || fireIntensity > 0.01)) {
		float scarEdgeNoise = macroVal * 0.22 + mediumVal * 0.12;
		effectiveBurnScar = smoothstep(0.12, 0.55, max(burnScar, fireIntensity * 0.85) + scarEdgeNoise);

		if (effectiveBurnScar > 0.005) {
			float ashSpeckle = smoothstep(0.35, 0.85, microVal);
			vec3  charCol    = mix(vec3(0.028, 0.026, 0.025), vec3(0.14, 0.135, 0.13), ashSpeckle * 0.45);

			effectiveGrassW *= (1.0 - effectiveBurnScar);
			finalAlbedo      = mix(finalAlbedo, charCol, effectiveBurnScar * 0.92 * (1.0 - surfaceSnow * 0.7));
			roughness        = mix(roughness, 0.96, effectiveBurnScar);
			glint            = mix(glint, 0.0, effectiveBurnScar);
		}
	}

	// ------------------------------------------------------------------
	// 3. Close-range procedural substrate micro-detail (< 22m)
	// ------------------------------------------------------------------
	float microDetailFade  = 1.0 - smoothstep(10.0, 22.0, camDist);
	float grassCoverCutout = 0.0;
	float heightAboveH2O   = worldPos.y - inWaterLevel;
	float shoreWetness     = 0.0;

	if (shoreBand > 0.001 || abs(heightAboveH2O) < 0.75) {
		float swashJitter = mediumVal * 0.12 + microVal * 0.05;
		float swashMask   = max(bareShore, float(isShoreBiome || isWetland));
		shoreWetness = swashMask
		             * smoothstep(-0.65, -0.05, heightAboveH2O + swashJitter)
		             * (1.0 - smoothstep(0.12, 0.52, heightAboveH2O + swashJitter));
	}

	if (microDetailFade > 0.001 && !isDeepOcean) {
		float flatMask    = smoothstep(0.60, 0.86, macroN.y);
		float baseSurface = flatMask * (1.0 - smoothstep(0.15, 0.55, surfaceSnow)) * microDetailFade;
		float fineFade    = 1.0 - smoothstep(3.5, 8.5, camDist);
		float paraFade    = 1.0 - smoothstep(6.0, 13.0, camDist);
		vec2  offsetDir   = viewDir.xz / (max(viewDir.y, 0.0) + 0.45);

		// A. Sand ripples (dry sand/beaches + damped current ripples on shallow marine/riverbeds)
		float rawSandW     = max(max(sandW, shoreSandWeight), max(float(isShoreBiome) * 0.65, float(isSeagrass) * 0.70));
		float sandCoverage = clamp(rawSandW * baseSurface * (1.0 - effectiveGrassW * 0.70), 0.0, 1.0);
		if (sandCoverage > 0.005) {
			vec2  shoreNormalXZ = (length(macroN.xz) > 1e-3) ? normalize(macroN.xz) : prevailingWind2D;
			float shoreDirBlend = max(shoreSandWeight, float(isShoreBiome) * 0.75);
			vec2  mixDir        = mix(prevailingWind2D, shoreNormalXZ, shoreDirBlend);
			float mixLen        = length(mixDir);
			vec2  rippleDir     = (mixLen > 1e-4) ? (mixDir / mixLen) : vec2(1.0, 0.0);

			SandSample sand = sampleSandField(worldXZ, rippleDir, fineFade, mediumVal, microVal, mediumGrad, microGrad);
			if (paraFade > 0.001) {
				vec2 shiftedSand = worldXZ - offsetDir * (1.0 - sand.height) * (0.018 * paraFade * sandCoverage * (1.0 - shoreWetness * 0.7) * mix(0.45, 1.0, dryMask));
				sand = sampleSandField(shiftedSand, rippleDir, fineFade, mediumVal, microVal, mediumGrad, microGrad);
			}

			float rippleRelief = mix(1.0, 0.25, shoreWetness) * mix(0.45, 1.0, dryMask);
			vec3  sandBase     = mix(finalAlbedo, vec3(0.60, 0.52, 0.39), 0.30 * dryMask);
			vec3  sandAlbedo   = sandBase * mix(0.90, 1.10, sand.grain);

			finalAlbedo = mix(finalAlbedo, sandAlbedo, sandCoverage);
			ao          = mix(ao, mix(1.0, sand.troughAO, rippleRelief), sandCoverage);
			roughness   = mix(roughness, 0.84, sandCoverage * (1.0 - shoreWetness) * dryMask);
			glint       = mix(glint, max(glint, sand.sparkle * 0.65), sandCoverage * (1.0 - shoreWetness) * dryMask);
			perturbedGradSum += sand.gradXZ * (0.48 * sandCoverage * rippleRelief);
		}

		// B. Cracked mud (barren dry clay flats & dry banks; never underwater or in marshes)
		float mudCrackMask = 0.0;
		float mudCoverage  = 0.0;
		if (!isSubmerged && !isWetland) {
			float dryClayBand = smoothstep(0.04, 0.16, landMoisture) * (1.0 - smoothstep(0.32, 0.52, landMoisture));
			float barrenMask  = (1.0 - smoothstep(0.15, 0.55, effectiveGrassW))
			                  * (1.0 - smoothstep(0.45, 0.85, rockW))
			                  * (1.0 - smoothstep(0.55, 0.90, sandW));
			float inlandMud   = dryClayBand * barrenMask;
			mudCoverage = clamp(max(inlandMud, shoreMudWeight * (1.0 - effectiveGrassW * 0.65)) * baseSurface * dryMask, 0.0, 1.0);

			if (mudCoverage > 0.005) {
				float bankDryness = mix(1.0, smoothstep(0.25, 1.6, heightAboveH2O), shoreMudWeight);
				float desiccation = clamp((1.0 - smoothstep(0.10, 0.42, landMoisture)) * bankDryness, 0.12, 1.0);

				MudCrackSample mud = sampleMudCrackField(worldXZ, desiccation, fineFade, mediumVal, microVal, mediumGrad, microGrad);
				if (paraFade > 0.001) {
					vec2 shiftedMudXZ = worldXZ - offsetDir * (1.0 - mud.height) * (0.038 * paraFade * mudCoverage * bankDryness);
					mud = sampleMudCrackField(shiftedMudXZ, desiccation, fineFade, mediumVal, microVal, mediumGrad, microGrad);
				}

				float crackStrength = mud.crackMask * bankDryness;
				mudCrackMask = crackStrength * mudCoverage;

				vec3 clayBase  = mix(finalAlbedo, vec3(0.32, 0.26, 0.20), 0.35);
				vec3 driedCap  = clayBase * mix(0.94, 1.16, mud.plateTint) + vec3(0.035, 0.030, 0.022) * mud.rimMask * bankDryness;
				vec3 mudAlbedo = mix(driedCap, clayBase * 0.30, crackStrength);

				finalAlbedo = mix(finalAlbedo, mudAlbedo, mudCoverage);
				ao          = mix(ao, mix(1.0, mud.cavityAO, bankDryness), mudCoverage);
				roughness   = mix(roughness, mix(0.92, 0.68, crackStrength * smoothstep(0.12, 0.38, landMoisture)), mudCoverage);

				if (hasWeather && precipRate > 0.05) {
					float puddlePool = mudCrackMask * smoothstep(0.05, 0.55, precipRate);
					finalAlbedo *= mix(1.0, 0.62, puddlePool);
					roughness    = mix(roughness, 0.06, puddlePool * 0.90);
					glint        = mix(glint, 0.95, puddlePool * 0.90);
				}
				perturbedGradSum += mud.gradXZ * (0.55 * mudCoverage * bankDryness);
			}
		}

		// C. Grassland & forest floor (dry land & wetland edges only)
		float vegCoverage = isSubmerged ? 0.0 : clamp(effectiveGrassW * baseSurface, 0.0, 1.0);
		float vegBareMask = 0.0;
		float vegMossMask = 0.0;

		if (vegCoverage > 0.005) {
			float coniferW     = (treeType == 0u) ? 1.0 : 0.0;
			float savannaW     = (treeType == 3u) ? 1.0 : 0.0;
			float forestWeight = clamp(smoothstep(0.22, 0.68, landMoisture) * (1.0 - savannaW * 0.75) * (isWetland ? 0.45 : 1.0), 0.0, 1.0);

			VegGroundSample veg = evalVegetatedGroundField(worldXZ, landMoisture, forestWeight, coniferW, fineFade);
			if (paraFade > 0.001) {
				vec2 shiftedVeg = worldXZ - offsetDir * (1.0 - veg.height) * (0.026 * paraFade * vegCoverage);
				veg = evalVegetatedGroundField(shiftedVeg, landMoisture, forestWeight, coniferW, fineFade);
			}

			// Suppress dry hiking-trail dirt cutouts inside saturated wetlands
			vegBareMask = veg.bareSoilMask * vegCoverage * (isWetland ? 0.18 : 1.0);
			vegMossMask = veg.mossMask * vegCoverage;

			vec3  soilSubstrate = mix(vec3(0.16, 0.12, 0.08), vec3(0.21, 0.13, 0.07), forestWeight * coniferW) * mix(0.84, 1.18, veg.microGrain);
			vec3  mossCol       = mix(vec3(0.08, 0.24, 0.06), vec3(0.14, 0.34, 0.09), veg.microGrain);
			float soilBlend     = clamp(vegBareMask * 0.85 + forestWeight * 0.35 * vegCoverage, 0.0, 1.0);

			finalAlbedo = mix(finalAlbedo, soilSubstrate, soilBlend);
			finalAlbedo = mix(finalAlbedo, mossCol, vegMossMask * 0.65);
			ao         *= mix(1.0, veg.cavityAO, vegCoverage);
			roughness   = mix(roughness, isWetland ? 0.42 : 0.94, soilBlend * 0.75);
			roughness   = mix(roughness, 0.88, vegMossMask * 0.50);

			perturbedGradSum += veg.gradXZ * (0.45 * vegCoverage);
			// Keep bare-trail cutouts subtle under dense active 3D grass so soil doesn't pop underneath thick blades
			grassCoverCutout  = max(grassCoverCutout, vegBareMask * mix(0.75, 0.28, effectiveGrassW));
		}

		// D. Multi-mineral pebbles (shorelines, river/kelp cobbles, dry arid flats, talus scree)
		float slopeSurface    = smoothstep(0.38, 0.72, macroN.y) * (1.0 - smoothstep(0.15, 0.55, surfaceSnow)) * microDetailFade;
		float talusApron      = smoothstep(0.05, 0.65, substrate)
		                      * smoothstep(0.42, 0.72, macroN.y)
		                      * (1.0 - smoothstep(0.75, 0.92, macroN.y));
		float shorePebbleMask = max(shoreRockWeight, shoreSandWeight * 0.28) * baseSurface;
		float aquaticCobble   = (isFreshBed ? 0.42 : (isKelp ? 0.58 : (isShoreBiome ? 0.38 : 0.0))) * baseSurface;
		float nonGrassW       = 1.0 - effectiveGrassW;
		float dryAridMask     = (1.0 - smoothstep(0.08, 0.55, landMoisture)) * max(rockW, sandW) * nonGrassW * dryMask;
		float notFlat         = 1.0 - smoothstep(0.75, 0.92, macroN.y);
		float screeMask       = mix(0.35, 1.0, talusApron) * smoothstep(0.42, 0.82, macroN.y) * notFlat * slopeSurface * dryMask;
		float patchClump      = smoothstep(-0.35, 0.45, macroVal * 0.6 + mediumVal * 0.4);
		float vegBareT        = smoothstep(0.25, 0.90, vegBareMask);
		float vegPebbleMask   = mix(0.0, 0.58, vegBareT) * (1.0 - effectiveGrassW * 0.85) * dryMask;

		float pebbleCoverage = clamp(
			max(max(max(max(shorePebbleMask, aquaticCobble), dryAridMask), screeMask) * (0.35 + 0.65 * patchClump), vegPebbleMask),
			0.0, 1.0
		) * mix(1.0 - mudCoverage * 0.85, 0.55, mudCrackMask);

		if (pebbleCoverage > 0.005) {
			float roundedWet = max(shoreBand, float(isFreshBed || isKelp || isShoreBiome));
			float angularity = clamp(mix(0.85, 0.14, roundedWet) * (0.5 + 0.5 * rockW), 0.1, 1.0);
			PebbleSample peb = samplePebbleField(worldXZ, pebbleCoverage, angularity, fineFade);
			if (paraFade > 0.001) {
				vec2 shiftedXZ = worldXZ - offsetDir * (1.0 - clamp(peb.height, 0.0, 1.0)) * (0.032 * paraFade * pebbleCoverage);
				peb = samplePebbleField(shiftedXZ, pebbleCoverage, angularity, fineFade);
			}

			float stoneBlend  = peb.mask * pebbleCoverage;
			vec3  stoneAlbedo = evalPebbleMineralAlbedo(peb.mineralSeed, finalAlbedo, inAlbedo.rgb, roundedWet, microVal);

			if (vegCoverage > 0.01) {
				float soilRim   = 1.0 - smoothstep(0.15, 0.55, peb.height);
				float stoneMoss = vegMossMask * smoothstep(0.30, 0.75, peb.height) * step(0.35, peb.mineralSeed.z);
				stoneAlbedo     = mix(stoneAlbedo, finalAlbedo * 0.72, soilRim * vegCoverage * 0.55);
				stoneAlbedo     = mix(stoneAlbedo, vec3(0.09, 0.25, 0.06), stoneMoss * 0.70);
			}

			float gapAO = mix(0.72, 1.0, peb.mask) * peb.cavityAO;
			finalAlbedo = mix(finalAlbedo, stoneAlbedo, stoneBlend);
			ao         *= mix(1.0, gapAO, pebbleCoverage);
			roughness   = mix(roughness, mix(0.84, 0.40, roundedWet * (1.0 - angularity * 0.5)), stoneBlend);
			glint       = mix(glint, 0.24 * (1.0 - angularity), stoneBlend * step(0.76, peb.mineralSeed.y) * (1.0 - vegCoverage * 0.7) * dryMask);

			perturbedGradSum += peb.gradXZ * (0.42 * pebbleCoverage);
			grassCoverCutout  = max(grassCoverCutout, stoneBlend * mix(0.85, 0.25, effectiveGrassW));
		}
	}

	if (shoreWetness > 0.001) {
		finalAlbedo *= mix(1.0, 0.56, shoreWetness);
		roughness    = mix(roughness, 0.10, shoreWetness * 0.88);
		glint        = mix(glint, 0.88, shoreWetness * 0.85);
	}

	// ------------------------------------------------------------------
	// 4. Unified terrestrial grass cover & aquatic meadow/kelp patches
	// ------------------------------------------------------------------
	grassCoverCutout = max(grassCoverCutout, effectiveBurnScar * 0.95);
	float grassCoverFade = 0.0;

	if (!isDeepSubmerged) {
		applyDistantGrassCover(
			camDist,
			altAboveGround,
			effectiveGrassGrowth,
			grassTopCol,
			grassBotCol,
			grassColorVar,
			params.grassMaxExtent,
			macroVal,
			mediumVal,
			microVal,
			grassCoverCutout,
			finalAlbedo,
			metallic,
			roughness,
			glint,
			ao,
			grassCoverFade
		);
	} else if (waterDepth <= 28.0 && iceClear > 0.01) {
		// Exact same clump field & depth falloff as foliage.task underwater eelgrass/kelp
		float aqNoise     = clusterFbm2D(worldXZ, 0.040, 0x5F2C17u);
		float aqClump     = smoothstep(0.36, 0.78, aqNoise);
		float aqDepthFade = (waterDepth < 2.2) ? 0.58 : mix(0.45, 0.08, smoothstep(2.2, 24.0, waterDepth));
		float seaMod      = max(seaweedRatio, 0.0) * (isMarine ? 1.0 : 0.65);
		float aqCoverage  = clamp(
			biomeEnabled * params.grassDensityMultiplier * seaMod * aqHealth * aqSnowMask * grassSlopeMask * aqClump * aqDepthFade * 1.85,
			0.0,
			1.0
		) * iceClear;

		if (aqCoverage > 0.01) {
			float aqAltFade       = 1.0 - smoothstep(42.0, 112.0, altAboveGround);
			float aqBladePresence = (1.0 - smoothstep(140.0, 280.0, camDist)) * aqAltFade;
			vec3  aqBedCol        = mix(grassBotCol * 0.65, grassTopCol * 0.78, 0.45);
			vec3  aqUnderCol      = grassBotCol * 0.42;
			vec3  aqCol           = mix(aqBedCol, aqUnderCol, aqBladePresence * 0.55);
			finalAlbedo = mix(finalAlbedo, aqCol, aqCoverage * 0.78);
			roughness   = mix(roughness, 0.58, aqCoverage * 0.55);
		}
	}

	// Distant forest canopy proxy (aligned with CanopyProxyRenderNode fadeout; dry land only)
	float farTreeFade = smoothstep(1200.0, 1800.0, camDist);
	if (!isSubmerged && !isWhittakerSubmergedBiome(biomeIdx) && farTreeFade > 0.02 && effectiveGrassW > 0.01) {
		float treeMask         = smoothstep(0.32, 0.68, FbmGrove2D(worldPos.xz));
		float effectiveDensity = mix(0.15, 1.35, treeMask);
		float biomeTreeScale   = isShoreBiome ? 0.15 : (isWetland ? 0.55 : 1.0);
		float forestDensity    = smoothstep(0.22, 0.68, landMoisture) * effectiveDensity * biomeTreeScale
		                       * vegHealth * fireMask * (1.0 - smoothstep(0.45, 0.85, snowCoverEff)) * (1.0 - ridgeExposure * 0.9);
		vec3  leafColor        = vec3(0.18, 0.48, 0.14);

		if (treeType == 3u) {
			forestDensity = smoothstep(0.10, 0.35, landMoisture) * 0.4 * effectiveDensity * biomeTreeScale * vegHealth * fireMask;
			leafColor     = vec3(0.22, 0.45, 0.24);
		} else if (treeType == 2u) {
			forestDensity = smoothstep(0.30, 0.80, landMoisture) * effectiveDensity * biomeTreeScale * vegHealth * fireMask;
			leafColor     = vec3(0.15, 0.55, 0.20);
		} else if (treeType == 0u) {
			forestDensity = smoothstep(0.20, 0.65, landMoisture) * effectiveDensity * biomeTreeScale * vegHealth * fireMask * (1.0 - smoothstep(0.55, 0.90, snowCoverEff));
			leafColor     = vec3(0.08, 0.30, 0.12);
		}

		if (forestDensity > 0.01) {
			float proxyAmount  = effectiveGrassW * smoothstep(0.58, 0.78, macroN.y) * forestDensity * farTreeFade;
			float macroScale   = (treeType == 0u) ? 0.65 : ((treeType == 3u) ? 0.0 : 0.48);
			vec2  forestGrad   = macroGrad * (macroScale * wMacro) + mediumGrad * (0.35 * wMedium) + microGrad * (0.20 * wMicro);
			float crownCrevice = smoothstep(-0.4, 0.4, macroVal * 0.65 + mediumVal * 0.35);
			vec3  canopyColor  = mix(leafColor * 0.55, leafColor * 1.15, crownCrevice);

			perturbedGradSum += forestGrad * proxyAmount;
			finalAlbedo       = mix(finalAlbedo, canopyColor, proxyAmount * 0.70);
			roughness         = mix(roughness, clamp(roughness + 0.22, 0.75, 0.95), proxyAmount);
		}
	}

	// Wind sheen strictly on vegetated dry land outside active 3D blade radius
	float windProxyMask = dryMask * (1.0 - grassCoverFade) * (1.0 - surfaceSnow * 0.8) * effectiveGrassW * (1.0 - smoothstep(1000.0, 40000.0, camDist));
	if (windProxyMask > 0.001) {
		vec3  wind    = getLocalWind(worldPos, uTimeMs);
		float windVal = length(wind);
		if (windVal > 1e-4) {
			vec3  windDir     = wind / windVal;
			vec3  windTangent = windDir - N * dot(windDir, N);
			float gustLean    = clamp(windVal, 0.0, 1.5) * windProxyMask;

			if (length(windTangent) > 0.01) {
				N = normalize(N + normalize(windTangent) * (0.22 * gustLean));
			}
			finalAlbedo *= 1.0 + (0.08 * clamp(windVal, 0.0, 1.0)) * windProxyMask;
			roughness    = clamp(roughness - 0.12 * gustLean, 0.25, 0.98);
		}
	}

	float valleyAO = mix(0.42, 1.0, smoothstep(-0.85, 0.20, substrate));
	ao *= mix(valleyAO, mix(0.68, 1.0, valleyAO), submergeFade);

	rockW = clamp(rockW + ridgeExposure * 0.65, 0.0, 1.0);

	// Keep snow in concave chutes while exposing dark wind-scoured rock crests
	float couloirMask = 1.0 - smoothstep(-0.65, 0.15, substrate);
	snowW = clamp(surfaceSnow * mix(1.15, 0.25, ridgeExposure) + surfaceSnow * couloirMask * 0.35, 0.0, 1.0);
	finalAlbedo = mix(finalAlbedo, vec3(0.44, 0.42, 0.39), ridgeExposure * (1.0 - snowW) * 0.45 * dryMask);

	float cliffMask = rockW * (1.0 - smoothstep(0.35, 0.78, macroN.y));
	if (cliffMask > 0.01) {
		float strataPhase = (worldPos.y + warpNoise.y * 35.0) * 0.16;
		float strataBand  = sin(strataPhase) * 0.5 + 0.5 * sin(strataPhase * 2.7 + 1.1);
		finalAlbedo *= mix(1.0, 0.82 + 0.28 * strataBand, cliffMask * 0.65);
		strataGradY += cos(strataPhase) * 0.12 * cliffMask * (wMacro + wMedium);
	}

	// 5b. Active wildfire front emission (dry land only)
	if (!isSubmerged && fireIntensity > 0.01) {
		float frontEdge    = smoothstep(0.05, 0.60, fireIntensity + macroVal * 0.18 + mediumVal * 0.10);
		float flicker      = dot_noise_fbm(vec3(worldXZ * 0.08, uTime * 1.4), 2, 0.0) * 0.5 + 0.5;
		float emberCells   = smoothstep(0.42, 0.88, flicker * 0.7 + (microVal * 0.5 + 0.5) * 0.3);
		float glowStrength = frontEdge * emberCells * fireIntensity;

		if (glowStrength > 0.005) {
			vec3 flameCol = mix(vec3(3.5, 0.35, 0.03), vec3(16.0, 4.2, 0.55), emberCells);
			finalAlbedo  += flameCol * glowStrength;
			roughness     = mix(roughness, 1.0, clamp(glowStrength, 0.0, 1.0));
		}
	}

	// 6. Toksvig roughness filtering & normal perturbation (strata perturbs world Y)
	float maxGradLen = mix(0.45, 0.85, 1.0 - smoothstep(6.0, 16.0, camDist));
	vec3  grad3D     = vec3(perturbedGradSum.x, strataGradY, perturbedGradSum.y);
	float gradLen    = length(grad3D);
	if (gradLen > maxGradLen) {
		grad3D *= maxGradLen / gradLen;
	}
	if (gradLen > 0.0001) {
		vec3  unnormalizedN = N - (grad3D - N * dot(grad3D, N));
		float lenN          = length(unnormalizedN);
		N                   = unnormalizedN / max(lenN, 0.001);

		float toksvigVariance = (1.0 - clamp(1.0 / max(lenN, 0.001), 0.0, 1.0)) / max(lenN, 0.001);
		roughness = sqrt(clamp(roughness * roughness + toksvigVariance, 0.0, 1.0));
	}

	// 7. Shallow underwater caustics (skip beyond attenuation range)
	if (waterDepth > 0.0 && waterDepth < 24.0 && (getCameraPos().y - inWaterLevel) <= 50.0) {
		uint cell;
		vec3 offset;
		camRelToWorldCell(inPosition, cell, offset);

		float cNoise  = dot_noise_fbm(camRelToWorldPos(offset) + normalize(N * vec3(sin(uTime), 1.0, -cos(uTime))), 3, uTime * 0.125);
		vec3  caustic = band(-0.1, 0.1, 0.1 * waterDepth / 4.0, cNoise * cNoise) * vec3(10.0) * exp(-waterDepth * 0.135);
		finalAlbedo *= max(vec3(1.0), caustic);
	}

	outPosition = vec4(inPosition, 0.0);
	outNormal   = vec4(normalize(N), clamp(ao, 0.0, 1.0));
	outAlbedo   = vec4(finalAlbedo, inAlbedo.a > 0.0 ? inAlbedo.a : 1.0);
	outMaterial = vec4(metallic, roughness, glint, inMaterial.a);
}
