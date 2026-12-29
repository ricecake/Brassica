#version 460
#include "bindless.glsl"
#include "common.glsl"
#include "clustered_lighting.glsl"
#include "atmosphere/common.glsl"
#include "helpers/climate_sample.glsl"

layout(location = 0) in vec3  inWorldPos;
layout(location = 1) in vec3  inNormal;
layout(location = 2) in float inWaveCrest;
layout(location = 3) in vec3  inIceSnowSurf; // x = iceFactor, y = iceSnowCover, z = waterBaseHeight

layout(location = 0) out vec4 outColor;

layout(push_constant) uniform WaterPushConstants {
	uvec4 gridParams;
	vec3  waterColor;
	float waterLevel;
	uint  gPositionIndex;
	uint  gAlbedoIndex;
	uint  gNormalIndex;
	uint  sceneColorIndex;
	uint  minMaxIndex;
	uint  gMaterialIndex;
	uint  skyViewIndex;
	uint  cpuLightsIndex;
	uint  gpuLightsIndex;
	uint  terrainBiomeIndex;
	uint  weatherStorageIndex;
	uint  climateBiomeIndex;
	uint  effectStateIndex;
} params;

vec2 hash22(vec2 p) {
	vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.xx + p3.yz) * p3.zy);
}

// Analytical micro-capillary ripple normal with screen-space derivative antialiasing
vec3 evalCapillaryNormal(vec2 worldXZ, float time, float footPrint) {
	float fade = 1.0 - smoothstep(0.06, 0.45, footPrint);
	if (fade <= 0.001) return vec3(0.0);

	vec2 p1 = worldXZ * 5.5 + vec2(time * 0.85, time * 0.55);
	vec2 p2 = worldXZ * 13.0 + vec2(-time * 0.65, time * 0.95);

	vec2 g1 = vec2(cos(p1.x + sin(p1.y * 0.8)), cos(p1.y + sin(p1.x * 0.8))) * 0.045;
	vec2 g2 = vec2(cos(p2.x - sin(p2.y * 0.7)), cos(p2.y + cos(p2.x * 0.7))) * 0.025;
	vec2 g  = (g1 + g2) * fade;

	return vec3(-g.x, 0.0, -g.y);
}

// Cellular bubble-web pattern for lacy foam erosion
float evalFoamCellular(vec2 worldXZ, float time) {
	vec3  dotGrad   = vec3(0.5, 2.0, 1.2);
	float warpScale = 0.75 * sin(time) + 0.15 * sin(2.0 * time) + 0.10 * sin(4.0 * time);
	vec2  uv        = (worldXZ + dotGrad.xz * warpScale) * 1.35 + vec2(time * 0.12, time * 0.08);
	vec2  n         = floor(uv);
	vec2  f         = fract(uv);

	float minDist = 1.0;
	for (int j = -1; j <= 1; j++) {
		for (int i = -1; i <= 1; i++) {
			vec2 g = vec2(float(i), float(j));
			vec2 o = hash22(n + g);
			o = 0.5 + 0.4 * sin(time * 0.9 + 6.2831 * o);
			vec2 r = g + o - f;
			minDist = min(minDist, dot(r, r));
		}
	}
	return clamp(sqrt(minDist) * 1.15, 0.0, 1.0);
}

// Exact Voronoi border distance for ice floes (transition) and hairline pressure cracks (solid sheet)
void evalIceVoronoi(vec2 worldXZ, float scale, out float edgeDist, out vec2 cellTilt, out float cellHash) {
	vec2  p    = worldXZ * scale;
	vec2  n    = floor(p);
	vec2  f    = fract(p);

	vec2  mr   = vec2(0.0);
	vec2  mg   = vec2(0.0);
	float md   = 8.0;
	vec2  best = vec2(0.5);

	for (int j = -1; j <= 1; j++) {
		for (int i = -1; i <= 1; i++) {
			vec2 g = vec2(float(i), float(j));
			vec2 o = hash22(n + g) * 0.78 + 0.11;
			vec2 r = g + o - f;
			float d = dot(r, r);
			if (d < md) {
				md   = d;
				mr   = r;
				mg   = g;
				best = o;
			}
		}
	}

	edgeDist = 8.0;
	for (int j = -1; j <= 1; j++) {
		for (int i = -1; i <= 1; i++) {
			vec2 g = mg + vec2(float(i), float(j));
			vec2 o = hash22(n + g) * 0.78 + 0.11;
			vec2 r = g + o - f;
			if (dot(mr - r, mr - r) > 1e-5) {
				edgeDist = min(edgeDist, dot(0.5 * (mr + r), normalize(r - mr)));
			}
		}
	}

	cellHash = best.x;
	cellTilt = (best - 0.5) * 0.06;
}

void main() {
	bool isAboveWater = gl_FrontFacing;

	ivec2 gTexSize = textureSize(
		sampler2D(uTextures2D[nonuniformEXT(params.gAlbedoIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
		0
	);
	vec2 screenUV = gl_FragCoord.xy / vec2(gTexSize);

	vec4 albedo        = SAMPLE_NEAREST(params.gAlbedoIndex, screenUV);
	vec4 sceneColor    = SAMPLE_NEAREST(params.sceneColorIndex, screenUV);
	vec3 relTerrainPos = SAMPLE_NEAREST(params.gPositionIndex, screenUV).rgb;
	vec3 relWaterPos   = inWorldPos;
	vec3 absWaterPos   = getCameraPos() + relWaterPos;

	float distToCamWater   = length(relWaterPos);
	float distToCamTerrain = length(relTerrainPos);
	bool  hasTerrain       = albedo.a >= 0.01;

	vec2        glintDrift       = vec2(uTime * 0.45, uTime * 0.25);
	GlintSample waterGlintSample = glintSampleFromOffsetUV(inWorldPos.xz, getCameraPos().xz + glintDrift);
	float       footPrint        = glintFootprint(waterGlintSample.uv_J);

	// 1. DEPTH CULL & OPTICAL PATH LENGTH
	if (hasTerrain && isAboveWater && distToCamTerrain <= distToCamWater) {
		discard;
	}

	float rayLengthThroughWater = isAboveWater ? 100.0 : distToCamWater;
	float depthBelowWater       = isAboveWater ? 100.0 : max(0.0, 0.0 - getCameraPos().y);

	if (hasTerrain && isAboveWater) {
		rayLengthThroughWater = max(0.0, distToCamTerrain - distToCamWater);
		depthBelowWater       = max(0.0, relWaterPos.y - relTerrainPos.y);
		if (depthBelowWater <= 0.0 && rayLengthThroughWater <= 0.0) {
			discard;
		}
	}

	// Evaluate per-pixel freeze state for crisp floe/shore ice edges
	ClimateState climate = sampleClimateStateOrganic(
		params.weatherStorageIndex,
		params.climateBiomeIndex,
		params.effectStateIndex,
		absWaterPos.xz
	);
	bool  isOcean = (inIceSnowSurf.z <= 0.35);
	float iceFactor, iceSnowCover;
	evaluateWaterIceState(absWaterPos.xz, depthBelowWater, isOcean, climate, iceFactor, iceSnowCover);

	float floeMask     = 0.0;
	float crackMask    = 0.0;
	float iceBubbles   = 0.0;
	float iceSnowMask  = 0.0;
	vec2  iceTiltXZ    = vec2(0.0);

	if (iceFactor > 0.01) {
		float floeEdge, floeHash;
		vec2  floeTilt;
		evalIceVoronoi(absWaterPos.xz, 0.16, floeEdge, floeTilt, floeHash);

		float crackEdge, crackHash;
		vec2  crackTilt;
		evalIceVoronoi(absWaterPos.xz + vec2(31.7, 19.3), 0.72, crackEdge, crackTilt, crackHash);

		// Transition regime forms drifting pancake/pack ice floes separated by dark open leads
		float leadWidth  = mix(0.32, 0.0, smoothstep(0.35, 0.85, iceFactor));
		float solidMask  = smoothstep(0.68, 0.96, iceFactor);
		floeMask         = max(smoothstep(leadWidth, leadWidth + 0.09, floeEdge + (floeHash - 0.5) * 0.14), solidMask);
		floeMask        *= smoothstep(0.02, 0.25, iceFactor);

		// Hairline milky pressure cracks & trapped white bubbles inside ice slabs
		float hairCrack  = 1.0 - smoothstep(0.0, 0.032, crackEdge);
		float mainSeam   = (1.0 - smoothstep(0.0, 0.065, floeEdge)) * solidMask;
		crackMask        = clamp(max(hairCrack * 0.75, mainSeam) * floeMask, 0.0, 1.0);

		float bubbleNoise = clamp(dot_noise_fbm(vec3(absWaterPos.xz * 0.42, 7.1), 2, 0.0) * 0.5 + 0.5, 0.0, 1.0);
		iceBubbles        = clamp(mix(bubbleNoise * 0.65, 0.35 + bubbleNoise * 0.55, crackMask) + crackHash * 0.18, 0.0, 1.0);
		iceTiltXZ         = floeTilt * (1.0 - iceSnowCover * 0.6) + crackTilt * 0.35;

		// Wind-drifted snow settling onto solid ice plates
		float snowDrift = clamp(dot_noise_fbm(vec3(absWaterPos.xz * 0.09, 4.9), 2, 0.0) * 0.5 + 0.5, 0.0, 1.0);
		iceSnowMask     = smoothstep(0.25, 0.85, iceSnowCover * mix(0.55, 1.35, snowDrift)) * floeMask * (1.0 - mainSeam * 0.5);
	}

	// 2. SURFACE NORMAL (damp capillary ripples under ice; tilt floes gently)
	vec3 baseNormal = normalize(inNormal);
	if (!isAboveWater) baseNormal = -baseNormal;
	if (length(baseNormal) < 0.1) baseNormal = vec3(0.0, isAboveWater ? 1.0 : -1.0, 0.0);

	vec3 liquidNormal = normalize(baseNormal + evalCapillaryNormal(absWaterPos.xz, uTime, footPrint));
	vec3 iceNormal    = normalize(vec3(iceTiltXZ.x, isAboveWater ? 1.0 : -1.0, iceTiltXZ.y) + vec3(0.0, 0.0, 0.0) + (baseNormal - vec3(0.0, isAboveWater ? 1.0 : -1.0, 0.0)) * 0.12);
	vec3 waveNormal   = normalize(mix(liquidNormal, iceNormal, floeMask));

	// 3. REFRACTION & TOTAL INTERNAL REFLECTION
	vec3  viewDir    = normalize(-relWaterPos);
	float ior        = mix(1.333, 1.309, floeMask);
	float iorRatio   = isAboveWater ? (1.0 / ior) : ior;
	vec3  refractDir = refract(-viewDir, waveNormal, iorRatio);

	bool isTIR         = false;
	vec2 refractOffset = vec2(0.0);
	if (isAboveWater) {
		refractOffset = waveNormal.xz * clamp(rayLengthThroughWater * 0.008, 0.0, 0.03) * (1.0 - iceSnowMask);
	} else if (length(refractDir) < 0.01) {
		isTIR = true;
	} else {
		refractOffset = refractDir.xz * 0.05;
	}

	vec2 refractUV       = clamp(screenUV + refractOffset, vec2(0.0), vec2(1.0));
	vec4 refractedAlbedo = SAMPLE_NEAREST(params.sceneColorIndex, refractUV);
	vec3 relRefractedPos = SAMPLE_NEAREST(params.gPositionIndex, refractUV).rgb;

	if (isAboveWater) {
		bool validRefract = (refractedAlbedo.a >= 0.01) && (relWaterPos.y - relRefractedPos.y > 0.0);
		if (validRefract) {
			rayLengthThroughWater = length(relRefractedPos - relWaterPos);
			depthBelowWater       = relWaterPos.y - relRefractedPos.y;
		} else {
			refractedAlbedo = sceneColor;
		}
	} else if (isTIR && refractedAlbedo.a >= 0.01) {
		rayLengthThroughWater = distToCamWater + length(relRefractedPos - relWaterPos);
	}

	// 4. BEER-LAMBERT ABSORPTION & SUBSURFACE SCATTERING (liquid water vs glacial ice)
	vec3 extinctionCoeff  = vec3(0.32, 0.08, 0.025);
	vec3 transmittance    = exp(-extinctionCoeff * rayLengthThroughWater);
	vec3 shallowWaterTint = vec3(0.10, 0.58, 0.72);
	vec3 deepWaterColor   = vec3(0.01, 0.11, 0.28);
	vec3 baseTint         = mix(shallowWaterTint, params.waterColor, clamp(depthBelowWater / 6.0, 0.0, 1.0));
	vec3 waterBodyColor   = mix(deepWaterColor, baseTint, transmittance);

	vec3  forwardRay      = normalize(vec3(-viewDir.x, 0.22, -viewDir.z));
	vec3  forwardRadiance = sampleSkyView(params.skyViewIndex, forwardRay);
	float NdotV           = max(dot(viewDir, waveNormal), 0.0);
	float grazingCrest    = pow(1.0 - NdotV, 2.2) * (0.25 + 0.75 * clamp(inWaveCrest, 0.0, 1.0));
	float shallowScatter  = exp(-depthBelowWater * 0.12);
	vec3  sssTint         = vec3(0.06, 0.52, 0.46);
	vec3  sssContribution = sssTint * forwardRadiance * (grazingCrest * 0.65 + shallowScatter * 0.25) * (1.0 - floeMask);

	vec3 transmittedColor = (refractedAlbedo.rgb * transmittance) + (waterBodyColor * (1.0 - transmittance)) + sssContribution;

	// Ice slab appearance: clear teal-blue black ice -> milky cracked/bubbly ice -> snow blanket
	vec3 clearIceCol   = mix(vec3(0.24, 0.48, 0.62), vec3(0.56, 0.78, 0.88), shallowScatter * 0.5 + 0.35);
	vec3 frostedIceCol = mix(vec3(0.68, 0.80, 0.88), vec3(0.88, 0.93, 0.97), crackMask);
	vec3 iceSlabCol    = mix(clearIceCol, frostedIceCol, clamp(iceBubbles * 0.65 + crackMask * 0.60, 0.0, 1.0));
	float iceOpacity   = clamp(mix(0.46, 0.86, iceBubbles * 0.6 + crackMask * 0.5) * smoothstep(0.05, 0.8, iceFactor), 0.0, 0.94);

	if (!isAboveWater) {
		// Frosted cyan underside looking up toward daylight through ice
		iceSlabCol = mix(vec3(0.18, 0.42, 0.58), vec3(0.55, 0.75, 0.85), iceBubbles * 0.5);
	}
	vec3 snowAlbedo   = vec3(0.90, 0.93, 0.97);
	vec3 underSurface = mix(transmittedColor, mix(transmittedColor, iceSlabCol, iceOpacity), floeMask);

	// 5. FRESNEL SKY REFLECTION
	float f0      = mix(0.02037, 0.0179, floeMask); // water IOR 1.333 -> ice IOR 1.309
	float fresnel = isTIR ? 1.0 : (f0 + (1.0 - f0) * pow(1.0 - NdotV, 5.0));
	fresnel      *= (1.0 - iceSnowMask * 0.85);

	vec3 skyReflectColor = deepWaterColor;
	if (isAboveWater) {
		vec3 reflectDir    = reflect(-viewDir, waveNormal);
		vec3 skyReflectDir = normalize(vec3(reflectDir.x, max(0.01, reflectDir.y), reflectDir.z));
		skyReflectColor    = sampleSkyView(params.skyViewIndex, skyReflectDir);

		if (reflectDir.y < 0.0) {
			vec3 horizonSky   = sampleSkyView(params.skyViewIndex, normalize(vec3(reflectDir.x, 0.05, reflectDir.z)));
			vec3 ambientWater = max(getSpatialAmbientSH(absWaterPos, waveNormal), baseTint * 0.25);
			skyReflectColor   = mix(skyReflectColor, mix(horizonSky, ambientWater, 0.5), clamp(-reflectDir.y * 2.0, 0.0, 1.0));
		}
	}

	// 6. CELLULAR SHORELINE & CREST FOAM (suppressed on frozen slabs)
	vec3  waveEnergyGrad;
	float mask = tilingGyroidFbm3D(
		absWaterPos,
		vec3(128.0),
		vec3(uTime * 0.05),
		2,
		true,
		waveEnergyGrad
	);

	float shoreWave  = sin(depthBelowWater * 4.5 - uTime * 2.0) * 0.5 + 0.5;
	float shoreMask  = smoothstep(2.0, 0.0, depthBelowWater) * mix(0.65, 1.0, shoreWave);
	float crestMask  = smoothstep(0.55, 0.92, inWaveCrest) * smoothstep(0.03, 0.18, 1.0 - waveNormal.y);
	float foamEnergy = (0.5 + 0.5 * mask) * clamp(shoreMask * 1.15 + crestMask * 0.85, 0.0, 1.0) * (1.0 - floeMask);

	float cellWeb   = evalFoamCellular(absWaterPos.xz, uTime);
	float totalFoam = smoothstep(1.0 - foamEnergy, 1.0 - foamEnergy + 0.22, cellWeb) * foamEnergy;
	if (!isAboveWater) totalFoam *= 0.15;

	// 7. SINGLE MERGED CLUSTERED PBR PASS
	vec3  foamBaseColor = vec3(0.92, 0.96, 1.0);
	float iceRoughness  = mix(0.10, 0.52, clamp(iceBubbles * 0.45 + crackMask * 0.70, 0.0, 1.0));
	float surfRoughness = mix(0.035, iceRoughness, floeMask);
	surfRoughness       = mix(surfRoughness, 0.82, max(totalFoam, iceSnowMask));

	vec3 surfDiffuse = mix(vec3(0.0), foamBaseColor, totalFoam);
	surfDiffuse      = mix(surfDiffuse, iceSlabCol * 0.55, floeMask * (1.0 - iceSnowMask));
	surfDiffuse      = mix(surfDiffuse, snowAlbedo, iceSnowMask);

	float glintVis = (1.0 - totalFoam) * (1.0 - iceSnowMask * 0.65) * smoothstep(0.04, 0.25, footPrint);
	GlintProperties waterGlint = glintPropertiesRelative(
		glintVis,
		mix(80.0, 260.0, floeMask), // tighter crystalline sparkle on frost/ice
		mix(0.25, 0.18, floeMask),
		0.75,
		1.0
	);
	Material surfaceMaterial = materialCreate(
		surfDiffuse,
		surfRoughness,
		0.0,
		1.0,
		0.0,
		waterGlint,
		waterGlintSample
	);

	vec3 directLighting = evaluateClusteredLightContributionPBR(
		absWaterPos,
		waveNormal,
		surfaceMaterial,
		0u, 0u, 0u,
		vec2(0.5),
		0.0,
		params.minMaxIndex,
		params.gridParams,
		params.cpuLightsIndex,
		params.gpuLightsIndex
	).color;

	vec3 waterSurface = mix(underSurface, skyReflectColor, fresnel);
	vec3 ambientBase  = max(getSpatialAmbientSH(absWaterPos, waveNormal), uAmbientLight.rgb);
	vec3 surfaceCol   = mix(waterSurface, ambientBase * foamBaseColor, totalFoam);
	surfaceCol        = mix(surfaceCol, ambientBase * snowAlbedo, iceSnowMask * 0.85);
	vec3 finalColor   = surfaceCol + directLighting;

	outColor = vec4(finalColor, 1.0);
}
