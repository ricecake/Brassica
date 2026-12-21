#version 460
#include "bindless.glsl"
#include "common.glsl"
#include "clustered_lighting.glsl"
#include "atmosphere/common.glsl"

layout(location = 0) in vec3  inWorldPos;
layout(location = 1) in vec3  inNormal;
layout(location = 2) in float inWaveCrest;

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
	vec3 dotGrad = vec3(0.5, 2.0, 1.2);
	float warpScale = 0.75*sin(time)+0.15*sin(2*time)+0.10*sin(4*time);//dot_noise_fbm(vec3(worldXZ.x, 0.0, worldXZ.y), 1, time, dotGrad);
	vec2 uv = (worldXZ+dotGrad.xz*warpScale) * 1.35 + vec2(time * 0.12, time * 0.08);
	vec2 n  = floor(uv);
	vec2 f  = fract(uv);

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
	vec3 absWaterPos   = uCameraPosition.xyz + relWaterPos;

	float distToCamWater   = length(relWaterPos);
	float distToCamTerrain = length(relTerrainPos);
	bool  hasTerrain       = albedo.a >= 0.01;

	vec2 glintDrift = vec2(uTime * 0.45, uTime * 0.25);
	GlintSample waterGlintSample = glintSampleFromOffsetUV(inWorldPos.xz, uCameraPosition.xz + glintDrift);
	float footPrint = glintFootprint(waterGlintSample.uv_J);

	// 1. DEPTH CULL & OPTICAL PATH LENGTH
	if (hasTerrain && isAboveWater && distToCamTerrain <= distToCamWater) {
		discard;
	}

	float rayLengthThroughWater = isAboveWater ? 100.0 : distToCamWater;
	float depthBelowWater       = isAboveWater ? 100.0 : max(0.0, 0.0 - uCameraPosition.y);

	if (hasTerrain && isAboveWater) {
		rayLengthThroughWater = max(0.0, distToCamTerrain - distToCamWater);
		depthBelowWater       = max(0.0, relWaterPos.y - relTerrainPos.y);
		if (depthBelowWater <= 0.0 && rayLengthThroughWater <= 0.0) {
			discard;
		}
	}

	// 2. SURFACE NORMAL + SCREEN-SPACE FILTERED CAPILLARY RIPPLES
	vec3 baseNormal = normalize(inNormal);
	if (!isAboveWater) baseNormal = -baseNormal;
	if (length(baseNormal) < 0.1) baseNormal = vec3(0.0, isAboveWater ? 1.0 : -1.0, 0.0);

	// float footPrint  = length(fwidth(absWaterPos.xz));
	vec3  waveNormal = normalize(baseNormal + evalCapillaryNormal(absWaterPos.xz, uTime, footPrint));

	// 3. REFRACTION & TOTAL INTERNAL REFLECTION
	vec3  viewDir    = normalize(-relWaterPos);
	float iorRatio   = isAboveWater ? (1.0 / 1.333) : (1.333 / 1.0);
	vec3  refractDir = refract(-viewDir, waveNormal, iorRatio);

	bool isTIR         = false;
	vec2 refractOffset = vec2(0.0);
	if (isAboveWater) {
		refractOffset = waveNormal.xz * clamp(rayLengthThroughWater * 0.008, 0.0, 0.03);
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

	// 4. BEER-LAMBERT ABSORPTION & MILD SUBSURFACE SCATTERING
	vec3 extinctionCoeff  = vec3(0.32, 0.08, 0.025);
	vec3 transmittance    = exp(-extinctionCoeff * rayLengthThroughWater);
	vec3 shallowWaterTint = vec3(0.10, 0.58, 0.72);
	vec3 deepWaterColor   = vec3(0.01, 0.11, 0.28);
	vec3 baseTint         = mix(shallowWaterTint, params.waterColor, clamp(depthBelowWater / 6.0, 0.0, 1.0));
	vec3 waterBodyColor   = mix(deepWaterColor, baseTint, transmittance);

	// Forward-transmitted sky/solar radiance through raised crests and shallow water
	vec3  forwardRay      = normalize(vec3(-viewDir.x, 0.22, -viewDir.z));
	vec3  forwardRadiance = sampleSkyView(params.skyViewIndex, forwardRay);
	float NdotV           = max(dot(viewDir, waveNormal), 0.0);
	float grazingCrest    = pow(1.0 - NdotV, 2.2) * (0.25 + 0.75 * clamp(inWaveCrest, 0.0, 1.0));
	float shallowScatter  = exp(-depthBelowWater * 0.12);
	vec3  sssTint         = vec3(0.06, 0.52, 0.46);
	vec3  sssContribution = sssTint * forwardRadiance * (grazingCrest * 0.65 + shallowScatter * 0.25);

	vec3 transmittedColor = (refractedAlbedo.rgb * transmittance) + (waterBodyColor * (1.0 - transmittance)) + sssContribution;

	// 5. FRESNEL SKY REFLECTION
	float waterF0 = 0.02037;
	float fresnel = isTIR ? 1.0 : (waterF0 + (1.0 - waterF0) * pow(1.0 - NdotV, 5.0));

	vec3 skyReflectColor = deepWaterColor;
	if (isAboveWater) {
		vec3 reflectDir    = reflect(-viewDir, waveNormal);
		vec3 skyReflectDir = normalize(vec3(reflectDir.x, max(0.01, reflectDir.y), reflectDir.z));
		skyReflectColor    = sampleSkyView(params.skyViewIndex, skyReflectDir);

		if (reflectDir.y < 0.0) {
			vec3 horizonSky    = sampleSkyView(params.skyViewIndex, normalize(vec3(reflectDir.x, 0.05, reflectDir.z)));
			vec3 ambientWater  = max(getSpatialAmbientSH(absWaterPos, waveNormal), baseTint * 0.25);
			skyReflectColor    = mix(skyReflectColor, mix(horizonSky, ambientWater, 0.5), clamp(-reflectDir.y * 2.0, 0.0, 1.0));
		}
	}

	// 6. CELLULAR SHORELINE & CREST FOAM


	vec3 waveEnergyGrad;
	float mask = tilingGyroidFbm3D(absWaterPos,
		vec3(128.0),
		vec3(uTime*0.05),
		2,
		true,
		waveEnergyGrad
	);

	float shoreWave  = sin(depthBelowWater * 4.5 - uTime * 2.0) * 0.5 + 0.5;
	float shoreMask  = smoothstep(2.0, 0.0, depthBelowWater) * mix(0.65, 1.0, shoreWave);
	float crestMask  = smoothstep(0.55, 0.92, inWaveCrest) * smoothstep(0.03, 0.18, 1.0 - waveNormal.y);
	float foamEnergy = (0.5+0.5*mask)*clamp(shoreMask * 1.15 + crestMask * 0.85, 0.0, 1.0);

	float cellWeb   = evalFoamCellular(absWaterPos.xz, uTime);
	float totalFoam = smoothstep(1.0 - foamEnergy, 1.0 - foamEnergy + 0.22, cellWeb) * foamEnergy;
	if (!isAboveWater) totalFoam *= 0.15;

	// 7. SINGLE MERGED CLUSTERED PBR PASS
	vec3     foamBaseColor   = vec3(0.92, 0.96, 1.0);
	GlintProperties waterGlint = glintPropertiesRelative(
		(1.0 - totalFoam) * smoothstep(0.04, 0.25, footPrint),
		80.0,   // facets per m^2
		0.25,  // micro_roughness as fraction of macro alpha
		0.75,   // pixel filter size
		1.0
	);
	Material surfaceMaterial = materialCreate(
		mix(vec3(0.0), foamBaseColor, totalFoam),
		mix(0.035, 0.85, totalFoam),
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

	vec3 waterSurface = mix(transmittedColor, skyReflectColor, fresnel);
	vec3 foamAmbient  = uAmbientLight.rgb * foamBaseColor;
	vec3 finalColor   = mix(waterSurface, foamAmbient, totalFoam) + directLighting;

	outColor = vec4(finalColor, 1.0);
}
