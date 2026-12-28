#ifndef BRASSICA_CLUSTERED_LIGHTING_GLSL
#define BRASSICA_CLUSTERED_LIGHTING_GLSL

#include "bindless_tlas.glsl"
#include "lighting.glsl"
#include "terrain.glsl"
#include "helpers/lighting.glsl"
#include "helpers/octahedral.glsl"
#include "helpers/cloud_shadow.glsl"
#include "atmosphere/common.glsl"
#include "helpers/whittaker.glsl"
#include "ambient_probe.glsl"
#include "external/lygia/lighting/common/gtaoMultiBounce.glsl"

// Decor (trees/bushes/rocks) shadow occlusion test against DecorTLAS.
// Returns 1.0 (unoccluded) or 0.0 (occluded).
float evaluateDecorShadow(vec3 rayOrigin, vec3 rayDir, uint tlasIndex) {
	if (tlasIndex == 0u || tlasIndex == 0xFFFFFFFFu) {
		return 1.0;
	}

	rayQueryEXT rq;
	rayQueryInitializeEXT(
		rq,
		uTLAS[nonuniformEXT(tlasIndex)],
		gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
		0xFF,
		rayOrigin,
		0.01,
		rayDir,
		10000.0
	);

	while (rayQueryProceedEXT(rq)) {
	}

	return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 : 0.0;
}

float evaluateDirectionalShadow(
	vec3  fragPos,
	vec3  N,
	vec3  L,
	uint  lightIndex,
	uint  shadowMapIndex,
	uint  cloudShadowIndex,
	uint  decorTlasIndex,
	uvec4 gridParams
) {
	const float kPenumbra = 8.0;
	float softNdotL = clamp(dot(N, L) * kPenumbra, 0.0, 1.0);
	if (softNdotL <= 0.0) {
		return 0.0;
	}


	float shadowMask = softNdotL;

	vec3  V = normalize(getCameraPos() - fragPos);
	float camDist = length(getCameraPos() - fragPos);
	// Scales gently with distance so LOD 1-2 chord deviation doesn't self-intersect the LOD 0 BLAS
	float lodMargin = clamp(camDist * 0.002, 0.0, 0.12);
	float lightBias = 0.03 + lodMargin;
	float viewBias  = 0.02 + lodMargin * 0.5;
	vec3  rayOrigin = fragPos + L * lightBias + V * viewBias;


	// float shadowMask = softNdotL;

	// #if defined(dFdx)
	// N = normalize(cross(dFdx(fragPos), dFdy(fragPos)));
	// #endif

	// float cosTheta = clamp(dot(N, L), 0.0, 1.0);
	// float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
	// const float minBias = 0.01;
	// const float maxBias = 0.1;
	// vec3 rayOrigin = fragPos + (L * cosTheta * minBias) + (N * sinTheta * maxBias);

	// Terrain shadow map and cloud Beer shadow map are authored for the primary directional light (index 0).
	if (lightIndex == 0u) {
		// if (shadowMapIndex > 0u && shadowMapIndex != 0xFFFFFFFFu) {
		// 	float raySoftShadow = evaluateTerrainShadowFromMap(shadowMapIndex, rayOrigin, L, gridParams.w);
		// 	// shadowMask = min(shadowMask, raySoftShadow);
		// 	shadowMask *= raySoftShadow;
		// }

		if (shadowMask > 0.0) {
			float decorShadow = evaluateDecorShadow(rayOrigin, L, decorTlasIndex);
			// shadowMask = min(shadowMask, decorShadow);
			shadowMask *= decorShadow;
		}

		if (shadowMask > 0.0 && cloudShadowIndex > 0u && cloudShadowIndex != 0xFFFFFFFFu && L.y > 0.001) {
			vec4 cloudShadowData = sampleCloudShadow(cloudShadowIndex, fragPos, L, getCameraPos(), 320000.0, true);
			shadowMask *= cloudShadowData.a;
		}
	} else if (L.y > 0.001) {
		// Secondary directional light (moon) can still use live TLAS ray queries against L.
		float decorShadow = evaluateDecorShadow(rayOrigin, L, decorTlasIndex);
		shadowMask = min(shadowMask, decorShadow);
	}

	return shadowMask;
}

/**
 * High-level GLSL helper to evaluate clustered local light contribution with Cook-Torrance PBR BRDF.
 */
LightingResult evaluateClusteredLightContributionPBR(
	vec3  frag_pos,
	vec3  normal,
	Material material,
	uint  skyViewIndex,
	uint  weatherStorageIdx,
	uint  gtaoIndex,
	vec2  uv,
	float aoDirectInfluence,
	uint  minMaxIndex,
	uvec4 gridParams, // x = numLODs, w = textureDim -- same layout as every terrain-aware pass's own push constants
	uint  cpuLightsIndex,
	uint  gpuLightsIndex,
	uint  shadowMapIndex,
	uint  cloudShadowIndex,
	uint  decorTlasIndex,
	uint  surfelGIIndex,
	float surfelGIIntensity,
	uint  ambientProbeIndex
) {
	vec3 N = normalize(normal);
	vec3 V = normalize(getCameraPos() - frag_pos);

	LightingResult result = LightingResult(vec3(0.0), 0.0);

	// Evaluate directional lights (indices 0 and 1) -- always CPU-authored (sun/moon).
	// uint dir_count = min(uCpuLightsBuffers[nonuniformEXT(cpuLightsIndex)].count, 2u);
	uint dir_count = 1u;//
	for (uint i = 0u; i < dir_count; ++i) {
		Light dirLight = uCpuLightsBuffers[nonuniformEXT(cpuLightsIndex)].lights[i];
		if (dirLight.type == LIGHT_TYPE_DIRECTIONAL && dirLight.intensity > 0.0) {
			vec3 L;
			float attenuation;
			calculateLightContribution(
				dirLight.type,
				dirLight.position,
				dirLight.direction,
				dirLight.innerCutoff,
				dirLight.outerCutoff,
				dirLight.intensity,
				frag_pos,
				L,
				attenuation
			);
			if (attenuation <= 0.0) continue;

			float shadowMask = evaluateDirectionalShadow(
				frag_pos,
				N,
				L,
				i,
				shadowMapIndex,
				cloudShadowIndex,
				decorTlasIndex,
				gridParams
			);
			if (shadowMask <= 0.0) continue;

			vec3 radiance = dirLight.color * (dirLight.intensity * PBR_INTENSITY_BOOST) * attenuation;
			evaluate_brdf(N, V, L, material, radiance, shadowMask, result);
		}
	}

	Material localLightMaterial = materialWithoutGlint(material);
	// Evaluate global lights bucket (index 3456) -- CPU list first, then GPU list.
	Cluster global_cluster = uClusters[3456];
	for (uint i = 0; i < global_cluster.cpuCount; ++i) {
		uint light_index = global_cluster.cpuLightIndices[i];
		Light light = uCpuLightsBuffers[nonuniformEXT(cpuLightsIndex)].lights[light_index];
		if (light.intensity <= 0.0) continue;

		vec3 light_pos = light.position;
		if ((light.flags & LIGHT_FLAG_CAMERA_RELATIVE) != 0) {
			light_pos += getCameraPos();
		}

		vec3 L;
		float attenuation;
		calculateLightContribution(
			light.type, light_pos, light.direction, light.innerCutoff, light.outerCutoff, light.intensity,
			frag_pos, L, attenuation
		);
		if (attenuation <= 0.0) continue;

		vec3 radiance = light.color * (light.intensity * PBR_INTENSITY_BOOST) * attenuation;
		evaluate_brdf(N, V, L, localLightMaterial, radiance, 1.0, result);
	}
	for (uint i = 0; i < global_cluster.count; ++i) {
		uint light_index = global_cluster.lightIndices[i];
		Light light = uGpuLightsBuffers[nonuniformEXT(gpuLightsIndex)].lights[light_index];
		if (light.intensity <= 0.0) continue;

		vec3 light_pos = light.position;
		if ((light.flags & LIGHT_FLAG_CAMERA_RELATIVE) != 0) {
			light_pos += getCameraPos();
		}

		vec3 L;
		float attenuation;
		calculateLightContribution(
			light.type, light_pos, light.direction, light.innerCutoff, light.outerCutoff, light.intensity,
			frag_pos, L, attenuation
		);
		if (attenuation <= 0.0) continue;

		vec3 radiance = light.color * (light.intensity * PBR_INTENSITY_BOOST) * attenuation;
		evaluate_brdf(N, V, L, localLightMaterial, radiance, 1.0, result);
	}

	uint cluster_index = getClusterIndex(frag_pos);
	Cluster cluster = uClusters[cluster_index];

	for (uint i = 0; i < cluster.cpuCount; ++i) {
		uint light_index = cluster.cpuLightIndices[i];
		Light light = uCpuLightsBuffers[nonuniformEXT(cpuLightsIndex)].lights[light_index];
		if (light.intensity <= 0.0) continue;

		vec3 light_pos = light.position;
		if ((light.flags & LIGHT_FLAG_CAMERA_RELATIVE) != 0) {
			light_pos += getCameraPos();
		}

		vec3 L;
		float attenuation;
		calculateLightContribution(
			light.type, light_pos, light.direction, light.innerCutoff, light.outerCutoff, light.intensity,
			frag_pos, L, attenuation
		);
		if (attenuation <= 0.0) continue;

		vec3 radiance = light.color * (light.intensity * PBR_INTENSITY_BOOST) * attenuation;
		evaluate_brdf(N, V, L, localLightMaterial, radiance, 1.0, result);
	}
	for (uint i = 0; i < cluster.count; ++i) {
		uint light_index = cluster.lightIndices[i];
		Light light = uGpuLightsBuffers[nonuniformEXT(gpuLightsIndex)].lights[light_index];
		if (light.intensity <= 0.0) continue;

		vec3 light_pos = light.position;
		if ((light.flags & LIGHT_FLAG_CAMERA_RELATIVE) != 0) {
			light_pos += getCameraPos();
		}

		vec3 L;
		float attenuation;
		calculateLightContribution(
			light.type, light_pos, light.direction, light.innerCutoff, light.outerCutoff, light.intensity,
			frag_pos, L, attenuation
		);
		if (attenuation <= 0.0) continue;

		vec3 radiance = light.color * (light.intensity * PBR_INTENSITY_BOOST) * attenuation;
		evaluate_brdf(N, V, L, localLightMaterial, radiance, 1.0, result);
	}

	uint  numLevels = max(gridParams.x, 1u);
	uint  terrainOccLevel = min(terrainClipmapLevelFor(frag_pos.xz, gridParams.w, gridParams.x), numLevels - 1u);
	float terrainOcc = calculateTerrainOcclusion(frag_pos, minMaxIndex, terrainOccLevel, gridParams.w);

	// 1. Minimum physically grounded airglow floor (upper atmosphere chemiluminescence)
	const vec3 airglow = vec3(0.0008, 0.0015, 0.0022);

	// 2. Sky Light from SkyViewLUT
	vec3 skyLight = airglow;
	if (skyViewIndex > 0u) {
		vec3 skyZenith = sampleSkyView(skyViewIndex, vec3(0.0, 1.0, 0.0), uSunDirAndIntensity.xyz);
		vec3 skyNorm = sampleSkyView(skyViewIndex, max(N, vec3(0.0, 0.01, 0.0)), uSunDirAndIntensity.xyz);
		skyLight = mix(skyZenith, skyNorm, 0.5);
	}

	// 3. Cloud coverage & Weather modulation
	vec3 biomeColor = vec3(0.2, 0.35, 0.15);
	if (weatherStorageIdx > 0u) {
		vec3 planetDir = normalize(frag_pos - vec3(0.0, -FAKE_PLANET_RADIUS, 0.0));
		vec2 octUV = directionToOctahedralUV(planetDir);
		vec4 weather = SAMPLE_LINEAR(weatherStorageIdx, octUV);

		float cloudCoverage = clamp(weather.r, 0.0, 1.0);
		float cloudAttenuation = mix(1.0, 0.35, cloudCoverage);
		vec3 overcastSky = vec3(length(skyLight) * 0.6);
		skyLight = mix(skyLight, overcastSky, cloudCoverage * 0.7) * cloudAttenuation;

		WhittakerBiome biome = evaluateWhittakerBiome(weather.y, weather.z, weather.a, weather.g);
		biomeColor = biome.color;
	}

	skyLight = max(skyLight, airglow);

	// 4. Biome Palette ground bounce (hemispheric upward ambient)
	vec3 groundBounce = skyLight * biomeColor * 0.4;
	float hemisphere = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
	vec3 ambientLight = mix(groundBounce, skyLight, hemisphere);

	// 5. GTAO Modulation with multi-bounce inter-reflection
	float gtaoVal = material.ao;
	if (gtaoIndex > 0u) {
		float sampledGTAO = SAMPLE_NEAREST(gtaoIndex, uv).r;
		gtaoVal *= sampledGTAO;
	}

	vec3 multiBounceAO = gtaoMultiBounce(gtaoVal, material.albedo);

	result.color *= mix(vec3(1.0), multiBounceAO, clamp(aoDirectInfluence, 0.0, 1.0));

	vec3 spatialSHAmbient = getSpatialAmbientSH(frag_pos, N);
	vec3 fallbackAmbient = (ambientProbeIndex > 0u)
		? evalAmbientSH(ambientProbeIndex, N) * terrainOcc
		: (spatialSHAmbient + ambientLight) * uAmbientLight.rgb * terrainOcc;
	vec3 finalAmbient = fallbackAmbient;
	if (surfelGIIndex > 0u) {
		// Lightweight 5-tap edge-aware filter over resolved surfel GI to soften residual disk seams
		vec2 texel = 2.0 / vec2(textureSize(sampler2D(uTextures2D[surfelGIIndex], uSamplers[BRASSICA_SAMPLER_LINEAR_CLAMP]), 0));
		vec4 c0 = SAMPLE_LINEAR(surfelGIIndex, uv);
		vec4 c1 = SAMPLE_LINEAR(surfelGIIndex, uv + vec2(texel.x, 0.0));
		vec4 c2 = SAMPLE_LINEAR(surfelGIIndex, uv - vec2(texel.x, 0.0));
		vec4 c3 = SAMPLE_LINEAR(surfelGIIndex, uv + vec2(0.0, texel.y));
		vec4 c4 = SAMPLE_LINEAR(surfelGIIndex, uv - vec2(0.0, texel.y));

		float wSum = max(c0.a, 1e-4) * 2.0;
		vec3  giSum = c0.rgb * wSum;
		float confSum = c0.a * 2.0;
		float confW = 2.0;

		float w1 = c1.a; giSum += c1.rgb * w1; wSum += w1; confSum += c1.a; confW += 1.0;
		float w2 = c2.a; giSum += c2.rgb * w2; wSum += w2; confSum += c2.a; confW += 1.0;
		float w3 = c3.a; giSum += c3.rgb * w3; wSum += w3; confSum += c3.a; confW += 1.0;
		float w4 = c4.a; giSum += c4.rgb * w4; wSum += w4; confSum += c4.a; confW += 1.0;

		vec3  surfelIrr = giSum / wSum;
		float confidence = clamp(confSum / confW, 0.0, 1.0);
		finalAmbient = mix(fallbackAmbient, surfelIrr * surfelGIIntensity, confidence);
	}

	result.color += finalAmbient * material.albedo * multiBounceAO;
	result.color += material.albedo * material.emissivity;

	return result;
}

// Backwards-compatible overloads for unshadowed callers (e.g. forward/translucency passes).
LightingResult evaluateClusteredLightContributionPBR(
	vec3  frag_pos,
	vec3  normal,
	Material material,
	uint  skyViewIndex,
	uint  weatherStorageIdx,
	uint  gtaoIndex,
	vec2  uv,
	float aoDirectInfluence,
	uint  minMaxIndex,
	uvec4 gridParams,
	uint  cpuLightsIndex,
	uint  gpuLightsIndex,
	uint  shadowMapIndex,
	uint  cloudShadowIndex,
	uint  decorTlasIndex,
	uint  surfelGIIndex,
	float surfelGIIntensity
) {
	return evaluateClusteredLightContributionPBR(
		frag_pos, normal, material, skyViewIndex, weatherStorageIdx, gtaoIndex, uv,
		aoDirectInfluence, minMaxIndex, gridParams, cpuLightsIndex, gpuLightsIndex,
		shadowMapIndex, cloudShadowIndex, decorTlasIndex, surfelGIIndex, surfelGIIntensity, 0u
	);
}

LightingResult evaluateClusteredLightContributionPBR(
	vec3  frag_pos,
	vec3  normal,
	Material material,
	uint  skyViewIndex,
	uint  weatherStorageIdx,
	uint  gtaoIndex,
	vec2  uv,
	float aoDirectInfluence,
	uint  minMaxIndex,
	uvec4 gridParams,
	uint  cpuLightsIndex,
	uint  gpuLightsIndex,
	uint  shadowMapIndex,
	uint  cloudShadowIndex,
	uint  decorTlasIndex
) {
	return evaluateClusteredLightContributionPBR(
		frag_pos, normal, material, skyViewIndex, weatherStorageIdx, gtaoIndex, uv,
		aoDirectInfluence, minMaxIndex, gridParams, cpuLightsIndex, gpuLightsIndex,
		shadowMapIndex, cloudShadowIndex, decorTlasIndex, 0u, 0.0
	);
}

LightingResult evaluateClusteredLightContributionPBR(
	vec3  frag_pos,
	vec3  normal,
	Material material,
	uint  skyViewIndex,
	uint  weatherStorageIdx,
	uint  gtaoIndex,
	vec2  uv,
	float aoDirectInfluence,
	uint  minMaxIndex,
	uvec4 gridParams,
	uint  cpuLightsIndex,
	uint  gpuLightsIndex
) {
	return evaluateClusteredLightContributionPBR(
		frag_pos, normal, material, skyViewIndex, weatherStorageIdx, gtaoIndex, uv,
		aoDirectInfluence, minMaxIndex, gridParams, cpuLightsIndex, gpuLightsIndex,
		0u, 0u, 0u, 0u, 0.0
	);
}

LightingResult evaluateClusteredLightContributionPBR(vec3 frag_pos, vec3 normal, Material material) {
	return evaluateClusteredLightContributionPBR(
		frag_pos, normal, material, 0u, 0u, 0u, vec2(0.5), 0.0, 0u, uvec4(0), 0u, 0u, 0u, 0u, 0u, 0u, 0.0
	);
}

#endif // BRASSICA_CLUSTERED_LIGHTING_GLSL
