#ifndef HELPERS_CLOUD_SHADOW_GLSL
#define HELPERS_CLOUD_SHADOW_GLSL

#include "bindless.glsl"
#include "helpers/cloud_shadow_mapping.glsl"

// Returns vec4(maxExt, avgExt, optDepth, transmittance) at world position p.
vec4 sampleCloudShadow(uint cloudShadowIndex, vec3 p, vec3 sunDir, vec3 cameraPos, float shadowMapExtent, bool includeTerrain) {
	if (cloudShadowIndex == 0u || cloudShadowIndex == 0xFFFFFFFFu) return vec4(0.0, 0.0, 0.0, 1.0);
	float sunLen = length(sunDir);
	if (sunLen < 0.001) return vec4(0.0, 0.0, 0.0, 1.0);
	vec3 sDir = sunDir / sunLen;
	if (sDir.y <= 0.001) return vec4(0.0, 0.0, 100.0, 0.0);

	float raySunY = max(sDir.y, 0.05);
	vec2 label = cloudShadowLabel(p, sDir, raySunY);
	vec2 shadowUV = cloudShadowUV(label, shadowMapExtent);

	// Layer 0: (cloudStartHeight, terrainIntersectionY, totalOptDepth, maxExt)
	vec4 meta = SAMPLE_ARRAY_WRAP(cloudShadowIndex, vec3(shadowUV, 0.0));
	float cloudStartHeight = meta.r;
	float terrainY = meta.g;
	float totalOptDepth = meta.b;
	float maxExt = meta.a;

	float terrainTransmittance = 1.0;
	if (includeTerrain) {
		float fadeBand = mix(90.0, 35.0, raySunY);
		terrainTransmittance = smoothstep(terrainY - fadeBand, terrainY, p.y);
		if (terrainTransmittance <= 0.001) {
			return vec4(maxExt, 0.0, 100.0, 0.0);
		}
	}

	if (p.y >= cloudStartHeight || totalOptDepth <= 1e-6) {
		return vec4(0.0, 0.0, 0.0, terrainTransmittance);
	}

	float activeRange = max(1.0, cloudStartHeight - terrainY);
	float slantDist = activeRange / raySunY;
	float avgExt = totalOptDepth / max(slantDist, 0.001);

	if (p.y <= terrainY) {
		return vec4(maxExt, avgExt, totalOptDepth, exp(-totalOptDepth) * terrainTransmittance);
	}

	float hFraction = clamp((cloudStartHeight - p.y) / activeRange, 0.0, 1.0);
	float z = 2.0 * hFraction - 1.0;

	vec4 packedMoments = SAMPLE_ARRAY_WRAP(cloudShadowIndex, vec3(shadowUV, 1.0));
	vec4 moments = cloudShadowDequantizeMoments(packedMoments);
	float cdf = cloudShadowEvalHamburger4MSM(moments, z);

	float optDepth = cdf * totalOptDepth;
	return vec4(maxExt, avgExt, optDepth, exp(-optDepth) * terrainTransmittance);
}

vec4 sampleCloudShadow(uint cloudShadowIndex, vec3 p, vec3 sunDir, vec3 cameraPos, float shadowMapExtent) {
	return sampleCloudShadow(cloudShadowIndex, p, sunDir, cameraPos, shadowMapExtent, false);
}

#endif // HELPERS_CLOUD_SHADOW_GLSL
