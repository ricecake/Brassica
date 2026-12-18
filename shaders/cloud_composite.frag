#version 450
#extension GL_EXT_nonuniform_qualifier : require

#include "bindless.glsl"
#include "common.glsl"
#include "atmosphere/common.glsl"

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform CloudCompositePushConstants {
	uint  hdrColorIndex;
	uint  cloudColorIndex;
	uint  cloudTransmittanceIndex;
	uint  gPositionIndex;
	uint  gAlbedoIndex;
	uint  cloudMomentsIndex;
	vec4  camForward;
	vec4  camUp;
	vec4  camRight;
	vec4  fovAspect; // x = tanHalfFov, y = aspect
	uvec4 cascadeScatteringIdx;
	uvec4 cascadeExtinctionIdx;
	uint  skyViewIndex;
	float maxDistance;
} push;

vec4 sampleFroxelCascade(int c, vec3 relPos, float dither, out vec3 outTransmittance) {
	float maxDist = kFroxelCascadeRanges[c];

	uint scatIdx = push.cascadeScatteringIdx[c];
	uint extIdx  = push.cascadeExtinctionIdx[c];

	if (!isValidAtmosphereTexture(scatIdx) || !isValidAtmosphereTexture(extIdx)) {
		outTransmittance = vec3(1.0);
		return vec4(0.0);
	}

	float viewZ = dot(relPos, push.camForward.xyz);
	float viewX = dot(relPos, push.camRight.xyz);
	float viewY = dot(relPos, push.camUp.xyz);

	if (viewZ <= 0.001) {
		outTransmittance = vec3(1.0);
		return vec4(0.0);
	}

	float tanHalfFov = push.fovAspect.x;
	float aspect = push.fovAspect.y;

	float frustumWidthAtZ = 2.0 * viewZ * aspect * tanHalfFov;
	float frustumHeightAtZ = 2.0 * viewZ * tanHalfFov;

	float rayLen = length(relPos);
	float zNorm = froxelDistToNorm(rayLen, maxDist, kFroxelExpAlpha);
	float zTex = clamp((zNorm * 63.0 + 0.5) / 64.0 + dither, 0.0, 1.0);

	vec3 uv3d = vec3(
		clamp(viewX / frustumWidthAtZ + 0.5, 0.0, 1.0),
		clamp(0.5 - viewY / frustumHeightAtZ, 0.0, 1.0),
		zTex
	);

	vec4 scatSample = textureLod(sampler3D(uTextures3D[nonuniformEXT(scatIdx)], uSamplers[BRASSICA_SAMPLER_LINEAR_CLAMP]), uv3d, 0.0);
	vec4 extSample  = textureLod(sampler3D(uTextures3D[nonuniformEXT(extIdx)],  uSamplers[BRASSICA_SAMPLER_LINEAR_CLAMP]), uv3d, 0.0);

	outTransmittance = extSample.rgb;
	return scatSample;
}

vec3 sampleFogUpTo(vec3 worldRayDir, float d, float ditherOffset, out vec3 outTransmittance) {
	vec3  relPos = worldRayDir * d;
	float r0     = kFroxelCascadeRanges[0];
	float r1     = kFroxelCascadeRanges[1];

	if (d <= r0 * 0.7) {
		return sampleFroxelCascade(0, relPos, ditherOffset, outTransmittance).rgb;
	} else if (d < r0) {
		float blend = smoothstep(r0 * 0.7, r0, d);
		vec3 t0 = vec3(1.0), t1 = vec3(1.0);
		vec3 s0 = sampleFroxelCascade(0, relPos, ditherOffset, t0).rgb;
		vec3 s1 = sampleFroxelCascade(1, relPos, ditherOffset, t1).rgb;
		outTransmittance = mix(t0, t1, blend);
		return mix(s0, s1, blend);
	} else if (d <= r1 * 0.7) {
		return sampleFroxelCascade(1, relPos, ditherOffset, outTransmittance).rgb;
	} else if (d < r1) {
		float blend = smoothstep(r1 * 0.7, r1, d);
		vec3 t1 = vec3(1.0), t2 = vec3(1.0);
		vec3 s1 = sampleFroxelCascade(1, relPos, ditherOffset, t1).rgb;
		vec3 s2 = sampleFroxelCascade(2, relPos, ditherOffset, t2).rgb;
		outTransmittance = mix(t1, t2, blend);
		return mix(s1, s2, blend);
	}
	return sampleFroxelCascade(2, relPos, ditherOffset, outTransmittance).rgb;
}

void main() {
	vec3 background = SAMPLE_NEAREST(push.hdrColorIndex, inUV).rgb;

	vec4  cloudColorSample = SAMPLE_NEAREST(push.cloudColorIndex, inUV);
	vec3  cloudRgb         = cloudColorSample.rgb;
	vec3  cloudTransmittance = SAMPLE_NEAREST(push.cloudTransmittanceIndex, inUV).rgb;
	float cloudOpacity     = clamp(1.0 - dot(cloudTransmittance, vec3(0.3333)), 0.0, 1.0);
	float rawCloudDepth    = (cloudOpacity > 1e-4 && cloudColorSample.a > 0.0)
		? (cloudColorSample.a / cloudOpacity) * kFroxelCascadeRanges[2]
		: 1e9;

	vec4  albedo = SAMPLE_NEAREST(push.gAlbedoIndex, inUV);
	vec3  gRelPos = SAMPLE_NEAREST(push.gPositionIndex, inUV).rgb;
	float cloudDepthMoment = SAMPLE_NEAREST(push.cloudMomentsIndex, inUV).w;
	if (albedo.a >= 0.01 && length(gRelPos) < cloudDepthMoment) {
		cloudTransmittance = vec3(1.0);
		cloudRgb = vec3(0.0);
	}

	float ditherOffset = (getBayer8x8Dither(ivec2(gl_FragCoord.xy)) - 0.5) / 64.0;
	vec3  relPos = gRelPos;
	bool  hasSurface = albedo.a >= 0.01 && length(gRelPos) > 0.01;
	float rayDist    = hasSurface ? length(gRelPos) : push.maxDistance;

	vec3 worldRayDir;
	if (hasSurface) {
		worldRayDir = relPos / max(1e-3, rayDist);
	} else {
		vec2 clip = inUV * 2.0 - 1.0;
		vec4 viewRay4 = uInvProjMatrix * vec4(clip, 1.0, 1.0);
		vec3 viewDir = viewRay4.xyz / max(1e-4, viewRay4.w);
		worldRayDir = normalize((uInvViewMatrix * vec4(viewDir, 0.0)).xyz);
		rayDist = push.maxDistance;
	}

	vec3 totalTransmittance = vec3(1.0);
	vec3 totalScattering    = sampleFogUpTo(worldRayDir, rayDist, ditherOffset, totalTransmittance);

	float cloudDepth = (cloudDepthMoment > 0.0 && cloudDepthMoment < rayDist) ? cloudDepthMoment : rayDist;
	vec3  nearTransmittance = vec3(1.0);
	vec3  nearScattering    = sampleFogUpTo(worldRayDir, cloudDepth, ditherOffset, nearTransmittance);
	nearTransmittance       = max(nearTransmittance, totalTransmittance); // guard filter non-monotonicity

	vec3 farFog = max(vec3(0.0), totalScattering - nearScattering);
	vec3 result = (background * totalTransmittance + farFog) * cloudTransmittance
				+ cloudRgb * nearTransmittance
				+ nearScattering;

	outColor = vec4(result, 1.0);
}
