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
	float zTex = clamp((zNorm * 63.0) / 64.0 + dither, 0.0, 1.0);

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
	vec3 relPos = worldRayDir * d;

	vec3 scattering;
	if (d <= kFroxelCascadeRanges[0]) {
		vec3 t0 = vec3(1.0);
		vec4 s0 = sampleFroxelCascade(0, relPos, ditherOffset, t0);
		scattering = s0.rgb;
		outTransmittance = t0;
	} else if (d <= kFroxelCascadeRanges[1]) {
		float blend = smoothstep(kFroxelCascadeRanges[0] * 0.7, kFroxelCascadeRanges[0], d);
		vec3 t0 = vec3(1.0), t1 = vec3(1.0);
		vec4 s0 = sampleFroxelCascade(0, relPos, ditherOffset, t0);
		vec4 s1 = sampleFroxelCascade(1, relPos, ditherOffset, t1);
		scattering = mix(s0.rgb, s1.rgb, blend);
		outTransmittance = mix(t0, t1, blend);
	} else {
		float blend = smoothstep(kFroxelCascadeRanges[1] * 0.7, kFroxelCascadeRanges[1], d);
		vec3 t1 = vec3(1.0), t2 = vec3(1.0);
		vec4 s1 = sampleFroxelCascade(1, relPos, ditherOffset, t1);
		vec4 s2 = sampleFroxelCascade(2, relPos, ditherOffset, t2);
		scattering = mix(s1.rgb, s2.rgb, blend);
		outTransmittance = mix(t1, t2, blend);
	}
	return scattering;
}

void main() {
	// vec3 background = vec3(1,0,1);//SAMPLE_NEAREST(push.hdrColorIndex, inUV).rgb;
	vec3 background = SAMPLE_NEAREST(push.hdrColorIndex, inUV).rgb;

	vec3 cloudRgb = SAMPLE_NEAREST(push.cloudColorIndex, inUV).rgb;
	vec3 cloudTransmittance = SAMPLE_NEAREST(push.cloudTransmittanceIndex, inUV).rgb;

	vec4  albedo = SAMPLE_NEAREST(push.gAlbedoIndex, inUV);
	vec3  gRelPos = SAMPLE_NEAREST(push.gPositionIndex, inUV).rgb;
	float cloudDepthMoment = SAMPLE_NEAREST(push.cloudMomentsIndex, inUV).w;
	if (albedo.a >= 0.01 && (cloudDepthMoment < 0.0 || length(gRelPos) < cloudDepthMoment)) {
		cloudTransmittance = vec3(1.0);
		cloudRgb = vec3(0.0);
	}

	float ditherOffset = (getBayer8x8Dither(ivec2(gl_FragCoord.xy)) - 0.5) / 64.0;
	vec3  relPos = gRelPos;
	float rayDist = length(relPos);
	bool  hasSurface = rayDist > 0.01;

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

	vec3 totalTransmittance = vec3(1,1,1);
	// vec3 totalScattering = vec3(0.0);//sampleFogUpTo(worldRayDir, rayDist, ditherOffset, totalTransmittance);
	vec3 totalScattering = sampleFogUpTo(worldRayDir, rayDist, ditherOffset, totalTransmittance);

	float cloudDepth = (cloudDepthMoment > 0.0 && cloudDepthMoment < rayDist) ? cloudDepthMoment : rayDist;

	vec3 nearTransmittance = vec3(1.0);
	// vec3 nearScattering = vec3(0.0);//sampleFogUpTo(worldRayDir, cloudDepth, ditherOffset, nearTransmittance);
	vec3 nearScattering = sampleFogUpTo(worldRayDir, cloudDepth, ditherOffset, nearTransmittance);

	vec3 safeNearTransmittance = max(nearTransmittance, vec3(1e-4));
	vec3 farTransmittance = clamp(totalTransmittance / safeNearTransmittance, vec3(0.0), vec3(1.0));
	vec3 farScattering = max(vec3(0.0), (totalScattering - nearScattering) / safeNearTransmittance);

	vec3 result;
	if (hasSurface) {
		result = background * farTransmittance + farScattering;
		result = result * cloudTransmittance + cloudRgb;
		result = result * nearTransmittance + nearScattering;
	} else {
		// background is already SkyViewLUT (full atmosphere); only apply froxel fog to the cloud-occluded share
		vec3 cloudOpacity = clamp(vec3(1.0) - cloudTransmittance, vec3(0.0), vec3(1.0));
		result = background * cloudTransmittance + (cloudRgb * nearTransmittance + nearScattering * cloudOpacity);
	}

	outColor = vec4(result, 1.0);
}
