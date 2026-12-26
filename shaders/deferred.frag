#version 460
#include "bindless.glsl"
#include "bindless_tlas.glsl"
#include "common.glsl"
#include "terrain.glsl"
#include "clustered_lighting.glsl"
#include "helpers/cloud_shadow.glsl"

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform DeferredPushConstants {
	uvec4 gridParams; // x = numLODs, y = meshletsPerRow, z = totalMeshlets, w = textureDim
	uint  gPositionIndex;
	uint  gNormalIndex;
	uint  gAlbedoIndex;
	uint  backgroundIndex;
	uint  clipmapIndex;
	uint  gDepthIndex;
	uint  minMaxIndex;
	uint  terrainBiomeIndex;
	uint  weatherStorageIdx;
	uint  gMaterialIndex;
	uint  skyViewIndex;
	uint  gtaoIndex;
	float aoDirectInfluence;
	uint  debugVisualizeGTAO;
	uint  cloudShadowIndex;
	uint  shadowMapIndex;
	uint  cpuLightsIndex;
	uint  gpuLightsIndex;
	uint  decorTlasIndex;
	uint  surfelGIIndex;
	float surfelGIIntensity;
	uint  debugVisualizeSurfelGI;
	uint  ambientProbeIndex;
} params;

void main() {
	vec4  albedo = SAMPLE_NEAREST(params.gAlbedoIndex, inUV);
	vec4  normalSample = SAMPLE_NEAREST(params.gNormalIndex, inUV);
	vec3  norm = normalSample.rgb;
	vec4  posSample = SAMPLE_NEAREST(params.gPositionIndex, inUV);
	vec3  relPos = posSample.rgb;
	vec3  pos = relPos + getCameraPos();
	vec3  hdrBg = SAMPLE_NEAREST(params.backgroundIndex, inUV).rgb;

	vec3 hdrColor;

	// If no surface rendered in gbuffer (albedo alpha is 0), show HDR background
	if (albedo.a < 0.01) {
		hdrColor = hdrBg;
	} else {
		vec4 matSample = SAMPLE_NEAREST(params.gMaterialIndex, inUV);

		float metallic   = matSample.r;
		float roughness  = matSample.g > 0.0 ? matSample.g : 0.7;
		float glint      = matSample.b;
		float ao         = normalSample.a > 0.0 ? normalSample.a : 1.0;
		float emissivity = posSample.a;

		if (params.debugVisualizeGTAO != 0u) {
			float sampledGTAO = params.gtaoIndex > 0u ? SAMPLE_NEAREST(params.gtaoIndex, inUV).r : 1.0;
			outColor = vec4(vec3(sampledGTAO), 1.0);
			return;
		}
		if (params.debugVisualizeSurfelGI != 0u) {
			vec3 sampledGI = params.surfelGIIndex > 0u
				? SAMPLE_NEAREST(params.surfelGIIndex, inUV).rgb * params.surfelGIIntensity
				: vec3(0.0);
			outColor = vec4(sampledGI, 1.0);
			return;
		}

		// GlintSample materialGlintSample = glintSampleFromOffsetUV(inWorldPos.xz, getCameraPos().xz);
		GlintSample materialGlintSample = glintSampleFromWorldTriplanar(relPos, norm, getCameraPos());
		GlintProperties materialGlint = glintPropertiesRelative(
			glint,
			mix(100.0, 120.0, roughness),   // facets per m^2
			0.5,  // micro_roughness as fraction of macro alpha
			0.75,   // pixel filter size
			1.0
		);

		Material material = materialCreate(albedo.rgb, roughness, metallic, ao, emissivity, materialGlint, materialGlintSample);

		// Aerial perspective / underwater extinction is applied uniformly in AtmosphereCompositeNode.
		hdrColor = evaluateClusteredLightContributionPBR(
			pos,
			norm,
			material,
			params.skyViewIndex,
			params.weatherStorageIdx,
			params.gtaoIndex,
			inUV,
			params.aoDirectInfluence,
			params.minMaxIndex,
			params.gridParams,
			params.cpuLightsIndex,
			params.gpuLightsIndex,
			params.shadowMapIndex,
			params.cloudShadowIndex,
			params.decorTlasIndex,
			params.surfelGIIndex,
			params.surfelGIIntensity,
			params.ambientProbeIndex
		).color;
	}

	outColor = vec4(hdrColor, 1.0);
}
