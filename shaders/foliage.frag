#version 460
#include "bindless.glsl"
#include "common.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in vec4 inColor;
layout(location = 4) flat in uint inMaterialType;
layout(location = 5) in float inFade;

layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outAlbedo;

void main() {
	float coverage = inFade;
	if (inMaterialType == 1u) { // Fern: boidish serrated leaflet gaps along frond edges
		float u = inUV.x * 2.0 - 1.0;
		float v = inUV.y;
		float distFromCenter = abs(u);
		if (distFromCenter > 0.15) {
			float leafletLine = sin(v * 60.0 - distFromCenter * 5.0);
			float leafMask = smoothstep(-0.2, 0.2, leafletLine);
			if (leafMask < 0.3) {
				discard;
			}
		}
	}

	if (bayerDither4x4(gl_FragCoord.xy) >= coverage) {
		discard;
	}

	vec3 relPos = inWorldPos - uCameraPosition.xyz;
	float roughness = 0.5;
	vec3 finalAlbedo = inColor.rgb;
	vec3 finalNormal = inNormal;
	if (inMaterialType == 0u) {
		// finalAlbedo = mix(vec3(0.0), inColor.rgb, 1.0-smoothstep(0.0, 0.99, distance(vec2(0.5), inUV)));
		// finalAlbedo = mix(0.5+0.5*sin(vec3(inUV.y+inWorldPos*10)+vec3(uTime/2, uTime/3, uTime/5)), inColor.rgb, smoothstep(0, 0.5, 1.0-abs(inUV.x*2.0 - 1.0)));
		float centerDist = abs(inUV.x*2.0 - 1.0);
		finalAlbedo = mix(0.5*inColor.rgb, inColor.rgb, smoothstep(0, 0.5, 1.0-centerDist));
		finalNormal = vec3(sin(centerDist*0.5), 0.15, -cos(centerDist*0.5));
		roughness *= smoothstep(0.0, 0.5, 1.0-inUV.y);
		// finalAlbedo = vec3(dFdx(centerDist));
	} else if (inMaterialType == 1u) {        // Fern
		float centerDist = abs(inUV.x*2.0 - 1.0);
		finalAlbedo = mix(0.75*inColor.rgb, inColor.rgb, smoothstep(0, 0.25, 1.0-centerDist));
		// finalNormal = vec3(sin(centerDist*0.5), 0.15, -cos(centerDist*0.5));
		roughness = 0.6;
	} else if (inMaterialType == 2u) { // Flower
		roughness = 0.3;
	} else if (inMaterialType == 3u) { // Rock
		roughness = 0.85;
	} else if (inMaterialType == 4u) { // Seaweed
		roughness = 0.25;
	} else if (inMaterialType == 5u) { // Bush
		roughness = 0.6;
	} else if (inMaterialType == 6u) { // Tree Bark / Trunk
		roughness = 0.8;
	} else if (inMaterialType == 7u) { // Tree Leaves / Canopy
		roughness = 0.5;
	} else if (inMaterialType == 8u) { // Cactus
		roughness = 0.4;
	}
	// OrganicPlateData mCell = getOrganicPlate(inUV*(0.5+0.5*cross_noise_fbm(vec3(inUV,0)*0.00001, 2, sin(uTime+0.5*dot_noise(vec3(inUV,0)*0.05, uTime))*0.001).xz), 50.0, 3.0);

	// .a is emissivity (deferred.frag reads gPosition.a as material.emissivity) -- foliage isn't
	// emissive, matching terrain.frag's own outPosition.a = 0.0. This was 1.0, making every
	// foliage pixel add its full albedo on top of the lit result unconditionally, bypassing
	// shadow and ambient entirely regardless of height -- the reported "foliage always fully lit
	// even at ground level."
	outPosition = vec4(relPos, 0.0);
	vec3 N = normalize(finalNormal);
	outNormal = vec4(N, roughness);
		// outAlbedo = vec4(inColor.rgb*smoothstep(0, 0.05, mCell.edgeDist), inColor.a);
	outAlbedo = vec4(finalAlbedo.rgb, 1.0);
}
