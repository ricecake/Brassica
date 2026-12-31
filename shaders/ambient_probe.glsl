#ifndef BRASSICA_AMBIENT_PROBE_GLSL
#define BRASSICA_AMBIENT_PROBE_GLSL

#include "bindless.glsl"
#include "lighting.glsl"
#include "atmosphere/common.glsl"
#include "helpers/octahedral.glsl"
#include "helpers/whittaker.glsl"

// 96 bytes total — matches persistent AmbientProbeBuffer (std430).
struct AmbientProbeData {
	vec4 shR;             // xyz: pre-scaled L1 (x, y, z), w: DC (E / PI)
	vec4 shG;             // xyz: pre-scaled L1 (x, y, z), w: DC (E / PI)
	vec4 shB;             // xyz: pre-scaled L1 (x, y, z), w: DC (E / PI)
	vec4 skySummary;      // rgb: cosine-weighted upper sky+cloud (E / PI), a: mean upper cloud T_bar
	vec4 groundUpwelling; // rgb: closed-form two-slab L_upwelling (E / PI), a: regional ground albedo lum
	vec4 cloudMeta;       // x: sunCloudT, y: horizonSinY, z: camDeckFrac (0=below, 1=above), w: frameIndex
};

layout(std430, set = 1, binding = 6) buffer AmbientProbeBufferArray {
	AmbientProbeData data;
}
uAmbientProbes[];

// Exact geometric horizon sine(elevation) on the pseudo-spherical planet.
float ambientHorizonSinY(vec3 camPos) {
	vec3  planetCenter = vec3(0.0, -FAKE_PLANET_RADIUS, 0.0);
	float r = length(camPos - planetCenter);
	float alt = (dot(camPos, camPos) + 2.0 * FAKE_PLANET_RADIUS * camPos.y) / (r + FAKE_PLANET_RADIUS);
	float hPos = max(alt, 0.0);
	return -sqrt(hPos * (2.0 * FAKE_PLANET_RADIUS + hPos)) / (FAKE_PLANET_RADIUS + hPos);
}

// Regional diffuse surface albedo proxy for upwelling (blend snow/ocean/biome as needed).
vec3 ambientEstimateGroundAlbedo(vec3 worldPos, uint weatherIndex) {
	vec3 baseAlbedo = vec3(0.18, 0.20, 0.14);
	if (weatherIndex > 0u) {
		vec3 planetDir = normalize(worldPos - vec3(0.0, -FAKE_PLANET_RADIUS, 0.0));
		vec2 octUV = directionToOctahedralUV(planetDir);
		vec4 weather = SAMPLE_LINEAR(weatherIndex, octUV);
		WhittakerBiome biome = evaluateWhittakerBiome(weather.y, weather.z, weather.a, weather.g);
		baseAlbedo = biome.color;
	}
	return clamp(baseAlbedo, vec3(0.04), vec3(0.78));
}

// Closed-form infinite-bounce two-slab radiosity (ground <-> cloud base).
// Inputs are in pre-exposure linear HDR radiance / (E / PI) units matching Surfel GI.
vec3 evalAmbientGroundUpwelling(
	vec3  groundAlbedo,
	vec3  sunRadiance,
	float sunUp,
	float sunCloudT,
	vec3  clearSkyDown,
	float meanCloudT,
	float cloudBaseReflectance, // typically 0.50 - 0.65 for water clouds
	float bounceScale
) {
	const float kInvPi = 0.318309886;
	float cloudOpacity = clamp(1.0 - meanCloudT, 0.0, 1.0);
	float sunFactor = max(sunUp, 0.0);

	// Primary un-bounced diffuse sky+cloud downwelling (kept independent of CloudOverheadProbe).
	vec3 directDown = sunRadiance * (sunFactor * sunCloudT * kInvPi);
	const float kNominalSunLum = 23.21; // lum(vec3(25.0, 23.0, 20.0))
	float lightLum   = dot(max(sunRadiance, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
	float lightScale = clamp(lightLum / kNominalSunLum, 0.0, 2.0);
	vec3  lightTint  = (lightLum > 1e-5) ? (sunRadiance / lightLum) : vec3(1.0);

	float overcastBaseLum = mix(0.10, 0.38, sunFactor) * smoothstep(-0.08, 0.08, sunUp) * lightScale;
	vec3 overcastDown = mix(vec3(0.74, 0.80, 0.88), vec3(1.0, 0.96, 0.90), smoothstep(0.05, 0.30, sunUp))
		* lightTint * (overcastBaseLum * cloudOpacity);
	vec3 primaryDown = directDown + clearSkyDown * meanCloudT + overcastDown;

	// Geometric series: 1 / (1 - rho_g * rho_c * (1 - T_bar)), clamped so extreme snow can never diverge.
	float rhoG = clamp(dot(groundAlbedo, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.80);
	float rhoC = clamp(cloudBaseReflectance, 0.0, 0.75);
	float denom = max(1.0 - rhoG * rhoC * cloudOpacity, 0.45);
	return (groundAlbedo * primaryDown / denom) * bounceScale;
}

// DC-preserving non-negative L1 SH evaluation (returns diffuse irradiance / PI).
float evalL1SHChannel(vec4 sh, vec3 n) {
	float R0 = max(sh.w, 0.0);
	vec3  R1 = sh.xyz;
	float lenR1 = length(R1);
	if (lenR1 > R0 && lenR1 > 1e-6) {
		R1 *= (R0 / lenR1);
	}
	return max(R0 + dot(R1, n), 0.0);
}

vec3 evalAmbientSH(uint ambientProbeIdx, vec3 normal) {
	if (ambientProbeIdx == 0u) {
		return uAmbientLight.rgb;
	}
	AmbientProbeData p = uAmbientProbes[nonuniformEXT(ambientProbeIdx)].data;
	return vec3(
		evalL1SHChannel(p.shR, normal),
		evalL1SHChannel(p.shG, normal),
		evalL1SHChannel(p.shB, normal)
	);
}

vec3 evalAmbientIsotropic(uint ambientProbeIdx) {
	if (ambientProbeIdx == 0u) {
		return uAmbientLight.rgb;
	}
	AmbientProbeData p = uAmbientProbes[nonuniformEXT(ambientProbeIdx)].data;
	return max(vec3(p.shR.w, p.shG.w, p.shB.w), vec3(0.0));
}

vec3 evalAmbientGroundBounce(uint ambientProbeIdx) {
	if (ambientProbeIdx == 0u) {
		return vec3(0.0);
	}
	return max(uAmbientProbes[nonuniformEXT(ambientProbeIdx)].data.groundUpwelling.rgb, vec3(0.0));
}

float evalAmbientCloudTransmittance(uint ambientProbeIdx) {
	if (ambientProbeIdx == 0u) {
		return 1.0;
	}
	return clamp(uAmbientProbes[nonuniformEXT(ambientProbeIdx)].data.skySummary.a, 0.0, 1.0);
}

#endif // BRASSICA_AMBIENT_PROBE_GLSL
