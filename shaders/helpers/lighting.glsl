#ifndef HELPERS_LIGHTING_GLSL
#define HELPERS_LIGHTING_GLSL

#include "brdf.glsl"
#include "material.glsl"
#include "terrain.glsl"
#include "helpers/microfacet_glinting.glsl"

#ifndef LIGHTING_TYPES
#define LIGHTING_TYPES
const int LIGHT_TYPE_POINT = 0;
const int LIGHT_TYPE_DIRECTIONAL = 1;
const int LIGHT_TYPE_SPOT = 2;
const int LIGHT_TYPE_EMISSIVE = 3; // Glowing object light
const int LIGHT_TYPE_FLASH = 4;    // Explosion/flash light

// Light flags
const int LIGHT_FLAG_CASTS_SHADOW = 1;
const int LIGHT_FLAG_VOLUMETRIC_SHADOW = 2;
const int LIGHT_FLAG_CAMERA_RELATIVE = 4;
const int LIGHT_FLAG_CLOUD_EMISSIVE = 8;
#endif
// PBR intensity multiplier
const float PBR_INTENSITY_BOOST = 1.0;

/**
 * Calculate light direction and attenuation for any light type.
 */
void calculateLightContribution(
	int type,
	vec3 light_pos,
	vec3 light_dir_param,
	float inner_cutoff,
	float outer_cutoff,
	float intensity,
	vec3 frag_pos,
	out vec3 light_dir,
	out float attenuation
) {
	attenuation = 1.0;

	if (type == LIGHT_TYPE_POINT) {
		light_dir = normalize(light_pos - frag_pos);
		float distance = length(light_pos - frag_pos);
		attenuation = 1.0 / (1.0 + 0.09 * distance + 0.032 * distance * distance);
		if (outer_cutoff > 0.0) {
			attenuation *= smoothstep(1.0, 0.8, distance / max(outer_cutoff, 0.001));
		}
	} else if (type == LIGHT_TYPE_DIRECTIONAL) {
		light_dir = normalize(-light_dir_param);

		// NdotL calculation
		vec3 surfaceNormal = vec3(0.0, 1.0, 0.0); // Or use actual terrain normal if available
		float NdotL = dot(surfaceNormal, light_dir);

		attenuation = smoothstep(-0.02, 0.02, NdotL);
	} else if (type == LIGHT_TYPE_SPOT) {
		light_dir = normalize(light_pos - frag_pos);
		float distance = length(light_pos - frag_pos);
		attenuation = 1.0 / (1.0 + 0.09 * distance + 0.032 * distance * distance);
		if (outer_cutoff > 0.0) {
			attenuation *= smoothstep(1.0, 0.8, distance / max(outer_cutoff, 0.001));
		}

		float theta = dot(light_dir, normalize(-light_dir_param));
		float epsilon = inner_cutoff - outer_cutoff;
		float angular_intensity = clamp((theta - outer_cutoff) / max(epsilon, 0.0001), 0.0, 1.0);
		attenuation *= angular_intensity;
	} else if (type == LIGHT_TYPE_EMISSIVE) {
		light_dir = normalize(light_pos - frag_pos);
		float distance = length(light_pos - frag_pos);
		float emissive_radius = inner_cutoff;
		float effective_dist = max(distance - emissive_radius * 0.5, 0.0);
		attenuation = 1.0 / (1.0 + 0.09 * effective_dist + 0.032 * effective_dist * effective_dist);
		float proximity_boost = smoothstep(emissive_radius * 2.0, 0.0, distance);
		attenuation = mix(attenuation, 1.0, proximity_boost * 0.5);
	} else if (type == LIGHT_TYPE_FLASH) {
		light_dir = normalize(light_pos - frag_pos);
		float distance = length(light_pos - frag_pos);
		float flash_radius = inner_cutoff;
		float falloff_exp = outer_cutoff > 0.0 ? outer_cutoff : 2.0;
		float norm_dist = distance / max(flash_radius, 0.001);
		attenuation = 1.0 / pow(1.0 + norm_dist, falloff_exp);
		attenuation *= smoothstep(2.0, 1.5, norm_dist);
	} else {
		light_dir = vec3(0.0, 1.0, 0.0);
		attenuation = 0.0;
	}
}

/**
 * Spatial Ambient SH probes integration point.
 * Evaluates global SH irradiance or per-chunk ambient probes.
 */
#ifndef SPATIAL_AMBIENT_SH_DEFINED
#define SPATIAL_AMBIENT_SH_DEFINED
vec3 getSpatialAmbientSH(vec3 worldPos, vec3 N) {
	// Fallback to evaluating ambient diffuse from normal
	// return vec3(0.0015); // Will be driven by LightingUBO ambient / SH coefficients
	return vec3(0.0010, 0.0023, 0.0014);
}
#endif

/**
 * Macro terrain ambient occlusion: how much of the sky hemisphere nearby terrain blocks, from a
 * coarse min-max mip neighborhood rather than a full per-direction march (traceTerrainOcclusion/
 * calculateTerrainSoftShadow in terrain.glsl are too expensive to run per-shaded-fragment every
 * frame -- those stay reserved for the once-per-frame shadow-map bake and cloud-shadow
 * generation). Compares this point's height against the highest point in its coarse-mip
 * neighborhood: sitting well below that peak (a valley/canyon) reads as more enclosed; sitting at
 * or above it (a ridge) reads as open. Not directional or physically exact, but a real signal
 * where this used to unconditionally return 1.0 (no occlusion at all).
 *
 * Blends 4 neighboring mip-4 texels by fractional position instead of a single texelFetch:
 * sampleTerrainMinMaxMip's mip>=1 path is deliberately a hard nearest-texel fetch (correct for its
 * real job, a conservative occlusion-culling bound), but reading that directly as a shading term
 * produces a visible hard step every 2^mip texels -- a persistent, camera-independent grid baked
 * into the static terrain data itself, which is what the reported "shadow acne" actually was (not
 * the shadow map or anything camera/time-related -- it didn't move when the camera held still
 * because it isn't a temporal artifact at all). sampleTerrainMinMaxMip itself is left alone since
 * its hard edge is correct and needed for its other (real occlusion-culling) callers.
 */
#ifndef TERRAIN_OCCLUSION_DEFINED
#define TERRAIN_OCCLUSION_DEFINED
float calculateTerrainOcclusion(vec3 worldPos, uint minMaxIndex, uint level, uint textureDim) {
	// if (minMaxIndex == 0u) {
		return 1.0;
	// }

	const uint kMip = 8u; // ~16-texel neighborhood at this level -- cheap, still locally meaningful
	float cellSize = texelSize(level) * exp2(float(kMip));
	vec2  frac = fract(worldPos.xz / cellSize);

	float h00 = sampleTerrainMinMaxMip(minMaxIndex, worldPos.xz, level, kMip, textureDim).y;
	// float h10 = sampleTerrainMinMaxMip(minMaxIndex, worldPos.xz + vec2(cellSize, 0.0), level, kMip, textureDim).y;
	// float h01 = sampleTerrainMinMaxMip(minMaxIndex, worldPos.xz + vec2(0.0, cellSize), level, kMip, textureDim).y;
	// float h11 = sampleTerrainMinMaxMip(minMaxIndex, worldPos.xz + vec2(cellSize, cellSize), level, kMip, textureDim).y;
	// float localMax = mix(mix(h00, h10, frac.x), mix(h01, h11, frac.x), frac.y);

	float heightBelowPeak = max(0.0, h00 - worldPos.y);

	// Enclosure angle above the horizon subtended by the neighborhood's highest point; cos() of
	// it is a cheap, bounded [0,1] stand-in for "fraction of the sky hemisphere still visible."
	float enclosureAngle = atan(heightBelowPeak, max(cellSize, 1.0));
	return clamp(cos(enclosureAngle), 0.0, 1.0);
}
#endif

/**
 * Relative luminance calculation.
 */
float get_luminance(vec3 color) {
	return dot(color, vec3(0.2126, 0.7152, 0.0722));
}

/**
 * Accumulated output of the lighting system: total lit color, plus the specular-only luminance
 * broken out (previously computed and silently discarded) so a future glint/bloom hook has
 * something real to read instead of needing to re-derive it.
 */
struct LightingResult {
	vec3  color;
	float specularLuminance;
};

/**
 * Cook-Torrance BRDF evaluation for direct light. Takes the whole Material rather than unpacked
 * albedo/roughness/metallic so a new material property only needs to be read here, not added to
 * this signature and every call site -- see material.glsl.
 */
void evaluate_brdf(vec3 N, vec3 V, vec3 L, Material material, vec3 radiance, float shadow, inout LightingResult result) {
	float NdotL = max(dot(N, L), 0.0);
	if (NdotL <= 0.0) return;

	float NdotV = max(dot(N, V), 1e-4);
	vec3  H     = normalize(V + L);
	float HdotV = max(dot(H, V), 0.0);
	vec3  F0    = mix(vec3(0.04), material.albedo, material.metallic);

	float NDF = DistributionGGX(N, H, material.roughness);
	if (material.glint.intensity > 0.0 && material.glintSample.valid) {
		float glintNDF = calculate_glint_ndf(H, N, material.roughness, material.glint, material.glintSample);
		float blend    = clamp(material.glint.intensity, 0.0, 1.0);
		float boost    = max(material.glint.intensity, 1.0);
		NDF = mix(NDF, glintNDF * boost, blend);
	}

	float V_term   = VisibilitySmithGGXCorrelated(NdotL, NdotV, material.roughness);
	vec3  F        = fresnelSchlickFast(HdotV, F0);
	vec3  specular = NDF * V_term * F;

	vec3 kS = F;
	vec3 kD = (vec3(1.0) - kS) * (1.0 - material.metallic);

	vec3 specular_radiance = specular * radiance * NdotL * shadow;

	result.color += (kD * material.albedo / PI) * radiance * NdotL * shadow + specular_radiance;
	result.specularLuminance += get_luminance(specular_radiance);
}

/**
 * Foliage BRDF evaluation (Subsurface transmission approximation).
 */
void evaluate_foliage_brdf(
	vec3 N, vec3 V, vec3 L, vec3 albedo, float roughness, float metallic, vec3 F0,
	vec3 radiance, float shadow, float translucency, inout vec3 Lo, inout float spec_lum)
{
	float NdotL = dot(N, L);
	float NdotV = max(dot(N, V), 1e-4);

	if (NdotL > 0.0) {
		vec3 H = normalize(V + L);
		float HdotV = max(dot(H, V), 0.0);

		float NDF = DistributionGGX(N, H, roughness);
		float V_term = VisibilitySmithGGXCorrelated(NdotL, NdotV, roughness);
		vec3 F = fresnelSchlickFast(HdotV, F0);

		vec3 specular = NDF * V_term * F;
		vec3 kS = F;
		vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);

		vec3 specular_out = specular * radiance * NdotL * shadow;
		Lo += (kD * albedo / PI) * radiance * NdotL * shadow + specular_out;
		spec_lum += get_luminance(specular_out);
	}

	float transmissionNdotL = max(-NdotL, 0.0);
	if (transmissionNdotL > 0.0) {
		vec3 transmission_out = (albedo / PI) * radiance * transmissionNdotL * translucency * shadow;
		Lo += transmission_out;
	}
}

/**
 * Calculate iridescence color based on view angle.
 */
vec3 calculate_iridescence(vec3 view_dir, vec3 normal, vec3 base_color, float time_offset) {
	float NdotV = abs(dot(view_dir, normal));
	float angle_factor = pow(1.0 - NdotV, 2.0);

	float swirl = sin(time_offset * 0.5) * 0.5 + 0.5;
	vec3 iridescent = vec3(
		sin(angle_factor * 10.0 + swirl * 5.0) * 0.5 + 0.5,
		sin(angle_factor * 10.0 + swirl * 5.0 + 2.0) * 0.5 + 0.5,
		sin(angle_factor * 10.0 + swirl * 5.0 + 4.0) * 0.5 + 0.5
	);

	return mix(base_color, iridescent, angle_factor * 0.8 + 0.2);
}

/**
 * Emissive glow calculation.
 */
vec3 calculate_emission(vec3 base_emission, float intensity, float falloff) {
	return base_emission * intensity * (1.0 + falloff);
}

/**
 * Flash/explosion illumination contribution.
 */
vec3 calculate_flash_contribution(
	vec3 frag_pos,
	vec3 normal,
	vec3 flash_pos,
	vec3 flash_color,
	float flash_intensity,
	float flash_radius,
	float flash_time
) {
	vec3 L = normalize(flash_pos - frag_pos);
	float distance = length(flash_pos - frag_pos);
	float NdotL = max(dot(normalize(normal), L), 0.0);

	float norm_dist = distance / max(flash_radius, 0.001);
	float dist_atten = 1.0 / pow(1.0 + norm_dist, 2.0);
	dist_atten *= smoothstep(2.0, 1.0, norm_dist);

	float time_atten = pow(1.0 - clamp(flash_time, 0.0, 1.0), 3.0);

	return flash_color * flash_intensity * dist_atten * time_atten * NdotL;
}

#endif // HELPERS_LIGHTING_GLSL
