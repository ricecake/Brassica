#ifndef HELPERS_MATERIAL_GLSL
#define HELPERS_MATERIAL_GLSL

const float DEFAULT_MICROFACET_ROUGHNESS = 0.01; // Archetype default (good range: ~[0.001, 0.1] absolute)
const float DEFAULT_PIXEL_FILTER_SIZE    = 0.7;  // Archetype default (good range: ~[0.5, 1.2])

/**
 * Appearance parameters for Kemppinen et al. (SIGGRAPH Asia 2025) glinty NDFs.
 */
struct GlintProperties {
	float intensity;          // [0, 1] blends GGX -> glint NDF (0 disables); >1 boosts peak past GGX
	float density;            // Facets per unit UV^2 (N); <= 0 auto-derives from macro roughness
	float micro_roughness;    // Microfacet alpha; <= 0 uses mode default
	float filter_size;        // Pixel filter width; <= 0 uses DEFAULT_PIXEL_FILTER_SIZE
	float scale;              // UV frequency multiplier; <= 0 uses 1.0
	bool  relative_roughness; // false: absolute alpha (archetype semantics); true: fraction of macro alpha
};

/**
 * Per-fragment spatial coordinates, screen-space Jacobian, and footprint for glint evaluation.
 */
struct GlintSample {
	vec2  uv;        // Hashing/placement UV (may include world/time offset, prior to glint.scale)
	mat2  uv_J;      // Screen-space Jacobian mat2(dFdx(continuousUV), dFdy(continuousUV))
	float footprint; // Major-axis UV footprint estimate (matches glint_QueryLod)
	bool  valid;     // False skips glint evaluation (e.g., non-fragment stage or zero derivatives)
};

// ---------------------------------------------------------------------------
// GlintProperties constructors & blending
// ---------------------------------------------------------------------------

GlintProperties glintPropertiesDisabled() {
	return GlintProperties(0.0, 0.0, 0.0, 0.0, 1.0, false);
}

GlintProperties glintProperties(
	float intensity,
	float density,
	float micro_roughness,
	float filter_size,
	float scale
) {
	return GlintProperties(intensity, density, micro_roughness, filter_size, scale, false);
}

GlintProperties glintPropertiesDefault(float intensity) {
	return GlintProperties(intensity, 0.0, DEFAULT_MICROFACET_ROUGHNESS, DEFAULT_PIXEL_FILTER_SIZE, 1.0, false);
}

// Ideal for surfaces whose macro roughness varies continuously per pixel (e.g., distance-filtered water).
GlintProperties glintPropertiesRelative(
	float intensity,
	float density,
	float rel_micro_roughness,
	float filter_size,
	float scale
) {
	return GlintProperties(intensity, density, rel_micro_roughness, filter_size, scale, true);
}

GlintProperties mixGlintProperties(GlintProperties a, GlintProperties b, float t) {
	GlintProperties res;
	res.intensity       = mix(a.intensity, b.intensity, t);
	res.density         = mix(a.density, b.density, t);
	res.micro_roughness = mix(a.micro_roughness, b.micro_roughness, t);
	res.filter_size     = mix(a.filter_size, b.filter_size, t);
	res.scale           = mix(a.scale, b.scale, t);
	if (a.intensity <= 0.0) {
		res.relative_roughness = b.relative_roughness;
	} else if (b.intensity <= 0.0) {
		res.relative_roughness = a.relative_roughness;
	} else {
		res.relative_roughness = (t < 0.5) ? a.relative_roughness : b.relative_roughness;
	}
	return res;
}

// ---------------------------------------------------------------------------
// GlintSample / UV / Jacobian / footprint helpers
// ---------------------------------------------------------------------------

float glintFootprint(mat2 uv_J) {
	return max(length(uv_J[0]), length(uv_J[1]));
}

float glintFootprintArea(mat2 uv_J) {
	return abs(determinant(uv_J));
}

GlintSample glintSampleDisabled() {
	return GlintSample(vec2(0.0), mat2(0.0), 0.0, false);
}

GlintSample glintSampleFromJacobian(vec2 uv, mat2 uv_J) {
	float fp = glintFootprint(uv_J);
	return GlintSample(uv, uv_J, fp, fp > 1e-7);
}

// Call above any early return or discard so quad derivatives remain well-defined.
GlintSample glintSampleFromUV(vec2 uv) {
#ifdef FRAGMENT_SHADER
	mat2 uv_J = mat2(dFdx(uv), dFdy(uv));
	return glintSampleFromJacobian(uv, uv_J);
#else
	return glintSampleDisabled();
#endif
}

// Computes derivatives on small continuousUV (e.g., camera-relative inWorldPos.xz)
// before adding world/time offset so dFdx/dFdy avoid float32 cancellation.
// Call above any early return or discard.
GlintSample glintSampleFromOffsetUV(vec2 continuousUV, vec2 uvOffset) {
#ifdef FRAGMENT_SHADER
	mat2 uv_J = mat2(dFdx(continuousUV), dFdy(continuousUV));
	return glintSampleFromJacobian(continuousUV + uvOffset, uv_J);
#else
	return glintSampleDisabled();
#endif
}

// Dominant-plane projection for arbitrary 3D geometry (terrain, rocks, snow).
// Derivatives are taken on 3D relPos unconditionally before the branch.
// Call above any early return or discard.
GlintSample glintSampleFromWorldTriplanar(vec3 relPos, vec3 N, vec3 worldOffset) {
#ifdef FRAGMENT_SHADER
	vec3 dPdx = dFdx(relPos);
	vec3 dPdy = dFdy(relPos);
	vec3 absPos = relPos + worldOffset;
	vec3 aN = abs(N);

	vec2 uv;
	mat2 uv_J;
	if (aN.y >= aN.x && aN.y >= aN.z) {
		uv   = absPos.xz;
		uv_J = mat2(dPdx.xz, dPdy.xz);
	} else if (aN.x >= aN.z) {
		uv   = absPos.zy;
		uv_J = mat2(dPdx.zy, dPdy.zy);
	} else {
		uv   = absPos.xy;
		uv_J = mat2(dPdx.xy, dPdy.xy);
	}
	return glintSampleFromJacobian(uv, uv_J);
#else
	return glintSampleDisabled();
#endif
}

// ---------------------------------------------------------------------------
// Material & constructors
// ---------------------------------------------------------------------------

struct Material {
	vec3            albedo;
	float           roughness;
	float           metallic;
	float           ao;
	float           emissivity;
	GlintProperties glint;
	GlintSample     glintSample;
};

Material materialDefault() {
	return Material(
		vec3(1.0),
		0.7,
		0.0,
		1.0,
		0.0,
		glintPropertiesDisabled(),
		glintSampleDisabled()
	);
}

Material materialCreate(vec3 albedo, float roughness, float metallic, float ao, float emissivity) {
	return Material(
		albedo,
		roughness,
		metallic,
		ao,
		emissivity,
		glintPropertiesDisabled(),
		glintSampleDisabled()
	);
}

Material materialCreate(vec3 albedo, float roughness, float metallic, float ao, float emissivity, float glintIntensity) {
	return Material(
		albedo,
		roughness,
		metallic,
		ao,
		emissivity,
		glintPropertiesDefault(glintIntensity),
		glintSampleDisabled()
	);
}

Material materialCreate(
	vec3            albedo,
	float           roughness,
	float           metallic,
	float           ao,
	float           emissivity,
	GlintProperties glint,
	GlintSample     glintSample
) {
	return Material(albedo, roughness, metallic, ao, emissivity, glint, glintSample);
}

Material materialWithGlint(Material m, GlintProperties glint, GlintSample glintSample) {
	m.glint       = glint;
	m.glintSample = glintSample;
	return m;
}

Material materialWithoutGlint(Material m) {
	m.glint.intensity = 0.0;
	m.glintSample.valid = false;
	return m;
}

#endif // HELPERS_MATERIAL_GLSL
