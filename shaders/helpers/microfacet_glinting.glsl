#ifndef MICROFACET_GLINTING_GLSL
#define MICROFACET_GLINTING_GLSL

#include "constants.glsl"
#include "helpers/material.glsl"

#ifndef PI
#define PI 3.14159265358979
#endif

/*
Code for "Evaluating and Sampling Glinty NDFs in Constant Time"
	(Pauli Kemppinen, Loïs Paulin, Théo Thonat, Jean-Marc Thiery, Jaakko Lehtinen and Tamy Boubekeur)
	presented at Siggraph Asia 2025. See https://perso.telecom-paristech.fr/boubek/papers/Glinty/
*/

const float GLINT_MAX_LOD = 12.0;

GlintProperties sanitize_glint_properties(GlintProperties g, float macro_roughness) {
	if (g.intensity <= 0.0) {
		g.intensity = 0.0;
		return g;
	}
	if (g.density <= 0.0) {
		g.density = mix(1000.0, 5000.0, clamp(macro_roughness, 0.0, 1.0));
	}
	if (g.micro_roughness <= 0.0) {
		g.micro_roughness = g.relative_roughness
			? 0.025
			: DEFAULT_MICROFACET_ROUGHNESS;
	}
	if (g.filter_size <= 0.0) {
		g.filter_size = DEFAULT_PIXEL_FILTER_SIZE;
	}
	if (g.scale <= 0.0) {
		g.scale = 1.0;
	}
	return g;
}

// Resolves effective absolute microfacet alpha for glint_ndf while keeping sigma_a bounded inside [0, 1]^2.
float resolve_glint_alpha(GlintProperties g, float macro_alpha) {
	float a = max(macro_alpha, 1e-4);
	if (g.relative_roughness) {
		return a * clamp(g.micro_roughness, 0.002, 0.25);
	}
	return min(g.micro_roughness, a * 0.25);
}

vec2 glint_lambert(vec3 v) {
	return v.xy * inversesqrt(max(1.0 + v.z, 1e-6));
}

vec3 glint_ndf_to_disk_ggx(vec3 v, float alpha) {
	float a = max(alpha, 1e-4);
	vec3 hemi = vec3(v.xy / a, max(v.z, 0.0));
	float denom = max(dot(hemi, hemi), 1e-12);
	vec2 v_disk = glint_lambert(hemi * inversesqrt(denom)) * 0.5 + 0.5;
	float jacobian_determinant = 1.0 / (a * a * denom * denom);
	return vec3(v_disk, jacobian_determinant);
}

mat2 glint_inv_quadratic(mat2 M) {
	float D = determinant(M);
	float safeD = (abs(D) >= 1e-12) ? D : ((D < 0.0) ? -1e-12 : 1e-12);
	vec2 c0 = M[0] / safeD;
	vec2 c1 = M[1] / safeD;
	float A = dot(c0, c0);
	float B = -dot(c0, c1);
	float C = dot(c1, c1);
	return mat2(C, B, B, A);
}

// Direct eigendecomposition of Sigma = uv_J * transpose(uv_J).
// Returns mat2(majorAxis * majorRadius, minorAxis * minorRadius), exact match to archetype uv_ellipsoid
// without matrix inversion or isotropic/rank-1 singularities.
mat2 glint_uv_ellipsoid(mat2 uv_J) {
	mat2 sigma = uv_J * transpose(uv_J);
	float a = sigma[0][0];
	float b = sigma[0][1];
	float c = sigma[1][1];

	float tr = 0.5 * (a + c);
	float halfDiff = 0.5 * (a - c);
	float disc = sqrt(halfDiff * halfDiff + b * b);

	float lam1 = max(tr + disc, 0.0);
	float detJ = determinant(uv_J);
	float lam2 = (lam1 > 1e-20)
		? clamp((detJ * detJ) / lam1, 0.0, lam1)
		: max(tr - disc, 0.0);

	vec2 v1 = (a >= c) ? vec2(lam1 - c, b) : vec2(b, lam1 - a);
	v1 = (dot(v1, v1) > 1e-30) ? normalize(v1) : vec2(1.0, 0.0);
	vec2 v2 = vec2(-v1.y, v1.x);

	return mat2(v1 * sqrt(lam1), v2 * sqrt(lam2));
}

float glint_QueryLod(mat2 uv_J, float filter_size) {
	float s0 = length(uv_J[0]);
	float s1 = length(uv_J[1]);
	return log2(max(max(s0, s1), 1e-6) * filter_size) + exp2(filter_size);
}

uvec2 glint_shuffle(uvec2 v) {
	v = v * 1664525u + 1013904223u;
	v.x += v.y * 1664525u;
	v.y += v.x * 1664525u;

	v = v ^ (v >> uvec2(16u));

	v.x += v.y * 1664525u;
	v.y += v.x * 1664525u;
	v = v ^ (v >> uvec2(16u));
	return v;
}

vec2 glint_rand(uvec2 v) {
	return vec2(glint_shuffle(v)) * (1.0 / 4294967296.0);
}

float glint_normal(mat2 cov, vec2 x) {
	float det = determinant(cov);
	if (det < 1e-20) return 0.0;
	return exp(-0.5 * dot(x, inverse(cov) * x)) / (sqrt(det) * 2.0 * PI);
}

float glint_gauss_iso(float var_a, vec2 x) {
	float invV = 1.0 / max(var_a, 1e-10);
	return exp(-0.5 * dot(x, x) * invV) * (invV / (2.0 * PI));
}

float glint_gauss_ortho(vec2 ax0, float s0, vec2 ax1, float s1, vec2 x) {
	float invS0 = 1.0 / max(s0, 1e-6);
	float invS1 = 1.0 / max(s1, 1e-6);
	float u0 = dot(x, ax0) * invS0;
	float u1 = dot(x, ax1) * invS1;
	return exp(-0.5 * (u0 * u0 + u1 * u1)) * (invS0 * invS1 / (2.0 * PI));
}

vec2 glint_Rand2D(vec2 x, vec2 y, float l, uint i) {
	uvec2 ux = floatBitsToUint(x + vec2(0.0));
	uvec2 uy = floatBitsToUint(y + vec2(0.0));
	uint  ul = floatBitsToUint(l + 0.0);
	return glint_rand(((ux >> 16u) | (ux << 16u)) ^ uy ^ ul ^ (i * 0x124u));
}

float glint_Rand1D(vec2 x, vec2 y, float l, uint i) {
	return glint_Rand2D(x, y, l, i).x;
}

// Bürmann series, see https://en.wikipedia.org/wiki/Error_function
float glint_erf(float x) {
	float e = exp(-x * x);
	return sign(x) * 2.0 * sqrt(max(1.0 - e, 0.0) / PI) * (sqrt(PI) * 0.5 + (31.0 / 200.0) * e - (341.0 / 8000.0) * e * e);
}

float glint_cdf(float x, float mu, float sigma) {
	float s = max(sigma, 1e-6);
	return 0.5 + 0.5 * glint_erf((x - mu) / (s * 1.41421356237));
}

float glint_integrate_interval(float x, float size, float mu, float stdev, float lower_limit, float upper_limit) {
	return glint_cdf(min(x + size, upper_limit), mu, stdev) - glint_cdf(max(x - size, lower_limit), mu, stdev);
}

float glint_integrate_box_iso(vec2 x, vec2 size, vec2 mu, float stdev, vec2 lower_limit, vec2 upper_limit) {
	return
		glint_integrate_interval(x.x, size.x, mu.x, stdev, lower_limit.x, upper_limit.x) *
		glint_integrate_interval(x.y, size.y, mu.y, stdev, lower_limit.y, upper_limit.y);
}

float glint_compensation_iso(vec2 x_a, vec2 base_i_a, float stdev_a, float res_a) {
	float containing = glint_integrate_box_iso(vec2(0.5), vec2(0.5), x_a, stdev_a, vec2(0.0), vec2(1.0));
	float explicitly_evaluated = glint_integrate_box_iso(base_i_a / res_a, vec2(1.0 / res_a), x_a, stdev_a, vec2(0.0), vec2(1.0));
	return max(0.0, containing - explicitly_evaluated);
}

/**
 * Evaluates the normalized glinty GGX NDF (same scale as DistributionGGX).
 * @param h             Half-vector in local tangent space (Z = macro normal).
 * @param alpha         GGX alpha (roughness^2) of the macro surface.
 * @param glint_alpha   Absolute microfacet alpha (glint sharpness).
 * @param uv            Scaled UV coordinates.
 * @param uv_J          Scaled UV Jacobian (raw or pre-orthogonalized by glint_uv_ellipsoid).
 * @param glint_density Microfacet spatial density N.
 * @param filter_size   Pixel filter size.
 */
float glint_ndf(vec3 h, float alpha, float glint_alpha, vec2 uv, mat2 uv_J, float glint_density, float filter_size) {
	if (h.z <= 1e-6 || glint_density <= 0.0) return 0.0;

	float a = max(alpha, 1e-4);
	vec3  x_a_and_d = glint_ndf_to_disk_ggx(h, a);
	vec2  x_a = x_a_and_d.xy;
	float d   = x_a_and_d.z;
	float ggx_D = d / PI;

	mat2  uv_E  = glint_uv_ellipsoid(uv_J);
	float rawR0 = length(uv_E[0]);
	float rawR1 = length(uv_E[1]);
	if (rawR0 < 1e-7) return ggx_D;

	vec2  ax0 = uv_E[0] / rawR0;
	vec2  ax1 = (rawR1 >= 1e-7) ? (uv_E[1] / rawR1) : vec2(-ax0.y, ax0.x);
	float s0  = max(rawR0 * filter_size, 1e-6);
	float s1  = max(rawR1 * filter_size, 1e-6);

	float res    = sqrt(glint_density);
	float lambda = glint_QueryLod(res * uv_E, filter_size);

	float farFade = smoothstep(GLINT_MAX_LOD - 2.0, GLINT_MAX_LOD, lambda);
	if (farFade >= 1.0) return ggx_D;

	float lambdaClamped = clamp(lambda, 1.0, GLINT_MAX_LOD);
	float var_a   = d * glint_alpha * glint_alpha;
	float stdev_a = sqrt(max(var_a, 1e-10));

	vec2  x_s = uv;
	float D_filter = 0.0;

	for (float m = 0.0; m < 2.0; m += 1.0) {
		float l = floor(lambdaClamped) + m;
		float w_lambda = max(0.0, 1.0 - abs(lambdaClamped - l));
		if (w_lambda <= 0.0) continue;

		float res_s = res * exp2(-l);
		float res_a = exp2(l);

		vec2 base_i_a = clamp(round(x_a * res_a), 1.0, res_a - 1.0);
		vec2 base_i_s = round(x_s * res_s);

		for (int j_a = 0; j_a < 4; ++j_a) {
			vec2 i_a = base_i_a + vec2(float(j_a & 1), float((j_a >> 1) & 1)) - 0.5;

			for (int j_s = 0; j_s < 4; ++j_s) {
				vec2 i_s = base_i_s + vec2(float(j_s & 1), float((j_s >> 1) & 1)) - 0.5;

				vec2 g_s = (i_s + glint_Rand2D(i_s, i_a, l, 1u) - 0.5) / res_s;
				vec2 g_a = (i_a + glint_Rand2D(i_s, i_a, l, 2u) - 0.5) / res_a;

				float r = glint_Rand1D(i_s, i_a, l, 4u);
				float roulette = smoothstep(max(0.0, r - 0.1), min(1.0, r + 0.1), w_lambda);

				D_filter += roulette * glint_gauss_iso(var_a, x_a - g_a) * glint_gauss_ortho(ax0, s0, ax1, s1, x_s - g_s) / glint_density;
			}
		}

		D_filter += w_lambda * glint_compensation_iso(x_a, base_i_a, stdev_a, res_a);
	}

	return mix(D_filter * ggx_D, ggx_D, farFade);
}

// Branchless right-handed orthonormal basis (Duff et al. 2017); continuous everywhere except N = (0, 0, -1).
mat3 get_tangent_basis(vec3 N) {
	float s = (N.z >= 0.0) ? 1.0 : -1.0;
	float a = -1.0 / (s + N.z);
	float b = N.x * N.y * a;
	vec3 T = vec3(1.0 + s * N.x * N.x * a, s * b, -s * N.x);
	vec3 B = vec3(b, s + N.y * N.y * a, -N.y);
	return mat3(T, B, N);
}

/**
 * Primary Material-integrated entry point. Returns normalized GGX-scale NDF (no * 100 blow-up).
 */
float calculate_glint_ndf(vec3 H, vec3 N, float roughness, GlintProperties glint, GlintSample glintSample) {
	glint = sanitize_glint_properties(glint, roughness);
	if (glint.intensity <= 0.0 || !glintSample.valid) return 0.0;

	float r     = max(roughness, 0.04);
	float alpha = r * r;
	float gAlpha = resolve_glint_alpha(glint, alpha);

	vec3 h_local = transpose(get_tangent_basis(N)) * H;

	vec2 scaled_uv   = glintSample.uv * glint.scale;
	mat2 scaled_uv_J = glintSample.uv_J * glint.scale;

	return glint_ndf(h_local, alpha, gAlpha, scaled_uv, scaled_uv_J, glint.density, glint.filter_size);
}

// Compatibility overloads forwarding into GlintSample path.
float calculate_glint_ndf(vec3 H, vec3 N, float roughness, float metallic, vec2 uv, mat2 uv_J, GlintProperties glint) {
	return calculate_glint_ndf(H, N, roughness, glint, glintSampleFromJacobian(uv, uv_J));
}

float calculate_glint_ndf(vec3 H, vec3 N, float roughness, float metallic, vec2 uv, GlintProperties glint) {
	return calculate_glint_ndf(H, N, roughness, glint, glintSampleFromUV(uv));
}

float calculate_glint_ndf(vec3 H, vec3 N, float roughness, float metallic, vec2 uv, mat2 uv_J) {
	return calculate_glint_ndf(H, N, roughness, glintPropertiesDefault(1.0), glintSampleFromJacobian(uv, uv_J));
}

float calculate_glint_ndf(vec3 H, vec3 N, float roughness, float metallic, vec2 uv) {
	return calculate_glint_ndf(H, N, roughness, glintPropertiesDefault(1.0), glintSampleFromUV(uv));
}

float calculate_snow_glints(vec3 frag_pos, vec3 N, vec3 V, vec3 L, float roughness, float snowFactor) {
	if (snowFactor <= 0.001) return 0.0;

	vec3 H = normalize(V + L);
	float NdotL = max(0.0, dot(N, L));
	if (NdotL <= 0.0) return 0.0;

	vec3 P = frag_pos * 35.0;

#ifdef FRAGMENT_SHADER
	float pixelSize = length(fwidth(frag_pos));
	float distFade = 1.0 - smoothstep(0.02, 0.5, pixelSize);
#else
	float distFade = 1.0;
#endif

	if (distFade <= 0.001) return 0.0;

	vec3 baseCell = floor(P);
	float totalGlint = 0.0;

	for (int x = -1; x <= 1; ++x) {
		for (int z = -1; z <= 1; ++z) {
			vec3 cell = baseCell + vec3(float(x), 0.0, float(z));

			uvec2 ucell = uvec2(ivec2(cell.xz));
			uvec2 h = glint_shuffle(ucell + uvec2(uint(cell.y * 13.0), 0u));
			vec3 randVal = vec3(vec2(h) * (1.0 / 4294967296.0), float(h.x ^ h.y) * (1.0 / 4294967296.0));

			vec3 crystalN = normalize(N + (randVal - 0.5) * 0.7);

			float HdotC = max(0.0, dot(H, crystalN));
			float microSpec = pow(HdotC, 350.0);
			float sparkGate = smoothstep(0.85, 0.98, randVal.x);

			totalGlint += microSpec * sparkGate;
		}
	}

	return totalGlint * snowFactor * distFade * 150.0 * NdotL;
}

#endif // MICROFACET_GLINTING_GLSL
