#ifndef HELPERS_CLOUD_SHADOW_MAPPING_GLSL
#define HELPERS_CLOUD_SHADOW_MAPPING_GLSL

#define CLOUD_SHADOW_MAP_DIM 1024.0

vec2 cloudShadowLabel(vec3 p, vec3 sunDir, float raySunY) {
	return p.xz - (max(0.0, p.y) / raySunY) * sunDir.xz;
}

vec2 cloudShadowUV(vec2 label, float shadowMapExtent) {
	float texelSize = shadowMapExtent / CLOUD_SHADOW_MAP_DIM;
	vec2  gridPos = label / texelSize;
	return mod(gridPos, CLOUD_SHADOW_MAP_DIM) / CLOUD_SHADOW_MAP_DIM;
}

vec2 cloudShadowWriteLabel(ivec2 vox, vec2 centerXZ, float shadowMapExtent) {
	float texelSize = shadowMapExtent / CLOUD_SHADOW_MAP_DIM;
	vec2  gridCenter = centerXZ / texelSize;
	vec2  windowStart = gridCenter - CLOUD_SHADOW_MAP_DIM * 0.5;
	vec2  target = vec2(vox) + 0.5;
	vec2  cellForVox = windowStart + mod(target - windowStart, CLOUD_SHADOW_MAP_DIM);
	return cellForVox * texelSize;
}

// Decorrelates normalized power moments b = (E[z], E[z^2], E[z^3], E[z^4]) on z in [-1, 1]
// via shifted Chebyshev polynomials T1..T4 into [0, 1]^4 for 16-bit storage conditioning.
vec4 cloudShadowQuantizeMoments(vec4 b) {
	return vec4(
		0.5 * b.x + 0.5,
		b.y,
		2.0 * b.z - 1.5 * b.x + 0.5,
		4.0 * b.w - 4.0 * b.y + 1.0
	);
}

vec4 cloudShadowDequantizeMoments(vec4 bPrime) {
	return vec4(
		2.0 * bPrime.x - 1.0,
		bPrime.y,
		0.5 * bPrime.z + 1.5 * bPrime.x - 1.0,
		0.25 * bPrime.w + bPrime.y - 0.25
	);
}

// Reconstructs cumulative optical depth fraction G(z) in [0, 1] for z in [-1, 1]
// using Hamburger 4-Moment Shadow Mapping (Peters et al. 2017 / Munstermann et al. 2018).
float cloudShadowEvalHamburger4MSM(vec4 bRaw, float z) {
	// Bias slightly toward the uniform distribution on [-1, 1] (moments: 0, 1/3, 0, 1/5)
	// so the 3x3 Hankel matrix remains strictly positive-definite even for thin Dirac layers.
	const float kMomentBias = 3e-4;
	vec4 b = mix(bRaw, vec4(0.0, 1.0 / 3.0, 0.0, 0.2), kMomentBias);

	// Cholesky factorization B = L * D * L^T of the 3x3 Hankel moment matrix
	float l21 = b.x;
	float l31 = b.y;
	float d22 = max(b.y - l21 * l21, 1e-7);
	float l32 = (b.z - l31 * l21) / d22;
	float d33 = max(b.w - l31 * l31 - l32 * l32 * d22, 1e-7);

	// Forward substitution: L * y = (1, z, z^2)^T
	float z2 = z * z;
	float y1 = 1.0;
	float y2 = z - l21 * y1;
	float y3 = z2 - l31 * y1 - l32 * y2;

	// Diagonal scaling: y <- D^-1 * y
	y2 /= d22;
	y3 /= d33;

	// Backward substitution: L^T * c = y
	float c3 = y3;
	float c2 = y2 - l32 * c3;
	float c1 = y1 - l21 * c2 - l31 * c3;

	// Solve c3 * zeta^2 + c2 * zeta + c1 = 0 for quadrature nodes z1 <= z2
	if (abs(c3) < 1e-9) {
		return (z >= b.x) ? 1.0 : 0.0;
	}
	float invC3 = 1.0 / c3;
	float p = c2 * invC3;
	float q = c1 * invC3;
	float disc = sqrt(max(0.0, p * p - 4.0 * q));
	float z1 = 0.5 * (-p - disc);
	float z2Node = 0.5 * (-p + disc);

	if (z <= z1) {
		return 0.0;
	}
	if (z >= z2Node) {
		float w0 = ((z1 - b.x) * (z2Node - b.x) + (b.y - b.x * b.x)) / max((z - z1) * (z - z2Node), 1e-12);
		return clamp(1.0 - w0, 0.0, 1.0);
	}

	float denom = max((z - z1) * (z2Node - z1), 1e-12);
	float w1 = ((b.y - z2) - (b.x - z) * (z2Node + z)) / denom;
	return clamp(w1, 0.0, 1.0);
}

#endif // HELPERS_CLOUD_SHADOW_MAPPING_GLSL