#include "helpers/constants.glsl"
#include "helpers/math.glsl"

// Assumes a period of 1.0 instead of 2 * PI
float poly_wave(float phase) {
    float x = fract(phase) * 2.0 - 1.0;
    float y = 1.0 - (x * x);
    return (y * y) * 2.0 - 1.0;
}
// Assumes a period of 1.0 instead of 2 * PI
vec3 poly_wave(vec3 phase) {
    vec3 x = fract(phase) * 2.0 - 1.0;
    vec3 y = 1.0 - (x * x);
    return (y * y) * 2.0 - 1.0;
}

vec4 poly_wave(vec4 phase) {
    vec4 x = fract(phase) * 2.0 - 1.0;
    vec4 y = 1.0 - (x * x);
    return (y * y) * 2.0 - 1.0;
}

// --- Differentiable Polynomial Oscillator ---
float polyWave(float phase) {
    phase = fract(phase);
    float t = abs(fract(phase + 0.5) * 2.0 - 1.0);
    return t * t * (3.0 - 2.0 * t) * 2.0 - 1.0;
}



// Differentiable polynomial oscillator returning value and derivative d(polyWave)/d(phase)
float polyWaveDeriv(float phase, out float dWave) {
    phase = fract(phase);
    float t = abs(fract(phase + 0.5) * 2.0 - 1.0);
    float s = (fract(phase + 0.5) < 0.5) ? -2.0 : 2.0; // derivative of |...| wrt phase
    // t = |2 * fract(phase + 0.5) - 1|
    // poly = (t^2 * (3 - 2t)) * 2 - 1 = 6*t^2 - 4*t^3 - 1
    // d(poly)/dt = 12*t - 12*t^2 = 12 * t * (1 - t)
    // d(poly)/d(phase) = 12 * t * (1 - t) * s
    dWave = 12.0 * t * (1.0 - t) * s;
    return (t * t * (3.0 - 2.0 * t)) * 2.0 - 1.0;
}

// float dotGyroid(vec3 p, float phase) {
// 	float sx = sin(p.x);
// 	float cx = cos(p.x);
// 	float sy = sin(p.y);
// 	float cy = cos(p.y);
// 	float sz = sin(p.z);
// 	float cz = cos(p.z);

// 	vec3 sp = sin(p);
// 	vec3 cp = cos(p);

// 	vec3 prox = sp.xyz*cp.yzx;
// 	return prox.x+prox.y+prox.z;

// 	return sx*cy+sy*cz+sz*cx;
// }

float dotGyroid(vec3 p, float phase) {
	vec3 sp = sin(p);
	vec3 cp = cos(p);
	vec3 prox = sp.xyz*cp.yzx;
	return prox.x+prox.y+prox.z;
}

float gyroid(vec3 p, float phase) {
	vec4 sp = sin(vec4(p, phase));
	vec4 cp = cos(vec4(p, phase));
    return dot(sp,cp.yzwx);
}

vec4 quatMul(vec4 q1, vec4 q2) {
    return vec4(
        cross(q1.xyz, q2.xyz) + q1.w * q2.xyz + q2.w * q1.xyz,
        q1.w * q2.w - dot(q1.xyz, q2.xyz)
    );
}

vec4 crossGyroidLite(vec3 p, float phase) {
	vec4 sp = poly_wave(vec4(p, phase));
	vec4 cp = poly_wave(vec4(p, phase)+vec4(0.25));
	return vec4(
        cross(sp.xyz, cp.xyz) + sp.w * cp.xyz + cp.w * sp.xyz,
        sp.w * cp.w - dot(sp.xyz, cp.xyz)
    );
}

void crossGyroidWithDeriv(
    vec3 p, float phase,
    out vec4 val,
    out vec4 dFdx,
    out vec4 dFdy,
    out vec4 dFdz,
    out vec4 dFdw
) {
    vec4 sp = sin(vec4(p, phase));
    vec4 cp = cos(vec4(p, phase));

    // Original value
    val = vec4(
        cross(sp.xyz, cp.xyz) + sp.w * cp.xyz + cp.w * sp.xyz,
        sp.w * cp.w - dot(sp.xyz, cp.xyz)
    );

    // Precompute trig identities using existing sp & cp:
    // cos(a + b) = ca*cb - sa*sb
    // sin(a + b) = sa*cb + ca*sb
    // cos(2a)    = ca*ca - sa*sa
    vec3 cos_pw = cp.xyz * cp.w - sp.xyz * sp.w; // cos(x+w), cos(y+w), cos(z+w)
    vec3 cos_pp = cp.xyz * cp.yzx - sp.xyz * sp.yzx; // cos(x+y), cos(y+z), cos(z+x)
    vec3 sin_pp = sp.xyz * cp.yzx + cp.xyz * sp.yzx; // sin(x+y), sin(y+z), sin(z+x)
    vec4 cos_2  = cp * cp - sp * sp; // cos(2x), cos(2y), cos(2z), cos(2w)

    // Spatial Jacobian columns
    dFdx = vec4( cos_pw.x, -sin_pp.z,  cos_pp.x, -cos_2.x);
    dFdy = vec4(-sin_pp.x,  cos_pw.y, -sin_pp.y, -cos_2.y);
    dFdz = vec4( cos_pp.z, -sin_pp.y,  cos_pw.z, -cos_2.z);

    // Phase derivative
    dFdw = vec4(cos_pw, -2.0 * sp.w * cp.w);
}

// Returns a mat4 packing the value and spatial Jacobian:
// result[0]    = crossGyroid(p, phase)  (vec4 value)
// result[1..3] = dF/dx, dF/dy, dF/dz    (spatial Jacobian columns)
mat4 crossGyroidWithSpatialDeriv(vec3 p, float phase) {
    vec4 sp = sin(vec4(p, phase));
    vec4 cp = cos(vec4(p, phase));

    vec4 val = vec4(
        cross(sp.xyz, cp.xyz) + sp.w * cp.xyz + cp.w * sp.xyz,
        sp.w * cp.w - dot(sp.xyz, cp.xyz)
    );

    // diff = vec3(cos(y - z), cos(z - x), cos(x - y))
    vec3 diff = cp.yzx * cp.zxy + sp.yzx * sp.zxy;
    // diag = vec3(cos(w + x), cos(w + y), cos(w + z))
    vec3 diag = cp.w * cp.xyz - sp.w * sp.xyz;
    // c2   = vec3(cos(2x), cos(2y), cos(2z))
    vec3 c2 = cp.xyz * cp.xyz - sp.xyz * sp.xyz;

    return mat4(
        val,
        vec4( diag.x, -diff.y,  diff.z, -c2.x), // dF/dx
        vec4( diff.x,  diag.y, -diff.z, -c2.y), // dF/dy
        vec4(-diff.x,  diff.y,  diag.z, -c2.z)  // dF/dz
    );
}

// Extracts the curl (∇ × F.xyz) from the packed Jacobian matrix
vec3 getCrossGyroidCurl(mat4 m) {
    // General formula for column-major Jacobian in m[1..3]:
    // curl = vec3(dFz/dy - dFy/dz, dFx/dz - dFz/dx, dFy/dx - dFx/dy)
    return vec3(
        m[2].z - m[3].y,
        m[3].x - m[1].z,
        m[1].y - m[2].x
    );
}



vec4 crossGyroid(vec3 p, float phase) {
	vec4 sp = sin(vec4(p, phase));
	vec4 cp = cos(vec4(p, phase));
	return vec4(
        cross(sp.xyz, cp.xyz) + sp.w * cp.xyz + cp.w * sp.xyz,
        sp.w * cp.w - dot(sp.xyz, cp.xyz)
    );
}

// Returns a smooth, zero-mean vec3 mixing all 4 components of a and b
vec3 gyroidVec3(vec4 p) {
    vec4 a = sin(p);
    vec4 b = cos(p.yzwx); // Or your chosen 4D gyroid swizzle

    return cross(a.xyz, b.xyz) + a.w * b.xyz + b.w * a.xyz;
}

vec4 gyroidVec4(vec4 p) {
    vec4 a = sin(p);
    vec4 b = cos(p.yzwx);

    return vec4(
        cross(a.xyz, b.xyz) + a.w * b.xyz + b.w * a.xyz,
        a.x * b.w - a.w * b.x // Keeps w zero-mean and antisymmetric like cross()
    );
}

vec4 gyroidWedge4(vec4 p) {
    vec4 a = sin(p);
    vec4 b = cos(p.yzwx);

    // Antisymmetric 4D pair products (all 4 components influence the result)
    return a.yzwx * b.zwxy - a.zwxy * b.yzwx;
}



float dnoise(vec3 p, vec3 dir, float phase) {
	vec3 axis = cross(p, dir);
	float pwS = poly_wave(phase);
	float pwC = poly_wave(phase - 0.25);
	vec3 b = p * pwC + cross(axis, p)*pwS + axis*(dot(axis, p))*(1.0 - pwC);
	return dot(poly_wave(p+fract(phase)), poly_wave(dir+b));
	// return dot(poly_wave(p), poly_wave(dir+floor(phase)));
}

mat3 rotate_offsets(vec3 dir) {
	float s = dir.z >= 0.0 ? 1.0 : -1.0;
	float a = -1.0 / (s + dir.z);
	float b = dir.x * dir.y * a;

	vec3 right = vec3(1.0 + s * dir.x * dir.x * a, s * b, -s * dir.x);
	vec3 up    = vec3(b, s + dir.y * dir.y * a, -dir.y);

	mat3 basis = mat3(right, up, dir);
	return basis;
}

const vec3 base_offset_1 = vec3(1.0, 1.3, 1.7);
const vec3 base_offset_2 = vec3(1.1, 0.7, 1.5);

float dnoise_fbm(vec3 p, vec3 dir, int oct, float phase) {
	float val = 0.0;
	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;
	mat3 rot = rotate_offsets(cross(dir, dir.yzx));
	vec3 rotDir = dir;
	for (int i = 0; i < max(0, oct); i++) {
		val += amp * dnoise(p * freq, rotDir * freq, phase * freq);
		max_amp += amp;
		amp *= 0.5;
		freq *= 2.0;
		rotDir *= rot;
	}
	return val / max_amp;

}

float dot_noise(vec3 p, float phase) {
	vec3 rotated_p1 = GOLD * p;
	vec3 rotated_p2 = PHI * p * GOLD;

	// Offset the components differently so they animate out of phase
	vec3 cos_phase = rotated_p1 + vec3(phase, phase * 1.3, phase * 1.7);
	vec3 sin_phase = rotated_p2 + vec3(phase * 1.1, phase * 0.7, phase * 1.5);

	return dot(cos(cos_phase), sin(sin_phase));
}

float dot_noise_fbm(vec3 p, float oct, float phase) {
	float val = 0.0;
	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;
	for (int i = 0; i < max(0, oct); i++) {
		val += amp * dot_noise((p + (val / freq)) * freq, phase * freq);
		max_amp += amp;
		// val += amp * dot_noise(p * freq);
		amp *= 0.5;
		freq *= 2.0;
	}
	return val / max_amp;
}

float dot_noise(vec3 p, float phase, out vec3 grad) {
	vec3 u = GOLD * p + vec3(phase, phase * 1.3, phase * 1.7);
	vec3 v = PHI * p * GOLD + vec3(phase * 1.1, phase * 0.7, phase * 1.5);

	vec3 sin_u = sin(u);
	vec3 cos_u = cos(u);
	vec3 sin_v = sin(v);
	vec3 cos_v = cos(v);

	// Apply the analytical derivative
	grad = -(sin_u * sin_v) * GOLD + PHI * (GOLD * (cos_u * cos_v));

	return dot(cos_u, sin_v);
}

float dot_noise_fbm(vec3 p, int oct, float phase, out vec3 out_grad) {
	float val = 0.0;
	vec3 grad = vec3(0.0);

	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;

	for (int i = 0; i < max(0, oct); i++) {
		vec3 g_noise;

		// (p + (val/freq)) * freq simplifies algebraically to (p * freq + val)
		// Since val is a float, GLSL adds it to each component of the vec3.
		vec3 p_warp = p * freq + val;

		float n = dot_noise(p_warp, phase * freq, g_noise);

		// Accumulate the gradient using the chain rule for the domain warping.
		// The Jacobian of (p * freq + val) introduces the dot product here
		// because the scalar `val` is added uniformly across all three dimensions.
		grad += amp * (freq * g_noise + dot(g_noise, vec3(1.0)) * grad);

		val += amp * n;
		max_amp += amp;

		amp *= 0.5;
		freq *= 2.0;
	}

	out_grad = grad / max_amp;
	return val / max_amp;
}

float dot_noise(vec3 p, float phase, out vec3 grad, out mat3 hessian) {
	vec3 u = GOLD * p + vec3(phase, phase * 1.3, phase * 1.7);
	vec3 v = PHI * p * GOLD + vec3(phase * 1.1, phase * 0.7, phase * 1.5);

	vec3 sin_u = sin(u); vec3 cos_u = cos(u);
	vec3 sin_v = sin(v); vec3 cos_v = cos(v);

	// M1 = GOLD
	mat3 M1 = GOLD;
	// M2 = PHI * transpose(GOLD)
	mat3 M2 = PHI * transpose(GOLD);

	// 1. First Derivative (Gradient)
	// Refactored slightly to explicit matrix multiplication for consistency with the Hessian
	grad = transpose(M1) * (-sin_u * sin_v) + transpose(M2) * (cos_u * cos_v);

	// 2. Second Derivative (Hessian)
	vec3 C1 = -cos_u * sin_v;
	vec3 C2 = -sin_u * cos_v;

	// diag() is the helper function you already defined
	mat3 grad_A = diag(C1) * M1 + diag(C2) * M2;
	mat3 grad_B = diag(C2) * M1 + diag(C1) * M2;

	hessian = transpose(M1) * grad_A + transpose(M2) * grad_B;

	return dot(cos_u, sin_v);
}

float dot_noise_fbm(vec3 p, int oct, float phase, out vec3 out_grad, out mat3 out_hessian) {
	float val = 0.0;
	vec3 grad = vec3(0.0);
	mat3 hessian = mat3(0.0);

	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;

	for (int i = 0; i < max(0, oct); i++) {
		vec3 g_noise;
		mat3 h_noise;

		vec3 p_warp = p * freq + val;
		float n = dot_noise(p_warp, phase * freq, g_noise, h_noise);

		// Jacobian of the domain warp: (p * freq + val)
		// outerProduct(vec3(1.0), grad) creates a 3x3 matrix where each row is the accumulated gradient
		mat3 J_warp = mat3(freq) + outerProduct(vec3(1.0), grad);

		// Accumulate Hessian via Chain Rule
		mat3 H_chain = transpose(J_warp) * h_noise * J_warp;

		// The term dot(g_noise, vec3(1.0)) * hessian accounts for the second derivative of the warp path
		hessian += amp * (H_chain + dot(g_noise, vec3(1.0)) * hessian);

		// Accumulate Gradient
		grad += amp * (freq * g_noise + dot(g_noise, vec3(1.0)) * grad);

		val += amp * n;
		max_amp += amp;

		amp *= 0.5;
		freq *= 2.0;
	}

	out_grad = grad / max_amp;
	out_hessian = hessian / max_amp;
	return val / max_amp;
}





float dot_noise(vec3 p, vec3 dir, float phase) {
	vec3 rotated_p1 = GOLD * p;
	vec3 rotated_p2 = PHI * p * GOLD;

	mat3 basis = rotate_offsets(dir);

	// Offset the components differently so they animate out of phase
	vec3 cos_phase = rotated_p1 + phase * (basis * base_offset_1);
	vec3 sin_phase = rotated_p2 + phase * (basis * base_offset_2);

	return dot(cos(cos_phase), sin(sin_phase));
}

float dot_noise_fbm(vec3 p, vec3 dir, float oct, float phase) {
	float val = 0.0;
	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;
	for (int i = 0; i < max(0, oct); i++) {
		val += amp * dot_noise((p + (val / freq)) * freq, dir, phase * freq);
		max_amp += amp;
		// val += amp * dot_noise(p * freq);
		amp *= 0.5;
		freq *= 2.0;
	}
	return val / max_amp;
}

float dot_noise(vec3 p, vec3 dir, float phase, out vec3 grad) {
	vec3 rotated_p1 = GOLD * p;
	vec3 rotated_p2 = PHI * p * GOLD;

	mat3 basis = rotate_offsets(dir);

	vec3 u = rotated_p1 + phase * (basis * base_offset_1);
	vec3 v = rotated_p2 + phase * (basis * base_offset_2);

	vec3 sin_u = sin(u);
	vec3 cos_u = cos(u);
	vec3 sin_v = sin(v);
	vec3 cos_v = cos(v);

	// Apply the analytical derivative
	grad = -(sin_u * sin_v) * GOLD + PHI * (GOLD * (cos_u * cos_v));

	return dot(cos_u, sin_v);
}

float dot_noise_fbm(vec3 p, vec3 dir, int oct, float phase, out vec3 out_grad) {
	float val = 0.0;
	vec3 grad = vec3(0.0);

	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;

	for (int i = 0; i < max(0, oct); i++) {
		vec3 g_noise;

		// (p + (val/freq)) * freq simplifies algebraically to (p * freq + val)
		// Since val is a float, GLSL adds it to each component of the vec3.
		vec3 p_warp = p * freq + val;

		float n = dot_noise(p_warp, dir, phase * freq, g_noise);

		// Accumulate the gradient using the chain rule for the domain warping.
		// The Jacobian of (p * freq + val) introduces the dot product here
		// because the scalar `val` is added uniformly across all three dimensions.
		grad += amp * (freq * g_noise + dot(g_noise, vec3(1.0)) * grad);

		val += amp * n;
		max_amp += amp;

		amp *= 0.5;
		freq *= 2.0;
	}

	out_grad = grad / max_amp;
	return val / max_amp;
}

float dot_noise(vec3 p, vec3 dir, float phase, out vec3 grad, out mat3 hessian) {
	vec3 rotated_p1 = GOLD * p;
	vec3 rotated_p2 = PHI * p * GOLD;

	mat3 basis = rotate_offsets(dir);

	vec3 u = rotated_p1 + phase * (basis * base_offset_1);
	vec3 v = rotated_p2 + phase * (basis * base_offset_2);

	vec3 sin_u = sin(u); vec3 cos_u = cos(u);
	vec3 sin_v = sin(v); vec3 cos_v = cos(v);

	// M1 = GOLD
	mat3 M1 = GOLD;
	// M2 = PHI * transpose(GOLD)
	mat3 M2 = PHI * transpose(GOLD);

	// 1. First Derivative (Gradient)
	// Refactored slightly to explicit matrix multiplication for consistency with the Hessian
	grad = transpose(M1) * (-sin_u * sin_v) + transpose(M2) * (cos_u * cos_v);

	// 2. Second Derivative (Hessian)
	vec3 C1 = -cos_u * sin_v;
	vec3 C2 = -sin_u * cos_v;

	// diag() is the helper function you already defined
	mat3 grad_A = diag(C1) * M1 + diag(C2) * M2;
	mat3 grad_B = diag(C2) * M1 + diag(C1) * M2;

	hessian = transpose(M1) * grad_A + transpose(M2) * grad_B;

	return dot(cos_u, sin_v);
}

float dot_noise_fbm(vec3 p, vec3 dir, int oct, float phase, out vec3 out_grad, out mat3 out_hessian) {
	float val = 0.0;
	vec3 grad = vec3(0.0);
	mat3 hessian = mat3(0.0);

	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;

	for (int i = 0; i < max(0, oct); i++) {
		vec3 g_noise;
		mat3 h_noise;

		vec3 p_warp = p * freq + val;
		float n = dot_noise(p_warp, dir, phase * freq, g_noise, h_noise);

		// Jacobian of the domain warp: (p * freq + val)
		// outerProduct(vec3(1.0), grad) creates a 3x3 matrix where each row is the accumulated gradient
		mat3 J_warp = mat3(freq) + outerProduct(vec3(1.0), grad);

		// Accumulate Hessian via Chain Rule
		mat3 H_chain = transpose(J_warp) * h_noise * J_warp;

		// The term dot(g_noise, vec3(1.0)) * hessian accounts for the second derivative of the warp path
		hessian += amp * (H_chain + dot(g_noise, vec3(1.0)) * hessian);

		// Accumulate Gradient
		grad += amp * (freq * g_noise + dot(g_noise, vec3(1.0)) * grad);

		val += amp * n;
		max_amp += amp;

		amp *= 0.5;
		freq *= 2.0;
	}

	out_grad = grad / max_amp;
	out_hessian = hessian / max_amp;
	return val / max_amp;
}






vec3 cross_noise(vec3 p, float phase) {
	vec3 rotated_p1 = GOLD * p;
	vec3 rotated_p2 = PHI * p * GOLD;

	// Offset the components differently so they animate out of phase
	vec3 cos_phase = rotated_p1 + vec3(phase, phase * 1.3, phase * 1.7);
	vec3 sin_phase = rotated_p2 + vec3(phase * 1.1, phase * 0.7, phase * 1.5);

	return cross(cos(cos_phase), sin(sin_phase));
}

vec3 cross_noise_fbm(vec3 p, float oct, float phase) {
	vec3  val = vec3(0.0);
	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;
	for (int i = 0; i < max(0, oct); i++) {
		val += amp * cross_noise(p * freq + val * freq, phase * freq);
		//    val += amp * cross_noise(p*freq + val/freq, phase*freq);
		max_amp += amp;
		amp *= 0.5;
		freq *= 2.0;
	}
	return val / max_amp;
}


vec3 cross_noise(vec3 p, float phase, out mat3 jacobian) {
	vec3 u = GOLD * p + vec3(phase, phase * 1.3, phase * 1.7);
	vec3 v = PHI * p * GOLD + vec3(phase * 1.1, phase * 0.7, phase * 1.5);

	vec3 sin_u = sin(u);
	vec3 cos_u = cos(u);
	vec3 sin_v = sin(v);
	vec3 cos_v = cos(v);

	// Compute the Jacobians of the inner transformations
	mat3 J_A = -diag(sin_u) * GOLD;
	mat3 J_B =  diag(cos_v) * (PHI * transpose(GOLD));

	// Apply the cross product product-rule
	jacobian = -skew(sin_v) * J_A + skew(cos_u) * J_B;

	return cross(cos_u, sin_v);
}

vec3 cross_noise_fbm(vec3 p, int oct, float phase, out mat3 out_jacobian) {
	vec3 val = vec3(0.0);
	mat3 jacobian = mat3(0.0);

	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;

	// Identity matrix in GLSL
	mat3 I = mat3(1.0);

	for (int i = 0; i < max(0, oct); i++) {
		mat3 J_noise;

		vec3 p_warp = p * freq + val;
		vec3 n = cross_noise(p_warp, phase * freq, J_noise);

		// J_warp is the derivative of (p * freq + val)
		mat3 J_warp = freq * I + jacobian;

		// Chain rule applies standard matrix multiplication: J_outer * J_inner
		jacobian += amp * (J_noise * J_warp);

		val += amp * n;
		max_amp += amp;

		amp *= 0.5;
		freq *= 2.0;
	}

	out_jacobian = jacobian / max_amp;
	return val / max_amp;
}




vec3 cross_noise(vec3 p, vec3 dir, float phase) {
	vec3 rotated_p1 = GOLD * p;
	vec3 rotated_p2 = PHI * p * GOLD;

	// Offset the components differently so they animate out of phase
	mat3 basis = rotate_offsets(dir);

	// Offset the components differently so they animate out of phase
	vec3 cos_phase = rotated_p1 + phase * (basis * base_offset_1);
	vec3 sin_phase = rotated_p2 + phase * (basis * base_offset_2);

	return cross(cos(cos_phase), sin(sin_phase));
}

vec3 cross_noise_fbm(vec3 p, vec3 dir, float oct, float phase) {
	vec3  val = vec3(0.0);
	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;
	for (int i = 0; i < max(0, oct); i++) {
		val += amp * cross_noise(p * freq + val * freq, dir, phase * freq);
		max_amp += amp;
		amp *= 0.5;
		freq *= 2.0;
	}
	return val / max_amp;
}

vec3 cross_noise(vec3 p, vec3 dir, float phase, out mat3 jacobian) {
	vec3 rotated_p1 = GOLD * p;
	vec3 rotated_p2 = PHI * p * GOLD;

	mat3 basis = rotate_offsets(dir);

	vec3 u = rotated_p1 + phase * (basis * base_offset_1);
	vec3 v = rotated_p2 + phase * (basis * base_offset_2);

	vec3 sin_u = sin(u);
	vec3 cos_u = cos(u);
	vec3 sin_v = sin(v);
	vec3 cos_v = cos(v);

	// Compute the Jacobians of the inner transformations
	mat3 J_A = -diag(sin_u) * GOLD;
	mat3 J_B =  diag(cos_v) * (PHI * transpose(GOLD));

	// Apply the cross product product-rule
	jacobian = -skew(sin_v) * J_A + skew(cos_u) * J_B;

	return cross(cos_u, sin_v);
}

vec3 cross_noise_fbm(vec3 p, vec3 dir, int oct, float phase, out mat3 out_jacobian) {
	vec3 val = vec3(0.0);
	mat3 jacobian = mat3(0.0);

	float amp = 1.0;
	float freq = 1.0;
	float max_amp = 0.0;

	// Identity matrix in GLSL
	mat3 I = mat3(1.0);

	for (int i = 0; i < max(0, oct); i++) {
		mat3 J_noise;

		vec3 p_warp = p * freq + val;
		vec3 n = cross_noise(p_warp, dir, phase * freq, J_noise);

		// J_warp is the derivative of (p * freq + val)
		mat3 J_warp = freq * I + jacobian;

		// Chain rule applies standard matrix multiplication: J_outer * J_inner
		jacobian += amp * (J_noise * J_warp);

		val += amp * n;
		max_amp += amp;

		amp *= 0.5;
		freq *= 2.0;
	}

	out_jacobian = jacobian / max_amp;
	return val / max_amp;
}

vec3 trigNoiseGrad(vec3 p, out mat3 grad) {
    vec3 s = sin(p);
    vec3 c = cos(p.yzx);
    vec3 v = cross(s, c);

    vec3 col0 = vec3(-s.y * s.x, -cos(2.0 * p.x),  c.z * c.y);
    vec3 col1 = vec3( c.z * c.x, -s.z * s.y,      -cos(2.0 * p.y));
    vec3 col2 = vec3(-cos(2.0 * p.z), c.y * c.x,  -s.x * s.z);
    grad = mat3(col0, col1, col2);

    return v;
}

vec3 trigNoiseFbmGrad(vec3 p, float time, out mat3 grad) {
    const mat3 rot = mat3(
         0.00,  0.80,  0.60,
        -0.80,  0.36, -0.48,
        -0.60, -0.48,  0.64
    );

    mat3 g0, g1;
    vec3 p0 = p + vec3(0.0, time, 0.0);
    vec3 n0 = trigNoiseGrad(p0, g0);

    mat3 m1 = rot * 2.03;
    vec3 p1 = m1 * p + vec3(17.3, -time * 1.3, 9.1);
    vec3 n1 = trigNoiseGrad(p1, g1);

    grad = 0.65 * g0 + 0.35 * (g1 * m1);
    return 0.65 * n0 + 0.35 * n1;
}

#define FBMY(func, p, gain, lac, oct, phase, res) \
{\
	float amp = 1.0;\
	float freq = 1.0;\
	for (int i = 0; i < oct; i++) {\
		res += func(p*freq, phase);\
		p = p.zxy;\
		amp *= gain;\
		freq *= lac;\
	}\
}

vec4 crossGyroidFBM(vec3 p, int oct, float phase) {
	vec4 value = vec4(0.0);
	FBMY(crossGyroid, p, 0.5, 2.0, oct, phase, value);
	return value;
}



const float GP_AMP   = 1.2247449;                   // sqrt(3/2)
const float GP_EPS   = 1.0;
const float GP_OMEGA = 0.50;

const vec4  ABC_AMP  = vec4(1.7320508, 1.4142136, 1.0, 2.2360679775); // sqrt(3), sqrt(2), 1
vec4 abcVelAndTrig(vec3 x, float phase) {
    vec4 s = sin(vec4(x, phase));
    vec4 c = cos(vec4(x, phase));
    return vec4(
        ABC_AMP.x * s.w + ABC_AMP.w * c.z,
        ABC_AMP.y * s.x + ABC_AMP.x * c.w,
        ABC_AMP.z * s.y + ABC_AMP.y * c.x,
        ABC_AMP.w * s.z + ABC_AMP.z * c.y
    );
}

// -----------------------------------------------------------------------------
// Galloway-Proctor velocity & rank-2 variational Jacobian
// -----------------------------------------------------------------------------
vec3 gpVelAndTrig(vec3 x, float t) {
    vec2 phase = GP_EPS * vec2(cos(GP_OMEGA * t), sin(GP_OMEGA * t));
    vec2 theta = x.xy + phase;
    vec2 s = sin(theta);
    vec2 c = cos(theta);
    return GP_AMP * vec3(c.y, s.x, c.x + s.y);
}


// Instantaneous 3x3 velocity gradient G = grad(u) for 3D ABC flow
mat3 abcVelocityGradient(vec3 p, vec3 amp, out vec3 vel) {
    vec3 s = sin(p);
    vec3 c = cos(p);
    vel = vec3(
        amp.x * s.z + amp.z * c.y,
        amp.y * s.x + amp.x * c.z,
        amp.z * s.y + amp.y * c.x
    );
    // GLSL mat3 is column-major: columns are d(vel)/dx, d(vel)/dy, d(vel)/dz
    return mat3(
        vec3(0.0,          amp.y * c.x, -amp.y * s.x),
        vec3(-amp.z * s.y, 0.0,          amp.z * c.y),
        vec3(amp.x * c.z, -amp.x * s.z,  0.0)
    );
}

// Instantaneous 3x3 velocity gradient G = grad(u) for Galloway-Proctor flow
mat3 gpVelocityGradient(vec3 p, vec2 phaseOffset, float k, float amp, out vec3 vel) {
    vec2 theta = k * p.xy + phaseOffset;
    vec2 s = sin(theta);
    vec2 c = cos(theta);
    float ka = k * amp;
    float kc = k * ka;
    vel = ka * vec3(c.y, s.x, c.x + s.y);
    return mat3(
        kc * vec3(0.0,  c.x, -s.x),
        kc * vec3(-s.y, 0.0,  c.y),
        vec3(0.0)
    );
}

vec3 gpVelocity2D(vec2 xz, float timeSec, float amp) {
    vec2 phase = 0.85 * vec2(cos(0.35 * timeSec), sin(0.35 * timeSec));
    vec2 theta = xz + phase;
    vec2 s = sin(theta);
    vec2 c = cos(theta);
    // Swizzled to Y-up: (x, z) is 2D divergence-free, y is correlated lift
    return amp * vec3(c.y, c.x + s.y, s.x);
}

vec3 abcVelocity(vec3 p, vec3 freq, vec3 phase, vec3 amp) {
    vec3 a = freq * p + phase;
    return vec3(
        amp.x * sin(a.z) + amp.z * cos(a.y),
        amp.y * sin(a.x) + amp.x * cos(a.z),
        amp.z * sin(a.y) + amp.y * cos(a.x)
    );
}

vec3 abcVelocity(vec3 p, vec3 freq, vec3 phase) {
	const vec3 amp = vec3(1.7320508, 1.4142136, 1.0);
    vec3 a = freq * p + phase;
    return vec3(
        amp.x * sin(a.z) + amp.z * cos(a.y),
        amp.y * sin(a.x) + amp.x * cos(a.z),
        amp.z * sin(a.y) + amp.y * cos(a.x)
    );
}
