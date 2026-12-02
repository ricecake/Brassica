#ifndef HELPERS_TONEMAPPING_GLSL
#define HELPERS_TONEMAPPING_GLSL

// Shared by tonemap.frag and bloom_downsample.comp -- both need a pixel's linear-space depth to
// weight exposure layers (autoexposure.glsl's ExposureLayer) against targetDepth/falloffWidth.
float linearizeDepth(float depth, float nearPlane, float farPlane) {
	float z = depth * 2.0 - 1.0;
	return (2.0 * nearPlane * farPlane) / (farPlane + nearPlane - z * (farPlane - nearPlane));
}

// ACES Filmic Tone Mapping Curve (Narkowicz 2015)
vec3 aces(vec3 x) {
	const float a = 2.51;
	const float b = 0.03;
	const float c = 2.43;
	const float d = 0.59;
	const float e = 0.14;
	return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Filmic Tonemapping
vec3 tonemapFilmic(vec3 x) {
	vec3 X = max(vec3(0.0), x - 0.004);
	vec3 result = (X * (6.2 * X + 0.5)) / (X * (6.2 * X + 1.7) + 0.06);
	return pow(result, vec3(2.2));
}

// Lottes 2016
vec3 lottes(vec3 x) {
	const vec3 a = vec3(1.6);
	const vec3 d = vec3(0.977);
	const vec3 hdrMax = vec3(8.0);
	const vec3 midIn = vec3(0.18);
	const vec3 midOut = vec3(0.267);

	const vec3 b = (-pow(midIn, a) + pow(hdrMax, a) * midOut) / ((pow(hdrMax, a * d) - pow(midIn, a * d)) * midOut);
	const vec3 c = (pow(hdrMax, a * d) * pow(midIn, a) - pow(hdrMax, a) * pow(midIn, a * d) * midOut) /
		((pow(hdrMax, a * d) - pow(midIn, a * d)) * midOut);

	return pow(x, a) / (pow(x, a * d) * b + c);
}

// Reinhard
vec3 reinhard(vec3 x) {
	return x / (1.0 + x);
}

// Reinhard II
vec3 reinhard2(vec3 x) {
	const float L_white = 4.0;
	return (x * (1.0 + x / (L_white * L_white))) / (1.0 + x);
}

// Uchimura 2017 ("HDR theory and practice")
vec3 uchimura(vec3 x, float P, float a, float m, float l, float c, float b) {
	float l0 = ((P - m) * l) / max(a, 0.0001);
	float S0 = m + l0;
	float S1 = m + a * l0;
	float C2 = (a * P) / max(P - S1, 0.0001);
	float CP = -C2 / max(P, 0.0001);

	vec3 w0 = vec3(1.0 - smoothstep(0.0, m, x));
	vec3 w2 = vec3(step(m + l0, x));
	vec3 w1 = vec3(1.0) - w0 - w2;

	vec3 T = vec3(m * pow(max(x / max(m, 0.0001), vec3(0.0)), vec3(c)) + b);
	vec3 S = vec3(P - (P - S1) * exp(CP * (x - S0)));
	vec3 L = vec3(m + a * (x - m));

	return T * w0 + L * w1 + S * w2;
}

vec3 uchimura(vec3 x) {
	const float P = 1.0;
	const float a = 1.0;
	const float m = 0.22;
	const float l = 0.4;
	const float c = 1.33;
	const float b = 0.0;
	return uchimura(x, P, a, m, l, c, b);
}

// Uncharted 2
vec3 uncharted2Tonemap(vec3 x) {
	float A = 0.15;
	float B = 0.50;
	float C = 0.10;
	float D = 0.20;
	float E = 0.02;
	float F = 0.30;
	return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
}

vec3 uncharted2(vec3 color) {
	const float W = 11.2;
	float       exposureBias = 2.0;
	vec3        curr = uncharted2Tonemap(exposureBias * color);
	vec3        whiteScale = 1.0 / uncharted2Tonemap(vec3(W));
	return curr * whiteScale;
}

// Unreal
vec3 unreal(vec3 x) {
	return x / (x + 0.155) * 1.019;
}

vec3 tonemapDebug(vec3 x) {
	return fract(x);
}

vec3 applyTonemapping(vec3 tex, int toneMapMode) {
	if (toneMapMode == 0) {
		return aces(tex);
	} else if (toneMapMode == 1) {
		return tonemapFilmic(tex);
	} else if (toneMapMode == 2) {
		return lottes(tex);
	} else if (toneMapMode == 3) {
		return reinhard(tex);
	} else if (toneMapMode == 4) {
		return reinhard2(tex);
	} else if (toneMapMode == 5) {
		return uchimura(tex);
	} else if (toneMapMode == 6) {
		return uncharted2(tex);
	} else if (toneMapMode == 7) {
		return unreal(tex);
	} else if (toneMapMode == 8) {
		return tonemapDebug(tex);
	} else if (toneMapMode == 9) {
		return tex;
	} else {
		return tonemapFilmic(tex);
	}
}

// Scales targetLuminance across photopic -> mesopic -> scotopic adaptation regimes (cd/m^2)
float computePhysicalTargetLuminance(float baseTarget, float adaptedLuma) {
	float logAdapt = log(max(adaptedLuma, 1e-5));
	// Full key above ~10 cd/m^2; tapers to 22% key in scotopic darkness (< 0.005 cd/m^2)
	float keyScale = mix(0.22, 1.0, smoothstep(log(0.005), log(10.0), logAdapt));
	return baseTarget * keyScale;
}


#endif // HELPERS_TONEMAPPING_GLSL
