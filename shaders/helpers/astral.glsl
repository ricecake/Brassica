#ifndef HELPERS_ASTRAL_GLSL
#define HELPERS_ASTRAL_GLSL

#include "noise.glsl"

float hash13(in vec3 pos) {
	pos = fract(pos * vec3(.1031, .1030, .0973));
	pos += dot(pos, pos.zyx + 31.32);
	return fract((pos.x + pos.y) * pos.z);
}

float fbm_astral(vec3 p) {
	float v = 0.0;
	float a = 0.5;
	for (int i = 0; i < 4; i++) {
		v += a * snoise3d(p);
		p *= 2.0;
		a *= 0.5;
	}
	return v;
}

vec3 palette(in float t, in vec3 a, in vec3 b, in vec3 c, in vec3 d) {
	return a + b * cos(6.28318530718 * (c * t + d));
}

vec3 computeNebula(vec3 dir, float time) {
	vec3 p = dir * 4.0;
	vec3 warp_offset = vec3(fbm_astral(p + time * 0.05));
	float raw_noise = fbm_astral(p + warp_offset * 0.5);

	float nebula_threshold = 0.35;
	float nebula_noise = smoothstep(nebula_threshold, 1.0, raw_noise);
	if (nebula_noise <= 0.0001) {
		return vec3(0.0);
	}

	vec3 nebula_color = palette(nebula_noise, vec3(0.5, 0.5, 0.5), vec3(0.5, 0.5, 0.5), vec3(1.0, 1.0, 1.0), vec3(0.0, 0.33, 0.67));
	return 0.0003 * snoise3d(warp_offset) * nebula_color * nebula_noise;
}

// vec3 computeStars(vec3 dir, float time) {
// 	dir = normalize(dir);

// 	vec3  warp = vec3(2.0, 2.0, 2.0);
// 	float scale = 128.0;
// 	vec3  id = floor(dir * scale);
// 	vec3  local_uv = fract(dir * scale);

// 	vec3 star_pos = hash33(id);
// 	vec3 center = vec3(0.5) + (star_pos - 0.5) * 0.5;

// 	vec3  global_star_dir = normalize((id + center) / scale);
// 	float starDensity = snoise3d(global_star_dir * warp);
// 	float starMask = smoothstep(-1.0, 1.50, starDensity);

// 	float checkHash = hash13(id);
// 	float starExists = step(checkHash, starMask);

// 	float dist = length(local_uv - center);
// 	float brightness = (10.0 + sin(checkHash + time / (1.0 + max(0.01, dir.y)))) * starExists;
// 	float radius = 0.0125 * brightness;

// 	float visualGlow = snoise3d(dir * warp);
// 	float starIntensity = 1.0 - smoothstep(radius * 0.5, radius, dist);

// 	vec3 starColor1 = palette(hash13(id + dir), vec3(0.17, 0.47, 0.92), vec3(0.55, 0.4, 0.4), vec3(1.0, 1.7, 1.0), vec3(0.5, 0.35, 1.0));
// 	vec3 starColor2 = palette(hash13(id + dir), vec3(0.48, 0.47, 0.89), vec3(0.14, 0.0, 0.63), vec3(1.5, 0.0, 0.6), vec3(0.0, 0.0, 0.0));

// 	vec3 backgroundGlow = 0.0001 * pow(smoothstep(-0.40, 0.9, visualGlow), 2.0) * starColor2;
// 	vec3 pointStars = 0.002 * starIntensity * mix(starColor1, starColor2, checkHash);

// 	return backgroundGlow + pointStars;
// }

// --- Lunar Surface (maria + sparse craters + subtle terminator bump) ---
float moonCraterField(vec3 p) {
	vec3 i = floor(p);
	vec3 f = fract(p);
	float h = 0.0;
	for (int z = -1; z <= 1; ++z)
	for (int y = -1; y <= 1; ++y)
	for (int x = -1; x <= 1; ++x) {
		vec3 g   = vec3(float(x), float(y), float(z));
		vec3 id  = i + g;
		vec3 rnd = hash33(id);
		if (rnd.z > 0.35) continue;

		vec3  center = g + 0.25 + 0.5 * hash33(id + 17.3);
		float rad    = mix(0.22, 0.45, rnd.x);
		float t      = length(f - center) / rad;
		if (t < 1.25) {
			float bowl = smoothstep(0.0, 0.9, t) - 1.0;
			float rim  = exp(-pow((t - 0.92) * 7.0, 2.0)) * 0.45;
			h += (bowl * 0.55 + rim) * mix(0.4, 1.0, rnd.y);
		}
	}
	return h;
}

float evalMoonHeight(vec3 p) {
	return moonCraterField(p * 4.0) * 0.65
	     + moonCraterField(p * 9.0) * 0.35
	     + snoise3d(p * 14.0) * 0.06;
}

vec2 sampleMoonSurface(vec3 localPos, out vec3 albedo) {
	vec3 warp = vec3(
		snoise3d(localPos * 1.8 + vec3(2.1, 4.3, 1.7)),
		snoise3d(localPos * 1.8 + vec3(7.4, 1.2, 5.8)),
		0.0
	) * 0.35;
	float mariaNoise = fbm_astral(localPos * 2.1 + warp + vec3(3.4, -1.2, 5.1));
	float bias       = smoothstep(-0.6, 0.8, localPos.y * 0.6 - localPos.x * 0.45) * 0.25;
	float maria      = smoothstep(0.02, 0.38, mariaNoise + bias);

	float fine        = snoise3d(localPos * 16.0) * 0.5 + 0.5;
	vec3  highlandCol = vec3(0.92, 0.90, 0.86);
	vec3  mareCol     = vec3(0.54, 0.55, 0.58);
	albedo = mix(highlandCol, mareCol, maria) * mix(0.93, 1.05, fine);

	const float eps = 0.015;
	float h0 = evalMoonHeight(localPos);
	float hx = evalMoonHeight(localPos + vec3(eps, 0.0, 0.0));
	float hy = evalMoonHeight(localPos + vec3(0.0, eps, 0.0));
	return vec2(h0 - hx, h0 - hy) / eps * 0.025; // subtle tangent-plane normal tilt
}

// --- Equal-angle cubemap starfield + tilted Milky Way band ---
vec3 toGalactic(vec3 d) {
	// Exact orthonormal rotation (Rz(30 deg) followed by Rx(60 deg))
	const vec3 gx = vec3(0.8660254, -0.5000000,  0.0000000);
	const vec3 gy = vec3(0.2500000,  0.4330127, -0.8660254);
	const vec3 gz = vec3(0.4330127,  0.7500000,  0.5000000);
	return vec3(dot(gx, d), dot(gy, d), dot(gz, d));
}

void dirToCubeFaceUV(vec3 d, out int faceID, out vec2 uv) {
	vec3 ad = abs(d);
	vec2 raw;
	if (ad.x >= ad.y && ad.x >= ad.z) {
		faceID = (d.x > 0.0) ? 0 : 1;
		raw    = (d.x > 0.0) ? vec2(-d.z, d.y) / ad.x : vec2(d.z, d.y) / ad.x;
	} else if (ad.y >= ad.z) {
		faceID = (d.y > 0.0) ? 2 : 3;
		raw    = (d.y > 0.0) ? vec2(d.x, -d.z) / ad.y : vec2(d.x, d.z) / ad.y;
	} else {
		faceID = (d.z > 0.0) ? 4 : 5;
		raw    = (d.z > 0.0) ? vec2(d.x, d.y) / ad.z : vec2(-d.x, d.y) / ad.z;
	}
	uv = atan(raw) * (2.0 / 3.14159265) + 0.5;
}

vec3 cubeFaceUVToDir(int faceID, vec2 uv) {
	vec2 t = tan((uv - 0.5) * 1.57079633);
	vec3 d;
	if      (faceID == 0) d = vec3( 1.0,  t.y, -t.x);
	else if (faceID == 1) d = vec3(-1.0,  t.y,  t.x);
	else if (faceID == 2) d = vec3( t.x,  1.0, -t.y);
	else if (faceID == 3) d = vec3( t.x, -1.0,  t.y);
	else if (faceID == 4) d = vec3( t.x,  t.y,  1.0);
	else                  d = vec3(-t.x,  t.y, -1.0);
	return normalize(d);
}

vec3 starBlackbody(float t) {
	vec3 warm = vec3(1.00, 0.72, 0.48); // K/M
	vec3 mid  = vec3(0.97, 0.96, 1.00); // A/F
	vec3 cool = vec3(0.68, 0.80, 1.00); // O/B
	return (t < 0.5) ? mix(warm, mid, t * 2.0) : mix(mid, cool, (t - 0.5) * 2.0);
}

vec3 evalStarLayer(vec3 dir, int faceID, vec2 uv, float cells, float density, float maxMag, float time, float pixelAngle, float layerSeed) {
	vec2  cellUV = uv * cells;
	vec2  id     = floor(cellUV);
	vec3  seed3  = vec3(id + layerSeed * 137.0, float(faceID) * 19.3 + layerSeed);
	vec3  rnd    = hash33(seed3);

	if (rnd.z > density) return vec3(0.0);

	// Keep jitter inside [0.25, 0.75] so stars never cross cell/cube-face boundaries
	vec2  starUV  = (id + 0.25 + 0.5 * rnd.xy) / cells;
	vec3  starDir = cubeFaceUVToDir(faceID, starUV);

	float cellAngle  = 1.57079633 / cells;
	float angDist    = length(dir - starDir); // accurate chord approximation for small angles
	float magSeed    = hash13(seed3 + 7.1);
	float brightness = maxMag * pow(magSeed, 4.5); // steep magnitude distribution

	float baseRad = min(cellAngle * 0.16, mix(0.0004, 0.0019, pow(magSeed, 3.0)));
	float effRad  = max(baseRad, pixelAngle * 0.75);
	float energy  = (baseRad / effRad);
	energy *= energy; // conserve apparent brightness when anti-aliasing sub-pixel stars

	float core = exp(-pow(angDist / effRad, 2.0) * 3.2);
	float halo = 0.18 * exp(-angDist / (effRad * 2.8)) * smoothstep(0.6, 1.0, magSeed);
	float psf  = (core + halo) * smoothstep(cellAngle * 0.18, cellAngle * 0.05, angDist);

	// Per-star scintillation weighted by horizon airmass
	float airmass = clamp(1.0 / max(0.18, dir.y), 1.0, 4.0);
	float twFreq  = mix(1.4, 3.6, hash13(seed3 + 31.7));
	float twinkle = 1.0 + 0.06 * airmass * (
		sin(time * twFreq + rnd.x * 6.28318) * 0.65 +
		sin(time * twFreq * 2.31 + rnd.y * 6.28318) * 0.35
	);

	// Subtle per-star blackbody temperature (desaturated for fainter stars)
	float tempSeed = hash13(seed3 + 53.9);
	vec3  col      = mix(vec3(1.0), starBlackbody(tempSeed), mix(0.25, 0.85, magSeed));

	return col * brightness * psf * energy * twinkle;
}

vec3 computeStars(vec3 dir, float time, float pixelAngle) {
	dir = normalize(dir);
	vec3 gDir = toGalactic(dir);

	// Galactic plane mask + dark rift dust lane
	float galBand   = exp(-pow(gDir.z / 0.24, 2.0));
	float galCore   = exp(-pow(gDir.z / 0.34, 2.0)) * smoothstep(-0.2, 0.95, gDir.x);
	float dustNoise = fbm_astral(gDir * 5.5 + vec3(1.3, 2.7, -0.8));
	float dustLane  = smoothstep(-0.15, 0.35, dustNoise) * exp(-pow(gDir.z / 0.08, 2.0));
	float riftAtten = 1.0 - 0.72 * dustLane;

	int  faceID;
	vec2 uv;
	dirToCubeFaceUV(dir, faceID, uv);

	// 3 layers: sparse bright hero stars, medium field, dense galactic background
	vec3 stars = vec3(0.0);
	stars += evalStarLayer(dir, faceID, uv,  28.0, 0.14, 0.045, time, pixelAngle, 1.0);
	stars += evalStarLayer(dir, faceID, uv,  68.0, mix(0.20, 0.42, galBand), 0.016, time, pixelAngle, 2.0) * riftAtten;
	stars += evalStarLayer(dir, faceID, uv, 140.0, mix(0.24, 0.68, galBand), 0.0055, time, pixelAngle, 3.0) * riftAtten;

	// Subtle Milky Way unresolved haze
	float milkyNoise = smoothstep(-0.35, 0.65, fbm_astral(gDir * 4.0 + vec3(4.2, -1.9, 2.5)));
	vec3  mwArmCol   = vec3(0.26, 0.34, 0.56);
	vec3  mwCoreCol  = vec3(0.58, 0.46, 0.34);
	vec3  milkyWay   = mix(mwArmCol, mwCoreCol, galCore) * galBand * milkyNoise * riftAtten * 0.00055;

	return stars + milkyWay;
}

vec3 computeStars(vec3 dir, float time) {
	return computeStars(dir, time, 0.0012);
}

#endif // HELPERS_ASTRAL_GLSL
