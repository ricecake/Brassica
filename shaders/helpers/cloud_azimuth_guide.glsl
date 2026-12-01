#ifndef CLOUD_AZIMUTH_GUIDE_GLSL
#define CLOUD_AZIMUTH_GUIDE_GLSL

const int   AZIMUTH_GUIDE_BINS     = 1024;
const float AZIMUTH_GUIDE_TWO_PI   = 6.28318530718;
const float AZIMUTH_GUIDE_BIN_ANG  = AZIMUTH_GUIDE_TWO_PI / float(AZIMUTH_GUIDE_BINS);
const float AZIMUTH_GUIDE_MAX_DIST = 400000.0; // 400 km max chord for 32 km ceiling on 600 km planet

float getWeatherWorldExtent() {
	return 2.0 * FAKE_PLANET_RADIUS * PI;
}

float getWeatherCellSize(uint dim) {
	return getWeatherWorldExtent() / float(dim);
}

float getWeatherCellPadRadius(uint dim) {
	return 0.70710678118 * getWeatherCellSize(dim);
}

// Snaps an arbitrary world XZ position to the center of its CA grid cell
vec2 snapToWeatherCellCenter(vec2 worldXZ, uint dim) {
	float worldExtent = getWeatherWorldExtent();
	float cellSize    = worldExtent / float(dim);
	vec2  gridCoord   = floor(((worldXZ / worldExtent) + 0.5) * float(dim));
	return ((gridCoord + 0.5) / float(dim) - 0.5) * worldExtent;
}

// Hybrid linear-quadratic mapping: fine resolution near camera (~1.56 km/bit), ~5.5 km/bit at 400 km
int horizDistToBit(float r) {
	float x = clamp(r / AZIMUTH_GUIDE_MAX_DIST, 0.0, 1.0);
	float u = (-0.25 + sqrt(0.0625 + 3.0 * x)) / 1.5;
	return clamp(int(floor(u * 128.0)), 0, 127);
}

float bitToHorizDistMin(int b) {
	float u = float(clamp(b, 0, 127)) / 128.0;
	return AZIMUTH_GUIDE_MAX_DIST * (0.25 * u + 0.75 * u * u);
}

float bitToHorizDistMax(int b) {
	float u = float(clamp(b + 1, 1, 128)) / 128.0;
	return AZIMUTH_GUIDE_MAX_DIST * (0.25 * u + 0.75 * u * u);
}

void setBitRange128(inout uvec4 mask, int b0, int b1) {
	b0 = clamp(b0, 0, 127);
	b1 = clamp(b1, 0, 127);
	if (b0 > b1) return;
	for (int w = 0; w < 4; ++w) {
		int wStart = w * 32;
		int wEnd   = wStart + 31;
		if (b1 < wStart || b0 > wEnd) continue;
		uint lo    = uint(max(b0 - wStart, 0));
		uint hi    = uint(min(b1 - wStart, 31));
		uint count = hi - lo + 1u;
		uint bits  = (count == 32u) ? 0xFFFFFFFFu : (((1u << count) - 1u) << lo);
		mask[w] |= bits;
	}
}

int findLSB128(uvec4 m) {
	if (m.x != 0u) return findLSB(m.x);
	if (m.y != 0u) return 32 + findLSB(m.y);
	if (m.z != 0u) return 64 + findLSB(m.z);
	if (m.w != 0u) return 96 + findLSB(m.w);
	return -1;
}

int findMSB128(uvec4 m) {
	if (m.w != 0u) return 96 + findMSB(m.w);
	if (m.z != 0u) return 64 + findMSB(m.z);
	if (m.y != 0u) return 32 + findMSB(m.y);
	if (m.x != 0u) return findMSB(m.x);
	return -1;
}

int nextSetBit128(uvec4 m, int startBit) {
	if (startBit <= 0) return findLSB128(m);
	if (startBit >= 128) return -1;
	int w = startBit >> 5;
	uint masked = m[w] & (0xFFFFFFFFu << uint(startBit & 31));
	if (masked != 0u) return (w << 5) + findLSB(masked);
	for (int i = w + 1; i < 4; ++i) {
		if (m[i] != 0u) return (i << 5) + findLSB(m[i]);
	}
	return -1;
}

// Conservative 2-bin union for a normalized XZ direction
// uvec4 fetchAzimuthGuideMask(uint guideTexIdx, vec2 horizDir) {
// 	float angle = mod(atan(horizDir.y, horizDir.x), AZIMUTH_GUIDE_TWO_PI);
// 	float fBin  = angle / AZIMUTH_GUIDE_BIN_ANG - 0.5;
// 	int b0 = int(floor(fBin)) & (AZIMUTH_GUIDE_BINS - 1);
// 	int b1 = (b0 + 1) & (AZIMUTH_GUIDE_BINS - 1);
// 	uvec4 m0 = texelFetch(usampler2D(uTextures2D[nonuniformEXT(guideTexIdx)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]), ivec2(b0, 0), 0);
// 	uvec4 m1 = texelFetch(usampler2D(uTextures2D[nonuniformEXT(guideTexIdx)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]), ivec2(b1, 0), 0);
// 	return m0 | m1;
// }

uvec4 fetchAzimuthGuideMask(uint guideTexIdx, vec2 horizDir) {
	float angle = mod(atan(horizDir.y, horizDir.x), AZIMUTH_GUIDE_TWO_PI);
	float fBin  = angle / AZIMUTH_GUIDE_BIN_ANG - 0.5;
	int b0 = int(floor(fBin)) & (AZIMUTH_GUIDE_BINS - 1);
	int b1 = (b0 + 1) & (AZIMUTH_GUIDE_BINS - 1);
	uvec4 m0 = texelFetch(usampler2D(uSampledUTextures2D[nonuniformEXT(guideTexIdx)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]), ivec2(b0, 0), 0);
	uvec4 m1 = texelFetch(usampler2D(uSampledUTextures2D[nonuniformEXT(guideTexIdx)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]), ivec2(b1, 0), 0);
	return m0 | m1;
}

#endif // CLOUD_AZIMUTH_GUIDE_GLSL
