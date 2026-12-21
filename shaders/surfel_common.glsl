#ifndef BRASSICA_SURFEL_COMMON_GLSL
#define BRASSICA_SURFEL_COMMON_GLSL

#include "bindless.glsl"

#define SURFEL_GRID_DIM ivec3(64, 32, 64)
#define SURFEL_TOTAL_CELLS (64u * 32u * 64u) // 131,072
#define SURFEL_SCAN_BLOCK_SIZE 512u
#define SURFEL_NUM_SCAN_BLOCKS (SURFEL_TOTAL_CELLS / SURFEL_SCAN_BLOCK_SIZE) // 256
#define SURFEL_MAX_COUNT 131072u
#define SURFEL_MAX_GRID_LIST_ENTRIES (SURFEL_MAX_COUNT * 16u) // 2,097,152
#define SURFEL_RAYS_PER_SURFEL 16u
#define SURFEL_PI 3.14159265359

struct Surfel {
	vec4 posRadius;       // xyz: world position, w: disk radius
	vec4 normalAge;       // xyz: world normal,   w: age in frames (0 = inactive)
	vec4 irradianceShort; // rgb: fast EMA,       w: uintBitsToFloat(lastSeenFrame)
	vec4 irradianceLong;  // rgb: resolved GI,    w: luminance variance
};

// Bindless storage-buffer aliases on set 1, binding 6.
layout(std430, set = 1, binding = 6) buffer SurfelPoolBufferArray {
	Surfel surfels[];
}
uSurfelPools[];

// 16 hemi-octahedral cells per surfel: vec2(meanDepth, meanDepthSq)
layout(std430, set = 1, binding = 6) buffer SurfelMomentsBufferArray {
	vec2 moments[];
}
uSurfelMoments[];

layout(std430, set = 1, binding = 6) buffer SurfelPoolStateBufferArray {
	int  freeCount;
	uint activeCount;
	uint initialized;
	uint pad0;
	uint freeList[];
}
uSurfelPoolStates[];

layout(std430, set = 1, binding = 6) buffer SurfelUintBufferArray {
	uint data[];
}
uSurfelUintBufs[];

// --- Spatial Grid Helpers ---

ivec3 surfelWorldToCell(vec3 worldPos, vec3 gridOrigin, float cellSize) {
	return ivec3(floor((worldPos - gridOrigin) / cellSize));
}

bool surfelIsValidCell(ivec3 c) {
	return all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, SURFEL_GRID_DIM));
}

uint surfelFlattenCell(ivec3 c) {
	return uint(c.x + c.y * SURFEL_GRID_DIM.x + c.z * SURFEL_GRID_DIM.x * SURFEL_GRID_DIM.y);
}

void surfelGetCellBounds(vec3 pos, float radius, vec3 gridOrigin, float cellSize, out ivec3 minC, out ivec3 maxC) {
	minC = clamp(surfelWorldToCell(pos - vec3(radius), gridOrigin, cellSize), ivec3(0), SURFEL_GRID_DIM - 1);
	maxC = clamp(surfelWorldToCell(pos + vec3(radius), gridOrigin, cellSize), ivec3(0), SURFEL_GRID_DIM - 1);
}

float surfelComputeDesiredRadius(float linearDepth, float fovScale, float targetScreenRadiusPx, float screenHeight, float maxSurfelRadius) {
	float r = linearDepth * fovScale * (targetScreenRadiusPx / max(screenHeight, 1.0));
	float minR = min(1.0, maxSurfelRadius);
	return clamp(r, minR, maxSurfelRadius);
}

// --- Orthonormal Basis & Hemi-Octahedral Projection ---

void surfelBuildBasis(vec3 n, out vec3 t, out vec3 b) {
	vec3 up = abs(n.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
	t = normalize(cross(up, n));
	b = cross(n, t);
}

vec2 surfelDirToHemiOct(vec3 localDir) {
	localDir.xy /= (abs(localDir.x) + abs(localDir.y) + max(localDir.z, 1e-5));
	return vec2(localDir.x + localDir.y, localDir.x - localDir.y) * 0.5 + 0.5;
}

uint surfelDirToMomentCell(vec3 worldDir, vec3 normal) {
	vec3 t, b;
	surfelBuildBasis(normal, t, b);
	vec3 localDir = vec3(dot(worldDir, t), dot(worldDir, b), max(dot(worldDir, normal), 0.0));
	vec2 uv = clamp(surfelDirToHemiOct(localDir), vec2(0.0), vec2(0.9999));
	ivec2 coord = ivec2(uv * 4.0);
	return uint(coord.y * 4 + coord.x);
}

float surfelHash13(vec3 p3) {
	p3 = fract(p3 * 0.1031);
	p3 += dot(p3, p3.zyx + 31.32);
	return fract((p3.x + p3.y) * p3.z);
}

bool surfelSphereOverlapsCell(vec3 pos, float radius, ivec3 cell, vec3 gridOrigin, float cellSize) {
	vec3 localPos = pos - gridOrigin;
	vec3 cellMin = vec3(cell) * cellSize;
	vec3 cellMax = cellMin + vec3(cellSize);
	vec3 delta = localPos - clamp(localPos, cellMin, cellMax);
	return dot(delta, delta) <= (radius * radius);
}

#endif // BRASSICA_SURFEL_COMMON_GLSL
