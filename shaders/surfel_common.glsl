#ifndef BRASSICA_SURFEL_COMMON_GLSL
#define BRASSICA_SURFEL_COMMON_GLSL

#include "bindless.glsl"

#define SURFEL_INNER_DIM 16
#define SURFEL_INNER_CELLS (16u * 16u * 16u) // 4,096
#define SURFEL_OUTER_UV 16
#define SURFEL_OUTER_DEPTH 80
#define SURFEL_OUTER_CELLS (6u * 16u * 16u * 80u) // 122,880
#define SURFEL_TOTAL_CELLS (SURFEL_INNER_CELLS + SURFEL_OUTER_CELLS) // 126,976
#define SURFEL_SCAN_BLOCK_SIZE 512u
#define SURFEL_NUM_SCAN_BLOCKS (SURFEL_TOTAL_CELLS / SURFEL_SCAN_BLOCK_SIZE) // 248
#define SURFEL_INVALID_CELL 0xFFFFFFFFu

#define SURFEL_MAX_COUNT 131072u
#define SURFEL_RAYS_PER_SURFEL 16u
#define SURFEL_PI 3.14159265359

#define SURFEL_INNER_HALF_EXTENT 8.0
#define SURFEL_INNER_CELL_SIZE (2.0 * SURFEL_INNER_HALF_EXTENT / float(SURFEL_INNER_DIM)) // 1.0m
#define SURFEL_OUTER_SCALE_BASE 1.125         // 1.0 + 2.0 / 16.0 -> isotropic cubic outer cells
#define SURFEL_INV_LOG_BASE 8.49019094        // 1.0 / log(1.125)
#define SURFEL_MAX_RANGE 98921.6              // 8.0 * pow(1.125, 80.0)
#define SURFEL_MIN_RADIUS 0.35

struct Surfel {
	vec4 posRadius;       // xyz: world position, w: disk radius
	vec4 normalAge;       // xyz: world normal,   w: age in frames (0 = inactive)
	vec4 irradianceShort; // rgb: fast EMA,       w: float(lastSeenFrame)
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

// --- GIBS Spatial Grid Helpers (camera-relative coordinates) ---

// Maps camera-relative vec3 to face-local (u, v, major) where fp.z > 0 along face normal.
// Orthogonal transform: preserves Euclidean sphere distance across all 6 faces.
vec3 surfelToFaceCoords(int face, vec3 p) {
	if (face == 0) return vec3( p.z,  p.y,  p.x); // +X
	if (face == 1) return vec3(-p.z,  p.y, -p.x); // -X
	if (face == 2) return vec3( p.x, -p.z,  p.y); // +Y
	if (face == 3) return vec3( p.x,  p.z, -p.y); // -Y
	if (face == 4) return vec3(-p.x,  p.y,  p.z); // +Z
	return                vec3( p.x,  p.y, -p.z); // -Z
}

bool surfelIsValidCell(uint cellIdx) {
	return cellIdx < SURFEL_TOTAL_CELLS;
}

uint surfelFlattenInner(ivec3 c) {
	return uint(c.x + c.y * SURFEL_INNER_DIM + c.z * SURFEL_INNER_DIM * SURFEL_INNER_DIM);
}

uint surfelFlattenOuter(int face, int iu, int iv, int k) {
	return SURFEL_INNER_CELLS +
		((uint(face) * uint(SURFEL_OUTER_DEPTH) + uint(k)) * uint(SURFEL_OUTER_UV) + uint(iv)) * uint(SURFEL_OUTER_UV) +
		uint(iu);
}

uint surfelRelPosToCell(vec3 relPos) {
	vec3  a = abs(relPos);
	float major = max(a.x, max(a.y, a.z));
	if (major < SURFEL_INNER_HALF_EXTENT) {
		ivec3 c = clamp(
			ivec3(floor((relPos + vec3(SURFEL_INNER_HALF_EXTENT)) / SURFEL_INNER_CELL_SIZE)),
			ivec3(0),
			ivec3(SURFEL_INNER_DIM - 1)
		);
		return surfelFlattenInner(c);
	}
	if (major >= SURFEL_MAX_RANGE) {
		return SURFEL_INVALID_CELL;
	}

	int face = (a.x >= a.y && a.x >= a.z) ? (relPos.x >= 0.0 ? 0 : 1)
		: (a.y >= a.z) ? (relPos.y >= 0.0 ? 2 : 3)
		: (relPos.z >= 0.0 ? 4 : 5);

	vec3  fp = surfelToFaceCoords(face, relPos);
	float invM = 1.0 / max(fp.z, 1e-6);
	int   iu = clamp(int(floor((fp.x * invM * 0.5 + 0.5) * float(SURFEL_OUTER_UV))), 0, SURFEL_OUTER_UV - 1);
	int   iv = clamp(int(floor((fp.y * invM * 0.5 + 0.5) * float(SURFEL_OUTER_UV))), 0, SURFEL_OUTER_UV - 1);
	int   k = clamp(int(floor(log(fp.z / SURFEL_INNER_HALF_EXTENT) * SURFEL_INV_LOG_BASE)), 0, SURFEL_OUTER_DEPTH - 1);
	return surfelFlattenOuter(face, iu, iv, k);
}

// Radius scales proportionally with distance and is capped at 0.60x local cell pitch
// so every surfel stays tightly bounded (~2x2x2 cells) from 1m out to 99km.
float surfelComputeDesiredRadius(float linearDepth, float fovScale, float targetScreenRadiusPx, float screenHeight) {
	float r = linearDepth * fovScale * (targetScreenRadiusPx / max(screenHeight, 1.0));
	float localCellSize = max(SURFEL_INNER_CELL_SIZE, linearDepth * (2.0 / float(SURFEL_OUTER_UV)));
	return clamp(r, SURFEL_MIN_RADIUS, localCellSize * 0.60);
}

float surfelOverlapPad(vec3 relPos, float radius) {
	return radius * 1.002 + max(1e-3, 1e-4 * max(length(relPos), SURFEL_INNER_HALF_EXTENT));
}

bool surfelSphereOverlapsInnerCell(vec3 relPos, float rPad, ivec3 c) {
	vec3 cellMin = vec3(-SURFEL_INNER_HALF_EXTENT) + vec3(c) * SURFEL_INNER_CELL_SIZE;
	vec3 cellMax = cellMin + vec3(SURFEL_INNER_CELL_SIZE);
	vec3 delta = relPos - clamp(relPos, cellMin, cellMax);
	return dot(delta, delta) <= (rPad * rPad);
}

// Conservative 6-plane half-space test against the convex outer frustum cell (iu, iv, k).
bool surfelSphereOverlapsOuterCell(vec3 fp, float rPad, int iu, int iv, int k) {
	float mMin = SURFEL_INNER_HALF_EXTENT * pow(SURFEL_OUTER_SCALE_BASE, float(k));
	float mMax = mMin * SURFEL_OUTER_SCALE_BASE;
	if (fp.z + rPad < mMin || fp.z - rPad > mMax) {
		return false;
	}

	float stepUV = 2.0 / float(SURFEL_OUTER_UV);
	float u0 = -1.0 + float(iu) * stepUV;
	float u1 = u0 + stepUV;
	float v0 = -1.0 + float(iv) * stepUV;
	float v1 = v0 + stepUV;

	if (fp.x - u0 * fp.z < -rPad * sqrt(1.0 + u0 * u0)) return false;
	if (u1 * fp.z - fp.x < -rPad * sqrt(1.0 + u1 * u1)) return false;
	if (fp.y - v0 * fp.z < -rPad * sqrt(1.0 + v0 * v0)) return false;
	if (v1 * fp.z - fp.y < -rPad * sqrt(1.0 + v1 * v1)) return false;
	return true;
}

bool surfelGetOuterFaceRange(
	int face,
	vec3 relPos,
	float rPad,
	out vec3 fp,
	out int kMin,
	out int kMax,
	out int iuMin,
	out int iuMax,
	out int ivMin,
	out int ivMax
) {
	fp = surfelToFaceCoords(face, relPos);
	float m0 = max(fp.z - rPad, SURFEL_INNER_HALF_EXTENT);
	float m1 = min(fp.z + rPad, SURFEL_MAX_RANGE);
	if (m0 > m1) {
		return false;
	}

	float uLo = fp.x - rPad;
	float uHi = fp.x + rPad;
	float uMinNDC = (uLo < 0.0) ? (uLo / m0) : (uLo / m1);
	float uMaxNDC = (uHi > 0.0) ? (uHi / m0) : (uHi / m1);
	if (uMaxNDC < -1.0 || uMinNDC > 1.0) {
		return false;
	}

	float vLo = fp.y - rPad;
	float vHi = fp.y + rPad;
	float vMinNDC = (vLo < 0.0) ? (vLo / m0) : (vLo / m1);
	float vMaxNDC = (vHi > 0.0) ? (vHi / m0) : (vHi / m1);
	if (vMaxNDC < -1.0 || vMinNDC > 1.0) {
		return false;
	}

	kMin = clamp(int(floor(log(m0 / SURFEL_INNER_HALF_EXTENT) * SURFEL_INV_LOG_BASE)), 0, SURFEL_OUTER_DEPTH - 1);
	kMax = clamp(int(floor(log(m1 / SURFEL_INNER_HALF_EXTENT) * SURFEL_INV_LOG_BASE)), 0, SURFEL_OUTER_DEPTH - 1);
	iuMin = clamp(int(floor((uMinNDC * 0.5 + 0.5) * float(SURFEL_OUTER_UV))), 0, SURFEL_OUTER_UV - 1);
	iuMax = clamp(int(floor((uMaxNDC * 0.5 + 0.5) * float(SURFEL_OUTER_UV))), 0, SURFEL_OUTER_UV - 1);
	ivMin = clamp(int(floor((vMinNDC * 0.5 + 0.5) * float(SURFEL_OUTER_UV))), 0, SURFEL_OUTER_UV - 1);
	ivMax = clamp(int(floor((vMaxNDC * 0.5 + 0.5) * float(SURFEL_OUTER_UV))), 0, SURFEL_OUTER_UV - 1);
	return true;
}

// Used by SURFEL_DEBUG_VIEW == 1 to verify maintain/scatter/resolve consistency.
bool surfelCellContainsSphere(vec3 relPos, float radius, uint cellIdx) {
	if (!surfelIsValidCell(cellIdx)) {
		return false;
	}
	float rPad = surfelOverlapPad(relPos, radius);
	if (cellIdx < SURFEL_INNER_CELLS) {
		int x = int(cellIdx % uint(SURFEL_INNER_DIM));
		int y = int((cellIdx / uint(SURFEL_INNER_DIM)) % uint(SURFEL_INNER_DIM));
		int z = int(cellIdx / uint(SURFEL_INNER_DIM * SURFEL_INNER_DIM));
		return surfelSphereOverlapsInnerCell(relPos, rPad, ivec3(x, y, z));
	}
	uint o = cellIdx - SURFEL_INNER_CELLS;
	int  iu = int(o % uint(SURFEL_OUTER_UV));
	o /= uint(SURFEL_OUTER_UV);
	int  iv = int(o % uint(SURFEL_OUTER_UV));
	o /= uint(SURFEL_OUTER_UV);
	int  k = int(o % uint(SURFEL_OUTER_DEPTH));
	int  face = int(o / uint(SURFEL_OUTER_DEPTH));
	vec3 fp = surfelToFaceCoords(face, relPos);
	return surfelSphereOverlapsOuterCell(fp, rPad, iu, iv, k);
}

// Single source of truth for cell traversal in both surfel_maintain and surfel_grid_scatter.
#define SURFEL_FOR_EACH_OVERLAPPING_CELL(REL_POS, RADIUS, CELL_IDX_VAR, BODY)                              \
	{                                                                                                      \
		float _sc_rPad = surfelOverlapPad((REL_POS), (RADIUS));                                            \
		if (all(lessThanEqual(abs(REL_POS) - vec3(_sc_rPad), vec3(SURFEL_INNER_HALF_EXTENT)))) {           \
			ivec3 _sc_min = clamp(                                                                         \
				ivec3(floor(((REL_POS) - vec3(_sc_rPad) + vec3(SURFEL_INNER_HALF_EXTENT)) / SURFEL_INNER_CELL_SIZE)), \
				ivec3(0), ivec3(SURFEL_INNER_DIM - 1));                                                    \
			ivec3 _sc_max = clamp(                                                                         \
				ivec3(floor(((REL_POS) + vec3(_sc_rPad) + vec3(SURFEL_INNER_HALF_EXTENT)) / SURFEL_INNER_CELL_SIZE)), \
				ivec3(0), ivec3(SURFEL_INNER_DIM - 1));                                                    \
			for (int _sc_z = _sc_min.z; _sc_z <= _sc_max.z; ++_sc_z) {                                     \
				for (int _sc_y = _sc_min.y; _sc_y <= _sc_max.y; ++_sc_y) {                                 \
					for (int _sc_x = _sc_min.x; _sc_x <= _sc_max.x; ++_sc_x) {                             \
						ivec3 _sc_c = ivec3(_sc_x, _sc_y, _sc_z);                                          \
						if (surfelSphereOverlapsInnerCell((REL_POS), _sc_rPad, _sc_c)) {                   \
							uint CELL_IDX_VAR = surfelFlattenInner(_sc_c);                                 \
							BODY                                                                           \
						}                                                                                  \
					}                                                                                      \
				}                                                                                          \
			}                                                                                              \
		}                                                                                                  \
		for (int _sc_f = 0; _sc_f < 6; ++_sc_f) {                                                          \
			vec3 _sc_fp;                                                                                   \
			int  _sc_k0, _sc_k1, _sc_u0, _sc_u1, _sc_v0, _sc_v1;                                           \
			if (surfelGetOuterFaceRange(_sc_f, (REL_POS), _sc_rPad, _sc_fp, _sc_k0, _sc_k1, _sc_u0, _sc_u1, _sc_v0, _sc_v1)) { \
				for (int _sc_k = _sc_k0; _sc_k <= _sc_k1; ++_sc_k) {                                       \
					for (int _sc_v = _sc_v0; _sc_v <= _sc_v1; ++_sc_v) {                                   \
						for (int _sc_u = _sc_u0; _sc_u <= _sc_u1; ++_sc_u) {                               \
							if (surfelSphereOverlapsOuterCell(_sc_fp, _sc_rPad, _sc_u, _sc_v, _sc_k)) {    \
								uint CELL_IDX_VAR = surfelFlattenOuter(_sc_f, _sc_u, _sc_v, _sc_k);        \
								BODY                                                                       \
							}                                                                              \
						}                                                                                  \
					}                                                                                      \
				}                                                                                          \
			}                                                                                              \
		}                                                                                                  \
	}

// --- Orthonormal Basis, Hemi-Octahedral Projection & Hash ---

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

#endif // BRASSICA_SURFEL_COMMON_GLSL
