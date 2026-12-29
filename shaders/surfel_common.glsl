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

#define SURFEL_PRIORITY_BINS 16u
#define SURFEL_EVICT_FADE_FRAMES 12u
#define SURFEL_DIRTY_WORDS ((SURFEL_TOTAL_CELLS + 31u) / 32u) // 3,968
#define SURFEL_FLAG_REENTERED (1u << 24u)
#define SURFEL_DORMANT_FRAMES 20u

// 16 bytes per surfel (flagsAndBin: [0..7] priorityBin, [8..15] fadeState,
// [16..23] selfDirtyTTL, [24] reentered)
struct SurfelMeta {
	uint lastIntegratedFrame;
	uint integratedCount;
	uint flagsAndBin;
	uint reserved;
};

struct SurfelTaskHeader {
	uint  dispatchX;      // offset 0  (VkDispatchIndirectCommand)
	uint  dispatchY;      // offset 4
	uint  dispatchZ;      // offset 8
	uint  taskCount;      // offset 12
	uint  newCutoffBin;   // offset 16 (bins 14..15)
	float newAcceptProb;  // offset 20
	uint  normCutoffBin;  // offset 24 (bins 1..13)
	float normAcceptProb; // offset 28
};

layout(std430, set = 1, binding = 6) buffer SurfelMetaBufferArray {
	SurfelMeta metas[];
}
uSurfelMetas[];

layout(std430, set = 1, binding = 6) buffer SurfelTaskHeaderBufferArray {
	SurfelTaskHeader header;
}
uSurfelTaskHeaders[];

#define SURFEL_RESTIR_MAX_TEMPORAL_M 12u
#define SURFEL_RESTIR_MAX_AGE_FRAMES 6u
#define SURFEL_RESTIR_SPATIAL_NEIGHBORS 3u

// 64 bytes per surfel (std430, cache-line aligned).
struct SurfelReservoir {
	vec4 hitPosAndDist;   // xyz: world hitPos (or unit rayDir if sky), w: hitDist (< 0.0 => sky miss)
	vec4 hitNormalAndW;   // xyz: hitNormal (or -rayDir if sky), w: unbiased weight W
	vec4 radAndM;         // rgb: raw incoming radiance L_i (unweighted), w: float(M) (0 = empty)
	vec4 extra;           // rgb: batch direct avgRad (integrate -> spatial), w: float(birthFrame)
};

layout(std430, set = 1, binding = 6) buffer SurfelReservoirBufferArray {
	SurfelReservoir reservoirs[];
}
uSurfelReservoirs[];

SurfelReservoir surfelEmptyReservoir() {
	SurfelReservoir r;
	r.hitPosAndDist = vec4(0.0, 1.0, 0.0, -1.0);
	r.hitNormalAndW = vec4(0.0, -1.0, 0.0, 0.0);
	r.radAndM = vec4(0.0);
	r.extra = vec4(0.0);
	return r;
}

float surfelLuminance(vec3 c) {
	return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
}

// Target PDF matching cosine-weighted irradiance integral E/PI = (1/PI) * integral(L_i * cosTheta dOmega).
float surfelRestirTargetPdf(vec3 rad, vec3 dirToSample, vec3 receiverNormal) {
	float cosTheta = max(dot(receiverNormal, dirToSample), 0.0);
	return surfelLuminance(rad) * cosTheta / SURFEL_PI;
}

float surfelRestirEvalTargetAtReceiver(SurfelReservoir res, vec3 rPos, vec3 rNormal, out vec3 dirOut) {
	if (res.hitPosAndDist.w < 0.0) {
		dirOut = normalize(res.hitPosAndDist.xyz);
	} else {
		vec3 v = res.hitPosAndDist.xyz - rPos;
		float d = length(v);
		if (d < 1e-4) {
			dirOut = rNormal;
			return 0.0;
		}
		dirOut = v / d;
	}
	return surfelRestirTargetPdf(res.radAndM.rgb, dirOut, rNormal);
}

// Computes shift Jacobian |dOmega_dst / dOmega_src| for shifting src's hit point to dst.
// Returns false when the shift hits backfaces, near-zero distance, or exceeds maxJacobian.
bool surfelRestirComputeShift(
	SurfelReservoir sampleRes,
	vec3            srcPos,
	vec3            dstPos,
	float           maxJacobian,
	out vec3        srcDir,
	out vec3        dstDir,
	out float       dstDist,
	out float       jacobian
) {
	if (sampleRes.hitPosAndDist.w < 0.0) {
		srcDir = normalize(sampleRes.hitPosAndDist.xyz);
		dstDir = srcDir;
		dstDist = -1.0;
		jacobian = 1.0; // infinite sky direction carries zero positional parallax
		return true;
	}

	vec3  vSrc = sampleRes.hitPosAndDist.xyz - srcPos;
	vec3  vDst = sampleRes.hitPosAndDist.xyz - dstPos;
	float dSrc = length(vSrc);
	float dDst = length(vDst);
	if (dSrc < 0.1 || dDst < 0.1) {
		return false;
	}

	srcDir = vSrc / dSrc;
	dstDir = vDst / dDst;
	dstDist = dDst;

	float cosSrc = max(dot(sampleRes.hitNormalAndW.xyz, -srcDir), 0.0);
	float cosDst = max(dot(sampleRes.hitNormalAndW.xyz, -dstDir), 0.0);
	if (cosSrc < 0.05 || cosDst < 0.05) {
		return false;
	}

	float j = (cosDst / cosSrc) * ((dSrc * dSrc) / (dDst * dDst));
	if (isnan(j) || isinf(j) || j < (1.0 / maxJacobian) || j > maxJacobian) {
		return false;
	}
	jacobian = j;
	return true;
}

bool surfelRestirUpdate(
	inout float           wSum,
	inout float           mSum,
	inout SurfelReservoir winner,
	SurfelReservoir       cand,
	float                 weight,
	float                 candM,
	float                 rng01
) {
	mSum += candM;
	if (weight <= 0.0 || isnan(weight) || isinf(weight)) {
		return false;
	}
	wSum += weight;
	if (rng01 * wSum < weight) {
		winner = cand;
		return true;
	}
	return false;
}

uint surfelRaysForBin(uint bin, uint baseRays) {
	if (bin == 0u) return 0u;
	if (bin >= 14u) return clamp(baseRays, 4u, 8u);       // newborns & re-entry: cap at 8 so more wake up
	if (bin >= 11u) return clamp(baseRays * 2u, 4u, 16u); // hot dirty / high-coverage
	if (bin >= 6u)  return clamp(baseRays, 2u, 16u);      // normal visible
	return clamp(max(baseRays / 2u, 2u), 2u, 16u);        // calm maintenance
}

bool surfelDirtyRead(uint dirtyBufIdx, uint baseWord, uint cellIdx) {
	uint w = uSurfelUintBufs[nonuniformEXT(dirtyBufIdx)].data[baseWord + (cellIdx >> 5u)];
	return (w & (1u << (cellIdx & 31u))) != 0u;
}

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

bool surfelCellNeighborDirty(uint dirtyBufIdx, uint baseWord, uint cellIdx) {
	if (!surfelIsValidCell(cellIdx)) {
		return false;
	}
	if (surfelDirtyRead(dirtyBufIdx, baseWord, cellIdx)) {
		return true;
	}
	if (cellIdx < SURFEL_INNER_CELLS) {
		int x = int(cellIdx % uint(SURFEL_INNER_DIM));
		int y = int((cellIdx / uint(SURFEL_INNER_DIM)) % uint(SURFEL_INNER_DIM));
		int z = int(cellIdx / uint(SURFEL_INNER_DIM * SURFEL_INNER_DIM));
		if (x > 0 && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenInner(ivec3(x - 1, y, z)))) return true;
		if (x + 1 < SURFEL_INNER_DIM && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenInner(ivec3(x + 1, y, z)))) return true;
		if (y > 0 && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenInner(ivec3(x, y - 1, z)))) return true;
		if (y + 1 < SURFEL_INNER_DIM && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenInner(ivec3(x, y + 1, z)))) return true;
		if (z > 0 && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenInner(ivec3(x, y, z - 1)))) return true;
		if (z + 1 < SURFEL_INNER_DIM && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenInner(ivec3(x, y, z + 1)))) return true;
		return false;
	}
	uint o = cellIdx - SURFEL_INNER_CELLS;
	int  iu = int(o % uint(SURFEL_OUTER_UV));
	o /= uint(SURFEL_OUTER_UV);
	int  iv = int(o % uint(SURFEL_OUTER_UV));
	o /= uint(SURFEL_OUTER_UV);
	int  k = int(o % uint(SURFEL_OUTER_DEPTH));
	int  face = int(o / uint(SURFEL_OUTER_DEPTH));
	if (iu > 0 && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenOuter(face, iu - 1, iv, k))) return true;
	if (iu + 1 < SURFEL_OUTER_UV && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenOuter(face, iu + 1, iv, k))) return true;
	if (iv > 0 && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenOuter(face, iu, iv - 1, k))) return true;
	if (iv + 1 < SURFEL_OUTER_UV && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenOuter(face, iu, iv + 1, k))) return true;
	if (k > 0 && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenOuter(face, iu, iv, k - 1))) return true;
	if (k + 1 < SURFEL_OUTER_DEPTH && surfelDirtyRead(dirtyBufIdx, baseWord, surfelFlattenOuter(face, iu, iv, k + 1))) return true;
	return false;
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

vec2 surfelDirToMomentUV(vec3 worldDir, vec3 normal) {
	vec3 t, b;
	surfelBuildBasis(normal, t, b);
	vec3 localDir = vec3(dot(worldDir, t), dot(worldDir, b), max(dot(worldDir, normal), 0.0));
	return clamp(surfelDirToHemiOct(localDir), vec2(0.0), vec2(0.9999));
}

uint surfelDirToMomentCell(vec3 worldDir, vec3 normal) {
	vec2  uv = surfelDirToMomentUV(worldDir, normal);
	ivec2 coord = ivec2(uv * 4.0);
	return uint(coord.y * 4 + coord.x);
}

float surfelHash13(vec3 p3) {
	p3 = fract(p3 * 0.1031);
	p3 += dot(p3, p3.zyx + 31.32);
	return fract((p3.x + p3.y) * p3.z);
}

#endif // BRASSICA_SURFEL_COMMON_GLSL
