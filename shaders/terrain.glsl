#ifndef BRASSICA_TERRAIN_GLSL
#define BRASSICA_TERRAIN_GLSL

#include "bindless.glsl"
#include "helpers/culling.glsl"
#include "helpers/octahedral.glsl"
#include "helpers/whittaker.glsl"
#include "terrain_dirty.glsl"
#include "helpers/climate_sample.glsl"

// ============================================================================
// O(1) Toroidal SSBO Terrain Sampling (driven by FrameUBO uTerrainSSBOIndices)
// ============================================================================
const uint  kTerrainSSBO_ChunkDim     = 17u;
const uint  kTerrainSSBO_VertsPerChunk = 289u;
const uint  kTerrainSSBO_ChunksPerRow = 16u;
const int   kTerrainSSBO_RowMask      = 15;
const uint  kTerrainSSBO_NumLODs      = 12u;
const float kTerrainSSBO_BaseChunkSize = 32.0;

struct TerrainSSBOAttr {
	vec4 normalAndBiome;
	vec4 materialAndVar;
};

struct TerrainSSBOMeta {
	vec2  worldOriginXZ;
	float minHeight;
	float maxHeight;
	int   coordX;
	int   coordZ;
	uint  lod;
	uint  flags;
};

layout(set = 1, binding = 6, std430) readonly buffer TerrainSSBO_PageTableArray {
	uint slots[];
}
uTerrainSSBO_PageTable[];

layout(set = 1, binding = 6, std430) readonly buffer TerrainSSBO_PosArray {
	vec4 positions[];
}
uTerrainSSBO_Pos[];

layout(set = 1, binding = 6, std430) readonly buffer TerrainSSBO_AttrArray {
	TerrainSSBOAttr attrs[];
}
uTerrainSSBO_Attr[];

layout(set = 1, binding = 6, std430) readonly buffer TerrainSSBO_MetaArray {
	TerrainSSBOMeta chunks[];
}
uTerrainSSBO_Meta[];

// Finds the finest resident toroidal chunk covering worldXZ starting at minLod.
// Returns physicalSlot (0xFFFFFFFF if none resident) and outputs chunkSize & local grid UV [0..16].
uint findTerrainSSBOChunk(vec2 worldXZ, uint minLod, out float outChunkSize, out vec2 outGridCoord, out uint outLod) {
	outChunkSize = kTerrainSSBO_BaseChunkSize;
	outGridCoord = vec2(0.0);
	outLod = 0u;
	if (uTerrainSSBOIndices.x == 0u || uTerrainSSBOIndices.y == 0u || uTerrainSSBOIndices.z == 0u) {
		return 0xFFFFFFFFu;
	}

	vec2 camXZ = getCameraPos().xz;
	uint startLod = min(minLod, kTerrainSSBO_NumLODs - 1u);
	for (uint lod = startLod; lod < kTerrainSSBO_NumLODs; ++lod) {
		float chunkSize = kTerrainSSBO_BaseChunkSize * exp2(float(lod));
		int   camCellX = int(floor(camXZ.x / chunkSize));
		int   camCellZ = int(floor(camXZ.y / chunkSize));
		int   cellX = int(floor(worldXZ.x / chunkSize));
		int   cellZ = int(floor(worldXZ.y / chunkSize));

		if (cellX >= camCellX - 8 && cellX < camCellX + 8 &&
		    cellZ >= camCellZ - 8 && cellZ < camCellZ + 8) {
			uint tx = uint(cellX & kTerrainSSBO_RowMask);
			uint tz = uint(cellZ & kTerrainSSBO_RowMask);
			uint virtualId = lod * (kTerrainSSBO_ChunksPerRow * kTerrainSSBO_ChunksPerRow) +
			                 tz * kTerrainSSBO_ChunksPerRow + tx;
			uint phys = uTerrainSSBO_PageTable[nonuniformEXT(uTerrainSSBOIndices.x)].slots[virtualId];
			if (phys != 0xFFFFFFFFu) {
				vec2 originXZ = vec2(float(cellX) * chunkSize, float(cellZ) * chunkSize);
				vec2 localUV = clamp((worldXZ - originXZ) / chunkSize, vec2(0.0), vec2(1.0));
				outChunkSize = chunkSize;
				outGridCoord = localUV * float(kTerrainSSBO_ChunkDim - 1u);
				outLod = lod;
				return phys;
			}
		}
	}
	return 0xFFFFFFFFu;
}

bool sampleTerrainSSBO(
	vec2      worldXZ,
	uint      minLod,
	out float outHeight,
	out float outVariance,
	out vec3  outNormal,
	out vec4  outBiomeWaterRidgeSub
) {
	float chunkSize;
	vec2  gridCoord;
	uint  actualLod;
	uint  phys = findTerrainSSBOChunk(worldXZ, minLod, chunkSize, gridCoord, actualLod);
	if (phys == 0xFFFFFFFFu) {
		outHeight = 0.0;
		outVariance = 0.0;
		outNormal = vec3(0.0, 1.0, 0.0);
		outBiomeWaterRidgeSub = vec4(0.5, 0.0, 0.0, 0.0);
		return false;
	}

	uint i0 = min(uint(floor(gridCoord.x)), kTerrainSSBO_ChunkDim - 2u);
	uint j0 = min(uint(floor(gridCoord.y)), kTerrainSSBO_ChunkDim - 2u);
	float fx = clamp(gridCoord.x - float(i0), 0.0, 1.0);
	float fz = clamp(gridCoord.y - float(j0), 0.0, 1.0);

	uint base = phys * kTerrainSSBO_VertsPerChunk;
	uint idx00 = base + j0 * kTerrainSSBO_ChunkDim + i0;
	uint idx10 = idx00 + 1u;
	uint idx01 = idx00 + kTerrainSSBO_ChunkDim;
	uint idx11 = idx01 + 1u;

	uint posIdx = uTerrainSSBOIndices.y;
	uint attrIdx = uTerrainSSBOIndices.z;

	float h00 = uTerrainSSBO_Pos[nonuniformEXT(posIdx)].positions[idx00].w;
	float h10 = uTerrainSSBO_Pos[nonuniformEXT(posIdx)].positions[idx10].w;
	float h01 = uTerrainSSBO_Pos[nonuniformEXT(posIdx)].positions[idx01].w;
	float h11 = uTerrainSSBO_Pos[nonuniformEXT(posIdx)].positions[idx11].w;
	outHeight = mix(mix(h00, h10, fx), mix(h01, h11, fx), fz);

	TerrainSSBOAttr a00 = uTerrainSSBO_Attr[nonuniformEXT(attrIdx)].attrs[idx00];
	TerrainSSBOAttr a10 = uTerrainSSBO_Attr[nonuniformEXT(attrIdx)].attrs[idx10];
	TerrainSSBOAttr a01 = uTerrainSSBO_Attr[nonuniformEXT(attrIdx)].attrs[idx01];
	TerrainSSBOAttr a11 = uTerrainSSBO_Attr[nonuniformEXT(attrIdx)].attrs[idx11];

	vec4 nb = mix(mix(a00.normalAndBiome, a10.normalAndBiome, fx),
	              mix(a01.normalAndBiome, a11.normalAndBiome, fx), fz);
	vec4 mv = mix(mix(a00.materialAndVar, a10.materialAndVar, fx),
	              mix(a01.materialAndVar, a11.materialAndVar, fx), fz);

	float nLen = length(nb.xyz);
	outNormal = (nLen > 1e-5) ? (nb.xyz / nLen) : vec3(0.0, 1.0, 0.0);
	outVariance = mv.w;
	outBiomeWaterRidgeSub = vec4(nb.w, mv.x, mv.y, mv.z);
	return true;
}

vec2 sampleTerrainSSBOMinMax(vec2 worldXZ, uint minLod) {
	float chunkSize;
	vec2  gridCoord;
	uint  actualLod;
	uint  phys = findTerrainSSBOChunk(worldXZ, minLod, chunkSize, gridCoord, actualLod);
	if (phys == 0xFFFFFFFFu || uTerrainSSBOIndices.w == 0u) {
		return vec2(-200.0, 1500.0);
	}
	TerrainSSBOMeta m = uTerrainSSBO_Meta[nonuniformEXT(uTerrainSSBOIndices.w)].chunks[phys];
	return vec2(m.minHeight, m.maxHeight);
}

// Toroidal UV mapping helper for terrain clipmap textures
vec2 sampleToroidalUV(vec2 worldXZ, uint level, uint textureDim) {
    float baseTexelSize = (getBaseTexelSize() > 0.0) ? getBaseTexelSize() : 0.5;
    float texelSize = baseTexelSize * getLODScale(float(level));
    float dim = float((textureDim > 0u) ? textureDim : TerrainTextureDim);

    // Remove floor() to preserve continuous sub-texel precision
    vec2 worldGrid = worldXZ / texelSize;

    vec2 texelCoord = mod(worldGrid + dim * 0.5, dim);

    // Add 0.5 to shift from texel corners to texel centers
    return (texelCoord + 0.5) / dim;
}

// Sample terrain clipmap (r = height, g = variance, ba = octahedral encoded normal)
// Falls back to O(1) SSBO chunk buffers when clipmapIndex == 0u (legacy clipmap retired).
vec4 sampleTerrainClipmap(
	uint  clipmapIndex,
	vec2  worldXZ,
	uint  level,
	uint  textureDim
) {
	if (clipmapIndex == 0u) {
		float h, var;
		vec3  n;
		vec4  brs;
		sampleTerrainSSBO(worldXZ, level, h, var, n, brs);
		vec2 oct = directionToOctahedralUV(n);
		return vec4(h, var, oct.x, oct.y);
	}
	vec2 uv = sampleToroidalUV(worldXZ, level, textureDim);
	return SAMPLE_ARRAY_WRAP(clipmapIndex, vec3(uv, float(level)));
}

// Sample terrain min-max height map (r = min height, g = max height)
vec2 sampleTerrainMinMax(
	uint  minMaxIndex,
	vec2  worldXZ,
	uint  level,
	uint  textureDim
) {
	if (minMaxIndex == 0u) {
		return sampleTerrainSSBOMinMax(worldXZ, level);
	}
	vec2 uv = sampleToroidalUV(worldXZ, level, textureDim);
	return SAMPLE_ARRAY_WRAP(minMaxIndex, vec3(uv, float(level))).rg;
}

// Sample terrain biome map (r = biome, g = water level, b = erosion ridge map, a = substrate map)
vec4 sampleTerrainBiome(
	uint  terrainBiomeIndex,
	vec2  worldXZ,
	uint  level,
	uint  textureDim
) {
	if (terrainBiomeIndex == 0u) {
		float h, var;
		vec3  n;
		vec4  brs;
		sampleTerrainSSBO(worldXZ, level, h, var, n, brs);
		return brs;
	}
	vec2 uv = sampleToroidalUV(worldXZ, level, textureDim);
	return SAMPLE_ARRAY_WRAP(terrainBiomeIndex, vec3(uv, float(level)));
}

// Sample planar weather and Whittaker biome texture
vec4 sampleTerrainWeatherBiome(uint weatherStorageIdx, vec3 worldPos) {
	float worldExtent = 2.0 * FAKE_PLANET_RADIUS * 3.14159265359;
	vec2 uv = (worldPos.xz / worldExtent) + 0.5;
	return SAMPLE_LINEAR(weatherStorageIdx, fract(uv));
}

// -----------------------------------------------------------------------------
// TERRAIN OCCLUSION
// -----------------------------------------------------------------------------
//
// A real hierarchical min-max traversal against the clipmap's mip chain -- a quadtree-style
// march that climbs to coarser mips (and, past a layer's own safety window, coarser clipmap
// layers) while cells read as fully clear, and descends again wherever a cell's bound is
// ambiguous, instead of a flat fixed-step march. One shared core (traceTerrainOcclusion) plus
// two thin wrappers matching the two shapes callers need: an AABB test and a direct
// origin/direction/distance test. Horizon-drop aware exactly: every height comparison is made
// against the ray's exact convex curvature profile over the step in question (terrainRaySegmentMinG
// below), not a per-sample approximation -- the same worldY -= d^2/(2*FAKE_PLANET_RADIUS)
// correction every other curved-world consumer uses (terrain.mesh/foliage.mesh/particle.mesh/
// deferred.frag), just minimized exactly over each step instead of sampled at its endpoints.
// isBeyondHorizon (helpers/culling.glsl) is still used as a cheap full-reject in the AABB
// wrapper before any traversal happens.

#ifndef TERRAIN_OCCLUSION_MAX_ITERATIONS
#define TERRAIN_OCCLUSION_MAX_ITERATIONS 64
#endif

// Bundles the indices/counts every occlusion call needs so call sites pass one value instead
// of several. refHeight is the reference surface isBeyondHorizon measures altitude from --
// pass the water level (or 0 on dry maps). No clipmapIndex: the hierarchical tracer below never
// needs an exact clipmap sample, only the min/max chain, so there's nothing for it to read.
struct TerrainOcclusionContext {
	uint  minMaxIndex;
	uint  textureDim;
	uint  numLevels;
	float refHeight;
};

TerrainOcclusionContext makeTerrainOcclusionContext(
	uint  minMaxIndex,
	uint  textureDim,
	uint  numLevels,
	float refHeight
) {
	TerrainOcclusionContext ctx;
	ctx.minMaxIndex = minMaxIndex;
	ctx.textureDim = textureDim;
	ctx.numLevels = numLevels;
	ctx.refHeight = refHeight;
	return ctx;
}

// Explicit-mip counterpart to sampleTerrainMinMax above. SAMPLE_ARRAY_WRAP's texture()
// call has no LOD argument, so in any stage without automatic fragment derivatives
// (compute/task/mesh -- every current and planned caller of this file's occlusion helpers)
// it always resolves to mip 0, silently skipping every coarser level
// TerrainMinMaxDownsampleNode built. texelFetch (not a filtered sample -- interpolating
// two "max" texels would no longer be a valid conservative bound) against an explicit mip
// is what actually reaches those levels.
vec2 sampleTerrainMinMaxMip(
	uint  minMaxIndex,
	vec2  worldXZ,
	uint  level,
	uint  mip,
	uint  textureDim
) {
	if (minMaxIndex == 0u) {
		return sampleTerrainSSBOMinMax(worldXZ, level);
	}
	int   dimInt    = int((textureDim > 0u) ? textureDim : TerrainTextureDim);
	int   halfDim   = dimInt >> 1;
	float ts        = texelSize(level);
	ivec2 camGrid   = ivec2(floor(terrainLevelSnappedCam(level) / ts));
	ivec2 worldGrid = ivec2(floor(worldXZ / ts));

	ivec2 logical    = clamp(worldGrid - camGrid + halfDim, ivec2(0), ivec2(dimInt - 1));
	ivec2 texelCoord = ((camGrid + logical) % dimInt + dimInt) % dimInt;

	if (mip == 0u) {
		ivec2 pixNext = ivec2(
			(logical.x + 1 < dimInt) ? ((texelCoord.x + 1) % dimInt) : texelCoord.x,
			(logical.y + 1 < dimInt) ? ((texelCoord.y + 1) % dimInt) : texelCoord.y
		);
		vec2 a = texelFetch(
			sampler2DArray(uTextureArrays[nonuniformEXT(minMaxIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
			ivec3(texelCoord.x, texelCoord.y, int(level)), 0
		).rg;
		vec2 b = texelFetch(
			sampler2DArray(uTextureArrays[nonuniformEXT(minMaxIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
			ivec3(pixNext.x, texelCoord.y, int(level)), 0
		).rg;
		vec2 c = texelFetch(
			sampler2DArray(uTextureArrays[nonuniformEXT(minMaxIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
			ivec3(texelCoord.x, pixNext.y, int(level)), 0
		).rg;
		vec2 d = texelFetch(
			sampler2DArray(uTextureArrays[nonuniformEXT(minMaxIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
			ivec3(pixNext.x, pixNext.y, int(level)), 0
		).rg;
		return vec2(min(min(a.x, b.x), min(c.x, d.x)), max(max(a.y, b.y), max(c.y, d.y)));
	}

	int  mipDim = max(1, dimInt >> int(mip));
	ivec2 mipTexel = clamp(ivec2(texelCoord) >> int(mip), ivec2(0), ivec2(mipDim - 1));

	return texelFetch(
		sampler2DArray(uTextureArrays[nonuniformEXT(minMaxIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
		ivec3(mipTexel, int(level)),
		int(mip)
	).rg;
}

// Half-extent (world units) of level L's 0.9-safety Chebyshev window around the camera --
// shared with the hierarchical tracer below, which needs every level's window, not just
// level 0's.
float terrainLevelHalfExtent(uint level, uint textureDim) {
    float dim = float((textureDim > 0u) ? textureDim : TerrainTextureDim);
    return (0.5 * dim - 2.0) * texelSize(level);
}

// Camera-centered LOD pick for a world-space point, generalizing deferred.frag's
// calculateRayLOD (which hardcodes baseRadius=272.0 for its own short reflection-probe
// range) into something usable for an arbitrarily long occlusion march. Returns
// numLevels itself as an "out of clipmap coverage" sentinel for the march to stop on.
uint terrainClipmapLevelFor(vec2 worldXZ, uint textureDim, uint numLevels) {
    for (uint level = 0u; level < numLevels; ++level) {
        vec2 d = abs(worldXZ - terrainLevelSnappedCam(level));
        if (max(d.x, d.y) <= terrainLevelHalfExtent(level, textureDim)) {
            return level;
        }
    }
    return numLevels;
}

// Sample terrain clipmap (r = height, g = variance, ba = octahedral encoded normal)
vec4 sampleTerrainDetailsAtPoint(
	uint  clipmapIndex,
	vec2  worldXZ,
	uint  textureDim
) {
	uint level = terrainClipmapLevelFor(worldXZ, textureDim, 11);
	return sampleTerrainClipmap(clipmapIndex, worldXZ, level, textureDim);
}

// Same curvature correction every other curved-world consumer applies at its own sample
// points (terrain.mesh/foliage.mesh/particle.mesh/deferred.frag) -- kept camera-centered
// here too, consistent with how the world is actually drawn.
float terrainDropOff(vec2 worldXZ) {
	vec2 flatXZ = worldXZ - getCameraPos().xz;
	return dot(flatXZ, flatXZ) / (2.0 * FAKE_PLANET_RADIUS);
}

// Absolute ray parameter t (origin + dir*t) at which the ray exits the single axis-aligned
// cell of width cellSize that curPos currently sits in, along one axis. 1e30 ("never", along
// this axis) if dir has ~no component on that axis -- the other axis's exit still bounds t.
float terrainAxisExitT(float originAxis, float dirAxis, float curPos, float cellSize) {
	if (abs(dirAxis) < 1e-9) {
		return 1e30;
	}
	float cellIdx = floor(curPos / cellSize);
	float boundary = (dirAxis > 0.0) ? (cellIdx + 1.0) * cellSize : cellIdx * cellSize;
	return (boundary - originAxis) / dirAxis;
}

// 2D (XZ) cell exit, both axes combined -- the standard DDA "which wall do we cross first" step.
float terrainCellExitT(vec3 origin, vec3 dir, vec2 curXZ, float cellSize) {
	return min(
		terrainAxisExitT(origin.x, dir.x, curXZ.x, cellSize),
		terrainAxisExitT(origin.z, dir.z, curXZ.y, cellSize)
	);
}

// Same idea for a whole layer's safety window (a square centered on the camera, not a single
// traversal cell) -- recomputed once per layer the ray is in, not once per cell.
float terrainLayerExitT(vec3 origin, vec3 dir, vec2 center, float halfExtent) {
	float tx = (abs(dir.x) < 1e-9)
		? 1e30
		: (((dir.x > 0.0 ? center.x + halfExtent : center.x - halfExtent) - origin.x) / dir.x);
	float tz = (abs(dir.z) < 1e-9)
		? 1e30
		: (((dir.z > 0.0 ? center.y + halfExtent : center.y - halfExtent) - origin.z) / dir.z);
	return min(tx, tz);
}

// g(t) = C + B*t + A*t^2 is the ray's render-space height (including the curved-world drop)
// at parameter t, exactly -- see terrainMarchStep for the A/B/C derivation. Convex since
// A = |dir.xz|^2 / (2*FAKE_PLANET_RADIUS) >= 0, so its minimum over [t0, t1] is at the vertex
// clamped into the interval (or, in the degenerate near-vertical/A~0 case, at whichever endpoint
// is lower -- g is then effectively linear in t).
float terrainRaySegmentMinG(float A, float B, float C, float t0, float t1) {
	float tStar = (A > 1e-12) ? clamp(-B / (2.0 * A), t0, t1) : (B >= 0.0 ? t0 : t1);
	return C + B * tStar + A * tStar * tStar;
}

// Shared march core for both consumers below (traceTerrainOcclusion's hard occlusion test and
// calculateTerrainSoftShadow's penumbra), so the cell/mip/layer stepping lives in exactly one
// place instead of two independently-hand-rolled copies.
//
// m is indexed against SPD's own dilated mips, offset by one (m=0 reads TerrainMinMaxTexture
// mip 1, m=-1 reads mip 0) -- cellSize = texelSize(L) * 2^(m+1) and
// sampleTerrainMinMaxMip(..., m+1) both fall out of the same formula at m=-1 (2^0 = 1 texel,
// mip 0) as at m>=0, no special-casing needed. mip 0 is TerrainGenNode's raw per-texel height,
// with no dilation baked in on write -- unlike every other mip, which SpdLoadSourceImage builds
// pre-dilated. sampleTerrainMinMaxMip dilates mip 0 on the read side instead (its own comment),
// so cellSize and the queried footprint still match at every step: a 1-texel-wide DDA step at
// m=-1 is bounded by exactly the two corners (pix, pix+1) that step crosses between, the same
// shape of match mip 1's own build already guarantees for m=0. An earlier version of this file
// used raw, undilated mip 0 as its finest level directly, which was a real mismatch (the DDA
// stepped it as 1 texel wide while the ad-hoc dilation attempt covered more than that) and
// showed up as inconsistent per-texel-corner results -- not the same thing as what m=-1 does
// here, which keeps the one-step/one-dilation-span invariant every other mip already relies on.
//
// Resolves "ambiguous" (cell bound straddles the ray) by descending internally in its own loop,
// so callers never see that state -- they only ever get HIT or ADVANCE (CLEAR, or ambiguous even
// at mip 0, treated identically: never register a grazing ridge as a hit, advance instead). On
// ADVANCE, t0/t1 bound the segment just evaluated and clearance is a sentinel (-1.0, "no
// reliable margin") unless the segment was genuinely, confidently clear (gMin above the cell's
// max by more than kEps), in which case it's gMin's real positive margin above that max --
// callers must check clearance >= 0.0 before trusting it for anything, rather than treating the
// old 0-via-clamp value as if it meant "zero margin but still clear" (it didn't: it covered
// ambiguous and layer-transition-bypassed segments too, which calculateTerrainSoftShadow used to
// silently treat as full occlusion before this was a sentinel -- see its own comment).
#define TERRAIN_MARCH_HIT 0
#define TERRAIN_MARCH_ADVANCE 1

int terrainMarchStep(
	TerrainOcclusionContext ctx,
	vec3  origin,
	vec3  d,
	float A,
	float B,
	float C,
	vec2  camXZ,
	float maxDistance,
	inout uint  L,
	inout int   m,
	inout float t,
	out float t0,
	out float t1,
	out float clearance
) {
	const float kEps = 0.1;    // bias toward "ambiguous" (resolved by descending) over a wrong call
	const float kNudge = 1e-3; // push just past a cell/layer boundary so the next floor() is unambiguous

	t0 = t;
	clearance = -1.0; // sentinel: "no reliable margin" until a genuinely clear branch sets it

	// Bounded by the mip range itself (m descends at most 11 times, mip 0..10) -- not a
	// heuristic cap, just loud insurance against ever spinning here forever.
	for (int descend = 0; descend < 12; ++descend) {
		float cellSize = texelSize(L) * exp2(float(m + 1));
		vec3  p = origin + d * t;

		float cellExitT = terrainCellExitT(origin, d, p.xz, cellSize);
		float layerHalfExtent = terrainLevelHalfExtent(L, ctx.textureDim);
		float layerExitT = terrainLayerExitT(origin, d, terrainLevelSnappedCam(L), layerHalfExtent);
		bool  exitingLayer = layerExitT <= cellExitT;
		float tEnd = min(min(cellExitT, layerExitT), maxDistance);
		if (tEnd <= t) {
			tEnd = t + cellSize * 1e-4; // degenerate (e.g. dir parallel to a cell edge through its corner)
		}
		t1 = tEnd;

		// Exiting the layer's own safety window takes priority over whatever gMin/cellMinMax
		// said, at ANY mip -- not just the ones where this cell's own exit happens to be the
		// binding constraint. Descending to resolve a HIT/ambiguous call here used to shrink
		// cellExitT (a finer cell's own exit is always nearer than a coarser one's), which could
		// make exitingLayer read false again at the finer mip even though the coarser mip
		// correctly saw the layer edge as the real limit -- so a HIT/ambiguous result right at a
		// layer boundary would get "resolved" against a tiny, boundary-truncated cell instead of
		// ever reaching the next level's own slice, and a march that got stuck doing that one
		// finest-mip-sized step at a time could burn its whole iteration budget before actually
		// crossing the edge (TERRAIN_OCCLUSION_MAX_ITERATIONS is nowhere near big enough to crawl
		// a whole layer's width one mip-0 cell at a time). tEnd is already clamped to layerExitT
		// exactly whenever exitingLayer is true, at any mip, so jumping straight to L+1 here is
		// exact, not approximate.
		//
		// m = max(m - 1, -1) on the new level, not a fixed coarsest mip: texelSize doubles between
		// adjacent levels, so decrementing m by exactly 1 keeps cellSize = texelSize(L)*2^(m+1)
		// identical in world units across the boundary, whatever m happened to be. A fixed m=9
		// looks appealing ("jump to coarsest, don't bother special-casing") but is actually always
		// too coarse to use: layerHalfExtent(L) = 0.5*dim*texelSize(L)*0.9 (~460.8*texelSize(L) for
		// dim=1024) while a mip-9 cell is texelSize(L)*2^10 = 1024*texelSize(L) -- over twice the
		// *entire* level's own window, at every level, since both scale with texelSize(L) the same
		// way. Starting a level at m=9 means the very next sample's cellExitT is almost guaranteed
		// to exceed layerExitT again immediately, cascading through several levels in a few
		// iterations without ever actually sampling their real data -- exactly the kind of thing a
		// long, shallow ray (low sun angle, grazing a ridge) would hit hardest, since those are the
		// rays that need the most level transitions.
		if (exitingLayer) {
			// clearance stays at its sentinel here: this bypasses the clear/hit/ambiguous
			// classification entirely (that's the whole point -- see the comment above), so
			// there's no genuine margin to report either way.
			t = tEnd + kNudge;
			if (L + 1u >= ctx.numLevels) {
				t = maxDistance;
				return TERRAIN_MARCH_ADVANCE;
			}
			L += 1u;
			m = max(m - 1, -1);
			return TERRAIN_MARCH_ADVANCE;
		}

		vec2  cellMinMax = sampleTerrainMinMaxMip(ctx.minMaxIndex, p.xz, L, uint(m + 1), ctx.textureDim);
		float gMin = terrainRaySegmentMinG(A, B, C, t, tEnd);

		if (gMin > cellMinMax.y + kEps) {
			// Clear: nothing in [t, tEnd] can occlude. Advance, then zoom out one mip.
			clearance = gMin - cellMinMax.y;
			t = tEnd + kNudge;
			m = min(m + 1, 9);
			return TERRAIN_MARCH_ADVANCE;
		}

		if (gMin < cellMinMax.x - kEps) {
			// A hit -- but confirm it at progressively finer mips rather than trusting
			// whichever coarse mip first flagged it, since a coarse cell's min can sit well
			// below the exact point the ray actually dips under. Can now descend to m=-1 (mip
			// 0, read-dilated -- sampleTerrainMinMaxMip's own comment) before giving up.
			if (m > -1) {
				m -= 1;
				continue;
			}
			return TERRAIN_MARCH_HIT;
		}

		// Ambiguous: this cell's bound straddles the ray's segment. Descend to resolve it.
		if (m > -1) {
			m -= 1;
			continue;
		}

		// Still ambiguous even at mip 0, the finest the chain offers -- the conservative
		// default is "not occluded here" (grazing a ridge must never register as a hit), so
		// advance past this cell rather than treat it as a hit. clearance stays at its sentinel:
		// this genuinely isn't a known-clear margin, and calculateTerrainSoftShadow must not
		// treat it as one (its own comment). Ascends afterward (m = min(m+1, 9), same as the
		// CLEAR path) rather than staying at the finest mip: an earlier version stayed at the
		// same resolution on the theory that nearby terrain is likely rough too, but a stretch
		// that's genuinely ambiguous across many consecutive mip-0 cells (plausible near rough
		// terrain, or near a layer edge where coarse-mip dilation makes a wide span look
		// ambiguous) would then crawl one mip-0-cell-width at a time with no way back to a
		// larger stride -- TERRAIN_OCCLUSION_MAX_ITERATIONS (64, shared across the whole trace,
		// every level) is nowhere near enough iterations to cross such a stretch that way, let
		// alone still reach a layer transition after it. Ascending costs nothing when the next,
		// larger cell turns out ambiguous too -- it just re-descends -- but lets a clear cell
		// immediately after a rough patch make real progress instead of continuing to crawl.
		t = tEnd + kNudge;
		m = min(m + 1, 9);
		return TERRAIN_MARCH_ADVANCE;
	}

	// Unreachable in practice (mip only spans -1..9) -- advance rather than loop forever.
	t = t1 + kNudge;
	return TERRAIN_MARCH_ADVANCE;
}

// Core occlusion routine: a hierarchical min-max march from origin along dir, up to
// maxDistance. On a hit, writes the hit distance into hitDistance and returns true. On a miss,
// leaves hitDistance untouched (so a caller's preset value survives) and returns false --
// including when the iteration budget runs out, which is always the safe (non-occluding)
// default for a culling test.
bool traceTerrainOcclusion(
	TerrainOcclusionContext ctx,
	vec3  origin,
	vec3  dir,
	float maxDistance,
	inout float hitDistance
) {
	if (ctx.minMaxIndex == 0u || ctx.numLevels == 0u || maxDistance <= 0.0) {
		return false;
	}

	vec3 d = normalize(dir);
	vec2 camXZ = getCameraPos().xz;

	// g(t) = ray.y(t) + |ray.xz(t) - camXZ|^2 / (2R), expanded into C + B*t + A*t^2 once up
	// front -- cheap to evaluate/minimize over any [t0, t1] from here on (terrainRaySegmentMinG).
	vec2  o2 = origin.xz - camXZ;
	float A = dot(d.xz, d.xz) / (2.0 * FAKE_PLANET_RADIUS);
	float B = d.y + dot(o2, d.xz) / FAKE_PLANET_RADIUS;
	float C = origin.y + dot(o2, o2) / (2.0 * FAKE_PLANET_RADIUS);

	uint  L = min(terrainClipmapLevelFor(origin.xz, ctx.textureDim, ctx.numLevels), ctx.numLevels - 1u);
	int   m = 0;
	float t = 0.0;

	for (int iter = 0; iter < TERRAIN_OCCLUSION_MAX_ITERATIONS; ++iter) {
		if (t >= maxDistance) {
			return false;
		}

		float t0, t1, clearance;
		int   result = terrainMarchStep(ctx, origin, d, A, B, C, camXZ, maxDistance, L, m, t, t0, t1, clearance);
		if (result == TERRAIN_MARCH_HIT) {
			hitDistance = t1;
			return true;
		}
	}

	return false;
}

// Requested shape: vector + origin + distance. distance is in/out -- read as the max range to
// check within, overwritten with the hit distance only if occluded. origin/dir are render
// space, same as every other curved-world consumer's sample points.
bool isDirectionOccludedByTerrain(TerrainOcclusionContext ctx, vec3 origin, vec3 dir, inout float distance) {
	return traceTerrainOcclusion(ctx, origin, dir, distance, distance);
}

// Calculates smooth soft terrain shadow penumbra factor in [0.0, 1.0].
// 0.0 = fully shadowed (umbra), 1.0 = fully lit.
float calculateTerrainSoftShadow(
	TerrainOcclusionContext ctx,
	vec3  origin,
	vec3  dir,
	float maxDistance,
	float kPenumbra
) {
	if (ctx.minMaxIndex == 0u || ctx.numLevels == 0u || maxDistance <= 0.0) {
		return 1.0;
	}

	vec3 d = normalize(dir);
	vec2 camXZ = getCameraPos().xz;

	vec2  o2 = origin.xz - camXZ;
	float A = dot(d.xz, d.xz) / (2.0 * FAKE_PLANET_RADIUS);
	float B = d.y + dot(o2, d.xz) / FAKE_PLANET_RADIUS;
	float C = origin.y + dot(o2, o2) / (2.0 * FAKE_PLANET_RADIUS);

	uint  L = min(terrainClipmapLevelFor(origin.xz, ctx.textureDim, ctx.numLevels), ctx.numLevels - 1u);
	int   m = 0;
	float t = 0.0;

	float softShadow = 1.0;

	for (int iter = 0; iter < TERRAIN_OCCLUSION_MAX_ITERATIONS; ++iter) {
		if (t >= maxDistance) {
			break;
		}

		float t0, t1, clearance;
		int   result = terrainMarchStep(ctx, origin, d, A, B, C, camXZ, maxDistance, L, m, t, t0, t1, clearance);
		if (result == TERRAIN_MARCH_HIT) {
			return 0.0;
		}

		// clearance < 0.0 is terrainMarchStep's sentinel for "no reliable margin" (an ambiguous
		// resolution, or a layer transition that bypassed classification entirely) -- previously
		// this was clamped to exactly 0.0 at the source, which made every one of those segments
		// read as "zero margin, so fully shadowed" (stepPenumbra = 0 -> softShadow = 0 ->
		// immediate return) despite the march's own stated policy being "not occluded here,"
		// not "fully occluded here." That silently turned every ambiguous cell and every level
		// transition into forced full shadow, which is backwards: uncertain should mean "this
		// segment contributes no information," not "this segment is definitely dark." Skipping
		// the update entirely when clearance is the sentinel lets only genuinely, confidently
		// clear segments narrow the penumbra.
		if (t1 > 0.2 && clearance >= 0.0) {
			// Evaluate continuous position at the center of the step
			float evalT = (t0 + t1) * 0.5;
			vec3 p = origin + d * evalT;

			// Sample the finest min-max bounds (mip 0) directly under the ray
			// to avoid blocky bounding box artifacts
			vec2 exactMinMax = sampleTerrainMinMaxMip(ctx.minMaxIndex, p.xz, L, 0u, ctx.textureDim);

			float rayHeight = C + B * evalT + A * evalT * evalT;
			float trueClearance = rayHeight - exactMinMax.y;

			if (trueClearance >= 0.0) {
				float stepPenumbra = clamp(kPenumbra * trueClearance / evalT, 0.0, 1.0);
				softShadow = min(softShadow, stepPenumbra);
				if (softShadow <= 0.0) {
					return 0.0;
				}
			}
		}
	}

	return softShadow;
}

float calculateTerrainSoftShadow(
	TerrainOcclusionContext ctx,
	vec3  origin,
	vec3  dir,
	float maxDistance
) {
	return calculateTerrainSoftShadow(ctx, origin, dir, maxDistance, 16.0);
}

// Samples precalculated 3-layer 2D terrain shadow map (generated by terrain_shadow.comp).
// Returns soft shadow factor in [0.0, 1.0] (0.0 = fully shadowed, 1.0 = fully lit).
float evaluateTerrainShadowFromMap(
	uint shadowMapIndex,
	vec3 worldPos,
	vec3 lightDir,
	uint gridDim
) {
	if (shadowMapIndex == 0u || shadowMapIndex == 0xFFFFFFFFu) return 1.0;

	uint mapDim = (gridDim > 0u) ? gridDim : 1024u;

	// Pick cascade based on camera-centered distance
	vec2 offsetFromCam = worldPos.xz - getCameraPos().xz;
	float distXZ = max(abs(offsetFromCam.x), abs(offsetFromCam.y));

	uint cascadeLODs[3] = uint[3](1u, 3u, 6u);
	uint cascade = 2u;

	float extent0 = float(mapDim) * texelSize(cascadeLODs[0]);
	float extent1 = float(mapDim) * texelSize(cascadeLODs[1]);

	if (distXZ <= extent0 * 0.5) {
		cascade = 0u;
	} else if (distXZ <= extent1 * 0.5) {
		cascade = 1u;
	} else {
		cascade = 2u;
	}

	float cascadeExtent = float(mapDim) * texelSize(cascadeLODs[cascade]);
	vec2 shadowUV = (offsetFromCam / cascadeExtent) + 0.5;

	if (any(lessThan(shadowUV, vec2(0.0))) || any(greaterThanEqual(shadowUV, vec2(1.0)))) {
		return 1.0;
	}

	vec4 shadowData = SAMPLE_ARRAY_CLAMP(shadowMapIndex, vec3(shadowUV, float(cascade)));

	float terrainHeight = shadowData.r;
	float occlusionDepth = shadowData.g;
	float groundShadow = shadowData.a;

	if (groundShadow >= 0.99) return 1.0;

	float dropOff = terrainDropOff(worldPos.xz);
	float renderTerrainH = terrainHeight - dropOff;

	float heightAboveGround = worldPos.y - renderTerrainH;

	// Ground surface and points below occlusion depth remain shadowed
	if (occlusionDepth <= 0.001 || heightAboveGround <= 0.0) {
		return groundShadow;
	}

	if (heightAboveGround >= occlusionDepth) {
		return 1.0;
	}

	float clearFraction = clamp(heightAboveGround / occlusionDepth, 0.0, 1.0);
	return mix(groundShadow, 1.0, clearFraction);
}

// Shared by isAABBOccludedByTerrain's three rays: traces from `from` toward `target` (both
// flat-world positions already curvature-dropped by the caller), capped just short of the
// target so terrain *at* the target can't flag it as self-occluded.
bool terrainOcclusionRayHitsTarget(TerrainOcclusionContext ctx, vec3 from, vec3 target) {
	vec3  toTarget = target - from;
	float dist = length(toTarget);
	if (dist <= 0.5) {
		return false;
	}
	float hitDist = dist - 0.5;
	return traceTerrainOcclusion(ctx, from, toTarget, hitDist, hitDist);
}

// Requested shape: world-space AABB. Cheap horizon full-reject first, then a 3-ray silhouette
// set from the camera: the box's two azimuth-extreme top corners (as seen from the camera) plus
// the top face's highest-elevation point once curvature is applied. All three must hit for the
// box to count as occluded -- closing the gap a 2-ray (nearest/center) test leaves at a box's
// edges, where it can poke out past a ridge between the two sampled points without either ray
// detecting it.
bool isAABBOccludedByTerrain(TerrainOcclusionContext ctx, vec3 aabbMin, vec3 aabbMax, float horizonSlack) {
	vec3 camPos = getCameraPos();

	float margin = texelSize(0u);
	if (camPos.x >= aabbMin.x - margin && camPos.x <= aabbMax.x + margin &&
	    camPos.z >= aabbMin.z - margin && camPos.z <= aabbMax.z + margin) {
		return false; // camera is standing in/on this footprint
	}

	vec2  nearestXZ = clamp(camPos.xz, aabbMin.xz, aabbMax.xz);
	float horizDist = length(nearestXZ - camPos.xz);
	float camAlt = camPos.y - ctx.refHeight;
	float boxAlt = aabbMax.y - ctx.refHeight;
	if (isBeyondHorizon(horizDist, boxAlt, camAlt, horizonSlack)) {
		return true;
	}

	// Azimuth-extreme top corners, found by comparing atan2 angles of all 4 relative to the
	// camera -- exact for the (overwhelmingly common) case where the box doesn't straddle the
	// camera's +/-180 degree branch cut; a box that rare/degenerate case picks a merely
	// suboptimal pair of corners, not an incorrect result (the box still needs all 3 rays to
	// hit before it's culled).
	vec2 c00 = vec2(aabbMin.x, aabbMin.z) - camPos.xz;
	vec2 c10 = vec2(aabbMax.x, aabbMin.z) - camPos.xz;
	vec2 c01 = vec2(aabbMin.x, aabbMax.z) - camPos.xz;
	vec2 c11 = vec2(aabbMax.x, aabbMax.z) - camPos.xz;
	float a00 = atan(c00.y, c00.x);
	float a10 = atan(c10.y, c10.x);
	float a01 = atan(c01.y, c01.x);
	float a11 = atan(c11.y, c11.x);

	vec2  silMin = c00;
	float aMin = a00;
	if (a10 < aMin) { aMin = a10; silMin = c10; }
	if (a01 < aMin) { aMin = a01; silMin = c01; }
	if (a11 < aMin) { aMin = a11; silMin = c11; }

	vec2  silMax = c00;
	float aMax = a00;
	if (a10 > aMax) { aMax = a10; silMax = c10; }
	if (a01 > aMax) { aMax = a01; silMax = c01; }
	if (a11 > aMax) { aMax = a11; silMax = c11; }

	// Highest-elevation top-face point: the horizontal distance r that maximizes
	// (topY - camY)/r - r/(2R) is r = sqrt(2R*(camY - topY)) when the box top sits below the
	// camera (closer is otherwise always "higher", so r -> 0, i.e. the nearest point), clamped
	// to where the camera-to-center ray actually crosses the box's footprint.
	vec2  centerXZ = 0.5 * (aabbMin.xz + aabbMax.xz);
	vec2  toCenterXZ = centerXZ - camPos.xz;
	float distToCenter = length(toCenterXZ);
	vec2  dirToCenterXZ = (distToCenter > 1e-5) ? toCenterXZ / distToCenter : vec2(1.0, 0.0);

	vec2 invDir = 1.0 / dirToCenterXZ;
	vec2 tSlab0 = (aabbMin.xz - camPos.xz) * invDir;
	vec2 tSlab1 = (aabbMax.xz - camPos.xz) * invDir;
	vec2 tSlabMin = min(tSlab0, tSlab1);
	vec2 tSlabMax = max(tSlab0, tSlab1);
	float rNear = max(0.0, max(tSlabMin.x, tSlabMin.y));
	float rFar = max(rNear, min(tSlabMax.x, tSlabMax.y));

	float camAltAboveTop = camPos.y - aabbMax.y;
	float rPeak = (camAltAboveTop > 0.0) ? sqrt(2.0 * FAKE_PLANET_RADIUS * camAltAboveTop) : 0.0;
	float rHigh = clamp(rPeak, rNear, rFar);
	vec2  highXZ = camPos.xz + dirToCenterXZ * rHigh;

	vec3 highPoint = vec3(highXZ.x, aabbMax.y, highXZ.y);
	vec3 corner1 = vec3(camPos.x + silMin.x, aabbMax.y, camPos.z + silMin.y);
	vec3 corner2 = vec3(camPos.x + silMax.x, aabbMax.y, camPos.z + silMax.y);

	highPoint.y -= terrainDropOff(highPoint.xz);
	corner1.y -= terrainDropOff(corner1.xz);
	corner2.y -= terrainDropOff(corner2.xz);

	// Highest-elevation point first -- the most likely of the three to miss, so a visible box
	// fails fast instead of paying for two more traces first.
	if (!terrainOcclusionRayHitsTarget(ctx, camPos, highPoint)) {
		return false;
	}
	if (!terrainOcclusionRayHitsTarget(ctx, camPos, corner1)) {
		return false;
	}
	return terrainOcclusionRayHitsTarget(ctx, camPos, corner2);
}

// -----------------------------------------------------------------------------
// EROSION FILTER
// -----------------------------------------------------------------------------


// -----------------------------------------------------------------------------
// COLOR MAPPING
// -----------------------------------------------------------------------------

/**
 * Apply realistic erosion color mapping.
 *
 * @param albedo Base terrain color.
 * @param ridgeMap Ridge map output from ErosionFilter (-1 to 1).
 * @param heightDelta Height change from erosion.
 * @param sedimentColor Color of accumulated sediment in creases.
 * @param ridgeColor Color of exposed rock on ridges.
 */
vec3 applyErosionColorMapping(vec3 albedo, float ridgeMap, float heightDelta, vec3 sedimentColor, vec3 ridgeColor) {
	// Darken/Color creases (sediment/water accumulation)
	float creaseMask = 1.0 - smoothstep(-0.8, 0.2, ridgeMap);
	albedo = mix(albedo, sedimentColor, creaseMask * 0.5);

	// Highlight ridges (exposed rock/weathering)
	float ridgeMask = smoothstep(0.2, 0.8, ridgeMap);
	albedo = mix(albedo, ridgeColor, ridgeMask * 0.3);

	// Subtle darkening in deeper eroded areas
	albedo *= (1.0 - clamp01(-heightDelta * 2.0) * 0.2);

	return albedo;
}

/**
 * Default color mapping with sensible defaults.
 */
vec3 applyErosionColorMappingDefault(vec3 albedo, float ridgeMap, float heightDelta) {
	vec3 sediment = vec3(0.1, 0.08, 0.05); // Dark dirt/moist soil
	vec3 rock = vec3(0.8, 0.75, 0.7);      // Lighter exposed rock
	return applyErosionColorMapping(albedo, ridgeMap, heightDelta, sediment, rock);
}

/**
 * Returns regional rock color mapped from geological biome parameter (0.0 to 1.0).
 */
vec3 getGeologicalRockColor(float geoBiome) {
	vec3 chalk = vec3(0.55, 0.52, 0.47);        // Pale limestone / chalk / light clay
	vec3 redSandstone = vec3(0.58, 0.28, 0.20); // Warm iron-rich red sandstone
	vec3 granite = vec3(0.35, 0.36, 0.38);      // Cool neutral grey granite / slate
	vec3 basalt = vec3(0.20, 0.19, 0.22);       // Dark volcanic basalt / igneous rock

	if (geoBiome < 0.33) {
		return mix(chalk, redSandstone, geoBiome / 0.33);
	} else if (geoBiome < 0.66) {
		return mix(redSandstone, granite, (geoBiome - 0.33) / 0.33);
	} else {
		return mix(granite, basalt, clamp((geoBiome - 0.66) / 0.34, 0.0, 1.0));
	}
}

// Fetch a texel from the 2D foliage/grass biome lookup table
vec4 fetchFoliageBiomeTexel(uint foliageBiomeTableIndex, uint biomeIdx, uint texelX) {
	return texelFetch(
		sampler2D(uTextures2D[nonuniformEXT(foliageBiomeTableIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
		ivec2(int(texelX), int(biomeIdx)),
		0
	);
}

struct TerrainBaseSurface {
	vec3  albedo;
	float metallic;
	float roughness;
	float glint;
	vec4  matWeights;   // x=grass, y=rock, z=sand, w=snow
	vec4  shoreWeights; // x=shoreSand, y=shoreMud, z=shoreRock, w=shoreBand
	vec4  weather;      // x=cloudCoverage, y=temp, z=moisture, w=severity
	uint  biomeIdx;
	uint  treeType;
};

// Unified macro terrain, geological, erosion, shoreline, and Whittaker weather styling
TerrainBaseSurface evaluateTerrainBaseSurface(
	vec3         absWorldPos,
	float        height,
	vec3         normal,
	float        geoBiome,
	float        localWaterLevel,
	float        seaLevel,
	float        ridgeMap,
	ClimateState climate
) {
	TerrainBaseSurface s;
	s.metallic  = 0.0;
	s.roughness = 0.75;
	s.glint     = 0.0;
	s.weather   = vec4(0.0, 0.5, 0.5, 0.0);
	s.biomeIdx  = 2u; // Temperate grassland fallback when climate textures are unbound
	s.treeType  = 1u;

	float moisture  = 0.5;
	float livingVeg = 0.75;

	WhittakerBiome wb;
	if (climate.hasClimate) {
		float tempNorm   = clamp((climate.tempC + 20.0) / 55.0, 0.0, 1.0);
		float severity   = clamp(max(climate.stormFront, climate.lightningPropensity), 0.0, 1.0);
		float precipType = (tempNorm < 0.25) ? 1.0 : ((tempNorm < 0.35) ? 0.5 : 0.0);

		moisture  = climate.airMoisture;
		livingVeg = climate.livingVeg;
		s.weather = vec4(climate.cloudCoverage, tempNorm, moisture, severity);

		wb = evaluateWhittakerBiome(tempNorm, moisture, severity, precipType);
		s.biomeIdx = uint(clamp(climate.biomeIndex, 0.0, WHITTAKER_MAX_BIOME_INDEX));
		s.treeType = getWhittakerTreeType(s.biomeIdx, tempNorm, moisture);
	} else {
		wb.biomeIndex = float(s.biomeIdx);
		wb.roughness  = 0.75;
		wb.snowCover  = 0.0;
		getWhittakerBiomePalette(s.biomeIdx, wb.palA, wb.palB, wb.palC, wb.palD);
		wb.color = evalCosinePalette(wb.palA, wb.palB, wb.palC, wb.palD, 0.60);
	}

	// Unlit biome-driven base albedo, shifted toward exposed soil when livingVeg is low
	float palT = clamp(0.55 + 0.15 * (moisture - 0.5) + 0.10 * (normal.y - 0.7), 0.0, 1.0);
	vec3 lushColor = evalCosinePalette(wb.palA, wb.palB, wb.palC, wb.palD, palT);
	vec3 drySoil   = mix(vec3(0.24, 0.20, 0.14), lushColor * 0.65, 0.35);
	vec3 baseColor = mix(drySoil, lushColor, smoothstep(0.10, 0.80, livingVeg));
	s.roughness = mix(0.86, wb.roughness, smoothstep(0.10, 0.80, livingVeg));

	// Geological rock & erosion ridge/crease tinting
	vec3 regionalRockColor = getGeologicalRockColor(geoBiome);
	baseColor = applyErosionColorMapping(
		baseColor,
		ridgeMap,
		0.0,
		mix(vec3(0.12, 0.10, 0.07), baseColor * 0.55, 0.4),
		regionalRockColor
	);

	float slopeFactor   = smoothstep(0.82, 0.44, normal.y);
	float ridgeExposure = smoothstep(0.25, 0.85, ridgeMap);
	float rockWeight    = clamp(max(slopeFactor, ridgeExposure * 0.75), 0.0, 1.0);
	if (rockWeight > 0.0) {
		baseColor   = mix(baseColor, regionalRockColor, rockWeight);
		s.roughness = mix(s.roughness, 0.85, rockWeight);
		s.metallic  = mix(s.metallic, 0.02, rockWeight);
	}

	// Macro shoreline classification (ocean beaches/headlands vs. inland river/lake banks)
	bool  isOceanWater   = (localWaterLevel <= seaLevel + 0.35);
	float heightAboveH2O = height - localWaterLevel;
	float slopeFlat      = smoothstep(0.45, 0.88, normal.y);
	float maxShoreHeight = mix(0.45, 3.1, slopeFlat);
	float shoreBand      = smoothstep(-1.6, -0.15, heightAboveH2O)
	                     * (1.0 - smoothstep(0.15, max(0.35, maxShoreHeight), heightAboveH2O));

	float shoreSand = 0.0;
	float shoreMud  = 0.0;
	float shoreRock = 0.0;

	if (shoreBand > 0.001) {
		if (isOceanWater) {
			float rockyCoast = clamp((1.0 - smoothstep(0.58, 0.82, normal.y)) * 0.85 + rockWeight * 0.65, 0.0, 1.0);
			shoreRock = shoreBand * rockyCoast;
			shoreSand = shoreBand * (1.0 - rockyCoast);
		} else {
			float steepBank     = 1.0 - smoothstep(0.60, 0.82, normal.y);
			float vegetatedBank = smoothstep(0.55, 0.85, moisture) * smoothstep(0.30, 0.75, livingVeg) * (1.0 - steepBank) * 0.5;
			float exposedBank   = shoreBand * (1.0 - vegetatedBank * 0.85);

			float rockShare = clamp(steepBank * 0.90 + rockWeight * 0.65, 0.0, 1.0);
			float remShare  = 1.0 - rockShare;
			float mudBias   = smoothstep(0.22, 0.62, moisture) * 0.65;

			shoreRock = exposedBank * rockShare;
			shoreMud  = exposedBank * remShare * mudBias;
			shoreSand = exposedBank * remShare * (1.0 - mudBias);
		}

		if (shoreSand > 0.001) {
			vec3 warmBeachSand = mix(vec3(0.56, 0.49, 0.37), regionalRockColor * 1.15, 0.25);
			baseColor   = mix(baseColor, warmBeachSand, shoreSand * 0.85);
			s.roughness = mix(s.roughness, 0.82, shoreSand * 0.70);
		}
		if (shoreMud > 0.001) {
			vec3 bankMudCol = mix(vec3(0.17, 0.14, 0.11), baseColor * 0.45, 0.35);
			baseColor   = mix(baseColor, bankMudCol, shoreMud * 0.88);
			s.roughness = mix(s.roughness, 0.68, shoreMud * 0.70);
		}
		if (shoreRock > 0.001) {
			vec3 shoreStoneCol = mix(vec3(0.22, 0.22, 0.23), regionalRockColor * 0.85, 0.45);
			baseColor   = mix(baseColor, shoreStoneCol, shoreRock * 0.80);
			s.roughness = mix(s.roughness, 0.76, shoreRock * 0.60);
		}
	}

	float sandWeight = shoreSand;
	if (height < localWaterLevel) {
		float depth         = localWaterLevel - height;
		vec3  wetSand       = vec3(0.65, 0.60, 0.45);
		vec3  shallowReef   = vec3(0.35, 0.60, 0.50);
		vec3  deepOceanBed  = vec3(0.12, 0.16, 0.20);
		vec3  seafloorColor = mix(wetSand, shallowReef, smoothstep(0.5, 5.0, depth));
		seafloorColor       = mix(seafloorColor, deepOceanBed, smoothstep(12.0, 45.0, depth));

		float waterBedWeight = smoothstep(0.0, 3.0, depth);
		sandWeight  = max(sandWeight, waterBedWeight);
		baseColor   = mix(baseColor, seafloorColor, waterBedWeight);
		s.roughness = mix(s.roughness, 0.50, smoothstep(0.0, 5.0, depth));
	}

	// Physical snowpack from climate_ca.comp (gated above water & shed on steep cliffs/ridges)
	float rawSnow    = climate.hasClimate ? climate.snowCover : wb.snowCover;
	float snowWeight = 0.0;
	if (rawSnow > 0.01 && height >= localWaterLevel - 0.05) {
		float ridgeBlowOff = 1.0 - smoothstep(0.50, 0.95, ridgeMap) * 0.45;
		snowWeight  = clamp(rawSnow * smoothstep(0.2, 0.6, normal.y) * ridgeBlowOff, 0.0, 1.0);
		baseColor   = mix(baseColor, vec3(0.92, 0.95, 0.98), snowWeight);
		s.roughness = mix(s.roughness, 0.30, snowWeight);
	}

	float bareShore    = clamp(shoreSand + shoreMud + shoreRock, 0.0, 1.0);
	float vegCover     = smoothstep(0.10, 0.65, livingVeg);
	float burnSuppress = smoothstep(0.15, 0.65, max(climate.burnScar, climate.fireIntensity));
	float grassWeight  = clamp(1.0 - max(rockWeight, max(sandWeight, snowWeight)), 0.0, 1.0)
	                   * (1.0 - bareShore * 0.92)
	                   * vegCover
	                   * (1.0 - burnSuppress);
	rockWeight         = max(rockWeight, shoreRock);

	s.albedo       = baseColor;
	s.matWeights   = vec4(grassWeight, rockWeight, sandWeight, snowWeight);
	s.shoreWeights = vec4(shoreSand, shoreMud, shoreRock, shoreBand);
	return s;
}

vec4 fetchBiomeTexel(uint foliageBiomeTableIndex, uint biomeIdx, uint texelX) {
	return texelFetch(
		sampler2D(uTextures2D[nonuniformEXT(foliageBiomeTableIndex)], uSamplers[BRASSICA_SAMPLER_NEAREST_CLAMP]),
		ivec2(int(texelX), int(biomeIdx)),
		0
	);
}

// ============================================================================
// Hardware Ray-Query Terrain Helpers (unified SceneTLAS: 0x01 decor, 0x02 terrain)
// Guarded by BRASSICA_USE_TERRAIN_RT so shaders without VK_KHR_ray_query (MinimalDevice)
// do not bake RayQueryKHR into their SPIR-V module.
// Callers must #include "bindless_tlas.glsl" before including this file.
// ============================================================================
#ifdef BRASSICA_USE_TERRAIN_RT

const uint kTerrainRTMaskDecor   = 0x01u;
const uint kTerrainRTMaskTerrain = 0x02u;
const uint kTerrainRTMaskAll     = 0x03u;
const uint kTerrainRTCustomBit   = 1u << 23;

struct TerrainRayHit {
	bool  hit;
	bool  isTerrain;
	uint  slotIndex;   // physical chunk slot if isTerrain, decor index otherwise
	uint  primitiveId; // triangle index inside the chunk's shared 16x16-quad grid
	float t;
	vec2  barycentrics;
};

TerrainRayHit traceTerrainRayQuery(uint tlasIndex, vec3 origin, vec3 dir, float tMin, float tMax, uint mask) {
	TerrainRayHit res;
	res.hit = false;
	res.isTerrain = false;
	res.slotIndex = 0u;
	res.primitiveId = 0u;
	res.t = tMax;
	res.barycentrics = vec2(0.0);

	rayQueryEXT rq;
	rayQueryInitializeEXT(
		rq,
		uTLAS[nonuniformEXT(tlasIndex)],
		gl_RayFlagsOpaqueEXT,
		mask,
		origin,
		tMin,
		dir,
		tMax
	);
	while (rayQueryProceedEXT(rq)) {
	}

	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
		uint customIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
		res.hit = true;
		res.isTerrain = (customIdx & kTerrainRTCustomBit) != 0u;
		res.slotIndex = customIdx & 0x7FFFFFu;
		res.primitiveId = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
		res.t = rayQueryGetIntersectionTEXT(rq, true);
		res.barycentrics = rayQueryGetIntersectionBarycentricsEXT(rq, true);
	}
	return res;
}

bool traceTerrainOcclusionRT(uint tlasIndex, vec3 origin, vec3 dir, float maxDistance, uint mask, out float hitDist) {
	rayQueryEXT rq;
	rayQueryInitializeEXT(
		rq,
		uTLAS[nonuniformEXT(tlasIndex)],
		gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
		mask,
		origin,
		0.05,
		dir,
		maxDistance
	);
	while (rayQueryProceedEXT(rq)) {
	}
	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
		hitDist = rayQueryGetIntersectionTEXT(rq, true);
		return true;
	}
	hitDist = maxDistance;
	return false;
}

bool isDirectionOccludedByTerrainRT(uint tlasIndex, vec3 origin, vec3 dir, inout float distance) {
	float hitT = distance;
	bool occluded = traceTerrainOcclusionRT(tlasIndex, origin, dir, distance, kTerrainRTMaskTerrain, hitT);
	distance = hitT;
	return occluded;
}

bool isAABBOccludedByTerrainRT(uint tlasIndex, vec3 camPos, vec3 aabbMin, vec3 aabbMax) {
	vec3 topCenter = vec3(0.5 * (aabbMin.x + aabbMax.x), aabbMax.y, 0.5 * (aabbMin.z + aabbMax.z));
	vec3 toTop = topCenter - camPos;
	float dist = length(toTop);
	if (dist <= 0.1) {
		return false;
	}
	float hitT = dist;
	return traceTerrainOcclusionRT(tlasIndex, camPos, toTop / dist, dist - 0.1, kTerrainRTMaskTerrain, hitT);
}

#endif // BRASSICA_USE_TERRAIN_RT


#endif // BRASSICA_TERRAIN_GLSL
