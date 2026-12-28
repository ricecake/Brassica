#ifndef BRASSICA_TERRAIN_CHUNK_PAYLOAD_GLSL
#define BRASSICA_TERRAIN_CHUNK_PAYLOAD_GLSL

#ifdef BRASSICA_TERRAIN_CHUNK_TASK_OR_MESH
// Up to 32 chunks evaluated per task workgroup; each visible chunk emits 4 quadrant mesh workgroups.
// packedSlotAndSubTile: bits [0..29] = physicalSlot, bits [30..31] = quadrant (0..3 -> qx=q&1, qz=q>>1)
struct TerrainChunkTaskPayload {
	uint packedSlotAndSubTile[128];
	uint lodAndFlags[128]; // bits [0..7] = lod, bits [8..15] = outerEdgeSkirtMask
};

taskPayloadSharedEXT TerrainChunkTaskPayload chunkPayload;
#endif

// Shared GPU struct definitions mirroring include/passes/terrain/resources.hpp
const uint kTerrainChunkResidentBit   = 1u << 0;
const uint kTerrainChunkBlasValidBit  = 1u << 1;
const uint kTerrainChunkActiveRingBit = 1u << 2;

struct TerrainChunkAttribute {
	vec4 normalAndBiome;  // xyz = normal, w = biome [0..1]
	vec4 materialAndVar;  // x = waterLevel (planar), y = ridgeMap, z = substrate, w = variance
};

struct TerrainChunkMeta {
	vec2 worldOriginXZ;
	float minHeight;
	float maxHeight;
	int   coordX;
	int   coordZ;
	uint  lod;
	uint  flags;
};

struct TerrainDirtyChunk {
	uint physicalSlot;
	int  coordX;
	int  coordZ;
	uint lod;
	vec2 worldOriginXZ;
	vec2 anchorXZ;
};

struct TerrainPageTableEntry {
	uint  physicalSlot; // 0xFFFFFFFF if unallocated
	int   coordX;
	int   coordZ;
	uint  lod;
	float minHeight;
	float maxHeight;
};

#endif // BRASSICA_TERRAIN_CHUNK_PAYLOAD_GLSL
