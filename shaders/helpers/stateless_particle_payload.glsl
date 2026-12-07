#ifndef STATELESS_PARTICLE_PAYLOAD_GLSL
#define STATELESS_PARTICLE_PAYLOAD_GLSL

const uint SP_TASK_GROUP_SIZE = 32u;
const uint SP_MESH_GROUP_SIZE = 64u;

const uint SP_FLAG_OCCLUSION_CULLING   = 1u << 0u;
const uint SP_FLAG_SUBPIXEL_CLAMP      = 1u << 1u;
const uint SP_FLAG_STOCHASTIC_THIN     = 1u << 2u;
const uint SP_FLAG_TERRAIN_HEIGHT_FADE = 1u << 3u;

// 96 bytes (6 x vec4) per chunk -> 3,072 bytes for 32 chunks (well under Vulkan's 16 KB minimum payload limit).
struct ParticleChunkDesc {
    vec2  worldCellOriginXZ; // World-space min XZ corner of cell (meters)
    uint  baseParticleID;    // Starting ParticleID for burst emitters (e.g., glitter)
    float chunkFade;         // Smooth horizon/frustum-edge fade factor [0, 1]

    ivec2 cellCoordXZ;       // Integer world-space XZ cell coordinate for deterministic seeding
    vec2  cellWindXZ;        // Local wind vector sampled at cell center (from wind.glsl)

    vec3  palA;              // Whittaker cosine palette A
    float cellMinY;          // Minimum terrain elevation across cell (meters)

    vec3  palB;              // Whittaker cosine palette B
    float cellMaxY;          // Maximum terrain elevation across cell (meters)

    vec3  palC;              // Whittaker cosine palette C
    float _pad0;

    vec3  palD;              // Whittaker cosine palette D
    float _pad1;
};

struct StatelessParticleTaskPayload {
    ParticleChunkDesc chunks[SP_TASK_GROUP_SIZE];
};

#endif // STATELESS_PARTICLE_PAYLOAD_GLSL