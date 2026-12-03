#ifndef STATELESS_PARTICLE_PAYLOAD_GLSL
#define STATELESS_PARTICLE_PAYLOAD_GLSL

const uint SP_TASK_GROUP_SIZE = 32u;
const uint SP_MESH_GROUP_SIZE = 64u;

const uint SP_FLAG_OCCLUSION_CULLING   = 1u << 0u;
const uint SP_FLAG_SUBPIXEL_CLAMP      = 1u << 1u;
const uint SP_FLAG_STOCHASTIC_THIN     = 1u << 2u;
const uint SP_FLAG_TERRAIN_HEIGHT_FADE = 1u << 3u;

struct ParticleChunkDesc {
    vec3  worldCellOrigin; // World-space min corner of cell (meters)
    uint  baseParticleID;  // Starting ParticleID for burst emitters (e.g., glitter)
    ivec3 cellCoord;       // Integer world-space cell coordinate for deterministic seeding
    float chunkFade;       // Smooth horizon/distance fade factor [0, 1]
};

struct StatelessParticleTaskPayload {
    ParticleChunkDesc chunks[SP_TASK_GROUP_SIZE];
};

#endif // STATELESS_PARTICLE_PAYLOAD_GLSL