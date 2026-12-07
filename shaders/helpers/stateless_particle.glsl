#ifndef STATELESS_PARTICLE_GLSL
#define STATELESS_PARTICLE_GLSL

// Requires "bindless.glsl", "common.glsl", and "terrain.glsl" included prior to this header.

// --- 1. Deterministic PCG Hashing ---

uint spHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint spHashCellXZ(ivec2 cellXZ, uint seed) {
    uint h = seed;
    h = spHash(h ^ uint(cellXZ.x) * 374761393u);
    h = spHash(h ^ uint(cellXZ.y) * 2147483647u);
    return h;
}

uint spHashCell(ivec3 cell, uint seed) {
    uint h = seed;
    h = spHash(h ^ uint(cell.x) * 374761393u);
    h = spHash(h ^ uint(cell.y) * 668265263u);
    h = spHash(h ^ uint(cell.z) * 2147483647u);
    return h;
}

float spRand01(inout uint state) {
    state = spHash(state);
    return float(state) * (1.0 / 4294967296.0);
}

vec3 spRandVec3(inout uint state) {
    return vec3(spRand01(state), spRand01(state), spRand01(state));
}

vec3 spRandUnitSphere(inout uint state) {
    float z = 1.0 - 2.0 * spRand01(state);
    float r = sqrt(max(0.0, 1.0 - z * z));
    float phi = 6.28318530718 * spRand01(state);
    return vec3(r * cos(phi), r * sin(phi), z);
}

float spMax3(vec3 v) {
    return max(v.x, max(v.y, v.z));
}

// --- 2. Terrain Clipmap Height & Octahedral Normal Evaluation ---

void spSampleTerrainHeightAndNormal(
    uint clipmapIndex,
    vec2 worldXZ,
    uint textureDim,
    uint numLevels,
    out float outHeight,
    out vec3 outNormal
) {
    if (clipmapIndex == 0u) {
        outHeight = 0.0;
        outNormal = vec3(0.0, 1.0, 0.0);
        return;
    }

    uint lodLevel = terrainClipmapLevelFor(worldXZ, textureDim, numLevels);
    vec4 texSample = sampleTerrainClipmap(clipmapIndex, worldXZ, lodLevel, textureDim);

    outHeight = texSample.r;
    outNormal = octahedralUVToDirection(texSample.ba);
}

// --- 3. Froxel Cascade 0 (0..300m) Local Incident Radiance Inversion ---

float spFroxelDistToNorm(float dist, float maxDist, float alpha) {
    float normDist = clamp(dist / maxDist, 0.0, 1.0);
    return log(1.0 + normDist * (exp(alpha) - 1.0)) / alpha;
}

void spSampleFroxelPoint(
    uint scat0Idx,
    uint ext0Idx,
    vec2 uv2d,
    float dist,
    out vec3 outScat,
    out vec3 outTrans
) {
    const float kCascade0MaxDist = 300.0;
    const float kExpAlpha = 3.5;

    float zNorm = spFroxelDistToNorm(dist, kCascade0MaxDist, kExpAlpha);
    float zTex = clamp((zNorm * 63.0 + 0.5) / 64.0, 0.0, 1.0);
    vec3 uv3d = vec3(clamp(uv2d, vec2(0.0), vec2(1.0)), zTex);

    outScat = textureLod(
        sampler3D(uTextures3D[nonuniformEXT(scat0Idx)], uSamplers[BRASSICA_SAMPLER_LINEAR_CLAMP]),
        uv3d,
        0.0
    ).rgb;
    outTrans = textureLod(
        sampler3D(uTextures3D[nonuniformEXT(ext0Idx)], uSamplers[BRASSICA_SAMPLER_LINEAR_CLAMP]),
        uv3d,
        0.0
    ).rgb;
}

// Differentiates front-to-back integrated (S, T) in Cascade 0 around rayDist to recover local
// HDR incident radiance while guarding against FP16 clear-air quantization and terrain cutoffs.
vec3 spEvalFroxelLocalRadiance(
    uint scat0Idx,
    uint ext0Idx,
    vec2 uv2d,
    float rayDist,
    vec3 ambientFloor,
    vec3 fallbackRadiance,
    out vec3 outMidTransmittance
) {
    if (scat0Idx == 0xFFFFu || ext0Idx == 0xFFFFu || scat0Idx == 0u || ext0Idx == 0u) {
        outMidTransmittance = vec3(1.0);
        return fallbackRadiance;
    }

    float d1 = max(0.0, rayDist - 3.0);
    float d2 = min(295.0, rayDist + 4.0);

    vec3 S1 = vec3(0.0);
    vec3 T1 = vec3(1.0);
    if (d1 > 0.05) {
        spSampleFroxelPoint(scat0Idx, ext0Idx, uv2d, d1, S1, T1);
    }

    vec3 S2, T2;
    spSampleFroxelPoint(scat0Idx, ext0Idx, uv2d, d2, S2, T2);

    outMidTransmittance = T1;

    vec3 deltaS = max(vec3(0.0), S2 - S1);
    vec3 deltaT = max(vec3(0.0), T1 - T2);

    vec3 minDeltaT = vec3(2.5e-5, 3.5e-5, 5.5e-5) * max(1.0, d2 - d1);
    vec3 froxelRad = deltaS / max(deltaT, minDeltaT);

    return max(froxelRad, ambientFloor);
}

// --- 4. Closed-Form Kinematics ---

vec3 spEvalPeriodicCurlDrift(vec3 localPhase, float t, float freq, float amp, vec3 phaseOffset) {
    vec3 p = localPhase + phaseOffset;
    float wt = t * (0.45 * freq * 6.28318530718);

    float dx = cos(p.y + wt) - cos(p.z + 1.3 * wt);
    float dy = cos(p.z + 1.3 * wt) - cos(p.x + 0.7 * wt);
    float dz = cos(p.x + 0.7 * wt) - cos(p.y + wt);
    return vec3(dx, dy, dz) * amp;
}

vec3 spEvalBallisticDrag(vec3 x0, vec3 v0, vec3 g, float k, float t) {
    if (k <= 1e-5) {
        return x0 + v0 * t + 0.5 * g * t * t;
    }
    float u = k * t;
    float expTerm = (u < 1e-3)
        ? t * (1.0 - 0.5 * u + (1.0 / 6.0) * u * u)
        : (1.0 - exp(-u)) / k;
    vec3 vTerm = g / k;
    return x0 + vTerm * t + (v0 - vTerm) * expTerm;
}

vec4 spAxisAngleQuat(vec3 axis, float angle) {
    float halfA = 0.5 * angle;
    return vec4(axis * sin(halfA), cos(halfA));
}

vec3 spRotateQuat(vec4 q, vec3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

float spComputeShutterNormalSweep(vec3 omegaVec, vec3 normalMid, float shutterDt) {
    return length(cross(omegaVec, normalMid)) * shutterDt;
}

// --- 5. World-Space Frustum Culling & Sub-Pixel Energy-Conserving Footprint ---

bool spPlaneOutsideSphere(vec4 plane, vec3 center, float radius) {
    float invLen = inversesqrt(max(1e-12, dot(plane.xyz, plane.xyz)));
    float signedDist = (dot(plane.xyz, center) + plane.w) * invLen;
    return signedDist < -radius;
}

bool spSphereInFrustum(vec3 worldCenter, vec3 cameraPos, float radius, mat4 viewProj) {
    vec3 toCenter = worldCenter - cameraPos;
    if (dot(toCenter, toCenter) <= radius * radius) {
        return true;
    }

    vec4 row0 = vec4(viewProj[0][0], viewProj[1][0], viewProj[2][0], viewProj[3][0]);
    vec4 row1 = vec4(viewProj[0][1], viewProj[1][1], viewProj[2][1], viewProj[3][1]);
    vec4 row3 = vec4(viewProj[0][3], viewProj[1][3], viewProj[2][3], viewProj[3][3]);

    if (spPlaneOutsideSphere(row3 + row0, worldCenter, radius)) return false; // Left
    if (spPlaneOutsideSphere(row3 - row0, worldCenter, radius)) return false; // Right
    if (spPlaneOutsideSphere(row3 + row1, worldCenter, radius)) return false; // Bottom
    if (spPlaneOutsideSphere(row3 - row1, worldCenter, radius)) return false; // Top

    // Reject spheres entirely behind the camera plane
    if (spPlaneOutsideSphere(row3, worldCenter, radius)) return false;

    return true;
}

bool spProjectBillboardConserving(
    vec3 worldPos,
    float worldHalfRadius,
    mat4 viewProj,
    float projScaleY,
    vec2 viewportSize,
    float minPixelRadius,
    float minSurvivalProb,
    uint flags,
    inout uint rngState,
    out vec4 outClipCenter,
    out vec2 outHalfExtentNDC,
    out float outEnergyScale
) {
    outClipCenter = viewProj * vec4(worldPos, 1.0);
    if (outClipCenter.w <= 0.001) return false;

    vec3 ndc = outClipCenter.xyz / outClipCenter.w;
    if (abs(ndc.x) > 1.05 || abs(ndc.y) > 1.05 || ndc.z < 0.0 || ndc.z > 1.0) {
        return false;
    }

    float trueRadiusPx = worldHalfRadius * (abs(projScaleY) * viewportSize.y) / (2.0 * outClipCenter.w);
    float clampedRadiusPx = trueRadiusPx;

    if ((flags & SP_FLAG_SUBPIXEL_CLAMP) != 0u) {
        clampedRadiusPx = max(trueRadiusPx, minPixelRadius);
    }

    float eta = (clampedRadiusPx > 0.0)
        ? clamp((trueRadiusPx * trueRadiusPx) / (clampedRadiusPx * clampedRadiusPx), 0.0, 1.0)
        : 0.0;

    if (eta <= 1e-5) return false;

    if ((flags & SP_FLAG_STOCHASTIC_THIN) != 0u && eta < 1.0) {
        float pSurvive = max(eta, minSurvivalProb);
        if (spRand01(rngState) > pSurvive) {
            return false;
        }
        eta /= pSurvive;
    }

    outHalfExtentNDC = (vec2(clampedRadiusPx) * 2.0) / viewportSize;
    outEnergyScale = eta;
    return true;
}

#endif // STATELESS_PARTICLE_GLSL