#ifndef STATELESS_PARTICLE_GLSL
#define STATELESS_PARTICLE_GLSL

// --- 1. Deterministic PCG Hashing ---

uint spHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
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

// Uniform sphere sampling (Marsaglia / cylindrical projection)
vec3 spRandUnitSphere(inout uint state) {
    float z = 1.0 - 2.0 * spRand01(state);
    float r = sqrt(max(0.0, 1.0 - z * z));
    float phi = 6.28318530718 * spRand01(state);
    return vec3(r * cos(phi), r * sin(phi), z);
}

// --- 2. Closed-Form Kinematics ---

// Divergence-free sinusoidal curl field taking pre-wrapped phases (modulo 2*pi).
vec3 spEvalPeriodicCurlDrift(vec3 localPhase, float t, float freq, float amp, vec3 phaseOffset) {
    vec3 p = localPhase + phaseOffset;
    float wt = t * (0.45 * freq * 6.28318530718);

    float dx = cos(p.y + wt) - cos(p.z + 1.3 * wt);
    float dy = cos(p.z + 1.3 * wt) - cos(p.x + 0.7 * wt);
    float dz = cos(p.x + 0.7 * wt) - cos(p.y + wt);
    return vec3(dx, dy, dz) * amp;
}

// Exact exponential Stokes drag with Taylor stabilization as k*t -> 0 (reusable for glitter).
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

// Deterministic quaternion rotation & shutter-interval orthogonal normal sweep (reusable for glitter).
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

// --- 3. World-Space Frustum Culling & Sub-Pixel Energy-Conserving Footprint ---

bool spSphereInFrustum(vec3 worldCenter, vec3 cameraPos, float radius, mat4 viewProj) {
    vec3 toCenter = worldCenter - cameraPos;
    if (dot(toCenter, toCenter) <= radius * radius) {
        return true;
    }

    vec4 clip = viewProj * vec4(worldCenter, 1.0);
    float margin = radius * 2.5;
    float w = clip.w;
    if (w <= -margin) return false;

    return (clip.x >= -w - margin) && (clip.x <= w + margin) &&
           (clip.y >= -w - margin) && (clip.y <= w + margin) &&
           (clip.z >= -margin)     && (clip.z <= w + margin);
}

// Projects a world-space billboard via world-space viewProj, clamps minimum pixel footprint,
// computes area-ratio attenuation eta, and applies stochastic thinning.
bool spProjectBillboardConserving(
    vec3 worldPos,
    float worldHalfRadius,
    mat4 viewProj,
    float projScaleY,       // abs(uProjMatrix[1][1]) = cot(fovY / 2)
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