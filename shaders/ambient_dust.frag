#version 460

#include "bindless.glsl"

layout(location = 0) in vec2 inUV;
layout(location = 1) flat in float inEnergyScale;
layout(location = 2) flat in float inVDotL;
layout(location = 3) flat in float inSeedTint;
layout(location = 4) flat in vec4 inTintAndIntensity;
layout(location = 5) flat in float inAmbientWeight;

layout(location = 0) out vec4 outHdrColor;

float henyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1e-3, 1.0 + g2 - 2.0 * g * cosTheta);
    return (1.0 - g2) / (12.5663706144 * pow(denom, 1.5));
}

void main() {
    vec2 a = max(vec2(0.0), 1.0 - abs(inUV));
    float kernelWeight = 2.25 * a.x * a.y;
    if (kernelWeight <= 1e-4) discard;

    vec3 moteAlbedo = inTintAndIntensity.rgb * mix(
        vec3(0.88, 0.92, 1.0),
        vec3(1.06, 0.98, 0.86),
        inSeedTint
    );

    float forwardPhase = henyeyGreenstein(inVDotL, 0.65);
    vec3 lightingTerm = vec3(inAmbientWeight) + vec3(2.2, 2.05, 1.85) * forwardPhase;

    float energy = inEnergyScale * kernelWeight * inTintAndIntensity.a;
    float alpha = clamp(energy * 0.75, 0.0, 1.0);
    vec3 radiance = moteAlbedo * lightingTerm * max(1.0, energy);

    outHdrColor = vec4(radiance, alpha);
}