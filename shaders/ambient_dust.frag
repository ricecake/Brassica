#version 460

layout(location = 0) in vec2 inUV;
layout(location = 1) flat in vec3 inRadiance;
layout(location = 2) flat in float inAlpha;

layout(location = 0) out vec4 outHdrColor;

void main() {
    vec2 a = max(vec2(0.0), 1.0 - abs(inUV));
    float kernelWeight = 2.25 * a.x * a.y;
    if (kernelWeight <= 1e-4) discard;

    outHdrColor = vec4(inRadiance, clamp(inAlpha * kernelWeight, 0.0, 1.0));
}