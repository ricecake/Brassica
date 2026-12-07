#version 460 core
#include "bindless.glsl"

// Matches particle.mesh's split: particleType is flat (required for an integer interface
// variable), everything else here needs real per-pixel interpolation -- uv especially, since it
// is what the shape functions below actually vary over.
layout(location = 0) in struct ParticleVertexOutput {
	vec4 color;
	vec2 uv;
	vec4 misc;
	vec3 worldPos;
} IN;

layout(location = 4) flat in uint inParticleType;
layout(location = 5) flat in vec4 inBirdPoseA;
layout(location = 6) flat in vec4 inBirdPoseB;
layout(location = 7) flat in vec4 inBirdPoseC;
layout(location = 8) flat in vec4 inBirdShading;

layout(location = 0) out vec4 outColor;

// Returns vec2(distance to segment, normalized parameter t along segment [0..1])
vec2 sdSegmentParam(vec2 p, vec2 a, vec2 b) {
	vec2 pa = p - a;
	vec2 ba = b - a;
	float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
	return vec2(length(pa - ba * h), h);
}

void main() {
	vec2 p = IN.uv - vec2(0.5);
	float shapeAlpha = 0.0;

	vec3 particleColor = IN.color.rgb;

	if (inParticleType == 0u) { // Perspective-foreshortened & shaded Bird
		vec2 nose = inBirdPoseA.xy;
		vec2 tail = inBirdPoseA.zw;
		vec2 tipL = inBirdPoseB.xy;
		vec2 tipR = inBirdPoseB.zw;
		vec2 midL = inBirdPoseC.xy;
		vec2 midR = inBirdPoseC.zw;

		// Fuselage (tail -> nose) with flared tail and tapered chest/beak
		vec2 bodySeg = sdSegmentParam(p, tail, nose);
		float tBody = bodySeg.y;
		float tailFlare = (1.0 - smoothstep(0.0, 0.22, tBody)) * 0.045;
		float torsoWidth = sin(clamp(tBody, 0.0, 1.0) * 3.14159265) * 0.052 + 0.012 + tailFlare;
		float bodyMask = 1.0 - smoothstep(torsoWidth * 0.72, torsoWidth + 0.018, bodySeg.x);

		// Perspective scale cue: near wing appears slightly fuller than far wing
		float rightDepthScale = clamp(1.0 + inBirdShading.y * 0.14, 0.86, 1.14);
		float leftDepthScale  = clamp(1.0 - inBirdShading.y * 0.14, 0.86, 1.14);

		// Left wing (inner arm + outer primary feathers)
		vec2 wInL  = sdSegmentParam(p, vec2(0.0), midL);
		vec2 wOutL = sdSegmentParam(p, midL, tipL);
		float rInL  = mix(0.062, 0.044, wInL.y) * leftDepthScale;
		float rOutL = mix(0.044, 0.008, wOutL.y) * leftDepthScale;
		float wingL = max(
			1.0 - smoothstep(rInL * 0.7, rInL + 0.016, wInL.x),
			1.0 - smoothstep(rOutL * 0.7, rOutL + 0.014, wOutL.x)
		);

		// Right wing (inner arm + outer primary feathers)
		vec2 wInR  = sdSegmentParam(p, vec2(0.0), midR);
		vec2 wOutR = sdSegmentParam(p, midR, tipR);
		float rInR  = mix(0.062, 0.044, wInR.y) * rightDepthScale;
		float rOutR = mix(0.044, 0.008, wOutR.y) * rightDepthScale;
		float wingR = max(
			1.0 - smoothstep(rInR * 0.7, rInR + 0.016, wInR.x),
			1.0 - smoothstep(rOutR * 0.7, rOutR + 0.014, wOutR.x)
		);

		shapeAlpha = max(bodyMask, max(wingL, wingR));

		// Plumage shading: dorsal top vs. lighter ventral belly + sunlit edge & wing-root AO
		float dorsalFacing = smoothstep(-0.35, 0.35, inBirdShading.z);
		vec3 dorsalPlumage  = particleColor * vec3(0.65, 0.70, 0.78);
		vec3 ventralPlumage = mix(particleColor, vec3(0.58, 0.60, 0.62), 0.65);
		vec3 plumage = mix(ventralPlumage, dorsalPlumage, dorsalFacing);

		// Subtle leading-edge sky/sun highlight toward nose & upper wing
		vec2 fwd2D = length(nose - tail) > 0.001 ? normalize(nose - tail) : vec2(0.0, 1.0);
		float sunRim = clamp(dot(normalize(p + vec2(1e-4)), fwd2D) * 0.5 + 0.5, 0.0, 1.0);
		plumage += vec3(0.14, 0.13, 0.11) * pow(sunRim, 2.0) * (0.4 + 0.6 * dorsalFacing);

		// Wing-root ambient occlusion + dark primary wingtips
		float spanDist = length(p);
		float rootAO = mix(0.72, 1.0, smoothstep(0.03, 0.18, spanDist));
		float tipDarken = mix(1.0, 0.55, smoothstep(0.28, 0.46, spanDist) * (1.0 - bodyMask));
		// Slightly brighten whichever wing is angled closer to the camera
		float sideShade = 1.0 + clamp(dot(p, (tipR - tipL)) * 1.2, -0.15, 0.15) * inBirdShading.y;

		particleColor = plumage * rootAO * tipDarken * sideShade;
	} else if (inParticleType == 1u) { // Fish shape
		float tailWiggle = sin(IN.misc.x) * 0.4;
		float tailY = (p.x + 0.1) * tailWiggle;

		float body = smoothstep(0.22, 0.05, length(p * vec2(1.5, 3.2)));
		float tail = smoothstep(0.12, 0.01, abs(p.y - tailY)) * step(-0.45, p.x) * step(p.x, -0.1);
		shapeAlpha = max(body, tail);
	} else { // Firefly shape (Type 2): Small glowing vesica / ellipse
		float vesicaD = max(length(p - vec2(0.06, 0.0)), length(p + vec2(0.06, 0.0)));
		float core = 1.0 - smoothstep(0.05, 0.1, vesicaD);
		shapeAlpha = clamp(core, 0.0, 1.0);
	}

	if (shapeAlpha < 0.02) {
		discard;
	}

	float alpha = IN.color.a * shapeAlpha;

	// McGuire Weighted Order-Independent Translucency / Blending (WOITB) weight
	float z = max(0.1, length(IN.worldPos - uCameraPosition.xyz));
	float weight = clamp(10.0 / (1e-5 + pow(z / 150.0, 3.0)), 0.1, 1.0);

	float finalAlpha = clamp(alpha * weight, 0.0, 1.0);
	outColor = vec4(particleColor, finalAlpha);
}
