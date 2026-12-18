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
} else if (inParticleType == 1u) { // Perspective-foreshortened & countershaded Fish
	vec2 nose   = inBirdPoseA.xy;
	vec2 mid    = inBirdPoseA.zw;
	vec2 ped    = inBirdPoseB.xy;
	vec2 dorsal = inBirdPoseB.zw;
	vec2 tailUp = inBirdPoseC.xy;
	vec2 tailLo = inBirdPoseC.zw;

	// Fish are laterally compressed: full height from the side, slender profile top-down
	float lateralProfile = mix(0.52, 1.0, smoothstep(0.0, 0.85, abs(inBirdShading.y)));

	// Front fuselage (rounded snout -> widest midsection) and tapered rear torso
	vec2 bodyF = sdSegmentParam(p, nose, mid);
	float rF = mix(0.012, 0.068, pow(bodyF.y, 0.55)) * lateralProfile;
	float maskF = 1.0 - smoothstep(rF * 0.72, rF + 0.015, bodyF.x);

	vec2 bodyR = sdSegmentParam(p, mid, ped);
	float rR = mix(0.068, 0.018, bodyR.y) * lateralProfile;
	float maskR = 1.0 - smoothstep(rR * 0.72, rR + 0.015, bodyR.x);
	float bodyMask = max(maskF, maskR);

	// Swept dorsal fin (foreshortens cleanly to zero when viewed straight from above)
	vec2 dorsalBase = mix(mid, ped, 0.15);
	vec2 dorsalSeg  = sdSegmentParam(p, dorsalBase, dorsal);
	float rDorsal   = mix(0.030, 0.007, dorsalSeg.y);
	float dorsalMask = 1.0 - smoothstep(rDorsal * 0.65, rDorsal + 0.014, dorsalSeg.x);

	// Forked caudal fin: filled web base + distinct upper/lower lobes
	vec2 tailMid = 0.5 * (tailUp + tailLo);
	vec2 webSeg  = sdSegmentParam(p, ped, mix(ped, tailMid, 0.55));
	float rWeb   = mix(0.018, 0.048, webSeg.y);
	vec2 tUpSeg  = sdSegmentParam(p, ped, tailUp);
	vec2 tLoSeg  = sdSegmentParam(p, ped, tailLo);
	float rUp    = mix(0.024, 0.008, tUpSeg.y);
	float rLo    = mix(0.024, 0.008, tLoSeg.y);
	float tailMask = max(
		1.0 - smoothstep(rWeb * 0.7, rWeb + 0.014, webSeg.x),
		max(
			1.0 - smoothstep(rUp * 0.7, rUp + 0.013, tUpSeg.x),
			1.0 - smoothstep(rLo * 0.7, rLo + 0.013, tLoSeg.x)
		)
	);

	// Slightly translucent fins over an opaque torso
	float finMask = max(dorsalMask, tailMask) * 0.78;
	shapeAlpha = max(bodyMask, finMask);

	// Countershading: darker dorsal spine, pale silvery belly, side-on flash glint
	float dorsalView = smoothstep(-0.35, 0.35, inBirdShading.z);
	vec2 upAxis2D = tailUp - tailLo;
	float upLen = length(upAxis2D);
	float backBand = (upLen > 0.02)
		? clamp(dot(p - mid, upAxis2D / upLen) * 6.5 + 0.5, 0.0, 1.0)
		: dorsalView;
	float dorsalMix = mix(dorsalView, backBand, smoothstep(0.05, 0.35, upLen));

	vec3 backCol  = particleColor * vec3(0.55, 0.68, 0.78);
	vec3 bellyCol = mix(particleColor, vec3(0.82, 0.88, 0.90), 0.68);
	vec3 shadeCol = mix(bellyCol, backCol, dorsalMix);

	// Subtle silvery lateral flash as flanks turn across camera axis
	float flankFlash = abs(inBirdShading.y) * (0.5 + 0.5 * sin(IN.misc.x * 2.0 + inBirdShading.w * 2.0));
	shadeCol += vec3(0.10, 0.12, 0.13) * flankFlash * bodyMask;
	shadeCol *= mix(0.82, 1.0, bodyMask); // slightly darker thin fins

	particleColor = shadeCol;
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
