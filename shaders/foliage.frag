#version 460
#include "bindless.glsl"
#include "common.glsl"

layout(location = 0) in vec3      inWorldPos;
layout(location = 1) in vec3      inNormal;
layout(location = 2) in vec2      inUV;
layout(location = 3) in vec4      inColor;
layout(location = 4) flat in uint inMaterialType;
layout(location = 5) in float     inFade;
layout(location = 6) in vec3      inTangent;

layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outAlbedo;

void main() {
	float coverage  = inFade;
	uint  matType   = inMaterialType & 0xFFu;
	uint  variant   = (inMaterialType >> 8u) & 0xFFu;
	bool  isAquatic = ((inMaterialType >> 16u) & 1u) != 0u;

	// Hoist ALL derivatives above every discard so 2x2 quad gradients stay valid
	float uSigned    = inUV.x * 2.0 - 1.0;
	float vCoord     = inUV.y;
	float centerDist = abs(uSigned);
	float fwU        = fwidth(uSigned);

	vec3  dPdx       = dFdx(inWorldPos);
	vec3  dPdy       = dFdy(inWorldPos);
	vec2  dUdx       = dFdx(inUV);
	vec2  dUdy       = dFdy(inUV);
	float det        = dUdx.x * dUdy.y - dUdx.y * dUdx.x;
	float invSign    = (det >= 0.0) ? 1.0 : -1.0;
	vec3  rawB       = (-dPdx * dUdy.x + dPdy * dUdx.x) * invSign;
	float lenB       = length(rawB);
	vec3  spineB     = (abs(det) > 1e-7 && lenB > 1e-6) ? (rawB / lenB) : vec3(0.0);

	// Polar flower / lily-pad coordinates (never call fwidth on atan)
	vec2  polarP     = inUV - 0.5;
	float polarR     = length(polarP) * 2.0;
	float fwR        = max(fwidth(polarR), 0.015);
	float polarTheta = (polarR > 1e-4) ? atan(polarP.y, polarP.x) : 0.0;

	// Fern leaflet phase & derivatives
	float fernFreq    = (variant == 1u) ? 85.0 : (variant == 2u) ? 65.0 : (variant == 4u) ? 120.0 : 60.0;
	float leafletLine = sin(vCoord * fernFreq - centerDist * 5.0);
	float fwLeafLine  = fwidth(leafletLine);
	float fwLeafPhase = fwidth(vCoord * fernFreq);
	float javaEdge    = 0.72 + 0.22 * sin(vCoord * 24.0);

	// Kelp corrugation phase
	float kelpCorrugation = cos(vCoord * 28.0 + centerDist * 3.5);
	float fwKelpPhase     = fwidth(vCoord * 28.0);

	// ---- Cutout discards ----
	float fernMask = 1.0;
	if (matType == 1u) {
		if (variant == 3u) {
			float aa = max(fwU * 0.65, 0.02);
			fernMask = 1.0 - smoothstep(javaEdge - aa, javaEdge + aa, centerDist);
			if (fernMask < 0.25) {
				discard;
			}
		} else if (centerDist > 0.15 && vCoord > 0.06) {
			float aa = max(fwLeafLine * 0.65, 0.12);
			fernMask = smoothstep(-aa, aa, leafletLine);
			if (fernMask < 0.25) {
				discard;
			}
		}
	}

	float flowerMask = 1.0;
	float petalLobe  = 1.0;
	if (matType == 2u) {
		if (inColor.a >= 0.25 && inColor.a < 0.65) {
			// Notched circular lily pad
			float notchHalf = 0.28;
			float circleM   = 1.0 - smoothstep(0.96 - fwR, 0.96 + fwR, polarR);
			float notchM    = smoothstep(notchHalf - 0.04, notchHalf + 0.04, abs(polarTheta));
			flowerMask      = circleM * notchM;
			if (flowerMask < 0.30) {
				discard;
			}
		} else if (inColor.a >= 0.92) {
			// Polar petal silhouette tailored per flower archetype
			float petals = 5.0;
			float pExp   = 0.50;
			if (variant == 0u)      { petals = 11.0; pExp = 0.42; }
			else if (variant == 1u) { petals = 5.0;  pExp = 0.45; }
			else if (variant == 2u) { petals = 6.0;  pExp = 0.26; }
			else if (variant == 3u) { petals = 6.0;  pExp = 0.32; }
			else if (variant == 4u) { petals = 5.0;  pExp = 0.48; }
			else if (variant == 5u) { petals = 5.0;  pExp = 0.48; }
			else if (variant == 6u) { petals = 8.0;  pExp = 0.45; }
			else if (variant == 8u) { petals = 3.0;  pExp = 0.38; }

			petalLobe  = pow(abs(cos(polarTheta * 0.5 * petals)), pExp);
			flowerMask = 1.0 - smoothstep(petalLobe - fwR, petalLobe + fwR, polarR);
			if (flowerMask < 0.25) {
				discard;
			}
		}
	}

	float seaweedEdge = 1.0;
	if (matType == 4u) {
		if (variant == 3u && inColor.a >= 0.20 && inColor.a < 0.65) {
			// Bull kelp teardrop float bulb
			float by = (vCoord - 0.5) * 2.0;
			seaweedEdge = sqrt(max(0.0, 1.0 - by * by)) * mix(0.65, 1.05, smoothstep(0.0, 0.72, vCoord));
			if (centerDist > seaweedEdge + fwU * 0.5) {
				discard;
			}
		} else if (variant == 2u && inColor.a >= 0.65) {
			// Giant kelp blade with smooth gas-bladder swell below v = 0.17
			float bladeEdge = 0.82 + 0.16 * sin(vCoord * 36.0);
			float bulbT     = (vCoord - 0.085) / 0.085;
			float bulbW     = 0.34 + 0.52 * sqrt(max(0.0, 1.0 - bulbT * bulbT));
			seaweedEdge     = (vCoord < 0.17) ? bulbW : mix(0.34, bladeEdge, smoothstep(0.17, 0.27, vCoord));
			if (centerDist > seaweedEdge + fwU * 0.5) {
				discard;
			}
		} else if (variant == 1u && inColor.a >= 0.65) {
			// Reddish dulse scalloped blade
			seaweedEdge = 0.76 + 0.22 * sin(vCoord * 22.0);
			if (centerDist > seaweedEdge + fwU * 0.5) {
				discard;
			}
		}
	}

	if (bayerDither4x4(gl_FragCoord.xy) >= coverage) {
		discard;
	}

	vec3  relPos     = inWorldPos - uCameraPosition.xyz;
	float roughness  = 0.5;
	vec3  finalAlbedo = inColor.rgb;

	// Never flip stylized upward/dome inNormal with gl_FrontFacing
	vec3  baseN      = (dot(inNormal, inNormal) > 1e-6) ? normalize(inNormal) : vec3(0.0, 1.0, 0.0);
	vec3  orthoT     = inTangent - baseN * dot(baseN, inTangent);
	float tLen       = length(orthoT);
	vec3  lateralT   = (tLen > 1e-5) ? (orthoT / tLen) : vec3(0.0);
	vec3  orthoB     = spineB - baseN * dot(baseN, spineB);
	float bLen       = length(orthoB);
	vec3  localB     = (bLen > 1e-5) ? (orthoB / bLen) : vec3(0.0);
	float detailFade = 1.0 - smoothstep(0.15, 0.55, fwU);
	vec3  finalNormal = baseN;

	if (matType == 0u) { // Grass (terrestrial & shallow submerged)
		float edgeBand = 1.0 - smoothstep(0.0, 0.14, 1.0 - centerDist);
		finalAlbedo    = mix(inColor.rgb, inColor.rgb * 0.65, edgeBand * detailFade);
		finalNormal    = normalize(baseN + lateralT * (uSigned * 0.60 * detailFade));
		if (isAquatic) {
			finalAlbedo *= 0.86;
			roughness    = mix(0.32, 0.20, vCoord);
		} else {
			roughness    = mix(0.65, 0.40, vCoord);
		}
	} else if (matType == 1u) { // Fern (terrestrial, marsh, submerged)
		float outerRim = 1.0 - smoothstep(0.0, 0.14, 1.0 - centerDist);
		float leafRim  = (variant == 3u)
			? (1.0 - smoothstep(0.25, 0.60, fernMask))
			: ((centerDist > 0.15 && vCoord > 0.06) ? (1.0 - smoothstep(0.25, 0.55, fernMask)) : 0.0);
		finalAlbedo    = mix(inColor.rgb, inColor.rgb * 0.62, max(outerRim, leafRim) * detailFade);

		float curve = (centerDist <= 0.15 && variant != 3u)
			? (uSigned / 0.15) * 0.45 * detailFade
			: uSigned * 0.35 * detailFade;
		vec3 frondN = normalize(baseN + lateralT * curve);
		if (centerDist > 0.15 && variant != 3u) {
			float leafletFade  = 1.0 - smoothstep(0.5, 2.0, fwLeafPhase);
			float leafletSlope = cos(vCoord * fernFreq - centerDist * 5.0);
			frondN = normalize(frondN - localB * (leafletSlope * 0.20 * leafletFade));
		}
		finalNormal = frondN;

		if (variant == 2u) { // Emergent marsh fern: damp lower stems
			roughness = mix(0.26, 0.54, vCoord);
		} else if (isAquatic) {
			roughness = mix(0.22, 0.34, vCoord);
		} else {
			roughness = mix(0.62, 0.48, vCoord);
		}
	} else if (matType == 2u) { // Flower (terrestrial & aquatic)
		if (inColor.a < 0.25) {
			// Stem / leaves / rush blades
			float edgeBand = 1.0 - smoothstep(0.0, 0.15, 1.0 - centerDist);
			finalAlbedo    = mix(inColor.rgb, inColor.rgb * 0.68, edgeBand * detailFade);
			finalNormal    = normalize(baseN + lateralT * (uSigned * 0.50 * detailFade));
			roughness      = isAquatic ? 0.30 : 0.55;
		} else if (inColor.a < 0.65) {
			// Notched lily pad
			float padFade = 1.0 - smoothstep(0.12, 0.40, fwR);
			float rimDark = max(
				smoothstep(0.82, 0.96, polarR),
				1.0 - smoothstep(0.28, 0.37, abs(polarTheta))
			);
			float veins   = 0.90 + 0.10 * sin(polarTheta * 14.0);
			float center  = 1.0 - smoothstep(0.04, 0.16, polarR);
			vec3  baseCol = mix(inColor.rgb * veins, vec3(0.24, 0.44, 0.16), center * 0.55);
			finalAlbedo   = mix(baseCol, baseCol * 0.58, rimDark * padFade);
			finalNormal   = normalize(baseN + vec3(polarP.x, 0.0, polarP.y) * 0.25);
			roughness     = 0.18;
		} else if (inColor.a < 0.92) {
			// Velvety cattail cylinder head
			float edgeBand = 1.0 - smoothstep(0.0, 0.18, 1.0 - centerDist);
			float fuzz     = 0.92 + 0.08 * sin(vCoord * 90.0 + uSigned * 12.0);
			finalAlbedo    = mix(inColor.rgb * fuzz, inColor.rgb * 0.55, edgeBand * detailFade);
			finalNormal    = normalize(baseN + lateralT * (uSigned * 0.72 * detailFade));
			roughness      = 0.92;
		} else {
			// Blossom petals with stamen disk, veining, and dark rim
			float pFade    = 1.0 - smoothstep(0.15, 0.45, fwR);
			float diskRad  = (variant == 2u || variant == 3u) ? 0.14 : (variant == 6u) ? 0.24 : 0.26;
			float diskMask = 1.0 - smoothstep(diskRad - fwR, diskRad + 0.04 + fwR, polarR);
			float petals   = (variant == 0u) ? 11.0 : (variant == 6u) ? 8.0 : (variant == 8u) ? 3.0 : 5.0;
			float vein     = 0.90 + 0.10 * sin(polarTheta * petals * 2.0);
			float rimDark  = smoothstep(petalLobe - 0.16, petalLobe, polarR);
			vec3  diskCol  = (variant == 8u) ? vec3(0.96, 0.80, 0.14) : vec3(0.96, 0.72, 0.12);
			vec3  baseCol  = mix(inColor.rgb * vein, diskCol, diskMask);
			finalAlbedo    = mix(baseCol, baseCol * 0.62, rimDark * (1.0 - diskMask) * pFade);
			finalNormal    = normalize(baseN + lateralT * (uSigned * 0.22 * detailFade));
			roughness      = mix(isAquatic ? 0.32 : 0.52, 0.85, diskMask);
		}
	} else if (matType == 3u) { // Rock
		roughness = 0.85;
	} else if (matType == 4u) { // Seaweed (eelgrass, dulse, giant kelp, bull kelp)
		if (inColor.a < 0.20) {
			// Kelp stipe
			float edgeBand = 1.0 - smoothstep(0.0, 0.22, 1.0 - centerDist);
			finalAlbedo    = mix(inColor.rgb, inColor.rgb * 0.58, edgeBand * detailFade);
			finalNormal    = normalize(baseN + lateralT * (uSigned * 0.72 * detailFade));
			roughness      = 0.20;
		} else if (variant == 3u && inColor.a < 0.65) {
			// Bull kelp float bulb
			float distToRim = max(seaweedEdge - centerDist, 0.0);
			float rimDark   = 1.0 - smoothstep(0.0, 0.18, distToRim);
			finalAlbedo     = mix(inColor.rgb * 1.12, inColor.rgb * 0.60, rimDark * detailFade);
			finalNormal     = normalize(baseN + lateralT * (uSigned * 0.78 * detailFade));
			roughness       = 0.14;
		} else {
			// Blade / ribbon
			float distToRim = max(seaweedEdge - centerDist, 0.0);
			float rimDark   = 1.0 - smoothstep(0.0, 0.14, distToRim);
			vec3  col       = inColor.rgb;
			float rVal      = 0.24;

			if (variant == 2u && vCoord < 0.17) {
				// Golden gas bladder at base of giant kelp blade
				float bGlow = 1.0 - smoothstep(0.08, 0.17, vCoord);
				col         = mix(col, vec3(0.56, 0.44, 0.10), bGlow * 0.70);
				rVal        = mix(rVal, 0.14, bGlow);
			}
			if (variant == 0u) {
				// Eelgrass central midrib sheen
				float rib   = 1.0 - smoothstep(0.0, 0.16, centerDist);
				col         = mix(col, col * 1.18, rib * 0.5);
				rVal        = 0.26;
			}
			finalAlbedo     = mix(col, col * 0.60, rimDark * detailFade);

			float corrFade  = (variant >= 2u) ? (1.0 - smoothstep(0.5, 2.0, fwKelpPhase)) : 0.0;
			finalNormal     = normalize(
				baseN
				+ lateralT * (uSigned * 0.42 * detailFade)
				- localB * (kelpCorrugation * 0.22 * corrFade)
			);
			roughness       = rVal;
		}
	} else if (matType == 5u) { // Bush
		roughness = 0.6;
	} else if (matType == 6u) { // Tree Bark / Trunk
		roughness = 0.8;
	} else if (matType == 7u) { // Tree Leaves / Canopy
		roughness = 0.5;
	} else if (matType == 8u) { // Cactus
		roughness = 0.4;
	}

	outPosition = vec4(relPos, 0.0);
	vec3 N      = (dot(finalNormal, finalNormal) > 1e-6) ? normalize(finalNormal) : vec3(0.0, 1.0, 0.0);
	outNormal   = vec4(N, clamp(roughness, 0.08, 1.0));
	outAlbedo   = vec4(clamp(finalAlbedo, 0.0, 1.0), 1.0);
}
