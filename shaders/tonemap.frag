#version 460
#include "bindless.glsl"
#include "helpers/tonemapping.glsl"
#include "types/autoexposure.glsl"
#include "types/cdl_grading.glsl"
#include "lygia/color/mixOklab.glsl"
#include "lygia/color/luma.glsl"
#include "lygia/color/vibrance.glsl"
#include "lygia/color/layer.glsl"
#include "lygia/color/blend.glsl"


layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform TonemapPushConstants {
	uint  hdrColorIndex;
	uint  bloomBlurIndex;
	uint  ltmFusedIndex;
	uint  ltmExpMipIndex;

	uint  depthTextureIndex;
	uint  toneMapMode;
	vec2  ltmRes;

	float intensity;
	float minIntensity;
	float maxIntensity;
	float _pad0; // see TonemapPushConstants.hpp's comment on this field

	float contrast;
	// saturation is no longer read: the old sky-only saturation step it fed is gone now that ASC
	// CDL grading (CdlGradingLayers, step 5 below) always runs and already carries its own
	// per-entry saturation uniformly. Kept as inert padding rather than removed outright -- same
	// reasoning as the `exposure` field's comment above (deleting a scalar here shifts every
	// field after it in C++ with no compensating padding).
	float saturation;
	float temperature;
	float tint;

	float pMax;
	float pA;
	float pM;
	float pL;

	float pC;
	float pB;
	float bloomIntensity;
	// cdlSaturation/cdlSlope/cdlOffset/cdlPower below are no longer read, same reasoning as
	// `saturation` just above -- they fed the old isSky==1 flat-CDL branch, which CdlGradingLayers
	// now uniformly subsumes for every pixel.
	float cdlSaturation;

	vec4 cdlSlope;
	vec4 cdlOffset;
	vec4 cdlPower;

	// Appended last -- see TonemapPushConstants.hpp's comment on why this field specifically has
	// to go here and nowhere else in this struct.
	int  bloomEnabled;

	// Same reasoning -- appended after bloomEnabled, another trailing scalar with nothing after
	// it needing bigger alignment.
	int  numCdlEntries;

	// Same reasoning again -- see TonemapPushConstants.hpp's comment.
	uint cloudTransmittanceIndex;

	// Sky/Cloud LTM pyramid slots -- see TonemapPushConstants.hpp's matching comment.
	// ltmFusedIndex/ltmExpMipIndex above are Main's slot.
	uint ltmFusedSkyIndex;
	uint ltmExpMipSkyIndex;
	uint ltmFusedCloudIndex;
	uint ltmExpMipCloudIndex;
} params;

// Planckian locus approximation for temperature to RGB
vec3 tempToRgb(float temp) {
	if (abs(temp) < 0.001) {
		return vec3(1.0);
	}
	// Temperature in Kelvin scale offset around 6500K
	float kelvin = clamp(6500.0 + temp * 3000.0, 2000.0, 12000.0) / 100.0;
	vec3 rgb;

	if (kelvin <= 66.0) {
		rgb.r = 255.0;
		rgb.g = clamp(99.4708025861 * log(kelvin) - 161.1195681661, 0.0, 255.0);
		if (kelvin <= 19.0) {
			rgb.b = 0.0;
		} else {
			rgb.b = clamp(138.5177312231 * log(kelvin - 10.0) - 305.0447927307, 0.0, 255.0);
		}
	} else {
		rgb.r = clamp(329.698727446 * pow(kelvin - 60.0, -0.1332047592), 0.0, 255.0);
		rgb.g = clamp(288.1221695283 * pow(kelvin - 60.0, -0.0755148492), 0.0, 255.0);
		rgb.b = 255.0;
	}

	return rgb / 255.0;
}

vec3 uchimuraLuminancePreserving(vec3 color, float P, float a, float m, float l, float c, float b) {
	float lumaIn = dot(color, vec3(0.2126, 0.7152, 0.0722));
	if (lumaIn <= 1e-5) return vec3(0.0);

	// Clamp SDR peak to 1.0 so the shoulder rolls off instead of hard-clipping at gamma
	float peak = min(P, 1.0);
	float lumaOut = uchimura(vec3(lumaIn), peak, a, m, l, c, b).r;
	vec3 lumaMapped = color * (lumaOut / lumaIn);

	// Blend slightly toward per-channel Uchimura only on extreme specular highlights
	vec3 perChannel = uchimura(color, peak, a, m, l, c, b);
	float desatBlend = smoothstep(1.2, 4.0, lumaIn) * 0.25;
	return clamp(mix(lumaMapped, perChannel, desatBlend), 0.0, 1.0);
}

// Convert temperature (-1.0 to 1.0) and tint (-1.0 to 1.0) into RGB white balance gain
vec3 calculateWhiteBalanceGain(float temp, float tintVal) {
	vec3 whiteGain = 1.0 / max(tempToRgb(temp), vec3(0.0001));
	whiteGain.g *= (1.0 - tintVal * 0.1);
	whiteGain.rb *= (1.0 + tintVal * 0.05);

	// Preserve luminance
	float luma = dot(whiteGain, vec3(0.2126, 0.7152, 0.0722));
	return whiteGain / max(luma, 0.0001);
}

// Simulates the scotopic rod shift in mesopic lighting conditions
vec3 ApplyPurkinjeShift(vec3 exposedLinearColor, float avgLuminance, vec3 scotopicTint) {
	float scotopicMin = 0.001;
	float photopicMax = 3.0;

	// Calculate logarithmic blend factor
	float logAvg = log(max(avgLuminance, 1e-5));
	float logMin = log(scotopicMin);
	float logMax = log(photopicMax);

	float photopicWeight = clamp((logAvg - logMin) / (logMax - logMin), 0.0, 1.0);
	photopicWeight = smoothstep(0.0, 1.0, photopicWeight);

	// Calculate scene luminance using Rec. 709 luma
	float pixelLuminance = dot(exposedLinearColor, vec3(0.2126, 0.7152, 0.0722));
	vec3 scotopicColor = pixelLuminance * scotopicTint;

	return mix(scotopicColor, exposedLinearColor, photopicWeight);
}


vec3 blendOddColor(vec3 base, vec3 blend) {
  vec3 baseHSL = rgb2oklab(base);
  vec3 blendHSL = rgb2oklab(blend);
  vec3 blend1 = vec3(0.75);
  vec3 blend2 = 1.0 - blend1;//vec3(1, 1, 1);
  return oklab2rgb(
	mix(baseHSL, max(baseHSL, blendHSL), vec3(0.10, 1.0-baseHSL.x/(max(0.5, blendHSL.x)), 1.0-baseHSL.x/(max(0.5, blendHSL.x)))));
	// blend1*baseHSL + blend2*max(baseHSL, blendHSL));
	// (blend1 * baseHSL+ blend2 * blendHSL));
    //   vec3(baseHSL.x, baseHSL.y, blendHSL.z));
}

// Steps 2-7 of the old per-isSky pipeline (exposure -> Purkinje -> bloom accumulate -> white
// balance -> contrast -> CDL -> tonemap -> gamma), run once per active ExposureLayer and blended
// by the caller via the same sequential mix() idiom CdlGradingLayers' own entries already use.
// CDL must run here, before tonemapping and on linear HDR data, same position it held in the old
// single-layer pipeline -- it can't move to after the per-layer blend below since each layer may
// run a different tonemap curve. CdlGradingLayers' depth-ranged entries now apply uniformly
// (every layer runs the same CDL loop) instead of being gated on isSky == 0 the way the old flat
// per-layer CDL fields were.
// In tonemap.frag -> ApplyExposureLayerChain():
vec3 ApplyExposureLayerChain(
	ExposureLayer layer, LayerState state, vec3 ltmCorrectedColor, vec3 bloomColor, bool isSkyPixel, float linearZ
) {
	vec3 result = ltmCorrectedColor;

	// 2. Exposure Application (each layer adapts to its own radiance range)
	if (layer.data.useAutoExposure != 0) {
		float effectiveTarget = computePhysicalTargetLuminance(
			layer.data.targetLuminance,
			state.adaptedLuminance
		);
		float autoExposure = effectiveTarget / max(state.adaptedLuminance, 0.0001);
		autoExposure = clamp(autoExposure, layer.data.minExposure, layer.data.maxExposure);
		result *= autoExposure;
	} else {
		result *= (layer.data.iso / 100.0) * (1.0 / (layer.data.aperture * layer.data.aperture)) * layer.data.exposureTime;
	}

	if (layer.isMain != 0 && !isSkyPixel) {
		float lumaPostExp = dot(result, vec3(0.2126, 0.7152, 0.0722));
		float kneeStart = 0.65;
		if (lumaPostExp > kneeStart) {
			float excess = lumaPostExp - kneeStart;
			float compressed = kneeStart + excess / (1.0 + excess * 0.85);
			result *= compressed / max(lumaPostExp, 0.0001);
		}
	}

	vec3 scotopicTint = isSkyPixel ? vec3(0.15, 0.3, 0.6) : (result * vec3(0.70, 0.80, 0.90));
	result = ApplyPurkinjeShift(result, state.adaptedLuminance, scotopicTint);

	// Accumulate Bloom
	// float activeIntensity = params.intensity > 0.0 ? params.intensity : params.bloomIntensity;
	// result += bloomColor*activeIntensity;
	// result = mix(result, max(result, bloomColor*activeIntensity), activeIntensity);
	// result = mix(result, bloomColor, activeIntensity);

	// vec3 bloomResult = mixOklab(result, bloomColor, clamp(activeIntensity*luma(bloomColor)/luma(result), 0, 1));
	// vec3 bloomResult = result + bloomColor*activeIntensity;
	// vec3 bloomResult = mix(result, max(result, bloomColor*activeIntensity), activeIntensity);
	// vec3 bloomResult = mix(result, bloomColor, activeIntensity);
	// vec3 bloomResult = result+(bloomColor/max(1, luma(bloomColor)))*(result/luma(result))*luma(result);
	// vec3 bloomResult = vibrance(result, luma(bloomColor));
	// vec3 bloomResult = mix(result, bloomColor * (luma(bloomColor) - luma(result)), step(result, bloomColor));
	// vec3 bloomResult = blendOverlay(result, bloomColor);
	// vec3 bloomResult = mixOklab(result, max(result, bloomColor), 0.15);

	// vec3 bloomResult = blendOddColor(result, bloomColor);
	// bloomResult = result + (abs(result - bloomResult));
	// bloomResult = result * (1+abs(result - bloomResult));
	// result = abs(result - bloomResult);
	// result = bloomResult;

	// Accumulate Bloom (luminance-bounded so midtones stay untouched and highlights don't clip)
	float activeIntensity = params.intensity > 0.0 ? params.intensity : params.bloomIntensity;
	if (params.bloomEnabled != 0 && activeIntensity > 0.0) {
		float bloomLuma = dot(bloomColor, vec3(0.2126, 0.7152, 0.0722));
		if (bloomLuma > 1e-5) {
			float conservationAtten = 1.0 / (1.0 + bloomLuma * activeIntensity * 0.5);
			// result = result * conservationAtten + bloomColor * activeIntensity;
			result = mixOklab(result*conservationAtten, max(result*conservationAtten, bloomColor*activeIntensity), 0.45);

		}
	}
	// result = mixOklab(result, max(result, bloomColor), activeIntensity);



	// 3. White Balance
	float activeTemp = layer.data.whiteTemp != 0.0 ? (layer.data.whiteTemp - 6500.0) / 3000.0 : params.temperature;
	float activeTint = layer.data.whiteTint != 0.0 ? layer.data.whiteTint : params.tint;
	result *= calculateWhiteBalanceGain(activeTemp, activeTint);

	// 4. Contrast adjustment
	float contrastVal = params.contrast > 0.0 ? params.contrast : 1.0;
	if (contrastVal != 1.0) {
		result = max(vec3(0.0), (result - vec3(0.18)) * contrastVal + vec3(0.18));
	}

	// 5. ASC CDL Color Grading
	for (int i = 0; i < params.numCdlEntries; ++i) {
		CdlEntry entry = cdlEntries[i];
		if (entry.enabled == 0) continue;

		float cdlWeight = 1.0;
		if (entry.isMain == 0) {
			float dist = abs(linearZ - entry.targetDepth);
			float x = clamp(dist / max(entry.falloffWidth, 0.0001), 0.0, 1.0);
			cdlWeight = pow(1.0 - x, entry.falloffRate);
		}

		if (cdlWeight > 0.0) {
			vec3 graded = pow(max(result * entry.cdlSlope.rgb + entry.cdlOffset.rgb, 0.0), entry.cdlPower.rgb);
			float gradedLuma = dot(graded, vec3(0.2126, 0.7152, 0.0722));
			graded = gradedLuma + entry.cdlSaturation * (graded - gradedLuma);
			result = mix(result, graded, cdlWeight);
		}
	}

	// 6. Tonemapping
	if (layer.data.toneMappingEnabled != 0) {
		int mode = layer.data.toneMapMode;
		if (mode == 5) { // Uchimura
			if (layer.data.autoTuneEnabled != 0) {
				result = uchimuraLuminancePreserving(result, state.autoUchimuraP, state.autoUchimuraA, state.autoUchimuraM, state.autoUchimuraL, state.autoUchimuraC, state.autoUchimuraB);
			} else {
				result = uchimuraLuminancePreserving(result, layer.data.uchimuraP, layer.data.uchimuraA, layer.data.uchimuraM, layer.data.uchimuraL, layer.data.uchimuraC, layer.data.uchimuraB);
			}
		} else {
			result = applyTonemapping(result, mode);
		}
	} else {
		int mode = int(params.toneMapMode);
		if (mode == 5) { // Uchimura
			float P = params.pMax > 0.0 ? params.pMax : 1.0;
			float a = params.pA > 0.0 ? params.pA : 1.0;
			float m = params.pM >= 0.0 ? params.pM : 0.22;
			float l = params.pL >= 0.0 ? params.pL : 0.4;
			float c = params.pC > 0.0 ? params.pC : 1.33;
			float b = params.pB >= 0.0 ? params.pB : 0.0;
			result = uchimuraLuminancePreserving(result, P, a, m, l, c, b);
		} else if (mode != 9) {
			result = applyTonemapping(result, mode);
		}
	}

	// 7. Gamma Correction
	float gammaVal = layer.data.gamma > 0.0 ? layer.data.gamma : 2.2;
	return pow(clamp(result, 0.0, 1.0), vec3(1.0 / gammaVal));
}

// Guided upsample of one LTM pyramid slot's fused result against this layer's own exposure
// ratio -- was inline in main() against one shared pyramid; now called once per active layer
// against that layer's own slot (Main/Sky/Cloud), see main()'s call site comment.
float computeLtmMultiplier(
	uint fusedIndex, uint expMipIndex, vec2 ltmRes, vec2 uv, float guidanceLuma, float emaStdDevLuma
) {
	float momentX = 0.0;
	float momentY = 0.0;
	float momentX2 = 0.0;
	float momentXY = 0.0;
	float weightSum = 0.0;

	vec2 texelSize = 1.0 / ltmRes;

	for (int dy = -1; dy <= 1; dy++) {
		for (int dx = -1; dx <= 1; dx++) {
			vec2 offset = vec2(dx, dy) * texelSize;
			float x = SAMPLE_LINEAR(expMipIndex, uv + offset).y; // mid-exposure lightness
			float y = SAMPLE_LINEAR(fusedIndex, uv + offset).r;  // fused lightness

			float w = exp(-0.5 * float(dx * dx + dy * dy) / (0.7 * 0.7));
			momentX += x * w;
			momentY += y * w;
			momentX2 += x * x * w;
			momentXY += x * y * w;
			weightSum += w;
		}
	}

	momentX /= weightSum;
	momentY /= weightSum;
	momentX2 /= weightSum;
	momentXY /= weightSum;

	float eps = 0.005;
	float A = (momentXY - momentX * momentY) / (max(momentX2 - momentX * momentX, 0.0) + eps);

	// Scale coarse dynamic-range compression with scene spread
	float spreadNorm = clamp((emaStdDevLuma - 0.5) / 2.0, 0.0, 1.0);
	float macroLift = mix(0.06, 0.32, spreadNorm);

	// Taper high-frequency detail gain in dark patches (guidanceLuma is sqrt(ACES),
	// so 0.20 corresponds to ~0.04 post-exposure linear luminance) and cap <= 1.0 to avoid ringing
	float darkDetailFade = smoothstep(0.03, 0.20, guidanceLuma);
	float detailGain = clamp(A * 1.15, 0.0, 1.0) * darkDetailFade;

	float baseLuma = mix(guidanceLuma, momentY, macroLift);
	float localFusedLuma = max(baseLuma + detailGain * (guidanceLuma - momentX), 0.0);

	float finalMultiplier = clamp(localFusedLuma / max(guidanceLuma, 0.0001), 0.55, 1.50);

	float lerpToUnityThreshold = 0.03;
	if (guidanceLuma < lerpToUnityThreshold) {
		float t = guidanceLuma / lerpToUnityThreshold;
		finalMultiplier = mix(1.0, finalMultiplier, t * t);
	}

	return finalMultiplier;
}

void main() {
	vec3 sceneColor = SAMPLE_NEAREST(params.hdrColorIndex, inUV).rgb;
	vec3 bloomColor = vec3(0.0);
	if (params.bloomEnabled != 0 && params.bloomBlurIndex > 0u) {
		bloomColor = SAMPLE_LINEAR(params.bloomBlurIndex, inUV).rgb;
	}

	float rawDepth = 0.0;
	if (params.depthTextureIndex > 0u) {
		rawDepth = SAMPLE_NEAREST(params.depthTextureIndex, inUV).r;
	}
	bool  isSkyPixel = rawDepth <= 0.0;
	float linearZ = linearizeDepth(rawDepth, getNearPlane(), getFarPlane());

	vec3  cloudTransmittance = SAMPLE_LINEAR(params.cloudTransmittanceIndex, inUV).rgb;
	float avgCloudTransmittance = (cloudTransmittance.r + cloudTransmittance.g + cloudTransmittance.b) / 3.0;
	float cloudWeight = clamp(1.0 - avgCloudTransmittance, 0.0, 1.0);

	// 1. Guided Upsampling for LTM. Each layer now has its own pyramid slot (Main/Sky/Cloud,
	// bloom_downsample.comp) instead of one shared one -- a long horizon's/cloud edge's box-
	// filter neighborhood used to pull a layer's guidance exposure toward whichever other layer
	// shared the pyramid (the "more sky in frame brightens the ground" bug). Each active layer
	// computes its own multiplier against its own slot, blended across layers by weight, same
	// per-pixel idiom every other per-layer value in this shader already uses.
	// 1. Guided Upsampling for LTM
	// Resolve global Main adapted luminance first so all layers share a coherent baseline
	// 1. Guided Upsampling for LTM (aligned back-to-front with bloom_downsample.comp)
// 1. Guided Upsampling for LTM (bottom-up: Main base first, then overlays 0 .. N-1)
	vec3 ltmCorrectedColor = sceneColor;
	if (params.ltmRes.x > 0.0 && params.ltmRes.y > 0.0) {
		float blendedMultiplier = 1.0;
		bool  anyLtmForGuidance = false;

		for (int mainValue = 1; mainValue >= 0; --mainValue)
		for (int i = 0; i < numExposureLayers; ++i) {
			ExposureLayer layer = layers[i];
			if (layer.isMain != mainValue) continue;

			float weight = exposureLayerWeight(layer, linearZ, isSkyPixel, cloudWeight);
			if (weight <= 0.0) continue;

			float layerMultiplier = 1.0;
			if (layer.data.ltmEnabled != 0) {
				uint fusedIdx  = (layer.isCloud != 0) ? params.ltmFusedCloudIndex  : ((layer.isSky != 0) ? params.ltmFusedSkyIndex  : params.ltmFusedIndex);
				uint expMipIdx = (layer.isCloud != 0) ? params.ltmExpMipCloudIndex : ((layer.isSky != 0) ? params.ltmExpMipSkyIndex : params.ltmExpMipIndex);
				if (fusedIdx != 0u && expMipIdx != 0u) {
					float effectiveTarget = computePhysicalTargetLuminance(
						layer.data.targetLuminance,
						states[i].adaptedLuminance
					);
					float layerAutoExp = clamp(
						effectiveTarget / max(states[i].adaptedLuminance, 0.0001),
						layer.data.minExposure,
						layer.data.maxExposure
					);
					vec3 currentAces = aces(sceneColor * layerAutoExp);
					float guidanceLuma = sqrt(max(dot(currentAces, vec3(0.2126, 0.7152, 0.0722)), 0.0));

					layerMultiplier = computeLtmMultiplier(
						fusedIdx, expMipIdx, params.ltmRes, inUV, guidanceLuma, states[i].emaStdDevLuma
					);
					anyLtmForGuidance = true;
				}
			}

			blendedMultiplier = mix(blendedMultiplier, layerMultiplier, weight);
		}

		if (anyLtmForGuidance) {
			ltmCorrectedColor *= blendedMultiplier;
		}
	}

	// 2-7. Per-layer post-processing chain (bottom-up: Main base first, then overlays 0 .. N-1)
	vec3 result = ltmCorrectedColor;
	bool anyLayerApplied = false;

	for (int mainValue = 1; mainValue >= 0; --mainValue)
	for (int i = 0; i < numExposureLayers; ++i) {
		ExposureLayer layer = layers[i];
		if (layer.isMain != mainValue) continue;

		float weight = exposureLayerWeight(layer, linearZ, isSkyPixel, cloudWeight);
		if (weight <= 0.0) continue;

		vec3 layerResult = ApplyExposureLayerChain(layer, states[i], ltmCorrectedColor, bloomColor, isSkyPixel, linearZ);
		result = anyLayerApplied ? mix(result, layerResult, weight) : layerResult;
		anyLayerApplied = true;
	}

	outColor = vec4(clamp(result, 0.0, 1.0), 1.0);
}
