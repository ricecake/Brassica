#ifndef HELPERS_CLOUD_DENSITY_GLSL
#define HELPERS_CLOUD_DENSITY_GLSL

#include "bindless.glsl"
#include "common.glsl"
#include "atmosphere/common.glsl"
#include "helpers/constants.glsl"

// Cloud band bounds (world Y, metres) -- shared so every consumer (cloud raymarch's shell
// intersection, the volumetric fog march's precipitation containment, the cloud/fog composite's
// camera-vs-cloud-layer order test) agrees on the same band instead of each hardcoding its own
// copy of 5000.0/15000.0.
#define CLOUD_LAYER_BOTTOM 5000.0
#define CLOUD_LAYER_THICKNESS 15000.0
#define CLOUD_LAYER_TOP (CLOUD_LAYER_BOTTOM + CLOUD_LAYER_THICKNESS)

// Normalized [0,1] fraction through the cloud band, curved for planet horizon drop-off the same
// way every other curved-world consumer is (terrain.mesh/foliage.mesh/particle.mesh/
// deferred.frag/terrain.glsl's terrainDropOff).
float heightFraction(vec3 worldPos, vec2 camXZ) {
	vec2  dXZ = worldPos.xz - camXZ;
	float dy  = worldPos.y;
	float num = dot(dXZ, dXZ) + dy * (dy + 2.0 * FAKE_PLANET_RADIUS);
	float r   = sqrt(max(0.0, FAKE_PLANET_RADIUS * FAKE_PLANET_RADIUS + num));
	float alt = num / (r + FAKE_PLANET_RADIUS);
	return (alt - CLOUD_LAYER_BOTTOM) / CLOUD_LAYER_THICKNESS;
}

float heightFraction(vec3 worldPos, float distFromCam) {
	return heightFraction(worldPos, getCameraPos().xz); // transitional fallback
}

float smoothMaxZeroSafe(float a, float b, float k) {
	if (a <= 0.0) return max(b, 0.0);
	if (b <= 0.0) return a;
	float h = clamp(0.5 + 0.5 * (b - a) / max(k, 1e-4), 0.0, 1.0);
	return mix(a, b, h) + k * h * (1.0 - h);
}

// Asymmetric continuous profile on [hBase, hTop] without a flat box plateau.
// `bottomFade` controls condensation-base sharpness; `topPower` controls upper taper.
float evalCloudDeck(float h, float hBase, float hTop, float bottomFade, float topPower) {
	float t = clamp((h - hBase) / max(hTop - hBase, 1e-4), 0.0, 1.0);
	float bottom = smoothstep(0.0, max(bottomFade, 1e-3), t);
	float top = pow(max(1.0 - t, 0.0), max(topPower, 0.15));
	return bottom * top;
}

// Computes both the vertical density gradient and the cloud's normalized local height `outLocalT`
// [0,1] within its active deck so coverage erosion and anvil spreading track the cloud's own top
// rather than hardcoded shell heights.
float evalHeightProfile(
	float hFrac,
	float cloudType,
	float moisture,
	float altitudeOffset,
	out float outLocalT
) {
	// Regime weights across cloudType [0..1]:
	//   0.00..0.30 -> high cirrus / cirrostratus (detached upper deck)
	//   0.25..0.55 -> mid altostratus / altocumulus (detached mid deck)
	//   0.50..1.00 -> boundary-layer cumulus -> deep cumulonimbus (moisture-driven depth)
	float wHigh = 1.0 - smoothstep(0.15, 0.40, cloudType);
	float wMid  = smoothstep(0.15, 0.35, cloudType) * (1.0 - smoothstep(0.45, 0.65, cloudType));
	float wConv = smoothstep(0.45, 0.65, cloudType);

	float deepConv = smoothstep(0.65, 1.0, cloudType) * smoothstep(0.40, 0.90, moisture);

	// Primary deck bounds in normalized shell space [0..1] (5 km .. 20 km)
	float highBase = 0.62, highTop = 0.84;
	float midBase  = 0.26, midTop  = 0.48;
	float convBase = mix(0.06, 0.02, deepConv);
	float convTop  = mix(0.32, 0.92, clamp(0.35 * wConv + 0.65 * deepConv, 0.0, 1.0));

	float hBase = highBase * wHigh + midBase * wMid + convBase * wConv;
	float hTop  = highTop  * wHigh + midTop  * wMid + convTop  * wConv;

	// Optional external deck shift (e.g. from a 4th weather channel or macro noise in [-1..1])
	float shift = altitudeOffset * 0.15 * (1.0 - deepConv);
	hBase = clamp(hBase + shift, 0.01, 0.82);
	hTop  = clamp(max(hTop + shift, hBase + 0.10), 0.12, 0.98);

	float bottomFade = 0.35 * wHigh + 0.22 * wMid + 0.08 * wConv;
	float topPower   = 1.80 * wHigh + 1.30 * wMid + mix(1.25, 0.45, deepConv) * wConv;

	float primary = evalCloudDeck(hFrac, hBase, hTop, bottomFade, topPower);
	outLocalT = clamp((hFrac - hBase) / max(hTop - hBase, 1e-4), 0.0, 1.0);

	// Secondary high-altitude cirrus / anvil veil for multi-story skies when upper moisture is high
	float upperVeilWeight = smoothstep(0.45, 0.90, moisture) * mix(0.25, 0.60, wConv);
	float upperVeil = upperVeilWeight * evalCloudDeck(hFrac, 0.70, 0.89, 0.30, 1.60);

	if (upperVeil > primary) {
		outLocalT = clamp((hFrac - 0.70) / 0.19, 0.0, 1.0);
	}

	return smoothMaxZeroSafe(primary, upperVeil, 0.06);
}

// Preserves the original 2-argument signature if called directly elsewhere.
float GetDensityHeightGradientForPoint(float heightFraction, float cloudType) {
	float localT;
	return evalHeightProfile(heightFraction, cloudType, 0.5, 0.0, localT);
}

// Samples the shared detail volume (CloudDetailVolume, period CLOUD_VOLUME_PERIOD) at a world
// position, gated to the cloud band on Y via the same heightFraction() every caller uses.
// cloud_shadow_gen.comp used to sample this with a raw worldPos.y/PERIOD wrap instead, putting
// the shadow pass's shapes a different slice of the noise than what's actually rendered.
float sampleCloudVolumeAtHeight(vec3 advectedPos, float uv_y, float distFromCam, uint volumeIndex) {
	if (uv_y < 0.0 || uv_y > 1.0) return 0.0;
	vec3 uvw = fract(advectedPos / CLOUD_VOLUME_PERIOD);
	uvw.y = clamp(uv_y, 0.0, 1.0);
	float volumeLod = clamp(log2(max(1.0, distFromCam / 5000.0)), 0.0, 3.0);
	return SAMPLE_3D_LINEAR_LOD(volumeIndex, uvw, volumeLod).r;
}

float sampleCloudVolume(vec3 worldPos, float distFromCam, uint volumeIndex) {
	return sampleCloudVolumeAtHeight(worldPos, heightFraction(worldPos, distFromCam), distFromCam, volumeIndex);
}

// Wind-driven advection speed for cloud sampling (m/s, XZ plane) -- CloudLightingManager's
// cloudFlowSpeed/Direction/HeightScale sliders. `h` is normalized height-in-cloud-band [0,1];
// higher clouds shear ahead of/behind lower ones.
vec3 getCloudAdvectionSpeed(float h) {
	vec2  flowDir = vec2(cos(u_cloudFlowDirection), sin(u_cloudFlowDirection));
	float shear = 1.0 - (h * h) * u_cloudFlowHeightScale;
	return vec3(flowDir.x, 0.0, flowDir.y) * u_cloudFlowSpeed * shear * 10.0;
}

// Shapes a raw 3D-noise sample into final cloud density at a point, given its weather context.
// Shared by cloud_raymarch.comp and cloud_shadow_gen.comp so the shadow pass renders the same
// cloud shapes it's supposed to be casting a shadow for (ported from boidish's
// calculateCloudDensity).
// Full-control overload: `altitudeOffset` in [-1, 1] shifts non-deep decks vertically.
float cloudShapeDensity(
	float baseNoise,
	float hFrac,
	float coverage,
	float cloudType,
	float moisture,
	float altitudeOffset
) {
	float convectiveWeight = smoothstep(0.45, 0.75, cloudType);

	// Perturb hFrac slightly with the shared 3D base noise so bases and tops undulate instead of
	// slicing along flat horizontal planes; convective LCL bases stay flatter than stratiform.
	float warpAmp = mix(0.065, 0.025, convectiveWeight);
	float hWarped = hFrac + (baseNoise - 0.5) * warpAmp;

	float localT;
	float heightGradient = evalHeightProfile(hWarped, cloudType, moisture, altitudeOffset, localT);
	if (heightGradient <= 0.0) return 0.0;

	// Taper coverage upward through the deck so columns narrow into domes/turrets instead of
	// straight-walled cylinders.
	float verticalTaper = mix(1.0, 0.50, smoothstep(0.20, 0.85, localT));
	float shapedCoverage = coverage * verticalTaper;

	// Fixed anvil spreading: flare coverage outward near the top of deep convective towers
	// rather than raising the erosion threshold.
	float deepConv = smoothstep(0.65, 1.0, cloudType) * smoothstep(0.45, 0.85, moisture);
	float anvilMask = deepConv * smoothstep(0.72, 0.90, localT);
	shapedCoverage = mix(shapedCoverage, max(shapedCoverage, sqrt(clamp(coverage, 0.0, 1.0))), anvilMask * 0.80);

	float coverageThreshold = 1.0 - clamp(shapedCoverage, 0.0, 1.0);
	float shapedNoise = remapClamp(baseNoise * heightGradient, coverageThreshold, 1.0, 0.0, 1.0);

	// Tie optical extinction strength to moisture: thin translucent wisps when dry, dense cores when wet.
	float densityScale = mix(0.35, 1.75, moisture);
	return shapedNoise * densityScale;
}

// Drop-in replacement matching your existing 5-argument call sites in raymarch and shadow passes.
float cloudShapeDensity(float baseNoise, float hFrac, float coverage, float cloudType, float moisture) {
	return cloudShapeDensity(baseNoise, hFrac, coverage, cloudType, moisture, 0.0);
}


// Per-channel extinction coefficient at a point, given its weather context and the artist
// cloudExtinctionColor/Scale sliders (CloudLightingManager). Shared so the shadow pass darkens/
// lightens in step with those sliders instead of using its own independent, hardcoded values.
vec3 cloudExtinctionCoefficient(float hFrac, float cloudType, float moisture) {
	float typeFactor = mix(1.2, 0.7, clamp(cloudType, 0.0, 1.0));
	float bottomMoistureProfile = clamp(1.0 - smoothstep(0.0, 0.85, hFrac), 0.1, 1.0);
	bottomMoistureProfile *= bottomMoistureProfile;
	float baseExtinction = max(
		0.0, (0.005 + 0.02 * moisture) * typeFactor * (0.6 + 0.8 * bottomMoistureProfile)
	);
	// Achromatic Mie extinction so thick clouds stay neutral instead of collapsing red -> black
	float extLuma = dot(u_cloudExtinctionColor, vec3(0.2126, 0.7152, 0.0722));
	return vec3(baseExtinction * extLuma * u_cloudExtinctionScale);
}


// Computes horizontal streamline-wrapping displacement around very tall mountains (>2600m)
// so 3D cloud volumes curve around peaks rather than slicing straight through rock walls.
vec3 warpCloudSamplePosAroundTerrain(
	vec3  worldPos,
	float terrainHeight, // curved world Y of terrain directly below worldPos
	vec3  terrainNormal
) {
	float hMeters = max(0.0, terrainHeight);
	float tallPeakFactor = smoothstep(2600.0, 4200.0, hMeters);
	if (tallPeakFactor <= 1e-4) {
		return worldPos;
	}

	vec2  uphillXZ = -terrainNormal.xz;
	float slopeMag = length(uphillXZ);
	if (slopeMag <= 1e-4) {
		return worldPos;
	}

	vec2 flowDir   = vec2(cos(u_cloudFlowDirection), sin(u_cloudFlowDirection));
	vec2 uphillDir = uphillXZ / slopeMag;
	vec2 contourL  = vec2(-uphillDir.y, uphillDir.x);

	float splitSide   = clamp(dot(flowDir, contourL) / 0.25, -1.0, 1.0);
	float clearance   = max(0.0, worldPos.y - terrainHeight);
	float heightDecay = exp(-clearance / 3500.0);
	float wrapAmp     = 2800.0 * tallPeakFactor * smoothstep(0.06, 0.38, slopeMag) * heightDecay;

	// Subtract offset to advect noise coordinates along deflected streamlines around the peak
	vec2 offsetXZ = contourL * splitSide * wrapAmp;
	return vec3(worldPos.x - offsetXZ.x, worldPos.y, worldPos.z - offsetXZ.y);
}

// Samples the 3D cloud detail volume with streamline wrapping around tall peaks.
float sampleCloudVolumeTerrain(
	vec3  worldPos,
	float distFromCam,
	uint  volumeIndex,
	float terrainHeight,
	vec3  terrainNormal
) {
	vec3 warpedPos = warpCloudSamplePosAroundTerrain(worldPos, terrainHeight, terrainNormal);
	return sampleCloudVolume(warpedPos, distFromCam, volumeIndex);
}

// Computes normalized altitudeOffset [-1, 1] that lifts cloud decks over hills & lower mountains.
float computeOrographicAltitudeOffset(float terrainHeight, vec3 terrainNormal) {
	float hMeters = max(0.0, terrainHeight);
	// Strongest uplift over hills & lower mountains (150m..2800m); fades as tall peaks block flow
	float overHillFactor = smoothstep(150.0, 1200.0, hMeters) * (1.0 - smoothstep(2600.0, 4200.0, hMeters));
	if (overHillFactor <= 1e-4) {
		return 0.0;
	}

	vec2  flowDir   = vec2(cos(u_cloudFlowDirection), sin(u_cloudFlowDirection));
	vec2  uphillXZ  = -terrainNormal.xz;
	float upslope   = max(0.0, dot(flowDir, uphillXZ));

	float liftMeters = hMeters * mix(0.25, 0.65, overHillFactor) + upslope * 950.0 * overHillFactor;
	// evalHeightProfile scales altitudeOffset by 0.15 * CLOUD_LAYER_THICKNESS (2250m)
	return clamp(liftMeters / (0.15 * CLOUD_LAYER_THICKNESS), 0.0, 1.0);
}

// Terrain-aware cloud density: lifts decks over hills/low mountains, banks clouds on windward
// flanks of tall peaks, clears leeward rain shadows, and prevents hard rock-clipping seams.
float cloudShapeDensityTerrain(
	float baseNoise,
	float hFrac,
	float coverage,
	float cloudType,
	float moisture,
	float worldY,        // curved world Y of sample point
	float terrainHeight, // curved world Y of terrain directly below sample point
	vec3  terrainNormal
) {
	float clearance = worldY - terrainHeight;
	if (clearance <= 25.0) {
		return 0.0;
	}

	vec2  flowDir  = vec2(cos(u_cloudFlowDirection), sin(u_cloudFlowDirection));
	vec2  uphillXZ = -terrainNormal.xz;
	float upslope  = dot(flowDir, uphillXZ); // > 0 windward, < 0 leeward

	// 1. Lift cloud base/top over hills and lower mountains
	float orthoOffset = computeOrographicAltitudeOffset(terrainHeight, terrainNormal);

	// 2. Windward flank banking vs. leeward Foehn dissipation on mountain slopes
	float mountainPresence = smoothstep(900.0, 3200.0, max(0.0, terrainHeight));
	float proximityMask    = exp(-max(0.0, clearance) / 2200.0) * mountainPresence;
	float windwardBank     = smoothstep(0.02, 0.35, upslope) * proximityMask * 0.22;
	float leewardClear     = smoothstep(-0.02, -0.35, upslope) * proximityMask * 0.35;
	float adjCoverage      = clamp(coverage + windwardBank - leewardClear, 0.0, 1.0);

	float density = cloudShapeDensity(baseNoise, hFrac, adjCoverage, cloudType, moisture, orthoOffset);

	// 3. Smooth boundary-layer fade just above rock surfaces so clouds hug peaks cleanly
	float surfaceClearance = smoothstep(25.0, 380.0, clearance);
	return density * surfaceClearance;
}

#endif // HELPERS_CLOUD_DENSITY_GLSL
