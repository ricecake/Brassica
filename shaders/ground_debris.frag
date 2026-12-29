#version 460
#include "bindless.glsl"
#include "common.glsl"
#include "terrain.glsl"
#include "helpers/wind.glsl"

layout(location = 0) in vec3  inWorldPos;
layout(location = 1) in vec3  inNormal;
layout(location = 2) in vec2  inUV;
layout(location = 3) in float inHeightFactor;
layout(location = 4) in vec3  inSnowWaterElev; // x = effSnow, y = localWaterLevel, z = un-dropped terrainH

layout(push_constant) uniform GroundDebrisPushConstants {
	uvec4 gridParams;
	vec4  cameraPos;
	uint  clipmapIndex;
	uint  minMaxIndex;
	float maxGroundDistance;
	float tileSize;
	float heightOffset;
	float time;
	uint  terrainBiomeIndex;
	uint  weatherStorageIdx;
	uint  climateBiomeIndex;
	uint  effectStateIndex;
} push;

layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outAlbedo;
layout(location = 3) out vec4 outMaterial;

mat2 rot2D(float a) {
	float s = sin(a), c = cos(a);
	return mat2(c, -s, s, c);
}

// Evaluates crisscrossed, curved thatch/grass blades in a 3x3 neighborhood
float evaluateGrassMatLayer(vec2 pRotated, float scale, float density, out float bladeTone, out vec2 bladeGrad) {
	vec2 grid = pRotated * scale;
	vec2 cell = floor(grid);
	vec2 fracP = fract(grid) - 0.5;

	// Screen-space size of one pixel in cell units
	float pixelWidth = length(fwidth(grid));

	float bestCover = 0.0;
	bladeTone = 0.5;
	bladeGrad = vec2(0.0);

	for (int dy = -1; dy <= 1; ++dy) {
		for (int dx = -1; dx <= 1; ++dx) {
			vec2 neighbor = vec2(float(dx), float(dy));
			vec2 cID = cell + neighbor;
			vec2 h1 = hash(cID * 23.71 + vec2(4.1, 8.9));
			vec2 h2 = hash(cID * 59.13 + vec2(7.7, 2.3));

			if (h1.x > density) continue;

			vec2 center = (h2 - 0.5) * 0.85;
			float angle = h1.y * 6.2831853;
			vec2 dir = vec2(cos(angle), sin(angle));
			vec2 perp = vec2(-dir.y, dir.x);

			float halfLen = mix(0.28, 0.58, h2.x);
			float bend = (fract(h1.x * 13.7) - 0.5) * 0.18;
			vec2 p0 = center - dir * halfLen;
			vec2 p1 = center + dir * halfLen;
			vec2 mid = center + perp * bend;

			vec2 rel = fracP - neighbor;
			float d = min(sdLine(rel, p0, mid), sdLine(rel, mid, p1));
			float rawWidth = mix(0.035, 0.075, h2.y);
			float effWidth = max(rawWidth, pixelWidth);

			// Energy-conserving coverage when sub-pixel
			float cover = smoothstep(effWidth, effWidth * 0.25, d) * clamp(rawWidth / effWidth, 0.35, 1.0);
			if (cover > bestCover) {
				bestCover = cover;
				bladeTone = fract(h1.y * 7.3 + h2.x);
				float side = sign(dot(rel - mid, perp));
				bladeGrad = perp * side * cover;
			}
		}
	}
	return bestCover;
}

// Helper to evaluate a seashell / bivalve shell near water shorelines
float evaluateShellShape(vec2 uv, vec2 cellID, out float shellRidge, out float shellTint) {
	vec2 h1 = hash(cellID * 29.41 + vec2(7.3, 1.8));
	vec2 h2 = hash(cellID * 61.17 + vec2(3.5, 8.2));
	vec2 h3 = hash(cellID * 83.29 + vec2(4.1, 9.6));

	shellTint = h1.y;

	// Center jitter in cell
	vec2 center = (h1 - 0.5) * 0.7;
	vec2 diff = uv - center;

	// Orientation
	float angle = h2.x * 6.2831853;
	float s = sin(angle);
	float c = cos(angle);
	mat2  rot = mat2(c, -s, s, c);
	vec2  localP = rot * diff;

	// Fan-shaped seashell: wider top, tapering hinge base
	float r = length(localP);
	float theta = atan(localP.y, localP.x);
	float fan = mix(0.12, 0.24, h2.y) * (0.8 + 0.3 * cos(theta));

	// Concentric and radial growth ridges
	shellRidge = sin(r * 45.0 + h3.x * 6.28) * 0.5 + 0.5;
	float radialRidges = cos(theta * 7.0) * 0.5 + 0.5;
	shellRidge = mix(shellRidge, radialRidges, 0.4);

	return r / max(0.01, fan);
}

// Helper to evaluate small pebbles / stones in sandy / rocky terrain
float evaluatePebbleShape(vec2 uv, vec2 cellID, out float stoneRoundness) {
	vec2 h1 = hash(cellID * 37.19 + vec2(4.8, 6.2));
	vec2 h2 = hash(cellID * 71.53 + vec2(2.1, 5.7));

	vec2 center = (h1 - 0.5) * 0.75;
	vec2 diff = uv - center;

	float angle = h2.x * 6.2831853;
	float s = sin(angle);
	float c = cos(angle);
	mat2  rot = mat2(c, -s, s, c);
	vec2  localP = rot * diff;

	// Ellipsoidal pebble with irregular facets
	float aspect = mix(0.65, 0.95, h2.y);
	vec2 scaled = localP / vec2(1.0, aspect);
	float d = length(scaled);

	float radius = mix(0.08, 0.20, h1.y);
	stoneRoundness = h2.y;
	return d / max(0.01, radius);
}

// Helper to evaluate a stick / twig segment in a 2D tile cell with chaotic spatial jitter and orientation
float evaluateStickSegment(vec2 uv, vec2 cellID, out float stickWidth) {
	vec2  h1 = hash(cellID * 17.13 + vec2(1.2, 5.7));
	vec2  h2 = hash(cellID * 31.81 + vec2(8.4, 2.1));
	vec2  h3 = hash(cellID * 53.47 + vec2(4.9, 9.3));

	// Chaotic orientation angle in [0, 2PI] with local rotational jitter
	float angle = (h1.x * 6.2831853) + (h3.x - 0.5) * 1.5;
	float len = mix(0.25, 0.65, h1.y);
	vec2  dir = vec2(cos(angle), sin(angle));

	// Chaotic center translation offset across the cell [-0.65, 0.65] to thoroughly break grid alignment
	vec2  center = (h2 - 0.5) * 0.75;
	vec2  p0 = center - dir * (len * 0.5);
	vec2  p1 = center + dir * (len * 0.5);

	// Add slight curvature / crook to the stick segment for realism
	vec2  mid = center + vec2(-dir.y, dir.x) * ((h3.y - 0.5) * 0.08);
	stickWidth = mix(0.015, 0.038, h2.y);

	float d0 = sdLine(uv, p0, mid);
	float d1 = sdLine(uv, mid, p1);
	return min(d0, d1);
}

// Helper to evaluate fallen leaves with chaotic orientation, curling, and position jitter
float evaluateLeafShape(vec2 uv, vec2 cellID, out float leafHue) {
	vec2  h1 = hash(cellID * 43.17 + vec2(9.1, 3.4));
	vec2  h2 = hash(cellID * 57.29 + vec2(4.7, 7.8));
	vec2  h3 = hash(cellID * 79.63 + vec2(2.5, 6.1));

	leafHue = fract(h1.y + h3.x * 0.3);

	// Substantial chaotic positional jitter across cell
	vec2 center = (h1 - 0.5) * 0.8;
	vec2 diff = uv - center;

	// Fully chaotic rotation angle in [0, 2PI]
	float angle = (h2.x * 6.2831853) + (h3.y * 3.14159);
	float s = sin(angle);
	float c = cos(angle);
	mat2  rot = mat2(c, -s, s, c);
	vec2  localP = rot * diff;

	// Slight leaf curvature / bending
	localP.y += (localP.x * localP.x) * (h3.x - 0.5) * 1.8;

	// Varied leaf aspect ratio and length
	float leafSize = mix(0.09, 0.22, h2.y);
	float leafAspect = mix(0.35, 0.60, h3.y);
	vec2  scaled = localP / vec2(leafSize, leafSize * leafAspect);
	float dist = length(scaled);
	return dist;
}

void main() {
	float effSnow = clamp(inSnowWaterElev.x, 0.0, 1.0);

	// Fixed inverted altitude multiply: fades cleanly to 0 at max altitude, and extends range with snow
	float fadeStart    = mix(25.0, 62.0, effSnow);
	float fadeEnd      = mix(35.0, 92.0, effSnow);
	float distToCam    = length(inWorldPos.xz - getCameraPos().xz);
	float distanceFade = (1.0 - smoothstep(fadeStart, fadeEnd, distToCam)) * inHeightFactor;
	if (distanceFade <= 0.001) {
		discard;
	}

	vec2 p = inWorldPos.xz;
	vec2 warp = vec2(
		dot_noise_fbm(vec3(p * 0.4, 0.5), 2, 0.0),
		dot_noise_fbm(vec3(p * 0.4 + vec2(5.2, 1.3), 1.7), 2, 2.0)
	) * 0.35 + vec2(
		dot_noise_fbm(vec3(p * 1.85 + vec2(9.1, 2.7), 0.8), 2, 1.0),
		dot_noise_fbm(vec3(p * 1.85 + vec2(3.4, 7.9), 2.3), 2, 3.0)
	) * 0.14;
	vec2 warpedP = p + warp;

	// Sample true climate state (fixes old bug that read precipRate as temp & aerosol as severity)
	ClimateState climate = sampleClimateStateOrganic(
		push.weatherStorageIdx,
		push.climateBiomeIndex,
		push.effectStateIndex,
		p
	);
	float temp          = 0.5;
	float moisture      = 0.5;
	float severity      = 0.0;
	float waterLevel    = inSnowWaterElev.y;
	float substrateSand = 0.0;
	vec3  biomeBaseTint = vec3(0.14, 0.22, 0.08);

	if (climate.hasClimate) {
		temp     = clamp((climate.tempC + 20.0) / 55.0, 0.0, 1.0);
		moisture = climate.airMoisture;
		severity = clamp(max(climate.stormFront, climate.lightningPropensity), 0.0, 1.0);
		float precipType = (temp < 0.25) ? 1.0 : ((temp < 0.35) ? 0.5 : 0.0);
		WhittakerBiomeBlend wb = evaluateWhittakerBiomeBlend(temp, moisture, severity, precipType);
		biomeBaseTint = evalCosinePalette(wb.palA, wb.palB, wb.palC, wb.palD, 0.45);
	}

	if (push.terrainBiomeIndex > 0u && push.terrainBiomeIndex != 0xFFFFFFFFu) {
		vec4 biomeData = sampleTerrainBiome(push.terrainBiomeIndex, p, 0u, push.gridParams.w);
		waterLevel     = biomeData.g;
		substrateSand  = biomeData.a;
	}

	float validSand = (substrateSand < 0.99) ? substrateSand : 0.0;
	float sandMask  = 1.0 - smoothstep(0.35, 0.65, validSand);

	// Use un-dropped terrain height against un-dropped waterLevel
	float heightAboveWater = inSnowWaterElev.z - waterLevel;
	bool  nearWater        = (heightAboveWater >= -0.2 && heightAboveWater <= 4.0);
	float waterMask        = (abs(waterLevel) > 1e-4) ? smoothstep(0.2, 2.0, heightAboveWater) : 1.0;
	bool  isSandy          = (substrateSand > 0.45) || (nearWater && heightAboveWater <= 2.5);
	float slopeMask        = smoothstep(0.55, 0.85, inNormal.y);
	float climateMask      = smoothstep(0.16, 0.32, temp) * smoothstep(0.22, 0.62, moisture);
	float vegDensity       = slopeMask * sandMask * waterMask * climateMask;

	float clusterNoise = dot_noise_fbm(vec3(warpedP * 0.12, 0.0), 2, 0.0) * 0.6
	                   + dot_noise_fbm(vec3(warpedP * 0.35, 1.5), 2, 1.0) * 0.4;
	float clusterFloor = mix(0.05, -0.32, vegDensity);
	float clusterMask  = smoothstep(clusterFloor, clusterFloor + 0.42, clusterNoise);

	// Keep ground continuous once snow starts filling between bare patches
	bool continuousSnow = (effSnow > 0.08);
	if (!continuousSnow && clusterMask <= 0.05) {
		discard;
	}

	// 1. Sticks / Twigs
	float stickScale = 3.2;
	vec2  stickGrid  = warpedP * stickScale;
	vec2  stickCell  = floor(stickGrid);
	vec2  stickFrac  = fract(stickGrid) - 0.5;
	float minStickDist     = 100.0;
	float activeStickWidth = 0.02;
	for (int dy = -1; dy <= 1; ++dy) {
		for (int dx = -1; dx <= 1; ++dx) {
			vec2  neighbor = vec2(float(dx), float(dy));
			float w;
			float d = evaluateStickSegment(stickFrac - neighbor, stickCell + neighbor, w);
			if (d < minStickDist) {
				minStickDist     = d;
				activeStickWidth = w;
			}
		}
	}
	bool  isStick   = minStickDist < activeStickWidth;
	float stickEdge = smoothstep(activeStickWidth, activeStickWidth * 0.7, minStickDist);

	// 2. Fallen Leaves
	float leafScale   = 4.8;
	vec2  leafGrid    = (warpedP + vec2(17.3, 31.9)) * leafScale;
	vec2  leafCell    = floor(leafGrid);
	vec2  leafFrac    = fract(leafGrid) - 0.5;
	float minLeafDist = 100.0;
	float chosenHue   = 0.0;
	for (int dy = -1; dy <= 1; ++dy) {
		for (int dx = -1; dx <= 1; ++dx) {
			vec2  neighbor = vec2(float(dx), float(dy));
			float hue;
			float d = evaluateLeafShape(leafFrac - neighbor, leafCell + neighbor, hue);
			if (d < minLeafDist) {
				minLeafDist = d;
				chosenHue   = hue;
			}
		}
	}
	bool  isLeaf   = minLeafDist < 1.0;
	float leafEdge = smoothstep(1.0, 0.78, minLeafDist);

	// 3. Brush
	float brushScale  = 11.0;
	vec2  brushGrid   = (warpedP + vec2(43.7, 8.2)) * brushScale;
	vec2  brushCell   = floor(brushGrid);
	vec2  brushFrac   = fract(brushGrid) - 0.5;
	vec2  hBrush      = hash(brushCell * 73.11 + vec2(3.3, 1.9));
	float brushDist   = length(brushFrac - (hBrush - 0.5) * 0.7);
	bool  isBrush     = (hBrush.x > 0.62) && (brushDist < mix(0.12, 0.32, hBrush.y));

	// 4. Seashells near shorelines
	float shellScale    = 6.0;
	vec2  shellGrid     = (warpedP + vec2(64.1, 19.4)) * shellScale;
	vec2  shellCell     = floor(shellGrid);
	vec2  shellFrac     = fract(shellGrid) - 0.5;
	float minShellDist  = 100.0;
	float chosenRidge   = 0.0;
	float chosenTint    = 0.0;
	if (nearWater) {
		for (int dy = -1; dy <= 1; ++dy) {
			for (int dx = -1; dx <= 1; ++dx) {
				vec2  neighbor = vec2(float(dx), float(dy));
				float ridge, tint;
				float d = evaluateShellShape(shellFrac - neighbor, shellCell + neighbor, ridge, tint);
				if (d < minShellDist) {
					minShellDist = d;
					chosenRidge  = ridge;
					chosenTint   = tint;
				}
			}
		}
	}
	bool  isShell   = nearWater && (minShellDist < 1.0);
	float shellEdge = smoothstep(1.0, 0.82, minShellDist);

	// 5. Pebbles in sandy/beach/gravel areas
	float pebbleScale    = 5.2;
	vec2  pebbleGrid     = (warpedP + vec2(88.3, 47.9)) * pebbleScale;
	vec2  pebbleCell     = floor(pebbleGrid);
	vec2  pebbleFrac     = fract(pebbleGrid) - 0.5;
	float minPebbleDist  = 100.0;
	float stoneRoundness = 0.5;
	if (isSandy) {
		for (int dy = -1; dy <= 1; ++dy) {
			for (int dx = -1; dx <= 1; ++dx) {
				vec2  neighbor = vec2(float(dx), float(dy));
				float roundness;
				float d = evaluatePebbleShape(pebbleFrac - neighbor, pebbleCell + neighbor, roundness);
				if (d < minPebbleDist) {
					minPebbleDist  = d;
					stoneRoundness = roundness;
				}
			}
		}
	}
	bool  isPebble   = isSandy && (minPebbleDist < 1.0);
	float pebbleEdge = smoothstep(1.0, 0.75, minPebbleDist);

	// 6. Humus / thatch underlayer
	float toneA, toneB;
	vec2  gradA, gradB;
	float matDensity    = mix(0.15, 0.88, vegDensity);
	float matA          = evaluateGrassMatLayer(rot2D(0.33) * warpedP, 17.5, matDensity, toneA, gradA);
	float matB          = evaluateGrassMatLayer(rot2D(1.47) * (warpedP + vec2(11.4, 27.8)), 13.0, matDensity * 0.9, toneB, gradB);
	float grassMatCover = max(matA, matB * 0.85) * vegDensity;
	float thatchBreakup = dot_noise_fbm(vec3(warpedP * 2.4, 0.7), 2, 0.0) * 0.5 + 0.5;
	float interiorMask  = smoothstep(0.35, 0.85, clusterMask);
	float denseVegMask  = smoothstep(0.45, 0.85, vegDensity);
	float humusBase     = clamp(denseVegMask * interiorMask * mix(0.65, 1.25, thatchBreakup), 0.0, 1.0);
	float bladeMask     = smoothstep(0.12, 0.45, grassMatCover);
	float matAlpha      = max(humusBase, bladeMask * clusterMask);
	bool  isGrassMat    = matAlpha > 0.02;

	if (nearWater || isSandy) {
		isLeaf  = isLeaf && (!isShell && !isPebble);
		isStick = isStick && (!isShell && !isPebble);
	}

	bool anyDebris = isStick || isLeaf || isBrush || isShell || isPebble || isGrassMat;
	if (!continuousSnow && !anyDebris) {
		discard;
	}

	vec3  albedo          = biomeBaseTint * 0.35;
	float roughness       = 0.85;
	float metallic        = 0.0;
	vec3  perturbedNormal = inNormal;

	if (isShell) {
		vec3 shellColor = mix(vec3(0.92, 0.88, 0.82), mix(vec3(0.95, 0.81, 0.71), vec3(0.88, 0.75, 0.74), chosenTint), 0.5);
		albedo    = mix(shellColor * 0.82, shellColor * 1.12, chosenRidge) * shellEdge;
		roughness = 0.35;
		metallic  = 0.05;
	} else if (isPebble) {
		vec3  stoneBase    = mix(vec3(0.32, 0.30, 0.28), vec3(0.55, 0.52, 0.48), stoneRoundness);
		if (substrateSand > 0.6) stoneBase = mix(stoneBase, vec3(0.62, 0.53, 0.38), 0.6);
		float mineralGrain = fract(sin(dot(p, vec2(93.1, 417.3))) * 43758.5453);
		albedo    = mix(stoneBase * 0.9, stoneBase * 1.1, mineralGrain) * pebbleEdge;
		roughness = 0.82;
	} else if (isStick) {
		float grain = fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
		albedo    = mix(vec3(0.18, 0.11, 0.06), vec3(0.32, 0.22, 0.13), grain * 0.5 + 0.5) * stickEdge;
		roughness = 0.88;
	} else if (isLeaf) {
		vec3 leafBrown = vec3(0.36, 0.22, 0.08);
		vec3 leafOchre = vec3(0.48, 0.33, 0.12);
		vec3 leafOlive = vec3(0.25, 0.32, 0.14);
		vec3 leafDry   = vec3(0.42, 0.28, 0.16);
		if (chosenHue < 0.3)      albedo = mix(leafBrown, leafOchre, chosenHue / 0.3);
		else if (chosenHue < 0.7) albedo = mix(leafOchre, leafOlive, (chosenHue - 0.3) / 0.4);
		else                      albedo = mix(leafOlive, leafDry, (chosenHue - 0.7) / 0.3);
		albedo   *= leafEdge;
		roughness = 0.65;
	} else if (isBrush) {
		albedo    = mix(vec3(0.20, 0.30, 0.12), vec3(0.32, 0.27, 0.15), hBrush.y);
		roughness = 0.75;
	} else if (isGrassMat) {
		float humusGrain  = fract(sin(dot(floor(warpedP * 95.0), vec2(127.1, 311.7))) * 43758.5453);
		float humusMottle = mix(0.75, 1.25, thatchBreakup * 0.7 + humusGrain * 0.3);
		vec3  deepThatch  = biomeBaseTint * vec3(0.26, 0.28, 0.20) * humusMottle;
		vec3  scragglyDry = mix(biomeBaseTint * 0.55, vec3(0.22, 0.19, 0.09), 0.45);
		vec3  scragglyGrn = mix(biomeBaseTint * 0.65, vec3(0.11, 0.22, 0.07), smoothstep(0.35, 0.75, moisture));
		float tone        = (matA >= matB * 0.85) ? toneA : toneB;
		vec3  stemColor   = mix(scragglyDry, scragglyGrn, smoothstep(0.25, 0.75, tone));
		float shadeFactor = mix(0.85, 0.52, smoothstep(0.4, 0.85, moisture));

		albedo    = mix(deepThatch, stemColor, smoothstep(0.05, 0.65, grassMatCover)) * shadeFactor;
		roughness = mix(0.96, 0.90, bladeMask);

		vec2 humusGrad  = vec2(thatchBreakup - 0.5, humusGrain - 0.5) * 0.22;
		vec2 matGrad    = rot2D(-0.33) * gradA + rot2D(-1.47) * gradB * 0.7 + humusGrad * (1.0 - bladeMask);
		perturbedNormal = normalize(inNormal + vec3(matGrad.x, 0.0, matGrad.y) * 0.45);
	}

	bool  upperDebris       = isShell || isPebble || isStick || isLeaf || isBrush;
	float effectiveCoverage = upperDebris ? max(clusterMask, matAlpha) : matAlpha;

	// Progressive snow dusting -> full burial into rounded white pillows
	if (effSnow > 0.01) {
		float snowDriftNoise = clamp(dot_noise_fbm(vec3(p * 0.52, 2.1), 2, 0.0) * 0.5 + 0.5, 0.0, 1.0);
		float crestBias      = clamp(dot(perturbedNormal, vec3(0.0, 1.0, 0.0)), 0.0, 1.0);

		// Tall sticks/pebbles poke through slightly longer before burying
		float burialBias     = (isStick || isPebble) ? -0.18 : (isBrush ? -0.08 : 0.08);
		float snowBlanket    = smoothstep(0.04, 0.72, effSnow + burialBias + (snowDriftNoise - 0.5) * 0.35 + (crestBias - 0.7) * 0.15);
		float frostDust      = smoothstep(0.02, 0.35, effSnow) * (0.4 + 0.6 * crestBias);

		vec2 windDir       = getPrevailingWind(vec3(p.x, inSnowWaterElev.z, p.y), push.time);
		float pillowNormH  = evalSnowPillowHeight(p, windDir, max(effSnow, 0.35)) / max(evalSnowPillowHeight(p, windDir, 1.0), 0.12);
		vec3 snowHollow    = vec3(0.82, 0.87, 0.94); // cool soft shadow tint inside drift troughs
		vec3 snowCrest     = vec3(0.95, 0.97, 0.99);
		vec3 snowColor     = mix(snowHollow, snowCrest, clamp(pillowNormH * 0.75 + snowDriftNoise * 0.25, 0.0, 1.0));

		// Subtle micro sparkle grain inside powdery snow
		float sparkleGrain = fract(sin(dot(floor(p * 42.0), vec2(127.1, 311.7))) * 43758.5453);
		float snowRough    = mix(0.84, 0.66, smoothstep(0.85, 0.99, sparkleGrain));

		vec3 frostedDebris = mix(albedo, vec3(0.86, 0.90, 0.95), frostDust * 0.55);
		albedo    = mix(frostedDebris, snowColor, snowBlanket);
		roughness = mix(roughness, snowRough, max(frostDust * 0.45, snowBlanket));
		metallic *= (1.0 - max(frostDust, snowBlanket));

		// Smoothly soften sharp twig/humus normals into pillowy drift contours
		vec3 snowSurfNorm = evalSnowPillowNormal(p, windDir, effSnow, inNormal, 0.22);
		perturbedNormal   = normalize(mix(perturbedNormal, snowSurfNorm, snowBlanket));

		// Expand opacity across bare ground as snow accumulates
		effectiveCoverage = mix(effectiveCoverage, 1.0, smoothstep(0.08, 0.62, effSnow + (snowDriftNoise - 0.5) * 0.25));
		if (!anyDebris) {
			effectiveCoverage = max(effectiveCoverage, smoothstep(0.10, 0.58, effSnow + (snowDriftNoise - 0.5) * 0.30));
		}
	}

	float dither = bayerDither4x4(gl_FragCoord.xy);
	if (dither >= distanceFade * effectiveCoverage) {
		discard;
	}

	vec3 relPos = inWorldPos - getCameraPos();

	outPosition = vec4(relPos, 0.0);
	outNormal   = vec4(normalize(perturbedNormal), roughness);
	outAlbedo   = vec4(albedo, 1.0);
	outMaterial = vec4(metallic, roughness, 0.0, 1.0);
}
