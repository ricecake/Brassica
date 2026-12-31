#ifndef BRASSICA_SURFEL_CLOUD_GLSL
#define BRASSICA_SURFEL_CLOUD_GLSL

#include "atmosphere/common.glsl"
#include "helpers/octahedral.glsl"

// Altitude-factored sphere intersection avoids FP32 r^2 cancellation on FAKE_PLANET_RADIUS.
bool intersectCloudShell(
	vec3      origin,
	vec3      dir,
	float     baseAlt,
	float     topAlt,
	float     maxDist,
	out float tEnter,
	out float tExit,
	out float originAlt
) {
	tEnter = 0.0;
	tExit = 0.0;

	vec3  planetCenter = vec3(0.0, -FAKE_PLANET_RADIUS, 0.0);
	float r = length(origin - planetCenter);
	float distSqMinusR2 = dot(origin, origin) + 2.0 * FAKE_PLANET_RADIUS * origin.y;
	originAlt = distSqMinusR2 / (r + FAKE_PLANET_RADIUS);

	float b = dot(origin, dir) + FAKE_PLANET_RADIUS * dir.y;
	float cGround = originAlt * (r + FAKE_PLANET_RADIUS);

	// Reject rays below the cloud deck that hit the planet before reaching the cloud base.
	if (originAlt < baseAlt && originAlt > 0.0 && b < 0.0 && (b * b - cGround) > 0.0) {
		return false;
	}

	float cBase = (originAlt - baseAlt) * (r + FAKE_PLANET_RADIUS + baseAlt);
	float cTop  = (originAlt - topAlt)  * (r + FAKE_PLANET_RADIUS + topAlt);
	float discTop = b * b - cTop;
	if (discTop < 0.0) {
		return false;
	}
	float sTop = sqrt(discTop);
	float tTop0 = -b - sTop;
	float tTop1 = -b + sTop;
	if (tTop1 <= 0.0) {
		return false;
	}

	float discBase = b * b - cBase;
	if (originAlt < baseAlt) {
		if (discBase < 0.0) {
			return false;
		}
		float tBase1 = -b + sqrt(discBase);
		tEnter = max(tBase1, 0.0);
		tExit = tTop1;
	} else if (originAlt <= topAlt) {
		tEnter = 0.0;
		tExit = tTop1;
		if (discBase >= 0.0) {
			float tBase0 = -b - sqrt(discBase);
			if (tBase0 > 0.0) {
				tExit = min(tExit, tBase0);
			}
		}
	} else {
		// Above cloud deck: enter top, exit either base (toward planet) or far top (grazing).
		tEnter = max(tTop0, 0.0);
		tExit = tTop1;
		if (discBase >= 0.0) {
			float tBase0 = -b - sqrt(discBase);
			if (tBase0 > tEnter) {
				tExit = tBase0;
			}
		}
	}

	tExit = min(tExit, maxDist);
	return (tExit > tEnter);
}

// Returns vec4(L_cloud_inscatter.rgb, T_cloud).
// Radiance-aware core: lightRadiance drives both tint and brightness scaling
// (nominal sun lum is 23.21, so a full moon at ~2.8 dims the deck accordingly).
vec4 evalAnalyticCloudShell(
	vec3  origin,
	vec3  dir,
	vec3  lightDir,
	vec3  lightRadiance,
	uint  weatherIndex,
	float baseAlt,
	float topAlt,
	float extinction,
	float maxDist,
	float albedoScale,
	vec3  groundUpwelling,
	float cloudBaseReflectance
) {
	float t0, t1, originAlt;
	if (!intersectCloudShell(origin, dir, baseAlt, topAlt, maxDist, t0, t1, originAlt)) {
		return vec4(0.0, 0.0, 0.0, 1.0);
	}

	vec3  planetCenter = vec3(0.0, -FAKE_PLANET_RADIUS, 0.0);
	vec3  midPos = origin + dir * (0.5 * (t0 + t1));
	float midR = length(midPos - planetCenter);
	vec3  midUp = (midPos - planetCenter) / max(midR, 1.0);
	float midAlt = midR - FAKE_PLANET_RADIUS;
	float deckThick = max(topAlt - baseAlt, 100.0);

	float coverage = 0.0;
	if (weatherIndex > 0u) {
		vec2 octUV = directionToOctahedralUV(midUp);
		vec4 weather = SAMPLE_LINEAR(weatherIndex, octUV);
		coverage = smoothstep(0.32, 0.78, weather.x);
	}
	if (coverage <= 0.001) {
		return vec4(0.0, 0.0, 0.0, 1.0);
	}

	// Clamp effective slant path so horizon-grazing rays saturate smoothly instead of exploding.
	float pathRatio = clamp((t1 - t0) / deckThick, 0.0, 6.0);
	float tau = coverage * extinction * pathRatio;
	float transmittance = exp(-tau);
	float opacity = 1.0 - transmittance;

	float sunUp = max(dot(midUp, lightDir), 0.0);
	float cosTheta = dot(dir, lightDir);
	// Soft clamped dual-lobe HG approximation (avoids bright fireflies near sun disk).
	float g = 0.55;
	float phase = 0.25 + 0.75 * clamp((1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * cosTheta, 0.15), 1.5), 0.0, 3.0);

	// Powder darkening prevents uniform featureless overcast slabs while keeping edges bright.
	float powder = mix(0.65, 1.0, 1.0 - exp(-2.0 * tau));
	float tauOverhead = coverage * extinction / max(sunUp, 0.15);

	float viewTopness = smoothstep(baseAlt, topAlt, originAlt);
	const float kNominalSunLum = 23.21; // lum(vec3(25.0, 23.0, 20.0))
	float lightLum   = dot(max(lightRadiance, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
	float lightScale = clamp(lightLum / kNominalSunLum, 0.0, 2.0);
	vec3  lightTint  = (lightLum > 1e-5) ? (lightRadiance / lightLum) : vec3(1.0);
	vec3 sunTint = mix(vec3(1.0, 0.72, 0.45), vec3(1.0, 0.98, 0.95), smoothstep(0.02, 0.25, sunUp)) * lightTint;

	// Above deck: sunlit white tops. Below deck: multi-scattered cool/neutral overcast base.
	float topLit = sunUp * mix(0.45, 1.15, phase * 0.4);
	float baseLit = mix(0.14, 0.48, exp(-tauOverhead * 0.35)) * (0.25 + 0.75 * sunUp) * (0.65 + 0.35 * phase);
	float baseTwilight = smoothstep(-0.08, 0.05, dot(midUp, lightDir));
	float baseProximity = exp(-2.5 * clamp((midAlt - baseAlt) / deckThick, 0.0, 1.0));
	vec3  baseUpwelling = groundUpwelling * (cloudBaseReflectance * baseProximity);
	vec3  cloudColor = mix(vec3(0.74, 0.80, 0.88), sunTint, mix(0.35, 0.95, viewTopness));
	float lumFactor = mix(baseLit * baseTwilight, topLit, viewTopness) * powder * albedoScale * lightScale;
	vec3  totalScatter = (cloudColor * lumFactor + baseUpwelling * powder) * opacity;

	return vec4(totalScatter, transmittance);
}

// Legacy 11-arg overload — sun radiance assumed (25, 23, 20).
vec4 evalAnalyticCloudShell(
	vec3  origin,
	vec3  dir,
	vec3  lightDir,
	uint  weatherIndex,
	float baseAlt,
	float topAlt,
	float extinction,
	float maxDist,
	float albedoScale,
	vec3  groundUpwelling,
	float cloudBaseReflectance
) {
	return evalAnalyticCloudShell(
		origin,
		dir,
		lightDir,
		vec3(25.0, 23.0, 20.0),
		weatherIndex,
		baseAlt,
		topAlt,
		extinction,
		maxDist,
		albedoScale,
		groundUpwelling,
		cloudBaseReflectance
	);
}

// Overload without ground upwelling for simple shadow transmittance queries.
vec4 evalAnalyticCloudShell(
	vec3  origin,
	vec3  dir,
	vec3  lightDir,
	uint  weatherIndex,
	float baseAlt,
	float topAlt,
	float extinction,
	float maxDist,
	float albedoScale
) {
	return evalAnalyticCloudShell(
		origin,
		dir,
		lightDir,
		vec3(25.0, 23.0, 20.0),
		weatherIndex,
		baseAlt,
		topAlt,
		extinction,
		maxDist,
		albedoScale,
		vec3(0.0),
		0.0
	);
}

// Blend weight between camera-centered probe (1.0) and analytical shell (0.0).
float computeCloudProbeWeight(vec3 samplePos, vec3 camPos, float baseAlt, float topAlt, float fadeStart, float fadeEnd) {
	float horizDist = length(samplePos.xz - camPos.xz);
	float wDist = 1.0 - smoothstep(fadeStart, fadeEnd, horizDist);

	float thick = max(topAlt - baseAlt, 100.0);
	float camFrac = (camPos.y - baseAlt) / thick;
	float sFrac = (samplePos.y - baseAlt) / thick;

	// Never apply an above-cloud probe to a below-cloud surfel (or vice versa).
	float camAbove = smoothstep(0.85, 1.15, camFrac);
	float sAbove   = smoothstep(0.85, 1.15, sFrac);
	float camBelow = 1.0 - smoothstep(-0.15, 0.15, camFrac);
	float sBelow   = 1.0 - smoothstep(-0.15, 0.15, sFrac);
	float regimeMatch = max(
		camAbove * sAbove + camBelow * sBelow + (1.0 - camAbove - camBelow) * (1.0 - sAbove - sBelow),
		0.0
	);
	return wDist * clamp(regimeMatch, 0.0, 1.0);
}

#endif // BRASSICA_SURFEL_CLOUD_GLSL
