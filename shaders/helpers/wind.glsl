#include "common.glsl"

// Single shared source of prevailing and local wind across climate CA, terrain, grass,
// debris, water, and clouds.
// World +Z = +latitude (north), world +X = +longitude (east), origin at equator/prime meridian.

float WorldPosToNormalizedLatitude(vec3 worldPos) {
	return clamp((2.0 / PI) * worldPos.z / FAKE_PLANET_RADIUS, -1.0, 1.0);
}

// Divergence-free 2D swirl field from a 3-wave streamfunction (no texture lookups)
vec2 computeTurbulentEddies(vec2 xz, float scale) {
	vec2 p = xz / scale;

	float a1 = dot(p, vec2(1.0, 0.6));
	float a2 = dot(p, vec2(-0.7, 1.1)) + 1.7;
	float a3 = dot(p, vec2(0.4, -1.3)) + 3.1;

	vec2 grad = cos(a1) * vec2(1.0, 0.6)
	          + cos(a2) * vec2(-0.7, 1.1) * 0.65
	          + cos(a3) * vec2(0.4, -1.3) * 0.4;

	return vec2(-grad.y, grad.x) * 0.45;
}

// Exact non-divergent spherical Rossby-Haurwitz wave velocity for integer wavenumber R:
//   psi = a^2 * K * cos^R(phi) * sin(phi) * cos(R * (lon - c * t))
//   u   = K * cos^(R-1)(phi) * (R * sin^2(phi) - cos^2(phi)) * cos(R * phase)
//   v   = -K * R * cos^(R-1)(phi) * sin(phi) * sin(R * phase)
// Exact integer powers avoid pow(0.0, ...) NaNs and vanish smoothly at both poles.
vec2 evalRossbyHaurwitzMode4(float lon, float cosPhi, float sinPhi, float K, float phaseShift) {
	float c2     = cosPhi * cosPhi;
	float c3     = c2 * cosPhi;
	float s2     = sinPhi * sinPhi;
	float arg    = 4.0 * (lon - phaseShift);
	float u      = K * c3 * (4.0 * s2 - c2) * cos(arg);
	float v      = -K * 4.0 * c3 * sinPhi * sin(arg);
	return vec2(u, v);
}

vec2 evalRossbyHaurwitzMode6(float lon, float cosPhi, float sinPhi, float K, float phaseShift) {
	float c2     = cosPhi * cosPhi;
	float c5     = c2 * c2 * cosPhi;
	float s2     = sinPhi * sinPhi;
	float arg    = 6.0 * (lon - phaseShift);
	float u      = K * c5 * (6.0 * s2 - c2) * cos(arg);
	float v      = -K * 6.0 * c5 * sinPhi * sin(arg);
	return vec2(u, v);
}

// Primary entry point: world-space position + simulation time (seconds)
vec2 getPrevailingWind(vec3 worldPos, float timeSec) {
	float lat    = WorldPosToNormalizedLatitude(worldPos);
	float phi    = lat * (PI * 0.5);
	float cosPhi = max(cos(phi), 0.0);
	float sinPhi = sin(phi);
	float lon    = worldPos.x / FAKE_PLANET_RADIUS;

	// Haurwitz-style slow westward/synoptic phase propagation (rad/s scaled for smooth visual drift)
	const float kDrift4 = -0.00035;
	const float kDrift6 =  0.00018;
	vec2 rh4 = evalRossbyHaurwitzMode4(lon, cosPhi, sinPhi, 0.34, kDrift4 * timeSec);
	vec2 rh6 = evalRossbyHaurwitzMode6(lon, cosPhi, sinPhi, 0.14, kDrift6 * timeSec + 0.65);

	// Gently shift Hadley/Ferrel/Polar latitude belts using the Rossby meridional wave phase
	float beltShift = clamp((rh4.y + rh6.y) * 0.08, -0.09, 0.09) * smoothstep(0.12, 0.38, abs(lat));
	float effLat    = clamp(lat + beltShift, -1.0, 1.0);
	float absLat    = abs(effLat);
	float hemiSign  = clamp(effLat / 0.12, -1.0, 1.0);

	float hadleyWeight = 1.0 - smoothstep(0.25, 0.40, absLat);
	float ferrelWeight = smoothstep(0.25, 0.40, absLat) * (1.0 - smoothstep(0.60, 0.70, absLat));
	float polarWeight  = smoothstep(0.60, 0.70, absLat);

	vec2 cellWind = (vec2(-1.0, -hemiSign * 0.5) * hadleyWeight)
	              + (vec2( 1.0,  hemiSign * 0.5) * ferrelWeight)
	              + (vec2(-1.0,  0.0)            * polarWeight);

	// Subtropical (~0.33) and polar (~0.65) jet streams aligned to the Rossby flow
	float dSub        = (absLat - 0.33) / 0.07;
	float dPol        = (absLat - 0.65) / 0.09;
	float jetStrength = exp(-dSub * dSub) * 0.55 + exp(-dPol * dPol) * 0.85;
	vec2  jetWind     = vec2(1.0, 0.0) * jetStrength + (rh4 + rh6) * (0.45 * jetStrength);

	// Combine zonal cells, jets, and exact non-divergent Rossby-Haurwitz planetary waves
	vec2 baseWind = cellWind + jetWind + (rh4 + rh6) * (0.55 + 0.45 * smoothstep(0.12, 0.45, abs(lat)));

	// Replace low-amplitude doldrums / horse latitudes / polar front with divergence-free eddies
	float calmMask = 1.0 - smoothstep(0.20, 0.85, length(baseWind));
	vec2  eddies   = computeTurbulentEddies(worldPos.xz, FAKE_PLANET_RADIUS * 0.18);

	return baseWind + eddies * calmMask;
}

vec2 getPrevailingWind(vec3 worldPos) {
	return getPrevailingWind(worldPos, 0.0);
}

vec3 getPrevailingWind3(vec3 worldPos, float timeSec) {
	vec2 wind = getPrevailingWind(worldPos, timeSec);
	return vec3(wind.x, 0.0, wind.y);
}

vec3 getPrevailingWind3(vec3 worldPos) {
	return getPrevailingWind3(worldPos, 0.0);
}

// Backwards-compatible overloads (lat in [-1, 1], lon in radians)
vec2 getPrevailingWind(float lat, float lon, float timeSec) {
	vec3 synthWorldPos = vec3(
		lon * FAKE_PLANET_RADIUS,
		0.0,
		lat * FAKE_PLANET_RADIUS * (PI * 0.5)
	);
	return getPrevailingWind(synthWorldPos, timeSec);
}

vec2 getPrevailingWind(float lat, float lon) {
	return getPrevailingWind(lat, lon, 0.0);
}

vec2 getPrevailingWind(float lat) {
	return getPrevailingWind(lat, 0.0, 0.0);
}

ivec2 getDiscretizedWindOffset(vec2 prevailingWind, vec3 worldPos, float time) {
	ivec2 windDir = ivec2(round(clamp(prevailingWind, -1.0, 1.0)));
	vec3  wobble  = clamp(cross_noise(vec3(worldPos.x, 0.0, worldPos.z) * 0.001, time * 0.01), 0.0, 1.0);

	vec3  windDir3D = vec3(prevailingWind.x, 0.0, prevailingWind.y);
	float windLen   = length(windDir3D);
	vec3  offsetDir = (windLen > 1e-4) ? normalize(cross(windDir3D, vec3(0.0, 1.0, 0.0))) : vec3(1.0, 0.0, 0.0);

	wobble = offsetDir * clamp(dot(wobble, offsetDir), 0.0, 1.0);
	windDir += ivec2(wobble.x, wobble.y);
	return clamp(windDir, -1, 1);
}

const float kModelWindGustHz = 0.35;

struct WindSample {
	vec3  direction;
	float strength;
	float phase;
};

// Local wind with Rossby-Haurwitz base (or optional persistent CA wind override),
// Beltrami gust fronts, Froude hill/mountain deflection, and subtle potential-vorticity curving.
vec3 getLocalWind(
	vec3  worldPos,
	uint  timeMs,
	float terrainHeight,
	vec3  terrainNormal,
	vec3  synopticOverride
) {
	float timeSec = float(timeMs % 3600000u) * 0.001;
	vec3  base    = (dot(synopticOverride, synopticOverride) > 1e-6)
		? synopticOverride
		: getPrevailingWind3(worldPos, timeSec);

	// 1. Meso-scale GP swirl + macro ABC warp
	vec3 mesoWarp = gpVelocity2D(worldPos.xz / 50.0, timeSec, GP_AMP);
	vec3 warp;
	mat3 warpJ = abcVelocityGradient(
		(worldPos + 25.0 * mesoWarp) / 500.0,
		vec3(1.7320508, 1.4142136, 1.0),
		warp
	);
	vec3 warpPos = worldPos - 250.0 * warp;

	// 2. Prevailing wind basis
	float baseSpeed = length(base.xz);
	vec2  forward   = (baseSpeed > 1e-4) ? (base.xz / baseSpeed) : vec2(0.0, 1.0);
	vec2  right     = vec2(-forward.y, forward.x);
	vec3  forward3  = vec3(forward.x, 0.0, forward.y);
	vec3  right3    = vec3(right.x, 0.0, right.y);

	float windAlong = dot(warpPos.xz, forward);

	// 3. C1-smooth macro gust envelope
	const float wavelength = 320.0;
	const float waveSpeed  = 28.0;
	const float peakPos    = 0.10;

	float crosswind = dot(warpPos.xz, right);
	float u         = crosswind / 25.0;
	float cellId    = floor(u);
	float jitter    = hash(cellId) * (0.75 * wavelength);
	float waver     = sin(jitter + timeSec);
	float taper     = 0.5 - (0.5 * cos(6.2831853 * u));

	float x        = mod(jitter + (timeSec * waveSpeed - windAlong), wavelength);
	float peakDist = peakPos * wavelength;
	float k        = 1.0 / (peakDist * peakDist);

	float onset = smoothstep(0.0, (1.0 + waver) * 0.05 * wavelength, x);
	float tailT = max(0.0, x - 0.25 * wavelength);
	float wave  = taper * onset * quaImpulse(k, x) * trunc_fallof(tailT, 0.75 * wavelength);

	// 4. Wave-front normal steering & directional front compression
	float dWarpFwd_dRight = dot(warpJ * right3, forward3);
	float dWarpFwd_dFwd   = dot(warpJ * forward3, forward3);

	vec2 frontDir   = normalize(forward - clamp(0.5 * dWarpFwd_dRight, -0.75, 0.75) * right);
	vec2 frontRight = vec2(-frontDir.y, frontDir.x);

	float frontSteepness = smoothstep(-1.2, 1.2, -dWarpFwd_dFwd);
	float leadingSurge   = smoothstep(0.25 * wavelength, 0.0, x) * wave;
	float turbIntensity  = clamp(0.15 + 0.85 * frontSteepness + 0.35 * leadingSurge, 0.0, 1.35);

	// 5. Project Beltrami swirl into front frame
	float curlAlong = dot(warp.xz, frontDir);
	float curlCross = dot(warp.xz, frontRight);

	// 6. Ambient breeze floor + short-wavelength traveling ripple (removed old +(1 - taper) constant bias)
	float gustEnv     = mix(0.22, 2.0, wave);
	float ripplePhase = dot(warpPos.xz, frontDir) * 0.45 - timeSec * mix(0.4, 1.1, wave);
	float grassRipple = 1.0 + 0.05 * gustEnv * sin(ripplePhase);

	float forwardScale = max(0.15, 1.0 + 0.35 * turbIntensity * curlAlong) * grassRipple;
	vec2  horizontal   = baseSpeed * (forwardScale * frontDir + (0.60 * turbIntensity * curlCross) * frontRight);
	float vertical     = base.y + baseSpeed * (0.25 * turbIntensity * warp.y);

	vec3 rawWind = (vec3(horizontal.x, vertical, horizontal.y) + vec3(warp.x, 0.0, warp.z) * (0.35 * baseSpeed)) * gustEnv;

	// 7. Topographic deflection + Coriolis-signed potential-vorticity curving around massifs
	vec2  uphillXZ = -terrainNormal.xz;
	float slopeMag = length(uphillXZ);
	if (slopeMag > 1e-4) {
		float agl        = max(0.0, worldPos.y - terrainHeight);
		float tallFactor = smoothstep(2200.0, 3800.0, terrainHeight);

		float influenceScale   = mix(650.0, 2400.0, tallFactor);
		float terrainInfluence = exp(-agl / influenceScale);

		vec3  tangentWind = rawWind - terrainNormal * dot(rawWind, terrainNormal);
		float overBoost   = 1.0 + 0.35 * smoothstep(0.08, 0.45, slopeMag) * (1.0 - tallFactor);
		vec3  overWind    = tangentWind * overBoost;

		float rawHorizLen = length(rawWind.xz);
		vec2  rawDirXZ    = (rawHorizLen > 1e-4) ? (rawWind.xz / rawHorizLen) : forward;
		vec2  uphillDir   = uphillXZ / slopeMag;
		vec2  contourL    = vec2(-uphillDir.y, uphillDir.x);
		float splitSide   = clamp(dot(rawDirXZ, contourL) / 0.25, -1.0, 1.0);
		vec2  contourDir  = contourL * splitSide;

		float facing     = dot(rawDirXZ, uphillDir);
		float windward   = smoothstep(-0.15, 0.35, facing);
		float leeward    = smoothstep(0.0, -0.65, facing);
		float aroundMask = tallFactor * smoothstep(0.08, 0.42, slopeMag) * windward;

		// Subtle quasi-geostrophic deflection: anticyclonic (equatorward) climbing windward ridge,
		// cyclonic (poleward) curving down lee trough.
		float latSign  = clamp(WorldPosToNormalizedLatitude(worldPos) / 0.20, -1.0, 1.0);
		float pvTurn   = latSign * facing * smoothstep(400.0, 3200.0, max(terrainHeight, 0.0)) * 0.28;
		vec2  pvRight  = vec2(-rawDirXZ.y, rawDirXZ.x);
		vec2  pvBiasXZ = normalize(mix(rawDirXZ, pvRight, pvTurn));

		vec2  aroundXZ     = normalize(mix(pvBiasXZ, contourDir, 0.85));
		float shoulderGain = 1.0 + 0.40 * aroundMask * (1.0 - abs(facing));
		float stagDamp     = 1.0 - 0.55 * tallFactor * pow(max(0.0, facing), 2.0);
		float leeShelter   = 1.0 - 0.60 * leeward * tallFactor * smoothstep(0.10, 0.45, slopeMag);

		vec3 aroundWind = vec3(
			aroundXZ.x * rawHorizLen * shoulderGain * stagDamp * leeShelter,
			overWind.y * (1.0 - 0.85 * aroundMask) * leeShelter,
			aroundXZ.y * rawHorizLen * shoulderGain * stagDamp * leeShelter
		);

		vec3 shapedWind = mix(overWind, aroundWind, tallFactor);
		rawWind = mix(rawWind, shapedWind, terrainInfluence);
	}

	return rawWind;
}

vec3 getLocalWind(vec3 worldPos, uint timeMs, float terrainHeight, vec3 terrainNormal) {
	return getLocalWind(worldPos, timeMs, terrainHeight, terrainNormal, vec3(0.0));
}

vec3 getLocalWind(vec3 worldPos, uint timeMs) {
	return getLocalWind(worldPos, timeMs, 0.0, vec3(0.0, 1.0, 0.0), vec3(0.0));
}

