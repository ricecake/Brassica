#include "common.glsl"

// Requires noise/trig_noise.glsl's cross_noise() already included by the caller (via
// common.glsl, which every current caller already includes before this) -- trig_noise.glsl
// has no include guard of its own, so this deliberately does not self-include it the way some
// other helpers/*.glsl files do for their (guarded) dependencies.
//
// Single shared source of "which way does the prevailing wind blow" for every system that
// needs it (CA weather/climate, cirrus advection, cloud volume/weather advection), replacing
// several independently-invented wind computations that used to disagree with each other.
//
// Returns a Hadley/Ferrel/polar three-cell atmospheric circulation vector: x = zonal
// (east-positive), y = meridional (north-positive), both in world-XZ-ish units (not
// normalized -- magnitude already encodes the cell's relative strength). `lat` is signed
// latitude in [-1, 1] (-1 = south pole, 0 = equator, 1 = north pole).
//
// Model (unchanged from climate_ca.comp's original per-cell version, just factored out so
// every caller uses the identical formula instead of each inventing its own): tropics
// (|lat| < 0.25) get easterly trade winds, mid-latitudes (0.25-0.6) get westerlies, polar
// regions (> 0.6) get easterlies again, blended smoothly across the boundaries.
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

	// Rotate gradient 90 degrees for rotational, non-divergent flow
	return vec2(-grad.y, grad.x) * 0.45;
}

// Primary entry point: world-space position
vec2 getPrevailingWind(vec3 worldPos) {
	float lat = WorldPosToNormalizedLatitude(worldPos);
	float lon = worldPos.x / FAKE_PLANET_RADIUS;

	// Rossby wave meander: shifts cell boundaries and drives N/S thermal mixing
	float waveAmp = smoothstep(0.15, 0.45, abs(lat));
	float rossbyWave = (sin(lon * 4.0) * 0.045 + sin(lon * 7.0 + 1.3) * 0.02) * waveAmp;
	float rossbySlope = (cos(lon * 4.0) * 0.18 + cos(lon * 7.0 + 1.3) * 0.14) * waveAmp;

	float effLat = clamp(lat + rossbyWave, -1.0, 1.0);
	float absLat = abs(effLat);

	// Smooth equatorial transition prevents a hard sign() discontinuity at the ITCZ
	float hemiSign = clamp(effLat / 0.12, -1.0, 1.0);

	float hadleyWeight = 1.0 - smoothstep(0.25, 0.4, absLat);
	float ferrelWeight = smoothstep(0.25, 0.4, absLat) * (1.0 - smoothstep(0.6, 0.7, absLat));
	float polarWeight  = smoothstep(0.6, 0.7, absLat);

	vec2 hadleyVec = vec2(-1.0, -hemiSign * 0.5);
	vec2 ferrelVec = vec2(1.0, hemiSign * 0.5);
	vec2 polarVec  = vec2(-1.0, 0.0);

	vec2 cellWind = (hadleyVec * hadleyWeight)
	              + (ferrelVec * ferrelWeight)
	              + (polarVec  * polarWeight);

	// Subtropical (~0.33) and polar (~0.65) jet streams following the Rossby contour
	float dSub = (absLat - 0.33) / 0.07;
	float dPol = (absLat - 0.65) / 0.09;
	float jetStrength = exp(-dSub * dSub) * 0.55 + exp(-dPol * dPol) * 0.85;
	vec2 jetWind = vec2(1.0, -rossbySlope * 0.6) * jetStrength;

	vec2 baseWind = cellWind + jetWind;

	// Replace low-amplitude doldrums / horse latitudes / polar front with eddies
	float calmMask = 1.0 - smoothstep(0.2, 0.85, length(baseWind));
	vec2 eddies = computeTurbulentEddies(worldPos.xz, FAKE_PLANET_RADIUS * 0.18);

	return baseWind + eddies * calmMask;
}

vec3 getPrevailingWind3(vec3 worldPos) {
	vec2 wind = getPrevailingWind(worldPos);
	return vec3(wind.x, 0.0, wind.y);
}

// Backwards-compatible overloads (lat in [-1, 1], lon in radians)
vec2 getPrevailingWind(float lat, float lon) {
	vec3 synthWorldPos = vec3(
		lon * FAKE_PLANET_RADIUS,
		0.0,
		lat * FAKE_PLANET_RADIUS * (PI * 0.5)
	);
	return getPrevailingWind(synthWorldPos);
}

vec2 getPrevailingWind(float lat) {
	return getPrevailingWind(lat, 0.0);
}

// CA-specific: discretizes the continuous prevailing wind into an integer texel offset for
// per-cell upwind advection, with a curl-noise wobble so cell boundaries aren't perfectly
// straight lines. `worldPos` only needs x/z (used as the noise domain); `time` drives the
// wobble's slow drift.
//
// offsetDir is derived from the CONTINUOUS prevailingWind, not the rounded windDir: right at
// the Hadley/Ferrel (or Ferrel/polar) boundary, the two cells' smoothstep weights can land at
// 0.5/0.5, which cancels prevailingWind to exactly (0,0) -- rounding first and feeding that
// into cross()/normalize() would NaN there. Falling back to a fixed direction when the
// continuous vector is also near-zero keeps this well-defined at that exact latitude too.
ivec2 getDiscretizedWindOffset(vec2 prevailingWind, vec3 worldPos, float time) {
	ivec2 windDir = ivec2(round(clamp(prevailingWind, -1.0, 1.0)));

	vec3 wobble = clamp(cross_noise(vec3(worldPos.x, 0.0, worldPos.z) * 0.001, time * 0.01), 0.0, 1.0);

	vec3  windDir3D = vec3(prevailingWind.x, 0.0, prevailingWind.y);
	float windLen = length(windDir3D);
	vec3  offsetDir = windLen > 1e-4 ? normalize(cross(windDir3D, vec3(0.0, 1.0, 0.0))) : vec3(1.0, 0.0, 0.0);

	wobble = offsetDir * clamp(dot(wobble, offsetDir), 0.0, 1.0);
	windDir += ivec2(wobble.x, wobble.y);
	return clamp(windDir, -1, 1);
}

// Stateless analytic wind (the plan's own decision). Reuses the engine's single shared
// prevailing-wind model (helpers/wind.glsl) instead of inventing a parallel one, fed a real
// per-instance latitude derived from world position -- world +Z = +latitude (north), world
// +X = +longitude (east), origin at the equator/prime-meridian (confirmed via
// src/ui/QuickSettingsWidget.cpp's HUD lat/lon readout and climate_ca.comp/
// climate_weather.comp's shared world<->weather-UV mapping, both independently corroborating
// the same unnegated sign -- src/lighting/LightManager.cpp's sun-angle computation uses the
// opposite sign, a real discrepancy in the existing codebase that this does NOT follow).
// getPrevailingWind expects lat normalized to [-1, 1] (-1 = south pole, 1 = north pole); dividing
// the true radians value by PI/2 converts "arc length / radius" into that range.

const float kModelWindGustHz = 0.35;


struct WindSample {
	vec3  direction; // Unit horizontal wind direction in world XZ
	float strength;  // Local gust envelope / wind intensity [0..1+]
	float phase;     // Advecting ripple phase in radians [0, TAU)
};

vec3 getLocalWind(vec3 worldPos, uint timeMs, float terrainHeight, vec3 terrainNormal) {
    float timeSec = float(timeMs % 3600000u) * 0.001;
    vec3 base = getPrevailingWind3(worldPos);

    // 1. Meso-scale GP swirl (non-folding 25m displacement on 50m scale) + macro ABC warp
    vec3 mesoWarp = gpVelocity2D(worldPos.xz / 50.0, timeSec, GP_AMP);
    vec3 warp;
    mat3 warpJ = abcVelocityGradient(
        (worldPos + 25.0 * mesoWarp) / 500.0,
        vec3(1.7320508, 1.4142136, 1.0),
        warp
    );

    vec3 warpPos = worldPos - 250.0 * warp;

    // 2. Prevailing wind basis (+forward = downwind, +right = crosswind)
    float baseSpeed = length(base.xz);
    vec2 forward = (baseSpeed > 1e-4) ? (base.xz / baseSpeed) : vec2(0.0, 1.0);
    vec2 right   = vec2(-forward.y, forward.x);
    vec3 forward3 = vec3(forward.x, 0.0, forward.y);
    vec3 right3   = vec3(right.x, 0.0, right.y);

    float windAlong = dot(warpPos.xz, forward);

    // 3. C1-smooth macro gust envelope
    const float wavelength = 320.0;
    const float waveSpeed  = 28.0;
    const float peakPos    = 0.10;

	float crosswind = dot(warpPos.xz, right);
	float u         = crosswind / 25.0;

	float cellId    = floor(u);
	float cellRand  = hash(cellId); // Deterministic 1D hash returning [0.0, 1.0]
	float jitter    = cellRand * (0.75 * wavelength);
    float waver = sin(jitter+timeSec);

	// Zeros occur cleanly at every integer value of u (0, 1, 2, ...)
	float taper     = 0.5 - (0.5 * cos(6.2831853 * u));

    float x        = mod((jitter)+(timeSec * waveSpeed - windAlong), wavelength);
    float peakDist = peakPos * wavelength;
    float k        = 1.0 / (peakDist * peakDist);

    float onset = smoothstep(0.0, (1.0+waver)*0.05 * wavelength, x);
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

    // 6. Ambient breeze floor + short-wavelength traveling grass ripple
    float gustEnv     = mix(0.22, 2.0, wave);
    float ripplePhase = dot(warpPos.xz*1.0, frontDir) * 0.45 - timeSec * mix(0.4, 1.1, wave);
    float grassRipple = 1.0 + 0.05 * gustEnv * sin(ripplePhase);

    float forwardScale = max(0.15, 1.0 + 0.35 * turbIntensity * curlAlong) * grassRipple;
    vec2  horizontal   = baseSpeed * (forwardScale * frontDir + (0.60 * turbIntensity * (curlCross)) * frontRight);
    float vertical     = base.y + baseSpeed * (0.25 * turbIntensity * warp.y);

    vec3 rawWind = (vec3(horizontal.x, vertical, horizontal.y)+(1.0-taper)+vec3(warp.x, 0.0, warp.z)) * gustEnv;

    // 7. Topographic deflection: flow OVER hills/low mountains, AROUND very tall mountains
    vec2  uphillXZ = -terrainNormal.xz;
    float slopeMag = length(uphillXZ);
    if (slopeMag > 1e-4) {
        float agl        = max(0.0, worldPos.y - terrainHeight);
        float tallFactor = smoothstep(2200.0, 3800.0, terrainHeight);

        // Boundary-layer influence decays higher above tall ranges
        float influenceScale   = mix(650.0, 2400.0, tallFactor);
        float terrainInfluence = exp(-agl / influenceScale);

        // Project onto surface tangent plane so flow climbs up/over hills & low mountains
        vec3 tangentWind = rawWind - terrainNormal * dot(rawWind, terrainNormal);
        float overBoost  = 1.0 + 0.35 * smoothstep(0.08, 0.45, slopeMag) * (1.0 - tallFactor);
        vec3 overWind    = tangentWind * overBoost;

        // Horizontal contour splitting around very tall mountains
        vec2 rawDirXZ    = (length(rawWind.xz) > 1e-4) ? normalize(rawWind.xz) : forward;
        vec2 uphillDir   = uphillXZ / slopeMag;
        vec2 contourL    = vec2(-uphillDir.y, uphillDir.x);
        float splitSide  = clamp(dot(rawDirXZ, contourL) / 0.25, -1.0, 1.0);
        vec2 contourDir  = contourL * splitSide;

        float facing     = dot(rawDirXZ, uphillDir);
        float windward   = smoothstep(-0.15, 0.35, facing);
        float leeward    = smoothstep(0.0, -0.65, facing);
        float aroundMask = tallFactor * smoothstep(0.08, 0.42, slopeMag) * windward;

        vec2  aroundXZ     = normalize(mix(rawDirXZ, contourDir, 0.90));
        float shoulderGain = 1.0 + 0.40 * aroundMask * (1.0 - abs(facing));
        float stagDamp     = 1.0 - 0.55 * tallFactor * pow(max(0.0, facing), 2.0);
        float leeShelter   = 1.0 - 0.60 * leeward * tallFactor * smoothstep(0.10, 0.45, slopeMag);

        vec3 aroundWind = vec3(
            aroundXZ.x * length(rawWind.xz) * shoulderGain * stagDamp * leeShelter,
            overWind.y * (1.0 - 0.85 * aroundMask) * leeShelter,
            aroundXZ.y * length(rawWind.xz) * shoulderGain * stagDamp * leeShelter
        );

        vec3 shapedWind = mix(overWind, aroundWind, tallFactor);
        rawWind = mix(rawWind, shapedWind, terrainInfluence);
    }

    return rawWind;
}

vec3 getLocalWind(vec3 worldPos, uint timeMs) {
    return getLocalWind(worldPos, timeMs, 0.0, vec3(0.0, 1.0, 0.0));
}


vec3 XXXgetLocalWind(vec3 worldPos, uint timeMs) {
    float timeSec = float(timeMs % 3600000u) * 0.001;
    vec3 base = getPrevailingWind3(worldPos);

    // mat3 warpGrad;
    // vec3 warp = cross_noise_fbm(worldPos / 500.0, 1, 0.1 * timeSec, warpGrad);
	// vec4 warpBase = crossGyroid(worldPos / 500.0, 0.10 * timeSec);
	// mat4 warpBase = crossGyroidWithSpatialDeriv(worldPos / 500.0, 0.1 * timeSec);
	// vec3 warp = warpBase[0].xyz;
	vec3 worldWarp = crossGyroidFBM(worldPos / 50.0, 1, 0.10 * timeSec).xyz;

	mat4 warpBase = crossGyroidWithSpatialDeriv((worldPos+100*worldWarp) / 500.0, 0.1 * timeSec);
	vec3 warp = warpBase[0].xyz;
	vec3 wCurl = getCrossGyroidCurl(warpBase);


    vec3 warpPos = worldPos - 250.0 * warp;

    // 2D wind-aligned basis (+forward = downwind, +right = crosswind)
    float baseSpeed = length(base.xz);
    vec2 forward = (baseSpeed > 1e-4) ? (base.xz / baseSpeed) : vec2(0.0, 1.0);
    vec2 right   = vec2(-forward.y, forward.x);

    float windAlong = dot(warpPos.xz, forward);

    const float wavelength = 320.0;
    const float waveSpeed  = 28.0;
    const float peakPos    = 0.10; // 0.10 = peak sits 10% behind the leading edge

    float x        = mod(timeSec * waveSpeed - windAlong, wavelength);
    float peakDist = peakPos * wavelength;
    float k        = 1.0 / (peakDist * peakDist);

    float wave = quaImpulse(k, x) * trunc_fallof(x-0.25*wavelength, wavelength);

	return mix(base, wCurl, 0.25+0.2*dot(base.xz, warp.xz))*wave;
	// return mix(base, project(wCurl, base), dot(base, wCurl))*wave;
	// return mix(base, wCurl, cx)*smaxCubic(wave, 3.0 * gust, 0.05);
}

/*
vec3 OldGetLocalWind(vec3 worldPos, uint timeMs) {
	float timeSec = float(timeMs % 3600000u) * 0.001;
	vec3 base = getPrevailingWind3(worldPos);
	float gust = gustify(worldPos-timeSec*50*base, -base);


	vec3 baseLineWarp = 50*cross_noise_fbm(worldPos/500.0, 1, 0.1*timeSec);
	float baseLineTail = directionalSine(worldPos+baseLineWarp, -base, 250.0, timeSec-PI);
	vec3 baseLine = base*(0.5+0.5*directionalSine(worldPos+baseLineWarp, -base, 500.0+250*(1.0+baseLineTail), timeSec));
	return mix(baseLine, 3.0*base, gust);


	// vec3 dgrad;
	// float amp = (0.5+0.5*dot_noise_fbm(0.015*worldPos, 2, 0.25*timeSec, dgrad));
	// float mask = smoothstep(0.75, 1, amp+dot_noise_fbm(0.00125*cross(vec3(0,1,0), base)*(worldPos+dgrad), 2, 0.25*timeSec));
	// vec3 baseLine = clamp(dot(dgrad, base),0,1)*0.5*(base+0.1*dgrad)*(0.90+0.10*sin(amp+mask+timeSec));
	// return mix(baseLine, 3.0*base , gust);

	// Can the dot be made to cause the arc to go to the side by changing mix angles via gradient drop?
	// Do something like dot/cross noise, but use world position to project onto a sphere, and use sphere radius as a sort of tile measure?
	// What about useing noise to define size of gust ball, then a noise vector for direction offset, and scale by angle distance to constrained random ball?
	// use a warped world pos to get vague shape deformation, then use dot noise and grad to get size and an offset, and a width.
	// Blend to a fading curl as the dot fades or the distance fades, cumulative.  So tangled wind at the front quickly turns to the cohesive circle edge, and to the side there's
	// some decent strength noise that fades in passing.  Like a turbulence wake.  Scope the core area to be a curved ... toenail shape at the front?
	// Difference of two elipse with equal major axis and different minor axis.
}
*/
