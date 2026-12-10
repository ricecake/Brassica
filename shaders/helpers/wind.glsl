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
vec2 getPrevailingWind(float lat) {
	float absLat = abs(lat);

	float hadleyWeight = 1.0 - smoothstep(0.25, 0.4, absLat);
	float ferrelWeight = smoothstep(0.25, 0.4, absLat) * (1.0 - smoothstep(0.6, 0.7, absLat));
	float polarWeight = smoothstep(0.6, 0.7, absLat);

	vec2 hadleyVec = vec2(-1.0, -sign(lat) * 0.5);
	vec2 ferrelVec = vec2(1.0, sign(lat) * 0.5);
	vec2 polarVec = vec2(-1.0, 0.0);

	// vec2 warpy = 0.125*crossGyroid(vec3(lat*PI, FAKE_PLANET_RADIUS, 0.0), 0.0).xz;
	// return ((hadleyVec+warpy) * hadleyWeight) +
	//        ((ferrelVec+warpy) * ferrelWeight) +
	// 	   ((polarVec+warpy) * polarWeight);

	return (hadleyVec * hadleyWeight) + (ferrelVec * ferrelWeight) + (polarVec * polarWeight);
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
float WorldPosToNormalizedLatitude(vec3 worldPos) {
	return clamp((2.0 / PI) * worldPos.z / FAKE_PLANET_RADIUS, -1.0, 1.0);
}

const float kModelWindGustHz = 0.35;

vec2 getPrevailingWind(vec3 worldPos) {
	return getPrevailingWind(WorldPosToNormalizedLatitude(worldPos));
}

vec3 getPrevailingWind3(vec3 worldPos) {
	vec2 wind = getPrevailingWind(WorldPosToNormalizedLatitude(worldPos));
	return vec3(wind.x, 0.0, wind.y);
}

struct WindSample {
	vec3  direction; // Unit horizontal wind direction in world XZ
	float strength;  // Local gust envelope / wind intensity [0..1+]
	float phase;     // Advecting ripple phase in radians [0, TAU)
};


vec3 getLocalWind(vec3 worldPos, uint timeMs) {
    float timeSec = float(timeMs % 3600000u) * 0.001;
    vec3 base = getPrevailingWind3(worldPos);

    vec3 worldWarp = crossGyroidFBM(worldPos / 50.0, 1, 0.10 * timeSec).xyz;

    mat4 warpBase = crossGyroidWithSpatialDeriv((worldPos + 100.0 * worldWarp) / 500.0, 0.1 * timeSec);
    vec3 warp  = warpBase[0].xyz;
    vec3 wCurl = getCrossGyroidCurl(warpBase);

    vec3 warpPos = worldPos - 250.0 * warp;

    // 2D prevailing wind basis (+forward = downwind, +right = crosswind)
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

    // Hold peak unattenuated for the first 25% of wavelength, then taper cleanly to 0 at the seam
    float tailT = max(0.0, x - 0.25 * wavelength);
    float wave  = quaImpulse(k, x) * trunc_fallof(tailT, 0.75 * wavelength);

    // 1. Align wind heading with the warped wave-front normal so curved fronts blow where they advance
    mat3 warpJ    = mat3(warpBase[1].xyz, warpBase[2].xyz, warpBase[3].xyz);
    vec3 forward3 = vec3(forward.x, 0.0, forward.y);
    vec3 right3   = vec3(right.x, 0.0, right.y);
    float dWarpFwd_dRight = dot(warpJ * right3, forward3);

    // Chain-rule scale: 250.0 (warpPos offset) / 500.0 (warpBase domain scale) = 0.5
    vec2 frontDir   = normalize(forward - clamp(0.5 * dWarpFwd_dRight, -0.75, 0.75) * right);
    vec2 frontRight = vec2(-frontDir.y, frontDir.x);

    // 2. Pressure-front steepness (spatial Jacobian magnitude + leading-edge surge)
    float warpGradMag = sqrt(
        dot(warpBase[1].xyz, warpBase[1].xyz) +
        dot(warpBase[2].xyz, warpBase[2].xyz) +
        dot(warpBase[3].xyz, warpBase[3].xyz)
    );
    float frontSteepness = smoothstep(0.6, 1.8, warpGradMag);
    float leadingSurge   = smoothstep(0.25 * wavelength, 0.0, x) * wave;
    float turbIntensity  = clamp(0.15 + 0.85 * frontSteepness + 0.35 * leadingSurge, 0.0, 1.35);

    // 3. Project curl into the front frame so swirls deflect crosswind without reversing downwind flow
    float curlAlong = dot(wCurl.xz, frontDir);
    float curlCross = dot(wCurl.xz, frontRight);

    float forwardScale = max(0.35, 1.0 + 0.35 * turbIntensity * curlAlong);
    vec2  horizontal   = baseSpeed * (forwardScale * frontDir + (0.60 * turbIntensity * curlCross) * frontRight);
    float vertical     = base.y + baseSpeed * (0.25 * turbIntensity * wCurl.y);

    return vec3(horizontal.x, vertical, horizontal.y) * wave;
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
