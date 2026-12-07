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

// float Gust(uint timeMs, uint seed) {
// 	float phase = pcg_hash(seed) * TAU;
// 	return 0.5 + 0.5 * sin(float(timeMs) * 0.001 * (TAU * kModelWindGustHz) + phase);
// }

// vec3 getLocalWind(vec3 worldPos, uint timeMs) {
// 	uint seed = encodeMorton3D(uvec3(1*worldPos));
// 	float gust = Gust(timeMs, seed);
// 	vec3 prevailing = getPrevailingWind3(worldPos);
// 	mat3 grad;
// 	vec3 local = cross_noise_fbm(0.0001*worldPos, 2, 0.00001 * timeMs, grad);
// 	vec3 curl = get_curl(grad);

// 	return prevailing + (0.5 * local + mix(0.5*local, curl, gust));
// }


float Gust(vec3 worldPos, vec2 windDir, uint timeMs) {
	vec3  p        = mod(worldPos, 512.0); // preserve fp32 precision at planetary scale
	vec3 warp = cross_noise_fbm(p, 2, 0.0005 * float(timeMs));
	return 0.5+0.5*dot_noise_fbm(p+warp, 2, float(timeMs) * 0.0005 * (TAU * kModelWindGustHz));
	return 0.5+0.5*dot_noise_fbm(p, 2, float(timeMs) * 0.0005 * (TAU * kModelWindGustHz));

	vec2  crossDir = vec2(-windDir.y, windDir.x);
	float t        = float(timeMs) * 0.001 * (TAU * kModelWindGustHz);
	float w1       = sin(dot(p.xz, windDir) * 0.12 - t);
	float w2       = sin(dot(p.xz, windDir * 0.7 + crossDir * 0.7) * 0.19 - t * 1.31 + 1.3);
	return 0.5 + 0.25 * (w1 + w2);
}

vec3 trigNoiseGrad(vec3 p, out mat3 grad) {
    vec3 s = sin(p);
    vec3 c = cos(p.yzx);
    vec3 v = cross(s, c);

    vec3 col0 = vec3(-s.y * s.x, -cos(2.0 * p.x),  c.z * c.y);
    vec3 col1 = vec3( c.z * c.x, -s.z * s.y,      -cos(2.0 * p.y));
    vec3 col2 = vec3(-cos(2.0 * p.z), c.y * c.x,  -s.x * s.z);
    grad = mat3(col0, col1, col2);

    return v;
}

vec3 trigNoiseFbmGrad(vec3 p, float time, out mat3 grad) {
    const mat3 rot = mat3(
         0.00,  0.80,  0.60,
        -0.80,  0.36, -0.48,
        -0.60, -0.48,  0.64
    );

    mat3 g0, g1;
    vec3 p0 = p + vec3(0.0, time, 0.0);
    vec3 n0 = trigNoiseGrad(p0, g0);

    mat3 m1 = rot * 2.03;
    vec3 p1 = m1 * p + vec3(17.3, -time * 1.3, 9.1);
    vec3 n1 = trigNoiseGrad(p1, g1);

    grad = 0.65 * g0 + 0.35 * (g1 * m1);
    return 0.65 * n0 + 0.35 * n1;
}


struct WindSample {
	vec3  direction; // Unit horizontal wind direction in world XZ
	float strength;  // Local gust envelope / wind intensity [0..1+]
	float phase;     // Advecting ripple phase in radians [0, TAU)
};

// p: evaluation point
// r1: bottom circle radius
// r2: top tip radius (use 0.0 for a sharp point)
// h: height between the two circle centers
float sdTeardrop2(vec2 p, float r1, float r2, float h) {
    // Symmetry along the Y axis
    p.x = abs(p.x);

    // Tangent angle calculations
    float b = (r1 - r2) / h;
    float a = sqrt(1.0 - b * b);

    // Project point onto the slanted tangent segment
    float k = dot(p, vec2(-b, a));

    // Region 1: Below the bottom circle's tangent point
    if (k < 0.0) {
        return length(p) - r1;
    }
    // Region 2: Above the top tip's tangent point
    if (k > a * h) {
        return length(p - vec2(0.0, h)) - r2;
    }
    // Region 3: Along the straight slanted sides
    return (dot(p, vec2(a, b)) - r1);
}


float gustify(vec3 p, vec3 dir) {
	mat3 rot = rotate_offsets(dir);
	vec3 inP = p*rot;
	vec2 evalPoint = fract(inP.xz/250.0)-0.5;
	vec2 cellPoint = ivec2(inP.xz/250.0)-0.5;
	if(fastVec2ToFloat(cellPoint) < 0.6) return 0.0;
	float noise = dot_noise_fbm(inP/250, 1, 0.1*uTime);
	float drop = sdTeardrop(evalPoint+(0.5*noise), 0.125*(0.5+0.5*noise), 0.0, 0.35);
	// return mix(drop, smoothstep(0, 0.5, p.y) * drop, step(drop, 0));

	drop = 1.0-smoothstep(0.0, 0.15, drop);
	// return drop;
	return (1.0-smoothstep(0, 0.5, evalPoint.y)) * drop;
}

vec3 getLocalWind(vec3 worldPos, uint timeMs) {
	float timeSec = float(timeMs % 3600000u) * 0.001;
	// return vec3(10*(0.5+0.5*sin(0.1*timeMs)),0,0);
	vec3 base = getPrevailingWind3(worldPos);
	float gust = gustify(worldPos-timeSec*50*base, -base);
	vec3 dgrad;
	float amp = (0.5+0.5*dot_noise_fbm(0.015*worldPos, 2, 0.25*timeSec, dgrad));
	float mask = smoothstep(0.75, 1, amp+dot_noise_fbm(0.00125*cross(vec3(0,1,0), base)*(worldPos+dgrad), 2, 0.25*timeSec));
	// Can the dot be made to cause the arc to go to the side by changing mix angles via gradient drop?
	// Do something like dot/cross noise, but use world position to project onto a sphere, and use sphere radius as a sort of tile measure?
	// What about useing noise to define size of gust ball, then a noise vector for direction offset, and scale by angle distance to constrained random ball?
	// use a warped world pos to get vague shape deformation, then use dot noise and grad to get size and an offset, and a width.
	// Blend to a fading curl as the dot fades or the distance fades, cumulative.  So tangled wind at the front quickly turns to the cohesive circle edge, and to the side there's
	// some decent strength noise that fades in passing.  Like a turbulence wake.  Scope the core area to be a curved ... toenail shape at the front?
	// Difference of two elipse with equal major axis and different minor axis.
	vec3 baseLine = clamp(dot(dgrad, base),0,1)*0.5*(base+0.1*dgrad)*(0.90+0.10*sin(amp+mask+timeSec));
	// return mix(baseLine, 3.0*base , 1.0-smoothstep(0.0, 0.15, gust));
	return mix(baseLine, 3.0*base , gust);

	// if (amp * mask < 0.75) {
	// 	return 0.5*(base+0.1*dgrad)*(0.90+0.10*sin(amp+mask+timeSec));
	// }

	// vec3 prevailing = amp*base*mask;
	// vec2 baseDir      = (prevailing.xz);
	// mat3 grad;
	// cross_noise_fbm((vec3(worldPos.x, 0.0, worldPos.z)+dgrad)*0.01, 2, 0.0625*timeSec, grad);
	// vec3 meanderNoise = get_curl(grad);
	// float angleOffset = meanderNoise.x * 0.35;
	// float ca = cos(angleOffset);
	// float sa = sin(angleOffset);
	// vec2 dir2D = vec2(ca * baseDir.x - sa * baseDir.y, sa * baseDir.x + ca * baseDir.y);

	// vec3 dir = vec3(dir2D.x, 0.0, dir2D.y);
	// vec3 windGrad3D;
	// vec2 windValPhase = phasorNoise3DGrad(worldPos*0.0001, 1.0, dir, (dir), 0.0, 0.01*timeSec, windGrad3D);

	// float mag = length(dir);
	// return dir * mix(1.0, (0.70+0.30*sin(3*exp(-5*windValPhase.y))), smoothstep(0.1, 0.4, length(project(windGrad3D, dir))));


/*
	vec3 prevailing = amp*base*mask;
	// vec3 prevailing = getPrevailingWind3(worldPos);
	// vec3 T = cross(prevailing, vec3(0,1,0));
	// worldPos *= 0.1*normalize(T);
	// vec2 baseDir      = length(prevailing.xz) > 1e-4 ? normalize(prevailing.xz) : vec2(1.0, 0.0);
	vec2 baseDir      = (prevailing.xz);

	// 1. Mesoscale direction meander (~250 m scale, +/- ~20 degrees)
	mat3 grad;
	// vec3 meanderNoise =
	cross_noise_fbm((vec3(worldPos.x, 0.0, worldPos.z)+dgrad)*0.01, 2, 0.0625*timeSec, grad);
	vec3 meanderNoise = get_curl(grad);
	float angleOffset = meanderNoise.x * 0.35;
	float ca = cos(angleOffset);
	float sa = sin(angleOffset);
	vec2 dir2D = vec2(ca * baseDir.x - sa * baseDir.y, sa * baseDir.x + ca * baseDir.y);


	// float gust      = Gust(worldPos, dir2D, int(1*timeMs));
	// mat3 grad;
	// vec3 local = cross_noise_fbm(0.1 * worldPos, 2, timeSec, grad);
	// vec3 curl  = get_curl(grad);
	vec3 dir = vec3(dir2D.x, 0.0, dir2D.y);
	vec3 windGrad3D;
	vec2 windValPhase = phasorNoise3DGrad(worldPos*0.0001, 1.0, dir, (dir), 0.0, 0.01*timeSec, windGrad3D);

	// float mag = length(baseDir);
	float mag = length(dir);
	// float mask = smoothstep(0.0, 2*length(baseDir), length(dir));
	// return vec3(pow(0.5+0.5*sin(5*exp(-5*windValPhase.x)),2));
	// return dir *pow((0.5+0.5*sin(exp(-0.1*length(windValPhase)))), 2);// * mix(1.0, 0.5+0.5*sin(mask+exp(-mag*uTime)), mask);
	return dir * mix(1.0, (0.70+0.30*sin(3*exp(-5*windValPhase.y))), smoothstep(0.1, 0.4, length(project(windGrad3D, dir))));
	// return prevailing + (0.5 * local + mix(local, curl, 0.125*gust));
*/
}
