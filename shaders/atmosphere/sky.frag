#version 460
#include "bindless.glsl"
#include "lighting.glsl"
#include "common.glsl"
#include "atmosphere/common.glsl"
#include "helpers/astral.glsl"

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform SkyPushConstants {
	vec4 sunDirAndAureole;      // xyz = sunDir, w = unused (aureole strength is u_sunAureoleStrength)
	vec4 moonDirAndCirrus;     // xyz = moonDir, w = cirrus
	vec4 sunRadianceAndSkyExp; // xyz = sunRadiance, w = skyExposure
	float worldScale;
	uint  skyViewIndex;
	uint  transmittanceIndex;
	uint  weatherStorageIdx;
} push;

const float solar_flare_speed = 0.25;
const float solar_flare_scale = 0.35;
const float solar_flare_strength = 0.25;

vec2 sky_hash22(vec2 p) {
	p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
	return fract(sin(p) * 43758.5453123);
}

float voronoiDistanceToEdgeSky(vec2 x) {
	vec2 n = floor(x);
	vec2 f = fract(x);

	vec2 mg, mr;
	float md = 8.0;
	for (int j = -1; j <= 1; ++j) {
		for (int i = -1; i <= 1; ++i) {
			vec2 g = vec2(float(i), float(j));
			vec2 o = sky_hash22(n + g);
			o = 0.5 + 0.5 * sin(uTime * 0.3 * solar_flare_speed + 6.2831 * o);
			vec2 r = g + o - f;
			float d = dot(r, r);

			if (d < md) {
				md = d;
				mr = r;
				mg = g;
			}
		}
	}

	md = 8.0;
	for (int j = -2; j <= 2; ++j) {
		for (int i = -2; i <= 2; ++i) {
			vec2 g = mg + vec2(float(i), float(j));
			vec2 o = sky_hash22(n + g);
			o = 0.5 + 0.5 * sin(uTime * 0.3 * solar_flare_speed + 6.2831 * o);
			vec2 r = g + o - f;

			if (dot(mr - r, mr - r) > 0.00001) {
				md = min(md, dot(0.5 * (mr + r), normalize(r - mr)));
			}
		}
	}
	return md;
}

const float kAirglowHeightKM = 9.0;  // ~90 km scaled 1/10
const float kAuroraMinKM     = 10.0; // ~100 km scaled 1/10
const float kAuroraMaxKM     = 30.0; // ~300 km scaled 1/10
const float kAirglowStrength = 0.0016;
const float kAuroraStrength  = 0.032;

float ignDither(vec2 fragXY) {
	return fract(52.9829189 * fract(dot(fragXY, vec2(0.06711056, 0.00583715))));
}

vec3 computeAirglow(vec3 ro, vec3 rd, float rGround, float time) {
	float t0, t1;
	float rShell = rGround + kAirglowHeightKM;
	if (!intersectSphere(ro, rd, rShell, t0, t1)) return vec3(0.0);

	float tHit = (t0 > 0.0) ? t0 : t1;
	if (tHit <= 0.0) return vec3(0.0);

	// Skip if blocked by planet sphere
	float p0, p1;
	if (intersectSphere(ro, rd, rGround, p0, p1) && p0 > 0.0 && p0 < tHit) return vec3(0.0);

	vec3  p      = ro + rd * tHit;
	vec3  n      = normalize(p);
	float cosInc = abs(dot(n, rd));
	// van Rhijn brightening: thicker tangent path near the horizon
	float vanRhijn = clamp(1.0 / max(0.18, cosInc), 1.0, 4.2);

	// Slow atmospheric gravity-wave drift
	vec3  drift = vec3(time * 0.004, 0.0, -time * 0.003);
	float wave  = snoise3d(n * 4.5 + drift) * 0.5 + 0.5;
	float wave2 = snoise3d(n * 11.0 - drift * 1.4 + vec3(3.7)) * 0.5 + 0.5;
	float modV  = mix(0.55, 1.35, wave * 0.7 + wave2 * 0.3);

	// OI 557.7 nm soft green-teal + subtle OH 630 nm warm rose band
	vec3 oiGreen = vec3(0.12, 0.58, 0.28);
	vec3 ohRed   = vec3(0.45, 0.14, 0.12);
	vec3 tint    = mix(oiGreen, ohRed, smoothstep(0.3, 0.85, wave2) * 0.35);

	return tint * kAirglowStrength * vanRhijn * modV;
}

vec3 computeAurora(vec3 ro, vec3 rd, float rGround, float time) {
	float rMin = rGround + kAuroraMinKM;
	float rMax = rGround + kAuroraMaxKM;

	float tOut0, tOut1;
	if (!intersectSphere(ro, rd, rMax, tOut0, tOut1) || tOut1 <= 0.0) return vec3(0.0);

	float tStart = max(0.0, tOut0);
	float tEnd   = tOut1;

	float p0, p1;
	if (intersectSphere(ro, rd, rGround, p0, p1) && p0 > 0.0) {
		tEnd = min(tEnd, p0);
	}

	// If camera is below the shell and looking up, jump straight to rMin
	float tIn0, tIn1;
	float rCam = length(ro);
	if (rCam < rMin && intersectSphere(ro, rd, rMin, tIn0, tIn1)) {
		tStart = max(tStart, tIn0);
	} else if (rCam > rMax && intersectSphere(ro, rd, rMin, tIn0, tIn1) && tIn0 > 0.0) {
		tEnd = min(tEnd, tIn0);
	}

	float tSpan = tEnd - tStart;
	if (tSpan <= 0.05) return vec3(0.0);

	const int kSteps = 14;
	float dt         = tSpan / float(kSteps);
	float jitter     = ignDither(gl_FragCoord.xy);
	vec3  accum      = vec3(0.0);
	float shellThick = kAuroraMaxKM - kAuroraMinKM;

	for (int i = 0; i < kSteps; ++i) {
		float t = tStart + (float(i) + jitter) * dt;
		vec3  p = ro + rd * t;
		float h = clamp((length(p) - rMin) / shellThick, 0.0, 1.0);

		// Sample purely on normalized sphere dir so vertical rays align radially overhead
		vec3 sDir = normalize(p);
		vec3 warp = vec3(
			snoise3d(sDir * 3.2 + vec3(time * 0.018, 0.0, -time * 0.014)),
			0.0,
			snoise3d(sDir * 3.2 + vec3(4.1, 0.0, 2.7 + time * 0.015))
		) * 0.22;

		float curtainNoise = snoise3d((sDir + warp) * vec3(4.8, 1.0, 7.5) + vec3(time * 0.008, 0.0, 0.0));
		float ribbon       = pow(1.0 - abs(curtainNoise), 5.0);

		float rayNoise = snoise3d((sDir + warp * 0.4) * 26.0 + vec3(0.0, 0.0, time * 0.045)) * 0.5 + 0.5;
		float rays     = mix(0.45, 1.25, smoothstep(0.15, 0.85, rayNoise));

		float vProfile = smoothstep(0.0, 0.14, h) * exp(-h * 2.8);
		float density  = ribbon * rays * vProfile;

		vec3 lowPink  = vec3(0.72, 0.18, 0.46);
		vec3 midGreen = vec3(0.10, 0.88, 0.46);
		vec3 highRed  = vec3(0.42, 0.14, 0.52);
		vec3 col = mix(lowPink, midGreen, smoothstep(0.02, 0.22, h));
		col      = mix(col, highRed, smoothstep(0.48, 0.92, h));

		float stepWeight = min(dt / shellThick, 0.35);
		accum += col * density * stepWeight;
	}

	return accum * kAuroraStrength;
}

void main() {
	vec2 clipCoord = inUV * 2.0 - 1.0;
	vec4 viewRay = uInvProjMatrix * vec4(clipCoord, 1.0, 1.0);
	vec3 worldRay = normalize((uInvViewMatrix * vec4(viewRay.xy, -1.0, 0.0)).xyz);

	float r = getCameraPlanetRadiusKM();
	float muHorizon = getPlanetHorizonMu(r);

	vec3  sunDir = normalize(push.sunDirAndAureole.xyz);
	vec3  sunRadiance = 10000*push.sunRadianceAndSkyExp.xyz;
	float sunAureoleStrength = u_sunAureoleStrength;

	// 1. Sky Radiance from SkyViewLUT (sun-concentrated & horizon-anchored)
	vec3 skyRadiance = sampleSkyView(push.skyViewIndex, worldRay, sunDir, r);

	// 2. Sun Disc with Humidity-Driven Aureole
	float localHumidity = 0.0;
	if (isValidAtmosphereTexture(push.weatherStorageIdx)) {
		localHumidity = SAMPLE_LINEAR(push.weatherStorageIdx, worldToWeatherUV(getCameraPos().xz)).b;
	}

	vec3 sunUp = vec3(0, 1, 0);
	vec3 sunRight = normalize(cross(sunUp, sunDir));
	if (length(sunRight) < 0.001)
		sunRight = vec3(1, 0, 0);
	sunUp = cross(sunDir, sunRight);

	float rayLocalX = dot(worldRay, sunRight);
	float rayLocalY = dot(worldRay, sunUp);
	float rayLocalZ = dot(worldRay, sunDir);

	float sunHorizonDist = max(0.0, sunDir.y - muHorizon);
	float atmosphericRefraction = 1.0 + 0.6 * exp(-sunHorizonDist * 10.0);
	float flattenedY = rayLocalY * atmosphericRefraction;

	float distSq = rayLocalX * rayLocalX + flattenedY * flattenedY;
	float distToSun = sqrt(max(0.0, distSq));
	float sunAngularRadius = 0.02;

	float aureoleNoise = pow((fbm_astral(vec3(rayLocalX * 3.0, rayLocalY * 3.0, uTime * 0.01)) * 0.5) + 1.5, 3.0) / (1.0 + distSq);
	float hazeHumidity = localHumidity * aureoleNoise;
	float aureoleScale = 1.1 + smoothstep(0.0, 1.0, hazeHumidity * sunAureoleStrength);
	float aureole =
		exp(-distToSun * (45.0 / aureoleScale)) * sunAureoleStrength * 3.5 * (1.3 + 1.75 * hazeHumidity);

	float sunMask = 1.0 - smoothstep(
		(sunAngularRadius - 0.001) * (sunAngularRadius - 0.001),
		sunAngularRadius * sunAngularRadius,
		distSq
	);
	sunMask += aureole;

	// Solar flares/prominences
	float theta = atan(rayLocalY, rayLocalX);
	float r_sun = length(vec2(rayLocalX, rayLocalY));
	vec3 warpPos = vec3(rayLocalX * 25.0 * solar_flare_scale, rayLocalY * 25.0 * solar_flare_scale, uTime * 0.1 * solar_flare_speed);
	float angleWarp = snoise3d(warpPos) * 0.5;
	float distWarp = snoise3d(warpPos + vec3(19.0, 29.0, 37.0)) * 0.06;

	vec2 cellCoords = vec2((theta + angleWarp) * 6.5, (r_sun + distWarp - uTime * 0.06 * solar_flare_speed) * 18.0 * solar_flare_scale);
	float voronoiDist = voronoiDistanceToEdgeSky(cellCoords);
	float filament = 1.0 - smoothstep(0.0, 0.09, voronoiDist);
	float loopArc = smoothstep(0.04, 0.45, voronoiDist);
	float prominence = max(filament * 0.95, loopArc * 0.2);
	float flareDecay = exp(-max(0.0, r_sun - sunAngularRadius) * (14.0 / solar_flare_scale));
	sunMask += prominence * flareDecay * solar_flare_strength * 2.0;

	sunMask = (sunMask * (1.0 + sunMask * 0.05)) / (1.0 + sunMask * 0.06);
	sunMask *= step(0.0, rayLocalZ);

	vec3 sunTransmittance = sampleAtmosphereTransmittance(push.transmittanceIndex, r, sunDir.y);
	vec3 sunDisc = sunRadiance * sunMask * sunTransmittance;

// 3. Stars, Airglow & Aurora (fade naturally under daylight/twilight)
	float skyBrightness  = max(max(skyRadiance.r, skyRadiance.g), skyRadiance.b);
	float starVisibility = 1.0 - smoothstep(0.05, 0.5, skyBrightness);
	float nightMask      = 1.0 - smoothstep(0.02, 0.35, skyBrightness);
	float pixelAngle     = max(length(fwidth(worldRay)), 0.0008);

	vec3 skyTransmittance = vec3(0.0);
	vec3 spaceBackground  = vec3(0.0);
	vec3 nightGlow        = vec3(0.0);

	if (starVisibility > 0.0 || nightMask > 0.0) {
		skyTransmittance = sampleAtmosphereTransmittance(push.transmittanceIndex, r, max(worldRay.y, muHorizon + 0.001));
		if (any(greaterThan(skyTransmittance, vec3(0.0)))) {
			if (starVisibility > 0.0) {
				spaceBackground = computeStars(worldRay, uTime, pixelAngle) * skyTransmittance * starVisibility;
			}
			if (nightMask > 0.0) {
				vec3 ro = vec3(0.0, r, 0.0);
				vec3 airglow = computeAirglow(ro, worldRay, kEarthRadius, uTime);
				vec3 aurora  = computeAurora(ro, worldRay, kEarthRadius, uTime);
				nightGlow = (airglow + aurora) * skyTransmittance * nightMask;
			}
		}
	}

	// 4. Moon Disc (spherical normal, Lommel-Seeliger regolith shading, maria/crater texture)
	vec3  moonDir           = normalize(push.moonDirAndCirrus.xyz);
	float moonAngularRadius = 0.018;

	vec3 refUp     = (abs(moonDir.y) > 0.99) ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
	vec3 moonRight = normalize(cross(refUp, moonDir));
	vec3 moonUp    = cross(moonDir, moonRight);

	float moonLocalX      = dot(worldRay, moonRight);
	float moonLocalY      = dot(worldRay, moonUp);
	float moonLocalZ      = dot(worldRay, moonDir);
	float moonHorizonDist = max(0.0, moonDir.y - muHorizon);
	float moonFlattenedY  = moonLocalY * (1.0 + 0.6 * exp(-moonHorizonDist * 10.0));

	vec2  moonDiskUV = vec2(moonLocalX, moonFlattenedY) / moonAngularRadius;
	float r2         = dot(moonDiskUV, moonDiskUV);
	float aa         = max(fwidth(r2), 0.02);
	float moonMask   = (1.0 - smoothstep(1.0 - aa, 1.0, r2)) * step(0.0, moonLocalZ);
	moonMask *= smoothstep(muHorizon - 0.002, muHorizon + 0.003, worldRay.y);

	vec3 moonDisc = vec3(0.0);
	if (moonMask > 0.001) {
		float z            = sqrt(max(0.0, 1.0 - r2));
		vec3  moonLocalPos = vec3(moonDiskUV.x, moonDiskUV.y, z);
		// Outward normal faces camera (-moonDir), not +moonDir
		vec3  moonNormal   = normalize(moonDiskUV.x * moonRight + moonDiskUV.y * moonUp - z * moonDir);

		vec3 lunarAlbedo;
		vec2 lunarBump = sampleMoonSurface(moonLocalPos, lunarAlbedo);
		vec3 N         = normalize(moonNormal + lunarBump.x * moonRight + lunarBump.y * moonUp);

		float mu0            = max(0.0, dot(N, sunDir));
		float mu             = max(1e-3, dot(N, -worldRay));
		float lommelSeeliger = (mu0 / (mu0 + mu)) * 2.0;
		float terminator     = smoothstep(-0.02, 0.05, dot(moonNormal, sunDir));
		float direct         = mix(mu0, lommelSeeliger, 0.85) * terminator;

		// Opposition surge boosts radiance near Full Moon (area falloff is already geometric)
		float cosPhase   = clamp(dot(-moonDir, sunDir), -1.0, 1.0);
		float illumFrac  = 0.5 * (1.0 + cosPhase);
		float phaseAngle = acos(cosPhase);
		float surge      = 0.65 * (1.0 + 0.55 * exp(-phaseAngle * 4.5));

		// Earthshine peaks at thin crescent and vanishes under bright daytime sky
		float earthshineMask = pow(1.0 - illumFrac, 1.5) * starVisibility;
		vec3  earthshine     = vec3(0.32, 0.42, 0.62) * 0.015 * earthshineMask * lunarAlbedo;

		vec3 moonBaseRadiance  = vec3(0.14, 0.145, 0.16) * push.sunRadianceAndSkyExp.w;
		vec3 moonTransmittance = sampleAtmosphereTransmittance(push.transmittanceIndex, r, max(worldRay.y, muHorizon + 0.001));
		moonDisc = moonBaseRadiance * (lunarAlbedo * direct * surge + earthshine) * moonMask * moonTransmittance;
	}

	// outColor = vec4(step(100000.0, length(sunRadiance)), 0, 0, 1.0);
	// Solid moon disk occludes background stars; airglow/aurora sit in front in the upper atmosphere
	outColor = vec4(skyRadiance + sunDisc + (spaceBackground * (1.0 - moonMask)) + moonDisc + nightGlow, 1.0);
}
