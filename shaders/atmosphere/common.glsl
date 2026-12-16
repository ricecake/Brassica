#ifndef ATMOSPHERE_COMMON_GLSL
#define ATMOSPHERE_COMMON_GLSL

#include "../common.glsl"
#include "../bindless.glsl"

const float kEarthRadius = FAKE_PLANET_RADIUS / 1000.0; // 600.0 km
const float kMultiScatMinCosSun = -0.57;
const float kMultiScatHorizonU  = 0.30;
const float kSkyViewAzimuthWarp = 6.0;
const float kSkyViewHorizonV    = 0.15;
const float kFroxelExpAlpha     = 3.5;
const float kFroxelCascadeRanges[3] = float[3](300.0, 3000.0, 100000.0);

layout(std140, set = 0, binding = 4) uniform AtmosphereUBO {
	vec3  rayleighScatteringBase;
	float rayleighScaleHeight;
	vec3  ozoneAbsorptionBase;
	float mieScaleHeight;
	vec3  hazeColor;
	float mieScatteringBase;
	float mieExtinctionBase;
	float rayleighScale;
	float mieScale;
	float mieAnisotropy;
	float atmosphereHeight;
	float hazeDensity;
	float hazeHeight;
	float waterLevel;
	float waterBlendDepth;
	vec3  waterScatteringBase;
	float waterScale;
	vec3  waterExtinctionBase;
	float skyConvergenceStrength;

	float cloudPhaseG1;
	float cloudPhaseG2;
	float cloudPhaseAlpha;
	float cloudPhaseIsotropic;
	float ambientBeerPowderScale;
	float directBeerPowderScale;
	float cloudPowderMultiplier;
	float cloudPowderLocalScale;
	float cloudBeerPowderMix;
	float cloudShadowOpticalDepthMultiplier;
	float cloudSunLightScale;
	float cloudMoonLightScale;
	float cirrusOpacity;
	float cloudFlowSpeed;
	float cloudFlowDirection;
	float cloudFlowHeightScale;
	vec3  cloudColor;
	float cloudExtinctionScale;
	vec3  cloudExtinctionColor;
	vec3  cloudAlbedo;
	float lightningFrequencyScale;
	float lightningIntensityScale;
	float sunAureoleStrength;
	float colorVarianceScale;
	float colorVarianceStrength;

	float fogDensity;
	float fogHeightFalloff;
	float fogBaseHeight;
	float mieHumidityBoost;

	float lightningSpawnRadius;
	float lightningStormThreshold;
	float lightningCloudGlowRadius;
	float lightningCloudFlashRadius;
	uint  lightningIgnoreWeather;
	float lightningGroundStrikeChance;
	float lightningGroundFlashRadius;
	float lightningLifetimeScale;
	vec3  lightningBaseColor;
	vec3  lightningHumidColor;
	vec3  lightningDustyColor;
	float lightningColorVariance;
}
u_atmosphere;

#define kRayleighScattering u_atmosphere.rayleighScatteringBase
#define kRayleighScaleHeight u_atmosphere.rayleighScaleHeight
#define kOzoneAbsorption u_atmosphere.ozoneAbsorptionBase
#define kMieScaleHeight u_atmosphere.mieScaleHeight
#define hazeColor u_atmosphere.hazeColor
#define kMieScattering vec3(u_atmosphere.mieScatteringBase)
#define kMieExtinction vec3(u_atmosphere.mieExtinctionBase)
#define u_rayleighScale u_atmosphere.rayleighScale
#define u_mieScale u_atmosphere.mieScale
#define u_mieAnisotropy u_atmosphere.mieAnisotropy
#define kAtmosphereHeight u_atmosphere.atmosphereHeight
#define u_hazeDensity u_atmosphere.hazeDensity
#define u_hazeHeight u_atmosphere.hazeHeight
#define u_waterLevel u_atmosphere.waterLevel
#define u_waterBlendDepth u_atmosphere.waterBlendDepth
#define kWaterScattering u_atmosphere.waterScatteringBase
#define u_waterScale u_atmosphere.waterScale
#define kWaterExtinction u_atmosphere.waterExtinctionBase
#define u_skyConvergence u_atmosphere.skyConvergenceStrength
#define kTopRadius (kEarthRadius + kAtmosphereHeight)

#define u_cloudPhaseG1 u_atmosphere.cloudPhaseG1
#define u_cloudPhaseG2 u_atmosphere.cloudPhaseG2
#define u_cloudPhaseAlpha u_atmosphere.cloudPhaseAlpha
#define u_cloudPhaseIsotropic u_atmosphere.cloudPhaseIsotropic
#define u_ambientBeerPowderScale u_atmosphere.ambientBeerPowderScale
#define u_directBeerPowderScale u_atmosphere.directBeerPowderScale
#define u_cloudPowderMultiplier u_atmosphere.cloudPowderMultiplier
#define u_cloudPowderLocalScale u_atmosphere.cloudPowderLocalScale
#define u_cloudBeerPowderMix u_atmosphere.cloudBeerPowderMix
#define u_cloudShadowOpticalDepthMultiplier u_atmosphere.cloudShadowOpticalDepthMultiplier
#define u_cloudSunLightScale u_atmosphere.cloudSunLightScale
#define u_cloudMoonLightScale u_atmosphere.cloudMoonLightScale
#define u_cirrusOpacity u_atmosphere.cirrusOpacity
#define u_cloudFlowSpeed u_atmosphere.cloudFlowSpeed
#define u_cloudFlowDirection u_atmosphere.cloudFlowDirection
#define u_cloudFlowHeightScale u_atmosphere.cloudFlowHeightScale
#define u_cloudColor u_atmosphere.cloudColor
#define u_cloudExtinctionScale u_atmosphere.cloudExtinctionScale
#define u_cloudExtinctionColor u_atmosphere.cloudExtinctionColor
#define u_cloudAlbedo u_atmosphere.cloudAlbedo
#define u_lightningFrequencyScale u_atmosphere.lightningFrequencyScale
#define u_lightningIntensityScale u_atmosphere.lightningIntensityScale
#define u_sunAureoleStrength u_atmosphere.sunAureoleStrength
#define u_colorVarianceScale u_atmosphere.colorVarianceScale
#define u_colorVarianceStrength u_atmosphere.colorVarianceStrength
#define u_fogDensity u_atmosphere.fogDensity
#define u_fogHeightFalloff u_atmosphere.fogHeightFalloff
#define u_fogBaseHeight u_atmosphere.fogBaseHeight
#define u_mieHumidityBoost u_atmosphere.mieHumidityBoost
#define u_lightningSpawnRadius u_atmosphere.lightningSpawnRadius
#define u_lightningStormThreshold u_atmosphere.lightningStormThreshold
#define u_lightningCloudGlowRadius u_atmosphere.lightningCloudGlowRadius
#define u_lightningCloudFlashRadius u_atmosphere.lightningCloudFlashRadius
#define u_lightningIgnoreWeather u_atmosphere.lightningIgnoreWeather
#define u_lightningGroundStrikeChance u_atmosphere.lightningGroundStrikeChance
#define u_lightningGroundFlashRadius u_atmosphere.lightningGroundFlashRadius
#define u_lightningLifetimeScale u_atmosphere.lightningLifetimeScale
#define u_lightningBaseColor u_atmosphere.lightningBaseColor
#define u_lightningHumidColor u_atmosphere.lightningHumidColor
#define u_lightningDustyColor u_atmosphere.lightningDustyColor
#define u_lightningColorVariance u_atmosphere.lightningColorVariance

bool isValidAtmosphereTexture(uint index) {
	return index > 0u && index != 0xFFFFu && index != 0xFFFFFFFFu;
}

vec3 getPlanetCenter() {
	return vec3(uCameraPosition.x, -FAKE_PLANET_RADIUS, uCameraPosition.z);
}

float getCameraPlanetRadiusKM() {
	return kEarthRadius + max(0.0, uCameraPosition.y * 0.001);
}

// Parabolic spherical-world curvature drop-off relative to a given camera XZ (metres).
// Shared by terrain, clouds, and volumetric froxels so curved-space positions and temporal
// reprojection agree on the same planet curvature.
float worldCurvatureDropOff(vec2 worldXZ, vec2 camXZ) {
	vec2 flatXZ = worldXZ - camXZ;
	return dot(flatXZ, flatXZ) / (2.0 * FAKE_PLANET_RADIUS);
}

// Converts a current-frame curved-space world position (which has current-camera curvature
// drop-off baked in) to its corresponding previous-frame curved-space position for projection
// with uPreviousViewProjMatrix.
vec3 reprojectCurvedWorldPos(vec3 currCurvedPos) {
	float currDrop = worldCurvatureDropOff(currCurvedPos.xz, uCameraPosition.xz);
	float prevDrop = worldCurvatureDropOff(currCurvedPos.xz, uPreviousCameraPosition.xz);
	return vec3(currCurvedPos.x, currCurvedPos.y + currDrop - prevDrop, currCurvedPos.z);
}

vec2 worldToWeatherUV(vec2 worldXZ) {
	float worldExtent = 2.0 * FAKE_PLANET_RADIUS * PI;
	return fract((worldXZ / worldExtent) + 0.5);
}

vec3 evaluateTerrainBounceAlbedo(float snowFraction) {
	return mix(vec3(0.18, 0.16, 0.12), vec3(0.85, 0.88, 0.92), clamp(snowFraction, 0.0, 1.0));
}

float froxelNormToDist(float zNorm, float maxDist, float alpha) {
	return maxDist * (exp(alpha * zNorm) - 1.0) / (exp(alpha) - 1.0);
}

float froxelDistToNorm(float dist, float maxDist, float alpha) {
	float normDist = clamp(dist / maxDist, 0.0, 1.0);
	return log(1.0 + normDist * (exp(alpha) - 1.0)) / alpha;
}

bool intersectSphere(vec3 ro, vec3 rd, float radius, out float t0, out float t1) {
	float b = dot(ro, rd);
	float rLen = length(ro);
	float c = (rLen - radius) * (rLen + radius);
	float det = b * b - c;
	if (det < 0.0)
		return false;
	det = sqrt(det);
	t0 = -b - det;
	t1 = -b + det;
	return true;
}

bool intersectCloudShell(vec3 ro, vec3 rd, float radius, float height, float thickness, out float t_start1, out float t_end1, out float t_start2, out float t_end2) {
	float R_earth = radius;
	float R_floor = R_earth + height;
	float R_ceiling = R_floor + thickness;

	vec3 earthCenter = vec3(uCameraPosition.x, -R_earth, uCameraPosition.z);
	vec3 relRo = ro - earthCenter;

	t_start1 = 0.0;
	t_end1 = -1.0;
	t_start2 = 0.0;
	t_end2 = -1.0;

	float t_out0, t_out1;
	if (!intersectSphere(relRo, rd, R_ceiling, t_out0, t_out1) || t_out1 <= 0.0) {
		return false;
	}

	float t_e0, t_e1;
	bool hits_earth = intersectSphere(relRo, rd, R_earth, t_e0, t_e1) && (t_e0 > 0.0);
	float t_max = hits_earth ? t_e0 : t_out1;

	float t_c_entry = max(0.0, t_out0);
	float t_c_exit  = min(t_out1, t_max);

	if (t_c_entry >= t_c_exit) {
		return false;
	}

	float t_in0, t_in1;
	if (intersectSphere(relRo, rd, R_floor, t_in0, t_in1)) {
		if (t_in0 < 0.0) {
			float ts = max(t_c_entry, t_in1);
			float te = t_c_exit;
			if (ts < te) {
				t_start1 = ts;
				t_end1 = te;
				return true;
			}
			return false;
		} else {
			float ts1 = t_c_entry;
			float te1 = min(t_c_exit, t_in0);
			if (ts1 < te1) {
				t_start1 = ts1;
				t_end1 = te1;
			}

			float ts2 = max(t_c_entry, t_in1);
			float te2 = t_c_exit;
			if (ts2 < te2) {
				if (t_start1 >= t_end1) {
					t_start1 = ts2;
					t_end1 = te2;
				} else {
					t_start2 = ts2;
					t_end2 = te2;
				}
			}

			return (t_start1 < t_end1) || (t_start2 < t_end2);
		}
	} else {
		t_start1 = t_c_entry;
		t_end1 = t_c_exit;
		return t_start1 < t_end1;
	}
}

bool intersectCloudShell(vec3 ro, vec3 rd, float radius, float height, float thickness, out float t_start, out float t_end) {
	float t_s1, t_e1, t_s2, t_e2;
	if (intersectCloudShell(ro, rd, radius, height, thickness, t_s1, t_e1, t_s2, t_e2)) {
		if (t_s1 < t_e1) {
			t_start = t_s1;
			t_end = t_e1;
			return true;
		} else if (t_s2 < t_e2) {
			t_start = t_s2;
			t_end = t_e2;
			return true;
		}
	}
	t_start = 1e10;
	t_end = -1e10;
	return false;
}

float getRayleighDensity(float h) {
	return exp(-max(0.0, h) / kRayleighScaleHeight);
}

float getMieDensity(float h) {
	return exp(-max(0.0, h) / kMieScaleHeight);
}

float getOzoneDensity(float h) {
	return max(0.0, 1.0 - abs(max(0.0, h) - 25.0) / 15.0);
}

float getExponentialFogDensity(float h) {
	return exp(-max(0.0, h) / max(0.001, u_hazeHeight)) * u_hazeDensity;
}

struct Sampling {
	vec3  rayleigh;
	vec3  mie;
	vec3  extinction;
	vec3  fogScattering;
	float waterBlend;
};

vec3 getWaterExtinctionPerMeter() {
	return kWaterExtinction * 0.001 * u_waterScale;
}

vec3 getWaterScatteringPerMeter() {
	return kWaterScattering * 0.001 * u_waterScale;
}

Sampling getAtmosphereProperties(float h, float waterLevelKM) {
	float rd = getRayleighDensity(h);
	float md = getMieDensity(h);
	float od = getOzoneDensity(h);
	float fd = getExponentialFogDensity(h);

	Sampling s;
	s.rayleigh = kRayleighScattering * rd * u_rayleighScale;
	s.mie = hazeColor * (kMieScattering * md * u_mieScale);
	s.fogScattering = hazeColor * fd;
	vec3 airExtinction = s.rayleigh + hazeColor * (kMieExtinction * md * u_mieScale) + kOzoneAbsorption * od + s.fogScattering;

	if (h < waterLevelKM) {
		float depth = waterLevelKM - h;
		float blendKM = max(1e-6, u_waterBlendDepth / 1000.0);
		float wFactor = clamp(depth / blendKM, 0.0, 1.0);
		vec3  wScat = kWaterScattering * u_waterScale;
		vec3  wExt = kWaterExtinction * u_waterScale;

		s.rayleigh = mix(s.rayleigh, vec3(0.0), wFactor);
		s.mie = mix(s.mie, wScat, wFactor);
		s.fogScattering = mix(s.fogScattering, vec3(0.0), wFactor);
		s.extinction = mix(airExtinction, wExt, wFactor);
		s.waterBlend = wFactor;
	} else {
		s.extinction = airExtinction;
		s.waterBlend = 0.0;
	}

	return s;
}

Sampling getAtmosphereProperties(float h) {
	return getAtmosphereProperties(h, u_waterLevel / 1000.0);
}

float rayleighPhase(float cosTheta) {
	return 3.0 / (16.0 * PI) * (1.0 + cosTheta * cosTheta);
}

float henyeyGreensteinPhase(float cosTheta, float g) {
	float gClamped = clamp(g, -0.99, 0.99);
	float g2 = gClamped * gClamped;
	return (1.0 - g2) / (4.0 * PI * pow(max(1e-4, 1.0 + g2 - 2.0 * gClamped * cosTheta), 1.5));
}

float miePhase(float cosTheta) {
	return henyeyGreensteinPhase(cosTheta, u_mieAnisotropy);
}

float dualLobePhase(float cosTheta, float gFwd, float gBack, float lobeMix) {
	return mix(henyeyGreensteinPhase(cosTheta, gBack), henyeyGreensteinPhase(cosTheta, gFwd), lobeMix);
}

float getPlanetHorizonMu(float r) {
	float rSafe = max(r, kEarthRadius);
	return -sqrt(max(0.0, 1.0 - (kEarthRadius * kEarthRadius) / (rSafe * rSafe)));
}

void worldPosToPlanetRadiusMu(vec3 worldPos, vec3 sunDir, out float r_km, out float mu) {
	vec3 toPoint = worldPos - getPlanetCenter();
	float r_m = length(toPoint);
	r_km = r_m * 0.001;
	mu = dot(toPoint / max(r_m, 1e-4), sunDir);
}

// --- 1. Transmittance LUT Parameterization ---

vec2 transmittanceToUV(float r, float mu) {
	float rClamped = clamp(r, kEarthRadius, kTopRadius);
	float H   = sqrt(max(0.0, kTopRadius * kTopRadius - kEarthRadius * kEarthRadius));
	float rho = sqrt(max(0.0, rClamped * rClamped - kEarthRadius * kEarthRadius));

	float discriminant = rClamped * rClamped * (mu * mu - 1.0) + kTopRadius * kTopRadius;
	float d = max(0.0, -rClamped * mu + sqrt(max(0.0, discriminant)));

	float dMin = kTopRadius - rClamped;
	float dMax = rho + H;
	float x_mu = (d - dMin) / max(dMax - dMin, 1e-5);
	float x_r  = rho / max(H, 1e-5);

	return clamp(vec2(x_mu, x_r), 0.0, 1.0);
}

void UVToTransmittance(vec2 uv, out float r, out float mu) {
	float x_mu = clamp(uv.x, 0.0, 1.0);
	float x_r  = clamp(uv.y, 0.0, 1.0);

	float H   = sqrt(max(0.0, kTopRadius * kTopRadius - kEarthRadius * kEarthRadius));
	float rho = H * x_r;
	r = sqrt(rho * rho + kEarthRadius * kEarthRadius);

	float dMin = kTopRadius - r;
	float dMax = rho + H;
	float d    = dMin + x_mu * (dMax - dMin);

	mu = (d <= 1e-5) ? 1.0 : clamp((H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
}

vec3 sampleAtmosphereTransmittance(uint index, float r, float mu) {
	if (!isValidAtmosphereTexture(index)) {
		return vec3(1.0);
	}
	float muHorizon = getPlanetHorizonMu(r);
	const float kSolarAngularRadius = 0.00465;
	float limbVisibility = smoothstep(muHorizon - kSolarAngularRadius, muHorizon + kSolarAngularRadius, mu);
	if (limbVisibility <= 0.0) {
		return vec3(0.0);
	}
	vec2 uv = transmittanceToUV(r, max(mu, muHorizon + 1e-5));
	return SAMPLE_LINEAR(index, uv).rgb * limbVisibility;
}

// --- 2. Multi-Scattering LUT Parameterization (Horizon-Concentrated) ---

vec2 multiScatteringToUV(float r, float mu_s) {
	float u;
	if (mu_s < 0.0) {
		float s = clamp(mu_s / kMultiScatMinCosSun, 0.0, 1.0);
		u = kMultiScatHorizonU * (1.0 - sqrt(s));
	} else {
		float s = clamp(mu_s, 0.0, 1.0);
		u = kMultiScatHorizonU + (1.0 - kMultiScatHorizonU) * sqrt(s);
	}
	float v = sqrt(clamp((r - kEarthRadius) / max(kAtmosphereHeight, 1e-4), 0.0, 1.0));
	return clamp(vec2(u, v), 0.0, 1.0);
}

void UVToMultiScattering(vec2 uv, out float r, out float mu_s) {
	float u = clamp(uv.x, 0.0, 1.0);
	float v = clamp(uv.y, 0.0, 1.0);

	if (u < kMultiScatHorizonU) {
		float s = pow(clamp(1.0 - u / kMultiScatHorizonU, 0.0, 1.0), 2.0);
		mu_s = kMultiScatMinCosSun * s;
	} else {
		float s = pow(clamp((u - kMultiScatHorizonU) / (1.0 - kMultiScatHorizonU), 0.0, 1.0), 2.0);
		mu_s = s;
	}
	r = kEarthRadius + (v * v) * kAtmosphereHeight;
}

vec3 sampleMultiScattering(uint index, float r, float mu_s) {
	if (!isValidAtmosphereTexture(index)) {
		return vec3(0.0);
	}
	vec2 uv = multiScatteringToUV(r, mu_s);
	return SAMPLE_LINEAR(index, uv).rgb;
}

// --- 3. Sky-View LUT Parameterization (Horizon-Anchored & Sun-Concentrated) ---

float warpSkyAzimuth(float signedNormAz) {
	float a = abs(signedNormAz);
	return sign(signedNormAz) * log(1.0 + kSkyViewAzimuthWarp * a) / log(1.0 + kSkyViewAzimuthWarp);
}

float invWarpSkyAzimuth(float warped) {
	float a = abs(warped);
	return sign(warped) * (pow(1.0 + kSkyViewAzimuthWarp, a) - 1.0) / kSkyViewAzimuthWarp;
}

vec2 skyViewToUV(vec3 rd, vec3 sunDir, float r_km) {
	float elevation = asin(clamp(rd.y, -1.0, 1.0));
	float horizonElev = asin(clamp(getPlanetHorizonMu(r_km), -1.0, 1.0));

	float v;
	if (elevation >= horizonElev) {
		float aboveSpan = max(PI * 0.5 - horizonElev, 1e-4);
		v = kSkyViewHorizonV + (1.0 - kSkyViewHorizonV) * sqrt(clamp((elevation - horizonElev) / aboveSpan, 0.0, 1.0));
	} else {
		float belowSpan = max(abs(horizonElev) + 0.15, 0.25);
		v = kSkyViewHorizonV - kSkyViewHorizonV * sqrt(clamp((horizonElev - elevation) / belowSpan, 0.0, 1.0));
	}

	float azimuth = atan(rd.x, -rd.z);
	float sunHorizLen = length(sunDir.xz);
	float sunAzimuth = (sunHorizLen > 1e-5) ? atan(sunDir.x, -sunDir.z) : 0.0;
	float deltaAz = mod(azimuth - sunAzimuth + PI, 2.0 * PI) - PI;
	float u = 0.5 + 0.5 * warpSkyAzimuth(clamp(deltaAz / PI, -1.0, 1.0));

	return clamp(vec2(u, v), 0.0, 1.0);
}

vec3 UVToSkyView(vec2 uv, vec3 sunDir, float r_km) {
	float horizonElev = asin(clamp(getPlanetHorizonMu(r_km), -1.0, 1.0));

	float elevation;
	if (uv.y >= kSkyViewHorizonV) {
		float t = (uv.y - kSkyViewHorizonV) / max(1.0 - kSkyViewHorizonV, 1e-4);
		float aboveSpan = max(PI * 0.5 - horizonElev, 1e-4);
		elevation = horizonElev + (t * t) * aboveSpan;
	} else {
		float t = (kSkyViewHorizonV - uv.y) / max(kSkyViewHorizonV, 1e-4);
		float belowSpan = max(abs(horizonElev) + 0.15, 0.25);
		elevation = max(-PI * 0.5, horizonElev - (t * t) * belowSpan);
	}

	float sunHorizLen = length(sunDir.xz);
	float sunAzimuth = (sunHorizLen > 1e-5) ? atan(sunDir.x, -sunDir.z) : 0.0;
	float deltaAz = invWarpSkyAzimuth(clamp(uv.x * 2.0 - 1.0, -1.0, 1.0)) * PI;
	float azimuth = sunAzimuth + deltaAz;

	return vec3(cos(elevation) * sin(azimuth), sin(elevation), -cos(elevation) * cos(azimuth));
}

vec3 sampleSkyView(uint index, vec3 rd, vec3 sunDir, float r_km) {
	if (!isValidAtmosphereTexture(index)) {
		return vec3(0.0);
	}
	vec2 uv = skyViewToUV(rd, sunDir, r_km);
	return SAMPLE_LINEAR(index, uv).rgb;
}

vec3 sampleSkyView(uint index, vec3 rd, vec3 sunDir) {
	return sampleSkyView(index, rd, sunDir, getCameraPlanetRadiusKM());
}

vec3 sampleSkyView(uint index, vec3 rd) {
	return sampleSkyView(index, rd, vec3(0.0, 0.0, -1.0), getCameraPlanetRadiusKM());
}

vec4 evaluateRaymarchedClouds(vec3 rayOrigin, vec3 rayDir, float maxDistance, vec3 sunDir, vec3 sunRadiance) {
	return vec4(0.0, 0.0, 0.0, 0.0);
}

#endif
