#ifndef ATMOSPHERE_AERIAL_PERSPECTIVE_GLSL
#define ATMOSPHERE_AERIAL_PERSPECTIVE_GLSL

#include "common.glsl" // atmosphere/common.glsl

struct AtmosphereSample {
	vec3  inScattering;
	vec3  transmittance;
	vec3  cloudRadiance;
	float cloudCoverage;
	float opticalDepth;
};

AtmosphereSample atmosphereSampleDefault() {
	return AtmosphereSample(vec3(0.0), vec3(1.0), vec3(0.0), 0.0, 0.0);
}

struct AtmosphereRay {
	vec3  originKM;
	vec3  direction;
	float distanceKM;
	vec3  sunDir;
	vec3  sunRadiance;
	vec3  moonDir;
	vec3  moonRadiance;
	float multiScatScale;
	uint  transmittanceIndex;
	uint  multiScatteringIndex;
	uint  steps;
};

vec3 evaluateVolumetricVisibility(vec3 posKM, vec3 lightDir) {
	return vec3(1.0);
}

AtmosphereSample marchAtmosphereSegment(AtmosphereRay ray, float t0KM, float t1KM, uint steps) {
	AtmosphereSample result = atmosphereSampleDefault();

	float segmentLength = t1KM - t0KM;
	if (segmentLength <= 0.0 || steps == 0u) {
		return result;
	}

	float dt = segmentLength / float(steps);
	vec3  L = vec3(0.0);
	vec3  T = vec3(1.0);

	float cosThetaSun = dot(ray.direction, ray.sunDir);
	float cosThetaMoon = dot(ray.direction, ray.moonDir);
	bool  hasMoon = length(ray.moonRadiance) > 0.00001;

	for (uint i = 0u; i < steps; ++i) {
		float t = t0KM + (float(i) + 0.5) * dt;
		vec3  p = ray.originKM + ray.direction * t;
		float r = length(p);
		float h = r - kEarthRadius;

		Sampling s = getAtmosphereProperties(h);
		float multiScatAirWeight = 1.0 - s.waterBlend;

		float cosSun = dot(normalize(p), ray.sunDir);
		vec3  Ts = sampleAtmosphereTransmittance(ray.transmittanceIndex, r, cosSun);
		vec3  multiScatSun = sampleMultiScattering(ray.multiScatteringIndex, r, cosSun) * ray.multiScatScale * multiScatAirWeight;
		vec3  phaseSun = s.rayleigh * rayleighPhase(cosThetaSun) + (s.mie + s.fogScattering) * miePhase(cosThetaSun);
		vec3  visSun = evaluateVolumetricVisibility(p, ray.sunDir);
		vec3  totalScat = s.rayleigh + s.mie + s.fogScattering;

		vec3 source = (phaseSun * Ts * visSun + multiScatSun * totalScat) * ray.sunRadiance;

		if (hasMoon) {
			float cosMoon = dot(normalize(p), ray.moonDir);
			vec3  Tm = sampleAtmosphereTransmittance(ray.transmittanceIndex, r, cosMoon);
			vec3  multiScatMoon =
				sampleMultiScattering(ray.multiScatteringIndex, r, cosMoon) * ray.multiScatScale * multiScatAirWeight;
			vec3 phaseMoon =
				s.rayleigh * rayleighPhase(cosThetaMoon) + (s.mie + s.fogScattering) * miePhase(cosThetaMoon);
			vec3 visMoon = evaluateVolumetricVisibility(p, ray.moonDir);

			source += (phaseMoon * Tm * visMoon + multiScatMoon * totalScat) * ray.moonRadiance;
		}

		vec3 stepTransmittance = exp(-s.extinction * dt);
		vec3 integralWeight = (vec3(1.0) - stepTransmittance) / max(s.extinction, vec3(1e-6));

		L += T * source * integralWeight;
		T *= stepTransmittance;
	}

	result.inScattering = L;
	result.transmittance = T;
	result.opticalDepth = -log(max(1e-6, dot(T, vec3(0.2126, 0.7152, 0.0722))));
	return result;
}

AtmosphereSample combineAtmosphere(AtmosphereSample near, AtmosphereSample far) {
	AtmosphereSample r;
	r.inScattering = near.inScattering + near.transmittance * far.inScattering;
	r.transmittance = near.transmittance * far.transmittance;
	r.cloudRadiance = near.cloudRadiance + near.transmittance * far.cloudRadiance;
	r.cloudCoverage = near.cloudCoverage + (1.0 - near.cloudCoverage) * far.cloudCoverage;
	r.opticalDepth = near.opticalDepth + far.opticalDepth;
	return r;
}

AtmosphereSample evaluateAtmosphere(AtmosphereRay ray) {
	float waterLevelKM = u_waterLevel / 1000.0;
	float camAltKM = ray.originKM.y - kEarthRadius;

	bool  crossesWater = abs(ray.direction.y) > 1e-6;
	float tCrossKM = crossesWater ? (waterLevelKM - camAltKM) / ray.direction.y : -1.0;

	if (crossesWater && tCrossKM > 1e-6 && tCrossKM < ray.distanceKM) {
		uint stepsNear = max(8u, ray.steps / 2u);
		uint stepsFar = max(8u, ray.steps - stepsNear);
		AtmosphereSample nearSeg = marchAtmosphereSegment(ray, 0.0, tCrossKM, stepsNear);
		AtmosphereSample farSeg = marchAtmosphereSegment(ray, tCrossKM, ray.distanceKM, stepsFar);
		return combineAtmosphere(nearSeg, farSeg);
	}

	return marchAtmosphereSegment(ray, 0.0, ray.distanceKM, max(1u, ray.steps));
}

// Pulls distant aerial perspective toward the true SkyViewLUT radiance using u_skyConvergence.
AtmosphereSample applySkyConvergence(AtmosphereSample s, uint skyViewIndex, vec3 worldRay, vec3 sunDir, float r_km) {
	if (u_skyConvergence <= 0.0 || !isValidAtmosphereTexture(skyViewIndex)) {
		return s;
	}
	vec3 skyTarget = sampleSkyView(skyViewIndex, worldRay, sunDir, r_km) * (vec3(1.0) - s.transmittance);
	float opacity = clamp(1.0 - dot(s.transmittance, vec3(0.3333)), 0.0, 1.0);
	s.inScattering = mix(s.inScattering, skyTarget, u_skyConvergence * opacity * opacity);
	return s;
}

vec3 applyAtmosphere(AtmosphereSample s, vec3 sceneRadiance) {
	vec3 fogged = sceneRadiance * s.transmittance + s.inScattering;
	return mix(fogged, s.cloudRadiance, s.cloudCoverage);
}

#endif // ATMOSPHERE_AERIAL_PERSPECTIVE_GLSL
