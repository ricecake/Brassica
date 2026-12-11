#version 460

#include "helpers/material_system.glsl"
#include "common.glsl"

layout(location = 0) in vec3      vWorldPos;
layout(location = 1) in vec3      vNormal;
layout(location = 2) in vec2      vUv;
layout(location = 5) in vec3 vRestPos;
layout(location = 6) in vec3 vRestNormal;
layout(location = 3) flat in uint vMaterialIndex;
layout(location = 4) flat in uint vMaterialBufferIndex;
layout(location = 7) flat in vec3 vInstanceWind;

layout(location = 0) out vec4 outPosition;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outAlbedo;
layout(location = 3) out vec4 outMaterial;

const float WIND_STRENGTH = 0.85; // 0.0 = calm, 1.0 = steady breeze

// Precision-safe 3D hash (Dave Hoskins)
vec3 hash33(vec3 p3) {
	p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
	p3 += dot(p3, p3.yxz + 33.33);
	return fract((p3.xxy + p3.yxx) * p3.zyx);
}

vec3 rotateNormalRestToWorld(vec3 nPerturbedRest, vec3 nRest, vec3 nWorld) {
	float c = dot(nRest, nWorld);
	if (c < -0.9999) {
		vec3 ortho = abs(nRest.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
		vec3 u = normalize(cross(nRest, ortho));
		return 2.0 * dot(u, nPerturbedRest) * u - nPerturbedRest;
	}
	vec3 axis = cross(nRest, nWorld);
	return normalize(
		nPerturbedRest +
		cross(axis, nPerturbedRest) +
		cross(axis, cross(axis, nPerturbedRest)) / (1.0 + c)
	);
}

// Maps the world-space tangent view vector into vRestPos space (accounting for instance scale,
// rotation, and skeletal bend) and returns the rest-units-per-world-meter scale factor.
vec3 computeRestTangentView(
	vec3      relPos,
	vec3      vRestPos,
	vec3      nWorld,
	vec3      nRest,
	out float restPerWorldMeter
) {
	vec3 Vw = -normalize(relPos);
	vec3 VwTan = Vw - nWorld * dot(Vw, nWorld);
	float vwTanLen = length(VwTan);

	vec3 dPw_dx = dFdx(relPos);
	vec3 dPw_dy = dFdy(relPos);
	vec3 dPr_dx = dFdx(vRestPos);
	vec3 dPr_dy = dFdy(vRestPos);

	float g00 = dot(dPw_dx, dPw_dx);
	float g01 = dot(dPw_dx, dPw_dy);
	float g11 = dot(dPw_dy, dPw_dy);
	float det = g00 * g11 - g01 * g01;

	if (det > 1e-10 && vwTanLen > 1e-4) {
		float b0 = dot(VwTan, dPw_dx);
		float b1 = dot(VwTan, dPw_dy);
		float invDet = 1.0 / det;
		float a = (g11 * b0 - g01 * b1) * invDet;
		float b = (g00 * b1 - g01 * b0) * invDet;

		vec3 VrTan = a * dPr_dx + b * dPr_dy;
		restPerWorldMeter = length(VrTan) / vwTanLen;
		return VrTan;
	}

	// Fallback near silhouette quads where screen derivatives degenerate
	restPerWorldMeter = 1.0;
	vec3 VrFallback = rotateNormalRestToWorld(VwTan, nWorld, nRest);
	return VrFallback - nRest * dot(VrFallback, nRest);
}

// C2-continuous 3D value noise returning vec4(value [0..1], dVal/dx, dVal/dy, dVal/dz)
vec4 valueNoise3Grad(vec3 p) {
	vec3 i = floor(p);
	vec3 f = fract(p);

	vec3 u  = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
	vec3 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

	float v000 = hash33(i + vec3(0.0, 0.0, 0.0)).x;
	float v100 = hash33(i + vec3(1.0, 0.0, 0.0)).x;
	float v010 = hash33(i + vec3(0.0, 1.0, 0.0)).x;
	float v110 = hash33(i + vec3(1.0, 1.0, 0.0)).x;
	float v001 = hash33(i + vec3(0.0, 0.0, 1.0)).x;
	float v101 = hash33(i + vec3(1.0, 0.0, 1.0)).x;
	float v011 = hash33(i + vec3(0.0, 1.0, 1.0)).x;
	float v111 = hash33(i + vec3(1.0, 1.0, 1.0)).x;

	float k0 = v000;
	float k1 = v100 - v000;
	float k2 = v010 - v000;
	float k3 = v001 - v000;
	float k4 = v110 - v010 - v100 + v000;
	float k5 = v011 - v001 - v010 + v000;
	float k6 = v101 - v001 - v100 + v000;
	float k7 = v111 - v011 - v101 - v110 + v100 + v010 + v001 - v000;

	float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z
	          + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x
	          + k7 * u.x * u.y * u.z;

	vec3 grad = du * vec3(
		k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
		k2 + k4 * u.x + k5 * u.z + k7 * u.x * u.z,
		k3 + k5 * u.y + k6 * u.x + k7 * u.x * u.y
	);

	return vec4(val, grad);
}

// Cheap 3D value noise (trilinear-interpolated hash lattice) -- used only to domain-warp the
// leaf cell search below, distinct from hash33's raw per-cell randomness.
vec3 valueNoise3(vec3 p) {
	vec3 i = floor(p);
	vec3 f = fract(p);
	vec3 u = f * f * (3.0 - 2.0 * f);
	return mix(
		mix(mix(hash33(i + vec3(0.0, 0.0, 0.0)), hash33(i + vec3(1.0, 0.0, 0.0)), u.x),
			mix(hash33(i + vec3(0.0, 1.0, 0.0)), hash33(i + vec3(1.0, 1.0, 0.0)), u.x), u.y),
		mix(mix(hash33(i + vec3(0.0, 0.0, 1.0)), hash33(i + vec3(1.0, 0.0, 1.0)), u.x),
			mix(hash33(i + vec3(0.0, 1.0, 1.0)), hash33(i + vec3(1.0, 1.0, 1.0)), u.x), u.y),
		u.z);
}

struct LeafSample {
	vec3  normal;
	vec3  cellId;
	float height;     // [0..1] 1 at leaf center, 0 in deep inter-leaf gaps
	float edgeMask;   // 0 at leaf border/crevice, 1 in leaf interior
	float midrib;     // 1 along center/lateral veins, 0 elsewhere
	float radialDist; // 0 at leaf center, ~1 at tip/edge
};

LeafSample evaluateLeafCanopy(vec3 p, vec3 macroNormal, float warp, float sharpness, float microFade) {
	p += (valueNoise3(p * 0.37) - 0.5) * warp;

	vec3 n    = floor(p);
	vec3 f    = fract(p);
	vec3 base = step(0.5, f) - 1.0;

	float f1Sq       = 64.0;
	float f2Sq       = 64.0;
	vec3  bestId     = vec3(0.0);
	vec3  bestNormal = macroNormal;
	vec3  bestLocalR = vec3(0.0);

	for (int k = 0; k <= 1; k++) {
		for (int j = 0; j <= 1; j++) {
			for (int i = 0; i <= 1; i++) {
				vec3 g         = base + vec3(float(i), float(j), float(k));
				vec3 cellCoord = n + g;
				vec3 o         = 0.15 + 0.70 * hash33(cellCoord);

				vec3 randDir = hash33(cellCoord + 19.19) - 0.5;
				vec3 leafN   = normalize(macroNormal * 0.85 + randDir * 1.3);

				vec3 randT = hash33(cellCoord + 31.7) - 0.5;
				vec3 T     = normalize(randT - leafN * dot(randT, leafN) + vec3(1e-5));
				vec3 B     = cross(leafN, T);

				vec3 r      = g + o - f;
				vec3 localR = vec3(
					dot(r, T) * 0.55,
					dot(r, B) * 1.15,
					dot(r, leafN) * 1.45
				);

				float d2 = dot(localR, localR);
				if (d2 < f1Sq) {
					f2Sq       = f1Sq;
					f1Sq       = d2;
					bestId     = o;
					bestNormal = leafN;
					bestLocalR = localR;
				} else if (d2 < f2Sq) {
					f2Sq = d2;
				}
			}
		}
	}

	float f1 = sqrt(f1Sq);
	float f2 = sqrt(f2Sq);

	// Primary midrib + subtle herringbone lateral veins at close range
	float mainVein = 1.0 - smoothstep(0.0, 0.055, abs(bestLocalR.y));
	float latWave  = abs(sin(bestLocalR.x * 26.0 - abs(bestLocalR.y) * 18.0));
	float latVein  = (1.0 - smoothstep(0.0, 0.14, latWave)) * (1.0 - smoothstep(0.15, 0.48, abs(bestLocalR.y))) * microFade;

	LeafSample res;
	res.normal     = bestNormal;
	res.cellId     = bestId;
	res.height     = clamp(1.0 - f1 * 1.15, 0.0, 1.0);
	res.edgeMask   = smoothstep(0.0, max(sharpness, 1e-4), f2 - f1);
	res.midrib     = clamp(max(mainVein, latVein * 0.55), 0.0, 1.0);
	res.radialDist = clamp(f1, 0.0, 1.0);
	return res;
}

struct BarkSample {
	vec3  normal;
	float height;      // [0..1] 0 = deep fissure floor, 1 = outer weathered plate crest
	float ridgeMask;   // [0..1] outer plate coverage vs inner groove
	float fissureMask; // [0..1] 1 deep inside primary/secondary cracks
	float plateTint;   // [0..1] per-plate weathered bark variation
	float fiberGrain;  // [0..1] close-range vertical cork/wood fiber texture
};

// Evaluates anisotropic 3D cellular bark plates with exact perpendicular bisector gradients
vec4 evalAnisotropicBarkCells(vec3 q, float grooveWidth, out float outPlateTint, out vec3 outGradQ) {
	vec3 n = floor(q);
	vec3 f = fract(q);

	float d1 = 64.0;
	float d2 = 64.0;
	vec3  r1 = vec3(0.0);
	vec3  r2 = vec3(0.1, 0.0, 0.0);
	vec3  id1 = n;

	for (int k = -1; k <= 1; k++) {
		for (int j = -1; j <= 1; j++) {
			for (int i = -1; i <= 1; i++) {
				vec3 g = vec3(float(i), float(j), float(k));
				vec3 cellCoord = n + g;
				vec3 o = 0.14 + 0.72 * hash33(cellCoord);
				vec3 r = g + o - f;
				float d = dot(r, r);
				if (d < d1) {
					d2  = d1;
					r2  = r1;
					d1  = d;
					r1  = r;
					id1 = cellCoord;
				} else if (d < d2) {
					d2 = d;
					r2 = r;
				}
			}
		}
	}

	vec3  edgeVec = r2 - r1;
	float edgeLen = max(length(edgeVec), 1e-4);
	vec3  edgeDir = edgeVec / edgeLen; // Points from plate interior toward fissure
	float dEdge   = max(0.0, dot(0.5 * (r1 + r2), edgeDir));

	vec3 pHash   = hash33(id1 * 3.17 + vec3(11.3, 29.7, 47.1));
	outPlateTint = pHash.x;
	float w      = grooveWidth * mix(0.75, 1.35, pHash.y);

	// Smooth V-groove profile: 0 in fissure center -> 1 on outer bark plate
	float t       = clamp(dEdge / max(w, 1e-4), 0.0, 1.0);
	float profile = t * t * (3.0 - 2.0 * t);
	float dP_dd   = (6.0 * t * (1.0 - t)) / max(w, 1e-4);

	// Slight dome convexity across each bark plate interior
	float f1      = sqrt(d1);
	float plateH  = profile * (0.86 + 0.14 * clamp(1.0 - f1 * 0.9, 0.0, 1.0));
	float fissure = 1.0 - smoothstep(w * 0.15, w * 1.05, dEdge);

	// Exact analytical gradient in q-space: grad_q(dEdge) = -edgeDir
	outGradQ = -dP_dd * edgeDir;
	return vec4(plateH, profile, fissure, dEdge);
}

BarkSample evaluateBarkRidges(
	vec3  p,
	vec3  macroNormal,
	float warp,
	float sharpness,
	float microFade
) {
	// 1. Subtle helical grain twist + vertical stretch along trunk axis (Y)
	const float stretchY = 0.16;
	const float twistK   = 0.22;
	float theta = p.y * twistK;
	float ca = cos(theta);
	float sa = sin(theta);

	vec3 pTwisted = vec3(
		p.x * ca - p.z * sa,
		p.y * stretchY,
		p.x * sa + p.z * ca
	);

	// Jacobian J_twist = d(pTwisted)/d(p)
	mat3 J_twist = mat3(
		vec3(ca, 0.0, sa),
		vec3(-twistK * (p.x * sa + p.z * ca), stretchY, twistK * (p.x * ca - p.z * sa)),
		vec3(-sa, 0.0, ca)
	);

	// 2. Domain warp using analytical C2 noise gradients (zero finite differences)
	vec4 wNx = valueNoise3Grad(pTwisted * 1.6 + vec3(0.0, 0.0, 0.0));
	vec4 wNy = valueNoise3Grad(pTwisted * 1.6 + vec3(17.3, 31.1, 7.9));
	vec4 wNz = valueNoise3Grad(pTwisted * 1.6 + vec3(41.7, 13.5, 23.3));

	float warpAmp = 0.38 * warp;
	vec3  warpVec = (vec3(wNx.x, wNy.x, wNz.x) - 0.5) * warpAmp;

	// Primary interlocking bark plates & deep vertical fissures
	const float primaryFreq = 5.2;
	vec3 q1 = (pTwisted + warpVec) * primaryFreq;

	float grooveW1 = mix(0.16, 0.36, clamp(sharpness * 2.5, 0.0, 1.0));
	float plateTint1;
	vec3  gradQ1;
	vec4  c1 = evalAnisotropicBarkCells(q1, grooveW1, plateTint1, gradQ1);

	// Chain rule back through warp + twist into p-space
	vec3 gradWarpIn = gradQ1 * primaryFreq;
	vec3 gradTwisted = gradWarpIn + warpAmp * 1.6 * (
		gradWarpIn.x * wNx.yzw +
		gradWarpIn.y * wNy.yzw +
		gradWarpIn.z * wNz.yzw
	);
	vec3 gradP = gradTwisted * J_twist;

	float height      = c1.x;
	float ridgeMask   = c1.y;
	float fissureMask = c1.z;
	float plateTint   = plateTint1;

	// 3. Secondary horizontal/diagonal cross-cracks & exfoliating bark scales
	vec3 q2 = vec3(p.x * 9.5, p.y * 5.8, p.z * 9.5) + warpVec * 6.0;
	float plateTint2;
	vec3  gradQ2;
	vec4  c2 = evalAnisotropicBarkCells(q2, 0.22, plateTint2, gradQ2);

	float plateInterior = smoothstep(0.15, 0.75, ridgeMask);
	height      = mix(height, height * (0.68 + 0.32 * c2.x), plateInterior * 0.75);
	fissureMask = max(fissureMask, c2.z * plateInterior * 0.65);
	plateTint   = mix(plateTint, plateTint2, 0.35);
	gradP      += vec3(gradQ2.x * 9.5, gradQ2.y * 5.8, gradQ2.z * 9.5) * (0.42 * plateInterior);

	// 4. Close-range vertical fibrous cork/wood striations (< 8.5m)
	float fiberGrain = 0.5;
	if (microFade > 0.01) {
		vec3 qFiber = vec3(pTwisted.x * 36.0, pTwisted.y * 6.5, pTwisted.z * 36.0);
		vec4 fNoise = valueNoise3Grad(qFiber);
		fiberGrain  = fNoise.x;

		float fiberAmp = 0.18 * microFade * mix(0.4, 1.0, ridgeMask);
		height += (fNoise.x - 0.5) * 0.10 * microFade;
		vec3 gFibTwisted = vec3(fNoise.y * 36.0, fNoise.z * 6.5, fNoise.w * 36.0) * fiberAmp;
		gradP += gFibTwisted * J_twist;
	}

	// Perturb macroNormal strictly along its tangent plane
	vec3 tangentGrad = gradP - macroNormal * dot(gradP, macroNormal);
	vec3 bumped      = normalize(macroNormal - tangentGrad * 0.28);

	BarkSample res;
	res.normal      = bumped;
	res.height      = clamp(height, 0.0, 1.0);
	res.ridgeMask   = ridgeMask;
	res.fissureMask = fissureMask;
	res.plateTint   = plateTint;
	res.fiberGrain  = fiberGrain;
	return res;
}

struct RockSample {
	vec3  normal;
	float height;    // [0..1] 0 = deep fracture seam, 1 = faceted rock face
	float edgeMask;  // 0 at fracture seam, 1 in facet interior
	float facetTint; // [0..1] per-facet mineral variation
	float microPit;  // [0..1] close-range crystalline grain / pitting
};

RockSample evaluateRockFacets(
	vec3  p,
	vec3  macroNormal,
	float warp,
	float sharpness,
	float microFade
) {
	vec4 wNoise = valueNoise3Grad(p * 0.45);
	vec3 pWarped = p + (wNoise.yzw * 0.18 + (wNoise.x - 0.5)) * warp;

	vec3 n = floor(pWarped);
	vec3 f = fract(pWarped);

	float d1 = 64.0;
	float d2 = 64.0;
	vec3  r1 = vec3(0.0);
	vec3  r2 = vec3(0.1, 0.0, 0.0);
	vec3  bestNormal = macroNormal;
	float bestTint   = 0.5;

	for (int k = -1; k <= 1; k++) {
		for (int j = -1; j <= 1; j++) {
			for (int i = -1; i <= 1; i++) {
				vec3 g = vec3(float(i), float(j), float(k));
				vec3 cellCoord = n + g;
				vec3 o = hash33(cellCoord);

				vec3 randDir = normalize(hash33(cellCoord + 7.77) - 0.5);
				vec3 facetN  = normalize(macroNormal * 1.25 + randDir * 0.65);

				vec3 r  = g + o - f;
				float d = dot(r, r);
				if (d < d1) {
					d2         = d1;
					r2         = r1;
					d1         = d;
					r1         = r;
					bestNormal = facetN;
					bestTint   = o.x;
				} else if (d < d2) {
					d2 = d;
					r2 = r;
				}
			}
		}
	}

	vec3  edgeVec = r2 - r1;
	float edgeLen = max(length(edgeVec), 1e-4);
	vec3  edgeDir = edgeVec / edgeLen;
	float dEdge   = max(0.0, dot(0.5 * (r1 + r2), edgeDir));

	float seamW    = max(sharpness, 0.04);
	float edgeMask = smoothstep(0.0, seamW, dEdge);

	// Analytical bevel slope into fracture seam
	float bevelT  = clamp(dEdge / seamW, 0.0, 1.0);
	float dBev_dd = (6.0 * bevelT * (1.0 - bevelT)) / seamW;
	vec3  seamGrad = -dBev_dd * edgeDir * (1.0 - edgeMask);

	float height   = 0.25 + 0.75 * edgeMask;
	float microPit = 0.5;
	vec3  microGrad = vec3(0.0);

	if (microFade > 0.01) {
		vec4 pit = valueNoise3Grad(p * 14.0);
		microPit = pit.x;
		height  += (pit.x - 0.5) * 0.08 * microFade;
		microGrad = pit.yzw * (2.2 * microFade);
	}

	vec3 totalGrad = seamGrad * 0.35 + microGrad;
	vec3 tangentGrad = totalGrad - bestNormal * dot(totalGrad, bestNormal);
	vec3 finalN = normalize(bestNormal - tangentGrad);

	RockSample res;
	res.normal    = finalN;
	res.height    = clamp(height, 0.0, 1.0);
	res.edgeMask  = edgeMask;
	res.facetTint = bestTint;
	res.microPit  = microPit;
	return res;
}

/*
vec3 shadeLeaf() {
	// 4. Per-leaf rotational shimmer (normal perturbation)
	float leafPhase = leaf.cellId.x * 23.7 + leaf.cellId.y * 41.3;
	float leafFreq  = mix(4.5, 8.5, leaf.cellId.z);
	float tiltAngle = sin(iTime * leafFreq + leafPhase) * 0.28 * gust;

	vec3 windTangent = normalize(cross(windDir, leaf.normal) + vec3(1e-4));
	vec3 N = normalize(leaf.normal + windTangent * tiltAngle);

	// 5. Procedural leaf albedo (per-leaf hue shift + vein + canopy depth)
	vec3 deepGreen   = vec3(0.07, 0.22, 0.06);
	vec3 freshGreen  = vec3(0.18, 0.42, 0.11);
	vec3 sunTipGreen = vec3(0.34, 0.52, 0.14);

	vec3 albedo = mix(deepGreen, freshGreen, leaf.cellId.x);
	albedo = mix(albedo, sunTipGreen, leaf.cellId.y * smoothstep(-0.2, 0.8, N_macro.y));
	albedo = mix(albedo, sunTipGreen * 1.15, leaf.midrib * 0.35);

	// 6. Lighting: wrapped diffuse + backlit translucency + waxy leaf specular + crevice AO
	float NdotL     = dot(N, L);
	float wrapDiff  = max(0.0, (NdotL + 0.45) / 1.45);
	float backLight = pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0) * (0.4 + 0.6 * leaf.radialDist);

	// Dappled overhead canopy shadow modulation
	float canopyDapple = 0.85 + 0.15 * sin(dot(worldPos.xz, windDir.xz) * 2.5 - iTime * 3.0);

	// Waxy cuticle specular highlight
	vec3  H    = normalize(L + V);
	float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.22 * leaf.edgeMask;

	// Ambient occlusion in crevices between overlapping leaf cells and underside of hull
	float ao = mix(0.45, 1.0, leaf.edgeMask) * mix(0.65, 1.0, N_macro.y * 0.5 + 0.5);

	vec3 directLight  = sunColor * (wrapDiff + backLight * 0.55) * canopyDapple;
	vec3 ambientLight = skyColor * 0.35 * ao;
	return albedo * (directLight + ambientLight) + sunColor * spec * canopyDapple;
}
*/

void main() {
	MaterialData mat = uMaterialBuffers[nonuniformEXT(vMaterialBufferIndex)].data[vMaterialIndex];

	vec4  baseColor = evaluateGltfBaseColor(mat, vUv);
	vec2  metallicRoughness = evaluateGltfMetallicRoughness(mat, vUv);
	float occlusion = evaluateGltfOcclusion(mat, vUv);

	// vWorldPos is NOT camera-relative, despite this comment's own prior claim -- it's absolute
	// world position. model_render.mesh's outWorldPos (and the old, now-deleted gltf_render.mesh
	// before it) computes a genuinely camera-relative relWorldPos for gl_Position, then adds
	// uCameraPosition.xyz *back* for this varying specifically, same reasoning foliage.mesh's own
	// per-vertex outWorldPos writes do -- but ball.frag/foliage.frag both subtract that camera
	// position back out before writing outPosition, while this shader never did, so every model
	// (procedural decor and literal glTF alike) has been writing absolute position into
	// GBufferPosition. Every GBufferPosition consumer that treats it as relPos and does
	// length(relPos) (the whole cloud_raymarch.comp/cloud_temporal.comp/cloud_composite.frag
	// chain, matching gtao.comp's own explicit "camera-relative" contract comment) was computing
	// distance-from-world-origin instead of distance-from-camera for every model pixel -- on a
	// planet-scale world (R=600000) almost always far larger than any real cloud depth, which
	// defeats cloud occlusion against model-rendered geometry uniformly, across every archetype,
	// regardless of wind/culling/VRS (sgreenhusted confirmed none of those explain it alone).
	vec3 relPos = vWorldPos - uCameraPosition.xyz;
	outPosition = vec4(relPos, 0.0); // w = emissivity; 0.0 matches every non-foliage GBuffer
									  // writer (see foliage.frag's own emissivity fix this session).
									  // Real additive glTF emissive isn't composited here yet --
									  // see material_system.glsl's own comment on why.
	// evaluateLeafCanopy used to run unconditionally for every fragment through this shader --
	// bark, rock, flowers, and real glTF models included -- clobbering their normal and AO.
	// Gated on material_role so only materials explicitly registered for a procedural role get it.
	vec3  nWorld        = normalize(vNormal);
	vec3  nRest         = normalize(vRestNormal);
	vec3  shadingNormal = nWorld;
	float ao            = 1.0;
	float roughness     = metallicRoughness.y;
	float glint         = 0.0;

	float camDist   = length(relPos);
	float microFade = 1.0 - smoothstep(4.5, 10.5, camDist);
	float paraFade  = 1.0 - smoothstep(7.0, 14.0, camDist);

	float restPerWorldMeter = 1.0;
	vec3  vRestTan = vec3(0.0);
	if (paraFade > 0.001 && mat.material_role != MATERIAL_ROLE_STANDARD) {
		vRestTan = computeRestTangentView(relPos, vRestPos, nWorld, nRest, restPerWorldMeter);
	}
	float NdotV = clamp(abs(dot(nWorld, -normalize(relPos))), 0.35, 1.0);

	if (mat.material_role == MATERIAL_ROLE_PROCEDURAL_LEAF) {
		float windSpeed   = length(vInstanceWind);
		vec3  windDir     = windSpeed > 1e-4 ? (vInstanceWind / windSpeed) : vec3(1.0, 0.0, 0.0);
		vec3  wPosWrapped = mod(vWorldPos, 64.0);

		vec3  worldWiggle   = (valueNoise3(wPosWrapped * 2.5 - windDir * 2.5) - 0.5) * 0.5 * clamp(windSpeed, 0.0, 1.5);
		vec3  leafSamplePos = vRestPos * mat.noise_scale + worldWiggle;
		float distFade      = 1.0 - smoothstep(50.0, 75.0, camDist);

		if (distFade > 0.001) {
			LeafSample ls = evaluateLeafCanopy(leafSamplePos, nRest, mat.noise_warp, mat.noise_sharpness, microFade);

			// Offset-limited parallax shifts outer leaves across deeper interior canopy leaves
			if (paraFade > 0.001) {
				float leafDepth = 0.028 * paraFade * restPerWorldMeter * mat.noise_scale;
				vec3  shiftedP  = leafSamplePos - (vRestTan / NdotV) * (1.0 - ls.height) * leafDepth;
				ls = evaluateLeafCanopy(shiftedP, nRest, mat.noise_warp, mat.noise_sharpness, microFade);
			}

			float leafPhase  = ls.cellId.x * 23.7 + ls.cellId.y * 41.3;
			float worldPhase = dot(wPosWrapped, windDir * 0.25 + vec3(1.7, 2.3, 1.9)) + leafPhase;
			float tiltAngle  = sin(worldPhase) * 0.25 * clamp(windSpeed, 0.0, 1.5);

			vec3 flutterAxis = normalize(cross(nRest, vec3(0.0, 1.0, 0.0)) + vec3(1e-4));
			vec3 tiltedRestN = normalize(ls.normal + flutterAxis * tiltAngle);
			vec3 leafWorldN  = rotateNormalRestToWorld(tiltedRestN, nRest, nWorld);
			shadingNormal    = normalize(mix(nWorld, leafWorldN, mat.procedural_shading.x * distFade));

			ao = mix(0.42, 1.0, ls.edgeMask) * mix(0.65, 1.0, nWorld.y * 0.5 + 0.5);

			// Waxy cuticle sheen on leaf interiors, rougher along margins & veins
			float leafRough = mix(0.74, 0.42, ls.edgeMask * (1.0 - ls.midrib * 0.5));
			roughness = mix(roughness, leafRough, distFade);
			glint     = mix(glint, 0.16 * ls.edgeMask, distFade);

			vec3 leafColor = evaluateCosinePalette(mat, round(distFade*2.0) * ls.cellId.x) * mix(1.0, 0.68, ls.midrib);
			baseColor.rgb  = leafColor;
		} else {
			float hashVal = fastVec3ToFloat(round(vWorldPos*2.0));
			float modulator = mix(0.05, 1.0, (length(sin(vWorldPos*5.0))));
			shadingNormal = mix(shadingNormal, vec3(0.0, 1.0, 0.0), hashVal);
			baseColor.rgb = evaluateCosinePalette(mat, hashVal);
		}

	} else if (mat.material_role == MATERIAL_ROLE_PROCEDURAL_BARK) {
		vec3 barkSamplePos = vRestPos * mat.noise_scale;
		BarkSample bs = evaluateBarkRidges(barkSamplePos, nRest, mat.noise_warp, mat.noise_sharpness, microFade);

		// Offset-limited single-step parallax recesses deep bark furrows at oblique trunk angles
		if (paraFade > 0.001) {
			float furrowDepth = 0.026 * paraFade * restPerWorldMeter * mat.noise_scale;
			vec3  shiftedBark = barkSamplePos - (vRestTan / NdotV) * (1.0 - bs.height) * furrowDepth;
			bs = evaluateBarkRidges(shiftedBark, nRest, mat.noise_warp, mat.noise_sharpness, microFade);
		}

		vec3 barkWorldN = rotateNormalRestToWorld(bs.normal, nRest, nWorld);
		shadingNormal   = normalize(mix(nWorld, barkWorldN, mat.procedural_shading.x));

		// Deep fissure AO + fibrous micro-shadowing
		ao = mix(0.28, 1.0, bs.ridgeMask) * mix(0.88, 1.08, bs.fiberGrain);

		// Inner fissure bark (warmer/darker phloem) vs weathered outer bark plates
		vec3 outerBark = evaluateCosinePalette(mat, clamp(0.15 + 0.65 * bs.plateTint, 0.0, 1.0));
		outerBark     *= mix(0.86, 1.14, bs.fiberGrain);
		vec3 innerBark = evaluateCosinePalette(mat, 0.90) * vec3(0.55, 0.42, 0.34);
		vec3 barkCol   = mix(innerBark, outerBark, bs.ridgeMask);

		// Crustose lichen plaques on bark plate crests & velvety moss on upward-facing limbs
		float lichenNoise = valueNoise3(vRestPos * 3.8 + vec3(19.0, 4.0, 11.0)).x;
		float lichenMask  = smoothstep(0.68, 0.86, lichenNoise) * bs.ridgeMask * (1.0 - bs.fissureMask);
		barkCol           = mix(barkCol, vec3(0.36, 0.40, 0.33), lichenMask * 0.55);

		float topMossMask = smoothstep(0.42, 0.82, nWorld.y) * smoothstep(0.35, 0.72, lichenNoise);
		barkCol           = mix(barkCol, vec3(0.08, 0.23, 0.06), topMossMask * 0.70);

		baseColor.rgb = barkCol;
		roughness     = mix(0.95, 0.80, bs.ridgeMask * (0.4 + 0.6 * bs.fiberGrain));
		roughness     = mix(roughness, 0.90, max(lichenMask, topMossMask) * 0.6);

	} else if (mat.material_role == MATERIAL_ROLE_PROCEDURAL_ROCK) {
		vec3 rockSamplePos = vRestPos * mat.noise_scale;
		RockSample rs = evaluateRockFacets(rockSamplePos, nRest, mat.noise_warp, mat.noise_sharpness, microFade);

		// Offset-limited parallax gives fracture seams between rock facets physical depth
		if (paraFade > 0.001) {
			float seamDepth   = 0.022 * paraFade * restPerWorldMeter * mat.noise_scale;
			vec3  shiftedRock = rockSamplePos - (vRestTan / NdotV) * (1.0 - rs.height) * seamDepth;
			rs = evaluateRockFacets(shiftedRock, nRest, mat.noise_warp, mat.noise_sharpness, microFade);
		}

		vec3 rockWorldN = rotateNormalRestToWorld(rs.normal, nRest, nWorld);
		shadingNormal   = normalize(mix(nWorld, rockWorldN, mat.procedural_shading.x));

		ao = mix(0.38, 1.0, rs.edgeMask) * mix(0.88, 1.08, rs.microPit);

		// Per-facet mineral palette + darkened fracture seams
		vec3 facetCol = evaluateCosinePalette(mat, clamp(0.15 + 0.70 * rs.facetTint, 0.0, 1.0));
		facetCol     *= mix(0.84, 1.16, rs.microPit);
		vec3 rockCol  = mix(facetCol * 0.42, facetCol, rs.edgeMask);

		// Upward-facing moss & soil cap so rocks blend into forest/grassland floors
		float mossNoise = valueNoise3(vRestPos * 2.4 + vec3(5.0, 13.0, 29.0)).x;
		float rockMoss  = smoothstep(0.52, 0.86, nWorld.y) * smoothstep(0.38, 0.72, mossNoise);
		rockCol         = mix(rockCol, vec3(0.08, 0.24, 0.06), rockMoss * 0.75);

		baseColor.rgb = rockCol;
		roughness     = mix(0.92, 0.68, rs.edgeMask * rs.microPit);
		roughness     = mix(roughness, 0.89, rockMoss * 0.7);
		glint         = step(0.84, rs.microPit) * rs.edgeMask * (1.0 - rockMoss) * 0.28 * microFade;
	}

	outNormal   = vec4(shadingNormal, ao);
	outAlbedo   = baseColor;
	outMaterial = vec4(metallicRoughness.x, roughness, glint, 0.0);
}
