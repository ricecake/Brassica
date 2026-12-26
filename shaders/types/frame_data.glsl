#define FRAME_FLAG_FIRST_FRAME  (1u << 0)
#define FRAME_FLAG_RESIZED      (1u << 1)
#define FRAME_FLAG_TELEPORTED   (1u << 2)
#define FRAME_FLAG_POLE_FLIPPED (1u << 3)
#define FRAME_FLAG_X_WRAPPED    (1u << 4)
#define FRAME_FLAG_PAUSED       (1u << 5)
#define FRAME_FLAG_MODE_CHANGED (1u << 6)

// Frame UBO in its own always-bound set 0 -- every shader gets ready access to camera/time/
// frame data without declaring it as a graph resource dependency. Genuinely double-buffered on
// the C++ side (Engine::frameDescriptorSets), unlike the bindless catalog below, since its
// contents are CPU-written fresh every frame.

layout(std140, set = 0, binding = 0) uniform FrameUBO {
	mat4  uViewMatrix;
	mat4  uInvViewMatrix;
	mat4  uProjMatrix;
	mat4  uInvProjMatrix;
	mat4  uViewProjMatrix;
	mat4  uInvViewProjMatrix;

	mat4  uPrevViewMatrix;
	mat4  uPrevProjMatrix;
	mat4  uPrevInvProjMatrix;
	mat4  uPrevViewProjMatrix;
	mat4  uPrevViewProjRelCurr;

	vec4  uCameraOffset;         // xyz = offset from cell center (y = abs alt), w = baseTexelSize
	vec4  uPreviousCameraOffset; // xyz = prev offset, w = 0
	vec4  uCameraDelta;          // xyz = unwrapped (curr - prev), w = 0
	vec4  uCameraWorldUV;        // xy = curr world UV [0,1], zw = prev world UV [0,1]
	vec4  uWorldGridParams;      // x = cellSize, y = invCellSize, z = invWorldSpanX, w = invWorldSpanZ

	vec4  uViewportSize;         // xy = width, height; zw = 1/width, 1/height
	vec4  uProjParams;           // x = fov, y = tan(fov*0.5), z = aspectRatio, w = nearPlane
	vec4  uPrevProjParams;       // x = prevFov, y = prevTanHalfFov, z = prevAspectRatio, w = prevNearPlane
	vec4  uJitter;               // xy = curr NDC jitter, zw = prev NDC jitter
	vec4  uZBufferParams;        // xy = curr (1/near, 0), zw = prev (1/prevNear, 0)

	uint  uCameraCellMorton;
	uint  uPreviousCameraCellMorton;
	float uFarPlane;
	float uPrevFarPlane;

	uint  uFrameIndex;
	uint  uGlobalSeed;
	uint  uFrameRandom;
	uint  uFrameFlags;

	float uTime;
	uint  uTimeMs;
	float uDeltaTime;
	float uRealDeltaTime;
};

// --- Morton helpers (X = even bits, Z = odd bits) ---
uint mortonPart1By1(uint v) {
	v &= 0x0000FFFFu;
	v = (v | (v << 8u)) & 0x00FF00FFu;
	v = (v | (v << 4u)) & 0x0F0F0F0Fu;
	v = (v | (v << 2u)) & 0x33333333u;
	v = (v | (v << 1u)) & 0x55555555u;
	return v;
}

uint mortonCompact1By1(uint v) {
	v &= 0x55555555u;
	v = (v | (v >> 1u)) & 0x33333333u;
	v = (v | (v >> 2u)) & 0x0F0F0F0Fu;
	v = (v | (v >> 4u)) & 0x00FF00FFu;
	v = (v | (v >> 8u)) & 0x0000FFFFu;
	return v;
}

uint mortonEncode2D(uint ix, uint iz) {
	return mortonPart1By1(ix) | (mortonPart1By1(iz) << 1u);
}

uvec2 mortonDecode2D(uint code) {
	return uvec2(mortonCompact1By1(code), mortonCompact1By1(code >> 1u));
}

// --- Cell / World / Camera-relative conversions ---
uint  getCameraCellMorton()     { return uCameraCellMorton; }
uint  getPrevCameraCellMorton() { return uPreviousCameraCellMorton; }
uvec2 getCameraCell()           { return mortonDecode2D(uCameraCellMorton); }
uvec2 getPrevCameraCell()       { return mortonDecode2D(uPreviousCameraCellMorton); }
vec3  getCameraOffset()         { return uCameraOffset.xyz; }
vec3  getPrevCameraOffset()     { return uPreviousCameraOffset.xyz; }
float getBaseTexelSize()        { return uCameraOffset.w; }
vec3  getCameraDelta()          { return uCameraDelta.xyz; }

// Approximate absolute world position (12.5 cm ULP at X_max; matches legacy uCameraPosition.xyz).
vec3 worldCellToWorldPos(uint morton, vec3 offset) {
	uvec2 cell     = mortonDecode2D(morton);
	float cellSize = uWorldGridParams.x;
	return vec3(
		(float(cell.x) - 32767.5) * cellSize + offset.x,
		offset.y,
		(float(cell.y) - 16383.5) * cellSize + offset.z
	);
}

// Drop-in Pass 1 replacements for uCameraPosition.xyz / uPreviousCameraPosition.xyz
vec3 getCameraPos()     { return worldCellToWorldPos(uCameraCellMorton, uCameraOffset.xyz); }
vec3 getPrevCameraPos() { return worldCellToWorldPos(uPreviousCameraCellMorton, uPreviousCameraOffset.xyz); }

// High-precision position relative to current camera (handles X-seam wrap natively)
vec3 worldCellToCamRel(uint objMorton, vec3 objOffset) {
	uvec2 objCell  = mortonDecode2D(objMorton);
	uvec2 camCell  = mortonDecode2D(uCameraCellMorton);
	int   dx       = bitfieldExtract(int(objCell.x) - int(camCell.x), 0, 16);
	int   dz       = int(objCell.y) - int(camCell.y);
	float cellSize = uWorldGridParams.x;
	return vec3(
		float(dx) * cellSize + (objOffset.x - uCameraOffset.x),
		objOffset.y - uCameraOffset.y,
		float(dz) * cellSize + (objOffset.z - uCameraOffset.z)
	);
}

// High-precision inverse: camera-relative point -> (morton cell, sub-cell offset)
void camRelToWorldCell(vec3 posRelCam, out uint outMorton, out vec3 outOffset) {
	float cellSize    = uWorldGridParams.x;
	float invCellSize = uWorldGridParams.y;
	uvec2 camCell     = mortonDecode2D(uCameraCellMorton);

	vec2  fromCorner = posRelCam.xz + uCameraOffset.xz + 0.5 * cellSize;
	ivec2 dCell      = ivec2(floor(fromCorner * invCellSize));
	vec2  localXZ    = fromCorner - vec2(dCell) * cellSize - 0.5 * cellSize;

	uint ix   = uint(int(camCell.x) + dCell.x) & 0xFFFFu;
	uint iz   = uint(clamp(int(camCell.y) + dCell.y, 0, 32767));
	outMorton = mortonEncode2D(ix, iz);
	outOffset = vec3(localXZ.x, posRelCam.y + uCameraOffset.y, localXZ.y);
}

vec3 camRelToWorldPos(vec3 posRelCam) {
	uint cell;
	vec3 offset;
	camRelToWorldCell(posRelCam, cell, offset);
	return worldCellToWorldPos(cell, offset);
}

// Normalized world UV [0,1] for weather / cloud shadow maps without FP32 world-meter loss
vec2 getCameraWorldUV()     { return uCameraWorldUV.xy; }
vec2 getPrevCameraWorldUV() { return uCameraWorldUV.zw; }
vec2 getWorldUVFromCamRel(vec3 posRelCam) {
	return vec2(
		fract(uCameraWorldUV.x + posRelCam.x * uWorldGridParams.z),
		clamp(uCameraWorldUV.y + posRelCam.z * uWorldGridParams.w, 0.0, 1.0)
	);
}

// --- Matrices, projection, viewport & depth ---
// mat4  getInvCamRelViewMatrix()     { return transpose(uCamRelViewMatrix); }
// mat4  getPrevInvCamRelViewMatrix() { return transpose(uPrevCamRelViewMatrix); }

float getFov()             { return uProjParams.x; }
float getTanHalfFovY()     { return uProjParams.y; }
float getAspectRatio()     { return uProjParams.z; }
float getNearPlane()       { return uProjParams.w; }
float getFarPlane()        { return uFarPlane; }

float getPrevFov()         { return uPrevProjParams.x; }
float getPrevTanHalfFovY() { return uPrevProjParams.y; }
float getPrevAspectRatio() { return uPrevProjParams.z; }
float getPrevNearPlane()   { return uPrevProjParams.w; }
float getPrevFarPlane()    { return uPrevFarPlane; }

vec2  getViewportSize()    { return uViewportSize.xy; }
vec2  getInvViewportSize() { return uViewportSize.zw; }
vec2  getJitter()          { return uJitter.xy; }
vec2  getPrevJitter()      { return uJitter.zw; }

// Reprojects a current camera-relative point into last frame's UV/depth (handles FOV/aspect/X-wrap).
// Dynamic object reprojection (prev-cam-rel -> prev UV/depth)
bool reprojectMovingObjToPrevUV(vec3 prevPosRelPrevCam, out vec2 prevUV, out float prevDepth) {
	vec4 prevClip = uPrevViewProjMatrix * vec4(prevPosRelPrevCam, 1.0);
	if (prevClip.w <= 0.0) {
		prevUV = vec2(-1.0);
		prevDepth = 0.0;
		return false;
	}
	vec3 prevNDC = prevClip.xyz / prevClip.w;
	prevUV    = prevNDC.xy * 0.5 + 0.5;
	prevDepth = prevNDC.z;
	return all(greaterThanEqual(prevUV, vec2(0.0))) &&
	       all(lessThanEqual(prevUV, vec2(1.0))) &&
	       prevDepth >= 0.0 && prevDepth <= 1.0;
}

// Direction-only reprojection (sky, atmosphere, distant clouds)
bool reprojectDirToPrevUV(vec3 worldDir, out vec2 prevUV) {
	vec4 prevClip = uPrevViewProjRelCurr * vec4(worldDir, 0.0);
	if (prevClip.w <= 0.0) {
		prevUV = vec2(-1.0);
		return false;
	}
	prevUV = (prevClip.xy / prevClip.w) * 0.5 + 0.5;
	return all(greaterThanEqual(prevUV, vec2(0.0))) &&
	       all(lessThanEqual(prevUV, vec2(1.0)));
}

// --- Continuity flags ---
bool hasFrameFlag(uint flag) { return (uFrameFlags & flag) != 0u; }
bool isHistoryInvalid() {
	return (uFrameFlags & (FRAME_FLAG_FIRST_FRAME | FRAME_FLAG_RESIZED |
	                       FRAME_FLAG_TELEPORTED | FRAME_FLAG_POLE_FLIPPED |
	                       FRAME_FLAG_MODE_CHANGED)) != 0u;
}

// Previous-camera symmetric version of worldCellToCamRel (for moving-object velocity buffers)
vec3 worldCellToPrevCamRel(uint objMorton, vec3 objOffset) {
	uvec2 objCell  = mortonDecode2D(objMorton);
	uvec2 camCell  = mortonDecode2D(uPreviousCameraCellMorton);
	int   dx       = bitfieldExtract(int(objCell.x) - int(camCell.x), 0, 16);
	int   dz       = int(objCell.y) - int(camCell.y);
	float cellSize = uWorldGridParams.x;
	return vec3(
		float(dx) * cellSize + (objOffset.x - uPreviousCameraOffset.x),
		objOffset.y - uPreviousCameraOffset.y,
		float(dz) * cellSize + (objOffset.z - uPreviousCameraOffset.z)
	);
}

// Absolute elevation from a camera-relative point (use for water level, height fog, atmosphere)
float getWorldY(vec3 posRelCam) {
	return posRelCam.y + uCameraOffset.y;
}

mat4 getInvViewMatrix()     { return transpose(uViewMatrix); }
mat4 getPrevInvViewMatrix() { return transpose(uPrevViewMatrix); }

// --- Infinite Reverse-Z Depth & Reconstruction ---
bool isSkyDepth(float depth) { return depth <= 0.0; }

// Exact linear eye-space depth; returns +inf at depth == 0.0 (sky).
float linearizeDepth(float depth)     { return 1.0 / (uZBufferParams.x * depth + uZBufferParams.y); }
float linearizePrevDepth(float depth) { return 1.0 / (uZBufferParams.z * depth + uZBufferParams.w); }

// Finite variants clamped to CPU culling far plane (safe for fog / blur / exposure without branching).
float linearizeDepthSafe(float depth)     { return (depth > 0.0) ? (uProjParams.w / depth) : uFarPlane; }
float linearizePrevDepthSafe(float depth) { return (depth > 0.0) ? (uPrevProjParams.w / depth) : uPrevFarPlane; }

// Exact normalized camera-relative world ray (independent of depth; zero division-by-zero risk).
vec3 reconstructCamRelRay(vec2 uv) {
	vec4 rel = uInvViewProjMatrix * vec4(uv * 2.0 - 1.0, 0.0, 1.0);
	return normalize(rel.xyz);
}

// Camera-relative position; falls back to ray * uFarPlane on sky pixels instead of NaN/inf.
vec3 reconstructCamRelPos(vec2 uv, float depth) {
	vec4 rel = uInvViewProjMatrix * vec4(uv * 2.0 - 1.0, depth, 1.0);
	if (depth <= 0.0 || rel.w <= 0.0) {
		return normalize(rel.xyz) * uFarPlane;
	}
	return rel.xyz / rel.w;
}

vec3 reconstructViewPos(vec2 uv, float depth) {
	vec4 v = uInvProjMatrix * vec4(uv * 2.0 - 1.0, depth, 1.0);
	if (depth <= 0.0 || v.w <= 0.0) {
		return normalize(v.xyz) * uFarPlane;
	}
	return v.xyz / v.w;
}

vec3 reconstructPrevViewPos(vec2 uv, float prevDepth) {
	vec4 v = uPrevInvProjMatrix * vec4(uv * 2.0 - 1.0, prevDepth, 1.0);
	if (prevDepth <= 0.0 || v.w <= 0.0) {
		return normalize(v.xyz) * uPrevFarPlane;
	}
	return v.xyz / v.w;
}

// Static world / depth reprojection (curr-cam-rel -> prev UV/depth)
bool reprojectCamRelToPrevUV(vec3 posRelCam, out vec2 prevUV, out float prevDepth) {
	vec4 prevClip = uPrevViewProjRelCurr * vec4(posRelCam, 1.0);
	if (prevClip.w <= 0.0) {
		prevUV = vec2(-1.0);
		prevDepth = 0.0;
		return false;
	}
	vec3 prevNDC = prevClip.xyz / prevClip.w;
	prevUV    = prevNDC.xy * 0.5 + 0.5;
	prevDepth = prevNDC.z;
	return all(greaterThanEqual(prevUV, vec2(0.0))) &&
	       all(lessThanEqual(prevUV, vec2(1.0))) &&
	       prevDepth >= 0.0 && prevDepth <= 1.0;
}

