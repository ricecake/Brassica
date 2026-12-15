// A standard 32-bit integer hash
uint hash(uint x) {
	x ^= x >> 16;
	x *= 0x7feb352dU;
	x ^= x >> 15;
	x *= 0x846ca68bU;
	x ^= x >> 16;
	return x;
}

uint fastVec3ToUint(vec3 p) {
    uvec3 x = floatBitsToUint(p);
    const uint q = 1103515245u; // Standard LCG multiplier

    x = ((x >> 8u) ^ x.yzx) * q;
    x = ((x >> 8u) ^ x.yzx) * q;
    x = ((x >> 8u) ^ x.yzx) * q;

    return x.x ^ x.y ^ x.z;
}

float fastVec2ToFloat(vec2 p) {
    uvec2 x = floatBitsToUint(p);
    const uint q = 1103515245u; // Standard LCG multiplier

    x = ((x >> 8u) ^ x.yx) * q;
    x = ((x >> 8u) ^ x.yx) * q;
    x = ((x >> 8u) ^ x.yx) * q;

    return (x.x ^ x.y) / 4294967295.0;
}

float fastVec3ToFloat(vec3 p) {
    uvec3 x = floatBitsToUint(p);
    const uint q = 1103515245u; // Standard LCG multiplier

    x = ((x >> 8u) ^ x.yzx) * q;
    x = ((x >> 8u) ^ x.yzx) * q;
    x = ((x >> 8u) ^ x.yzx) * q;

    return (x.x ^ x.y ^ x.z)/ 4294967295.0;
}

vec2 hash(vec2 p) {
	p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3)));
	return fract(sin(p) * 43758.5453123) * 2.0 - 1.0;
}

float pcg_hash(uint seed) {
	uint state = seed * 747796405u + 2891336453u;
	uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
	return float((word >> 22u) ^ word) / 4294967295.0;
}

// High-quality 32-bit integer hash to generate deterministic pseudo-random seeds
uint hashUint(uint x) {
	x ^= x >> 16;
	x *= 0x7feb352dU;
	x ^= x >> 15;
	x *= 0x846ca68bU;
	x ^= x >> 16;
	return x;
}

float hash(float f) {
    uint x = floatBitsToUint(f);

	x ^= x >> 16;
	x *= 0x7feb352dU;
	x ^= x >> 15;
	x *= 0x846ca68bU;
	x ^= x >> 16;

    return float(x) / 4294967295.0;
}

vec3 hash1To3(float f) {
    vec3 result = vec3(0.0);
    result.x = hash(f);
    result.y = hash(f+result.x);
    result.z = hash(f+result.y);
    return result;
}

vec3 hash(vec3 v3) {
    uvec3 uv = floatBitsToUint(v3);
    uvec3 res;
    for (uint i = 0u; i < 3u; i++) {
        res[i] = uv[i];
    	res[i] ^= res[i] >> 16;
    	res[i] *= 0x7feb352dU;
    	res[i] ^= res[i] >> 15;
    	res[i] *= 0x846ca68bU;
    	res[i] ^= res[i] >> 16;
    }
    vec3 result;
    for (uint i = 0u; i < 3u; i++) {
        result[i] = float(res[i]^res[(i+1u)%3u])/ 4294967295.0;
    }
    return result;
}

