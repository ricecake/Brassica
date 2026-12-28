#pragma once

#include <cstdint>

#include <glm/glm.hpp>

namespace brassica {

	enum FrameFlags : std::uint32_t {
		kFrameFlagNone        = 0u,
		kFrameFlagFirstFrame  = 1u << 0,
		kFrameFlagResized     = 1u << 1,
		kFrameFlagTeleported  = 1u << 2,
		kFrameFlagPoleFlipped = 1u << 3,
		kFrameFlagXWrapped    = 1u << 4, // Informational only; cameraDelta is unwrapped continuously
		kFrameFlagPaused      = 1u << 5,
		kFrameFlagModeChanged = 1u << 6,
	};

	struct alignas(16) FrameUBO {
		// Current matrices (world-space in Pass 1; swap to camRel* in Pass 2)
		glm::mat4 viewMatrix{1.0f};              //    0 ..  63
		glm::mat4 invViewMatrix{1.0f};           //   64 .. 127
		glm::mat4 projMatrix{1.0f};              //  128 .. 191
		glm::mat4 invProjMatrix{1.0f};           //  192 .. 255
		glm::mat4 viewProjMatrix{1.0f};          //  256 .. 319
		glm::mat4 invViewProjMatrix{1.0f};       //  320 .. 383

		// Current camera-relative (rotation-only view) matrices
		glm::mat4 camRelViewMatrix{1.0f};        //  384 .. 447
		glm::mat4 camRelViewProjMatrix{1.0f};    //  448 .. 511
		glm::mat4 invCamRelViewProjMatrix{1.0f}; //  512 .. 575

		// Previous frame matrices & reprojection
		glm::mat4 prevCamRelViewMatrix{1.0f};    //  576 .. 639
		glm::mat4 prevProjMatrix{1.0f};          //  640 .. 703
		glm::mat4 prevInvProjMatrix{1.0f};       //  704 .. 767
		glm::mat4 previousViewProjMatrix{1.0f};  //  768 .. 831  (world-space, Pass 1 compat)
		glm::mat4 prevViewProjRelCurr{1.0f};     //  832 .. 895  (p_relCurr -> prev clip)

		// Morton-anchored offsets: xyz = offset from cell center (y = absolute alt), w = baseTexelSize
		glm::vec4 cameraOffset{0.0f, 15.0f, 30.0f, 1.0f};         //  896 .. 911
		glm::vec4 previousCameraOffset{0.0f, 15.0f, 30.0f, 0.0f}; //  912 .. 927
		// xyz = unwrapped (curr - prev) delta computed in double, w = unused
		glm::vec4 cameraDelta{0.0f};                              //  928 .. 943
		// xy = curr world UV [0,1], zw = prev world UV [0,1]
		glm::vec4 cameraWorldUV{0.0f};                            //  944 .. 959
		// x = cellSize, y = invCellSize, z = invWorldSpanX, w = invWorldSpanZ
		glm::vec4 worldGridParams{0.0f};                          //  960 .. 975

		// Viewport, projection, TAA jitter, and depth linearization
		// xy = width, height; zw = 1/width, 1/height
		glm::vec4 viewportSize{1280.0f, 720.0f, 1.0f / 1280.0f, 1.0f / 720.0f}; //  976 ..  991
		// x = fov (rad), y = tan(fov*0.5), z = aspectRatio, w = nearPlane
		glm::vec4 projParams{1.2f, 0.6841368f, 16.0f / 9.0f, 0.1f};             //  992 .. 1007
		glm::vec4 prevProjParams{1.2f, 0.6841368f, 16.0f / 9.0f, 0.1f};         // 1008 .. 1023
		// xy = curr NDC jitter, zw = prev NDC jitter
		glm::vec4 jitter{0.0f};                                                 // 1024 .. 1039
		// xy = curr zBufferParams (linearDepth = 1 / (x * d + y)), zw = prev zBufferParams
		glm::vec4 zBufferParams{0.0f};                                          // 1040 .. 1055

		// Morton cells & scalars
		std::uint32_t cameraCellMorton{0};         // 1056 .. 1059
		std::uint32_t previousCameraCellMorton{0}; // 1060 .. 1063
		float         farPlane{32768.0f};          // 1064 .. 1067
		float         prevFarPlane{32768.0f};      // 1068 .. 1071

		std::uint32_t frameIndex{0};               // 1072 .. 1075
		std::uint32_t globalSeed{0};               // 1076 .. 1079
		std::uint32_t frameRandom{0};              // 1080 .. 1083
		std::uint32_t frameFlags{0};               // 1084 .. 1087

		float         time{0.0f};                  // 1088 .. 1091
		std::uint32_t timeMs{0};                   // 1092 .. 1095
		float         deltaTime{0.001f};           // 1096 .. 1099
		float         realDeltaTime{0.001f};       // 1100 .. 1103

		// Global bindless storage-buffer indices for O(1) SSBO terrain sampling (0 = unavailable).
		// x = TerrainPageTableSlotBuffer, y = TerrainChunkPositionBuffer,
		// z = TerrainChunkAttributeBuffer, w = TerrainChunkMetaBuffer.
		glm::uvec4    terrainSSBOIndices{0u};      // 1104 .. 1119
	};

	static_assert(sizeof(FrameUBO) == 1120, "FrameUBO struct size must be 1120 bytes");

} // namespace brassica