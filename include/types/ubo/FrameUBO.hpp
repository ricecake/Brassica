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
		kFrameFlagXWrapped    = 1u << 4,
		kFrameFlagPaused      = 1u << 5,
		kFrameFlagModeChanged = 1u << 6,
	};

	struct alignas(16) FrameUBO {
		// Current camera-relative matrices (pure rotation view, infinite Reverse-Z proj)
		glm::mat4 viewMatrix{1.0f};          //   0 ..  63
		glm::mat4 invViewMatrix{1.0f};       //  64 .. 127
		glm::mat4 projMatrix{1.0f};          // 128 .. 191
		glm::mat4 invProjMatrix{1.0f};       // 192 .. 255
		glm::mat4 viewProjMatrix{1.0f};      // 256 .. 319
		glm::mat4 invViewProjMatrix{1.0f};   // 320 .. 383

		// Previous frame camera-relative matrices & reprojection
		glm::mat4 prevViewMatrix{1.0f};      // 384 .. 447
		glm::mat4 prevProjMatrix{1.0f};      // 448 .. 511
		glm::mat4 prevInvProjMatrix{1.0f};   // 512 .. 575
		glm::mat4 prevViewProjMatrix{1.0f};  // 576 .. 639 (prev-cam-rel -> prev clip, moving objs)
		glm::mat4 prevViewProjRelCurr{1.0f}; // 640 .. 703 (curr-cam-rel -> prev clip, static/depth)

		// Morton-anchored offsets: xyz = offset from cell center (y = absolute alt), w = baseTexelSize
		glm::vec4 cameraOffset{0.0f, 15.0f, 30.0f, 1.0f};         // 704 .. 719
		glm::vec4 previousCameraOffset{0.0f, 15.0f, 30.0f, 0.0f}; // 720 .. 735
		// xyz = unwrapped (curr - prev) delta computed in double, w = unused
		glm::vec4 cameraDelta{0.0f};                              // 736 .. 751
		// xy = curr world UV [0,1], zw = prev world UV [0,1]
		glm::vec4 cameraWorldUV{0.0f};                            // 752 .. 767
		// x = cellSize, y = invCellSize, z = invWorldSpanX, w = invWorldSpanZ
		glm::vec4 worldGridParams{0.0f};                          // 768 .. 783

		// Viewport, projection, TAA jitter, and depth linearization
		// xy = width, height; zw = 1/width, 1/height
		glm::vec4 viewportSize{1280.0f, 720.0f, 1.0f / 1280.0f, 1.0f / 720.0f}; // 784 .. 799
		// x = fov (rad), y = tan(fov*0.5), z = aspectRatio, w = nearPlane
		glm::vec4 projParams{1.2f, 0.6841368f, 16.0f / 9.0f, 0.1f};             // 800 .. 815
		glm::vec4 prevProjParams{1.2f, 0.6841368f, 16.0f / 9.0f, 0.1f};         // 816 .. 831
		// xy = curr NDC jitter, zw = prev NDC jitter
		glm::vec4 jitter{0.0f};                                                 // 832 .. 847
		// xy = curr (1/near, 0), zw = prev (1/prevNear, 0) for infinite Reverse-Z
		glm::vec4 zBufferParams{10.0f, 0.0f, 10.0f, 0.0f};                      // 848 .. 863

		// Morton cells & CPU-culling far planes (not baked into projMatrix)
		std::uint32_t cameraCellMorton{0};         // 864 .. 867
		std::uint32_t previousCameraCellMorton{0}; // 868 .. 871
		float         farPlane{32768.0f};          // 872 .. 875
		float         prevFarPlane{32768.0f};      // 876 .. 879

		std::uint32_t frameIndex{0};               // 880 .. 883
		std::uint32_t globalSeed{0};               // 884 .. 887
		std::uint32_t frameRandom{0};              // 888 .. 891
		std::uint32_t frameFlags{0};               // 892 .. 895

		float         time{0.0f};                  // 896 .. 899
		std::uint32_t timeMs{0};                   // 900 .. 903
		float         deltaTime{0.001f};           // 904 .. 907
		float         realDeltaTime{0.001f};       // 908 .. 911
	};

	static_assert(sizeof(FrameUBO) == 912, "FrameUBO struct size must be 912 bytes");

} // namespace brassica
