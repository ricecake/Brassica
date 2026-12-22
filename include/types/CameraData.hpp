#pragma once

#include <array>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include "WorldCoords.hpp"

namespace brassica {

	enum class CameraMode { Instant, Accelerated, FirstPerson };

	struct CameraData {
		// Position and Orientation
		glm::dvec3 position{0.0, 15.0, 30.0};
		glm::quat  orientation{1.0f, 0.0f, 0.0f, 0.0f};

		// Euler angles in radians
		float pitch{-0.4636476f};
		float yaw{-1.5707963f};
		float roll{0.0f};

		// FOV data and frustum settings
		float     fov{1.2f};
		float     baseFov{1.2f};
		float     maxFovBoost{0.25f};
		float     nearPlane{0.1f};
		float     farPlane{32768.0f};
		float     aspectRatio{16.0f / 9.0f};
		glm::vec2 jitter{0.0f};

		// Speed and speed limits
		float speed{10.0f};
		float currentSpeed{0.0f};
		float defaultSpeed{10.0f};
		float minSpeed{1.0f};
		float maxSpeed{50000.0f};
		float speedStep{10.0f};

		// Dynamics & Control Mode
		CameraMode mode{CameraMode::Accelerated};
		glm::vec3  velocity{0.0f};
		float      accelerationRate{4.0f};
		float      decelerationRate{3.0f};
		bool       isCaptured{false};

		// Double-precision current matrices & grid anchor
		glm::dmat4        camRelViewD{1.0};
		glm::dmat4        projD{1.0};
		glm::dmat4        invProjD{1.0};
		world::CellAnchor cellAnchor{};
		glm::vec4         projParams{1.2f, 0.6841368f, 16.0f / 9.0f, 0.1f};
		glm::vec2         zBufferParams{0.0f};

		// Exported float32 matrices
		glm::mat4                viewMatrix{1.0f};
		glm::mat4                invViewMatrix{1.0f};
		glm::mat4                projMatrix{1.0f};
		glm::mat4                invProjMatrix{1.0f};
		glm::mat4                viewProjMatrix{1.0f};
		glm::mat4                invViewProjMatrix{1.0f};
		glm::mat4                camRelViewMatrix{1.0f};
		glm::mat4                camRelViewProjMatrix{1.0f};
		glm::mat4                invCamRelViewProjMatrix{1.0f};
		std::array<glm::vec4, 6> frustumPlanes{}; // Left, Right, Bottom, Top, Near, Far

		// Previous frame snapshot
		glm::dvec3        prevPosition{0.0, 15.0, 30.0};
		glm::dmat4        prevCamRelViewD{1.0};
		glm::dmat4        prevProjD{1.0};
		glm::dmat4        prevInvProjD{1.0};
		glm::mat4         prevCamRelViewMatrix{1.0f};
		glm::mat4         prevProjMatrix{1.0f};
		glm::mat4         prevInvProjMatrix{1.0f};
		glm::mat4         prevViewProjMatrix{1.0f};
		world::CellAnchor prevCellAnchor{};
		glm::vec4         prevProjParams{1.2f, 0.6841368f, 16.0f / 9.0f, 0.1f};
		glm::vec2         prevZBufferParams{0.0f};
		float             prevFarPlane{32768.0f};
		glm::vec2         prevJitter{0.0f};

		// Per-frame continuity tracking (reset at top of Engine::UpdateCamera)
		double        lastWrapShiftX{0.0};
		std::uint32_t pendingFlags{0u};

		void CycleMode() {
			if (mode == CameraMode::Instant) {
				mode = CameraMode::Accelerated;
			} else if (mode == CameraMode::Accelerated) {
				mode = CameraMode::FirstPerson;
			} else {
				mode = CameraMode::Instant;
			}
		}

		[[nodiscard]] float GetDisplayedSpeed() const {
			return (mode == CameraMode::Accelerated || mode == CameraMode::FirstPerson) ? currentSpeed : speed;
		}

		glm::vec3 GetForward() const { return orientation * glm::vec3(0.0f, 0.0f, -1.0f); }
		glm::vec3 GetUp() const { return orientation * glm::vec3(0.0f, 1.0f, 0.0f); }
		glm::vec3 GetRight() const { return orientation * glm::vec3(1.0f, 0.0f, 0.0f); }

		void UpdateOrientation() {
			const glm::quat qYaw   = glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f));
			const glm::quat qPitch = glm::angleAxis(pitch, glm::vec3(1.0f, 0.0f, 0.0f));
			const glm::quat qRoll  = glm::angleAxis(roll, glm::vec3(0.0f, 0.0f, 1.0f));
			orientation            = glm::normalize(qYaw * qPitch * qRoll);
		}

		void CapturePreviousState() {
			prevPosition         = position;
			prevCamRelViewD      = camRelViewD;
			prevProjD            = projD;
			prevInvProjD         = invProjD;
			prevCamRelViewMatrix = camRelViewMatrix;
			prevProjMatrix       = projMatrix;
			prevInvProjMatrix    = invInvProjFromD();
			prevViewProjMatrix   = viewProjMatrix;
			prevCellAnchor       = cellAnchor;
			prevProjParams       = projParams;
			prevZBufferParams    = zBufferParams;
			prevFarPlane         = farPlane;
			prevJitter           = jitter;
		}

		void SyncPreviousToCurrent() {
			prevPosition         = position;
			prevCamRelViewD      = camRelViewD;
			prevProjD            = projD;
			prevInvProjD         = invProjD;
			prevCamRelViewMatrix = camRelViewMatrix;
			prevProjMatrix       = projMatrix;
			prevInvProjMatrix    = invProjMatrix;
			prevViewProjMatrix   = viewProjMatrix;
			prevCellAnchor       = cellAnchor;
			prevProjParams       = projParams;
			prevZBufferParams    = zBufferParams;
			prevFarPlane         = farPlane;
			prevJitter           = jitter;
			lastWrapShiftX       = 0.0;
		}

		void UpdateMatrices(float aspect) {
			aspectRatio = aspect;
			UpdateOrientation();

			const double fovD    = static_cast<double>(fov);
			const double aspectD = static_cast<double>(aspectRatio);
			const double nearD   = static_cast<double>(nearPlane);
			const double farD    = static_cast<double>(farPlane);
			const double tanHalf = std::tan(fovD * 0.5);

			// Pure rotation view matrix (no translation, no lookAt precision leak)
			const glm::dmat4 rotD    = glm::mat4_cast(glm::conjugate(glm::dquat(orientation)));
			const glm::dmat4 invRotD = glm::transpose(rotD);
			camRelViewD              = rotD;

			// Finite Reverse-Z [0, 1] with Vulkan inverted Y (matches Pass 1).
			// Pass 2 infinite Reverse-Z swap:
			//   projD = dmat4(0.0); projD[0][0] = 1/(a*t); projD[1][1] = -1/t;
			//   projD[2][3] = -1.0; projD[3][2] = nearD;
			//   invProjD[2][3] = 1.0/nearD; invProjD[3][3] = 0.0;
			//   zBufferParams = vec2(1.0/nearD, 0.0);
			projD = glm::perspectiveRH_ZO(fovD, aspectD, farD, nearD);
			projD[1][1] *= -1.0;

			// Analytical inverse for Vulkan-flipped finite Reverse-Z
			invProjD       = glm::dmat4(0.0);
			invProjD[0][0] = aspectD * tanHalf;
			invProjD[1][1] = -tanHalf;
			invProjD[3][2] = -1.0;
			invProjD[2][3] = (farD - nearD) / (nearD * farD);
			invProjD[3][3] = 1.0 / farD;

			const glm::dmat4 camRelVPD    = projD * camRelViewD;
			const glm::dmat4 invCamRelVPD = invRotD * invProjD;

			// Legacy world-space view built in double (translation kept for Pass 1)
			glm::dmat4 viewD    = rotD;
			viewD[3]            = rotD * glm::dvec4(-position, 1.0);
			glm::dmat4 invViewD = invRotD;
			invViewD[3]         = glm::dvec4(position, 1.0);

			const glm::dmat4 viewProjD    = projD * viewD;
			const glm::dmat4 invViewProjD = invViewD * invProjD;

			camRelViewMatrix        = glm::mat4(camRelViewD);
			camRelViewProjMatrix    = glm::mat4(camRelVPD);
			invCamRelViewProjMatrix = glm::mat4(invCamRelVPD);

			viewMatrix        = glm::mat4(viewD);
			invViewMatrix     = glm::mat4(invViewD);
			projMatrix        = glm::mat4(projD);
			invProjMatrix     = glm::mat4(invProjD);
			viewProjMatrix    = glm::mat4(viewProjD);
			invViewProjMatrix = glm::mat4(invViewProjD);

			projParams    = glm::vec4(fov, static_cast<float>(tanHalf), aspectRatio, nearPlane);
			zBufferParams = glm::vec2(static_cast<float>(invProjD[2][3]), static_cast<float>(invProjD[3][3]));
			cellAnchor    = world::EncodeWorldPosition(position);

			// Gribb-Hartmann planes extracted in double (corrected Bottom/Top for Vulkan Y flip)
			const glm::dmat4& m = viewProjD;
			const glm::dvec4  rawPlanes[6]{
				{m[0][3] + m[0][0], m[1][3] + m[1][0], m[2][3] + m[2][0], m[3][3] + m[3][0]}, // Left
				{m[0][3] - m[0][0], m[1][3] - m[1][0], m[2][3] - m[2][0], m[3][3] - m[3][0]}, // Right
				{m[0][3] - m[0][1], m[1][3] - m[1][1], m[2][3] - m[2][1], m[3][3] - m[3][1]}, // Bottom (flipped Y)
				{m[0][3] + m[0][1], m[1][3] + m[1][1], m[2][3] + m[2][1], m[3][3] + m[3][1]}, // Top    (flipped Y)
				{m[0][3] - m[0][2], m[1][3] - m[1][2], m[2][3] - m[2][2], m[3][3] - m[3][2]}, // Near (z <= w)
				{m[0][2],           m[1][2],           m[2][2],           m[3][2]},           // Far  (z >= 0)
			};

			for (int i = 0; i < 6; ++i) {
				const double len = glm::length(glm::dvec3(rawPlanes[i]));
				frustumPlanes[i] = (len > 1e-12) ? glm::vec4(rawPlanes[i] / len) : glm::vec4(rawPlanes[i]);
			}
		}

	private:
		glm::mat4 invInvProjFromD() const { return glm::mat4(invProjD); }
	};

} // namespace brassica
