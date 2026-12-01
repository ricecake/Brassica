#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "EngineConstants.hpp"
#include "graph/Execution.hpp"
#include "graph/Graph.hpp"
#include "graph/PhysicalResource.hpp"
#include "graph/ResourceCatalog.hpp"
#include "graph/ResourceKey.hpp"
#include "graph/ResourceState.hpp"
#include "graph/VulkanSeam.hpp"
#include "IManager.hpp"

namespace brassica::graph {

	struct TemporalLifetime {
		std::size_t firstPass = SIZE_MAX;
		std::size_t lastPass = 0;
	};

	struct PhysicalResourceRegistryState {
		bool aliasingEnabled{true};

		auto GetReflection() const {
			return std::make_tuple(MakeField(
				"aliasingEnabled",
				"Enable Resource Aliasing",
				&PhysicalResourceRegistryState::aliasingEnabled
			));
		}
	};

	// Owns (or references, for imported resources) the physical Vulkan objects backing the
	// graph's declared resource keys, provisioning them from a compiled Schedule. Handles are
	// std::shared_ptr<PhysicalTexture>/<PhysicalBuffer>: a resource handed out to a consumer
	// stays alive until that reference drops, even if Reset() or a later Provision() call has
	// since released the registry's own reference -- real shared ownership, not just a
	// same-frame borrow.
	class PhysicalResourceRegistry: public ManagerBase<PhysicalResourceRegistry, PhysicalResourceRegistryState>,
									public ResourceServices {
	public:
		using State = PhysicalResourceRegistryState;

		PhysicalResourceRegistry(vk::Device device = {}, VmaAllocator allocator = nullptr, vk::Queue queue = {}):
			m_device(device),
			m_allocator(allocator),
			m_queue(queue),
			m_imagePool(device, allocator),
			m_bufferPool(device, allocator) {}

		~PhysicalResourceRegistry() override {
			if (m_initialized) {
				Shutdown();
			} else {
				Reset();
			}
		}

		void Initialize() override { m_initialized = true; }

		void Shutdown() override {
			Reset();
			m_initialized = false;
		}

		std::string GetManagerName() const override { return "PhysicalResourceRegistry"; }

		State GetState() const override { return State{m_aliasingEnabled}; }

		void SetState(const State& state) override { m_aliasingEnabled = state.aliasingEnabled; }

		PhysicalResourceRegistry(const PhysicalResourceRegistry&) = delete;
		PhysicalResourceRegistry& operator=(const PhysicalResourceRegistry&) = delete;
		PhysicalResourceRegistry(PhysicalResourceRegistry&&) = default;
		PhysicalResourceRegistry& operator=(PhysicalResourceRegistry&&) = default;

		void SetDeviceAndAllocator(vk::Device device, VmaAllocator allocator, vk::Queue queue = {}) {
			m_device = device;
			m_allocator = allocator;
			m_queue = queue;
			m_imagePool = ImageAliasPool(device, allocator);
			m_bufferPool = BufferAliasPool(device, allocator);
		}

		void SetQueue(vk::Queue queue) { m_queue = queue; }

		// Drives every VK_SHARING_MODE_CONCURRENT decision this registry makes (ProvisionTexture/
		// ProvisionBuffer, the alias pools, UploadBufferImmediate/UploadTextureImmediate) --
		// design plan's S4, "Queue-family ownership." Call once real queue families are known
		// (Engine::Init, after queueSet itself is populated); a registry that never calls this
		// keeps every resource EXCLUSIVE, identical to before this existed -- DistinctQueueFamilies
		// of a default-constructed QueueSet is empty, same as this member's own default.
		void SetQueueSet(const QueueSet& queues) { m_concurrentFamilies = DistinctQueueFamilies(queues); }

		[[nodiscard]] std::span<const std::uint32_t> ConcurrentFamilies() const { return m_concurrentFamilies; }

		[[nodiscard]] vk::Device GetDevice() const { return m_device; }

		[[nodiscard]] VmaAllocator GetAllocator() const { return m_allocator; }

		[[nodiscard]] vk::Queue GetQueue() const { return m_queue; }

		// The one persistent instance per converted resource type -- see ResourceCatalog.hpp.
		// Lives here, not as a separate top-level object Engine has to wire everywhere, because
		// everything that needs it (Provision below, and the owning managers/nodes that publish
		// config onto a converted key's instance) already reaches it through this registry.
		[[nodiscard]] ResourceCatalog& Catalog() { return m_catalog; }

		// The engine's one bindless descriptor set (set 1) and which binding holds each array --
		// see Engine::InitGlobalDescriptors for where these are created. Bindings, not a single
		// number: a texture may need a slot in the sampled-2D array, the sampled-2D-array array,
		// or the storage-image array (or two of them at once -- see
		// PhysicalTexture::GetSampledBindlessIndex's comment), and an acceleration structure
		// needs its own array entirely.
		//
		// Deliberately one instance, never duplicated per frame: a resource's descriptor is
		// written once at creation and read for the rest of its life, so unlike the frame set
		// below there is no in-flight copy to keep separate. (An earlier version of this folded
		// the per-frame UBO into this same set, which forced duplicating the whole set -- and
		// therefore every one of these writes -- per frame just for the UBO's sake, reintroducing
		// exactly the in-flight write hazard bindless indexing exists to avoid. The UBO now lives
		// in its own always-bound frameSet/frameSetLayout below, which this registry never writes
		// to -- it's only carried here as a pass-through so PhysicalExecutionBackend::Execute has
		// one place to read both sets from.)
		struct BindlessBindings {
			vk::DescriptorSet       set{};
			vk::DescriptorSetLayout layout{}; // needed at pipeline-creation time, not just bind time
			std::uint32_t           sampledImage2DBinding = 0;
			std::uint32_t           sampledImage2DArrayBinding = 1;
			std::uint32_t           samplerBinding = 2;
			std::uint32_t           storageImageBinding = 3;
			std::uint32_t           accelerationStructureBinding = 4;
			std::uint32_t           sampledImage3DBinding = 5;
			std::uint32_t           storageBufferBinding = 6;
			std::uint32_t           stencilImage2DBinding = 7;
			std::uint32_t           sampledUintImage2DBinding = 8;

			// The always-bound frame set (set 0) -- just the per-frame UBO. Genuinely varies by
			// active frame index (Engine::DrawFrame rebuilds this every frame); this registry
			// never writes into it.
			vk::DescriptorSet       frameSet{};
			vk::DescriptorSetLayout frameSetLayout{};
		};

		void SetGlobalDescriptorSet(const BindlessBindings& bindings) {
			m_bindless = bindings;
			EnsureFallbackTexture();
		}

		// The one real vk::DescriptorSet/vk::DescriptorSetLayout backing every ctx.Index<K>()
		// lookup -- what PhysicalExecutionBackend::Execute reads to populate
		// NodeContext::globalSet/globalSetLayout, so a node can bind it (or build a pipeline
		// layout referencing it) without needing a raw pointer/reference to Engine itself. Both
		// null before SetGlobalDescriptorSet has run.
		[[nodiscard]] vk::DescriptorSet GetBindlessDescriptorSet() const { return m_bindless.set; }

		[[nodiscard]] vk::DescriptorSetLayout GetBindlessDescriptorSetLayout() const { return m_bindless.layout; }

		// The always-bound per-frame UBO set -- what PhysicalExecutionBackend::Execute reads to
		// populate NodeContext::frameSet/frameSetLayout. This registry only carries these
		// through; it never writes to them (see BindlessBindings's comment above).
		[[nodiscard]] vk::DescriptorSet GetFrameDescriptorSet() const { return m_bindless.frameSet; }

		[[nodiscard]] vk::DescriptorSetLayout GetFrameDescriptorSetLayout() const { return m_bindless.frameSetLayout; }

		// The one normalization hook every registry lookup goes through on its way to m_textures/
		// m_buffers/m_accelStructs -- today a plain identity (VersionedKey<K,N>, the one thing
		// this used to collapse to its base, is gone), kept as its own named step rather than
		// inlined away so a future key-aliasing concept has a single place to plug into. Does not
		// follow historyTarget: History<K> is a genuinely different, double-buffered resource (see
		// the temporal-pair storage below), not an alias.
		[[nodiscard]] ResourceId ResolveId(ResourceId id) const { return id; }

		// initialLayout/hasDefinedContents describe what the caller already knows about this
		// import -- see PhysicalTexture's Imported constructor. Defaults are right for a
		// resource re-imported fresh every frame (e.g. the swapchain: about to be fully
		// overwritten, so eUndefined/false is correct); a long-lived import (e.g. the terrain
		// clipmap) must pass its real state or its first touch each frame would derive an
		// eUndefined transition and discard it.
		//
		// frameIndex is only used to time-delay reuse of whatever bindless index the *previous*
		// occupant of this id held (RetireBindlessIndices) -- irrelevant for a resource that's
		// never bindlessly sampled (the swapchain, today), but every import goes through the same
		// path uniformly rather than special-casing "this one doesn't need it."
		void RegisterImportedTexture(
			ResourceId          id,
			vk::Image           image,
			vk::ImageView       view,
			const ResourceDesc& desc,
			vk::ImageLayout     initialLayout = vk::ImageLayout::eUndefined,
			bool                hasDefinedContents = false,
			std::uint64_t       frameIndex = 0
		) {
			const ResourceId resolvedId = ResolveId(id);
			auto             existingIt = m_textures.find(resolvedId);
			if (existingIt != m_textures.end()) {
				RetireBindlessIndices(*existingIt->second, frameIndex);
			}

			auto tex = std::make_shared<PhysicalTexture>(image, view, desc, initialLayout, hasDefinedContents);
			AssignAndWriteBindlessIndices(*tex);
			m_textures[resolvedId] = std::move(tex);
		}

		// Deliberately does not assign a bindless buffer index: every current caller (e.g.
		// AutoExposureBuffer) already has its own fixed, dedicated descriptor binding and doesn't
		// need one -- and unlike RegisterImportedTexture, a resource re-imported every frame with a
		// *different* handle per FRAME_OVERLAP slot (this buffer's whole reason to use import at
		// all) would otherwise burn a fresh bindless slot on every single frame forever, ping-
		// ponging between slots with nothing to reclaim the old one. AssignAndWriteBindlessBufferIndex
		// is for ProvisionBuffer's graph-owned resources instead, whose handle is stable once
		// assigned.
		void RegisterImportedBuffer(
			ResourceId          id,
			vk::Buffer          buffer,
			const ResourceDesc& desc,
			bool                hasDefinedContents = false
		) {
			m_buffers[ResolveId(id)] = std::make_shared<PhysicalBuffer>(buffer, desc, hasDefinedContents);
		}

		template <ResourceRef K>
		void RegisterImportedTexture(
			vk::Image           image,
			vk::ImageView       view,
			const ResourceDesc& desc,
			vk::ImageLayout     initialLayout = vk::ImageLayout::eUndefined,
			bool                hasDefinedContents = false,
			std::uint64_t       frameIndex = 0
		) {
			RegisterImportedTexture(IdOf<K>(), image, view, desc, initialLayout, hasDefinedContents, frameIndex);
		}

		template <ResourceRef K>
		void RegisterImportedBuffer(vk::Buffer buffer, const ResourceDesc& desc, bool hasDefinedContents = false) {
			RegisterImportedBuffer(IdOf<K>(), buffer, desc, hasDefinedContents);
		}

		// No desc, no initial-state parameters: unlike a texture/buffer import, there is nothing
		// caller-supplied to describe here (see PhysicalAccelerationStructure's class comment,
		// PhysicalResource.hpp) -- the handle itself is the entire state.
		//
		// Unlike ProvisionTexture, there is no desc-match early return here -- a rebuilt TLAS
		// always replaces the PhysicalAccelerationStructure object outright (TerrainPass builds a
		// brand new handle each time; see BuildOrUpdateAccelerationStructure). The bindless index
		// is carried forward across that replacement rather than retired+reallocated: it names
		// the *logical* resource (e.g. TerrainTLAS), which doesn't change identity just because
		// its physical handle did, and the descriptor is only rewritten when the raw handle
		// actually changed -- BuildOrUpdateAccelerationStructure already does its own synchronous
		// waitIdle() before this is ever called, so there is no in-flight command buffer that
		// could still be reading the old handle through this slot.
		void RegisterImportedAccelerationStructure(ResourceId id, vk::AccelerationStructureKHR as) {
			const ResourceId    resolvedId = ResolveId(id);
			auto                existingIt = m_accelStructs.find(resolvedId);
			const bool          handleChanged = existingIt == m_accelStructs.end() || existingIt->second->Get() != as;
			const std::uint32_t index = existingIt != m_accelStructs.end() ? existingIt->second->GetBindlessIndex()
																		   : m_accelStructArena.Allocate();

			auto newAS = std::make_shared<PhysicalAccelerationStructure>(as);
			newAS->SetBindlessIndex(index);
			m_accelStructs[resolvedId] = newAS;

			if (handleChanged && as) {
				WriteAccelerationStructureDescriptor(index, as);
			}
		}

		template <ResourceRef K>
		void RegisterImportedAccelerationStructure(vk::AccelerationStructureKHR as) {
			RegisterImportedAccelerationStructure(IdOf<K>(), as);
		}

		// The sampled-array index for id -- the common case, matching what a shader's texture2D[]/
		// texture2DArray[] read uses. 0 (the permanent fallback texture, never assigned to a real
		// resource) covers both "id is not a texture" and "id's texture has no eSampled usage",
		// same as a texture that was simply never registered -- a caller doesn't need to
		// distinguish those, since either way there is nothing meaningful to sample.
		[[nodiscard]] std::uint32_t GetBindlessIndex(ResourceId id) const {
			auto tex = GetTexture(id);
			return tex ? tex->GetSampledBindlessIndex() : 0;
		}

		// The stencil-only-sampled-array index for id -- 0 (no fallback reserved there, unlike
		// GetBindlessIndex) covers both "id is not a texture" and "id's texture has no stencil
		// component", same non-distinguishing reasoning as GetBindlessIndex above.
		[[nodiscard]] std::uint32_t GetStencilBindlessIndex(ResourceId id) const {
			auto tex = GetTexture(id);
			return tex ? tex->GetStencilBindlessIndex() : 0;
		}

		// ResourceServices: the lookup NodeContext::Index<K>() (Execution.hpp) calls through
		// to. Checks the AS registry first since an AS's ResourceId never resolves via
		// GetTexture -- the two kinds are disjoint, so this is never ambiguous -- then falls
		// back to the sampled-image index, same as GetBindlessIndex(id) above. Deliberately
		// does not consider the storage-image arena -- StorageIndexOf below is the explicit way
		// a caller that already knows a resource is storage-only asks for that index instead,
		// rather than this one guessing which arena was meant.
		[[nodiscard]] std::uint32_t IndexOf(ResourceId id) const override {
			if (auto as = GetAccelerationStructure(id)) {
				return as->GetBindlessIndex();
			}
			return GetBindlessIndex(id);
		}

		// ResourceServices: the lookup NodeContext::StorageIndex<K>() calls through to.
		// Unlike IndexOf, there's no AS/sampled fallback to check first -- a storage-image read
		// is never expected to resolve to anything else, so this is just GetStorageBindlessIndex
		// under the interface every node's Execute actually has access to (a NodeContext, not a
		// raw registry pointer).
		[[nodiscard]] std::uint32_t StorageIndexOf(ResourceId id, std::uint32_t mip = 0) const override {
			return GetStorageBindlessIndex(id, mip);
		}

		// ResourceServices: the lookup NodeContext::StencilIndex<K>() calls through to.
		[[nodiscard]] std::uint32_t StencilIndexOf(ResourceId id) const override {
			return GetStencilBindlessIndex(id);
		}

		// ResourceServices: the lookup NodeContext::BufferIndex<K>() (Execution.hpp) calls through
		// to -- the storage-buffer analogue of StorageIndexOf, since buffers have no sampled/
		// storage duality to disambiguate (see AssignAndWriteBindlessBufferIndex's comment).
		[[nodiscard]] std::uint32_t BufferIndexOf(ResourceId id) const override {
			auto buf = GetBuffer(id);
			return buf ? buf->GetBindlessIndex() : 0u;
		}

		void WaitIdle() override;

		// Not part of ResourceServices -- nothing calls these except Util.hpp's
		// CreateAndRegisterStaticBuffer/Texture, a pre-frame-loop static-asset path that
		// genuinely can't ride NodeContext::Write/WriteSpan (there is no frame, no NodeContext,
		// no graph command buffer yet when it runs). Defined in Util.hpp for the same reason as
		// BeginHostWrite/EndHostWrite below -- the real bodies need vk::Buffer(Image)Copy/VMA.
		void UploadBufferImmediate(ResourceId id, const void* data, std::size_t sizeBytes, const ResourceDesc& desc);

		void UploadTextureImmediate(
			ResourceId          id,
			const void*         pixelData,
			std::size_t         sizeBytes,
			const ResourceDesc& desc,
			vk::ImageLayout     targetLayout
		);

		// Not ResourceId-keyed, unlike UploadTextureImmediate above -- for a caller with a
		// runtime-counted set of textures with no compile-time key per texture (e.g. GltfModel's
		// textures, one per loaded glTF image), where there is no single "the" resource id to
		// store this under. The caller owns the returned PhysicalTexture (keeps it alive via the
		// shared_ptr) and reads its bindless index back via GetSampledBindlessIndex(). A
        // deliberately independent implementation from UploadTextureImmediate rather than a
        // shared refactor -- see Util.hpp's definition for why.
		std::shared_ptr<PhysicalTexture> CreateAndUploadTexture2D(
			const void*         pixelData,
			std::size_t         sizeBytes,
			const ResourceDesc& desc,
			vk::ImageLayout     targetLayout = vk::ImageLayout::eShaderReadOnlyOptimal
		);

		// ResourceServices: NodeContext::Write<K>/WriteSpan<K> call through to these. Defined in
		// Util.hpp, same as the three above -- the real bodies need vk::Buffer(Image)Copy/VMA,
		// which would bloat this class if inlined here.
		std::span<std::byte> BeginHostWrite(
			ResourceId      id,
			std::size_t     sizeBytes,
			std::uint64_t   frameIndex,
			bool            insideRendering,
			ExecutionDomain domain
		) override;

		void EndHostWrite(ResourceId id, CommandBuffer cmd) override;

		template <ResourceRef K>
		[[nodiscard]] std::uint32_t GetBindlessIndex() const {
			return GetBindlessIndex(IdOf<K>());
		}

		// The storage-image-array index for id. Only ever meaningful for a key a node already
		// knows is a storage image (e.g. a compute LUT it writes via imageStore). Index 0 is
		// reserved-but-unwritten here too (see BindlessArena) purely so "0" reliably means "never
		// assigned" for retirement bookkeeping -- unlike the sampled array, nothing ever writes a
		// real descriptor at slot 0 here, since a storage-image read is never expected to fall
		// back to anything.
		[[nodiscard]] std::uint32_t GetStorageBindlessIndex(ResourceId id, std::uint32_t mip = 0) const {
			auto tex = GetTexture(id);
			if (!tex) {
				return 0;
			}
			return tex->HasPerMipStorage() ? tex->GetMipStorageBindlessIndex(mip) : tex->GetStorageBindlessIndex();
		}

		template <ResourceRef K>
		[[nodiscard]] std::uint32_t GetStorageBindlessIndex(std::uint32_t mip = 0) const {
			return GetStorageBindlessIndex(IdOf<K>(), mip);
		}

		// The acceleration-structure-array index for id.
		[[nodiscard]] std::uint32_t GetAccelerationStructureBindlessIndex(ResourceId id) const {
			auto as = GetAccelerationStructure(id);
			return as ? as->GetBindlessIndex() : 0;
		}

		template <ResourceRef K>
		[[nodiscard]] std::uint32_t GetAccelerationStructureBindlessIndex() const {
			return GetAccelerationStructureBindlessIndex(IdOf<K>());
		}

		[[nodiscard]] std::shared_ptr<const PhysicalTexture> GetTexture(ResourceId id) const {
			auto it = m_textures.find(ResolveId(id));
			return it != m_textures.end() ? it->second : nullptr;
		}

		template <ResourceRef K>
		[[nodiscard]] std::shared_ptr<const PhysicalTexture> GetTexture() const {
			return GetTexture(IdOf<K>());
		}

		// Non-const overloads, resolved by the constness of the registry reference the caller
		// holds. This is what lets DynamicRenderingWrapper::Begin (const PhysicalResourceRegistry&)
		// read tracked state but never mutate it, while BarrierTranslator (non-const registry)
		// can update layout/stage/access after emitting a barrier -- the signatures encode which
		// side of the barrier-synthesis seam is allowed to touch tracked state, rather than
		// relying on `mutable` fields that every const-holding caller could otherwise corrupt.
		[[nodiscard]] std::shared_ptr<PhysicalTexture> GetTexture(ResourceId id) {
			auto it = m_textures.find(ResolveId(id));
			return it != m_textures.end() ? it->second : nullptr;
		}

		template <ResourceRef K>
		[[nodiscard]] std::shared_ptr<PhysicalTexture> GetTexture() {
			return GetTexture(IdOf<K>());
		}

		[[nodiscard]] std::shared_ptr<const PhysicalBuffer> GetBuffer(ResourceId id) const {
			auto it = m_buffers.find(ResolveId(id));
			return it != m_buffers.end() ? it->second : nullptr;
		}

		template <ResourceRef K>
		[[nodiscard]] std::shared_ptr<const PhysicalBuffer> GetBuffer() const {
			return GetBuffer(IdOf<K>());
		}

		[[nodiscard]] std::shared_ptr<PhysicalBuffer> GetBuffer(ResourceId id) {
			auto it = m_buffers.find(ResolveId(id));
			return it != m_buffers.end() ? it->second : nullptr;
		}

		template <ResourceRef K>
		[[nodiscard]] std::shared_ptr<PhysicalBuffer> GetBuffer() {
			return GetBuffer(IdOf<K>());
		}

		[[nodiscard]] std::shared_ptr<const PhysicalAccelerationStructure>
		GetAccelerationStructure(ResourceId id) const {
			auto it = m_accelStructs.find(ResolveId(id));
			return it != m_accelStructs.end() ? it->second : nullptr;
		}

		template <ResourceRef K>
		[[nodiscard]] std::shared_ptr<const PhysicalAccelerationStructure> GetAccelerationStructure() const {
			return GetAccelerationStructure(IdOf<K>());
		}

		[[nodiscard]] std::shared_ptr<PhysicalAccelerationStructure> GetAccelerationStructure(ResourceId id) {
			auto it = m_accelStructs.find(ResolveId(id));
			return it != m_accelStructs.end() ? it->second : nullptr;
		}

		template <ResourceRef K>
		[[nodiscard]] std::shared_ptr<PhysicalAccelerationStructure> GetAccelerationStructure() {
			return GetAccelerationStructure(IdOf<K>());
		}

		// Analysis & Provisioning: computes lifetimes for all realizations in the compiled
		// schedule, then provisions textures and buffers. Supports transient aliasing across
		// non-overlapping stage lifetimes when enabled (see ImageAliasPool/BufferAliasPool in
		// PhysicalResource.hpp).
		//
		// Lifetime is measured in stage indices, not flat node-slot indices: a resource touched
		// anywhere within stage N is "alive during stage N". That's coarser than per-node, but
		// it's the correct granularity given a Schedule -- nodes sharing a stage are provably
		// independent and may run concurrently, so a lifetime window can never straddle a single
		// stage boundary in a way that would let two live-at-once resources alias.
		//
		// frameIndex selects which of a History<K> pair's two physical slots K and History<K>
		// resolve to this frame -- see ProvisionTemporalPairs below.
		// nodes is optional (defaults empty) and used only to name nodes in diagnostics below --
		// a caller with a real Graph passes graph.Nodes(); a caller testing Provision() against a
		// hand-built Schedule/Recipe pair with no NodeHandle to offer gets numeric fallback names
		// instead, not a compile error. ctx is optional too (defaults empty) and used only to
		// evaluate a converted key's own Desc() via m_catalog -- a caller with no FrameContext to
		// offer just never gets the catalog-preferred desc, falling back to whatever a legacy
		// node realization supplied, same as before the catalog existed.
		void Provision(
			const Schedule&             schedule,
			std::span<const Recipe>     recipes,
			std::uint64_t               frameIndex,
			bool                        enableAliasing = true,
			std::span<const NodeHandle> nodes = {},
			const FrameContext&         ctx = {}
		) {
			// Design plan's S2 auto-registration: runs every realization's ensureCatalog
			// (Execution.hpp/ResourceCatalog.hpp) for EVERY recipe, active or not -- registration
			// must never depend on a node's Setup() being active this frame, or a key only ever
			// touched by a currently-disabled feature would never get a catalog entry at all.
			// Deliberately its own pass, before ProvisionTemporalPairs or anything else below that
			// might query m_catalog.DescFor(): a key's first Create/Read/Modify<K>() access,
			// wherever it appears in the recipe list, is enough to seed its catalog instance.
			for (const Recipe& recipe : recipes) {
				for (const ResourceRealization& r : recipe.realizations) {
					if (r.ensureCatalog) {
						r.ensureCatalog(m_catalog);
					}
				}
			}

			ProvisionTemporalPairs(recipes, frameIndex, ctx);

			// Bindless indices retired by an earlier Provision() (a texture replaced by a resize,
			// most likely -- see ProvisionTexture) become reusable once enough frames have passed
			// that nothing in flight can still reference them. See BindlessArena's comment.
			m_sampledArena.ProcessRetirements(frameIndex);
			m_sampledArrayArena.ProcessRetirements(frameIndex);
			m_sampledStencilArena.ProcessRetirements(frameIndex);
			m_storageArena.ProcessRetirements(frameIndex);
			m_accelStructArena.ProcessRetirements(frameIndex);
			ProcessBufferRetirements(frameIndex);
			ProcessTextureRetirements(frameIndex);

			std::unordered_map<ResourceId, TemporalLifetime> lifetimes;
			for (std::size_t stageIndex = 0; stageIndex < schedule.stages.size(); ++stageIndex) {
				// Same-stage conflicting-layout detection: two nodes sharing a stage are provably
				// independent (ScheduleStage's documented invariant, Graph.hpp) and therefore
				// unschedulable relative to each other. If they derive different target layouts
				// for the same image key, that's a graph-authoring bug -- not a gap a barrier can
				// paper over -- so this throws rather than silently letting BarrierBatch::Add's
				// access-promotion (Execution.hpp) pick a winner. Scoped to images: a buffer has
				// no layout to conflict over.
				std::unordered_map<ResourceId, vk::ImageLayout> stageImageLayouts;

				// Same-stage conflicting-ACCESS detection: broader than the layout check above,
				// which only catches images whose *derived layout* disagrees -- a storage image's
				// Read and Write both derive eGeneral (ResourceState.hpp), and a buffer has no
				// layout at all, so neither would be caught there even though a writer sharing a
				// stage with any other accessor of the same key is exactly as real a race on those
				// kinds. Keyed by nodeIndex (not by realization) so one node realizing the same key
				// twice -- a real, currently-tolerated drift bug elsewhere, not a race -- never
				// looks like two independent nodes conflicting; see the per-node merge below.
				std::unordered_map<ResourceId, std::unordered_map<std::size_t, AccessKind>> stageAccessByNode;

				for (std::size_t nodeIndex : schedule.stages[stageIndex].nodes) {
					if (nodeIndex >= recipes.size()) {
						continue;
					}
					const auto& recipe = recipes[nodeIndex];
					if (!recipe.isActive) {
						continue;
					}

					for (const auto& r : recipe.realizations) {
						// Resolved once and used throughout: every version of a key shares one
						// lifetime, one same-stage layout check, and one physical resource -- see
						// ResolveId's comment above.
						const ResourceId resolvedKey = ResolveId(r.key);

						auto& lt = lifetimes[resolvedKey];
						lt.firstPass = std::min(lt.firstPass, stageIndex);
						lt.lastPass = std::max(lt.lastPass, stageIndex);

						// Merge this node's own realizations of resolvedKey into one access
						// summary first (same promotion BarrierBatch::Add uses: either side
						// writing makes the pair ReadWrite), *then* compare across nodes below.
						auto& perNode = stageAccessByNode[resolvedKey];
						auto [accessIt, accessInserted] = perNode.try_emplace(nodeIndex, r.access);
						if (!accessInserted && accessIt->second != r.access) {
							accessIt->second = AccessKind::ReadWrite;
						}

						// Same-stage layout conflicts only apply to images -- buffers have no
						// layout, and an AccelerationStructure realization has no ResourceDesc
						// fields DeriveImageState could meaningfully interpret at all (see
						// PhysicalAccelerationStructure's class comment). Skip anything that
						// isn't an image, rather than skip only Buffer, so a new non-image kind
						// added later doesn't silently fall through into DeriveImageState.
						// Resolved through EffectiveDesc, which reads the catalog -- a realization
						// no longer carries a desc of its own at all (the .Desc() escape hatch is
						// gone, S2b), so this is the only way to know what kind resolvedKey
						// actually is.
						const ResourceDesc effectiveForLayoutCheck = EffectiveDesc(resolvedKey, ctx);
						if (effectiveForLayoutCheck.kind != ResourceDesc::Kind::Image2D &&
						    effectiveForLayoutCheck.kind != ResourceDesc::Kind::Image3D) {
							continue;
						}
						const vk::ImageLayout derivedLayout = DeriveImageState(
																  r.access,
																  recipe.domain,
																  effectiveForLayoutCheck.usageMask
																	  ? vk::ImageUsageFlags(effectiveForLayoutCheck.usageMask)
																	  : vk::ImageUsageFlags{},
																  static_cast<vk::Format>(effectiveForLayoutCheck.formatCode),
																  r.asAttachment
						)
																  .layout;

						auto [it, inserted] = stageImageLayouts.try_emplace(resolvedKey, derivedLayout);
						if (!inserted && it->second != derivedLayout) {
							throw std::runtime_error(
								"PhysicalResourceRegistry::Provision: two nodes in the same schedule "
								"stage derive different target layouts for resource '" +
								std::string(resolvedKey->name) + "'"
							);
						}
					}
				}

				for (const auto& [resolvedKey, perNode] : stageAccessByNode) {
					if (perNode.size() < 2) {
						continue;
					}
					bool anyWriter = false;
					bool anyHost = false;
					bool anyNonHost = false;
					for (const auto& [nodeIndex, access] : perNode) {
						if (access == AccessKind::Write || access == AccessKind::ReadWrite) {
							anyWriter = true;
						}
						if (recipes[nodeIndex].domain == ExecutionDomain::Host) {
							anyHost = true;
						} else {
							anyNonHost = true;
						}
					}
					if (anyWriter) {
						throw std::runtime_error(
							"PhysicalResourceRegistry::Provision: " + std::to_string(perNode.size()) +
							" distinct nodes in the same schedule stage access resource '" +
							std::string(resolvedKey->name) +
							"' and at least one of them writes it -- these nodes are provably "
							"unordered relative to each other (ScheduleStage's invariant), so this "
							"is a real race, not something a barrier can resolve"
						);
					}
					if (anyHost && anyNonHost) {
						throw std::runtime_error(
							"PhysicalResourceRegistry::Provision: resource '" + std::string(resolvedKey->name) +
							"' is read by both a Host-domain node and a GPU-domain node in the same "
							"schedule stage -- these derive different resource states "
							"(ResourceState.hpp) and cannot share a stage"
						);
					}
				}
			}

			// Every key reaching the catalog lookup below is a real CatalogKey (SetupBuilder::
			// Record<K>'s requires-clause, S2b) -- its own Desc() is the only source of truth,
			// unconditionally, with no schedule-order dependence and nothing to disagree with:
			// every realization of one key necessarily resolves to the exact same desc. This
			// collapses what used to be a last-writer-wins apparatus (lessons #9/#10/#12a) into a
			// plain map of resolved descs.
			std::unordered_map<ResourceId, ResourceDesc> descsToProvision;
			for (const auto& stage : schedule.stages) {
				for (std::size_t nodeIndex : stage.nodes) {
					if (nodeIndex >= recipes.size()) {
						continue;
					}
					const auto& recipe = recipes[nodeIndex];
					if (!recipe.isActive) {
						continue;
					}

					for (const auto& r : recipe.realizations) {
						const ResourceId resolvedKey = ResolveId(r.key);

						// AccelerationStructure is always pre-registered by the caller (via
						// RegisterImportedAccelerationStructure) before Setup/Compile run --
						// there is nothing to provision, and neither ProvisionBuffer nor
						// ProvisionTexture below knows how to handle this kind. Checked against
						// m_accelStructs directly (ground truth: every AS key is registered
						// there, nowhere else).
						if (m_accelStructs.contains(resolvedKey)) {
							continue;
						}

						auto texIt = m_textures.find(resolvedKey);
						if (texIt != m_textures.end() && texIt->second->IsImported()) {
							continue;
						}
						auto bufIt = m_buffers.find(resolvedKey);
						if (bufIt != m_buffers.end() && bufIt->second->IsImported()) {
							continue;
						}

						const auto catalogDesc = m_catalog.DescFor(resolvedKey, ctx);
						if (!catalogDesc) {
							// Should be unreachable: every non-AS, non-Imported key declared
							// through SetupBuilder::Create/Read/Modify is required to be a
							// CatalogKey, so EnsureCatalogEntry (run for every realization of
							// every recipe at the top of this function) already registered it.
							throw std::runtime_error(
								"PhysicalResourceRegistry::Provision: resource '" + std::string(resolvedKey->name) +
								"' has no catalog entry -- every non-AS, non-Imported key must be a "
								"CatalogKey"
							);
						}
						descsToProvision[resolvedKey] = *catalogDesc;
					}
				}
			}

			for (const auto& [id, desc] : descsToProvision) {
				if (desc.kind == ResourceDesc::Kind::Buffer) {
					ProvisionBuffer(id, desc, lifetimes[id], enableAliasing, frameIndex);
				} else { // Image2D / Image3D
					ProvisionTexture(id, desc, lifetimes[id], enableAliasing, frameIndex);
				}
			}
		}

		// Drops the registry's own references. If nothing else still holds a shared_ptr to a
		// given resource, its RAII destructor runs and the GPU objects are freed now -- but if
		// something else does still hold one (a subgraph, a debug view, ...), that resource
		// correctly outlives this call. That's the real-sharing tradeoff versus the old
		// DestroyResources(), which destroyed unconditionally and synchronously.
		void Reset() {
			m_textures.clear();
			m_buffers.clear();
			m_accelStructs.clear();
			m_temporalTexturePairs.clear();
			m_temporalBufferPairs.clear();
			m_imagePool.Reset();
			m_bufferPool.Reset();
			m_sampledArena.Reset();
			m_sampledArrayArena.Reset();
			m_sampledStencilArena.Reset();
			m_storageArena.Reset();
			m_accelStructArena.Reset();
			m_fallbackTexture.reset();
			for (auto& [id, ring] : m_stagingBuffers) {
				for (auto& slot : ring.slots) {
					if (slot.buffer) {
						vmaDestroyBuffer(m_allocator, static_cast<VkBuffer>(slot.buffer), slot.allocation);
					}
				}
			}
			m_stagingBuffers.clear();
			m_hostWriteFrame.clear();
			m_pendingHostWrites.clear();
		}

	private:
		// One CPU-visible staging slot for a Staged BeginHostWrite -- grows (destroy + recreate)
		// on demand, never shrinks. Purely a copy *source*: nothing ever binds this into a
		// descriptor, so unlike PhysicalBuffer's Mapped ring (PhysicalResource.hpp) or a replaced
		// buffer in ProvisionBuffer, growing it needs no retirement delay -- unrelated code holds
		// no handle to invalidate, and the only thing that ever read a prior allocation here (an
		// already-recorded copy command from FRAME_OVERLAP frames ago) is guaranteed complete by
		// DrawFrame's timeline-semaphore wait before this slot's index is reused.
		struct StagingSlot {
			vk::Buffer    buffer{};
			VmaAllocation allocation{};
			void*         mapped = nullptr;
			std::size_t   capacity = 0;
		};

		struct StagingRing {
			std::array<StagingSlot, brassica::FRAME_OVERLAP> slots{};
		};

		StagingSlot& AcquireStagingSlot(ResourceId id, std::size_t sizeBytes, std::uint64_t frameIndex) {
			StagingRing& ring = m_stagingBuffers[id];
			StagingSlot& slot = ring.slots[frameIndex % brassica::FRAME_OVERLAP];
			if (slot.capacity >= sizeBytes) {
				return slot;
			}
			if (slot.buffer) {
				vmaDestroyBuffer(m_allocator, static_cast<VkBuffer>(slot.buffer), slot.allocation);
				slot = StagingSlot{};
			}

			VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
			bufferInfo.size = sizeBytes;
			bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
			VmaAllocationCreateInfo allocInfo{};
			allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
			allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

			VkBuffer          rawBuffer = VK_NULL_HANDLE;
			VmaAllocationInfo allocResult{};
			if (vmaCreateBuffer(m_allocator, &bufferInfo, &allocInfo, &rawBuffer, &slot.allocation, &allocResult) !=
			    VK_SUCCESS) {
				throw std::runtime_error("Failed to allocate staging buffer via VMA!");
			}
			slot.buffer = rawBuffer;
			slot.mapped = allocResult.pMappedData;
			slot.capacity = sizeBytes;
			return slot;
		}

		std::unordered_map<ResourceId, StagingRing>                           m_stagingBuffers;
		std::unordered_map<ResourceId, std::uint64_t>                         m_hostWriteFrame;
		std::unordered_map<ResourceId, std::pair<std::uint64_t, std::size_t>> m_pendingHostWrites;

		// A monotonically-growing bindless-array index space with recycling. Index 0 is never
		// handed out by Allocate() -- reserved universally (not just in the sampled array, which
		// actually writes a real fallback texture there) purely so "index == 0" reliably means
		// "never assigned" wherever a caller needs to ask that, e.g. RetireBindlessIndices below.
		//
		// Retire() doesn't free immediately: a resource that's just been replaced (a window
		// resize changing every extent-derived desc, most likely) might still be referenced by a
		// command buffer recorded before the replacement and not yet retired by the GPU, so a
		// released index is held for kRetireDelayFrames before Allocate() can hand it out again.
		// Belt-and-braces -- today's one path that changes descs (Engine::RecreateSwapchain)
		// already calls device.waitIdle() before anything reaches Provision() again, so nothing
		// currently exercises the delay for real -- but the invariant belongs here, not in
		// whichever caller happens to be idle-safe today.
		class BindlessArena {
		public:
			[[nodiscard]] std::uint32_t Allocate() {
				if (!m_freeList.empty()) {
					std::uint32_t index = m_freeList.back();
					m_freeList.pop_back();
					return index;
				}
				return m_nextIndex++;
			}

			void Retire(std::uint32_t index, std::uint64_t frameIndex) {
				m_retiring.push_back({frameIndex + kRetireDelayFrames, index});
			}

			void ProcessRetirements(std::uint64_t frameIndex) {
				std::erase_if(m_retiring, [&](const auto& entry) {
					if (entry.first > frameIndex) {
						return false;
					}
					m_freeList.push_back(entry.second);
					return true;
				});
			}

			void Reset() {
				m_nextIndex = 1;
				m_freeList.clear();
				m_retiring.clear();
			}

		private:
			static constexpr std::uint64_t kRetireDelayFrames = 2;

			std::uint32_t                                        m_nextIndex{1};
			std::vector<std::uint32_t>                           m_freeList;
			std::vector<std::pair<std::uint64_t, std::uint32_t>> m_retiring;
		};

		enum class SampledImageKind { Plain2D, Array2D, Volume3D };

		void WriteSampledImageDescriptor(
			std::uint32_t    index,
			vk::ImageView    view,
			vk::ImageLayout  layout,
			SampledImageKind kind
		) {
			if (!m_bindless.set) {
				return;
			}
			std::uint32_t binding = m_bindless.sampledImage2DBinding;
			if (kind == SampledImageKind::Array2D) {
				binding = m_bindless.sampledImage2DArrayBinding;
			} else if (kind == SampledImageKind::Volume3D) {
				binding = m_bindless.sampledImage3DBinding;
			}
			if (binding == 0xFFFFFFFFu) {
				return;
			}
			vk::DescriptorImageInfo imageInfo{{}, view, layout};
			vk::WriteDescriptorSet  write{
                m_bindless.set,
                binding,
                index,
                1,
                vk::DescriptorType::eSampledImage,
                &imageInfo,
            };
			m_device.updateDescriptorSets(write, {});
		}

		// Writes into the stencil-only sampled catalog (bindless.glsl's uUTextures2D, binding 7) --
		// a single binding, unlike WriteSampledImageDescriptor's Plain2D/Array2D/Volume3D split,
		// since a stencil-aspect view only ever comes from a plain 2D depth-stencil texture today.
		void WriteStencilSampledImageDescriptor(std::uint32_t index, vk::ImageView view, vk::ImageLayout layout) {
			if (!m_bindless.set || m_bindless.stencilImage2DBinding == 0xFFFFFFFFu) {
				return;
			}
			vk::DescriptorImageInfo imageInfo{{}, view, layout};
			vk::WriteDescriptorSet  write{
                m_bindless.set,
                m_bindless.stencilImage2DBinding,
                index,
                1,
                vk::DescriptorType::eSampledImage,
                &imageInfo,
            };
			m_device.updateDescriptorSets(write, {});
		}

		void WriteStorageImageDescriptor(std::uint32_t index, vk::ImageView view) {
			if (!m_bindless.set || m_bindless.storageImageBinding == 0xFFFFFFFFu) {
				return;
			}
			// Always eGeneral: the only layout a storage image is ever legally accessed through
			// (DeriveImageState's Storage-usage branches, ResourceState.hpp, agree).
			vk::DescriptorImageInfo imageInfo{{}, view, vk::ImageLayout::eGeneral};
			vk::WriteDescriptorSet  write{
                m_bindless.set,
                m_bindless.storageImageBinding,
                index,
                1,
                vk::DescriptorType::eStorageImage,
                &imageInfo,
            };
			m_device.updateDescriptorSets(write, {});
		}

		void WriteAccelerationStructureDescriptor(std::uint32_t index, vk::AccelerationStructureKHR as) {
			if (!m_bindless.set || m_bindless.accelerationStructureBinding == 0xFFFFFFFFu) {
				return;
			}
			vk::WriteDescriptorSetAccelerationStructureKHR asInfo{};
			asInfo.setAccelerationStructures(as);
			vk::WriteDescriptorSet write{
				m_bindless.set,
				m_bindless.accelerationStructureBinding,
				index,
				1,
				vk::DescriptorType::eAccelerationStructureKHR,
				nullptr,
			};
			write.pNext = &asInfo;
			m_device.updateDescriptorSets(write, {});
		}

		void WriteStorageBufferDescriptor(std::uint32_t index, vk::Buffer buffer, vk::DeviceSize size) {
			if (!m_bindless.set || m_bindless.storageBufferBinding == 0xFFFFFFFFu) {
				return;
			}
			vk::DescriptorBufferInfo bufferInfo{buffer, 0, size};
			vk::WriteDescriptorSet   write{
                m_bindless.set,
                m_bindless.storageBufferBinding,
                index,
                1,
                vk::DescriptorType::eStorageBuffer,
                nullptr,
                &bufferInfo,
            };
			m_device.updateDescriptorSets(write, {});
		}

		// Same shape as AssignAndWriteBindlessIndices, one arena instead of two: a buffer has no
		// sampled/storage duality the way an image does (there is no "combined buffer sampler"),
		// so eStorageBuffer usage is the only thing that ever grants a bindless slot here. Called
		// exactly where a buffer's handle is actually settled -- ProvisionBuffer's replace path and
		// RegisterImportedBuffer -- never on the "already provisioned, matching desc" early-return
		// path, so a stable resource's index, once assigned, is never reassigned.
		void AssignAndWriteBindlessBufferIndex(PhysicalBuffer& buf) {
			if (!m_bindless.set) {
				return;
			}
			const auto& desc = buf.GetDesc();
			const auto  usage = desc.usageMask ? vk::BufferUsageFlags(desc.usageMask) : vk::BufferUsageFlags{};
			if (!(usage & vk::BufferUsageFlagBits::eStorageBuffer)) {
				return;
			}
			const std::uint32_t index = m_bufferArena.Allocate();
			buf.SetBindlessIndex(index);
			WriteStorageBufferDescriptor(index, buf.GetBuffer(), desc.byteSize);
		}

		// Assigns and writes whichever of the sampled/storage arrays this texture's usage calls
		// for -- both, if it has both (see PhysicalTexture::GetSampledBindlessIndex's comment).
		// No-ops entirely if SetGlobalDescriptorSet was never called, so a registry used the way
		// every test before this one used it (no bindless set at all) behaves exactly as before.
		void AssignAndWriteBindlessIndices(PhysicalTexture& tex) {
			if (!m_bindless.set) {
				return;
			}
			const auto&            desc = tex.GetDesc();
			const auto             usage = desc.usageMask ? vk::ImageUsageFlags(desc.usageMask) : vk::ImageUsageFlags{};
			const bool             isVolume = desc.kind == ResourceDesc::Kind::Image3D;
			const bool             isArray = !isVolume && desc.layers > 1;
			const SampledImageKind sampledKind = isVolume
				? SampledImageKind::Volume3D
				: (isArray ? SampledImageKind::Array2D : SampledImageKind::Plain2D);

			if (usage & vk::ImageUsageFlagBits::eSampled) {
				// A plain-2D, a 2D-array, and a 3D-volume texture each write into an independently-
				// sized Vulkan array (sampledImage2DBinding / sampledImage2DArrayBinding /
				// sampledImage3DBinding) -- sharing one counter between them would let one kind's
				// index grow past that binding's own (typically much smaller) descriptorCount and
				// spill into whatever binding happens to sit next, which the validation layer
				// reports as a descriptorType mismatch on the overflowed write, not as an
				// out-of-range index.
				BindlessArena& arena = isVolume ? m_sampled3DArena : (isArray ? m_sampledArrayArena : m_sampledArena);
				const std::uint32_t index = arena.Allocate();
				tex.SetSampledBindlessIndex(index);
				// Derived by the same function BarrierTranslator uses (ResourceState.hpp), so this
				// descriptor's layout can never diverge from whatever layout the barrier seam
				// actually puts the image in -- a Storage|Sampled image (e.g.
				// ComputeStorageImageDesc) correctly resolves to eGeneral here too, matching its
				// storage-array entry, which a hardcoded eShaderReadOnlyOptimal would have gotten
				// wrong. Assumes Graphics-domain sampling; nothing currently threads through which
				// domain will actually bind this descriptor.
				const vk::ImageLayout layout = DeriveImageState(
												   AccessKind::Read,
												   ExecutionDomain::Graphics,
												   usage,
												   static_cast<vk::Format>(desc.formatCode)
				)
												   .layout;
				// GetSampledView(), not GetView(): for a combined depth-stencil format, the real
				// view spans both aspects (legal for an attachment, illegal for a sampled
				// descriptor) -- GetSampledView() returns the depth-only view PhysicalTexture::
				// CreateView built specifically for this case, or the one real view for every
				// other format.
				WriteSampledImageDescriptor(index, tex.GetSampledView(), layout, sampledKind);

				// A combined depth-stencil format additionally gets a second, independent index
				// into the stencil-only sampled catalog (bindless.glsl's uUTextures2D) -- the same
				// layout applies, since both aspects of a depth-stencil image transition together
				// (there is no separate-depth-stencil-layout support in this registry's barrier
				// seam). GetStencilSampledView() returns a null handle for every other format, so
				// this never fires for them.
				if (HasStencilComponent(static_cast<vk::Format>(desc.formatCode))) {
					const std::uint32_t stencilIndex = m_sampledStencilArena.Allocate();
					tex.SetStencilBindlessIndex(stencilIndex);
					WriteStencilSampledImageDescriptor(stencilIndex, tex.GetStencilSampledView(), layout);
				}
			}
			if (usage & vk::ImageUsageFlagBits::eStorage) {
				if (tex.HasPerMipStorage()) {
					// tex.GetView() spans every mip -- illegal to bind as a storage image
					// (VUID-VkWriteDescriptorSet-descriptorType-04152 requires levelCount == 1).
					// One index + one single-mip view per level instead (CreateView,
					// PhysicalResource.hpp, built these only because desc.mips > 1 here).
					for (std::uint32_t mip = 0; mip < tex.MipViewCount(); ++mip) {
						const std::uint32_t index = m_storageArena.Allocate();
						tex.SetMipStorageBindlessIndex(mip, index);
						WriteStorageImageDescriptor(index, tex.GetMipView(mip));
					}
				} else {
					const std::uint32_t index = m_storageArena.Allocate();
					tex.SetStorageBindlessIndex(index);
					WriteStorageImageDescriptor(index, tex.GetView());
				}
			}
		}

		// Called just before a texture is replaced outright (ProvisionTexture's desc-mismatch
		// path, or RegisterImportedTexture overwriting a prior import) -- its old slots become
		// reusable once ProcessRetirements confirms enough frames have passed, not immediately.
		void RetireBindlessIndices(const PhysicalTexture& tex, std::uint64_t frameIndex) {
			if (tex.GetSampledBindlessIndex() != 0) {
				// Must route to the same arena AssignAndWriteBindlessIndices originally drew from
				// -- recomputed from the desc rather than cached anywhere, since it's already the
				// single source of truth for which array a texture's sampled index lives in.
				const auto&    texDesc = tex.GetDesc();
				const bool     isVolume = texDesc.kind == ResourceDesc::Kind::Image3D;
				BindlessArena& arena = isVolume ? m_sampled3DArena
												: (texDesc.layers > 1 ? m_sampledArrayArena : m_sampledArena);
				arena.Retire(tex.GetSampledBindlessIndex(), frameIndex);
			}
			if (tex.GetStencilBindlessIndex() != 0) {
				m_sampledStencilArena.Retire(tex.GetStencilBindlessIndex(), frameIndex);
			}
			if (tex.HasPerMipStorage()) {
				for (std::uint32_t mip = 0; mip < tex.MipViewCount(); ++mip) {
					const std::uint32_t index = tex.GetMipStorageBindlessIndex(mip);
					if (index != 0) {
						m_storageArena.Retire(index, frameIndex);
					}
				}
			} else if (tex.GetStorageBindlessIndex() != 0) {
				m_storageArena.Retire(tex.GetStorageBindlessIndex(), frameIndex);
			}
		}

		// A permanent 1x1 texture at sampled-array index 0, so nonuniformEXT-indexing a key that
		// was never registered (GetBindlessIndex's 0-on-miss) reads a real, harmless descriptor
		// instead of hitting undefined behavior. Created lazily, on the first
		// SetGlobalDescriptorSet call that actually provides a set -- its contents/layout are
		// left for a future stage to actually initialize (nothing samples the bindless array yet
		// at this point in the migration); only its descriptor identity is real from here on.
		void EnsureFallbackTexture() {
			if (m_fallbackTexture) {
				return;
			}
			ResourceDesc desc{
				.kind = ResourceDesc::Kind::Image2D,
				.width = 1,
				.height = 1,
				.formatCode = static_cast<std::uint32_t>(vk::Format::eR8G8B8A8Srgb),
				.usageMask = static_cast<std::uint32_t>(
					vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst
				),
			};
			m_fallbackTexture = std::make_shared<PhysicalTexture>(m_device, m_allocator, desc, m_concurrentFamilies);
			const std::uint32_t index = m_sampledArena.Allocate();
			m_fallbackTexture->SetSampledBindlessIndex(index);
			WriteSampledImageDescriptor(
				index,
				m_fallbackTexture->GetView(),
				vk::ImageLayout::eShaderReadOnlyOptimal,
				SampledImageKind::Plain2D
			);
		}

		// A History<K> realization means "last frame's K" -- a genuinely different, persistent
		// image than this frame's K, not an alias (ResolveId deliberately never follows
		// historyTarget). Ping-ponged: two real physical resources, K resolving to one and
		// History<K> to the other, swapping which is which every frame. Bypasses
		// ProvisionTexture/ProvisionBuffer's alias pool unconditionally, regardless of
		// enableAliasing -- pool memory is reassignable across frames (see the alias-pool lifetime
		// caveat this same header's Provision loop does not protect against), which would destroy
		// exactly the contents History exists to preserve.
		//
		// Shared by ProvisionTexture's own early-return and ProvisionTemporalPairs below -- the same
		// seven fields matter in both places (ResourceState.hpp's Derive*State derives every barrier
		// decision from usageMask, so a stale mask must never silently survive a desc-mismatch
		// check), and a single definition means the two can't drift apart from each other.
		static bool ImageDescMatches(const ResourceDesc& a, const ResourceDesc& b) {
			return a.width == b.width && a.height == b.height && a.depth == b.depth && a.formatCode == b.formatCode &&
				a.usageMask == b.usageMask && a.mips == b.mips && a.layers == b.layers;
		}

		// Every key reaching here is a real CatalogKey (SetupBuilder::Record<K>'s requires-clause,
		// S2b) -- its own Desc() is the only source now, unconditionally, the same reasoning
		// Provision()'s own descsToProvision loop applies. No realization parameter needed
		// anymore: there is nothing left to fall back to.
		[[nodiscard]] ResourceDesc EffectiveDesc(ResourceId resolvedKey, const FrameContext& ctx) const {
			if (auto catalogDesc = m_catalog.DescFor(resolvedKey, ctx)) {
				return *catalogDesc;
			}
			// Unreachable: Provision() runs every realization's ensureCatalog (ResourceCatalog.hpp)
			// before this check ever sees a key, so DescFor() always succeeds for anything with a
			// realization this frame.
			throw std::runtime_error(
				"PhysicalResourceRegistry::EffectiveDesc: resource '" + std::string(resolvedKey->name) +
				"' has no catalog entry"
			);
		}

		// Diagnostic-only name lookup -- nodes is empty for a caller that built its own
		// Schedule/Recipe pair with no NodeHandle to offer (see Provision()'s comment), so this
		// falls back to a numeric label rather than requiring every caller to carry names.
		static std::string NodeNameOrIndex(std::span<const NodeHandle> nodes, std::size_t index) {
			if (index < nodes.size()) {
				return std::string(nodes[index].Descriptor().name);
			}
			return "node#" + std::to_string(index);
		}

		// Runs once per Provision() call, before the ordinary collection/provisioning loops below:
		// by the time those loops see K or History<K>, m_textures/m_buffers already holds this
		// frame's correctly-assigned slot for each, and ProvisionTexture/ProvisionBuffer's own
		// desc-match early return (see below) leaves it untouched rather than reprovisioning it.
		void
		ProvisionTemporalPairs(std::span<const Recipe> recipes, std::uint64_t frameIndex, const FrameContext& ctx) {
			std::unordered_map<ResourceId, ResourceId>   historyIdForBase;
			std::unordered_map<ResourceId, ResourceDesc> descForBase;
			for (const auto& recipe : recipes) {
				for (const auto& r : recipe.realizations) {
					if (!r.key->isHistory) {
						continue;
					}
					const ResourceId base = r.key->historyTarget;
					historyIdForBase[base] = r.key;
					// The base type's own Desc() (ResourceCatalog) is the only source now --
					// ReadPrevious<K>() requires K to be a CatalogKey (SetupBuilder.hpp's
					// Record<K>), same as every other access, so this always succeeds; it no
					// longer depends on the reader having pushed a correct realization at all
					// (the original lesson #9 workaround, now obsolete).
					const auto catalogDesc = m_catalog.DescFor(base, ctx);
					if (!catalogDesc) {
						throw std::runtime_error(
							"PhysicalResourceRegistry::ProvisionTemporalPairs: resource '" +
							std::string(base->name) + "' has no catalog entry"
						);
					}
					descForBase[base] = *catalogDesc;
				}
			}

			const std::size_t parity = static_cast<std::size_t>(frameIndex % 2);
			for (const auto& [base, historyId] : historyIdForBase) {
				const ResourceDesc& desc = descForBase.at(base);
				if (desc.kind == ResourceDesc::Kind::Buffer) {
					auto& pair = m_temporalBufferPairs[base];
					if (!pair[0]) {
						pair[0] =
							std::make_shared<PhysicalBuffer>(m_device, m_allocator, desc, 1, 16, m_concurrentFamilies);
						pair[1] =
							std::make_shared<PhysicalBuffer>(m_device, m_allocator, desc, 1, 16, m_concurrentFamilies);
					}
					m_buffers[base] = pair[parity];
					m_buffers[historyId] = pair[1 - parity];
				} else {
					auto& pair = m_temporalTexturePairs[base];
					// Bypasses ProvisionTexture entirely (this pair's own check below is its
					// equivalent of ProvisionTexture's desc-match early return), so a genuine
					// mismatch (most commonly a window resize) must be handled here too, not just
					// on first creation -- otherwise this pair never notices the resize at all and
					// keeps handing out its original-size textures forever, while the *separate*
					// per-key provisioning loop below (acting on each node's own plain Create/Read
					// realization of the same two ids) correctly notices the mismatch every single
					// frame and replaces them -- a real, confirmed, every-frame vkDestroyImage-
					// while-still-in-use crash, each side fighting the other's fix one frame later.
					if (!pair[0] || !ImageDescMatches(pair[0]->GetDesc(), desc)) {
						if (pair[0]) {
							RetireBindlessIndices(*pair[0], frameIndex);
							RetireBindlessIndices(*pair[1], frameIndex);
						}
						pair[0] = std::make_shared<PhysicalTexture>(m_device, m_allocator, desc, m_concurrentFamilies);
						pair[1] = std::make_shared<PhysicalTexture>(m_device, m_allocator, desc, m_concurrentFamilies);
						// Must assign bindless indices itself -- otherwise a History<K> pair would
						// silently never get one at all.
						AssignAndWriteBindlessIndices(*pair[0]);
						AssignAndWriteBindlessIndices(*pair[1]);
					}
					m_textures[base] = pair[parity];
					m_textures[historyId] = pair[1 - parity];
					// pair[parity] (this frame's *base*/write-target key) is about to be fully
					// overwritten by whatever node declared this Modify<K>/History<K> pair -- unlike
					// pair[1-parity] (this frame's *history* key), which genuinely has no writer yet
					// on a freshly-created pair's first frame and needs ZeroInitializeUndefinedReads'
					// real clear. Without this, pair[parity]->HasDefinedContents() stays false (only
					// the zero-init path ever sets it true) even after the owning node's own real
					// imageStore writes fill it -- so next frame, when parity flips and this same
					// physical texture becomes the *history* key, ZeroInitializeUndefinedReads sees
					// "undefined" and clears it, silently destroying one frame's worth of real
					// accumulated history with zeros. Only matters on this pair's very first
					// creation (frameIndex here, whatever it is) -- every pair member gets flagged
					// true by one path or the other after that, by induction.
					pair[parity]->SetHasDefinedContents(true);
				}
			}
		}

		void ProvisionTexture(
			ResourceId          id,
			const ResourceDesc& desc,
			TemporalLifetime    lifetime,
			bool                enableAliasing,
			std::uint64_t       frameIndex
		) {
			auto existingIt = m_textures.find(id);
			if (existingIt != m_textures.end() && !existingIt->second->IsImported()) {
				const auto& existingDesc = existingIt->second->GetDesc();
				// usageMask/mips/layers matter here, not just extent+format: a usage change
				// (e.g. a resource gaining eStorage) with the same size would otherwise silently
				// keep the stale texture, and every barrier decision downstream derives from
				// GetDesc().usageMask (ResourceState.hpp's Derive*State), so a stale mask would
				// then quietly mis-barrier every future access to this key.
				if (ImageDescMatches(existingDesc, desc)) {
					return; // already provisioned with a matching description
				}
				// About to replace this texture (e.g. a resize) -- its bindless slots, if any,
				// become reusable once ProcessRetirements confirms it's safe, not immediately.
				RetireBindlessIndices(*existingIt->second, frameIndex);
				// The VkImage itself must survive the same way: a command buffer recorded before
				// this replacement (this frame's own, or an earlier frame's not yet retired by the
				// GPU) may still reference it. Dropping the shared_ptr here instead -- which this
				// used to do, via a bare `m_textures[id] = std::move(tex)` below with no retire --
				// ran its destructor (vkDestroyImage) synchronously with no wait, exactly lesson
				// #7's hazard. RetireTexture below (mirrors RetireBuffer) keeps it alive until
				// ProcessTextureRetirements confirms FRAME_OVERLAP frames have passed.
				RetireTexture(std::move(existingIt->second), frameIndex);
			}

			// A persistent resource never goes through the alias pool -- see ResourceDesc::persistent's
			// comment (Execution.hpp) for why a pool block can't track this resource's real lifetime
			// once it starts hitting the desc-match early return above. Lifetime::Persistent/
			// External is checked too (design plan's S2 lifetime-unification in progress, both
			// mechanisms checked for now) -- id is the resolved key, so this is free.
			const bool isPersistentLifetime =
				id->lifetime == Lifetime::Persistent || id->lifetime == Lifetime::External;
			std::shared_ptr<PhysicalTexture> tex = (enableAliasing && !desc.persistent && !isPersistentLifetime)
				? m_imagePool.Acquire(desc, lifetime.firstPass, lifetime.lastPass, m_concurrentFamilies)
				: std::make_shared<PhysicalTexture>(
					  m_device,
					  m_allocator,
					  desc,
					  m_concurrentFamilies
				  ); // This should handle mips?

			AssignAndWriteBindlessIndices(*tex);

			m_textures[id] = std::move(tex);
		}

		// Same shape, same reason, as RetireBuffer/ProcessBufferRetirements below -- held by
		// shared_ptr, not destroyed, until enough frames have passed that nothing still in
		// flight can reference it.
		void RetireTexture(std::shared_ptr<PhysicalTexture> texture, std::uint64_t frameIndex) {
			m_retiringTextures.emplace_back(frameIndex + brassica::FRAME_OVERLAP, std::move(texture));
		}

		void ProcessTextureRetirements(std::uint64_t frameIndex) {
			std::erase_if(m_retiringTextures, [&](const auto& entry) { return entry.first <= frameIndex; });
		}

		void ProvisionBuffer(
			ResourceId          id,
			const ResourceDesc& desc,
			TemporalLifetime    lifetime,
			bool                enableAliasing,
			std::uint64_t       frameIndex
		) {
			auto existingIt = m_buffers.find(id);
			if (existingIt != m_buffers.end() && !existingIt->second->IsImported()) {
				auto&       existing = *existingIt->second;
				const auto& existingDesc = existing.GetDesc();

				// usageMask/hostAccess matter here too, not just byteSize -- same reason as
				// ProvisionTexture's identical check above: a change to either with the same size
				// would otherwise silently keep the stale buffer, and DeriveBufferState derives its
				// barrier decisions from GetDesc().usageMask.
				if (existingDesc.usageMask == desc.usageMask && existingDesc.hostAccess == desc.hostAccess) {
					if (desc.hostAccess == HostAccess::None) {
						if (existingDesc.byteSize == desc.byteSize) {
							return; // already provisioned with a matching description
						}
					} else if (desc.byteSize <= existing.SliceStride()) {
						// Grow-only: a request that still fits the existing per-slot capacity just
						// adjusts the logical size in place -- no reallocation, no retirement, same
						// handle any bound descriptor already references.
						existing.SetLogicalSize(desc.byteSize);
						return;
					}
				}
			}

			const bool          hostWrite = desc.hostAccess != HostAccess::None;
			const std::uint32_t ringSlots = desc.hostAccess == HostAccess::Mapped ? brassica::FRAME_OVERLAP : 1;

			// A host-write buffer (Staged or Mapped) bypasses the alias pool unconditionally, for
			// two independent reasons: (1) BufferAliasPool blocks allocate device-local-only
			// (requiredFlags = eDeviceLocal) with no host-access flags, so Mapped specifically
			// would silently get non-mappable memory; (2) aliasing assumes a resource's lifetime
			// is scoped to this frame's stage range (BufferAliasPool/ImageAliasPool's whole reason
			// to exist), but a host-write resource is explicitly meant to persist *across* frames
			// -- aliasing it would let some unrelated same-frame resource's next-frame write
			// silently stomp it.
			// Same persistent-bypass reasoning as ProvisionTexture above, including the
			// Lifetime::Persistent/External widening.
			const bool isPersistentLifetime =
				id->lifetime == Lifetime::Persistent || id->lifetime == Lifetime::External;
			std::shared_ptr<PhysicalBuffer> newBuffer;
			if (enableAliasing && !hostWrite && !desc.persistent && !isPersistentLifetime) {
				newBuffer = m_bufferPool.Acquire(desc, lifetime.firstPass, lifetime.lastPass, m_concurrentFamilies);
			} else if (hostWrite) {
				newBuffer =
					std::make_shared<PhysicalBuffer>(m_device, m_allocator, desc, ringSlots, 16, m_concurrentFamilies);
			} else {
				newBuffer = std::make_shared<PhysicalBuffer>(m_device, m_allocator, desc, 1, 16, m_concurrentFamilies);
			}

			if (existingIt != m_buffers.end() && !existingIt->second->IsImported()) {
				// The buffer being replaced (a grow past capacity, or a usage/hostAccess change)
				// might still be referenced by a command buffer recorded before this replacement
				// and not yet retired by the GPU -- same reason, same shape, as
				// RetireBindlessIndices below.
				if (existingIt->second->GetBindlessIndex() != 0) {
					m_bufferArena.Retire(existingIt->second->GetBindlessIndex(), frameIndex);
				}
				RetireBuffer(existingIt->second, frameIndex);
			}

			AssignAndWriteBindlessBufferIndex(*newBuffer);
			m_buffers[id] = std::move(newBuffer);
		}

		// Same shape, same reason, as BindlessArena::Retire: held by shared_ptr, not destroyed,
		// until enough frames have passed that nothing still in flight can reference it.
		void RetireBuffer(std::shared_ptr<PhysicalBuffer> buffer, std::uint64_t frameIndex) {
			m_retiringBuffers.emplace_back(frameIndex + brassica::FRAME_OVERLAP, std::move(buffer));
		}

		void ProcessBufferRetirements(std::uint64_t frameIndex) {
			std::erase_if(m_retiringBuffers, [&](const auto& entry) { return entry.first <= frameIndex; });
		}

		vk::Device                 m_device{};
		VmaAllocator               m_allocator = nullptr;
		vk::Queue                  m_queue{};
		std::vector<std::uint32_t> m_concurrentFamilies;
		ImageAliasPool             m_imagePool;
		BufferAliasPool            m_bufferPool;
		ResourceCatalog            m_catalog;

		std::unordered_map<ResourceId, std::shared_ptr<PhysicalTexture>>               m_textures;
		std::unordered_map<ResourceId, std::shared_ptr<PhysicalBuffer>>                m_buffers;
		std::unordered_map<ResourceId, std::shared_ptr<PhysicalAccelerationStructure>> m_accelStructs;

		// See RetireBuffer/ProcessBufferRetirements -- a host-write buffer ProvisionBuffer just
		// replaced (grow-past-capacity, or a usage/hostAccess change), held until it's safe to
		// actually drop the last shared_ptr to it.
		std::vector<std::pair<std::uint64_t, std::shared_ptr<PhysicalBuffer>>> m_retiringBuffers;

		// See RetireTexture/ProcessTextureRetirements -- a texture ProvisionTexture just
		// replaced (a resize, most likely), held until it's safe to actually drop the last
		// shared_ptr to it.
		std::vector<std::pair<std::uint64_t, std::shared_ptr<PhysicalTexture>>> m_retiringTextures;

		// Keyed by the History target's base id (never by the History<K> id itself). Both slots
		// are Owning and allocated once, lazily, on the first frame that declares a History<K>
		// realization for this base -- see ProvisionTemporalPairs.
		std::unordered_map<ResourceId, std::array<std::shared_ptr<PhysicalTexture>, 2>> m_temporalTexturePairs;
		std::unordered_map<ResourceId, std::array<std::shared_ptr<PhysicalBuffer>, 2>>  m_temporalBufferPairs;

		BindlessBindings m_bindless{};
		BindlessArena    m_sampledArena;      // sampledImage2DBinding
		BindlessArena    m_sampledArrayArena; // sampledImage2DArrayBinding -- see AssignAndWriteBindlessIndices
		BindlessArena    m_sampled3DArena;    // sampledImage3DBinding -- see AssignAndWriteBindlessIndices
		BindlessArena    m_sampledStencilArena; // stencilImage2DBinding -- see AssignAndWriteBindlessIndices
		BindlessArena    m_storageArena;
		BindlessArena    m_bufferArena; // storageBufferBinding -- see AssignAndWriteBindlessBufferIndex
		BindlessArena    m_accelStructArena;
		std::shared_ptr<PhysicalTexture> m_fallbackTexture;
		bool                             m_aliasingEnabled{true};
	};

} // namespace brassica::graph

#include "graph/Util.hpp"
