#pragma once

#include "gx.hpp"

#include <cstddef>
#include <cstdint>

namespace aurora::gx {
struct TextureStats {
  uint64_t uploadBytes = 0;
  uint64_t hashedBytes = 0;
  uint64_t objectHits = 0;
  uint64_t contentHits = 0;
  uint64_t replacementHits = 0;
  uint64_t misses = 0;
  uint64_t evictions = 0;
  uint64_t contentCacheBytes = 0;
  uint64_t contentCacheEntries = 0;
  uint64_t copyCacheBytes = 0;
  uint64_t copyCacheEntries = 0;
  uint64_t copyCacheHits = 0;
  uint64_t copyCacheMisses = 0;
  uint64_t copyCacheEvictions = 0;
  uint64_t currentCopyBytes = 0;
  uint64_t pendingLoads = 0;
  uint64_t publishes = 0;
  uint64_t publishBytes = 0;
};

const TextureStats& texture_stats() noexcept;

namespace texture {
constexpr uint64_t ContentCacheBudgetBytes = 128ull * 1024ull * 1024ull;
constexpr uint64_t ObjectCacheIdleFrames = 600;
constexpr bool AsyncTextureReplacements = true;
constexpr uint32_t ReplacementThumbnailDim = 64;
constexpr uint64_t ReplacementPublishBudgetBytes = 12ull * 1024ull * 1024ull;

size_t texture_source_size(u32 format, u32 width, u32 height, u32 mipCount) noexcept;
size_t tlut_source_size(u16 numEntries) noexcept;

void invalidate_bindings() noexcept;
uint64_t current_bind_generation() noexcept;
void invalidate_replacement(uint64_t replacementId) noexcept;
void end_frame() noexcept;
void shutdown() noexcept;

GXState::CopyTextureRef resolve_copy_texture(const GXState::CopyTextureKey& key) noexcept;
uint64_t current_frame() noexcept;
// The copy made to address dest got new contents in part.
void touch_copy_texture(const void* dest) noexcept;

// Keeps count textures ready for texture copies in format whose destination size is the logical frame buffer's divided
// by divisor and, with paletteResults, as many for reading such copies through a palette, for copies at the render
// scale or, with logical, at their logical size (AuroraReserveCopyTextures).
void reserve_copy_textures(GXTexFmt format, u32 divisor, u32 count, bool paletteResults, bool logical) noexcept;
// Creates the reserved textures for their current size when it changed. Called at the frame's start, after the render
// size is applied and before the frame's commands.
void refill_reserved_copy_textures() noexcept;

// Prepares the static texture's image ahead of its first use on background threads, from a copy of its data taken
// now: they convert it and create its texture, so that its first use only uploads it (GXPrepareTexObj). For an image
// that does not change afterwards; palette formats are left to their first use.
void prepare_static_texture(const GXTexObj_& obj) noexcept;

// Internal resolvers exposed for cache tests.
gfx::TextureHandle resolve_static_texture(const GXTexObj_& obj);
gfx::TextureHandle resolve_static_palette_texture(const GXTexObj_& obj, const GXTlutObj_& tlut);
void set_content_cache_budget_for_testing(uint64_t bytes) noexcept;
void set_copy_cache_budget_for_testing(uint64_t bytes) noexcept;
} // namespace texture
} // namespace aurora::gx
