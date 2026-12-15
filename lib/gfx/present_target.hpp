#pragma once

#include <aurora/aurora.h>
#include <aurora/gfx.hpp>
#include "../webgpu/gpu.hpp"
#include "../imgui.hpp"

#include <memory>

namespace aurora::gfx::present {

struct TargetState;

struct TargetSnapshot {
  std::shared_ptr<TargetState> state;
  PresentTargetId id = InvalidPresentTarget;
  uint64_t generation = 0;
  uint64_t revision = 0;
  AuroraWindowSize size{};
  wgpu::TextureFormat format = wgpu::TextureFormat::Undefined;
  wgpu::PresentMode presentMode = wgpu::PresentMode::Fifo;
  wgpu::CompositeAlphaMode alphaMode = wgpu::CompositeAlphaMode::Auto;
  wgpu::TextureUsage usage = wgpu::TextureUsage::RenderAttachment;
  bool sdlManaged = false;
};

struct Request {
  TargetSnapshot target;
  webgpu::TextureWithSampler source;
  webgpu::Viewport viewport{};
  wgpu::BindGroup rmlBindGroup;
  bool rmlOverlay = false;
  bool primary = false;
  imgui::DrawData imguiDrawData;
  // The steady-clock time in nanoseconds the present waits for (aurora_set_present_time); 0 presents at once.
  int64_t presentAt = 0;
};

TargetSnapshot snapshot(PresentTargetId id, bool primary = false);
// The picture the primary target shows for a request with the program's ImGui windows over it, drawn into a texture
// of the target's size and format and submitted (render worker): for a program that shows the window's picture
// elsewhere. Null where the request draws no ImGui windows. The texture is drawn anew at the next call.
wgpu::Texture compose(const Request& request);
void submit(const Request& request);
void shutdown();
void set_vsync(bool enabled) noexcept;
bool bind_xfb_surface(wgpu::Surface&& surface, const AuroraSurfaceDesc& desc);
bool replace_xfb_surface(const AuroraSurfaceDesc& desc);

bool is_sdl_xfb() noexcept;
// Rebinds the primary SDL target's surface after it was released or lost.
bool ensure_sdl_target();
// Releases SDL-managed surfaces once the render worker is done with them.
void release_sdl_surfaces(const char* reason);
void resize_sdl_target(PresentTargetId id, uint32_t width, uint32_t height, uint32_t nativeWidth,
                       uint32_t nativeHeight, float scale) noexcept;

} // namespace aurora::gfx::present
