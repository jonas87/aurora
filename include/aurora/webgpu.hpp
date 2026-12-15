#pragma once

#include <webgpu/webgpu_cpp.h>
#include <aurora/aurora.h>

#include <array>
#include <cstdint>

struct SDL_Window;

namespace aurora::webgpu {

/// Creates an unconfigured WebGPU surface for an SDL window.
/// The SDL window must remain alive until the surface is released.
wgpu::Surface create_window_surface(const wgpu::Instance& instance, SDL_Window* window, const char* label = nullptr);

/// COCOA_VIEW attaches its Metal layer synchronously on the calling UI thread.
wgpu::Surface create_surface(const wgpu::Instance& instance, const AuroraSurfaceDesc& desc,
                             const char* label = nullptr);

/// Selects a presentation mode from the surface's capabilities matching the current vsync mode.
wgpu::PresentMode select_present_mode(const wgpu::SurfaceCapabilities& capabilities) noexcept;

/// Returns the application's current vsync mode.
bool vsync_enabled() noexcept;

/// The device Aurora renders with and its queue; null before aurora_initialize and after aurora_shutdown. A program
/// may record and submit its own work on them, as the frame output callback does.
wgpu::Device device() noexcept;
wgpu::Queue queue() noexcept;

/// The most views a frame is drawn in (AURORA_MAX_VIEWS).
inline constexpr uint32_t MaxViews = 2;

/// A frame's output: the texture its primary present shows (the external frame buffer as the window gets it), with
/// its size and format. A frame begun with views (AuroraSetViews) also gives the frame as each view sees it, at the
/// external frame buffer's size and in its format, and the views' tag; a frame drawn flat only gives none. A frame
/// drawn in its views alone presents its first view's picture.
struct FrameOutput {
  wgpu::Texture texture;
  wgpu::Extent3D size;
  wgpu::TextureFormat format;
  uint32_t viewCount = 0;
  std::array<wgpu::Texture, MaxViews> viewTextures;
  wgpu::Extent3D viewSize;
  wgpu::TextureFormat viewFormat = wgpu::TextureFormat::Undefined;
  uint64_t viewTag = 0;
  /// A frame without views that draws the program's ImGui windows: the window's picture of it, at the window's size,
  /// with the windows over it, which texture lacks. Null for any other frame.
  wgpu::Texture composed;
  wgpu::Extent3D composedSize;
};

using FrameOutputCallback = void (*)(const FrameOutput& output, void* user);

/// Calls callback on the render worker for each frame that presents, once the frame's work is submitted to the queue
/// and before the present, so that the program can copy the frame elsewhere (an OpenXR swapchain). The textures stay
/// unchanged until the callback returns; work the program submits to the queue in it reads them as they are. Null
/// removes the callback.
void set_frame_output_callback(FrameOutputCallback callback, void* user) noexcept;

} // namespace aurora::webgpu
