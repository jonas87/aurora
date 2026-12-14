#ifndef AURORA_AURORA_H
#define AURORA_AURORA_H

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>

extern "C" {
#else
#include "stdbool.h"
#include "stddef.h"
#include "stdint.h"
#endif

typedef enum {
  SAMPLER_BILINEAR,
  SAMPLER_AREA,
  SAMPLER_NEAREST,
  SAMPLER_SHARP_BILINEAR,
  SAMPLER_BICUBIC,
} AuroraSampler;

typedef enum {
  BACKEND_AUTO,
  BACKEND_D3D11,
  BACKEND_D3D12,
  BACKEND_METAL,
  BACKEND_VULKAN,
  BACKEND_OPENGL,
  BACKEND_OPENGLES,
  BACKEND_WEBGPU,
  BACKEND_NULL,
} AuroraBackend;

typedef enum {
  LOG_DEBUG,
  LOG_INFO,
  LOG_WARNING,
  LOG_ERROR,
  LOG_FATAL,
} AuroraLogLevel;

typedef enum {
  /* Process GX commands asynchronously on a worker thread */
  GX_PROCESSING_THREAD,
  /* Process GX commands synchronously on the calling thread after each draw (useful for debugging) */
  GX_PROCESSING_INLINE,
  /* Process GX commands synchronously only when the FIFO is drained */
  GX_PROCESSING_DRAIN,
} AuroraGxProcessingMode;

typedef struct {
  int32_t x;
  int32_t y;
} AuroraWindowPos;

typedef struct {
  uint32_t width;
  uint32_t height;

  /**
   * Width of the main GX framebuffer.
   */
  uint32_t fb_width;

  /**
   * Height of the main GX framebuffer.
   */
  uint32_t fb_height;

  /**
   * The size of the framebuffer used to present to the operating system.
   * May differ from fb_width if Aurora is instructed to force an aspect ratio or resolution configuration.
   */
  uint32_t native_fb_width;

  /**
   * The size of the framebuffer used to present to the operating system.
   * May differ from fb_height if Aurora is instructed to force an aspect ratio or resolution configuration.
   */
  uint32_t native_fb_height;
  float scale;
} AuroraWindowSize;

typedef struct SDL_Window SDL_Window;
typedef struct AuroraEvent AuroraEvent;

typedef enum {
  /// Default: Aurora creates and manages an internal SDL_Window.
  AURORA_SURFACE_SDL_MANAGED = 0,
  /// HWND + optional HINSTANCE (Windows)
  AURORA_SURFACE_WIN32,
  /// CAMetalLayer* (macOS or iOS)
  AURORA_SURFACE_METAL_LAYER,
  /// NSView* (macOS)
  AURORA_SURFACE_COCOA_VIEW,
  /// Wayland wl_display* + wl_surface* (Linux)
  AURORA_SURFACE_WAYLAND,
  /// X11 Display* + Window XID (Linux)
  AURORA_SURFACE_X11,
  /// ANativeWindow* (Android)
  AURORA_SURFACE_ANDROID,
  /// No window or surface; EFB renders offscreen
  AURORA_SURFACE_HEADLESS,
} AuroraSurfaceType;

typedef struct {
  AuroraSurfaceType type;
  uint32_t width;  // Zero defaults to VIConfigure fbWidth
  uint32_t height; // Zero defaults to VIConfigure efbHeight
  float scale;     // Zero defaults to 1
  union {
    struct {
      void* hinstance; // HINSTANCE
      void* hwnd;      // HWND
    } win32;
    struct {
      void* layer; // CAMetalLayer*
    } metal;
    struct {
      void* nsView; // NSView*
    } cocoa;
    struct {
      void* display; // wl_display*
      void* surface; // wl_surface*
    } wayland;
    struct {
      void* display;   // Display*
      uint64_t window; // Window
    } x11;
    struct {
      void* window; // ANativeWindow*
    } android;
  };
} AuroraSurfaceDesc;

/*
 * The sizes in bytes of the buffers a frame's draws are written to: vertices, indices, uniform blocks, storage (vertex
 * arrays and other per-draw data) and texture uploads. A size left at 0 takes its default. A frame that outgrows one
 * of them aborts; each is held once on the GPU and once in each of the frames being written ahead.
 * arrayCache sizes a part of the storage buffer, on the GPU only, that keeps the vertex arrays draws read from frame
 * to frame by their contents, so that an unchanged array is not sent again each frame; 0, the default, keeps none.
 */
typedef struct {
  uint32_t vertex;
  uint32_t index;
  uint32_t uniform;
  uint32_t storage;
  uint32_t textureUpload;
  uint32_t arrayCache;
} AuroraBufferSizes;

typedef void (*AuroraLogCallback)(AuroraLogLevel level, const char* module, const char* message, unsigned int len);
typedef void (*AuroraImGuiInitCallback)(const AuroraWindowSize* size);

#define MEM1_DEFAULT_SIZE (24 * 1024 * 1024)
#define ARAM_DEFAULT_SIZE (16 * 1024 * 1024)

typedef struct {
  const char* appName;
  const char* userPath;
  const char* cachePath;
  const char* resourcesPath;
  AuroraBackend desiredBackend;
  uint32_t msaa;
  uint16_t maxTextureAnisotropy;
  bool vsync;
  /*
   * Without vertical sync: present each frame as it comes, tearing allowed (Immediate), where available. Otherwise a
   * tear-free mode (Mailbox) is preferred, which on D3D12 in full screen queues the frames for the display's vblanks:
   * at a frame rate above the display's the queue fills and adds its frames to the latency.
   */
  bool allowTearing;
  bool startFullscreen;
  bool allowJoystickBackgroundEvents;
  bool pauseOnFocusLost;
  bool allowTextureDumps;
  bool allowCpuAdapter;
  /*
   * The adapter to render with on the D3D11 and D3D12 backends, by its LUID (as DXGI gives it); 0 takes the one the
   * backend picks. A program that shares the device with another API (an OpenXR runtime's D3D binding) names the
   * adapter that API requires.
   */
  uint64_t adapterLuid;
  /*
   * WebGPU features (WGPUFeatureName values) the device enables where the adapter supports them, beside those Aurora
   * enables itself; the program asks the device which it got (wgpu::Device::HasFeature).
   */
  const uint32_t* optionalFeatures;
  uint32_t optionalFeatureCount;
  /*
   * Emulate GXCopyDisp with a persistent XFB texture.
   * If false, the EFB contents at aurora_end_frame are presented.
   */
  bool emulateXfb;
  int32_t windowPosX;
  int32_t windowPosY;
  uint32_t windowWidth;
  uint32_t windowHeight;
  void* iconRGBA8;
  uint32_t iconWidth;
  uint32_t iconHeight;
  AuroraLogCallback logCallback;
  AuroraLogLevel logLevel;
  AuroraImGuiInitCallback imGuiInitCallback;
  AuroraGxProcessingMode gxProcessingMode;
  /*
   * The threads that compile pipelines; 0 takes one. More compile a large cache (a game's prepared pipelines before
   * play) in a fraction of the time, but compete with the game's own threads when pipelines compile during play.
   */
  uint32_t pipelineThreads;

  /*
   * The size of the GameCube's main memory, or MEM1 on the Wii.
   * Note that it will not be allocated at the exact 0x80000000 address, as that cannot be guaranteed.
   * This can be set to 0 to disable allocating this region.
   */
  uint32_t mem1Size;

  /*
   * The size of the GameCube's ARAM, or MEM2 on the Wii.
   * This can be set to 0 to disable allocating this region.
   */
  uint32_t mem2Size;

  AuroraSurfaceDesc surface;

  /*
   * The sizes in bytes of the buffers a frame's draws are written to (see AuroraBufferSizes).
   */
  AuroraBufferSizes bufferSizes;
} AuroraConfig;

typedef struct {
  AuroraBackend backend;
  const char* userPath;
  const char* cachePath;
  SDL_Window* window;
  AuroraWindowSize windowSize;
} AuroraInfo;

AuroraInfo aurora_initialize(int argc, char* argv[], const AuroraConfig* config);
void aurora_shutdown();
const AuroraEvent* aurora_update();
bool aurora_begin_frame();
void aurora_end_frame();
/**
 * Present pacing: the frame the next aurora_end_frame ends is presented no earlier than steadyNs, a time of the
 * steady clock (std::chrono::steady_clock) in nanoseconds; 0 presents it as soon as it is ready. The render worker
 * waits for it after submitting the frame's work, just before the present.
 */
void aurora_set_present_time(int64_t steadyNs);

typedef struct {
  int64_t target;    // The requested present time (0: as soon as ready), in steady-clock nanoseconds.
  int64_t ready;     // When the frame was ready to present.
  int64_t presented; // When its present returned.
} AuroraPresentTime;

/** Copies the primary target's present times since the last call, oldest first, at most capacity; returns how
 * many. */
size_t aurora_take_present_times(AuroraPresentTime* times, size_t capacity);

void aurora_set_log_level(AuroraLogLevel level);
void aurora_set_pause_on_focus_lost(bool value);
void aurora_set_background_input(bool value);
void aurora_set_resampler(AuroraSampler sampler);
/** Sets the clock timescale. Default 1.0f. 0.0f is paused. Range 0.0f-16.0f. */
void aurora_set_timescale(float scale);

SDL_Window* aurora_get_window();
AuroraWindowSize aurora_get_window_size();

/** Replaces the primary surface. NULL detaches to headless. */
bool aurora_set_surface(const AuroraSurfaceDesc* desc);
void aurora_set_surface_size(uint32_t width, uint32_t height, float scale);

AuroraBackend aurora_get_backend();
const AuroraBackend* aurora_get_available_backends(size_t* count);
float aurora_get_timescale();

#ifdef __cplusplus
}
#endif

#endif
