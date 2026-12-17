#ifndef DOLPHIN_GXAURORA_H
#define DOLPHIN_GXAURORA_H

#include <dolphin/types.h>
#include <dolphin/gx/GXEnum.h>
#include <dolphin/gx/GXStruct.h>

#if __cplusplus
extern "C" {
#endif

//
// Subcommands for GX_AURORA.
//

/**
 * Sets the actual render viewport in native framebuffer coordinates.
 * Must be followed by six f32 values: left, top, width, height, nearz, farz.
 */
#define GX_AURORA_LOAD_VIEWPORT_RENDER 0x0001

/**
 * Sets the actual render scissor in native framebuffer coordinates.
 * Must be followed by four u32 values: left, top, width, height.
 */
#define GX_AURORA_LOAD_SCISSOR_RENDER 0x0002

/**
 * Loads a full 4x4 projection matrix, bypassing GXSetProjection's 6-parameter
 * hardware encoding. Must be followed by sixteen f32 values in row-major order.
 */
#define GX_AURORA_LOAD_PROJECTION_FULL 0x0003

/**
 * Aurora equivalent of CP_REG_ARRAYBASE_ID: sets the base address and size of a vertex array.
 * This command must be followed by a 64-bit memory address, 32-bit size, and 1-byte little-endian flag.
 * The index of the vertex array is given by the lowest 4 bits of the command ID,
 * e.g. writing GX_AURORA_LOAD_ARRAYBASE + 5 will set the vertex array for the sixth vertex attribute.
 * To set strides, use the normal CP_REG_ARRAYSTRIDE_ID register.
 */
#define GX_AURORA_LOAD_ARRAYBASE 0x0010

/**
 * Pushes a debug group to the backend graphics API. These may show in debugging tools such as RenderDoc.
 * Must be followed by a u16 string length and that many UTF-8 characters (no null terminator required).
 * It is considered an error to have unpopped debug groups at the end of the frame. They will be automatically cleared.
 */
#define GX_AURORA_DEBUG_GROUP_PUSH 0x0020

/**
 * Pops a previously pushed debug group.
 * Followed by nothing.
 */
#define GX_AURORA_DEBUG_GROUP_POP 0x0021

/**
 * Sends a debug marker to the backend graphics API.
 * Must be followed by a u16 string length and that many UTF-8 characters (no null terminator required).
 */
#define GX_AURORA_DEBUG_MARKER_INSERT 0x0022

#define GX_AURORA_LOAD_TEXOBJ 0x0030

#define GX_AURORA_LOAD_TLUT 0x0031

#define GX_AURORA_DESTROY_TEXOBJ 0x0032

#define GX_AURORA_DESTROY_TLUT 0x0033

#define GX_AURORA_DESTROY_COPY_TEX 0x0034

#define GX_AURORA_LOAD_COPY_SRC 0x0035

#define GX_AURORA_LOAD_COPY_DST 0x0036

#define GX_AURORA_LOAD_COPY_DEST 0x0037

/**
 * Sets the image data pointer of a texture map, replacing TX_SETIMAGE3 (used by GDSetTexImgPtr).
 * The texture's size, format and other settings are unchanged.
 *
 * Command format:
 *   u8  texture map ID
 *   u64 image data pointer
 */
#define GX_AURORA_SET_TEX_IMG_PTR 0x0038

#define GX_AURORA_BEGIN_OFFSCREEN 0x0039

#define GX_AURORA_END_OFFSCREEN 0x003A

#define GX_AURORA_LOAD_DISP_COPY_SRC 0x003B

/**
 * Begins an offscreen framebuffer at the EFB's render scale (GXCreateScaledFrameBuffer).
 *
 * Command format:
 *   u32 width in EFB coordinates
 *   u32 height in EFB coordinates
 */
#define GX_AURORA_BEGIN_SCALED_OFFSCREEN 0x003C

/**
 * Sets the image data pointer of a texture map from a texture object (GXSetTexImageObject): as
 * GX_AURORA_SET_TEX_IMG_PTR, with the object's identity, which the texture cache keys on when the object's size and
 * format are the map's, and whether it is streamed (GXInitTexObjStreaming). The map's no-cache mark, which an
 * object destroyed while loaded leaves, is cleared as a load clears it.
 *
 * Command format:
 *   u8  texture map ID
 *   u64 image data pointer
 *   u32 width
 *   u32 height
 *   u32 format
 *   u32 texture object ID
 *   u32 texture data version
 *   u8  flags (bit 0: streamed)
 */
#define GX_AURORA_SET_TEX_IMG_OBJ 0x003D

/**
 * Draw primitives with the vertex count derived from a byte length, as written by
 * GXBegin(prim, fmt, GX_AUTO). Must be followed by a u8 draw opcode (vtxfmt|prim),
 * a u32 vertex data byte length, then that many bytes of vertex data. The byte length
 * must be a whole multiple of the current vertex size or zero (no draw).
 */
#define GX_AURORA_DRAW_SIZED 0x0040

/**
 * Draw pre-merged triangles with a prebuilt index buffer, as written by the display
 * list optimizer (aurora::gx::dl::optimize). Must be followed by a u8 draw opcode
 * (vtxfmt | GX_TRIANGLES), a u16 vertex count, a u32 index count, that many u16
 * indices, then vertex count * vertex size bytes of packed vertex data. Index data
 * is always host-endian regardless of stream endianness.
 */
#define GX_AURORA_DRAW_INDEXED 0x0041

/** Sets whether subsequent draws wait for pipeline compilation. Followed by a u8 boolean. */
#define GX_AURORA_SET_DRAWS_BLOCKING 0x0042

/** Sets the view kind of the draws that follow (GXSetViewKind). Followed by a u8 GXAuroraViewKind. */
#define GX_AURORA_SET_VIEW_KIND 0x0043

/** Sets the depth of the draws that follow on a stereoscopic screen (GXSetViewDepth). Followed by two f32s. */
#define GX_AURORA_SET_VIEW_DEPTH 0x0044

/** Sets the plane of the plane draws that follow (GXSetViewPlane). Followed by four f32s. */
#define GX_AURORA_SET_VIEW_PLANE 0x0045

/**
 * Marks a post-transform texture matrix as a projection onto the frame's picture (GXSetTexMtxViewPicture). Followed by
 * a u8 matrix index (0 to 19) and four f32s.
 */
#define GX_AURORA_SET_VIEW_PICTURE 0x0046

/**
 * Sets whether the box filter's footprint in the texture copies that follow is round (GXSetTexCopyRoundBox). Followed
 * by a u8.
 */
#define GX_AURORA_SET_TEX_COPY_ROUND_BOX 0x0047

/**
 * Asynchronous readback of EFB points.
 *
 * Command format:
 *   u64 stream
 *   u64 sequence
 *   u32 count
 *   u8  alphaReadMode            GXAlphaReadMode
 *   count times:
 *     u64 key
 *     u8  kind                   AuroraReadbackPeekKind
 *     u16 x
 *     u16 y
 */
#define GX_AURORA_READBACK_CAPTURE_PEEKS 0x0050

/**
 * Asynchronous readback of texture copies.
 *
 * Command format:
 *   u64 stream
 *   u64 sequence
 *   u32 count
 *   count times:
 *     u64 key
 *     u64 src                    GXCopyTex dest address
 */
#define GX_AURORA_READBACK_CAPTURE_COPIES 0x0051

/**
 * Clears the current EFB, or a rectangle of it.
 *
 * Command format:
 *   u8  flags (0x01 = color, 0x02 = alpha, 0x04 = depth, 0x08 = whole target)
 *   u32 left, top, width, height (EFB coordinates; ignored for the whole target)
 *   u8  r, g, b, a
 *   u32 z (24-bit, as in GXSetCopyClear)
 */
#define GX_AURORA_CLEAR 0x0052

#define GX2_SET_POLYGON_OFFSET 0x1000

/*
 * Debug marker stuff
 */

/**
 * Pushes a debug group to the backend graphics API. These may show in debugging tools such as RenderDoc.
 * It is considered an error to have unpopped debug groups at the end of the frame. They will be automatically cleared.
 */
void GXPushDebugGroup(const char* label);

/**
 * Pop a debug group previously pushed via GXPushDebugGroup().
 */
void GXPopDebugGroup();

/**
 * Sends a debug marker to the backend graphics API. These may show in debugging tools such as RenderDoc.
 */
void GXInsertDebugMarker(const char* label);

typedef enum _AuroraViewportPolicy {
  AURORA_VIEWPORT_FIT = 0,     // Preserve logical aspect in the content framebuffer
  AURORA_VIEWPORT_STRETCH = 1, // Match content framebuffer aspect to the native surface
  AURORA_VIEWPORT_NATIVE = 2,  // Use active framebuffer pixels directly
} AuroraViewportPolicy;

/**
 * Configures content framebuffer sizing and how GXSetViewport/GXSetScissor parameters are applied to rendering.
 * When AURORA_VIEWPORT_NATIVE is used, GXSetTexCopySrc/GXSetTexCopyDst will use native framebuffer resolution.
 */
void AuroraSetViewportPolicy(AuroraViewportPolicy policy);

/**
 * Retrieves the current content framebuffer size.
 */
void AuroraGetRenderSize(u32* width, u32* height);

/**
 * Flush pending GX state and wait for FIFO processing without signaling a draw-done callback.
 */
void AuroraGXSync(void);

/**
 * When true, GX draws block and wait for their pipeline compilation to complete, if not already done.
 * When false, GX draws are skipped if their pipeline is not yet compiled.
 * Defaults to false ("async pipelines"). Applies to all future draws.
 */
void AuroraSetDrawsBlocking(bool blocking);

/**
 * Keeps count textures ready for texture copies (GXCopyTex) in format whose destination size (GXSetTexCopyDst) is the
 * frame buffer's divided by divisor (2 for a copy of the whole frame through the box filter) and, with paletteResults,
 * as many for reading such copies through a palette. They are created at a frame's start whenever their size changes,
 * so that the first such copy takes one instead of creating its texture in its frame.
 */
void AuroraReserveCopyTextures(GXTexFmt format, u32 divisor, u32 count, GXBool paletteResults);

/**
 * Sets whether the box filter of the texture copies that follow (GXCopyTex, GXSetTexCopyDst's mipmap flag) averages
 * the render target's pixels within the disc its footprint of 2x2 logical pixels holds, rather than the whole square.
 * At Aurora's render scale a footprint is many pixels across: a mask read through a palette, any pixel of its target
 * in a footprint taking the texel whole, grows each target pixel into a square that large, its edges hard squares where
 * the hardware's two-pixel texels were filtered into a soft outline. Through the disc it grows round, as that outline
 * is. At the hardware's resolution (2x2 pixels) the disc holds the whole square. FIFO state, off by default.
 */
void GXSetTexCopyRoundBox(GXBool round);

/**
 * Sets the actual render viewport in native framebuffer coordinates.
 * Overrides the automatically scaled values set by the logical GXSetViewport.
 */
void GXSetViewportRender(f32 left, f32 top, f32 wd, f32 ht, f32 nearz, f32 farz);

/**
 * Sets the actual render scissor in native framebuffer coordinates.
 * Overrides the automatically scaled values set by the logical GXSetScissor.
 */
void GXSetScissorRender(u32 left, u32 top, u32 wd, u32 ht);

void GX2SetPolygonOffset(f32 mFrontOffset, f32 mFrontScale, f32 mBackOffset, f32 mBackScale, f32 mClamp);

/**
 * Load an arbitrary 4x4 projection matrix, avoiding the 6-parameter hardware encoding.
 */
void GXSetProjectionFull(const void* mtx);

/*
 * Views (stereo rendering, as for a VR headset)
 *
 * A frame begun with views (AuroraSetViews) is drawn once in each view and then flat, as the game drew it; the flat
 * frame is presented, and each view's picture is handed to the frame output callback (aurora::webgpu). The game draws
 * the frame once, with its own camera: each draw is drawn in the views as its view kind says. Readbacks read the flat
 * frame; a program's encoder tasks (aurora/gfx.hpp) run once, in the first encoding. A frame drawn in its views alone
 * is not drawn flat: its first view is drawn last and takes the flat frame's place, presented and read back.
 */

#define AURORA_MAX_VIEWS 2

typedef enum _GXAuroraViewKind {
  /* As the draw's projection says: through the camera with a perspective projection, on the screen with an
     orthographic one. The default. */
  GX_AURORA_VIEW_BY_PROJECTION = 0,
  /* On the screen: the same in every view. */
  GX_AURORA_VIEW_SCREEN = 1,
  /* Through the camera: from each view's pose with its field of view; the projection's depth is kept. A draw with an
     orthographic projection is drawn on the screen. */
  GX_AURORA_VIEW_SCENE = 2,
  /* On a plane before the camera: the picture the draw makes on the screen, shown where the latest scene projection
     sees it on the views' plane (at their plane distance) or the draw's own (GXSetViewPlane), keeping its own depth.
     Drawn on the screen before any scene projection. */
  GX_AURORA_VIEW_PLANE = 3,
  /* Through the camera, infinitely far: as GX_AURORA_VIEW_SCENE, from each view's turn alone (its pose without its
     move), so that every view sees the draw where the camera, turned as the view is, sees it; a backdrop drawn around
     the camera, as a sky is, lies beyond everything. A stereoscopic screen's view sees it behind the screen, its picture
     only moved across. A draw with an orthographic projection is drawn on the screen. */
  GX_AURORA_VIEW_DISTANT = 4,
} GXAuroraViewKind;

/**
 * Sets how the draws that follow are drawn in a frame's views; the state is kept from frame to frame.
 */
void GXSetViewKind(GXAuroraViewKind kind);

/**
 * Sets the depth at which the draws that follow are seen in a stereoscopic screen's views (AuroraViews::screen) when
 * they lie on the screen (GX_AURORA_VIEW_SCREEN, and the orthographic draws by their projection): that of a point of
 * the scene a distance before the camera, in the camera's units, seen through a perspective projection drawn across
 * the frame whose x scale (its [0][0]) is given. Each view's picture of them moves across the frame as the point's
 * does, whatever the draw's viewport. A distance of 0, the default, keeps them on the screen. Other views and other
 * draws are unchanged. The state is kept from frame to frame.
 */
void GXSetViewDepth(f32 distance, f32 scale);

/**
 * Sets the plane on which the draws that follow lie in views around the camera (GX_AURORA_VIEW_PLANE): the points p of
 * the camera's view space where dot(normal, p) = distance, the normal (normalX, normalY, normalZ) a unit vector away
 * from the camera and the distance in the camera's units. Each point of a draw's picture lies where the camera's ray
 * through it meets the plane, so that the camera sees the picture unchanged. A distance of 0, the default, takes the
 * views' plane, facing the camera at their plane distance (AuroraViews::planeDistance). The state is kept from frame to
 * frame.
 */
void GXSetViewPlane(f32 normalX, f32 normalY, f32 normalZ, f32 distance);

/**
 * Marks the post-transform texture matrix at id (GX_PTTEXMTX0 to GX_PTTEXMTX19) as a projection of the camera's view
 * space onto the frame's picture, as a copy of the whole frame holds it: its s and t are the x and y of the camera's
 * projection in normalised device coordinates, scaled and offset (s = scaleS * x + offsetS, t = scaleT * y + offsetT),
 * and its q is that projection's w. In a frame's views, a draw through the camera or on the plane that samples through
 * it takes the projection onto the view's own picture instead: the one the draws through the camera take there (that
 * of the latest such draw), scaled and offset alike. Each view's copy of the frame holds its own picture. A scale of 0
 * unmarks it; the mark is kept from frame to frame.
 */
void GXSetTexMtxViewPicture(u32 id, f32 scaleS, f32 scaleT, f32 offsetS, f32 offsetT);

typedef struct {
  /* The view's field of view: the tangents of its half-angles, left and down negative. */
  f32 tangentLeft;
  f32 tangentRight;
  f32 tangentDown;
  f32 tangentUp;
  /* The view's pose: the rigid transform from the camera's view space (GX's: x right, y up, looking along -z) to the
     view's, as a 3x4 matrix of rows. */
  f32 pose[3][4];
  /* For a screen's views (AuroraViews::screen): how far the view's picture moves across, in normalised device
     coordinates (the picture being 2 wide), right positive. */
  f32 screenShift;
} AuroraView;

typedef struct {
  /* The views, at most AURORA_MAX_VIEWS. */
  u32 count;
  AuroraView views[AURORA_MAX_VIEWS];
  /* The plane's distance before the camera for GX_AURORA_VIEW_PLANE, in the camera's units. */
  f32 planeDistance;
  /* The program's own, handed back with the pictures of the frames drawn in these views. */
  u64 tag;
  /* The views are a stereoscopic screen's, a pair of eyes on the camera: each sees through the draw's own projection
     rather than its field of view (its tangents are unused), from its pose, its picture moved across by its screen
     shift. What lies far away is then seen behind the screen, and the plane's draws lie on it with its other draws on
     the screen. */
  bool screen;
  /* The frame is drawn in its views alone, not flat: the first view is drawn last and takes the flat frame's place. */
  bool alone;
} AuroraViews;

/**
 * Sets the views of the frames begun from now on; none (null, or a count of 0) draws them flat only.
 */
void AuroraSetViews(const AuroraViews* views);

/**
 * Create an offscreen framebuffer and switch rendering to it.
 * All subsequent GX rendering will target this framebuffer until GXRestoreFrameBuffer() is called.
 * Use GXCopyTex to resolve the offscreen content into a texture.
 */
void GXCreateFrameBuffer(u32 width, u32 height);

/**
 * Like GXCreateFrameBuffer, with the width and height in EFB coordinates: the framebuffer renders at the EFB's render
 * scale, and the viewport, scissor and copies inside it map as they do on the EFB. Rendering a game draws into a
 * corner of the EFB and copies out can move into one unchanged, leaving the EFB untouched.
 */
void GXCreateScaledFrameBuffer(u32 width, u32 height);

/**
 * Points a texture map at another texture object's image, keeping the map's size, format and filtering: the hardware's
 * image address register (TX_SETIMAGE3), as a game switches images of one kind between draws. The texture cache keys
 * the image on the object, when the object's size and format are the map's, instead of hashing its contents at each
 * draw.
 */
void GXSetTexImageObject(const GXTexObj* obj, GXTexMapID id);

/**
 * Restore rendering to the main EFB framebuffer.
 * Must be called after GXCreateFrameBuffer() to resume normal rendering.
 */
void GXRestoreFrameBuffer(void);

/**
 * Clears the current EFB or offscreen framebuffer like GXCopyTex/GXCopyDisp with clear = true.
 * The color and z values match GXSetCopyClear.
 */
void GXClear(GXBool color, GXBool alpha, GXBool depth, GXColor clearColor, u32 clearZ);
/** Same as GXClear, limited to a rectangle in EFB coordinates. */
void GXClearSubrect(GXBool color, GXBool alpha, GXBool depth, GXColor clearColor, u32 clearZ, u32 left, u32 top,
                    u32 width, u32 height);

/*
 * Asynchronous readback APIs
 *
 * On original hardware, GXPeekZ and GXPeekARGB read the EFB contents directly, and GXCopyTex writes directly to
 * CPU-visible memory. On modern hardware, GPU work is broadly asynchronous and attempting to read data back right away
 * would stall our main thread until the GPU finishes all of its current work and writes the results, leaving the GPU
 * idle while we finish our current frame.
 *
 * Instead of trying to replicate the original behavior, Aurora's readback APIs request data and then allow it to be
 * read a few frames later, whenever the GPU has finished the work. For most cases, the delay is imperceptible: a
 * GXPeekZ that determines whether a lens flare is visible will simply have the visibility change delayed by a frame or
 * two.
 *
 * For simplicity's sake, the API is designed for multiple "peeks" or copies to be requested at once, where some games
 * may call GXPeekZ or GXCopyTex back-to-back for different points or formats/regions. Aurora will dispatch and deliver
 * the results in one go.
 *
 * To use it:
 * 1. Create a stream for each logical consumer, such as a lens flare probe.
 * 2. Where the game reads the data, first collect the results of an earlier capture with Get, then
 *    request a new one with Capture. A capture uses the EFB's contents at that point in the frame.
 * 3. Expect no results at first. Keep the previous value or use a default.
 *
 * Each item has a key that you choose and keep stable across frames, such as an actor ID. Results are
 * looked up by key. A stream only holds the results (and therefore keys) of its most recent completed capture.
 *
 *   // Once:
 *   AuroraReadbackStream stream = AuroraReadbackCreateStream();
 *
 *   // Each frame, where the game used to call GXPeekZ:
 *   u32 depth[2];
 *   AuroraReadbackDest results[] = {
 *       {0, &depth[0], sizeof(u32)},
 *       {1, &depth[1], sizeof(u32)},
 *   };
 *   if (AuroraReadbackGet(stream, results, 2)) {
 *     for (int i = 0; i < 2; ++i) {
 *       if (results[i].found) {
 *         visible[i] = depth[i] == 0xFFFFFF;
 *       }
 *     }
 *   }
 *   const AuroraReadbackPeekRequest points[] = {
 *       {0, AURORA_READBACK_PEEK_Z, x[0], y[0]},
 *       {1, AURORA_READBACK_PEEK_Z, x[1], y[1]},
 *   };
 *   AuroraReadbackCapturePeeks(stream, points, 2);
 */

/** Identifies a readback stream. 0 is never a valid stream. */
typedef u64 AuroraReadbackStream;

typedef enum _AuroraReadbackPeekKind {
  AURORA_READBACK_PEEK_Z,    // Depth (GXPeekZ)
  AURORA_READBACK_PEEK_ARGB, // Color (GXPeekARGB w/ alpha from GXPokeAlphaRead)
} AuroraReadbackPeekKind;

typedef struct {
  u64 key;
  AuroraReadbackPeekKind kind;
  u16 x;
  u16 y;
} AuroraReadbackPeekRequest;

typedef struct {
  u64 key;
  const void* src; // dest passed to GXCopyTex (unique identifier; not a real pointer)
} AuroraReadbackCopySrc;

typedef struct {
  u64 key;
  void* dest;   // Written when key found in the latest completed capture
  u32 size;     // Exact size of the result: sizeof(u32) for a peek, or the copy's size (see GXGetTexBufferSize)
  GXBool found; // Set to GX_TRUE when found & written
} AuroraReadbackDest;

/** Creates a stream for one consumer of readback results. */
AuroraReadbackStream AuroraReadbackCreateStream();
void AuroraReadbackDestroyStream(AuroraReadbackStream stream);

/**
 * Requests EFB values at this point in the frame's rendering.
 * Values are read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, either readback is unavailable (on this GPU, or with MSAA
 * enabled), or the request was invalid (and logged).
 */
GXBool AuroraReadbackCapturePeeks(AuroraReadbackStream stream, const AuroraReadbackPeekRequest* requests, u32 count);

/**
 * Requests the data of earlier GXCopyTex calls, as the hardware would have written it to main memory.
 * Texture data is read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, either readback is unavailable (on this GPU, or with MSAA
 * enabled), or the request was invalid (and logged).
 */
GXBool AuroraReadbackCaptureCopies(AuroraReadbackStream stream, const AuroraReadbackCopySrc* srcs, u32 count);

/**
 * Captures the current EFB/offscreen pass contents at full resolution RGBA8.
 * Texture data is read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, the request was invalid (and logged).
 */
GXBool AuroraReadbackCaptureColor(AuroraReadbackStream stream, u64 key, u32* width, u32* height);

/**
 * Captures the emulated XFB that the current frame's end presents, as the display copies so far have composed it,
 * at full resolution RGBA8. Without XFB emulation or before any display copy, captures what the frame's end
 * presents in its place: the EFB.
 * Texture data is read back asynchronously and can be retrieved later with AuroraReadbackGet.
 *
 * Returns GX_TRUE if the capture was accepted. If GX_FALSE, the request was invalid (and logged).
 */
GXBool AuroraReadbackCaptureXfb(AuroraReadbackStream stream, u64 key, u32* width, u32* height);

/**
 * Retrieves results from the stream's most recent completed capture. A peek result is a u32, as GXPeekZ or GXPeekARGB
 * returns it; a copy result is the texture data as GXCopyTex would have written it to main memory.
 *
 * Returns GX_TRUE if any were found. Each destination's `found` allows you to check individual results. A destination
 * whose size doesn't match its result is not found (and logged).
 */
GXBool AuroraReadbackGet(AuroraReadbackStream stream, AuroraReadbackDest* dests, u32 count);

#if __cplusplus
}
#endif

#endif
