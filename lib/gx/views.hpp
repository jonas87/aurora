#pragma once

#include "gx.hpp"

#include <dolphin/gx/GXAurora.h>

#include <array>

// A frame's views (AuroraSetViews): the views a frame is drawn in besides flat or alone, and the projections its draws
// take in them by their view kind (GXSetViewKind).
namespace aurora::gx::views {

struct FrameViews {
  u32 count = 0;
  std::array<AuroraView, AURORA_MAX_VIEWS> views{};
  f32 planeDistance = 0.f;
  u64 tag = 0;
  bool screen = false;
  bool alone = false;
};

// Sets the views of the frames begun from now on; any thread.
void set(const AuroraViews* views) noexcept;
// Takes the views set for the frame that begins, before its commands are processed.
void begin_frame() noexcept;
// The views of the frame being recorded.
const FrameViews& current() noexcept;

// The kind a draw takes with the GX state as it is: GX_AURORA_VIEW_SCREEN, GX_AURORA_VIEW_SCENE,
// GX_AURORA_VIEW_DISTANT or GX_AURORA_VIEW_PLANE.
GXAuroraViewKind draw_kind() noexcept;
// Notes the projection, as uploaded, of a draw through the camera: the plane of the plane draws covers what it sees.
void note_scene_projection(const Mat4x4<float>& uploaded) noexcept;
// The projection a draw of a kind (GX_AURORA_VIEW_SCENE, GX_AURORA_VIEW_DISTANT or GX_AURORA_VIEW_PLANE) takes in one
// of the frame's views, from its projection as uploaded (uploaded_projection); a distant draw takes the view's turn
// alone. A screen's view takes the draw's projection, its picture moved across by the view's shift, from the view's pose
// (its turn alone for a distant draw); a draw on a screen (GX_AURORA_VIEW_SCREEN) takes it moved across as a point of
// the scene at its depth is (GXSetViewDepth).
Mat4x4<float> projection(GXAuroraViewKind kind, u32 view, const Mat4x4<float>& uploaded) noexcept;
// The factor by which a wide line's or a point's width (GXSetLineWidth, GXSetPointSize) is drawn in one of the frame's
// views, for a draw of a kind: through the camera or on the plane, the view's field of view takes it, so that it spans
// the angle it spans through the camera's projection (the draw's, or the latest scene projection for the plane); on a
// screen, and in a stereoscopic screen's views, 1.
float width_scale(GXAuroraViewKind kind, u32 view, const Mat4x4<float>& uploaded) noexcept;
// A post-transform texture matrix onto one of the frame's views' picture (GXSetTexMtxViewPicture): from the camera's
// view space through the projection the latest draw through the camera takes in the view, its x and y scaled and offset
// as mapping says (scaleS, scaleT, offsetS, offsetT) into s and t and its w into q. False before any such draw.
bool picture_matrix(u32 view, const Vec4<float>& mapping, Mat3x4<float>& matrix) noexcept;

} // namespace aurora::gx::views
