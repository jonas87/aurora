#include "views.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace aurora::gx::views {
namespace {
std::mutex g_setMutex;
FrameViews g_set;
FrameViews g_current;
// The projection, as uploaded, of the latest draw through the camera (note_scene_projection).
Mat4x4<float> g_sceneProjection{};
bool g_sceneProjectionKnown = false;

// The product a * b of two matrices of rows.
Mat4x4<float> multiply(const Mat4x4<float>& a, const Mat4x4<float>& b) noexcept {
  Mat4x4<float> out;
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
    }
  }
  return out;
}

// A view's pose as a 4x4 matrix: the camera's view space to the view's.
Mat4x4<float> pose_matrix(const AuroraView& view) noexcept {
  return {
      Vec4{view.pose[0][0], view.pose[0][1], view.pose[0][2], view.pose[0][3]},
      Vec4{view.pose[1][0], view.pose[1][1], view.pose[1][2], view.pose[1][3]},
      Vec4{view.pose[2][0], view.pose[2][1], view.pose[2][2], view.pose[2][3]},
      Vec4{0.f, 0.f, 0.f, 1.f},
  };
}

// A view's turn as a 4x4 matrix: its pose without its move, the camera's view space turned as the view's is.
Mat4x4<float> turn_matrix(const AuroraView& view) noexcept {
  auto turn = pose_matrix(view);
  for (size_t r = 0; r < 3; ++r) {
    turn[r][3] = 0.f;
  }
  return turn;
}

// A view's projection in its own view space: x and y over its field of view, the depth and w rows given. With w the
// distance along -z, a point at the left tangent lands at x = -1 and one at the right tangent at x = 1, and likewise
// down and up for y.
Mat4x4<float> view_rows(const AuroraView& view, const Vec4<float>& depth, const Vec4<float>& w) noexcept {
  const float width = view.tangentRight - view.tangentLeft;
  const float height = view.tangentUp - view.tangentDown;
  return {
      Vec4{2.f / width, 0.f, (view.tangentRight + view.tangentLeft) / width, 0.f},
      Vec4{0.f, 2.f / height, (view.tangentUp + view.tangentDown) / height, 0.f},
      depth,
      w,
  };
}

bool usable(const AuroraView& view) noexcept {
  return view.tangentRight > view.tangentLeft && view.tangentUp > view.tangentDown;
}

// A screen's view of a projection: the projection's picture moved across by the view's shift, from the view's pose
// (or its turn alone).
Mat4x4<float> screen_projection(const AuroraView& view, const Mat4x4<float>& projection, bool turnOnly) noexcept {
  auto shifted = projection;
  for (size_t c = 0; c < 4; ++c) {
    shifted[0][c] += view.screenShift * projection[3][c];
  }
  return multiply(shifted, turnOnly ? turn_matrix(view) : pose_matrix(view));
}
} // namespace

void set(const AuroraViews* views) noexcept {
  std::lock_guard lock{g_setMutex};
  g_set = {};
  if (views == nullptr) {
    return;
  }
  g_set.count = std::min<u32>(views->count, AURORA_MAX_VIEWS);
  for (u32 i = 0; i < g_set.count; ++i) {
    g_set.views[i] = views->views[i];
    if (!views->screen && !usable(g_set.views[i])) {
      g_set.count = 0;
    }
  }
  g_set.planeDistance = views->planeDistance;
  g_set.tag = views->tag;
  g_set.screen = views->screen;
  g_set.alone = views->alone && g_set.count != 0;
}

void begin_frame() noexcept {
  std::lock_guard lock{g_setMutex};
  g_current = g_set;
}

const FrameViews& current() noexcept { return g_current; }

GXAuroraViewKind draw_kind() noexcept {
  switch (g_gxState.viewKind) {
  case GX_AURORA_VIEW_BY_PROJECTION:
  case GX_AURORA_VIEW_SCENE:
    return g_gxState.projType == GX_PERSPECTIVE ? GX_AURORA_VIEW_SCENE : GX_AURORA_VIEW_SCREEN;
  case GX_AURORA_VIEW_DISTANT:
    return g_gxState.projType == GX_PERSPECTIVE ? GX_AURORA_VIEW_DISTANT : GX_AURORA_VIEW_SCREEN;
  case GX_AURORA_VIEW_PLANE:
    // A screen's plane is its own surface.
    return g_sceneProjectionKnown && g_current.planeDistance > 0.f && !g_current.screen ? GX_AURORA_VIEW_PLANE
                                                                                        : GX_AURORA_VIEW_SCREEN;
  default:
    return GX_AURORA_VIEW_SCREEN;
  }
}

void note_scene_projection(const Mat4x4<float>& uploaded) noexcept {
  if (uploaded[0][0] != 0.f && uploaded[1][1] != 0.f) {
    g_sceneProjection = uploaded;
    g_sceneProjectionKnown = true;
  }
}

Mat4x4<float> projection(GXAuroraViewKind kind, u32 view, const Mat4x4<float>& uploaded) noexcept {
  const auto& frameView = g_current.views[view];
  if (g_current.screen && kind == GX_AURORA_VIEW_SCREEN) {
    // A draw on the screen seen at its depth (GXSetViewDepth): its picture moved across the frame as that of a point
    // of the scene at the distance D ahead is, which a projection of x scale S across the frame takes from the
    // view's pose to S * pose[0][3] / D + shift; in the draw's viewport, by as much more as the frame is wider.
    auto shifted = uploaded;
    const float distance = g_gxState.viewDepth;
    const float viewport = g_gxState.logicalViewport.width;
    const float frame = static_cast<float>(logical_fb_size().x);
    if (distance > 0.f && viewport > 0.f && frame > 0.f) {
      const float across =
          (g_gxState.viewDepthScale * frameView.pose[0][3] / distance + frameView.screenShift) * frame / viewport;
      for (size_t c = 0; c < 4; ++c) {
        shifted[0][c] += across * uploaded[3][c];
      }
    }
    return shifted;
  }
  const bool distant = kind == GX_AURORA_VIEW_DISTANT;
  if (g_current.screen) {
    return screen_projection(frameView, uploaded, distant);
  }
  if (kind == GX_AURORA_VIEW_SCENE || distant) {
    // The view's x and y, the draw's own depth and w (the distance along -z), from the view's pose, or from its turn
    // alone for a distant draw: seen from the camera's place, it lies as far as anything can.
    return multiply(view_rows(frameView, uploaded[2], uploaded[3]),
                    distant ? turn_matrix(frameView) : pose_matrix(frameView));
  }
  const auto pose = pose_matrix(frameView);

  // The draw's picture on the plane dot(n, p) = D, where the scene projection S sees it: the camera's ray through a
  // point at normalised x and y runs along r = ((x + S[0][2]) / S[0][0], (y + S[1][2]) / S[1][1], -1) and meets the
  // plane at D * r / dot(n, r). With r scaled by the draw's w, that point's homogeneous coordinates (D * r, dot(n, r))
  // are linear in the draw's clip coordinates (x, y, z, w) as the matrix plane. The views' plane faces the camera at
  // their plane distance: n = (0, 0, -1).
  const auto& scene = g_sceneProjection;
  const auto& own = g_gxState.viewPlane;
  const bool ownPlane = own[3] > 0.f;
  const float distance = ownPlane ? own[3] : g_current.planeDistance;
  const Vec4<float> normal = ownPlane ? own : Vec4{0.f, 0.f, -1.f, 0.f};
  const Mat4x4<float> plane{
      Vec4{distance / scene[0][0], 0.f, 0.f, distance * scene[0][2] / scene[0][0]},
      Vec4{0.f, distance / scene[1][1], 0.f, distance * scene[1][2] / scene[1][1]},
      Vec4{0.f, 0.f, 0.f, -distance},
      Vec4{normal[0] / scene[0][0], normal[1] / scene[1][1], 0.f,
           normal[0] * scene[0][2] / scene[0][0] + normal[1] * scene[1][2] / scene[1][1] - normal[2]},
  };
  const auto toView = multiply(multiply(view_rows(frameView, {}, Vec4{0.f, 0.f, -1.f, 0.f}), pose), plane);
  auto out = multiply(toView, uploaded);
  // The draw keeps its own depth. The part of its depth row along its w row is the depth it has however far a point
  // lies (an orthographic draw's at z = 0, a perspective draw's far away): it is kept as it is, along the view's w row.
  // The rest is times D, as the draw's w on the plane is D times its own as seen from the camera (the -z of D * r).
  // Each point has the depth the draw gave it as the views see it from the camera's position, and nearly so from
  // beside it; a draw at that depth, as a flat picture at the range's near end is, keeps it exactly, however much
  // nearer than D a turned or moved view sees the plane, which would otherwise take it past the range's end.
  const auto& depth = uploaded[2];
  const auto& w = uploaded[3];
  const float wSquared = w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + w[3] * w[3];
  const float along =
      wSquared > 0.f ? (depth[0] * w[0] + depth[1] * w[1] + depth[2] * w[2] + depth[3] * w[3]) / wSquared : 0.f;
  for (size_t c = 0; c < 4; ++c) {
    out[2][c] = along * out[3][c] + distance * (depth[c] - along * w[c]);
  }
  return out;
}

float width_scale(GXAuroraViewKind kind, u32 view, const Mat4x4<float>& uploaded) noexcept {
  if (g_current.screen || kind == GX_AURORA_VIEW_SCREEN) {
    return 1.f;
  }
  // A width in the frame's pixels spans an angle through the camera's projection (its y scale, over the frame's
  // height); in the view it spans as many of the view's pixels as that angle does through the view's field.
  const auto& frameView = g_current.views[view];
  const float height = frameView.tangentUp - frameView.tangentDown;
  const float camera = std::abs(kind == GX_AURORA_VIEW_PLANE ? g_sceneProjection[1][1] : uploaded[1][1]);
  if (height <= 0.f || camera <= 0.f) {
    return 1.f;
  }
  return 2.f / height / camera;
}

bool picture_matrix(u32 view, const Vec4<float>& mapping, Mat3x4<float>& matrix) noexcept {
  if (!g_sceneProjectionKnown) {
    return false;
  }
  const auto scene = projection(GX_AURORA_VIEW_SCENE, view, g_sceneProjection);
  const auto splat = [](float value) { return Vec4{value, value, value, value}; };
  matrix = Mat3x4<float>{
      scene[0] * splat(mapping[0]) + scene[3] * splat(mapping[2]),
      scene[1] * splat(mapping[1]) + scene[3] * splat(mapping[3]),
      scene[3],
  };
  return true;
}

} // namespace aurora::gx::views
