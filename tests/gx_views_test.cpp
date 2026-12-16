#include "gx_test_common.hpp"

#include "gx/views.hpp"

#include <dolphin/gx/GXAurora.h>

#include <cmath>

namespace views = aurora::gx::views;
using aurora::Mat4x4;
using aurora::Vec4;

namespace {

// A perspective projection as uploaded (uploaded_projection): x and y over the tangents given, w the distance along
// -z, and a depth row that is kept through the views.
Mat4x4<float> perspective(float left, float right, float down, float up) {
  return {
      Vec4{2.f / (right - left), 0.f, (right + left) / (right - left), 0.f},
      Vec4{0.f, 2.f / (up - down), (up + down) / (up - down), 0.f},
      Vec4{0.f, 0.f, 0.25f, 0.5f},
      Vec4{0.f, 0.f, -1.f, 0.f},
  };
}

// An orthographic projection as uploaded, over [-1, 1] in x and y.
Mat4x4<float> orthographic() {
  return {
      Vec4{1.f, 0.f, 0.f, 0.f},
      Vec4{0.f, 1.f, 0.f, 0.f},
      Vec4{0.f, 0.f, 0.5f, 0.25f},
      Vec4{0.f, 0.f, 0.f, 1.f},
  };
}

AuroraView view(float left, float right, float down, float up, float x = 0.f) {
  AuroraView out{};
  out.tangentLeft = left;
  out.tangentRight = right;
  out.tangentDown = down;
  out.tangentUp = up;
  out.pose[0][0] = 1.f;
  out.pose[1][1] = 1.f;
  out.pose[2][2] = 1.f;
  out.pose[0][3] = x;
  return out;
}

void begin_views(std::initializer_list<AuroraView> list, float planeDistance = 0.f) {
  AuroraViews views{};
  for (const auto& entry : list) {
    views.views[views.count++] = entry;
  }
  views.planeDistance = planeDistance;
  views.tag = 7;
  AuroraSetViews(&views);
  views::begin_frame();
}

Vec4<float> transform(const Mat4x4<float>& m, const Vec4<float>& p) {
  Vec4<float> out;
  for (size_t r = 0; r < 4; ++r) {
    out[r] = m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3] * p[3];
  }
  return out;
}

class GXViewsTest : public GXFifoTest {
protected:
  void TearDown() override {
    AuroraSetViews(nullptr);
    views::begin_frame();
    GXFifoTest::TearDown();
  }
};

} // namespace

TEST_F(GXViewsTest, ViewsTakeEffectWhenTheFrameBegins) {
  begin_views({view(-1.f, 1.f, -1.f, 1.f)});
  AuroraViews two{};
  two.count = 2;
  two.views[0] = view(-1.f, 1.f, -1.f, 1.f);
  two.views[1] = view(-1.f, 1.f, -1.f, 1.f);
  AuroraSetViews(&two);
  EXPECT_EQ(views::current().count, 1u);
  EXPECT_EQ(views::current().tag, 7u);
  views::begin_frame();
  EXPECT_EQ(views::current().count, 2u);
  EXPECT_EQ(views::current().tag, 0u);
}

TEST_F(GXViewsTest, ViewsWithoutAFieldOfViewAreDropped) {
  begin_views({view(-1.f, 1.f, -1.f, 1.f), view(1.f, -1.f, -1.f, 1.f)});
  EXPECT_EQ(views::current().count, 0u);
}

TEST_F(GXViewsTest, KindFollowsTheProjectionByDefault) {
  gxState().projType = GX_PERSPECTIVE;
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_SCENE);
  gxState().projType = GX_ORTHOGRAPHIC;
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_SCREEN);
  gxState().viewKind = GX_AURORA_VIEW_SCENE;
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_SCREEN);
  gxState().viewKind = GX_AURORA_VIEW_SCREEN;
  gxState().projType = GX_PERSPECTIVE;
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_SCREEN);
}

TEST_F(GXViewsTest, PlaneDrawsNeedAPlaneDistance) {
  views::note_scene_projection(perspective(-1.f, 1.f, -0.5f, 0.5f));
  gxState().viewKind = GX_AURORA_VIEW_PLANE;
  begin_views({view(-1.f, 1.f, -1.f, 1.f)});
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_SCREEN);
  begin_views({view(-1.f, 1.f, -1.f, 1.f)}, 10.f);
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_PLANE);
}

TEST_F(GXViewsTest, ViewKindRoundTripsThroughTheFifo) {
  GXSetViewKind(GX_AURORA_VIEW_PLANE);
  auto bytes = capture_fifo();
  reset_gx_state();
  decode_fifo(bytes);
  EXPECT_EQ(gxState().viewKind, GX_AURORA_VIEW_PLANE);
}

TEST_F(GXViewsTest, SceneViewSpansItsTangentsAndKeepsTheDepth) {
  begin_views({view(-1.2f, 0.8f, -0.6f, 0.9f)});
  const auto uploaded = perspective(-1.f, 1.f, -0.5f, 0.5f);
  const auto proj = views::projection(GX_AURORA_VIEW_SCENE, 0, uploaded);

  const float distance = 4.f;
  const auto topRight = transform(proj, Vec4{0.8f * distance, 0.9f * distance, -distance, 1.f});
  EXPECT_NEAR(topRight[0] / topRight[3], 1.f, 1e-5f);
  EXPECT_NEAR(topRight[1] / topRight[3], 1.f, 1e-5f);
  const auto bottomLeft = transform(proj, Vec4{-1.2f * distance, -0.6f * distance, -distance, 1.f});
  EXPECT_NEAR(bottomLeft[0] / bottomLeft[3], -1.f, 1e-5f);
  EXPECT_NEAR(bottomLeft[1] / bottomLeft[3], -1.f, 1e-5f);

  const auto flat = transform(uploaded, Vec4{0.3f, 0.2f, -distance, 1.f});
  const auto seen = transform(proj, Vec4{0.3f, 0.2f, -distance, 1.f});
  EXPECT_NEAR(seen[2] / seen[3], flat[2] / flat[3], 1e-6f);
}

TEST_F(GXViewsTest, SceneViewSeesFromItsPose) {
  // The view sits half a unit right of the camera: its pose moves the camera's space half a unit left.
  begin_views({view(-1.f, 1.f, -1.f, 1.f, -0.5f)});
  const auto proj = views::projection(GX_AURORA_VIEW_SCENE, 0, perspective(-1.f, 1.f, -1.f, 1.f));
  const auto ahead = transform(proj, Vec4{0.5f, 0.f, -2.f, 1.f});
  EXPECT_NEAR(ahead[0] / ahead[3], 0.f, 1e-6f);
  EXPECT_NEAR(ahead[1] / ahead[3], 0.f, 1e-6f);
}

TEST_F(GXViewsTest, DistantViewSeesFromTheCamerasPlaceTurnedAsTheViewIs) {
  // The view sits half a unit right of the camera, turned 30 degrees to the left (about y).
  const float c = 0.8660254f;
  const float s = 0.5f;
  auto moved = view(-1.f, 1.f, -1.f, 1.f, -0.5f);
  moved.pose[0][0] = c;
  moved.pose[0][2] = -s;
  moved.pose[2][0] = s;
  moved.pose[2][2] = c;
  auto turned = moved;
  turned.pose[0][3] = 0.f;
  const auto uploaded = perspective(-1.f, 1.f, -1.f, 1.f);
  gxState().projType = GX_PERSPECTIVE;
  gxState().viewKind = GX_AURORA_VIEW_DISTANT;

  begin_views({moved});
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_DISTANT);
  const auto distant = views::projection(GX_AURORA_VIEW_DISTANT, 0, uploaded);
  const auto scene = views::projection(GX_AURORA_VIEW_SCENE, 0, uploaded);
  begin_views({turned});
  const auto fromCamera = views::projection(GX_AURORA_VIEW_SCENE, 0, uploaded);

  const Vec4 point{0.3f, 0.2f, -1.f, 1.f};
  const auto seen = transform(distant, point);
  const auto expected = transform(fromCamera, point);
  for (size_t r = 0; r < 4; ++r) {
    EXPECT_NEAR(seen[r], expected[r], 1e-6f);
  }
  // Through the camera from the view's place, the same point is seen elsewhere.
  const auto near = transform(scene, point);
  EXPECT_GT(std::abs(near[0] / near[3] - seen[0] / seen[3]), 0.1f);

  gxState().projType = GX_ORTHOGRAPHIC;
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_SCREEN);
}

TEST_F(GXViewsTest, DistantDrawOnAScreenLiesBehindItsPictureMovedAcross) {
  AuroraViews screen{};
  screen.count = 1;
  screen.views[0] = view(-1.f, 1.f, -1.f, 1.f, -0.5f);
  screen.views[0].screenShift = 0.1f;
  screen.screen = true;
  AuroraSetViews(&screen);
  views::begin_frame();
  const auto uploaded = perspective(-1.f, 1.f, -1.f, 1.f);
  const auto proj = views::projection(GX_AURORA_VIEW_DISTANT, 0, uploaded);

  const Vec4 point{0.3f, 0.2f, -2.f, 1.f};
  const auto flat = transform(uploaded, point);
  const auto seen = transform(proj, point);
  EXPECT_NEAR(seen[0] / seen[3], flat[0] / flat[3] + 0.1f, 1e-6f);
  EXPECT_NEAR(seen[1] / seen[3], flat[1] / flat[3], 1e-6f);
}

TEST_F(GXViewsTest, WidthsSpanTheCamerasAngleInAView) {
  // The camera sees half as wide a field as the view (tangents of 0.5 against 1), so a width spans half as many of the
  // view's pixels; on the screen, and on a stereoscopic screen, it is unchanged.
  const auto uploaded = perspective(-0.5f, 0.5f, -0.5f, 0.5f);
  begin_views({view(-1.f, 1.f, -1.f, 1.f)}, 10.f);
  EXPECT_NEAR(views::width_scale(GX_AURORA_VIEW_SCENE, 0, uploaded), 0.5f, 1e-6f);
  EXPECT_NEAR(views::width_scale(GX_AURORA_VIEW_DISTANT, 0, uploaded), 0.5f, 1e-6f);
  EXPECT_EQ(views::width_scale(GX_AURORA_VIEW_SCREEN, 0, orthographic()), 1.f);
  views::note_scene_projection(uploaded);
  EXPECT_NEAR(views::width_scale(GX_AURORA_VIEW_PLANE, 0, orthographic()), 0.5f, 1e-6f);

  AuroraViews screen{};
  screen.count = 1;
  screen.views[0] = view(-1.f, 1.f, -1.f, 1.f);
  screen.screen = true;
  AuroraSetViews(&screen);
  views::begin_frame();
  EXPECT_EQ(views::width_scale(GX_AURORA_VIEW_SCENE, 0, uploaded), 1.f);
}

TEST_F(GXViewsTest, PlaneViewWithTheCamerasFieldKeepsThePicture) {
  const auto scene = perspective(-1.f, 1.f, -0.5f, 0.5f);
  views::note_scene_projection(scene);
  begin_views({view(-1.f, 1.f, -0.5f, 0.5f)}, 10.f);
  const auto uploaded = orthographic();
  const auto proj = views::projection(GX_AURORA_VIEW_PLANE, 0, uploaded);
  for (const auto& point : {Vec4{0.f, 0.f, -0.5f, 1.f}, Vec4{0.7f, -0.4f, -0.2f, 1.f}, Vec4{-1.f, 1.f, -0.9f, 1.f}}) {
    const auto flat = transform(uploaded, point);
    const auto seen = transform(proj, point);
    EXPECT_NEAR(seen[0] / seen[3], flat[0] / flat[3], 1e-5f);
    EXPECT_NEAR(seen[1] / seen[3], flat[1] / flat[3], 1e-5f);
    EXPECT_NEAR(seen[2] / seen[3], flat[2] / flat[3], 1e-5f);
  }
}

TEST_F(GXViewsTest, PlaneViewShowsThePictureAtThePlaneDistance) {
  views::note_scene_projection(perspective(-1.f, 1.f, -1.f, 1.f));
  // The view sits one unit right of the camera; the picture's centre lies ten units ahead of the camera.
  begin_views({view(-1.f, 1.f, -1.f, 1.f, -1.f)}, 10.f);
  const auto proj = views::projection(GX_AURORA_VIEW_PLANE, 0, orthographic());
  const auto centre = transform(proj, Vec4{0.f, 0.f, -0.5f, 1.f});
  EXPECT_NEAR(centre[0] / centre[3], -0.1f, 1e-5f);
  EXPECT_NEAR(centre[1] / centre[3], 0.f, 1e-6f);
}

TEST_F(GXViewsTest, PlaneViewKeepsAPictureAtTheNearEndInTheDepthRange) {
  views::note_scene_projection(perspective(-1.f, 1.f, -1.f, 1.f));
  // The view turned 30 degrees to the left and moved a little forward: it sees the plane nearer than the camera does.
  AuroraView turned = view(-1.f, 1.f, -1.f, 1.f);
  const float c = 0.8660254f;
  const float s = 0.5f;
  turned.pose[0][0] = c;
  turned.pose[0][2] = s;
  turned.pose[2][0] = -s;
  turned.pose[2][2] = c;
  turned.pose[2][3] = 0.2f;
  begin_views({turned}, 10.f);
  // A flat picture's projection, its z = 0 at the near end of the depth range.
  auto uploaded = orthographic();
  uploaded[2] = Vec4{0.f, 0.f, 1.f, 1.f};
  const auto proj = views::projection(GX_AURORA_VIEW_PLANE, 0, uploaded);
  for (const auto& point : {Vec4{0.f, 0.f, 0.f, 1.f}, Vec4{0.6f, -0.3f, 0.f, 1.f}, Vec4{-0.9f, 0.8f, 0.f, 1.f}}) {
    const auto seen = transform(proj, point);
    ASSERT_GT(seen[3], 0.f);
    EXPECT_LE(seen[2], seen[3]);
    EXPECT_NEAR(seen[2] / seen[3], 1.f, 1e-6f);
  }
  // Points behind it keep their order and stay in the range.
  const auto behind = transform(proj, Vec4{0.f, 0.f, -0.5f, 1.f});
  EXPECT_GT(behind[2] / behind[3], 0.f);
  EXPECT_LT(behind[2] / behind[3], 1.f);
}

TEST_F(GXViewsTest, ViewPlaneRoundTripsThroughTheFifo) {
  GXSetViewPlane(0.f, 0.6f, -0.8f, 2.f);
  auto bytes = capture_fifo();
  reset_gx_state();
  decode_fifo(bytes);
  EXPECT_EQ(gxState().viewPlane, (Vec4{0.f, 0.6f, -0.8f, 2.f}));
}

TEST_F(GXViewsTest, ViewPictureRoundTripsThroughTheFifo) {
  GXSetTexMtxViewPicture(GX_PTTEXMTX12, 0.5f, -0.5f, 0.5f, 0.5f);
  auto bytes = capture_fifo();
  reset_gx_state();
  decode_fifo(bytes);
  EXPECT_EQ(gxState().viewPictures[12], (Vec4{0.5f, -0.5f, 0.5f, 0.5f}));
  GXSetTexMtxViewPicture(GX_PTTEXMTX12, 0.f, -0.5f, 0.5f, 0.5f);
  decode_fifo(capture_fifo());
  EXPECT_EQ(gxState().viewPictures[12], (Vec4{0.f, 0.f, 0.f, 0.f}));
}

TEST_F(GXViewsTest, PictureMatrixMapsOntoTheViewsPicture) {
  const auto scene = perspective(-1.f, 1.f, -0.75f, 0.75f);
  views::note_scene_projection(scene);
  // An eye one unit left of the camera, with a wider field to the right than to the left.
  begin_views({view(-1.2f, 1.4f, -1.1f, 0.9f, 1.f)});
  const Vec4 mapping{0.5f, -0.5f, 0.5f, 0.5f};
  aurora::Mat3x4<float> matrix;
  ASSERT_TRUE(views::picture_matrix(0, mapping, matrix));
  const auto proj = views::projection(GX_AURORA_VIEW_SCENE, 0, scene);
  for (const auto& point : {Vec4{0.f, 0.f, -2.f, 1.f}, Vec4{0.7f, -0.4f, -1.5f, 1.f}, Vec4{-3.f, 1.f, -4.f, 1.f}}) {
    const auto seen = transform(proj, point);
    const auto dot = [&point](const Vec4<float>& row) {
      return row[0] * point[0] + row[1] * point[1] + row[2] * point[2] + row[3] * point[3];
    };
    const float q = dot(matrix.m2);
    EXPECT_NEAR(q, seen[3], 1e-5f);
    EXPECT_NEAR(dot(matrix.m0) / q, 0.5f * seen[0] / seen[3] + 0.5f, 1e-5f);
    EXPECT_NEAR(dot(matrix.m1) / q, -0.5f * seen[1] / seen[3] + 0.5f, 1e-5f);
  }
}

TEST_F(GXViewsTest, OwnPlaneWithTheCamerasFieldKeepsThePicture) {
  const auto scene = perspective(-1.f, 1.f, -0.5f, 0.5f);
  views::note_scene_projection(scene);
  begin_views({view(-1.f, 1.f, -0.5f, 0.5f)}, 10.f);
  gxState().viewPlane = Vec4{0.36f, 0.48f, -0.8f, 0.7f};
  const auto uploaded = orthographic();
  const auto proj = views::projection(GX_AURORA_VIEW_PLANE, 0, uploaded);
  for (const auto& point : {Vec4{0.f, 0.f, -0.5f, 1.f}, Vec4{0.7f, -0.4f, -0.2f, 1.f}, Vec4{-1.f, 1.f, -0.9f, 1.f}}) {
    const auto flat = transform(uploaded, point);
    const auto seen = transform(proj, point);
    EXPECT_NEAR(seen[0] / seen[3], flat[0] / flat[3], 1e-5f);
    EXPECT_NEAR(seen[1] / seen[3], flat[1] / flat[3], 1e-5f);
    EXPECT_NEAR(seen[2] / seen[3], flat[2] / flat[3], 1e-5f);
  }
}

TEST_F(GXViewsTest, OwnPlaneShowsThePictureOnIt) {
  views::note_scene_projection(perspective(-1.f, 1.f, -1.f, 1.f));
  // The view sits one unit right of the camera. The plane tilts back as it rises: dot((0, 0.6, -0.8), p) = 2.
  begin_views({view(-1.f, 1.f, -1.f, 1.f, -1.f)}, 10.f);
  gxState().viewPlane = Vec4{0.f, 0.6f, -0.8f, 2.f};
  const auto proj = views::projection(GX_AURORA_VIEW_PLANE, 0, orthographic());
  // The camera's ray through the picture's point (0.2, -0.3) runs along (0.2, -0.3, -1) and meets the plane at
  // 2 / 0.62 times that.
  const float along = 2.f / 0.62f;
  const float x = 0.2f * along;
  const float y = -0.3f * along;
  const float z = -along;
  const auto seen = transform(proj, Vec4{0.2f, -0.3f, -0.5f, 1.f});
  EXPECT_NEAR(seen[0] / seen[3], (x - 1.f) / -z, 1e-5f);
  EXPECT_NEAR(seen[1] / seen[3], y / -z, 1e-5f);
}

TEST_F(GXViewsTest, OwnPlaneOfDistanceZeroTakesTheViewsPlane) {
  views::note_scene_projection(perspective(-1.f, 1.f, -1.f, 1.f));
  begin_views({view(-1.f, 1.f, -1.f, 1.f, -1.f)}, 10.f);
  const auto views_plane = views::projection(GX_AURORA_VIEW_PLANE, 0, orthographic());
  gxState().viewPlane = Vec4{0.f, 0.6f, -0.8f, 0.f};
  const auto proj = views::projection(GX_AURORA_VIEW_PLANE, 0, orthographic());
  for (size_t r = 0; r < 4; ++r) {
    EXPECT_EQ(proj[r], views_plane[r]);
  }
}

namespace {

// A screen's view: a pair of eyes on the camera, this one at x in the camera's space.
AuroraView screen_view(float x, float shift) {
  AuroraView out{};
  out.pose[0][0] = 1.f;
  out.pose[1][1] = 1.f;
  out.pose[2][2] = 1.f;
  out.pose[0][3] = -x;
  out.screenShift = shift;
  return out;
}

void begin_screen(std::initializer_list<AuroraView> list, float planeDistance = 0.f, bool alone = false) {
  AuroraViews views{};
  for (const auto& entry : list) {
    views.views[views.count++] = entry;
  }
  views.planeDistance = planeDistance;
  views.screen = true;
  views.alone = alone;
  AuroraSetViews(&views);
  views::begin_frame();
}

} // namespace

TEST_F(GXViewsTest, ScreenViewsNeedNoFieldOfView) {
  begin_screen({screen_view(-0.5f, -0.1f), screen_view(0.5f, 0.1f)});
  EXPECT_EQ(views::current().count, 2u);
  EXPECT_TRUE(views::current().screen);
}

TEST_F(GXViewsTest, ScreenViewMovesTheDrawsPictureAcross) {
  begin_screen({screen_view(0.f, 0.1f)});
  const auto uploaded = perspective(-1.2f, 0.8f, -0.6f, 0.9f);
  const auto proj = views::projection(GX_AURORA_VIEW_SCENE, 0, uploaded);
  for (const auto& point : {Vec4{0.f, 0.f, -3.f, 1.f}, Vec4{0.7f, -0.4f, -2.f, 1.f}, Vec4{-5.f, 3.f, -40.f, 1.f}}) {
    const auto flat = transform(uploaded, point);
    const auto seen = transform(proj, point);
    EXPECT_NEAR(seen[0] / seen[3], flat[0] / flat[3] + 0.1f, 1e-5f);
    EXPECT_NEAR(seen[1] / seen[3], flat[1] / flat[3], 1e-5f);
    EXPECT_NEAR(seen[2] / seen[3], flat[2] / flat[3], 1e-5f);
  }
}

TEST_F(GXViewsTest, ScreenViewsSeeTheirScreensDistanceAsTheCameraDoes) {
  // Eyes a unit apart, their pictures moved apart by half the picture's width: with a projection of unit scale a
  // point two units ahead lies where the camera sees it, and one far away lies a quarter of the width aside.
  begin_screen({screen_view(-0.5f, -0.25f), screen_view(0.5f, 0.25f)});
  const auto uploaded = perspective(-1.f, 1.f, -1.f, 1.f);
  for (u32 view = 0; view < 2; ++view) {
    const auto proj = views::projection(GX_AURORA_VIEW_SCENE, view, uploaded);
    const Vec4 near{0.3f, 0.2f, -2.f, 1.f};
    const auto flat = transform(uploaded, near);
    const auto seen = transform(proj, near);
    EXPECT_NEAR(seen[0] / seen[3], flat[0] / flat[3], 1e-5f);
    EXPECT_NEAR(seen[1] / seen[3], flat[1] / flat[3], 1e-5f);
    const auto far = transform(proj, Vec4{0.f, 0.f, -1.e5f, 1.f});
    EXPECT_NEAR(far[0] / far[3], view == 0 ? -0.25f : 0.25f, 1e-4f);
  }
}

TEST_F(GXViewsTest, PlaneDrawsLieOnAScreen) {
  views::note_scene_projection(perspective(-1.f, 1.f, -1.f, 1.f));
  gxState().viewKind = GX_AURORA_VIEW_PLANE;
  begin_screen({screen_view(-0.5f, -0.1f), screen_view(0.5f, 0.1f)}, 10.f);
  EXPECT_EQ(views::draw_kind(), GX_AURORA_VIEW_SCREEN);
}

TEST_F(GXViewsTest, OnlyAFrameWithViewsIsDrawnInThemAlone) {
  begin_screen({screen_view(-0.5f, -0.1f), screen_view(0.5f, 0.1f)}, 0.f, true);
  EXPECT_TRUE(views::current().alone);
  begin_screen({}, 0.f, true);
  EXPECT_EQ(views::current().count, 0u);
  EXPECT_FALSE(views::current().alone);
}
