#pragma once

#include "frame_packet.hpp"

namespace aurora::gfx {

bool bind_pipeline(PipelineRef ref, const wgpu::RenderPassEncoder& pass);
void bind_pipeline(const wgpu::RenderPipeline& pipeline, const wgpu::RenderPassEncoder& pass);

// What a run of draws of one kind left bound in the render pass, so that each draw sets only what differs from the
// draw before. Forgotten at the start of a pass, after a custom draw and whenever the kind of draw changes.
struct DrawPassState {
  bool indexBufferBound = false;
  bool hasUniformOffset = false;
  uint32_t uniformOffset = 0;
  bool hasTextureBindGroup = false;
  BindGroupRef textureBindGroup = 0;
  bool hasBlendAlpha = false;
  uint32_t blendAlpha = 0;
};
DrawPassState& draw_pass_state() noexcept;

// The flat frame's view: the frame as the game draws it, not one of its views.
inline constexpr uint32_t FlatView = UINT32_MAX;
// The view the frame's ops are being encoded for: one of the frame's views (lib/gx/views.hpp), or FlatView.
uint32_t current_view() noexcept;

namespace detail {
// One encoding of a frame's ops. A frame with views is encoded once for each view, then flat, or with its views alone
// its first view last: the first encoding also runs what is done once (the staging copies, the array cache fills and
// the encoder tasks), and only the last, the frame's own, reads back and resamples for the window.
struct Encoding {
  uint32_t view = FlatView;
  bool first = true;
  bool last = true;
};
void encode_op(wgpu::CommandEncoder& encoder, FramePacket& frame, const FrameOp& op, Encoding encoding = {});
// Adds a callback the frame runs after its submit; encodings on different threads may add theirs at once.
void add_after_submit(FramePacket& frame, AfterSubmitCallback callback);
// Only the op's array cache fills, for an op with nothing else to encode (push_cached_storage has counted on them).
void encode_array_fills(wgpu::CommandEncoder& encoder, const FramePacket& frame, const FrameOp& op);
}

} // namespace aurora::gfx
