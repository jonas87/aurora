#pragma once

#include "gx.hpp"

namespace aurora::gx {
ShaderInfo build_shader_info(const ShaderConfig& config) noexcept;
void validate_shader_config(const ShaderConfig& config, const ShaderInfo& info, u32 numTexGens) noexcept;
// The draw's uniform block, written into the frame's uniforms; in a frame with views, a draw through the camera or on
// the plane also has a copy for each view at viewStride from it (0 without).
gfx::Range build_uniform(const ShaderInfo& info, u32& viewStride) noexcept;
u8 color_channel(GXChannelID id) noexcept;
}; // namespace aurora::gx
