#include "pipeline.hpp"

#include "../gfx/encoding.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/pipeline_cache.hpp"
#include "../gfx/resource_cache.hpp"

#include "gx_fmt.hpp"
#include "shader_info.hpp"

#include <tracy/Tracy.hpp>

namespace aurora::gx {

gfx::CompiledPipeline create_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout) {
  ZoneScoped;
  const auto hash = xxh3_hash(layout.key, xxh3_hash(config, static_cast<HashType>(gfx::ShaderType::GX)));
  const auto create = [&](const PipelineOptions& options, const char* passName) {
    const auto shader = build_shader(config.shaderConfig, layout, options.dstAlphaMode);
    const auto label = fmt::format("GX Pipeline {:x} {}", hash, passName);
    return build_pipeline(config, layout, options, {}, shader, label.c_str());
  };

  PipelineOptions options{
      .colorUpdate = config.colorUpdate,
      .alphaUpdate = config.alphaUpdate,
      .depthUpdate = config.depthUpdate,
  };
  gfx::CompiledPipeline pipeline;
  if (config.alphaUpdate && config.dstAlpha != UINT32_MAX && config.dstAlpha != 0) {
    const auto usesSourceAlpha = [](GXBlendFactor factor) {
      return factor == GX_BL_SRCALPHA || factor == GX_BL_INVSRCALPHA;
    };
    const bool needsSourceAlpha = config.colorUpdate && config.blendMode == GX_BM_BLEND &&
                                  (usesSourceAlpha(config.blendFacSrc) || usesSourceAlpha(config.blendFacDst));
    if (!needsSourceAlpha) {
      options.dstAlphaMode = DstAlphaMode::Replace;
    } else if (webgpu::g_dualSourceBlendingSupported && layout.colorAttachmentCount == 1) {
      options.dstAlphaMode = DstAlphaMode::DualSource;
    } else {
      // Write alpha before RGB, no depth write
      auto alpha = options;
      alpha.dstAlphaMode = DstAlphaMode::Replace;
      alpha.colorUpdate = false;
      alpha.depthUpdate = false;
      pipeline.prepass = create(alpha, "alpha");
      if (!pipeline.prepass) {
        return {};
      }
      options.alphaUpdate = false;
    }
  }
  pipeline.main = create(options, "main");
  if (!pipeline.main) {
    return {};
  }
  return pipeline;
}

void render(const DrawData& data, const wgpu::RenderPassEncoder& pass) {
  gfx::CompiledPipeline pipeline;
  if (!gfx::get_pipeline(data.pipeline, pipeline)) {
    return;
  }
  const auto& resources = gfx::detail::resources();
  // Only what differs from the draw before is set: the pass keeps the rest (draw_pass_state).
  auto& bound = gfx::draw_pass_state();
  pass.SetImmediates(0, &data.immediateData, sizeof(data.immediateData));
  // In a view of the frame, the block's copy for the view.
  const uint32_t view = gfx::current_view();
  const uint32_t uniformOffset =
      data.uniformRange.offset + (view != gfx::FlatView && data.viewStride != 0 ? (view + 1) * data.viewStride : 0);
  if (!bound.hasUniformOffset || bound.uniformOffset != uniformOffset) {
    const std::array offsets{uniformOffset};
    pass.SetBindGroup(1, resources.uniformBindGroup, offsets.size(), offsets.data());
    bound.hasUniformOffset = true;
    bound.uniformOffset = uniformOffset;
  }
  if (data.bindGroups.textureBindGroup &&
      (!bound.hasTextureBindGroup || bound.textureBindGroup != data.bindGroups.textureBindGroup)) {
    pass.SetBindGroup(2, gfx::find_bind_group(data.bindGroups.textureBindGroup));
    bound.hasTextureBindGroup = true;
    bound.textureBindGroup = data.bindGroups.textureBindGroup;
  }
  // The frame's whole index buffer, bound once: each draw starts at its own range.
  if (data.indexCount != 0 && !bound.indexBufferBound) {
    pass.SetIndexBuffer(resources.indexBuffer, wgpu::IndexFormat::Uint16);
    bound.indexBufferBound = true;
  }
  if (data.dstAlpha != UINT32_MAX && (!bound.hasBlendAlpha || bound.blendAlpha != data.dstAlpha)) {
    const wgpu::Color color{0.f, 0.f, 0.f, data.dstAlpha / 255.f};
    pass.SetBlendConstant(&color);
    bound.hasBlendAlpha = true;
    bound.blendAlpha = data.dstAlpha;
  }
  const uint32_t firstIndex = data.idxRange.offset / sizeof(uint16_t);
  const auto draw = [&] {
    if (data.indexCount == 0) {
      pass.Draw(data.vtxCount, data.instanceCount);
    } else {
      pass.DrawIndexed(data.indexCount, data.instanceCount, firstIndex);
    }
  };
  if (pipeline.prepass) {
    gfx::bind_pipeline(pipeline.prepass, pass);
    draw();
  }
  gfx::bind_pipeline(pipeline.main, pass);
  draw();
}

} // namespace aurora::gx
