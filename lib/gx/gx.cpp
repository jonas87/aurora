#include "gx.hpp"

#include "pipeline.hpp"
#include "texture.hpp"
#include "../dolphin/vi/vi_internal.hpp"
#include "../webgpu/gpu.hpp"
#include "../internal.hpp"
#include "../window.hpp"
#include "../gfx/resources.hpp"
#include "../gfx/recording.hpp"
#include "../gfx/hash.hpp"
#include "../gfx/resource_cache.hpp"
#include "../gfx/texture.hpp"
#include "gx_fmt.hpp"

#include <absl/container/flat_hash_map.h>
#include <tracy/Tracy.hpp>

#include <atomic>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <utility>

static aurora::Module Log("aurora::gx");

namespace aurora::gx {
using webgpu::g_device;
using webgpu::g_graphicsConfig;

GXState g_gxState{};
wgpu::BindGroup g_emptyTextureBindGroup;

namespace {
wgpu::Sampler sEmptySampler;
wgpu::Texture sEmptyTexture;
wgpu::TextureView sEmptyTextureView;
wgpu::BindGroupLayout sTextureBindGroupLayout;
wgpu::PipelineLayout sPipelineLayout;

// The sampler each texture slot took last (build_bind_groups, on the FIFO thread): a slot's sampling settings rarely
// change from one bind group to the next, so a comparison of the descriptor's settings skips the sampler cache's
// hash, lock and lookup (gfx::sampler_handle). The cache owns the samplers until shutdown, which clears these.
struct SlotSampler {
  wgpu::SamplerDescriptor descriptor{};
  WGPUSampler sampler = nullptr;
};
std::array<SlotSampler, MaxTextures> sSlotSamplers;

WGPUSampler slot_sampler(u32 slot, const wgpu::SamplerDescriptor& descriptor) noexcept {
  // The settings, as the cache's hash takes them: from the address modes to the anisotropy, past the chain and the
  // label before them and the padding after, whose bytes a descriptor built by value leaves undefined.
  constexpr size_t offset = offsetof(wgpu::SamplerDescriptor, addressModeU);
  constexpr size_t size =
      offsetof(wgpu::SamplerDescriptor, maxAnisotropy) + sizeof(wgpu::SamplerDescriptor::maxAnisotropy) - offset;
  auto& last = sSlotSamplers[slot];
  if (last.sampler == nullptr || std::memcmp(reinterpret_cast<const u8*>(&last.descriptor) + offset,
                                             reinterpret_cast<const u8*>(&descriptor) + offset, size) != 0) {
    last.descriptor = descriptor;
    last.sampler = gfx::sampler_handle(descriptor);
  }
  return last.sampler;
}

std::atomic<int> sPendingViewportPolicy{-1};

template <typename T>
T round_away_from_zero(float value) noexcept {
  return static_cast<T>(value < 0.0f ? std::floor(value) : std::ceil(value));
}

std::pair<f32, f32> polygon_offset_for_cull_mode(GXCullMode cullMode) noexcept {
  if (cullMode == GX_CULL_FRONT) {
    return {g_gxState.backOffset, g_gxState.backScale};
  }
  return {g_gxState.frontOffset, g_gxState.frontScale};
}

wgpu::BlendFactor to_blend_factor(GXBlendFactor fac, bool isDst) {
  switch (fac) {
    DEFAULT_FATAL("invalid blend factor {}", underlying(fac));
  case GX_BL_ZERO:
    return wgpu::BlendFactor::Zero;
  case GX_BL_ONE:
    return wgpu::BlendFactor::One;
  case GX_BL_SRCCLR: // + GX_BL_DSTCLR
    if (isDst) {
      return wgpu::BlendFactor::Src;
    } else {
      return wgpu::BlendFactor::Dst;
    }
  case GX_BL_INVSRCCLR: // + GX_BL_INVDSTCLR
    if (isDst) {
      return wgpu::BlendFactor::OneMinusSrc;
    } else {
      return wgpu::BlendFactor::OneMinusDst;
    }
  case GX_BL_SRCALPHA:
    return wgpu::BlendFactor::SrcAlpha;
  case GX_BL_INVSRCALPHA:
    return wgpu::BlendFactor::OneMinusSrcAlpha;
  case GX_BL_DSTALPHA:
    return wgpu::BlendFactor::DstAlpha;
  case GX_BL_INVDSTALPHA:
    return wgpu::BlendFactor::OneMinusDstAlpha;
  }
}

wgpu::CompareFunction to_compare_function(GXCompare func) {
  switch (func) {
    DEFAULT_FATAL("invalid depth fn {}", underlying(func));
  case GX_NEVER:
    return wgpu::CompareFunction::Never;
  case GX_LESS:
    return UseReversedZ ? wgpu::CompareFunction::Greater : wgpu::CompareFunction::Less;
  case GX_EQUAL:
    return wgpu::CompareFunction::Equal;
  case GX_LEQUAL:
    return UseReversedZ ? wgpu::CompareFunction::GreaterEqual : wgpu::CompareFunction::LessEqual;
  case GX_GREATER:
    return UseReversedZ ? wgpu::CompareFunction::Less : wgpu::CompareFunction::Greater;
  case GX_NEQUAL:
    return wgpu::CompareFunction::NotEqual;
  case GX_GEQUAL:
    return UseReversedZ ? wgpu::CompareFunction::LessEqual : wgpu::CompareFunction::GreaterEqual;
  case GX_ALWAYS:
    return wgpu::CompareFunction::Always;
  }
}

wgpu::BlendState to_blend_state(GXBlendMode mode, GXBlendFactor srcFac, GXBlendFactor dstFac, GXLogicOp op,
                                u32 dstAlpha, bool dualSource) {
  wgpu::BlendComponent colorBlendComponent;
  switch (mode) {
    DEFAULT_FATAL("unsupported blend mode {}", underlying(mode));
  case GX_BM_NONE:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = wgpu::BlendFactor::One,
        .dstFactor = wgpu::BlendFactor::Zero,
    };
    break;
  case GX_BM_BLEND:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = to_blend_factor(srcFac, false),
        .dstFactor = to_blend_factor(dstFac, true),
    };
    break;
  case GX_BM_SUBTRACT:
    colorBlendComponent = {
        .operation = wgpu::BlendOperation::ReverseSubtract,
        .srcFactor = wgpu::BlendFactor::One,
        .dstFactor = wgpu::BlendFactor::One,
    };
    break;
  case GX_BM_LOGIC:
    switch (op) {
      DEFAULT_FATAL("unsupported logic op {}", underlying(op));
    case GX_LO_CLEAR:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::Zero,
          .dstFactor = wgpu::BlendFactor::Zero,
      };
      break;
    case GX_LO_COPY:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::One,
          .dstFactor = wgpu::BlendFactor::Zero,
      };
      break;
    case GX_LO_NOOP:
      colorBlendComponent = {
          .operation = wgpu::BlendOperation::Add,
          .srcFactor = wgpu::BlendFactor::Zero,
          .dstFactor = wgpu::BlendFactor::One,
      };
      break;
    }
    break;
  }
  if (dualSource) {
    const auto remap = [](wgpu::BlendFactor factor) {
      if (factor == wgpu::BlendFactor::SrcAlpha) {
        return wgpu::BlendFactor::Src1Alpha;
      }
      if (factor == wgpu::BlendFactor::OneMinusSrcAlpha) {
        return wgpu::BlendFactor::OneMinusSrc1Alpha;
      }
      return factor;
    };
    colorBlendComponent.srcFactor = remap(colorBlendComponent.srcFactor);
    colorBlendComponent.dstFactor = remap(colorBlendComponent.dstFactor);
  }
  wgpu::BlendComponent alphaBlendComponent;
  if (dstAlpha != UINT32_MAX) {
    alphaBlendComponent = wgpu::BlendComponent{
        .operation = wgpu::BlendOperation::Add,
        .srcFactor = wgpu::BlendFactor::Constant,
        .dstFactor = wgpu::BlendFactor::Zero,
    };
  } else {
    alphaBlendComponent = colorBlendComponent;
  }
  return {
      .color = colorBlendComponent,
      .alpha = alphaBlendComponent,
  };
}

wgpu::ColorWriteMask to_write_mask(bool colorUpdate, bool alphaUpdate) {
  wgpu::ColorWriteMask writeMask = wgpu::ColorWriteMask::None;
  if (colorUpdate) {
    writeMask |= wgpu::ColorWriteMask::Red | wgpu::ColorWriteMask::Green | wgpu::ColorWriteMask::Blue;
  }
  if (alphaUpdate) {
    writeMask |= wgpu::ColorWriteMask::Alpha;
  }
  return writeMask;
}

wgpu::PrimitiveState to_primitive_state(GXCullMode gx_cullMode) {
  auto cullMode = wgpu::CullMode::None;
  switch (gx_cullMode) {
    DEFAULT_FATAL("unsupported cull mode {}", underlying(gx_cullMode));
  case GX_CULL_FRONT:
    cullMode = wgpu::CullMode::Front;
    break;
  case GX_CULL_BACK:
    cullMode = wgpu::CullMode::Back;
    break;
  case GX_CULL_NONE:
    break;
  case GX_CULL_ALL:
    // Culled triangles are not drawn (the command processor latches their depth plane instead);
    // the pipeline needs no cull state for them.
    break;
  }
  return {
      .topology = wgpu::PrimitiveTopology::TriangleList,
      .stripIndexFormat = wgpu::IndexFormat::Undefined,
      .frontFace = wgpu::FrontFace::CW,
      .cullMode = cullMode,
  };
}
} // namespace

void set_viewport_policy(AuroraViewportPolicy policy) noexcept {
  sPendingViewportPolicy.store(policy, std::memory_order_release);
}

void update() noexcept {
  if (const int pending = sPendingViewportPolicy.exchange(-1, std::memory_order_acq_rel); pending != -1) {
    const auto policy = static_cast<AuroraViewportPolicy>(pending);
    g_gxState.viewportPolicy = policy;
    window::set_frame_buffer_aspect_fit(policy == AURORA_VIEWPORT_FIT);
  }
}

Vec2<uint32_t> logical_fb_size() noexcept {
  if (!gfx::is_offscreen()) {
    return vi::configured_fb_size();
  }
  const auto logicalSize = gfx::offscreen_logical_size();
  return logicalSize.x != 0 ? logicalSize : gfx::get_render_target_size();
}

namespace {
// The logical frame's size and that of the render target it maps onto. An offscreen framebuffer at the EFB's scale
// maps with the EFB's sizes, not its own rounded ones.
bool logical_mapping(Vec2<uint32_t>& logicalSize, Vec2<uint32_t>& targetSize) noexcept {
  const auto efbSize = gfx::offscreen_efb_size();
  const bool efbScaled = efbSize.x != 0;
  logicalSize = efbScaled ? vi::configured_fb_size() : logical_fb_size();
  targetSize = efbScaled ? efbSize : gfx::get_render_target_size();
  return logicalSize.x != 0 && logicalSize.y != 0 && targetSize.x != 0 && targetSize.y != 0;
}

// A logical coordinate in render target pixels: the coordinate times the target's size over the logical frame's.
// An edge of the logical frame lands exactly on the target's; through a float scale (the target's size over the
// logical frame's, inexact for most sizes) the frame's far edge falls short of the target's, and the rasteriser leaves
// the target's last pixel column or row undrawn.
double map_logical(double value, uint32_t targetSize, uint32_t logicalSize) noexcept {
  return value * static_cast<double>(targetSize) / static_cast<double>(logicalSize);
}
} // namespace

bool logical_scale(float& scaleX, float& scaleY) noexcept {
  Vec2<uint32_t> logicalSize;
  Vec2<uint32_t> targetSize;
  if (!logical_mapping(logicalSize, targetSize)) {
    return false;
  }
  scaleX = static_cast<float>(targetSize.x) / static_cast<float>(logicalSize.x);
  scaleY = static_cast<float>(targetSize.y) / static_cast<float>(logicalSize.y);
  return true;
}

gfx::Viewport map_logical_viewport(const gfx::Viewport& logicalViewport) noexcept {
  if (g_gxState.viewportPolicy == AURORA_VIEWPORT_NATIVE) {
    return logicalViewport;
  }

  Vec2<uint32_t> logicalSize;
  Vec2<uint32_t> targetSize;
  if (!logical_mapping(logicalSize, targetSize)) {
    return logicalViewport;
  }
  // The edges map, and the size follows from them.
  const double left = map_logical(logicalViewport.left, targetSize.x, logicalSize.x);
  const double top = map_logical(logicalViewport.top, targetSize.y, logicalSize.y);
  const double right =
      map_logical(static_cast<double>(logicalViewport.left) + static_cast<double>(logicalViewport.width), targetSize.x,
                  logicalSize.x);
  const double bottom =
      map_logical(static_cast<double>(logicalViewport.top) + static_cast<double>(logicalViewport.height), targetSize.y,
                  logicalSize.y);
  return {
      .left = static_cast<float>(left),
      .top = static_cast<float>(top),
      .width = static_cast<float>(right - left),
      .height = static_cast<float>(bottom - top),
      .znear = logicalViewport.znear,
      .zfar = logicalViewport.zfar,
  };
}

gfx::ClipRect map_logical_scissor(const gfx::ClipRect& logicalScissor) noexcept {
  if (g_gxState.viewportPolicy == AURORA_VIEWPORT_NATIVE) {
    return logicalScissor;
  }

  Vec2<uint32_t> logicalSize;
  Vec2<uint32_t> mappedSize;
  if (!logical_mapping(logicalSize, mappedSize)) {
    return logicalScissor;
  }
  const auto [targetWidth, targetHeight] = gfx::get_render_target_size();

  const double left = map_logical(logicalScissor.x, mappedSize.x, logicalSize.x);
  const double top = map_logical(logicalScissor.y, mappedSize.y, logicalSize.y);
  const double right =
      map_logical(static_cast<double>(logicalScissor.x) + logicalScissor.width, mappedSize.x, logicalSize.x);
  const double bottom =
      map_logical(static_cast<double>(logicalScissor.y) + logicalScissor.height, mappedSize.y, logicalSize.y);

  // The box holds the pixels whose centres its edges enclose, as the rasteriser draws for a viewport with the same
  // edges, so that a copy takes exactly the pixels such a viewport drew and boxes that share an edge share no pixel.
  // Where an edge falls inside a pixel (320 of an 848-wide frame on 1280 pixels is 483.02), rounding outward took a
  // pixel column the viewport had left undrawn, and a clamped texture of the copy spread it along its edge.
  const auto pixelEdge = [](double edge) { return static_cast<int32_t>(std::ceil(edge - 0.5)); };
  const auto mappedLeft = std::clamp(pixelEdge(left), 0, static_cast<int32_t>(targetWidth));
  const auto mappedTop = std::clamp(pixelEdge(top), 0, static_cast<int32_t>(targetHeight));
  const auto mappedRight = std::clamp(pixelEdge(right), mappedLeft, static_cast<int32_t>(targetWidth));
  const auto mappedBottom = std::clamp(pixelEdge(bottom), mappedTop, static_cast<int32_t>(targetHeight));

  return {
      .x = mappedLeft,
      .y = mappedTop,
      .width = mappedRight - mappedLeft,
      .height = mappedBottom - mappedTop,
  };
}

void set_logical_viewport(const gfx::Viewport& viewport) noexcept {
  if (viewport.left != g_gxState.logicalViewport.left || viewport.width != g_gxState.logicalViewport.width ||
      viewport.height != g_gxState.logicalViewport.height) {
    g_gxState.dirty |= DirtyUniform;
  }
  g_gxState.logicalViewport = viewport;
  set_render_viewport(map_logical_viewport(viewport));
}

void set_screen_viewport(const gfx::Viewport& viewport) noexcept {
  g_gxState.screenViewport = viewport;
  auto efbViewport = viewport;
  efbViewport.left -= static_cast<float>(g_gxState.scissorBoxOffset.x);
  efbViewport.top -= static_cast<float>(g_gxState.scissorBoxOffset.y);
  set_logical_viewport(efbViewport);
}

void set_render_viewport(const gfx::Viewport& viewport) noexcept {
  // The whole viewport: the co-planar depth plane (coplanar_window_plane) also reads its top and
  // depth range.
  if (viewport != g_gxState.renderViewport) {
    g_gxState.dirty |= DirtyUniform;
  }
  // A depth range past [0, 1] is applied in the fragment stage, a choice the pipeline makes
  // (ShaderConfig::depthRange): the pipeline is chosen again when a range crosses the bounds.
  if (gfx::depth_range_outside(viewport) != gfx::depth_range_outside(g_gxState.renderViewport)) {
    g_gxState.dirty |= DirtyPipeline;
  }
  g_gxState.renderViewport = viewport;
  gfx::set_viewport(viewport);
}

void set_logical_scissor(const gfx::ClipRect& scissor) noexcept {
  g_gxState.logicalScissor = scissor;
  set_render_scissor(map_logical_scissor(g_gxState.logicalScissor));
}

void set_render_scissor(const gfx::ClipRect& scissor) noexcept {
  g_gxState.renderScissor = scissor;
  gfx::set_scissor(scissor);
}

const gfx::TextureBind& get_texture(GXTexMapID id) noexcept { return g_gxState.textures[static_cast<size_t>(id)]; }

wgpu::RenderPipeline build_pipeline(const PipelineConfig& config, const gfx::RenderTargetLayout& layout,
                                    const PipelineOptions& options, ArrayRef<wgpu::VertexBufferLayout> vtxBuffers,
                                    wgpu::ShaderModule shader, const char* label) noexcept {
  ZoneScoped;
  const float depthBias = (UseReversedZ ? -1.0f : 1.0f) * std::bit_cast<float>(config.polygonOffsetBits);
  const float depthBiasSlopeScale = (UseReversedZ ? -1.0f : 1.0f) * std::bit_cast<float>(config.polygonOffsetScaleBits);
  const float depthBiasClamp = webgpu::g_hasCoreFeatures ? std::bit_cast<float>(config.polygonOffsetClampBits) : 0.0f;
  const bool writesDepth = config.depthCompare && options.depthUpdate;
  const wgpu::DepthStencilState depthStencil{
      .format = layout.depthStencilFormat,
      .depthWriteEnabled = writesDepth,
      .depthCompare = config.depthCompare ? to_compare_function(config.depthFunc) : wgpu::CompareFunction::Always,
      .depthBias = round_away_from_zero<int32_t>(depthBias),
      .depthBiasSlopeScale = depthBiasSlopeScale,
      .depthBiasClamp = depthBiasClamp,
  };
  const auto blendState = to_blend_state(config.blendMode, config.blendFacSrc, config.blendFacDst, config.blendOp,
                                         config.dstAlpha, options.dstAlphaMode == DstAlphaMode::DualSource);
  std::array<wgpu::ColorTargetState, gfx::MaxColorAttachments> colorTargets{};
  for (uint32_t i = 0; i < layout.colorAttachmentCount; ++i) {
    colorTargets[i] = {
        .format = layout.colorAttachments[i].format,
        .writeMask = layout.colorAttachments[i].semantic == gfx::ColorAttachmentSemantic::Normal && writesDepth
                         ? wgpu::ColorWriteMask::All
                         : wgpu::ColorWriteMask::None,
    };
  }
  colorTargets[gfx::SceneColorAttachmentIndex].blend = &blendState;
  colorTargets[gfx::SceneColorAttachmentIndex].writeMask = to_write_mask(options.colorUpdate, options.alphaUpdate);
  const wgpu::FragmentState fragmentState{
      .module = shader,
      .entryPoint = "fs_main",
      .targetCount = layout.colorAttachmentCount,
      .targets = colorTargets.data(),
  };
  const wgpu::RenderPipelineDescriptor descriptor{
      .label = label,
      .layout = sPipelineLayout,
      .vertex =
          {
              .module = shader,
              .entryPoint = "vs_main",
              .bufferCount = static_cast<uint32_t>(vtxBuffers.size()),
              .buffers = vtxBuffers.data(),
          },
      .primitive = to_primitive_state(config.cullMode),
      .depthStencil = layout.depthStencilFormat != wgpu::TextureFormat::Undefined ? &depthStencil : nullptr,
      .multisample = wgpu::MultisampleState{.count = layout.sampleCount},
      .fragment = &fragmentState,
  };
  return g_device.CreateRenderPipeline(&descriptor);
}

// The constant selectors keep what an earlier draw left in them. A stage that takes no constant does not read them, so
// they are cleared: the same shader then has one key.
static void clear_unused_constants(TevStage& stage) {
  const auto& color = stage.colorPass;
  const auto& alpha = stage.alphaPass;
  if (color.a != GX_CC_KONST && color.b != GX_CC_KONST && color.c != GX_CC_KONST && color.d != GX_CC_KONST) {
    stage.kcSel = GX_TEV_KCSEL_1;
  }
  if (alpha.a != GX_CA_KONST && alpha.b != GX_CA_KONST && alpha.c != GX_CA_KONST && alpha.d != GX_CA_KONST) {
    stage.kaSel = GX_TEV_KASEL_1;
  }
}

// The color channels (0 and 1, each with its alpha channel) that a stage or a texture coordinate reads.
static std::array<bool, 2> read_color_channels(const ShaderConfig& config) {
  std::array<bool, 2> read{};
  const auto is_raster_color = [](GXTevColorArg arg) { return arg == GX_CC_RASC || arg == GX_CC_RASA; };
  for (u32 i = 0; i < config.tevStageCount; ++i) {
    const auto& stage = config.tevStages[i];
    const auto& color = stage.colorPass;
    const auto& alpha = stage.alphaPass;
    if (!is_raster_color(color.a) && !is_raster_color(color.b) && !is_raster_color(color.c) &&
        !is_raster_color(color.d) && alpha.a != GX_CA_RASA && alpha.b != GX_CA_RASA && alpha.c != GX_CA_RASA &&
        alpha.d != GX_CA_RASA) {
      continue;
    }
    switch (stage.channelId) {
    case GX_COLOR0:
    case GX_ALPHA0:
    case GX_COLOR0A0:
      read[0] = true;
      break;
    case GX_COLOR1:
    case GX_ALPHA1:
    case GX_COLOR1A1:
      read[1] = true;
      break;
    default:
      break;
    }
  }
  for (const auto& tcg : config.tcgs) {
    read[0] = read[0] || tcg.src == GX_TG_COLOR0;
    read[1] = read[1] || tcg.src == GX_TG_COLOR1;
  }
  return read;
}

void populate_pipeline_config(PipelineConfig& config, GXPrimitive primitive, GXVtxFmt fmt) noexcept {
  ZoneScoped;

  const auto& vtxFmt = g_gxState.vtxFmts[fmt];
  config.shaderConfig = {};
  config.shaderConfig.fogType = g_gxState.fog.type;
  config.shaderConfig.fogRangeEnabled = g_gxState.fog.rangeEnabled;
  u8 vtxOffset = 0;
  for (int i = GX_VA_PNMTXIDX; i <= GX_VA_TEX7; ++i) {
    const auto attr = static_cast<GXAttr>(i);
    const auto type = g_gxState.vtxDesc[i];
    auto& mapping = config.shaderConfig.attrs[i];
    if (type == GX_NONE) {
      mapping = {};
      continue;
    }
    const auto& attrFmt = vtxFmt.attrs[i];
    const auto cnt = comp_cnt_count(attr, attrFmt.cnt);
    const bool nbt3 = attr == GX_VA_NRM && attrFmt.cnt == GX_NRM_NBT3;
    mapping = AttrConfig{
        .attrType = static_cast<u8>(type),
        .cnt = cnt,
        .compType = static_cast<u8>(attrFmt.type),
        .offset = vtxOffset,
        .stride = 0,
        .frac = attrFmt.frac,
        .le = false,
        .nbt3 = nbt3,
    };
    switch (type) {
    case GX_DIRECT: {
      vtxOffset += comp_type_size(attr, attrFmt.type) * cnt;
      break;
    }
    case GX_INDEX8:
      mapping.stride = g_gxState.arrays[i].stride;
      mapping.le = g_gxState.arrays[i].le;
      vtxOffset += nbt3 ? 3 : 1;
      break;
    case GX_INDEX16:
      mapping.stride = g_gxState.arrays[i].stride;
      mapping.le = g_gxState.arrays[i].le;
      vtxOffset += nbt3 ? 6 : 2;
      break;
    default:
      Log.fatal("populate_pipeline_config: Invalid vertex type {}", type);
    }
  }
  config.shaderConfig.vtxStride = vtxOffset;
  if (primitive == GX_LINES) {
    config.shaderConfig.lineMode = 1;
  } else if (primitive == GX_LINESTRIP) {
    config.shaderConfig.lineMode = 2;
  } else if (primitive == GX_POINTS) {
    config.shaderConfig.lineMode = 3;
  } else {
    config.shaderConfig.lineMode = 0;
  }
  config.shaderConfig.tevSwapTable = g_gxState.tevSwapTable;
  for (u8 i = 0; i < g_gxState.numTevStages; ++i) {
    config.shaderConfig.tevStages[i] = g_gxState.tevStages[i];
    clear_unused_constants(config.shaderConfig.tevStages[i]);
  }
  config.shaderConfig.tevStageCount = g_gxState.numTevStages;
  for (u8 i = 0; i < g_gxState.numIndStages; ++i) {
    config.shaderConfig.indStages[i] = g_gxState.indStages[i];
  }
  config.shaderConfig.numIndStages = g_gxState.numIndStages;
  for (u8 i = 0; i < g_gxState.numTexGens; ++i) {
    config.shaderConfig.tcgs[i] = g_gxState.tcgs[i];
  }
  const auto readChannels = read_color_channels(config.shaderConfig);
  for (u8 i = 0; i < MaxColorChannels; ++i) {
    const auto& cc = g_gxState.colorChannelConfig[i];
    if (!readChannels[i % GX_ALPHA0]) {
      // The shader has no code for a channel that nothing reads.
      config.shaderConfig.colorChannels[i] = {};
    } else if (cc.lightingEnabled) {
      config.shaderConfig.colorChannels[i] = cc;
    } else {
      // Only matSrc matters when lighting disabled
      config.shaderConfig.colorChannels[i] = {
          .matSrc = cc.matSrc,
      };
    }
  }
  if (g_gxState.alphaCompare) {
    config.shaderConfig.alphaCompare = g_gxState.alphaCompare;
  }
  config.shaderConfig.coplanar =
      config.shaderConfig.lineMode == 0 && g_gxState.coplanar && g_gxState.coplanarPlaneValid;
  config.shaderConfig.depthRange = gfx::depth_range_outside(g_gxState.renderViewport);
  const auto cullMode = config.shaderConfig.lineMode == 0 ? g_gxState.cullMode : GX_CULL_NONE;
  const auto [polygonOffset, polygonOffsetScale] = polygon_offset_for_cull_mode(cullMode);
  const bool hasAlpha = efb_has_alpha(g_gxState.pixelFmt);
  const bool alphaUpdate = hasAlpha && g_gxState.alphaUpdate;
  const auto blendFactor = [hasAlpha](GXBlendFactor factor) {
    if (!hasAlpha) {
      if (factor == GX_BL_DSTALPHA) {
        return GX_BL_ONE;
      }
      if (factor == GX_BL_INVDSTALPHA) {
        return GX_BL_ZERO;
      }
    }
    return factor;
  };
  config = {
      .shaderConfig = config.shaderConfig,
      .depthFunc = g_gxState.depthFunc,
      .cullMode = cullMode,
      .blendMode = g_gxState.blendMode,
      .blendFacSrc = blendFactor(g_gxState.blendFacSrc),
      .blendFacDst = blendFactor(g_gxState.blendFacDst),
      .blendOp = g_gxState.blendOp,
      .dstAlpha = alphaUpdate ? g_gxState.dstAlpha : UINT32_MAX,
      .polygonOffsetBits = std::bit_cast<uint32_t>(polygonOffset),
      .polygonOffsetScaleBits = std::bit_cast<uint32_t>(polygonOffsetScale),
      .polygonOffsetClampBits = std::bit_cast<uint32_t>(g_gxState.clamp),
      .depthCompare = g_gxState.depthCompare,
      .depthUpdate = g_gxState.depthUpdate,
      .alphaUpdate = alphaUpdate,
      .colorUpdate = g_gxState.colorUpdate,
  };
}

GXBindGroups build_bind_groups(const ShaderInfo& info) noexcept {
  ZoneScoped;

  if (!info.sampledTextures.any() && !info.sampledIndTextures.any()) {
    // Don't bother re-binding anything
    return {};
  }

  // Using C WGPU types instead of C++ wrappers to avoid destructor overhead
  std::array<WGPUBindGroupEntry, MaxTextures * 2> textureEntries{};
  // The bind group's key: its layout and each slot's view and sampler, all else in the entries being fixed, hashed in
  // place of the entries' many bytes.
  std::array<const void*, MaxTextures * 2 + 1> keyHandles{};
  for (u32 i = 0; i < MaxTextures; ++i) {
    const auto& tex = g_gxState.textures[i];
    WGPUBindGroupEntry& textureEntry = textureEntries[i * 2];
    WGPUBindGroupEntry& samplerEntry = textureEntries[i * 2 + 1];
    textureEntry.binding = i * 2;
    samplerEntry.binding = i * 2 + 1;
    if (tex && (info.sampledTextures[i] || info.sampledIndTextures[i])) {
      textureEntry.textureView = tex.ref->sampleTextureView.Get();
      samplerEntry.sampler = slot_sampler(i, tex.get_descriptor());
    } else {
      textureEntry.textureView = sEmptyTextureView.Get();
      samplerEntry.sampler = sEmptySampler.Get();
    }
    keyHandles[i * 2] = textureEntry.textureView;
    keyHandles[i * 2 + 1] = samplerEntry.sampler;
  }
  keyHandles[MaxTextures * 2] = sTextureBindGroupLayout.Get();
  const WGPUBindGroupDescriptor textureBindGroupDescriptor{
      .label = {"GX Texture Bind Group", WGPU_STRLEN},
      .layout = sTextureBindGroupLayout.Get(),
      .entryCount = textureEntries.size(),
      .entries = textureEntries.data(),
  };
  // A seed of its own keeps these keys apart from the descriptor hashes of the cache's other users.
  constexpr HashType TextureBindGroupSeed = 0x47585465787442ull;
  return {
      .textureBindGroup = gfx::bind_group_ref(textureBindGroupDescriptor,
                                              xxh3_hash_s(keyHandles.data(), sizeof(keyHandles), TextureBindGroupSeed)),
  };
}

void initialize() noexcept {
  {
    std::array<wgpu::BindGroupLayoutEntry, MaxTextures * 2> textureEntries;
    for (u32 i = 0; i < MaxTextures; ++i) {
      textureEntries[i * 2] = {
          .binding = i * 2,
          .visibility = wgpu::ShaderStage::Fragment,
          .texture =
              {
                  .sampleType = wgpu::TextureSampleType::Float,
                  .viewDimension = wgpu::TextureViewDimension::e2D,
              },
      };
      textureEntries[i * 2 + 1] = {
          .binding = i * 2 + 1,
          .visibility = wgpu::ShaderStage::Fragment,
          .sampler = {.type = wgpu::SamplerBindingType::Filtering},
      };
    }
    const wgpu::BindGroupLayoutDescriptor descriptor{
        .label = "GX Texture Bind Group Layout",
        .entryCount = textureEntries.size(),
        .entries = textureEntries.data(),
    };
    sTextureBindGroupLayout = g_device.CreateBindGroupLayout(&descriptor);
  }
  {
    constexpr wgpu::SamplerDescriptor descriptor{.label = "Empty sampler"};
    sEmptySampler = gfx::sampler_ref(descriptor);
  }
  {
    constexpr wgpu::TextureDescriptor descriptor{
        .label = "Empty texture",
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::RGBA8Unorm,
    };
    sEmptyTexture = g_device.CreateTexture(&descriptor);
    sEmptyTextureView = sEmptyTexture.CreateView();
  }
  {
    std::array<wgpu::BindGroupEntry, MaxTextures * 2> entries;
    for (u32 i = 0; i < MaxTextures; ++i) {
      entries[i * 2] = {
          .binding = i * 2,
          .textureView = sEmptyTextureView,
      };
      entries[i * 2 + 1] = {
          .binding = i * 2 + 1,
          .sampler = sEmptySampler,
      };
    }
    const wgpu::BindGroupDescriptor desc{
        .label = "GX Empty Texture Bind Group",
        .layout = sTextureBindGroupLayout,
        .entryCount = entries.size(),
        .entries = entries.data(),
    };
    g_emptyTextureBindGroup = g_device.CreateBindGroup(&desc);
  }
  {
    const std::array layouts{
        gfx::detail::resources().staticBindGroupLayout,
        gfx::detail::resources().uniformBindGroupLayout,
        sTextureBindGroupLayout,
    };
    const wgpu::PipelineLayoutDescriptor desc{
        .label = "GX Pipeline Layout",
        .bindGroupLayoutCount = layouts.size(),
        .bindGroupLayouts = layouts.data(),
        .immediateSize = sizeof(DrawImmediateData),
    };
    sPipelineLayout = g_device.CreatePipelineLayout(&desc);
  }
}

void shutdown() noexcept {
  // TODO we should probably store this all in g_state.gx instead
  sTextureBindGroupLayout = {};
  sSlotSamplers.fill({});
  for (auto& item : g_gxState.textures) {
    item.ref.reset();
  }
  g_gxState.loadedTextures.fill({});
  g_gxState.loadedTluts.fill({});
  texture::shutdown();
}
} // namespace aurora::gx
