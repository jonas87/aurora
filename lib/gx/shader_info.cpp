#include "shader_info.hpp"

#include "../gfx/recording.hpp"
#include "views.hpp"

#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

#include <tracy/Tracy.hpp>

namespace aurora::gx {
namespace {
constexpr Module Log{"aurora::gx"};

bool is_alpha_bump_channel(GXChannelID id) { return id == GX_ALPHA_BUMP || id == GX_ALPHA_BUMPN; }

Light normalize_light_dir(Light light) {
  const double x = light.dir[0];
  const double y = light.dir[1];
  const double z = light.dir[2];
  const double len = std::sqrt(x * x + y * y + z * z);
  if (!std::isfinite(len)) {
    light.dir = {0.f, 0.f, 0.f};
  } else if (len > 0.0) {
    light.dir = {static_cast<float>(x / len), static_cast<float>(y / len), static_cast<float>(z / len)};
  }
  return light;
}

Vec4<float> texture_size_bias(const gfx::TextureBind& tex) {
  auto width = static_cast<float>(tex.texObj.width());
  auto height = static_cast<float>(tex.texObj.height());
  float vpBias = 0.f;
  if (tex.ref && tex.ref->hasArbitraryMips) {
    const float viewportScale =
        std::min(g_gxState.renderViewport.width / std::max(g_gxState.logicalViewport.width, 1.f),
                 g_gxState.renderViewport.height / std::max(g_gxState.logicalViewport.height, 1.f));
    const float replacementScale = static_cast<float>(tex.ref->size.width) / std::max(width, 1.f);
    vpBias = std::log2(viewportScale / std::max(replacementScale, 0.001f));
  }
  return {width, height, tex.texObj.lod_bias() + vpBias, 0.0f};
}

void color_arg_reg_info(GXTevColorArg arg, const TevStage& stage, ShaderInfo& info) {
  switch (arg) {
  case GX_CC_CPREV:
  case GX_CC_APREV:
    if (!info.writesTevReg.test(GX_TEVPREV)) {
      info.loadsTevReg.set(GX_TEVPREV);
    }
    break;
  case GX_CC_C0:
  case GX_CC_A0:
    if (!info.writesTevReg.test(GX_TEVREG0)) {
      info.loadsTevReg.set(GX_TEVREG0);
    }
    break;
  case GX_CC_C1:
  case GX_CC_A1:
    if (!info.writesTevReg.test(GX_TEVREG1)) {
      info.loadsTevReg.set(GX_TEVREG1);
    }
    break;
  case GX_CC_C2:
  case GX_CC_A2:
    if (!info.writesTevReg.test(GX_TEVREG2)) {
      info.loadsTevReg.set(GX_TEVREG2);
    }
    break;
  case GX_CC_TEXC:
  case GX_CC_TEXA:
    if (stage.texMapId != GX_TEXMAP_NULL) {
      CHECK(stage.texCoordId != GX_TEXCOORD_NULL, "tex coord not bound");
      info.sampledTexCoords.set(stage.texCoordId);
      info.sampledTextures.set(stage.texMapId);
    }
    break;
  case GX_CC_RASC:
  case GX_CC_RASA:
    if (stage.channelId != GX_COLOR_NULL && stage.channelId != GX_COLOR_ZERO &&
        !is_alpha_bump_channel(stage.channelId)) {
      info.sampledColorChannels.set(color_channel(stage.channelId));
    }
    break;
  case GX_CC_KONST:
    switch (stage.kcSel) {
    case GX_TEV_KCSEL_K0:
    case GX_TEV_KCSEL_K0_R:
    case GX_TEV_KCSEL_K0_G:
    case GX_TEV_KCSEL_K0_B:
    case GX_TEV_KCSEL_K0_A:
      info.sampledKColors.set(0);
      break;
    case GX_TEV_KCSEL_K1:
    case GX_TEV_KCSEL_K1_R:
    case GX_TEV_KCSEL_K1_G:
    case GX_TEV_KCSEL_K1_B:
    case GX_TEV_KCSEL_K1_A:
      info.sampledKColors.set(1);
      break;
    case GX_TEV_KCSEL_K2:
    case GX_TEV_KCSEL_K2_R:
    case GX_TEV_KCSEL_K2_G:
    case GX_TEV_KCSEL_K2_B:
    case GX_TEV_KCSEL_K2_A:
      info.sampledKColors.set(2);
      break;
    case GX_TEV_KCSEL_K3:
    case GX_TEV_KCSEL_K3_R:
    case GX_TEV_KCSEL_K3_G:
    case GX_TEV_KCSEL_K3_B:
    case GX_TEV_KCSEL_K3_A:
      info.sampledKColors.set(3);
      break;
    default:
      break;
    }
    break;
  default:
    break;
  }
}

void alpha_arg_reg_info(GXTevAlphaArg arg, const TevStage& stage, ShaderInfo& info) {
  switch (arg) {
  case GX_CA_APREV:
    if (!info.writesTevReg.test(GX_TEVPREV)) {
      info.loadsTevReg.set(GX_TEVPREV);
    }
    break;
  case GX_CA_A0:
    if (!info.writesTevReg.test(GX_TEVREG0)) {
      info.loadsTevReg.set(GX_TEVREG0);
    }
    break;
  case GX_CA_A1:
    if (!info.writesTevReg.test(GX_TEVREG1)) {
      info.loadsTevReg.set(GX_TEVREG1);
    }
    break;
  case GX_CA_A2:
    if (!info.writesTevReg.test(GX_TEVREG2)) {
      info.loadsTevReg.set(GX_TEVREG2);
    }
    break;
  case GX_CA_TEXA:
    if (stage.texMapId != GX_TEXMAP_NULL) {
      CHECK(stage.texCoordId != GX_TEXCOORD_NULL, "tex coord not bound");
      info.sampledTexCoords.set(stage.texCoordId);
      info.sampledTextures.set(stage.texMapId);
    }
    break;
  case GX_CA_RASA:
    if (stage.channelId != GX_COLOR_NULL && stage.channelId != GX_COLOR_ZERO &&
        !is_alpha_bump_channel(stage.channelId)) {
      info.sampledColorChannels.set(color_channel(stage.channelId));
    }
    break;
  case GX_CA_KONST:
    switch (stage.kaSel) {
    case GX_TEV_KASEL_K0_R:
    case GX_TEV_KASEL_K0_G:
    case GX_TEV_KASEL_K0_B:
    case GX_TEV_KASEL_K0_A:
      info.sampledKColors.set(0);
      break;
    case GX_TEV_KASEL_K1_R:
    case GX_TEV_KASEL_K1_G:
    case GX_TEV_KASEL_K1_B:
    case GX_TEV_KASEL_K1_A:
      info.sampledKColors.set(1);
      break;
    case GX_TEV_KASEL_K2_R:
    case GX_TEV_KASEL_K2_G:
    case GX_TEV_KASEL_K2_B:
    case GX_TEV_KASEL_K2_A:
      info.sampledKColors.set(2);
      break;
    case GX_TEV_KASEL_K3_R:
    case GX_TEV_KASEL_K3_G:
    case GX_TEV_KASEL_K3_B:
    case GX_TEV_KASEL_K3_A:
      info.sampledKColors.set(3);
      break;
    default:
      break;
    }
    break;
  default:
    break;
  }
}

f32 tex_offset(GXTexOffset offs) noexcept {
  switch (offs) {
  default:
  case GX_TO_ZERO:
    return 0.f;
  case GX_TO_SIXTEENTH:
    return 1.f / 16.f;
  case GX_TO_EIGHTH:
    return 1.f / 8.f;
  case GX_TO_FOURTH:
    return 1.f / 4.f;
  case GX_TO_HALF:
    return 1.f / 2.f;
  case GX_TO_ONE:
    return 1.f;
  }
}

u32 point_texcoord_mask() noexcept {
  u32 mask = 0;
  for (int i = 0; i < MaxTexCoord; ++i) {
    if (g_gxState.texCoordScales[i].pointOffset) {
      mask |= 1 << i;
    }
  }
  return mask;
}

u32 line_texcoord_mask() noexcept {
  u32 mask = 0;
  for (int i = 0; i < MaxTexCoord; ++i) {
    if (g_gxState.texCoordScales[i].lineOffset) {
      mask |= 1 << i;
    }
  }
  return mask;
}
} // namespace

ShaderInfo build_shader_info(const ShaderConfig& config) noexcept {
  ZoneScoped;

  ShaderInfo info{
      // render/logical viewport size, proj
      .uniformSize = 8 + 8 + 64,
  };

  if (config.coplanar) {
    info.uniformSize += sizeof(Vec4<float>); // coplanar_plane
    info.uniformSize += sizeof(Vec4<float>); // coplanar_depth
    info.coplanar = true;
  }
  if (config.depthRange) {
    info.uniformSize += sizeof(Vec4<float>); // depth_range
    info.depthRange = true;
  }
  if (config.lineMode != 0) {
    info.uniformSize += 4 + 4 + 4 + 4; // line_width, line_aspect_y, line_tex_offset, line_texcoord_mask
    info.lineMode = config.lineMode;
  }

  for (int attr = 0; attr < config.attrs.size(); attr++) {
    const auto attrType = config.attrs[attr].attrType;
    if ((attr == GX_VA_PNMTXIDX || (attr >= GX_VA_TEX0MTXIDX && attr <= GX_VA_TEX7MTXIDX)) && attrType == GX_DIRECT) {
      info.indexAttr.set(attr);
    } else if (attrType == GX_INDEX8 || attrType == GX_INDEX16) {
      info.indexAttr.set(attr);
    }
  }

  for (int i = 0; i < config.tevStageCount; ++i) {
    const auto& stage = config.tevStages[i];
    // Color pass
    color_arg_reg_info(stage.colorPass.a, stage, info);
    color_arg_reg_info(stage.colorPass.b, stage, info);
    color_arg_reg_info(stage.colorPass.c, stage, info);
    color_arg_reg_info(stage.colorPass.d, stage, info);
    info.writesTevReg.set(stage.colorOp.outReg);

    // Alpha pass
    alpha_arg_reg_info(stage.alphaPass.a, stage, info);
    alpha_arg_reg_info(stage.alphaPass.b, stage, info);
    alpha_arg_reg_info(stage.alphaPass.c, stage, info);
    alpha_arg_reg_info(stage.alphaPass.d, stage, info);
    if (!info.writesTevReg.test(stage.alphaOp.outReg)) {
      // If we're writing alpha to a register that's not been
      // written to in the shader, load from uniform buffer
      info.loadsTevReg.set(stage.alphaOp.outReg);
      info.writesTevReg.set(stage.alphaOp.outReg);
    }
  }
  for (int i = 0; i < config.tevStageCount; ++i) {
    const auto& stage = config.tevStages[i];
    // Skip if not enabled
    if (stage.indTexStage >= config.numIndStages) {
      continue;
    }
    const bool usesIndStage = stage.indTexMtxId != GX_ITM_OFF || is_alpha_bump_channel(stage.channelId);
    const bool usesTevTexCoord = stage.indTexMtxId != GX_ITM_OFF || stage.indTexWrapS != GX_ITW_OFF ||
                                 stage.indTexWrapT != GX_ITW_OFF || stage.indTexAddPrev;
    if (usesTevTexCoord && stage.texCoordId != GX_TEXCOORD_NULL) {
      info.sampledTexCoords.set(stage.texCoordId);
    }
    if (usesTevTexCoord && stage.texMapId != GX_TEXMAP_NULL &&
        (stage.indTexMtxId != GX_ITM_OFF || stage.indTexAddPrev)) {
      info.sampledTextures.set(stage.texMapId);
    }
    if (!usesIndStage) {
      continue;
    }
    info.usedIndStages.set(stage.indTexStage);
    const auto& indStage = config.indStages[stage.indTexStage];
    info.sampledTextures.set(indStage.texMapId);
    info.sampledTexCoords.set(indStage.texCoordId);
    info.sampledIndTextures.set(indStage.texMapId);
    // Track which indirect matrix is used
    if (stage.indTexMtxId >= GX_ITM_0 && stage.indTexMtxId <= GX_ITM_2) {
      info.usedIndTexMtxs.set(stage.indTexMtxId - GX_ITM_0);
    } else if (stage.indTexMtxId >= GX_ITM_S0 && stage.indTexMtxId <= GX_ITM_S2) {
      info.usedIndTexMtxs.set(stage.indTexMtxId - GX_ITM_S0);
    } else if (stage.indTexMtxId >= GX_ITM_T0 && stage.indTexMtxId <= GX_ITM_T2) {
      info.usedIndTexMtxs.set(stage.indTexMtxId - GX_ITM_T0);
    }
  }

  // Emboss bump needs its source texcoord generated and a light enabled
  for (int i = 0; i < info.sampledTexCoords.size(); ++i) {
    if (!info.sampledTexCoords.test(i)) {
      continue;
    }
    const auto& tcg = config.tcgs[i];
    if (tcg.type >= GX_TG_BUMP0 && tcg.type <= GX_TG_BUMP7) {
      info.sampledTexCoords.set(tcg.embossSrc);
      info.lightingEnabled = true;
    }
  }

  // A vertex without NBT normals reads the binormal and tangent the transform unit kept from the
  // last vertex that had them.
  const auto& normal = config.attrs[GX_VA_NRM];
  if (normal.attrType == GX_NONE || normal.cnt != 9) {
    for (int i = 0; i < info.sampledTexCoords.size(); ++i) {
      if (!info.sampledTexCoords.test(i)) {
        continue;
      }
      const auto& tcg = config.tcgs[i];
      if ((tcg.type >= GX_TG_BUMP0 && tcg.type <= GX_TG_BUMP7) || tcg.src == GX_TG_BINRM || tcg.src == GX_TG_TANGENT) {
        info.latchedNbt = true;
      }
    }
  }
  if (info.latchedNbt) {
    info.uniformSize += 2 * sizeof(Vec4<float>); // latched_tangent, latched_binrm
  }

  // Texgens can consume a color channel even when TEV never reads it directly.
  // Include these channels before calculating lighting and uniform requirements.
  for (int i = 0; i < info.sampledTexCoords.size(); ++i) {
    if (!info.sampledTexCoords.test(i)) {
      continue;
    }
    const auto& tcg = config.tcgs[i];
    if (tcg.type >= GX_TG_BUMP0 && tcg.type <= GX_TG_BUMP7) {
      continue;
    }
    if (tcg.src == GX_TG_COLOR0) {
      info.sampledColorChannels.set(0);
    } else if (tcg.src == GX_TG_COLOR1) {
      info.sampledColorChannels.set(1);
    }
  }

  info.uniformSize += info.loadsTevReg.count() * sizeof(Vec4<float>);
  for (int i = 0; i < info.sampledColorChannels.size(); ++i) {
    if (info.sampledColorChannels.test(i)) {
      const auto& cc = config.colorChannels[i];
      const auto& cca = config.colorChannels[i + GX_ALPHA0];
      if (cc.lightingEnabled || cca.lightingEnabled) {
        info.lightingEnabled = true;
      }
    }
  }
  if (info.lightingEnabled) {
    // Lights + light state for all channels
    info.uniformSize += 16 + sizeof(Light) * GX::MaxLights;
  }
  for (int i = 0; i < info.sampledColorChannels.size(); ++i) {
    if (info.sampledColorChannels.test(i)) {
      const auto& cc = config.colorChannels[i];
      if (cc.lightingEnabled && cc.ambSrc == GX_SRC_REG) {
        info.uniformSize += sizeof(Vec4<float>);
      }
      if (cc.matSrc == GX_SRC_REG) {
        info.uniformSize += sizeof(Vec4<float>);
      }
      const auto& cca = config.colorChannels[i + GX_ALPHA0];
      if (cca.lightingEnabled && cca.ambSrc == GX_SRC_REG) {
        info.uniformSize += sizeof(Vec4<float>);
      }
      if (cca.matSrc == GX_SRC_REG) {
        info.uniformSize += sizeof(Vec4<float>);
      }
    }
  }
  info.uniformSize += info.sampledKColors.count() * sizeof(Vec4<float>);
  for (int i = 0; i < info.sampledTexCoords.size(); ++i) {
    if (!info.sampledTexCoords.test(i)) {
      continue;
    }
    const auto& tcg = config.tcgs[i];
    if (tcg.postMtx != GX_PTIDENTITY) {
      u32 postMtxIdx = (tcg.postMtx - GX_PTTEXMTX0) / 3;
      info.usesPTTexMtx.set(postMtxIdx);
    }
  }
  info.uniformSize += sizeof(Mat3x4<float>) * info.usesPTTexMtx.count();

  // The matrix block (ShaderInfo::compactMatrices): the slots of matrix memory that the sampled texture coordinates
  // read, or all of it when a vertex names its matrices.
  info.compactMatrices = config.lineMode == 0 && config.attrs[GX_VA_PNMTXIDX].attrType == GX_NONE;
  std::bitset<MaxPnMtx + MaxTexMtx + 1> slots;
  for (int i = 0; i < info.sampledTexCoords.size() && info.compactMatrices; ++i) {
    const auto& tcg = config.tcgs[i];
    if (!info.sampledTexCoords.test(i) || (tcg.type != GX_TG_MTX2x4 && tcg.type != GX_TG_MTX3x4)) {
      continue;
    }
    // A matrix index in the vertex selects any texture matrix (the shader tests it before the identity).
    if (info.indexAttr.test(GX_VA_TEX0MTXIDX + i)) {
      info.compactMatrices = false;
      break;
    }
    if (tcg.mtx == GX_IDENTITY) {
      continue;
    }
    // A matrix of three rows from its first row (a texture matrix ID); rows past matrix memory read as zero.
    for (u32 row = tcg.mtx; row < tcg.mtx + 3; ++row) {
      if (row / 3 < slots.size()) {
        slots.set(row / 3);
      }
    }
  }
  if (info.compactMatrices) {
    for (u32 slot = 0; slot < slots.size(); ++slot) {
      if (slots.test(slot)) {
        info.matrixSlots[info.matrixSlotCount++] = static_cast<u8>(slot);
      }
    }
    // The current position matrix, the slots and the current normal matrix.
    info.uniformSize += sizeof(Mat3x4<float>) * (info.matrixSlotCount + 2);
  } else {
    // 10 position matrices, 10 texture matrices and the identity of matrix memory's rows 60 to 62,
    // then 10 normal matrices and an identity.
    info.uniformSize += sizeof(Mat3x4<float>) * 32;
  }
  if (config.fogType != GX_FOG_NONE) {
    info.usesFog = true;
    info.uniformSize += sizeof(Fog);
  }
  info.uniformSize += MaxTexCoord * sizeof(Vec4<float>);
  if (info.usedIndTexMtxs.any()) {
    info.uniformSize += MaxIndTexMtxs * sizeof(Mat2x4<float>);
  }
  info.uniformSize += info.sampledTextures.count() * sizeof(Vec4<float>);
  info.uniformSize = gfx::align_uniform(info.uniformSize);
  if (info.uniformSize > MaxUniformSize) {
    Log.fatal("Uniform size exceeds maximum: {} > {}", info.uniformSize, MaxUniformSize);
  }
  return info;
}

static bool stage_samples_texture(const TevStage& stage) noexcept {
  if (stage.texMapId == GX_TEXMAP_NULL) {
    return false;
  }
  const auto isTexColor = [](GXTevColorArg arg) { return arg == GX_CC_TEXC || arg == GX_CC_TEXA; };
  const auto& c = stage.colorPass;
  const auto& a = stage.alphaPass;
  return isTexColor(c.a) || isTexColor(c.b) || isTexColor(c.c) || isTexColor(c.d) || a.a == GX_CA_TEXA ||
         a.b == GX_CA_TEXA || a.c == GX_CA_TEXA || a.d == GX_CA_TEXA;
}

static std::string describe_texturing(const ShaderConfig& config, u32 numTexGens) {
  std::string out = fmt::format("numTexGens {} numTevStages {} numIndStages {}", numTexGens, config.tevStageCount,
                                config.numIndStages);
  for (u32 i = 0; i < config.tevStageCount; ++i) {
    const auto& st = config.tevStages[i];
    out += fmt::format("\n  tev{}: texCoord {} texMap {} channel {} color {} {} {} {} alpha {} {} {} {} | indStage {} "
                       "indMtx {} wrap {} {} addPrev {}",
                       i, underlying(st.texCoordId), underlying(st.texMapId), underlying(st.channelId),
                       underlying(st.colorPass.a), underlying(st.colorPass.b), underlying(st.colorPass.c),
                       underlying(st.colorPass.d), underlying(st.alphaPass.a), underlying(st.alphaPass.b),
                       underlying(st.alphaPass.c), underlying(st.alphaPass.d), underlying(st.indTexStage),
                       underlying(st.indTexMtxId), underlying(st.indTexWrapS), underlying(st.indTexWrapT),
                       st.indTexAddPrev);
  }
  for (u32 i = 0; i < config.numIndStages; ++i) {
    const auto& ind = config.indStages[i];
    out += fmt::format("\n  ind{}: texCoord {} texMap {}", i, underlying(ind.texCoordId), underlying(ind.texMapId));
  }
  return out;
}

void validate_shader_config(const ShaderConfig& config, const ShaderInfo& info, u32 numTexGens) noexcept {
  for (u32 i = 0; i < info.sampledTexCoords.size(); ++i) {
    if (!info.sampledTexCoords.test(i)) {
      continue;
    }
    const auto& tcg = config.tcgs[i];
    if (tcg.src == GX_MAX_TEXGENSRC && !(tcg.type >= GX_TG_BUMP0 && tcg.type <= GX_TG_BUMP7)) {
      UNLIKELY FATAL("GX: a stage reads texcoord {}, but no texgen makes it (undefined on console). Usually a "
                     "TEV or indirect stage is still set from an earlier draw.\n{}",
                     i, describe_texturing(config, numTexGens));
    }
    // An emboss texgen offsets an earlier texture coordinate (its emboss source) and reads no
    // vertex attribute; its source row, which GXSetTexCoordGen2 leaves at the first texture
    // coordinate's, is unused.
    const bool emboss = tcg.type >= GX_TG_BUMP0 && tcg.type <= GX_TG_BUMP7;
    if (!emboss && tcg.src >= GX_TG_TEX0 && tcg.src <= GX_TG_TEX7) {
      const auto attr = static_cast<GXAttr>(GX_VA_TEX0 + (tcg.src - GX_TG_TEX0));
      if (config.attrs[attr].attrType == GX_NONE) {
        UNLIKELY FATAL("GX: texgen {} reads vertex attribute TEX{}, but the vertex descriptor does not have it "
                       "(undefined on console). Usually the texgen or the TEV stage is still set from an "
                       "earlier draw.\n{}",
                       i, static_cast<int>(tcg.src - GX_TG_TEX0), describe_texturing(config, numTexGens));
      }
    }
  }
  for (u32 i = 0; i < config.tevStageCount; ++i) {
    const auto& stage = config.tevStages[i];
    if (stage.indTexMtxId != GX_ITM_OFF && stage.indTexStage >= config.numIndStages &&
        stage_samples_texture(stage)) {
      static std::atomic<u32> sReported{0};
      if (sReported.fetch_add(1, std::memory_order_relaxed) < 8) {
        Log.warn("GX: TEV stage {} uses indirect stage {}, but only {} indirect stages are enabled (undefined on "
                 "console, drawn without the indirect offset). Usually the TEV stage is still set from an earlier "
                 "draw.\n{}",
                 i, underlying(stage.indTexStage), config.numIndStages, describe_texturing(config, numTexGens));
      }
    }
  }
}

// ZFreeze: the latched co-planar plane (depth over normalised device x and y) taken to the depth
// the fragment stage writes, over the render target's pixel coordinates: the viewport's mapping of
// x and y to pixels (y down) and of depth to its range, as the rasteriser applies them. The
// hardware gives each pixel of a co-planar primitive the plane's depth at that pixel, so every
// co-planar primitive covering a pixel has the same depth there; evaluating this plane at the
// fragment's position gives them the same bits, where the rasterised depth of each primitive
// rounds on its own vertices.
static Vec4<float> coplanar_window_plane(const Vec4<float>& plane) noexcept {
  const auto& vp = g_gxState.renderViewport;
  const double width = std::max(static_cast<double>(vp.width), 1.0);
  const double height = std::max(static_cast<double>(vp.height), 1.0);
  // A depth range outside [0, 1] is applied in the fragment stage over the whole range.
  const bool outside = gfx::depth_range_outside(vp);
  const double minDepth = outside ? 0.0 : UseReversedZ ? 1.0 - vp.zfar : vp.znear;
  const double maxDepth = outside ? 1.0 : UseReversedZ ? 1.0 - vp.znear : vp.zfar;
  const double range = maxDepth - minDepth;
  const double a = plane[0];
  const double b = plane[1];
  const double c = plane[2];
  // x_ndc = 2 * (x - left) / width - 1 and y_ndc = 1 - 2 * (y - top) / height.
  const double dx = range * a * 2.0 / width;
  const double dy = -range * b * 2.0 / height;
  const double base = minDepth + range * (c - a * (1.0 + 2.0 * vp.left / width) + b * (1.0 + 2.0 * vp.top / height));
  return Vec4{static_cast<float>(dx), static_cast<float>(dy), static_cast<float>(base), 0.f};
}

// Where a uniform block holds what a view's copy replaces, from the block's start.
struct UniformLayout {
  static constexpr size_t None = SIZE_MAX;
  // The co-planar plane and its window plane, None without.
  size_t coplanar = None;
  size_t projection = 0;
  // A line's width or a point's size, None for other draws.
  size_t lineWidth = None;
  // The post-transform texture matrices onto the frame's picture (GXSetTexMtxViewPicture), pictureCount of them: each
  // one's index and place. A draw samples through at most one post-transform matrix for each texture coordinate.
  struct Picture {
    u32 index = 0;
    size_t offset = 0;
  };
  std::array<Picture, MaxTexCoord> pictures{};
  u32 pictureCount = 0;
};

static UniformLayout fill_uniform(ByteBuffer& buf, const ShaderInfo& info) noexcept {
  buf.reserve_extra(info.uniformSize);
  const size_t start = buf.size();
  UniformLayout layout;

  buf.append<f32>(g_gxState.renderViewport.width);
  buf.append<f32>(g_gxState.renderViewport.height);
  buf.append<f32>(g_gxState.logicalViewport.width);
  buf.append<f32>(g_gxState.logicalViewport.height);
  if (info.coplanar) {
    layout.coplanar = buf.size() - start;
    buf.append(g_gxState.coplanarPlane);
    buf.append(coplanar_window_plane(g_gxState.coplanarPlane));
  }
  if (info.depthRange) {
    const auto& vp = g_gxState.renderViewport;
    buf.append(Vec4{vp.znear, vp.zfar - vp.znear, 0.f, 0.f});
  }
  if (info.latchedNbt) {
    buf.append(g_gxState.latchedTangent);
    buf.append(g_gxState.latchedBinormal);
  }
  if (info.lineMode != 0) {
    layout.lineWidth = buf.size() - start;
    if (info.lineMode == 3) { // GX_POINTS
      buf.append<f32>(static_cast<f32>(g_gxState.pointSize) / 6.f);
      buf.append<f32>(1.0f);
      buf.append<f32>(tex_offset(g_gxState.pointTexOffset));
      buf.append<u32>(point_texcoord_mask());
    } else { // GX_LINES / GX_LINESTRIP
      buf.append<f32>(static_cast<f32>(g_gxState.lineWidth) / 6.f);
      buf.append<f32>(g_gxState.lineHalfAspect ? 0.5f : 1.f);
      buf.append<f32>(tex_offset(g_gxState.lineTexOffset));
      buf.append<u32>(line_texcoord_mask());
    }
  }
  layout.projection = buf.size() - start;
  buf.append(uploaded_projection());

  // Matrix memory's rows 60 to 62: the identity GXInit loads there (see the shader's postex_mtx).
  const Mat3x4<float> identity{
      Vec4{1.f, 0.f, 0.f, 0.f},
      Vec4{0.f, 1.f, 0.f, 0.f},
      Vec4{0.f, 0.f, 1.f, 0.f},
  };
  if (info.compactMatrices) {
    // A slot of matrix memory: a position matrix, a texture matrix or the identity, as the full block holds them
    // (an index past the identity reads it, as the shader's array access does).
    const auto slotMatrix = [&](u32 slot) -> const Mat3x4<float>& {
      if (slot < MaxPnMtx) {
        return g_gxState.pnMtx[slot].pos;
      }
      if (slot < MaxPnMtx + MaxTexMtx) {
        return g_gxState.texMtxs[slot - MaxPnMtx];
      }
      return identity;
    };
    const u32 current = g_gxState.currentPnMtx;
    buf.append(slotMatrix(current));
    for (u32 i = 0; i < info.matrixSlotCount; ++i) {
      buf.append(slotMatrix(info.matrixSlots[i]));
    }
    buf.append(current < MaxPnMtx ? g_gxState.pnMtx[current].nrm : identity);
  } else {
    for (int i = 0; i < MaxPnMtx; i++) {
      buf.append(g_gxState.pnMtx[i].pos);
    }
    for (int i = 0; i < MaxTexMtx; i++) {
      buf.append(g_gxState.texMtxs[i]);
    }
    buf.append(identity);
    for (int i = 0; i < MaxPnMtx; i++) {
      buf.append(g_gxState.pnMtx[i].nrm);
    }
    buf.append(identity);
  }

  for (int i = 0; i < info.loadsTevReg.size(); ++i) {
    if (info.loadsTevReg.test(i)) {
      buf.append(g_gxState.colorRegs[i]);
    }
  }
  if (info.lightingEnabled) {
    // Lights
    static_assert(sizeof(g_gxState.lights) == 80 * GX::MaxLights);
    for (const auto& light : g_gxState.lights) {
      buf.append(normalize_light_dir(light));
    }
    // Light state for all channels
    for (int i = 0; i < 4; ++i) {
      buf.append<u32>(g_gxState.colorChannelState[i].lightMask.to_ulong());
    }
  }
  for (int i = 0; i < info.sampledColorChannels.size(); ++i) {
    if (!info.sampledColorChannels.test(i)) {
      continue;
    }
    const auto& ccc = g_gxState.colorChannelConfig[i];
    const auto& ccs = g_gxState.colorChannelState[i];
    if (ccc.lightingEnabled && ccc.ambSrc == GX_SRC_REG) {
      buf.append(ccs.ambColor);
    }
    if (ccc.matSrc == GX_SRC_REG) {
      buf.append(ccs.matColor);
    }
    const auto& ccca = g_gxState.colorChannelConfig[i + GX_ALPHA0];
    const auto& ccsa = g_gxState.colorChannelState[i + GX_ALPHA0];
    if (ccca.lightingEnabled && ccca.ambSrc == GX_SRC_REG) {
      buf.append(ccsa.ambColor);
    }
    if (ccca.matSrc == GX_SRC_REG) {
      buf.append(ccsa.matColor);
    }
  }
  for (int i = 0; i < info.sampledKColors.size(); ++i) {
    if (info.sampledKColors.test(i)) {
      buf.append(g_gxState.kcolors[i]);
    }
  }
  for (int i = 0; i < info.usesPTTexMtx.size(); ++i) {
    if (info.usesPTTexMtx.test(i)) {
      if (g_gxState.viewPictures[i][0] != 0.f && layout.pictureCount < layout.pictures.size()) {
        layout.pictures[layout.pictureCount++] = {static_cast<u32>(i), buf.size() - start};
      }
      buf.append(g_gxState.ptTexMtxs[i]);
    }
  }
  if (info.usesFog) {
    const auto& state = g_gxState.fog;
    const float logicalWidth = std::max(g_gxState.logicalViewport.width, 1.f);
    const float renderWidth = std::max(g_gxState.renderViewport.width, 1.f);
    Fog fog{
        .color = state.color,
        .a = state.a,
        .b = state.b,
        .c = state.c,
        .rangeCenter = ((static_cast<float>(state.rangeCenter) - g_gxState.logicalViewport.left) / logicalWidth) * 2.f -
                       1.f + (g_gxState.renderViewport.left / renderWidth) * 2.f,
    };
    for (u32 i = 0; i < state.rangeK.size(); ++i) {
      const u32 source = (i & ~1u) | (1u - (i & 1u));
      fog.rangeK[i / 4][i % 4] = static_cast<float>(state.rangeK[source]) / 64.f;
    }
    fog.rangeK[2][2] = fog.rangeK[2][1];
    fog.rangeK[2][3] = fog.rangeK[2][1];
    buf.append(fog);
  }
  for (const auto& scale : g_gxState.texCoordScales) {
    buf.append(Vec4{static_cast<f32>(scale.scaleS) + 1.0f, static_cast<f32>(scale.scaleT) + 1.0f, 0.0f, 0.0f});
  }
  if (info.usedIndTexMtxs.any()) {
    for (u32 i = 0; i < MaxIndTexMtxs; ++i) {
      const auto& mtx = g_gxState.indTexMtxs[i];
      buf.append(Vec4{mtx.mtx.m0.x, mtx.mtx.m0.y, mtx.mtx.m1.x, mtx.mtx.m1.y});
      buf.append(Vec4{mtx.mtx.m2.x, mtx.mtx.m2.y, std::exp2f(mtx.scaleExp), 0.0f});
    }
  }
  for (int i = 0; i < info.sampledTextures.size(); ++i) {
    if (!info.sampledTextures.test(i)) {
      continue;
    }
    buf.append(texture_size_bias(get_texture(static_cast<GXTexMapID>(i))));
  }
  return layout;
}

// In a frame with views (views.hpp), a draw through the camera or on the plane gets a copy of its uniform block for
// each view, each at the next aligned offset after the one before, with the view's projection, for a co-planar draw
// the plane as the view sees it, and the matrices onto the frame's picture onto the view's. The copies are made from
// the block as filled aside (build_uniform), since the frame's uniform buffer is mapped GPU memory, slow to read back.
// Returns the distance from one block to the next, 0 without copies.
static u32 build_view_uniforms(ByteBuffer& target, gfx::Range range, const UniformLayout& layout,
                               const ByteBuffer& block) noexcept {
  const auto& frameViews = views::current();
  const auto kind = views::draw_kind();
  const auto uploaded = uploaded_projection();
  if (kind == GX_AURORA_VIEW_SCENE) {
    views::note_scene_projection(uploaded);
  }
  if (kind == GX_AURORA_VIEW_SCREEN && (!frameViews.screen || g_gxState.viewDepth == 0.f)) {
    return 0;
  }
  u32 stride = 0;
  for (u32 view = 0; view < frameViews.count; ++view) {
    size_t begin = 0;
    if (gfx::begin_uniform(begin) == nullptr) {
      return 0;
    }
    auto* copy = target.append_uninitialized(block.size());
    std::memcpy(copy, block.data(), block.size());
    if (view == 0) {
      stride = static_cast<u32>(begin - range.offset);
    }
    const auto projection = views::projection(kind, view, uploaded);
    std::memcpy(copy + layout.projection, &projection, sizeof(projection));
    if (layout.lineWidth != UniformLayout::None) {
      float width = 0.f;
      std::memcpy(&width, block.data() + layout.lineWidth, sizeof(width));
      width *= views::width_scale(kind, view, uploaded);
      std::memcpy(copy + layout.lineWidth, &width, sizeof(width));
    }
    if (layout.coplanar != UniformLayout::None) {
      const auto& plane = g_gxState.coplanarViewPlanes[view];
      const auto window = coplanar_window_plane(plane);
      std::memcpy(copy + layout.coplanar, &plane, sizeof(plane));
      std::memcpy(copy + layout.coplanar + sizeof(plane), &window, sizeof(window));
    }
    for (u32 i = 0; i < layout.pictureCount; ++i) {
      const auto& picture = layout.pictures[i];
      Mat3x4<float> matrix;
      if (views::picture_matrix(view, g_gxState.viewPictures[picture.index], matrix)) {
        std::memcpy(copy + picture.offset, &matrix, sizeof(matrix));
      }
    }
  }
  return stride;
}

gfx::Range build_uniform(const ShaderInfo& info, u32& viewStride) noexcept {
  ZoneScoped;
  viewStride = 0;
  size_t begin = 0;
  ByteBuffer* target = gfx::begin_uniform(begin);
  if (target == nullptr) {
    return {};
  }
  if (views::current().count == 0) {
    // Written straight into the frame's uniform buffer.
    fill_uniform(*target, info);
    return gfx::end_uniform(begin, *target);
  }
  // With views the block is filled aside, then copied in as the flat frame's and for each view (build_view_uniforms).
  static ByteBuffer block;
  block.clear();
  const auto layout = fill_uniform(block, info);
  auto* flat = target->append_uninitialized(block.size());
  std::memcpy(flat, block.data(), block.size());
  const auto range = gfx::end_uniform(begin, *target);
  viewStride = build_view_uniforms(*target, range, layout, block);
  return range;
}
} // namespace aurora::gx
