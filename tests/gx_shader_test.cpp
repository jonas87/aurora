#include <gtest/gtest.h>

#include "gx/gx.hpp"

#include <string>

namespace aurora::gx {
namespace {

// A bump pass as games build it: indirect stage 0 reads map 1 at coordinate 0. TEV stage 0 turns
// the indirect value into an offset through the dynamic S matrix along coordinate 1 and samples
// nothing (its map ordered with GX_TEX_DISABLE, which decodes as no map), stage 1 adds the offset
// through the dynamic T matrix along coordinate 2, and stage 2 adds its own coordinate 3 and
// samples map 3 there.
ShaderConfig bump_config() {
  ShaderConfig config;
  config.attrs[GX_VA_POS] = AttrConfig{
      .attrType = GX_DIRECT,
      .cnt = 3,
      .compType = GX_F32,
      .offset = 0,
      .stride = 0,
      .frac = 0,
      .le = false,
  };
  config.vtxStride = 12;
  for (u32 i = 0; i < 4; ++i) {
    config.tcgs[i].type = GX_TG_MTX2x4;
    config.tcgs[i].src = GX_TG_POS;
  }
  config.numIndStages = 1;
  config.indStages[0] = {GX_TEXCOORD0, GX_TEXMAP1, GX_ITS_1, GX_ITS_1};
  config.tevStageCount = 3;

  auto& offsetS = config.tevStages[0];
  offsetS.texCoordId = GX_TEXCOORD1;
  offsetS.indTexBiasSel = GX_ITB_ST;
  offsetS.indTexMtxId = GX_ITM_S0;
  offsetS.indTexWrapS = GX_ITW_0;
  offsetS.indTexWrapT = GX_ITW_0;

  auto& offsetT = config.tevStages[1];
  offsetT.texCoordId = GX_TEXCOORD2;
  offsetT.indTexBiasSel = GX_ITB_ST;
  offsetT.indTexMtxId = GX_ITM_T0;
  offsetT.indTexWrapS = GX_ITW_0;
  offsetT.indTexWrapT = GX_ITW_0;
  offsetT.indTexAddPrev = true;

  auto& lookup = config.tevStages[2];
  lookup.texCoordId = GX_TEXCOORD3;
  lookup.texMapId = GX_TEXMAP3;
  lookup.indTexAddPrev = true;
  lookup.colorPass.d = GX_CC_TEXC;
  return config;
}

TEST(GxShader, DynamicMatrixStagesWithoutALookupOffsetTheNextStagesCoordinate) {
  const auto source = build_shader_source(bump_config(), DstAlphaMode::None);

  // The S offset along coordinate 1 starts the coordinate, the T offset along coordinate 2 adds to
  // it, and the sampling stage adds its own coordinate and samples map 3 at the sum.
  EXPECT_NE(source.find("t_TexCoord = vec2f(0.0, 0.0) + (tex1_uv * ubuf.texcoord_scale[1].xy * ind0_coord.x"),
            std::string::npos)
      << source;
  EXPECT_NE(source.find("t_TexCoord += vec2f(0.0, 0.0) + (tex2_uv * ubuf.texcoord_scale[2].xy * ind1_coord.y"),
            std::string::npos)
      << source;
  EXPECT_NE(source.find("t_TexCoord += ind2_texel;"), std::string::npos) << source;
  EXPECT_NE(source.find("var ind2_uv = t_TexCoord / ubuf.tex3_size_bias.xy;"), std::string::npos) << source;
}

} // namespace
} // namespace aurora::gx
