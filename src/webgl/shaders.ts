export const QUAD_VERT_300ES = `#version 300 es
layout(location = 0) in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

export const VIEWPORT_RECT_VERT_300ES = `#version 300 es
layout(location = 0) in vec2 a_pos;
uniform vec4 u_rect;
uniform mat3 u_cam;
uniform vec2 u_vpCssSize;
uniform float u_depth;
out vec2 v_uv;
out vec2 v_canvasPos;
void main() {
  vec2 unit = a_pos * 0.5 + 0.5;
  vec2 canvasPos = u_rect.xy + unit * u_rect.zw;
  vec3 screenPos = u_cam * vec3(canvasPos, 1.0);
  vec2 ndc = vec2(
    (screenPos.x / u_vpCssSize.x) * 2.0 - 1.0,
    1.0 - (screenPos.y / u_vpCssSize.y) * 2.0
  );
  v_canvasPos = canvasPos;
  v_uv = unit;
  gl_Position = vec4(ndc, u_depth, 1.0);
}
`;

export const VIEWPORT_BACKDROP_FRAG_300ES = `#version 300 es
precision highp float;
in vec2 v_canvasPos;
out vec4 outColor;
uniform vec4 u_colorA;
uniform vec4 u_colorB;
uniform float u_checkerSize;
void main() {
  if (u_checkerSize <= 0.0) {
    outColor = u_colorA;
    return;
  }
  vec2 cell = floor(v_canvasPos / u_checkerSize);
  outColor = mod(cell.x + cell.y, 2.0) < 0.5 ? u_colorB : u_colorA;
}
`;

export const BLIT_VIEWPORT_FRAG_300ES = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec2 v_canvasPos;
out vec4 outColor;
uniform sampler2D u_src;
uniform int u_hasBackdrop;
uniform vec4 u_bdColorA;
uniform vec4 u_bdColorB;
uniform float u_checkerSize;
uniform int u_premultiply;
void main() {
  vec4 src = texture(u_src, v_uv);
  vec3 outPremul = src.rgb;
  float outA = src.a;

  if (u_hasBackdrop == 1 && outA < 1.0) {
    vec4 bdPremul = u_bdColorA;
    if (u_checkerSize > 0.0) {
      vec2 cell = floor(v_canvasPos / u_checkerSize);
      if (mod(cell.x + cell.y, 2.0) < 0.5) {
        bdPremul = u_bdColorB;
      }
    }
    float invA = 1.0 - outA;
    outPremul = outPremul + bdPremul.rgb * invA;
    outA = outA + bdPremul.a * invA;
  }

  if (u_premultiply == 1) {
    outColor = vec4(clamp(outPremul, 0.0, 1.0), clamp(outA, 0.0, 1.0));
  } else {
    vec3 straight = outA > 0.0 ? outPremul / outA : vec3(0.0);
    outColor = vec4(clamp(straight, 0.0, 1.0), clamp(outA, 0.0, 1.0));
  }
}
`;

const BLEND_FUNCTIONS_GLSL = `
vec3 blendMultiplyRGB(vec3 src, vec3 dst) { return src * dst; }
vec3 blendScreenRGB(vec3 src, vec3 dst) { return 1.0 - (1.0 - src) * (1.0 - dst); }
vec3 blendOverlayRGB(vec3 src, vec3 dst) {
  return mix(2.0 * src * dst, 1.0 - 2.0 * (1.0 - src) * (1.0 - dst), step(0.5, dst));
}
vec3 blendSoftLightRGB(vec3 src, vec3 dst) {
  return mix(
    2.0 * src * dst + src * src * (1.0 - 2.0 * dst),
    sqrt(src) * (2.0 * dst - 1.0) + 2.0 * src * (1.0 - dst),
    step(0.5, dst)
  );
}
vec3 blendHardLightRGB(vec3 src, vec3 dst) { return blendOverlayRGB(dst, src); }
vec3 blendLinearLightRGB(vec3 src, vec3 dst) { return clamp(src + 2.0 * dst - 1.0, 0.0, 1.0); }
vec3 blendVividLightRGB(vec3 src, vec3 dst) {
  vec3 result;
  for (int i = 0; i < 3; ++i) {
    if (src[i] < 0.5) {
      result[i] = src[i] <= 1e-5 ? 0.0 : clamp(1.0 - (1.0 - dst[i]) / (2.0 * src[i]), 0.0, 1.0);
    } else {
      result[i] = src[i] >= 1.0 - 1e-5 ? 1.0 : clamp(dst[i] / (2.0 * (1.0 - src[i])), 0.0, 1.0);
    }
  }
  return result;
}
vec4 applyBlend(vec4 src, vec4 dst, int mode) {
  float sa = src.a;
  float da = dst.a;
  float outA = sa + da * (1.0 - sa);
  if (outA <= 0.0) {
    return vec4(0.0);
  }
  vec3 blended = src.rgb;
  if (mode == 1) blended = blendMultiplyRGB(src.rgb, dst.rgb);
  else if (mode == 2) blended = blendScreenRGB(src.rgb, dst.rgb);
  else if (mode == 3) blended = blendOverlayRGB(src.rgb, dst.rgb);
  else if (mode == 4) blended = blendSoftLightRGB(src.rgb, dst.rgb);
  else if (mode == 5) blended = blendHardLightRGB(src.rgb, dst.rgb);
  else if (mode == 6) blended = blendLinearLightRGB(src.rgb, dst.rgb);
  else if (mode == 7) blended = blendVividLightRGB(src.rgb, dst.rgb);
  vec3 srcEff = (1.0 - da) * src.rgb + da * blended;
  vec3 outRgb = (sa * srcEff + da * (1.0 - sa) * dst.rgb) / outA;
  return vec4(clamp(outRgb, 0.0, 1.0), clamp(outA, 0.0, 1.0));
}
`;

const BLEND_BODY_GLSL = `
  if (u_hasStrokeMask == 1) {
    float m = texture(u_strokeMask, v_uv).r;
    if (u_hasStrokeClip == 1) {
      m *= texture(u_strokeClip, v_uv).r;
    }
    if (m > 0.0) {
      float t = clamp(u_strokeOpacity, 0.0, 1.0) * m;
      src = mix(src, u_strokeColor, t);
    }
  }

  if (u_hasFloating == 1) {
    if (u_hasFloatLiftMask == 1) {
      if (texture(u_floatLiftMask, v_uv).r > 0.5) {
        src = vec4(0.0);
      }
    }
    vec2 canvasPx = u_tileOrigin + gl_FragCoord.xy;
    vec2 fLocal = canvasPx - u_floatRect.xy;
    if (
      fLocal.x >= 0.0 &&
      fLocal.x < u_floatRect.z &&
      fLocal.y >= 0.0 &&
      fLocal.y < u_floatRect.w
    ) {
      vec2 fUv = fLocal / u_floatRect.zw;
      vec4 fCol = texture(u_floatTex, fUv);
      if (fCol.a > 0.0) {
        src = applyBlend(fCol, src, 0);
      }
    }
  }

  src.a *= u_opacity;
  vec4 dst = texture(u_dst, v_uv);
  vec4 blendedRes = applyBlend(src, dst, u_blendMode);
  if (u_premultiplyOut == 1) {
    blendedRes.rgb *= blendedRes.a;
  }
  outColor = blendedRes;
`;

export const BLEND_2D_FRAG_300ES = `#version 300 es
precision highp float;
precision highp sampler2D;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_src;
uniform int u_hasSrc;
uniform sampler2D u_dst;
uniform float u_opacity;
uniform int u_blendMode;
uniform int u_premultiplyOut;

uniform int u_hasStrokeMask;
uniform sampler2D u_strokeMask;
uniform vec4 u_strokeColor;
uniform float u_strokeOpacity;
uniform int u_hasStrokeClip;
uniform sampler2D u_strokeClip;

uniform int u_hasFloating;
uniform vec2 u_tileOrigin;
uniform vec4 u_floatRect;
uniform sampler2D u_floatTex;
uniform int u_hasFloatLiftMask;
uniform sampler2D u_floatLiftMask;

${BLEND_FUNCTIONS_GLSL}

void main() {
  vec4 src = u_hasSrc == 1 ? texture(u_src, v_uv) : vec4(0.0);
${BLEND_BODY_GLSL}
}
`;

export const BLEND_ARRAY_FRAG_300ES = `#version 300 es
precision highp float;
precision highp sampler2D;
precision highp sampler2DArray;
in vec2 v_uv;
out vec4 outColor;

uniform sampler2DArray u_srcArray;
uniform int u_srcLayer;
uniform int u_hasSrc;
uniform sampler2D u_dst;
uniform float u_opacity;
uniform int u_blendMode;
uniform int u_premultiplyOut;

uniform int u_hasStrokeMask;
uniform sampler2D u_strokeMask;
uniform vec4 u_strokeColor;
uniform float u_strokeOpacity;
uniform int u_hasStrokeClip;
uniform sampler2D u_strokeClip;

uniform int u_hasFloating;
uniform vec2 u_tileOrigin;
uniform vec4 u_floatRect;
uniform sampler2D u_floatTex;
uniform int u_hasFloatLiftMask;
uniform sampler2D u_floatLiftMask;

${BLEND_FUNCTIONS_GLSL}

void main() {
  vec4 src = u_hasSrc == 1 ? texture(u_srcArray, vec3(v_uv, float(u_srcLayer))) : vec4(0.0);
${BLEND_BODY_GLSL}
}
`;

export const VERTEXLESS_QUAD_VERT_300ES = `#version 300 es
out vec2 v_uv;
void main() {
  vec2 p = vec2((gl_VertexID & 1) << 2, (gl_VertexID & 2) << 1) - 1.0;
  v_uv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

export const INVERT_SHEET_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_src;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(u_src, p, 0);
  if (c.a == 0.0) {
    outColor = vec4(0.0);
    return;
  }
  outColor = vec4(1.0 - c.rgb, c.a);
}
`;

export const GRAYSCALE_SHEET_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_src;
uniform vec3 u_weights;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(u_src, p, 0);
  if (c.a == 0.0) {
    outColor = vec4(0.0);
    return;
  }
  float gray = floor(dot(c.rgb * 255.0, u_weights) + 0.5);
  outColor = vec4(vec3(gray / 255.0), c.a);
}
`;

export const BRIGHTNESS_CONTRAST_SHEET_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_src;
uniform float u_brightness;
uniform float u_contrast;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(u_src, p, 0);
  if (c.a == 0.0) {
    outColor = vec4(0.0);
    return;
  }
  vec3 rgb = floor(c.rgb * 255.0 + 0.5);
  float bOff = (u_brightness / 100.0) * 255.0;
  float cFac = 1.0 + (u_contrast / 100.0);
  vec3 adjusted = floor(clamp((rgb - 127.5) * cFac + 127.5 + bOff, 0.0, 255.0));
  outColor = vec4(adjusted / 255.0, c.a);
}
`;

export const POSTERIZE_SHEET_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_src;
uniform float u_levels;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(u_src, p, 0);
  if (c.a == 0.0) {
    outColor = vec4(0.0);
    return;
  }
  float levels = max(u_levels, 1.0);
  if (levels <= 1.0) {
    outColor = vec4(0.0, 0.0, 0.0, c.a);
    return;
  }
  float stepVal = 255.0 / (levels - 1.0);
  vec3 level = clamp(round((c.rgb * 255.0) / stepVal), 0.0, levels - 1.0);
  vec3 quantized = floor(clamp(level * stepVal, 0.0, 255.0));
  outColor = vec4(quantized / 255.0, c.a);
}
`;

export const DITHERING_ORDERED_SHEET_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_src;
uniform float u_levels;
uniform float u_strength;
const float BAYER4X4[16] = float[16](
  0.0, 8.0, 2.0, 10.0,
  12.0, 4.0, 14.0, 6.0,
  3.0, 11.0, 1.0, 9.0,
  15.0, 7.0, 13.0, 5.0
);
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(u_src, p, 0);
  if (c.a == 0.0) {
    outColor = vec4(0.0);
    return;
  }
  float levels = max(u_levels, 2.0);
  float maxLevel = levels - 1.0;
  float stepVal = 255.0 / maxLevel;
  int idx = (p.y & 3) * 4 + (p.x & 3);
  float noise = (BAYER4X4[idx] / 16.0 - 0.5) * u_strength * stepVal;
  vec3 rgb = floor(c.rgb * 255.0 + 0.5);
  vec3 lvl = clamp(round((rgb + noise) / stepVal), 0.0, maxLevel);
  vec3 q = floor(clamp(lvl * stepVal, 0.0, 255.0));
  outColor = vec4(q / 255.0, c.a);
}
`;

export const DITHERING_RANDOM_SHEET_FRAG_300ES = `#version 300 es
precision highp float;
precision highp int;
out vec4 outColor;
uniform sampler2D u_src;
uniform float u_levels;
uniform float u_strength;
uniform int u_sheetCols;
uniform vec2 u_tileOrigins[16];
float hashRand2d(int x, int y, int ch) {
  uint h = uint(x) * 374761393u + uint(y) * 668265263u + uint(ch) * 1442695041u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  h = h ^ (h >> 16u);
  return float(h & 0xffffffu) / 16777216.0;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(u_src, p, 0);
  if (c.a == 0.0) {
    outColor = vec4(0.0);
    return;
  }
  int slotX = p.x >> 8;
  int slotY = p.y >> 8;
  int slotIdx = clamp(slotY * u_sheetCols + slotX, 0, 15);
  ivec2 origin = ivec2(floor(u_tileOrigins[slotIdx] + vec2(0.5)));
  int gx = origin.x + (p.x & 255);
  int gy = origin.y + (p.y & 255);

  float levels = max(u_levels, 2.0);
  float maxLevel = levels - 1.0;
  float stepVal = 255.0 / maxLevel;
  float noiseScale = 2.0 * u_strength * stepVal;
  vec3 noise = vec3(
    (hashRand2d(gx, gy, 0) - 0.5) * noiseScale,
    (hashRand2d(gx, gy, 1) - 0.5) * noiseScale,
    (hashRand2d(gx, gy, 2) - 0.5) * noiseScale
  );
  vec3 rgb = floor(c.rgb * 255.0 + 0.5);
  vec3 lvl = clamp(round((rgb + noise) / stepVal), 0.0, maxLevel);
  vec3 q = floor(clamp(lvl * stepVal, 0.0, 255.0));
  outColor = vec4(q / 255.0, c.a);
}
`;

export const GAUSSIAN_BLUR_H_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_src;
uniform int u_radius;
uniform float u_weights[129];
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 acc = vec4(0.0);
  int baseX = p.x + u_radius;
  for (int i = -u_radius; i <= u_radius; i++) {
    acc += texelFetch(u_src, ivec2(baseX + i, p.y), 0) * u_weights[i + u_radius];
  }
  outColor = acc;
}
`;

export const GAUSSIAN_BLUR_V_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_horiz;
uniform sampler2D u_origPad;
uniform int u_radius;
uniform int u_alphaMode;
uniform ivec2 u_validSize;
uniform float u_weights[129];
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  if (p.x >= u_validSize.x || p.y >= u_validSize.y) {
    outColor = vec4(0.0);
    return;
  }
  vec4 orig = texelFetch(u_origPad, ivec2(p.x + u_radius, p.y + u_radius), 0);
  if (u_alphaMode == 0 && orig.a == 0.0) {
    outColor = vec4(0.0);
    return;
  }
  vec4 acc = vec4(0.0);
  int baseY = p.y + u_radius;
  for (int i = -u_radius; i <= u_radius; i++) {
    acc += texelFetch(u_horiz, ivec2(p.x, baseY + i), 0) * u_weights[i + u_radius];
  }
  float outA = u_alphaMode == 1 ? acc.a : orig.a;
  if (outA < 0.5 / 255.0) {
    outColor = vec4(0.0);
    return;
  }
  outColor = vec4(acc.rgb, outA);
}
`;

export const REMAP_NEIGHBORHOOD_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_src;
uniform ivec2 u_dstTileOrigin;
uniform ivec2 u_dstCanvasSize;
uniform ivec2 u_srcCanvasSize;
uniform ivec2 u_srcRegionOrigin;
uniform ivec2 u_srcRegionSize;
uniform int u_mode;
uniform ivec2 u_flipFlags;

void main() {
  ivec2 lp = ivec2(gl_FragCoord.xy);
  ivec2 gp = u_dstTileOrigin + lp;
  if (gp.x < 0 || gp.y < 0 || gp.x >= u_dstCanvasSize.x || gp.y >= u_dstCanvasSize.y) {
    outColor = vec4(0.0);
    return;
  }

  ivec2 sp;
  if (u_mode == 0) {
    sp = ivec2(
      u_flipFlags.x == 1 ? (u_srcCanvasSize.x - 1 - gp.x) : gp.x,
      u_flipFlags.y == 1 ? (u_srcCanvasSize.y - 1 - gp.y) : gp.y
    );
  } else if (u_mode == 1) {
    sp = ivec2(gp.y, u_srcCanvasSize.y - 1 - gp.x);
  } else {
    sp = ivec2(u_srcCanvasSize.x - 1 - gp.y, gp.x);
  }

  ivec2 rel = sp - u_srcRegionOrigin;
  if (rel.x < 0 || rel.y < 0 || rel.x >= u_srcRegionSize.x || rel.y >= u_srcRegionSize.y) {
    outColor = vec4(0.0);
    return;
  }
  outColor = texelFetch(u_src, rel, 0);
}
`;

export const TRANSFER_ROI_FRAG_300ES = `#version 300 es
precision highp float;
out vec4 outColor;
uniform sampler2D u_src;
uniform sampler2D u_patch;
uniform vec2 u_regionOrigin;
uniform vec2 u_canvasSize;
uniform vec2 u_patchSize;
uniform vec2 u_offset;
uniform vec2 u_scale;
uniform float u_rotate;
uniform vec2 u_flip;

void main() {
  ivec2 lp = ivec2(gl_FragCoord.xy);
  vec2 target = u_regionOrigin + vec2(lp) + vec2(0.5);
  if (target.x > u_canvasSize.x || target.y > u_canvasSize.y) {
    outColor = vec4(0.0);
    return;
  }
  vec4 dst = texelFetch(u_src, lp, 0);
  vec2 rel = target - u_offset;
  vec2 srcCenter = (u_patchSize * u_scale) * 0.5;
  vec2 centered = rel - srcCenter;
  float cosr = cos(u_rotate);
  float sinr = sin(u_rotate);
  vec2 rotated = vec2(
    centered.x * cosr + centered.y * sinr,
    -centered.x * sinr + centered.y * cosr
  ) + srcCenter;
  vec2 src = rotated / u_scale;
  if (u_flip.x > 0.5) src.x = u_patchSize.x - src.x;
  if (u_flip.y > 0.5) src.y = u_patchSize.y - src.y;
  if (src.x < 0.0 || src.y < 0.0 || src.x >= u_patchSize.x || src.y >= u_patchSize.y) {
    outColor = dst;
    return;
  }
  ivec2 patchPx = clamp(ivec2(floor(src)), ivec2(0), ivec2(u_patchSize) - ivec2(1));
  vec4 sc = texelFetch(u_patch, patchPx, 0);
  float sa = sc.a;
  if (sa <= 0.0) {
    outColor = dst;
    return;
  }
  float da = dst.a;
  float outA = sa + da * (1.0 - sa);
  vec3 outRgb = outA > 0.0 ? (sc.rgb * sa + dst.rgb * da * (1.0 - sa)) / outA : vec3(0.0);
  outColor = vec4(clamp(outRgb, 0.0, 1.0), clamp(outA, 0.0, 1.0));
}
`;
