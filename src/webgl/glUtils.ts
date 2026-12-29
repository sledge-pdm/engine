import { TILE_SIZE, type Rect2D, type RGBA, type Size2D, type ViewportBackdropSpec, type ViewportFilterMode, type ViewportRenderSpec } from '../core';

export interface CachedProgram {
  readonly program: WebGLProgram;
  readonly uniforms: Record<string, WebGLUniformLocation | null>;
}

export type Vec4Color = readonly [number, number, number, number];

export interface PrecomputedViewportBackdrop {
  /** Output-ready color for empty canvas pixels (parity != 0 or no checker). */
  readonly emptyColorA: Vec4Color;
  /** Output-ready color for empty canvas pixels (parity == 0 with checker). */
  readonly emptyColorB: Vec4Color;
  /** Checker cell size for empty canvas pass (0 skips checker math). */
  readonly emptyCheckerSize: number;
  /** Whether tile blit needs backdrop compositing behind semi-transparent pixels. */
  readonly tileHasBackdrop: boolean;
  /** Premultiplied base backdrop color for tile blit. */
  readonly tileBdColorA: Vec4Color;
  /** Premultiplied checker-over-base backdrop color for tile blit. */
  readonly tileBdColorB: Vec4Color;
  /** Checker cell size for tile blit pass (0 skips checker math). */
  readonly tileCheckerSize: number;
}

export function createIdentityViewport(canvasSize: Size2D): ViewportRenderSpec {
  return {
    pixelWidth: canvasSize.width,
    pixelHeight: canvasSize.height,
    cssWidth: canvasSize.width,
    cssHeight: canvasSize.height,
    transform: [1, 0, 0, 1, 0, 0],
    filter: 'nearest',
  };
}

export function compileProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string, uniformNames: readonly string[]): CachedProgram {
  const vs = gl.createShader(gl.VERTEX_SHADER);
  if (!vs) throw new Error('WebGLTileCompositor: failed to create vertex shader');
  gl.shaderSource(vs, vsSrc);
  gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(vs);
    gl.deleteShader(vs);
    throw new Error(`Vertex shader compile error: ${log}`);
  }

  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  if (!fs) {
    gl.deleteShader(vs);
    throw new Error('WebGLTileCompositor: failed to create fragment shader');
  }
  gl.shaderSource(fs, fsSrc);
  gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(fs);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error(`Fragment shader compile error: ${log}`);
  }

  const program = gl.createProgram();
  if (!program) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error('WebGLTileCompositor: failed to create shader program');
  }
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`Shader program link error: ${log}`);
  }

  const uniforms: Record<string, WebGLUniformLocation | null> = {};
  for (const name of uniformNames) {
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  return { program, uniforms };
}

export function setGlTextureFilter(gl: WebGL2RenderingContext, filter: ViewportFilterMode): void {
  if (filter === 'mipmap') {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  } else if (filter === 'linear') {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  } else {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  }
}

export function createMipmappedTileTexture(gl: WebGL2RenderingContext, width: number, height: number): WebGLTexture {
  const tex = gl.createTexture();
  if (!tex) throw new Error('WebGLTileCompositor: failed to create composite tile texture');
  const levels = Math.floor(Math.log2(Math.max(1, width, height))) + 1;
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texStorage2D(gl.TEXTURE_2D, levels, gl.RGBA8, width, height);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

export function createSingleLevelTileTexture(gl: WebGL2RenderingContext, format: 'rgba8' | 'r8'): WebGLTexture {
  const tex = gl.createTexture();
  if (!tex) throw new Error(`WebGLTileCompositor: failed to create ${format} tile texture`);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texStorage2D(gl.TEXTURE_2D, 1, format === 'rgba8' ? gl.RGBA8 : gl.R8, TILE_SIZE, TILE_SIZE);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

export function computeVisibleCanvasRectFromTransform(
  transform: readonly [number, number, number, number, number, number],
  cssW: number,
  cssH: number,
  canvasW: number,
  canvasH: number
): Rect2D | undefined {
  const [a, b, c, d, e, f] = transform;
  const det = a * d - b * c;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return undefined;

  const invDet = 1 / det;
  const ia = d * invDet;
  const ib = -b * invDet;
  const ic = -c * invDet;
  const id = a * invDet;
  const ie = (c * f - d * e) * invDet;
  const if_ = (b * e - a * f) * invDet;

  const corners: ReadonlyArray<readonly [number, number]> = [
    [0, 0],
    [cssW, 0],
    [0, cssH],
    [cssW, cssH],
  ];

  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const [vx, vy] of corners) {
    const cx = ia * vx + ic * vy + ie;
    const cy = ib * vx + id * vy + if_;
    if (!Number.isFinite(cx) || !Number.isFinite(cy)) return undefined;
    if (cx < minX) minX = cx;
    if (cy < minY) minY = cy;
    if (cx > maxX) maxX = cx;
    if (cy > maxY) maxY = cy;
  }

  const x0 = Math.max(0, Math.floor(minX));
  const y0 = Math.max(0, Math.floor(minY));
  const x1 = Math.min(canvasW, Math.ceil(maxX));
  const y1 = Math.min(canvasH, Math.ceil(maxY));
  if (x1 <= x0 || y1 <= y0) return undefined;
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

export function intersectRects(a: Rect2D | undefined, b: Rect2D | undefined): Rect2D | undefined {
  if (!a) return undefined;
  if (!b) return a;
  const x0 = Math.max(a.x, b.x);
  const y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.width, b.x + b.width);
  const y1 = Math.min(a.y + a.height, b.y + b.height);
  if (x1 <= x0 || y1 <= y0) return undefined;
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

function rgbaToPremul(rgba: RGBA): Vec4Color {
  const a = rgba[3] / 255;
  return [(rgba[0] / 255) * a, (rgba[1] / 255) * a, (rgba[2] / 255) * a, a];
}

function compositeOverPremul(src: Vec4Color, dst: Vec4Color): Vec4Color {
  const invA = 1 - src[3];
  return [clamp01(src[0] + dst[0] * invA), clamp01(src[1] + dst[1] * invA), clamp01(src[2] + dst[2] * invA), clamp01(src[3] + dst[3] * invA)];
}

function toOutputColor(premul: Vec4Color, premultiplyOutput: boolean): Vec4Color {
  if (premultiplyOutput) return premul;
  const a = premul[3];
  if (a <= 0) return [0, 0, 0, 0];
  return [clamp01(premul[0] / a), clamp01(premul[1] / a), clamp01(premul[2] / a), a];
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

const ZERO_COLOR: Vec4Color = [0, 0, 0, 0];

export function computeViewportBackdropColors(
  sceneBackground: RGBA,
  backdrop: ViewportBackdropSpec | undefined,
  premultiplyOutput: boolean
): PrecomputedViewportBackdrop {
  const bgPremul = rgbaToPremul(sceneBackground);
  const bgOpaque = sceneBackground[3] >= 255;

  if (!backdrop) {
    const emptyCol = toOutputColor(bgPremul, premultiplyOutput);
    return {
      emptyColorA: emptyCol,
      emptyColorB: emptyCol,
      emptyCheckerSize: 0,
      tileHasBackdrop: false,
      tileBdColorA: ZERO_COLOR,
      tileBdColorB: ZERO_COLOR,
      tileCheckerSize: 0,
    };
  }

  const bdBasePremul = rgbaToPremul(backdrop.baseColor);
  const checkerEnabled = backdrop.checkerSize > 0 && backdrop.checkerColor[3] > 0;
  const bdCheckerPremul = checkerEnabled ? compositeOverPremul(rgbaToPremul(backdrop.checkerColor), bdBasePremul) : bdBasePremul;

  const emptyColorA = toOutputColor(compositeOverPremul(bgPremul, bdBasePremul), premultiplyOutput);
  const emptyColorB = !bgOpaque && checkerEnabled ? toOutputColor(compositeOverPremul(bgPremul, bdCheckerPremul), premultiplyOutput) : emptyColorA;

  return {
    emptyColorA,
    emptyColorB,
    emptyCheckerSize: !bgOpaque && checkerEnabled ? backdrop.checkerSize : 0,
    tileHasBackdrop: !bgOpaque,
    tileBdColorA: bdBasePremul,
    tileBdColorB: bdCheckerPremul,
    tileCheckerSize: !bgOpaque && checkerEnabled ? backdrop.checkerSize : 0,
  };
}
