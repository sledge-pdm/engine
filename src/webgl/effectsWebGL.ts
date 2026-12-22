import {
  applyEffectCpu,
  computeGaussianWeights,
  computeImageTransferBounds,
  isRgbaTileTransparent,
  makeTileKey,
  MAX_GAUSSIAN_BLUR_RADIUS,
  parseTileKey,
  TILE_RGBA_BYTES,
  TILE_SIZE,
  transferImageCpu,
  type EffectSpec,
  type ImageTransferParams,
  type LayerPatch,
  type Size2D,
  type SparseTileSurface,
  type TileKey,
  type TileProvider,
} from '../core';
import {
  BRIGHTNESS_CONTRAST_SHEET_FRAG_300ES,
  DITHERING_ORDERED_SHEET_FRAG_300ES,
  DITHERING_RANDOM_SHEET_FRAG_300ES,
  GAUSSIAN_BLUR_H_FRAG_300ES,
  GAUSSIAN_BLUR_V_FRAG_300ES,
  GRAYSCALE_SHEET_FRAG_300ES,
  INVERT_SHEET_FRAG_300ES,
  POSTERIZE_SHEET_FRAG_300ES,
  REMAP_NEIGHBORHOOD_FRAG_300ES,
  TRANSFER_ROI_FRAG_300ES,
  VERTEXLESS_QUAD_VERT_300ES,
} from './shaders';

export interface ApplyEffectWebGLParams {
  readonly layerId: string;
  readonly surface: SparseTileSurface;
  readonly canvasSize: Size2D;
  readonly tiles: TileProvider;
  readonly spec: EffectSpec;
}

export interface TransferImageWebGLParams {
  readonly layerId: string;
  readonly surface: SparseTileSurface;
  readonly canvasSize: Size2D;
  readonly tiles: TileProvider;
  readonly transfer: ImageTransferParams;
}

export function applyEffectWebGL(gl: WebGL2RenderingContext | null | undefined, params: ApplyEffectWebGLParams): LayerPatch {
  const { layerId, surface, canvasSize, tiles, spec } = params;
  if (!gl || gl.isContextLost()) {
    return applyEffectCpu(layerId, surface, canvasSize, tiles, spec);
  }
  if (surface.tiles.size === 0 || canvasSize.width <= 0 || canvasSize.height <= 0) {
    return { kind: 'layerPatch', layerId, tiles: new Map() };
  }

  const ctx = getOrCreateEffectContext(gl);

  switch (spec.kind) {
    case 'invert':
    case 'grayscale':
    case 'brightnessContrast':
    case 'posterize':
    case 'dithering':
      return runPointEffectSheetWebGL(ctx, layerId, surface, canvasSize, tiles, spec);
    case 'gaussianBlur':
      return runGaussianBlurWebGL(ctx, layerId, surface, canvasSize, tiles, spec.radius ?? 1, spec.alphaMode ?? 'skip');
    case 'flip':
      return runFlipOrRotateWebGL(ctx, layerId, surface, canvasSize, tiles, {
        mode: 0,
        flipX: Boolean(spec.flipX),
        flipY: Boolean(spec.flipY),
        outputSize: canvasSize,
      });
    case 'rotate90': {
      const cw = (spec.direction ?? 'cw') !== 'ccw';
      return runFlipOrRotateWebGL(ctx, layerId, surface, canvasSize, tiles, {
        mode: cw ? 1 : 2,
        flipX: false,
        flipY: false,
        outputSize: { width: canvasSize.height, height: canvasSize.width },
      });
    }
  }
}

export function transferImageWebGL(gl: WebGL2RenderingContext | null | undefined, params: TransferImageWebGLParams): LayerPatch {
  const { layerId, surface, canvasSize, tiles, transfer } = params;
  if (!gl || gl.isContextLost()) {
    return transferImageCpu(layerId, surface, canvasSize, tiles, transfer);
  }
  if (canvasSize.width <= 0 || canvasSize.height <= 0) {
    return { kind: 'layerPatch', layerId, tiles: new Map() };
  }

  const bounds = computeImageTransferBounds(transfer, canvasSize);
  if (!bounds) {
    return { kind: 'layerPatch', layerId, tiles: new Map() };
  }

  const ctx = getOrCreateEffectContext(gl);
  return runTransferRoiWebGL(ctx, layerId, surface, canvasSize, tiles, transfer, bounds);
}

const SHEET_COLS = 4;
const SHEET_ROWS = 4;
const SHEET_CAPACITY = SHEET_COLS * SHEET_ROWS;
const SHEET_PIXEL_SPAN = TILE_SIZE * SHEET_COLS;

interface CachedEffectProgram {
  readonly program: WebGLProgram;
  readonly uniforms: Record<string, WebGLUniformLocation | null>;
}

export function disposeEffectGlContext(gl: WebGL2RenderingContext): void {
  const ctx = EFFECT_CONTEXTS.get(gl);
  if (!ctx) return;
  EFFECT_CONTEXTS.delete(gl);

  const canvas = gl.canvas;
  if (ctx.onContextLost && canvas && 'removeEventListener' in canvas && typeof canvas.removeEventListener === 'function') {
    canvas.removeEventListener('webglcontextlost', ctx.onContextLost);
  }

  if (!gl.isContextLost()) {
    for (const prog of ctx.programs.values()) {
      gl.deleteProgram(prog.program);
    }
    if (ctx.sheetSrcTex) gl.deleteTexture(ctx.sheetSrcTex);
    if (ctx.sheetDstTex) gl.deleteTexture(ctx.sheetDstTex);
    if (ctx.singleTileDstTex) gl.deleteTexture(ctx.singleTileDstTex);
    if (ctx.blurPadTex) gl.deleteTexture(ctx.blurPadTex);
    if (ctx.blurHorizTex) gl.deleteTexture(ctx.blurHorizTex);
    if (ctx.remapSrcTex) gl.deleteTexture(ctx.remapSrcTex);
    if (ctx.patchTex) gl.deleteTexture(ctx.patchTex);
    gl.deleteFramebuffer(ctx.fbo);
    gl.deleteVertexArray(ctx.vao);
  }

  ctx.programs.clear();
  ctx.sheetSrcTex = undefined;
  ctx.sheetDstTex = undefined;
  ctx.sheetReadBuf = undefined;
  ctx.singleTileDstTex = undefined;
  ctx.singleTileReadBuf = undefined;
  ctx.blurPadTex = undefined;
  ctx.blurHorizTex = undefined;
  ctx.blurPadScratch = undefined;
  ctx.remapSrcTex = undefined;
  ctx.remapScratch = undefined;
  ctx.patchTex = undefined;
}

interface EffectGlContext {
  readonly gl: WebGL2RenderingContext;
  readonly vao: WebGLVertexArrayObject;
  readonly fbo: WebGLFramebuffer;
  readonly programs: Map<string, CachedEffectProgram>;
  onContextLost?: () => void;

  sheetSrcTex?: WebGLTexture;
  sheetDstTex?: WebGLTexture;
  sheetReadBuf?: Uint8Array;

  singleTileDstTex?: WebGLTexture;
  singleTileReadBuf?: Uint8Array;

  blurPadTex?: WebGLTexture;
  blurHorizTex?: WebGLTexture;
  blurAllocRadius: number;
  blurPadScratch?: Uint8Array;

  remapSrcTex?: WebGLTexture;
  remapScratch?: Uint8Array;

  patchTex?: WebGLTexture;
  patchTexW: number;
  patchTexH: number;
}

const EFFECT_CONTEXTS = new WeakMap<WebGL2RenderingContext, EffectGlContext>();

function getOrCreateEffectContext(gl: WebGL2RenderingContext): EffectGlContext {
  let ctx = EFFECT_CONTEXTS.get(gl);
  if (ctx && gl.isFramebuffer(ctx.fbo) && gl.isVertexArray(ctx.vao)) {
    return ctx;
  }
  if (ctx) {
    EFFECT_CONTEXTS.delete(gl);
  }

  const vao = gl.createVertexArray();
  const fbo = gl.createFramebuffer();
  if (!vao || !fbo) {
    throw new Error('EffectGlContext: failed to allocate WebGL2 VAO/FBO');
  }

  ctx = {
    gl,
    vao,
    fbo,
    programs: new Map<string, CachedEffectProgram>(),
    blurAllocRadius: 0,
    patchTexW: 0,
    patchTexH: 0,
  };
  EFFECT_CONTEXTS.set(gl, ctx);

  const canvas = gl.canvas;
  if (canvas && 'addEventListener' in canvas && typeof canvas.addEventListener === 'function') {
    const onContextLost = () => {
      if (EFFECT_CONTEXTS.get(gl) === ctx) {
        EFFECT_CONTEXTS.delete(gl);
      }
    };
    ctx.onContextLost = onContextLost;
    canvas.addEventListener('webglcontextlost', onContextLost, { once: true });
  }
  return ctx;
}

function getProgram(ctx: EffectGlContext, key: string, fsSrc: string, uniformNames: readonly string[]): CachedEffectProgram {
  const existing = ctx.programs.get(key);
  if (existing) return existing;

  const { gl } = ctx;
  const vs = gl.createShader(gl.VERTEX_SHADER);
  if (!vs) {
    throw new Error(`Effect VS allocation failed (${key})`);
  }
  gl.shaderSource(vs, VERTEXLESS_QUAD_VERT_300ES);
  gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(vs);
    gl.deleteShader(vs);
    throw new Error(`Effect VS compile error: ${log}`);
  }

  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  if (!fs) {
    gl.deleteShader(vs);
    throw new Error(`Effect FS allocation failed (${key})`);
  }
  gl.shaderSource(fs, fsSrc);
  gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(fs);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error(`Effect FS compile error (${key}): ${log}`);
  }

  const program = gl.createProgram();
  if (!program) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error(`Effect program allocation failed (${key})`);
  }
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`Effect link error (${key}): ${log}`);
  }

  const uniforms: Record<string, WebGLUniformLocation | null> = {};
  for (const name of uniformNames) {
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  const compiled: CachedEffectProgram = { program, uniforms };
  ctx.programs.set(key, compiled);
  return compiled;
}

function createSizedRgbaTex(gl: WebGL2RenderingContext, width: number, height: number): WebGLTexture {
  const tex = gl.createTexture();
  if (!tex) throw new Error('EffectGlContext: failed to allocate texture');
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, width, height);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

function ensureSheetBuffers(ctx: EffectGlContext): {
  srcTex: WebGLTexture;
  dstTex: WebGLTexture;
  readBuf: Uint8Array;
} {
  if (!ctx.sheetSrcTex) ctx.sheetSrcTex = createSizedRgbaTex(ctx.gl, SHEET_PIXEL_SPAN, SHEET_PIXEL_SPAN);
  if (!ctx.sheetDstTex) ctx.sheetDstTex = createSizedRgbaTex(ctx.gl, SHEET_PIXEL_SPAN, SHEET_PIXEL_SPAN);
  if (!ctx.sheetReadBuf) ctx.sheetReadBuf = new Uint8Array(SHEET_PIXEL_SPAN * SHEET_PIXEL_SPAN * 4);
  return {
    srcTex: ctx.sheetSrcTex,
    dstTex: ctx.sheetDstTex,
    readBuf: ctx.sheetReadBuf,
  };
}

function ensureSingleTileBuffers(ctx: EffectGlContext): {
  dstTex: WebGLTexture;
  readBuf: Uint8Array;
} {
  if (!ctx.singleTileDstTex) ctx.singleTileDstTex = createSizedRgbaTex(ctx.gl, TILE_SIZE, TILE_SIZE);
  if (!ctx.singleTileReadBuf) ctx.singleTileReadBuf = new Uint8Array(TILE_RGBA_BYTES);
  return {
    dstTex: ctx.singleTileDstTex,
    readBuf: ctx.singleTileReadBuf,
  };
}

function runPointEffectSheetWebGL(
  ctx: EffectGlContext,
  layerId: string,
  surface: SparseTileSurface,
  canvasSize: Size2D,
  tiles: TileProvider,
  spec: Extract<EffectSpec, { kind: 'invert' | 'grayscale' | 'brightnessContrast' | 'posterize' | 'dithering' }>
): LayerPatch {
  const outTiles = new Map<TileKey, Uint8Array | null>();
  if (spec.kind === 'brightnessContrast') {
    const b = clamp(spec.brightness, -100, 100);
    const c = clamp(spec.contrast, -100, 100);
    if (b === 0 && c === 0) return { kind: 'layerPatch', layerId, tiles: outTiles };
  }

  const entries: Array<{ key: TileKey; tx: number; ty: number; raw: Uint8Array }> = [];
  for (const [key, tileId] of surface.tiles.entries()) {
    const raw = tiles.getRawTile(tileId);
    if (!raw) continue;
    const { tx, ty } = parseTileKey(key);
    entries.push({ key, tx, ty, raw });
  }
  if (entries.length === 0) return { kind: 'layerPatch', layerId, tiles: outTiles };

  const { gl } = ctx;
  const { srcTex, dstTex, readBuf } = ensureSheetBuffers(ctx);
  const prog = bindPointEffectProgram(ctx, spec);

  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
  gl.disable(gl.BLEND);
  gl.disable(gl.SCISSOR_TEST);
  gl.bindVertexArray(ctx.vao);
  gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dstTex, 0);

  const originsFlat = new Float32Array(32);

  for (let start = 0; start < entries.length; start += SHEET_CAPACITY) {
    const batchCount = Math.min(SHEET_CAPACITY, entries.length - start);
    const cols = Math.min(SHEET_COLS, batchCount);
    const rows = Math.ceil(batchCount / SHEET_COLS);
    const batchW = cols * TILE_SIZE;
    const batchH = rows * TILE_SIZE;

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    originsFlat.fill(0);

    for (let i = 0; i < batchCount; i++) {
      const item = entries[start + i];
      const slotX = i % cols;
      const slotY = Math.floor(i / cols);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, slotX * TILE_SIZE, slotY * TILE_SIZE, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, item.raw);
      originsFlat[i * 2] = item.tx * TILE_SIZE;
      originsFlat[i * 2 + 1] = item.ty * TILE_SIZE;
    }

    gl.useProgram(prog.program);
    gl.uniform1i(prog.uniforms.u_src, 0);
    if (spec.kind === 'dithering' && spec.mode === 'random') {
      gl.uniform1i(prog.uniforms.u_sheetCols, cols);
      gl.uniform2fv(prog.uniforms['u_tileOrigins[0]'], originsFlat);
    }

    gl.viewport(0, 0, batchW, batchH);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.readPixels(0, 0, batchW, batchH, gl.RGBA, gl.UNSIGNED_BYTE, readBuf);

    for (let i = 0; i < batchCount; i++) {
      const item = entries[start + i];
      const slotX = i % cols;
      const slotY = Math.floor(i / cols);
      const validW = Math.min(TILE_SIZE, canvasSize.width - item.tx * TILE_SIZE);
      const validH = Math.min(TILE_SIZE, canvasSize.height - item.ty * TILE_SIZE);
      if (validW <= 0 || validH <= 0) continue;

      const tileOut = new Uint8Array(TILE_RGBA_BYTES);
      const copyBytes = validW * 4;
      for (let y = 0; y < validH; y++) {
        const srcRowOff = ((slotY * TILE_SIZE + y) * batchW + slotX * TILE_SIZE) * 4;
        tileOut.set(readBuf.subarray(srcRowOff, srcRowOff + copyBytes), y * TILE_SIZE * 4);
      }
      outTiles.set(item.key, isRgbaTileTransparent(tileOut) ? null : tileOut);
    }
  }

  cleanupGlState(ctx);
  return { kind: 'layerPatch', layerId, tiles: outTiles };
}

function bindPointEffectProgram(
  ctx: EffectGlContext,
  spec: Extract<EffectSpec, { kind: 'invert' | 'grayscale' | 'brightnessContrast' | 'posterize' | 'dithering' }>
): CachedEffectProgram {
  const { gl } = ctx;
  switch (spec.kind) {
    case 'invert': {
      const prog = getProgram(ctx, 'invert', INVERT_SHEET_FRAG_300ES, ['u_src']);
      gl.useProgram(prog.program);
      return prog;
    }
    case 'grayscale': {
      const prog = getProgram(ctx, 'grayscale', GRAYSCALE_SHEET_FRAG_300ES, ['u_src', 'u_weights']);
      gl.useProgram(prog.program);
      const bt601 = spec.standard === 'bt601';
      gl.uniform3f(prog.uniforms.u_weights, bt601 ? 0.299 : 0.2126, bt601 ? 0.587 : 0.7152, bt601 ? 0.114 : 0.0722);
      return prog;
    }
    case 'brightnessContrast': {
      const prog = getProgram(ctx, 'bc', BRIGHTNESS_CONTRAST_SHEET_FRAG_300ES, ['u_src', 'u_brightness', 'u_contrast']);
      gl.useProgram(prog.program);
      gl.uniform1f(prog.uniforms.u_brightness, clamp(spec.brightness, -100, 100));
      gl.uniform1f(prog.uniforms.u_contrast, clamp(spec.contrast, -100, 100));
      return prog;
    }
    case 'posterize': {
      const prog = getProgram(ctx, 'posterize', POSTERIZE_SHEET_FRAG_300ES, ['u_src', 'u_levels']);
      gl.useProgram(prog.program);
      gl.uniform1f(prog.uniforms.u_levels, clampInt(spec.levels ?? 4, 1, 32));
      return prog;
    }
    case 'dithering': {
      const levels = clampInt(spec.levels ?? 4, 2, 32);
      const strength = clamp(spec.strength ?? 1, 0, 2);
      if (spec.mode === 'random') {
        const prog = getProgram(ctx, 'dither_rand', DITHERING_RANDOM_SHEET_FRAG_300ES, [
          'u_src',
          'u_levels',
          'u_strength',
          'u_sheetCols',
          'u_tileOrigins[0]',
        ]);
        gl.useProgram(prog.program);
        gl.uniform1f(prog.uniforms.u_levels, levels);
        gl.uniform1f(prog.uniforms.u_strength, strength);
        return prog;
      }
      const prog = getProgram(ctx, 'dither_ord', DITHERING_ORDERED_SHEET_FRAG_300ES, ['u_src', 'u_levels', 'u_strength']);
      gl.useProgram(prog.program);
      gl.uniform1f(prog.uniforms.u_levels, levels);
      gl.uniform1f(prog.uniforms.u_strength, strength);
      return prog;
    }
  }
}

function runGaussianBlurWebGL(
  ctx: EffectGlContext,
  layerId: string,
  surface: SparseTileSurface,
  canvasSize: Size2D,
  tiles: TileProvider,
  rawRadius: number,
  alphaMode: 'skip' | 'blur'
): LayerPatch {
  const outTiles = new Map<TileKey, Uint8Array | null>();
  if (rawRadius <= 0) return { kind: 'layerPatch', layerId, tiles: outTiles };

  const radius = clampInt(rawRadius, 1, MAX_GAUSSIAN_BLUR_RADIUS);
  const weights = computeGaussianWeights(radius);
  const blurAlpha = alphaMode === 'blur';
  const tilesX = Math.ceil(canvasSize.width / TILE_SIZE);
  const tilesY = Math.ceil(canvasSize.height / TILE_SIZE);
  const tileReach = blurAlpha ? Math.ceil(radius / TILE_SIZE) : 0;

  const targetKeys = new Set<TileKey>();
  for (const key of surface.tiles.keys()) {
    if (tileReach === 0) {
      targetKeys.add(key);
      continue;
    }
    const { tx, ty } = parseTileKey(key);
    for (let dy = -tileReach; dy <= tileReach; dy++) {
      const ny = ty + dy;
      if (ny < 0 || ny >= tilesY) continue;
      for (let dx = -tileReach; dx <= tileReach; dx++) {
        const nx = tx + dx;
        if (nx < 0 || nx >= tilesX) continue;
        targetKeys.add(makeTileKey(nx, ny));
      }
    }
  }

  const { gl } = ctx;
  const padW = TILE_SIZE + radius * 2;
  const padH = TILE_SIZE + radius * 2;

  if (!ctx.blurPadTex || !ctx.blurHorizTex || ctx.blurAllocRadius < radius) {
    if (ctx.blurPadTex) gl.deleteTexture(ctx.blurPadTex);
    if (ctx.blurHorizTex) gl.deleteTexture(ctx.blurHorizTex);
    const allocSpan = TILE_SIZE + radius * 2;
    ctx.blurPadTex = createSizedRgbaTex(gl, allocSpan, allocSpan);
    ctx.blurHorizTex = createSizedRgbaTex(gl, TILE_SIZE, allocSpan);
    ctx.blurPadScratch = new Uint8Array(allocSpan * allocSpan * 4);
    ctx.blurAllocRadius = radius;
  }

  const padScratch = ctx.blurPadScratch!.subarray(0, padW * padH * 4);
  const { dstTex, readBuf } = ensureSingleTileBuffers(ctx);

  const progH = getProgram(ctx, 'blur_h', GAUSSIAN_BLUR_H_FRAG_300ES, ['u_src', 'u_radius', 'u_weights[0]']);
  const progV = getProgram(ctx, 'blur_v', GAUSSIAN_BLUR_V_FRAG_300ES, [
    'u_horiz',
    'u_origPad',
    'u_radius',
    'u_alphaMode',
    'u_validSize',
    'u_weights[0]',
  ]);

  const paddedWeights = new Float32Array(129);
  paddedWeights.set(weights);

  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
  gl.disable(gl.BLEND);
  gl.disable(gl.SCISSOR_TEST);
  gl.bindVertexArray(ctx.vao);
  gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.fbo);

  gl.useProgram(progH.program);
  gl.uniform1i(progH.uniforms.u_src, 0);
  gl.uniform1i(progH.uniforms.u_radius, radius);
  gl.uniform1fv(progH.uniforms['u_weights[0]'], paddedWeights);

  gl.useProgram(progV.program);
  gl.uniform1i(progV.uniforms.u_horiz, 0);
  gl.uniform1i(progV.uniforms.u_origPad, 1);
  gl.uniform1i(progV.uniforms.u_radius, radius);
  gl.uniform1i(progV.uniforms.u_alphaMode, blurAlpha ? 1 : 0);
  gl.uniform1fv(progV.uniforms['u_weights[0]'], paddedWeights);

  const neighborSpan = Math.ceil(radius / TILE_SIZE);

  for (const key of targetKeys) {
    const { tx, ty } = parseTileKey(key);
    const tileOriginX = tx * TILE_SIZE;
    const tileOriginY = ty * TILE_SIZE;
    const validW = Math.min(TILE_SIZE, canvasSize.width - tileOriginX);
    const validH = Math.min(TILE_SIZE, canvasSize.height - tileOriginY);
    if (validW <= 0 || validH <= 0) continue;

    const ox = tileOriginX - radius;
    const oy = tileOriginY - radius;
    padScratch.fill(0);

    for (let nty = Math.max(0, ty - neighborSpan); nty <= Math.min(tilesY - 1, ty + neighborSpan); nty++) {
      for (let ntx = Math.max(0, tx - neighborSpan); ntx <= Math.min(tilesX - 1, tx + neighborSpan); ntx++) {
        const nId = surface.tiles.get(makeTileKey(ntx, nty));
        if (!nId) continue;
        const nTile = tiles.getRawTile(nId);
        if (!nTile) continue;

        const gx0 = Math.max(ox, ntx * TILE_SIZE, 0);
        const gy0 = Math.max(oy, nty * TILE_SIZE, 0);
        const gx1 = Math.min(ox + padW, (ntx + 1) * TILE_SIZE, canvasSize.width);
        const gy1 = Math.min(oy + padH, (nty + 1) * TILE_SIZE, canvasSize.height);
        if (gx1 <= gx0 || gy1 <= gy0) continue;

        const copyCols = (gx1 - gx0) * 4;
        for (let gy = gy0; gy < gy1; gy++) {
          const srcOff = ((gy - nty * TILE_SIZE) * TILE_SIZE + (gx0 - ntx * TILE_SIZE)) * 4;
          const dstOff = ((gy - oy) * padW + (gx0 - ox)) * 4;
          padScratch.set(nTile.subarray(srcOff, srcOff + copyCols), dstOff);
        }
      }
    }

    clampPadEdges(padScratch, padW, padH, ox, oy, canvasSize);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, ctx.blurPadTex!);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, padW, padH, gl.RGBA, gl.UNSIGNED_BYTE, padScratch);

    gl.useProgram(progH.program);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ctx.blurHorizTex!, 0);
    gl.viewport(0, 0, TILE_SIZE, padH);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.useProgram(progV.program);
    gl.uniform2i(progV.uniforms.u_validSize, validW, validH);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, ctx.blurHorizTex!);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, ctx.blurPadTex!);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dstTex, 0);
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.readPixels(0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, readBuf);

    if (!isRgbaTileTransparent(readBuf)) {
      outTiles.set(key, new Uint8Array(readBuf));
    } else if (surface.tiles.has(key)) {
      outTiles.set(key, null);
    }
  }

  cleanupGlState(ctx);
  return { kind: 'layerPatch', layerId, tiles: outTiles };
}

function runFlipOrRotateWebGL(
  ctx: EffectGlContext,
  layerId: string,
  surface: SparseTileSurface,
  srcCanvasSize: Size2D,
  tiles: TileProvider,
  params: {
    mode: 0 | 1 | 2;
    flipX: boolean;
    flipY: boolean;
    outputSize: Size2D;
  }
): LayerPatch {
  if (params.mode === 0 && !params.flipX && !params.flipY) {
    return { kind: 'layerPatch', layerId, tiles: new Map() };
  }

  const outTiles = new Map<TileKey, Uint8Array | null>();
  for (const oldKey of surface.tiles.keys()) {
    outTiles.set(oldKey, null);
  }

  const { gl } = ctx;
  const maxNeighborhood = TILE_SIZE * 2;
  if (!ctx.remapSrcTex) {
    ctx.remapSrcTex = createSizedRgbaTex(gl, maxNeighborhood, maxNeighborhood);
    ctx.remapScratch = new Uint8Array(maxNeighborhood * maxNeighborhood * 4);
  }

  const { dstTex, readBuf } = ensureSingleTileBuffers(ctx);
  const prog = getProgram(ctx, 'remap', REMAP_NEIGHBORHOOD_FRAG_300ES, [
    'u_src',
    'u_dstTileOrigin',
    'u_dstCanvasSize',
    'u_srcCanvasSize',
    'u_srcRegionOrigin',
    'u_srcRegionSize',
    'u_mode',
    'u_flipFlags',
  ]);

  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
  gl.disable(gl.BLEND);
  gl.disable(gl.SCISSOR_TEST);
  gl.bindVertexArray(ctx.vao);
  gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dstTex, 0);

  gl.useProgram(prog.program);
  gl.uniform1i(prog.uniforms.u_src, 0);
  gl.uniform2i(prog.uniforms.u_dstCanvasSize, params.outputSize.width, params.outputSize.height);
  gl.uniform2i(prog.uniforms.u_srcCanvasSize, srcCanvasSize.width, srcCanvasSize.height);
  gl.uniform1i(prog.uniforms.u_mode, params.mode);
  gl.uniform2i(prog.uniforms.u_flipFlags, params.flipX ? 1 : 0, params.flipY ? 1 : 0);

  const dstTilesX = Math.ceil(params.outputSize.width / TILE_SIZE);
  const dstTilesY = Math.ceil(params.outputSize.height / TILE_SIZE);
  const srcTilesX = Math.ceil(srcCanvasSize.width / TILE_SIZE);
  const srcTilesY = Math.ceil(srcCanvasSize.height / TILE_SIZE);

  for (let dty = 0; dty < dstTilesY; dty++) {
    for (let dtx = 0; dtx < dstTilesX; dtx++) {
      const dstOriginX = dtx * TILE_SIZE;
      const dstOriginY = dty * TILE_SIZE;
      const dstValidW = Math.min(TILE_SIZE, params.outputSize.width - dstOriginX);
      const dstValidH = Math.min(TILE_SIZE, params.outputSize.height - dstOriginY);
      if (dstValidW <= 0 || dstValidH <= 0) continue;

      const srcBox = computeSourceTileRangeForRemap(
        dstOriginX,
        dstOriginY,
        dstValidW,
        dstValidH,
        srcCanvasSize,
        params.mode,
        params.flipX,
        params.flipY
      );
      const stx0 = Math.max(0, Math.floor(srcBox.x0 / TILE_SIZE));
      const sty0 = Math.max(0, Math.floor(srcBox.y0 / TILE_SIZE));
      const stx1 = Math.min(srcTilesX - 1, Math.floor(srcBox.x1 / TILE_SIZE));
      const sty1 = Math.min(srcTilesY - 1, Math.floor(srcBox.y1 / TILE_SIZE));

      let anySrcPresent = false;
      for (let sty = sty0; sty <= sty1 && !anySrcPresent; sty++) {
        for (let stx = stx0; stx <= stx1; stx++) {
          if (surface.tiles.has(makeTileKey(stx, sty))) {
            anySrcPresent = true;
            break;
          }
        }
      }
      if (!anySrcPresent) continue;

      const regionOriginX = stx0 * TILE_SIZE;
      const regionOriginY = sty0 * TILE_SIZE;
      const regionW = (stx1 - stx0 + 1) * TILE_SIZE;
      const regionH = (sty1 - sty0 + 1) * TILE_SIZE;
      const scratch = ctx.remapScratch!.subarray(0, regionW * regionH * 4);
      scratch.fill(0);

      for (let sty = sty0; sty <= sty1; sty++) {
        for (let stx = stx0; stx <= stx1; stx++) {
          const sId = surface.tiles.get(makeTileKey(stx, sty));
          if (!sId) continue;
          const sRaw = tiles.getRawTile(sId);
          if (!sRaw) continue;

          const relX = (stx - stx0) * TILE_SIZE;
          const relY = (sty - sty0) * TILE_SIZE;
          const validSrcW = Math.min(TILE_SIZE, srcCanvasSize.width - stx * TILE_SIZE);
          const validSrcH = Math.min(TILE_SIZE, srcCanvasSize.height - sty * TILE_SIZE);
          const rowBytes = validSrcW * 4;
          for (let row = 0; row < validSrcH; row++) {
            const sOff = row * TILE_SIZE * 4;
            const dOff = ((relY + row) * regionW + relX) * 4;
            scratch.set(sRaw.subarray(sOff, sOff + rowBytes), dOff);
          }
        }
      }

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, ctx.remapSrcTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, regionW, regionH, gl.RGBA, gl.UNSIGNED_BYTE, scratch);

      gl.uniform2i(prog.uniforms.u_dstTileOrigin, dstOriginX, dstOriginY);
      gl.uniform2i(prog.uniforms.u_srcRegionOrigin, regionOriginX, regionOriginY);
      gl.uniform2i(prog.uniforms.u_srcRegionSize, regionW, regionH);
      gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.readPixels(0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, readBuf);
      if (!isRgbaTileTransparent(readBuf)) {
        outTiles.set(makeTileKey(dtx, dty), new Uint8Array(readBuf));
      }
    }
  }

  cleanupGlState(ctx);
  return { kind: 'layerPatch', layerId, tiles: outTiles };
}

function runTransferRoiWebGL(
  ctx: EffectGlContext,
  layerId: string,
  surface: SparseTileSurface,
  canvasSize: Size2D,
  tiles: TileProvider,
  transfer: ImageTransferParams,
  bounds: { x: number; y: number; width: number; height: number }
): LayerPatch {
  const outTiles = new Map<TileKey, Uint8Array | null>();
  const patchW = Math.max(1, Math.floor(transfer.patchSize.width));
  const patchH = Math.max(1, Math.floor(transfer.patchSize.height));
  const maxTex = Number(ctx.gl.getParameter(ctx.gl.MAX_TEXTURE_SIZE)) || 4096;
  if (patchW > maxTex || patchH > maxTex) {
    return transferImageCpu(layerId, surface, canvasSize, tiles, transfer);
  }

  const { gl } = ctx;
  if (!ctx.patchTex || ctx.patchTexW < patchW || ctx.patchTexH < patchH) {
    if (ctx.patchTex) gl.deleteTexture(ctx.patchTex);
    const createdPatchTex = gl.createTexture();
    if (!createdPatchTex) {
      throw new Error('EffectGlContext: failed to allocate patch texture');
    }
    ctx.patchTex = createdPatchTex;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, ctx.patchTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, patchW, patchH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    ctx.patchTexW = patchW;
    ctx.patchTexH = patchH;
  }

  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, ctx.patchTex);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, patchW, patchH, gl.RGBA, gl.UNSIGNED_BYTE, transfer.patchPixels);

  const { srcTex, dstTex, readBuf } = ensureSheetBuffers(ctx);
  const prog = getProgram(ctx, 'transfer_roi', TRANSFER_ROI_FRAG_300ES, [
    'u_src',
    'u_patch',
    'u_regionOrigin',
    'u_canvasSize',
    'u_patchSize',
    'u_offset',
    'u_scale',
    'u_rotate',
    'u_flip',
  ]);

  gl.disable(gl.BLEND);
  gl.disable(gl.SCISSOR_TEST);
  gl.bindVertexArray(ctx.vao);
  gl.bindFramebuffer(gl.FRAMEBUFFER, ctx.fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, dstTex, 0);

  gl.useProgram(prog.program);
  gl.uniform1i(prog.uniforms.u_src, 0);
  gl.uniform1i(prog.uniforms.u_patch, 1);
  gl.uniform2f(prog.uniforms.u_canvasSize, canvasSize.width, canvasSize.height);
  gl.uniform2f(prog.uniforms.u_patchSize, patchW, patchH);
  gl.uniform2f(prog.uniforms.u_offset, transfer.offset.x, transfer.offset.y);
  gl.uniform2f(prog.uniforms.u_scale, transfer.scale.x, transfer.scale.y);
  gl.uniform1f(prog.uniforms.u_rotate, transfer.rotationRadians);
  gl.uniform2f(prog.uniforms.u_flip, transfer.flipX ? 1 : 0, transfer.flipY ? 1 : 0);

  const tilesX = Math.ceil(canvasSize.width / TILE_SIZE);
  const tilesY = Math.ceil(canvasSize.height / TILE_SIZE);
  const tx0 = Math.max(0, Math.floor(bounds.x / TILE_SIZE));
  const ty0 = Math.max(0, Math.floor(bounds.y / TILE_SIZE));
  const tx1 = Math.min(tilesX - 1, Math.floor((bounds.x + bounds.width - 1) / TILE_SIZE));
  const ty1 = Math.min(tilesY - 1, Math.floor((bounds.y + bounds.height - 1) / TILE_SIZE));

  const zeroTile = new Uint8Array(TILE_RGBA_BYTES);

  for (let cty = ty0; cty <= ty1; cty += SHEET_ROWS) {
    const chunkRows = Math.min(SHEET_ROWS, ty1 - cty + 1);
    for (let ctx0 = tx0; ctx0 <= tx1; ctx0 += SHEET_COLS) {
      const chunkCols = Math.min(SHEET_COLS, tx1 - ctx0 + 1);
      const chunkW = chunkCols * TILE_SIZE;
      const chunkH = chunkRows * TILE_SIZE;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);

      for (let dy = 0; dy < chunkRows; dy++) {
        for (let dx = 0; dx < chunkCols; dx++) {
          const key = makeTileKey(ctx0 + dx, cty + dy);
          const baseId = surface.tiles.get(key);
          const baseRaw = (baseId ? tiles.getRawTile(baseId) : undefined) ?? zeroTile;
          gl.texSubImage2D(gl.TEXTURE_2D, 0, dx * TILE_SIZE, dy * TILE_SIZE, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, baseRaw);
        }
      }

      gl.uniform2f(prog.uniforms.u_regionOrigin, ctx0 * TILE_SIZE, cty * TILE_SIZE);
      gl.viewport(0, 0, chunkW, chunkH);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(0, 0, chunkW, chunkH, gl.RGBA, gl.UNSIGNED_BYTE, readBuf);

      for (let dy = 0; dy < chunkRows; dy++) {
        for (let dx = 0; dx < chunkCols; dx++) {
          const tx = ctx0 + dx;
          const ty = cty + dy;
          const validW = Math.min(TILE_SIZE, canvasSize.width - tx * TILE_SIZE);
          const validH = Math.min(TILE_SIZE, canvasSize.height - ty * TILE_SIZE);
          if (validW <= 0 || validH <= 0) continue;

          const tileOut = new Uint8Array(TILE_RGBA_BYTES);
          const copyBytes = validW * 4;
          for (let y = 0; y < validH; y++) {
            const srcRowOff = ((dy * TILE_SIZE + y) * chunkW + dx * TILE_SIZE) * 4;
            tileOut.set(readBuf.subarray(srcRowOff, srcRowOff + copyBytes), y * TILE_SIZE * 4);
          }

          const key = makeTileKey(tx, ty);
          const baseId = surface.tiles.get(key);
          const baseRaw = (baseId ? tiles.getRawTile(baseId) : undefined) ?? zeroTile;
          if (bytesEqual(tileOut, baseRaw)) continue;
          if (!isRgbaTileTransparent(tileOut)) {
            outTiles.set(key, tileOut);
          } else if (baseId) {
            outTiles.set(key, null);
          }
        }
      }
    }
  }

  cleanupGlState(ctx);
  return { kind: 'layerPatch', layerId, tiles: outTiles };
}

function computeSourceTileRangeForRemap(
  dstOriginX: number,
  dstOriginY: number,
  dstValidW: number,
  dstValidH: number,
  srcCanvasSize: Size2D,
  mode: 0 | 1 | 2,
  flipX: boolean,
  flipY: boolean
): { x0: number; y0: number; x1: number; y1: number } {
  const gxMin = dstOriginX;
  const gxMax = dstOriginX + dstValidW - 1;
  const gyMin = dstOriginY;
  const gyMax = dstOriginY + dstValidH - 1;

  if (mode === 0) {
    const sxA = flipX ? srcCanvasSize.width - 1 - gxMax : gxMin;
    const sxB = flipX ? srcCanvasSize.width - 1 - gxMin : gxMax;
    const syA = flipY ? srcCanvasSize.height - 1 - gyMax : gyMin;
    const syB = flipY ? srcCanvasSize.height - 1 - gyMin : gyMax;
    return {
      x0: Math.min(sxA, sxB),
      x1: Math.max(sxA, sxB),
      y0: Math.min(syA, syB),
      y1: Math.max(syA, syB),
    };
  }
  if (mode === 1) {
    return {
      x0: gyMin,
      x1: gyMax,
      y0: srcCanvasSize.height - 1 - gxMax,
      y1: srcCanvasSize.height - 1 - gxMin,
    };
  }
  return {
    x0: srcCanvasSize.width - 1 - gyMax,
    x1: srcCanvasSize.width - 1 - gyMin,
    y0: gxMin,
    y1: gxMax,
  };
}

function clampPadEdges(padScratch: Uint8Array, padW: number, padH: number, ox: number, oy: number, canvasSize: Size2D): void {
  const clampLeft = Math.max(0, -ox);
  const clampRight = Math.max(0, ox + padW - canvasSize.width);
  const clampTop = Math.max(0, -oy);
  const clampBottom = Math.max(0, oy + padH - canvasSize.height);

  if (clampLeft > 0 || clampRight > 0) {
    for (let py = clampTop; py < padH - clampBottom; py++) {
      const row = py * padW * 4;
      if (clampLeft > 0 && clampLeft < padW) {
        const src = row + clampLeft * 4;
        for (let px = 0; px < clampLeft; px++) {
          const d = row + px * 4;
          padScratch[d] = padScratch[src];
          padScratch[d + 1] = padScratch[src + 1];
          padScratch[d + 2] = padScratch[src + 2];
          padScratch[d + 3] = padScratch[src + 3];
        }
      }
      if (clampRight > 0 && padW - clampRight - 1 >= 0) {
        const lastX = padW - clampRight - 1;
        const src = row + lastX * 4;
        for (let px = lastX + 1; px < padW; px++) {
          const d = row + px * 4;
          padScratch[d] = padScratch[src];
          padScratch[d + 1] = padScratch[src + 1];
          padScratch[d + 2] = padScratch[src + 2];
          padScratch[d + 3] = padScratch[src + 3];
        }
      }
    }
  }

  if (clampTop > 0 && clampTop < padH) {
    const srcRow = clampTop * padW * 4;
    for (let py = 0; py < clampTop; py++) {
      padScratch.copyWithin(py * padW * 4, srcRow, srcRow + padW * 4);
    }
  }
  if (clampBottom > 0 && padH - clampBottom - 1 >= 0) {
    const lastY = padH - clampBottom - 1;
    const srcRow = lastY * padW * 4;
    for (let py = lastY + 1; py < padH; py++) {
      padScratch.copyWithin(py * padW * 4, srcRow, srcRow + padW * 4);
    }
  }
}

function cleanupGlState(ctx: EffectGlContext): void {
  const { gl } = ctx;
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.useProgram(null);
  gl.bindVertexArray(null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clampInt(v: number, min: number, max: number): number {
  return Math.round(clamp(v, min, max));
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}
