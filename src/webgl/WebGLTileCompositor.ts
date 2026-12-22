import {
  blendModeToIndex,
  makeTileKey,
  TILE_RGBA_BYTES,
  TILE_SIZE,
  toUint8ClampedArray,
  type ComposeOptions,
  type ComposeStats,
  type FloatingMoveOverlayView,
  type LayerPatch,
  type RenderLayerSpec,
  type RenderOverlay,
  type RenderScene,
  type StrokeOverlayView,
  type TileId,
  type TileKey,
  type TileProvider,
} from '../core';
import { disposeEffectGlContext } from './effectsWebGL';
import { GpuTileCache, type GpuCacheMode, type GpuSlotHandle, type GpuTileCacheStats } from './gpuTileCache';
import { BLEND_2D_FRAG_300ES, BLEND_ARRAY_FRAG_300ES, BLIT_TILE_FRAG_300ES, BLIT_TILE_VERT_300ES, QUAD_VERT_300ES } from './shaders';

export interface WebGLTileCompositorOptions {
  readonly gpuCacheMode?: GpuCacheMode;
  readonly maxHotTiles?: number;
  readonly slotsPerPage?: number;
  readonly contextAttributes?: WebGLContextAttributes;
  readonly onContextLost?: () => void;
  readonly onContextRestored?: () => void;
}

export class WebGLTileCompositor {
  private readonly canvas: HTMLCanvasElement;
  private readonly tiles: TileProvider;
  private readonly options?: WebGLTileCompositorOptions;
  private readonly gl: WebGL2RenderingContext;
  private readonly gpuCache: GpuTileCache;
  private readonly maxTextureSize: number;
  private readonly maxCompositeTiles: number;
  private readonly premultiplyOutput: boolean;

  private fbo!: WebGLFramebuffer;
  private vao!: WebGLVertexArrayObject;
  private vbo!: WebGLBuffer;
  private pingPong!: [WebGLTexture, WebGLTexture];

  private progBlit!: CachedProgram;
  private progBlend2D!: CachedProgram;
  private progBlendArray!: CachedProgram;

  private readonly compositeCache = new Map<TileKey, CompositeCacheEntry>();
  private compositeAccessSeq = 0;
  private freeRgbaTiles: WebGLTexture[] = [];
  private freeR8Tiles: WebGLTexture[] = [];

  private readonly strokeMaskCache = new Map<string, CachedStrokeMaskTile>();
  private readonly floatLiftCache = new Map<string, CachedFloatLiftTile>();
  private readonly cachedFloatImages = new Map<string, CachedFloatingImage>();
  private readonly patchTileCache = new Map<string, CachedPatchTile>();
  private readonly patchBufferIds = new WeakMap<Uint8Array, number>();
  private nextPatchBufferId = 1;
  private frameOverlayUploads = 0;

  private contextLost = false;
  private disposed = false;

  private readonly boundOnContextLost: (event: Event) => void;
  private readonly boundOnContextRestored: () => void;

  constructor(canvas: HTMLCanvasElement, tiles: TileProvider, options?: WebGLTileCompositorOptions) {
    this.canvas = canvas;
    this.tiles = tiles;
    this.options = options;

    const requestedPremultiply = options?.contextAttributes?.premultipliedAlpha ?? true;
    const gl = canvas.getContext('webgl2', {
      preserveDrawingBuffer: true,
      antialias: false,
      alpha: true,
      premultipliedAlpha: requestedPremultiply,
      powerPreference: 'high-performance',
      ...options?.contextAttributes,
    });
    if (!gl) {
      throw new Error('WebGLTileCompositor: WebGL2 is not available');
    }
    this.gl = gl;
    this.premultiplyOutput = gl.getContextAttributes()?.premultipliedAlpha ?? requestedPremultiply;
    this.maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
    this.maxCompositeTiles = Math.max(128, options?.maxHotTiles ?? 512);

    this.gpuCache = new GpuTileCache(gl, tiles, {
      mode: options?.gpuCacheMode ?? 'array-atlas',
      maxHotTiles: options?.maxHotTiles ?? 512,
      slotsPerPage: options?.slotsPerPage ?? 64,
    });

    this.initGlResources();

    this.boundOnContextLost = (event: Event) => {
      event.preventDefault();
      this.handleContextLostInternal();
    };
    this.boundOnContextRestored = () => {
      this.handleContextRestoredInternal();
    };

    canvas.addEventListener('webglcontextlost', this.boundOnContextLost);
    canvas.addEventListener('webglcontextrestored', this.boundOnContextRestored);
  }

  getGL(): WebGL2RenderingContext {
    return this.gl;
  }

  getCanvas(): HTMLCanvasElement {
    return this.canvas;
  }

  getMaxTextureSize(): number {
    return this.maxTextureSize;
  }

  isContextLost(): boolean {
    return this.contextLost || this.gl.isContextLost();
  }

  getCacheStats(): GpuTileCacheStats {
    return this.gpuCache.getStats();
  }

  resize(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      const maxTx = Math.ceil(w / TILE_SIZE) - 1;
      const maxTy = Math.ceil(h / TILE_SIZE) - 1;
      for (const [key, entry] of Array.from(this.compositeCache.entries())) {
        if (entry.tx > maxTx || entry.ty > maxTy) {
          this.releaseRgbaTile(entry.texture);
          this.compositeCache.delete(key);
        }
      }
    }
  }

  invalidateCache(): void {
    for (const entry of this.compositeCache.values()) {
      this.releaseRgbaTile(entry.texture);
    }
    this.compositeCache.clear();
    this.releaseAllOverlayCaches();
  }

  invalidateTileCache(): void {
    this.invalidateCache();
    this.gpuCache.clear();
  }

  compose(scene: RenderScene, options?: ComposeOptions): ComposeStats {
    if (this.disposed || this.isContextLost()) {
      return { drawCalls: 0, tilesEvaluated: 0, tilesRecomposed: 0, tilesCacheHit: 0, overlayUploads: 0 };
    }

    const { width, height } = scene.canvasSize;
    if (width <= 0 || height <= 0) {
      return { drawCalls: 0, tilesEvaluated: 0, tilesRecomposed: 0, tilesCacheHit: 0, overlayUploads: 0 };
    }
    this.resize(width, height);
    this.frameOverlayUploads = 0;

    const gl = this.gl;
    const useCache = options?.useCompositeCache ?? true;
    const overlays = indexOverlays(options?.overlays);
    this.pruneOverlayCaches(overlays);

    const vis = options?.visibleRect ?? { x: 0, y: 0, width, height };
    const hasVisibleArea = vis.width > 0 && vis.height > 0;
    const maxTx = Math.ceil(width / TILE_SIZE) - 1;
    const maxTy = Math.ceil(height / TILE_SIZE) - 1;
    const tx0 = Math.max(0, Math.floor(vis.x / TILE_SIZE));
    const ty0 = Math.max(0, Math.floor(vis.y / TILE_SIZE));
    const tx1 = hasVisibleArea ? Math.min(maxTx, Math.ceil((vis.x + vis.width) / TILE_SIZE) - 1) : -1;
    const ty1 = hasVisibleArea ? Math.min(maxTy, Math.ceil((vis.y + vis.height) / TILE_SIZE) - 1) : -1;

    const bottomToTop = collectVisibleBottomToTop(scene.layers);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, width, height);
    const bgA = scene.background[3] / 255;
    const bgRgbScale = this.premultiplyOutput ? bgA / 255 : 1 / 255;
    gl.clearColor(scene.background[0] * bgRgbScale, scene.background[1] * bgRgbScale, scene.background[2] * bgRgbScale, bgA);
    gl.clear(gl.COLOR_BUFFER_BIT);

    let drawCalls = 0;
    let tilesEvaluated = 0;
    let tilesRecomposed = 0;
    let tilesCacheHit = 0;

    const tilesToBlit: Array<{ tx: number; ty: number; texture: WebGLTexture }> = [];

    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        tilesEvaluated++;
        const key = makeTileKey(tx, ty);
        const evalRes = this.evaluateTileSignature(tx, ty, key, scene, bottomToTop, overlays, useCache);
        if (!evalRes.hasContribution) {
          const stale = this.compositeCache.get(key);
          if (stale) {
            this.releaseRgbaTile(stale.texture);
            this.compositeCache.delete(key);
          }
          continue;
        }

        if (useCache) {
          const cached = this.compositeCache.get(key);
          if (cached && cached.signature === evalRes.signature) {
            cached.lastUsedSeq = ++this.compositeAccessSeq;
            tilesCacheHit++;
            tilesToBlit.push({ tx, ty, texture: cached.texture });
            continue;
          }
        }

        tilesRecomposed++;
        const rendered = this.renderTileToPingPong(tx, ty, key, scene, bottomToTop, overlays);
        drawCalls += rendered.drawCalls;

        if (useCache) {
          let entry = this.compositeCache.get(key);
          if (!entry) {
            this.evictCompositeCacheIfNeeded(key);
            const tex = this.acquireRgbaTile();
            entry = { tx, ty, signature: evalRes.signature, texture: tex, lastUsedSeq: ++this.compositeAccessSeq };
            this.compositeCache.set(key, entry);
          } else {
            entry.signature = evalRes.signature;
            entry.lastUsedSeq = ++this.compositeAccessSeq;
          }
          const prevCachedTex = entry.texture;
          entry.texture = rendered.texture;
          if (this.pingPong[0] === rendered.texture) this.pingPong[0] = prevCachedTex;
          else this.pingPong[1] = prevCachedTex;
          tilesToBlit.push({ tx, ty, texture: entry.texture });
        } else {
          this.blitTileToCanvas(tx, ty, width, height, rendered.texture);
          drawCalls++;
        }
      }
    }

    if (useCache && tilesToBlit.length > 0) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, width, height);
      gl.useProgram(this.progBlit.program);
      gl.bindVertexArray(this.vao);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(this.progBlit.uniforms.u_src, 0);

      for (const item of tilesToBlit) {
        const originX = item.tx * TILE_SIZE;
        const originY = item.ty * TILE_SIZE;
        const tileW = Math.min(TILE_SIZE, width - originX);
        const tileH = Math.min(TILE_SIZE, height - originY);

        const ndcX0 = (originX / width) * 2 - 1;
        const ndcX1 = ((originX + tileW) / width) * 2 - 1;
        const ndcYTop = 1 - (originY / height) * 2;
        const ndcYBottom = 1 - ((originY + tileH) / height) * 2;

        gl.bindTexture(gl.TEXTURE_2D, item.texture);
        gl.uniform4f(this.progBlit.uniforms.u_dstRectNdc, ndcX0, ndcYBottom, ndcX1, ndcYTop);
        gl.uniform4f(this.progBlit.uniforms.u_uvRect, 0, tileH / TILE_SIZE, tileW / TILE_SIZE, 0);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        drawCalls++;
      }
    }

    this.unbindAllTextureUnits();
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    return { drawCalls, tilesEvaluated, tilesRecomposed, tilesCacheHit, overlayUploads: this.frameOverlayUploads };
  }

  renderToRgba(scene: RenderScene, options?: Pick<ComposeOptions, 'overlays'>): Uint8ClampedArray {
    const { width, height } = scene.canvasSize;
    const out = new Uint8Array(Math.max(0, width * height * 4));
    if (width <= 0 || height <= 0) return toUint8ClampedArray(out);
    if (this.disposed || this.isContextLost()) {
      throw new Error('WebGLTileCompositor.renderToRgba: WebGL context is unavailable');
    }

    const bg = scene.background;
    if (bg[0] !== 0 || bg[1] !== 0 || bg[2] !== 0 || bg[3] !== 0) {
      const totalPx = width * height;
      for (let i = 0; i < totalPx; i++) {
        const o = i * 4;
        out[o] = bg[0];
        out[o + 1] = bg[1];
        out[o + 2] = bg[2];
        out[o + 3] = bg[3];
      }
    }

    const overlays = indexOverlays(options?.overlays);
    this.pruneOverlayCaches(overlays);
    const bottomToTop = collectVisibleBottomToTop(scene.layers);

    const tilesX = Math.ceil(width / TILE_SIZE);
    const tilesY = Math.ceil(height / TILE_SIZE);
    const tileReadBuf = new Uint8Array(TILE_RGBA_BYTES);
    const gl = this.gl;
    gl.pixelStorei(gl.PACK_ALIGNMENT, 1);

    for (let ty = 0; ty < tilesY; ty++) {
      for (let tx = 0; tx < tilesX; tx++) {
        const key = makeTileKey(tx, ty);
        const evalRes = this.evaluateTileSignature(tx, ty, key, scene, bottomToTop, overlays, false);
        if (!evalRes.hasContribution) continue;

        const originX = tx * TILE_SIZE;
        const originY = ty * TILE_SIZE;
        const tileW = Math.min(TILE_SIZE, width - originX);
        const tileH = Math.min(TILE_SIZE, height - originY);
        if (tileW <= 0 || tileH <= 0) continue;

        const rendered = this.renderTileToPingPong(tx, ty, key, scene, bottomToTop, overlays);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, rendered.texture, 0);
        gl.readPixels(0, 0, tileW, tileH, gl.RGBA, gl.UNSIGNED_BYTE, tileReadBuf);

        const rowBytes = tileW * 4;
        for (let row = 0; row < tileH; row++) {
          const srcOff = row * rowBytes;
          const dstOff = ((originY + row) * width + originX) * 4;
          out.set(tileReadBuf.subarray(srcOff, srcOff + rowBytes), dstOff);
        }
      }
    }

    this.unbindAllTextureUnits();
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    return toUint8ClampedArray(out);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.canvas.removeEventListener('webglcontextlost', this.boundOnContextLost);
    this.canvas.removeEventListener('webglcontextrestored', this.boundOnContextRestored);

    const gl = this.gl;
    if (!gl.isContextLost()) {
      this.releaseAllOverlayCaches();
      for (const entry of this.compositeCache.values()) {
        gl.deleteTexture(entry.texture);
      }
      for (const tex of this.freeRgbaTiles) gl.deleteTexture(tex);
      for (const tex of this.freeR8Tiles) gl.deleteTexture(tex);
      gl.deleteTexture(this.pingPong[0]);
      gl.deleteTexture(this.pingPong[1]);
      gl.deleteProgram(this.progBlit.program);
      gl.deleteProgram(this.progBlend2D.program);
      gl.deleteProgram(this.progBlendArray.program);
      gl.deleteBuffer(this.vbo);
      gl.deleteVertexArray(this.vao);
      gl.deleteFramebuffer(this.fbo);
    }

    this.compositeCache.clear();
    this.freeRgbaTiles = [];
    this.freeR8Tiles = [];
    this.gpuCache.dispose();
    disposeEffectGlContext(this.gl);
  }

  private initGlResources(): void {
    const gl = this.gl;
    const fbo = gl.createFramebuffer();
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    if (!fbo || !vao || !vbo) {
      if (fbo) gl.deleteFramebuffer(fbo);
      if (vao) gl.deleteVertexArray(vao);
      if (vbo) gl.deleteBuffer(vbo);
      throw new Error('WebGLTileCompositor: failed to allocate WebGL2 FBO/VAO/VBO');
    }
    this.fbo = fbo;
    this.vao = vao;
    this.vbo = vbo;

    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.pingPong = [this.createRgbaTileTexture(), this.createRgbaTileTexture()];

    this.progBlit = compileProgram(gl, BLIT_TILE_VERT_300ES, BLIT_TILE_FRAG_300ES, ['u_dstRectNdc', 'u_uvRect', 'u_src', 'u_premultiply']);

    const blendUniforms = [
      'u_src',
      'u_srcArray',
      'u_srcLayer',
      'u_hasSrc',
      'u_dst',
      'u_opacity',
      'u_blendMode',
      'u_hasStrokeMask',
      'u_strokeMask',
      'u_strokeColor',
      'u_strokeOpacity',
      'u_hasStrokeClip',
      'u_strokeClip',
      'u_hasFloating',
      'u_tileOrigin',
      'u_floatRect',
      'u_floatTex',
      'u_hasFloatLiftMask',
      'u_floatLiftMask',
    ];
    this.progBlend2D = compileProgram(gl, QUAD_VERT_300ES, BLEND_2D_FRAG_300ES, blendUniforms);
    this.progBlendArray = compileProgram(gl, QUAD_VERT_300ES, BLEND_ARRAY_FRAG_300ES, blendUniforms);

    gl.useProgram(this.progBlit.program);
    gl.uniform1i(this.progBlit.uniforms.u_src, 0);
    gl.uniform1i(this.progBlit.uniforms.u_premultiply, this.premultiplyOutput ? 1 : 0);

    for (const prog of [this.progBlend2D, this.progBlendArray]) {
      gl.useProgram(prog.program);
      if (prog === this.progBlend2D) {
        gl.uniform1i(prog.uniforms.u_src, 0);
      } else {
        gl.uniform1i(prog.uniforms.u_srcArray, 0);
      }
      gl.uniform1i(prog.uniforms.u_dst, 1);
      gl.uniform1i(prog.uniforms.u_strokeMask, 2);
      gl.uniform1i(prog.uniforms.u_strokeClip, 3);
      gl.uniform1i(prog.uniforms.u_floatTex, 4);
      gl.uniform1i(prog.uniforms.u_floatLiftMask, 5);
    }

    gl.useProgram(null);
    this.unbindAllTextureUnits();
  }

  private handleContextLostInternal(): void {
    this.contextLost = true;
    this.compositeCache.clear();
    this.freeRgbaTiles = [];
    this.freeR8Tiles = [];
    this.strokeMaskCache.clear();
    this.floatLiftCache.clear();
    this.cachedFloatImages.clear();
    this.patchTileCache.clear();
    this.gpuCache.onContextLost();
    this.options?.onContextLost?.();
  }

  private handleContextRestoredInternal(): void {
    this.contextLost = false;
    this.gpuCache.onContextRestored(this.gl);
    this.initGlResources();
    this.options?.onContextRestored?.();
  }

  private evaluateTileSignature(
    tx: number,
    ty: number,
    key: TileKey,
    scene: RenderScene,
    bottomToTop: readonly RenderLayerSpec[],
    overlays: IndexedOverlays,
    buildSignature: boolean
  ): { hasContribution: boolean; signature: string } {
    const originX = tx * TILE_SIZE;
    const originY = ty * TILE_SIZE;
    const tileW = Math.min(TILE_SIZE, scene.canvasSize.width - originX);
    const tileH = Math.min(TILE_SIZE, scene.canvasSize.height - originY);

    let hasContribution = false;
    let sig = buildSignature ? `${scene.background[0]},${scene.background[1]},${scene.background[2]},${scene.background[3]}` : '';

    for (const layer of bottomToTop) {
      const patch = overlays.patchByLayer.get(layer.id);
      const hasPatchEntry = patch !== undefined && patch.tiles.has(key);
      const patchRaw = hasPatchEntry ? patch.tiles.get(key) : undefined;
      const baseTileId = hasPatchEntry ? undefined : layer.surface.tiles.get(key);

      const stroke = overlays.strokeByLayer.get(layer.id);
      const hasStroke = stroke !== undefined && stroke.getMaskTiles().has(key) && (!stroke.selectionMask || stroke.selectionMask.tiles.has(key));

      const floatOv = overlays.floatByLayer.get(layer.id);
      let hasFloat = false;
      let floatDx = 0;
      let floatDy = 0;
      if (floatOv) {
        const off = floatOv.getOffset();
        floatDx = Math.round(floatOv.origin.x + off.x);
        floatDy = Math.round(floatOv.origin.y + off.y);
        const overlapsLanding =
          originX < floatDx + floatOv.floatingSize.width &&
          originX + tileW > floatDx &&
          originY < floatDy + floatOv.floatingSize.height &&
          originY + tileH > floatDy;
        hasFloat = floatOv.getLiftedMaskTiles().has(key) || overlapsLanding;
      }

      if (!baseTileId && !patchRaw && !hasStroke && !hasFloat) continue;
      hasContribution = true;
      if (!buildSignature) return { hasContribution: true, signature: '' };

      const bmIdx = blendModeToIndex(layer.blendMode);
      let srcTag = '_';
      if (patchRaw) {
        srcTag = `P${this.getPatchBufferId(patchRaw)}`;
      } else if (baseTileId) {
        srcTag = baseTileId;
      }
      sig += `|${layer.id}:${srcTag}:${layer.opacity}:${bmIdx}`;
      if (hasStroke && stroke) {
        const clipId = stroke.selectionMask?.tiles.get(key) ?? '_';
        sig += `:S${stroke.strokeId}@${stroke.getTileRevision(key)}/${clipId}`;
      }
      if (hasFloat && floatOv) {
        const hasLift = floatOv.getLiftedMaskTiles().has(key) ? '1' : '0';
        sig += `:F${floatOv.moveId}@${floatDx},${floatDy}/${hasLift}`;
      }
    }

    return { hasContribution, signature: sig };
  }

  private renderTileToPingPong(
    tx: number,
    ty: number,
    key: TileKey,
    scene: RenderScene,
    bottomToTop: readonly RenderLayerSpec[],
    overlays: IndexedOverlays
  ): { texture: WebGLTexture; drawCalls: number } {
    const pinnedIds = collectTileKeyPinnedIds(key, bottomToTop, overlays);
    const gl = this.gl;
    const originX = tx * TILE_SIZE;
    const originY = ty * TILE_SIZE;
    const tileW = Math.min(TILE_SIZE, scene.canvasSize.width - originX);
    const tileH = Math.min(TILE_SIZE, scene.canvasSize.height - originY);

    let front = this.pingPong[0];
    let back = this.pingPong[1];
    let drawCalls = 0;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, front, 0);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
    gl.clearColor(scene.background[0] / 255, scene.background[1] / 255, scene.background[2] / 255, scene.background[3] / 255);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindVertexArray(this.vao);

    for (const layer of bottomToTop) {
      const patch = overlays.patchByLayer.get(layer.id);
      const hasPatchEntry = patch !== undefined && patch.tiles.has(key);
      const patchRaw = hasPatchEntry ? patch.tiles.get(key) : undefined;
      const baseTileId = hasPatchEntry ? undefined : layer.surface.tiles.get(key);

      const stroke = overlays.strokeByLayer.get(layer.id);
      const strokeRawMask = stroke && (!stroke.selectionMask || stroke.selectionMask.tiles.has(key)) ? stroke.getMaskTiles().get(key) : undefined;

      const floatOv = overlays.floatByLayer.get(layer.id);
      let floatDx = 0;
      let floatDy = 0;
      let isFloatTarget = false;
      if (floatOv) {
        const off = floatOv.getOffset();
        floatDx = Math.round(floatOv.origin.x + off.x);
        floatDy = Math.round(floatOv.origin.y + off.y);
        const overlapsLanding =
          originX < floatDx + floatOv.floatingSize.width &&
          originX + tileW > floatDx &&
          originY < floatDy + floatOv.floatingSize.height &&
          originY + tileH > floatDy;
        isFloatTarget = floatOv.getLiftedMaskTiles().has(key) || overlapsLanding;
      }

      if (!baseTileId && !patchRaw && !strokeRawMask && !isFloatTarget) continue;

      let patchTex: WebGLTexture | undefined;
      let baseSlot: GpuSlotHandle | undefined;
      if (patchRaw) {
        patchTex = this.ensurePatchTileTexture(layer.id, key, patchRaw);
      } else if (baseTileId) {
        baseSlot = this.gpuCache.ensureSlot(baseTileId, pinnedIds);
      }

      let strokeTex: WebGLTexture | null = null;
      let clipTex: WebGLTexture | null = null;
      if (strokeRawMask && stroke) {
        strokeTex = this.ensureStrokeMaskTexture(stroke, key, strokeRawMask);
        if (stroke.selectionMask) {
          const selId = stroke.selectionMask.tiles.get(key);
          const selSlot = selId ? this.gpuCache.ensureSlot(selId, pinnedIds) : undefined;
          clipTex = selSlot?.texture ?? null;
        }
      }

      let floatTex: WebGLTexture | null = null;
      let liftTex: WebGLTexture | null = null;
      if (isFloatTarget && floatOv) {
        floatTex = this.ensureFloatingImageTexture(floatOv);
        const liftRaw = floatOv.getLiftedMaskTiles().get(key);
        liftTex = liftRaw ? this.ensureFloatLiftTexture(floatOv.moveId, key, liftRaw) : null;
      }

      const useArrayProg = !patchTex && baseSlot?.mode === 'array-atlas';
      const blendProg = useArrayProg ? this.progBlendArray : this.progBlend2D;
      gl.useProgram(blendProg.program);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, back, 0);

      gl.activeTexture(gl.TEXTURE0);
      if (patchTex) {
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
        gl.bindTexture(gl.TEXTURE_2D, patchTex);
        gl.uniform1i(blendProg.uniforms.u_hasSrc, 1);
      } else if (baseSlot) {
        gl.uniform1i(blendProg.uniforms.u_hasSrc, 1);
        if (useArrayProg) {
          gl.bindTexture(gl.TEXTURE_2D, null);
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, baseSlot.texture);
          gl.uniform1i(blendProg.uniforms.u_srcLayer, baseSlot.layerIndex);
        } else {
          gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
          gl.bindTexture(gl.TEXTURE_2D, baseSlot.texture);
        }
      } else {
        gl.bindTexture(gl.TEXTURE_2D, null);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
        gl.uniform1i(blendProg.uniforms.u_hasSrc, 0);
      }

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, front);

      gl.uniform1f(blendProg.uniforms.u_opacity, layer.opacity);
      gl.uniform1i(blendProg.uniforms.u_blendMode, blendModeToIndex(layer.blendMode));

      if (strokeTex && stroke) {
        gl.uniform1i(blendProg.uniforms.u_hasStrokeMask, 1);
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, strokeTex);
        gl.uniform4f(
          blendProg.uniforms.u_strokeColor,
          stroke.style.color[0] / 255,
          stroke.style.color[1] / 255,
          stroke.style.color[2] / 255,
          stroke.style.color[3] / 255
        );
        gl.uniform1f(blendProg.uniforms.u_strokeOpacity, stroke.style.opacity);

        gl.uniform1i(blendProg.uniforms.u_hasStrokeClip, clipTex ? 1 : 0);
        gl.activeTexture(gl.TEXTURE3);
        gl.bindTexture(gl.TEXTURE_2D, clipTex);
      } else {
        gl.uniform1i(blendProg.uniforms.u_hasStrokeMask, 0);
        gl.uniform1i(blendProg.uniforms.u_hasStrokeClip, 0);
      }

      if (floatTex && floatOv) {
        gl.uniform1i(blendProg.uniforms.u_hasFloating, 1);
        gl.uniform2f(blendProg.uniforms.u_tileOrigin, originX, originY);
        gl.uniform4f(blendProg.uniforms.u_floatRect, floatDx, floatDy, floatOv.floatingSize.width, floatOv.floatingSize.height);
        gl.activeTexture(gl.TEXTURE4);
        gl.bindTexture(gl.TEXTURE_2D, floatTex);

        gl.uniform1i(blendProg.uniforms.u_hasFloatLiftMask, liftTex ? 1 : 0);
        gl.activeTexture(gl.TEXTURE5);
        gl.bindTexture(gl.TEXTURE_2D, liftTex);
      } else {
        gl.uniform1i(blendProg.uniforms.u_hasFloating, 0);
        gl.uniform1i(blendProg.uniforms.u_hasFloatLiftMask, 0);
      }

      gl.drawArrays(gl.TRIANGLES, 0, 6);
      drawCalls++;

      const tmp = front;
      front = back;
      back = tmp;
    }

    return { texture: front, drawCalls };
  }

  private blitTileToCanvas(tx: number, ty: number, width: number, height: number, texture: WebGLTexture): void {
    const gl = this.gl;
    const originX = tx * TILE_SIZE;
    const originY = ty * TILE_SIZE;
    const tileW = Math.min(TILE_SIZE, width - originX);
    const tileH = Math.min(TILE_SIZE, height - originY);

    const ndcX0 = (originX / width) * 2 - 1;
    const ndcX1 = ((originX + tileW) / width) * 2 - 1;
    const ndcYTop = 1 - (originY / height) * 2;
    const ndcYBottom = 1 - ((originY + tileH) / height) * 2;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.useProgram(this.progBlit.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.uniform4f(this.progBlit.uniforms.u_dstRectNdc, ndcX0, ndcYBottom, ndcX1, ndcYTop);
    gl.uniform4f(this.progBlit.uniforms.u_uvRect, 0, tileH / TILE_SIZE, tileW / TILE_SIZE, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private ensureStrokeMaskTexture(stroke: StrokeOverlayView, key: TileKey, rawMask: Uint8Array): WebGLTexture {
    const cacheKey = `${stroke.strokeId}:${key}`;
    const rev = stroke.getTileRevision(key);
    const existing = this.strokeMaskCache.get(cacheKey);
    if (existing && existing.revision === rev) {
      return existing.texture;
    }

    const tex = existing ? existing.texture : this.acquireR8Tile();
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TILE_SIZE, TILE_SIZE, gl.RED, gl.UNSIGNED_BYTE, rawMask);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.frameOverlayUploads++;

    this.strokeMaskCache.set(cacheKey, {
      strokeId: stroke.strokeId,
      tileKey: key,
      revision: rev,
      texture: tex,
    });
    return tex;
  }

  private ensureFloatLiftTexture(moveId: string, key: TileKey, rawMask: Uint8Array): WebGLTexture {
    const cacheKey = `${moveId}:${key}`;
    const existing = this.floatLiftCache.get(cacheKey);
    if (existing) {
      return existing.texture;
    }

    const tex = this.acquireR8Tile();
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TILE_SIZE, TILE_SIZE, gl.RED, gl.UNSIGNED_BYTE, rawMask);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.frameOverlayUploads++;

    this.floatLiftCache.set(cacheKey, { moveId, texture: tex });
    return tex;
  }

  private ensureFloatingImageTexture(floatOv: FloatingMoveOverlayView): WebGLTexture {
    const existing = this.cachedFloatImages.get(floatOv.moveId);
    if (existing) {
      return existing.texture;
    }

    const w = Math.max(1, floatOv.floatingSize.width);
    const h = Math.max(1, floatOv.floatingSize.height);
    if (w > this.maxTextureSize || h > this.maxTextureSize) {
      throw new Error(`WebGLTileCompositor: floating image (${w}x${h}) exceeds MAX_TEXTURE_SIZE (${this.maxTextureSize})`);
    }

    const gl = this.gl;
    const tex = gl.createTexture();
    if (!tex) throw new Error('WebGLTileCompositor: failed to allocate floating image texture');
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      w,
      h,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      floatOv.floatingPixels.byteLength >= w * h * 4 ? floatOv.floatingPixels : new Uint8Array(w * h * 4)
    );
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.frameOverlayUploads++;

    this.cachedFloatImages.set(floatOv.moveId, { moveId: floatOv.moveId, texture: tex });
    return tex;
  }

  private ensurePatchTileTexture(layerId: string, key: TileKey, rawRgba: Uint8Array): WebGLTexture {
    const cacheKey = `${layerId}:${key}`;
    const existing = this.patchTileCache.get(cacheKey);
    if (existing && existing.rawRef === rawRgba) {
      return existing.texture;
    }

    const tex = existing ? existing.texture : this.acquireRgbaTile();
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, rawRgba);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.frameOverlayUploads++;

    this.patchTileCache.set(cacheKey, {
      layerId,
      tileKey: key,
      rawRef: rawRgba,
      texture: tex,
    });
    return tex;
  }

  private pruneOverlayCaches(overlays: IndexedOverlays): void {
    const activeStrokesById = new Map<string, StrokeOverlayView>();
    for (const s of overlays.strokeByLayer.values()) activeStrokesById.set(s.strokeId, s);

    for (const [k, entry] of Array.from(this.strokeMaskCache.entries())) {
      const stroke = activeStrokesById.get(entry.strokeId);
      if (!stroke || !stroke.getMaskTiles().has(entry.tileKey)) {
        this.releaseR8Tile(entry.texture);
        this.strokeMaskCache.delete(k);
      }
    }

    const activeMoveIds = new Set<string>();
    for (const f of overlays.floatByLayer.values()) activeMoveIds.add(f.moveId);

    for (const [k, entry] of Array.from(this.floatLiftCache.entries())) {
      if (!activeMoveIds.has(entry.moveId)) {
        this.releaseR8Tile(entry.texture);
        this.floatLiftCache.delete(k);
      }
    }
    for (const [moveId, entry] of Array.from(this.cachedFloatImages.entries())) {
      if (!activeMoveIds.has(moveId)) {
        if (!this.gl.isContextLost()) {
          this.gl.deleteTexture(entry.texture);
        }
        this.cachedFloatImages.delete(moveId);
      }
    }

    for (const [k, entry] of Array.from(this.patchTileCache.entries())) {
      const patch = overlays.patchByLayer.get(entry.layerId);
      if (!patch || !patch.tiles.get(entry.tileKey)) {
        this.releaseRgbaTile(entry.texture);
        this.patchTileCache.delete(k);
      }
    }
  }

  private releaseAllOverlayCaches(): void {
    for (const entry of this.strokeMaskCache.values()) {
      this.releaseR8Tile(entry.texture);
    }
    this.strokeMaskCache.clear();

    for (const entry of this.floatLiftCache.values()) {
      this.releaseR8Tile(entry.texture);
    }
    this.floatLiftCache.clear();

    if (!this.gl.isContextLost()) {
      for (const entry of this.cachedFloatImages.values()) {
        this.gl.deleteTexture(entry.texture);
      }
    }
    this.cachedFloatImages.clear();

    for (const entry of this.patchTileCache.values()) {
      this.releaseRgbaTile(entry.texture);
    }
    this.patchTileCache.clear();
  }

  private evictCompositeCacheIfNeeded(keepKey: TileKey): void {
    if (this.compositeCache.size < this.maxCompositeTiles) return;
    let oldestKey: TileKey | undefined;
    let oldestSeq = Number.POSITIVE_INFINITY;
    for (const [k, entry] of this.compositeCache.entries()) {
      if (k === keepKey) continue;
      if (entry.lastUsedSeq < oldestSeq) {
        oldestSeq = entry.lastUsedSeq;
        oldestKey = k;
      }
    }
    if (oldestKey !== undefined) {
      const victim = this.compositeCache.get(oldestKey);
      if (victim) {
        this.releaseRgbaTile(victim.texture);
      }
      this.compositeCache.delete(oldestKey);
    }
  }

  private releaseRgbaTile(tex: WebGLTexture): void {
    if (this.freeRgbaTiles.length < MAX_FREE_TILE_POOL) {
      this.freeRgbaTiles.push(tex);
    } else if (!this.gl.isContextLost()) {
      this.gl.deleteTexture(tex);
    }
  }

  private releaseR8Tile(tex: WebGLTexture): void {
    if (this.freeR8Tiles.length < MAX_FREE_TILE_POOL) {
      this.freeR8Tiles.push(tex);
    } else if (!this.gl.isContextLost()) {
      this.gl.deleteTexture(tex);
    }
  }

  private getPatchBufferId(buf: Uint8Array): number {
    let id = this.patchBufferIds.get(buf);
    if (id === undefined) {
      id = this.nextPatchBufferId++;
      this.patchBufferIds.set(buf, id);
    }
    return id;
  }

  private acquireRgbaTile(): WebGLTexture {
    return this.freeRgbaTiles.pop() ?? this.createRgbaTileTexture();
  }

  private acquireR8Tile(): WebGLTexture {
    return this.freeR8Tiles.pop() ?? this.createR8TileTexture();
  }

  private createRgbaTileTexture(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture();
    if (!tex) throw new Error('WebGLTileCompositor: failed to create RGBA8 tile texture');
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, TILE_SIZE, TILE_SIZE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  private createR8TileTexture(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture();
    if (!tex) throw new Error('WebGLTileCompositor: failed to create R8 tile texture');
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8, TILE_SIZE, TILE_SIZE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  private unbindAllTextureUnits(): void {
    const gl = this.gl;
    for (let u = 0; u < 6; u++) {
      gl.activeTexture(gl.TEXTURE0 + u);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    }
    gl.activeTexture(gl.TEXTURE0);
  }
}

const MAX_FREE_TILE_POOL = 128;

interface CachedProgram {
  readonly program: WebGLProgram;
  readonly uniforms: Record<string, WebGLUniformLocation | null>;
}

interface CompositeCacheEntry {
  readonly tx: number;
  readonly ty: number;
  signature: string;
  texture: WebGLTexture;
  lastUsedSeq: number;
}

interface CachedStrokeMaskTile {
  readonly strokeId: string;
  readonly tileKey: TileKey;
  readonly revision: number;
  readonly texture: WebGLTexture;
}

interface CachedFloatLiftTile {
  readonly moveId: string;
  readonly texture: WebGLTexture;
}

interface CachedFloatingImage {
  readonly moveId: string;
  readonly texture: WebGLTexture;
}

interface CachedPatchTile {
  readonly layerId: string;
  readonly tileKey: TileKey;
  readonly rawRef: Uint8Array;
  readonly texture: WebGLTexture;
}

interface IndexedOverlays {
  readonly strokeByLayer: Map<string, StrokeOverlayView>;
  readonly floatByLayer: Map<string, FloatingMoveOverlayView>;
  readonly patchByLayer: Map<string, LayerPatch>;
}

function indexOverlays(overlays?: readonly RenderOverlay[]): IndexedOverlays {
  const strokeByLayer = new Map<string, StrokeOverlayView>();
  const floatByLayer = new Map<string, FloatingMoveOverlayView>();
  const patchByLayer = new Map<string, LayerPatch>();

  if (overlays) {
    for (const ov of overlays) {
      if (ov.kind === 'stroke') {
        strokeByLayer.set(ov.layerId, ov);
      } else if (ov.kind === 'floatingMove') {
        floatByLayer.set(ov.targetLayerId, ov);
      } else {
        patchByLayer.set(ov.layerId, ov);
      }
    }
  }
  return { strokeByLayer, floatByLayer, patchByLayer };
}

function collectVisibleBottomToTop(layers: readonly RenderLayerSpec[]): RenderLayerSpec[] {
  const out: RenderLayerSpec[] = [];
  for (let i = layers.length - 1; i >= 0; i--) {
    const l = layers[i];
    if (l.visible && l.opacity > 0) {
      out.push(l);
    }
  }
  return out;
}

function collectTileKeyPinnedIds(key: TileKey, bottomToTop: readonly RenderLayerSpec[], overlays: IndexedOverlays): Set<TileId> {
  const pinned = new Set<TileId>();
  for (const layer of bottomToTop) {
    const id = layer.surface.tiles.get(key);
    if (id) pinned.add(id);
  }
  for (const stroke of overlays.strokeByLayer.values()) {
    const selId = stroke.selectionMask?.tiles.get(key);
    if (selId) pinned.add(selId);
  }
  return pinned;
}

function compileProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string, uniformNames: readonly string[]): CachedProgram {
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
