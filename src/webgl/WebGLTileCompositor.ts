import {
  blendModeToIndex,
  makeTileKey,
  TILE_RGBA_BYTES,
  TILE_SIZE,
  toUint8ClampedArray,
  type ComposeOptions,
  type ComposeStats,
  type FloatingMoveOverlayView,
  type RenderLayerSpec,
  type RenderScene,
  type StrokeOverlayView,
  type TileId,
  type TileKey,
  type TileProvider,
  type ViewportFilterMode,
} from '../core';
import { CompositeTileCache, type CompositeCacheEntry } from './CompositeTileCache';
import { disposeEffectGlContext } from './effectsWebGL';
import {
  compileProgram,
  computeViewportBackdropColors,
  computeVisibleCanvasRectFromTransform,
  createIdentityViewport,
  createMipmappedTileTexture,
  intersectRects,
  setGlTextureFilter,
  type CachedProgram,
} from './glUtils';
import { GpuTileCache, type GpuCacheMode, type GpuSlotHandle, type GpuTileCacheStats } from './gpuTileCache';
import { indexOverlays, OverlayTextureCache, type IndexedOverlays } from './OverlayTextureCache';
import {
  BLEND_2D_FRAG_300ES,
  BLEND_ARRAY_FRAG_300ES,
  BLIT_VIEWPORT_FRAG_300ES,
  QUAD_VERT_300ES,
  VIEWPORT_BACKDROP_FRAG_300ES,
  VIEWPORT_RECT_VERT_300ES,
} from './shaders';

export interface WebGLTileCompositorOptions {
  readonly gpuCacheMode?: GpuCacheMode;
  readonly maxHotTiles?: number;
  readonly maxCompositeTiles?: number;
  readonly slotsPerPage?: number;
  readonly contextAttributes?: WebGLContextAttributes;
  readonly onContextLost?: () => void;
  readonly onContextRestored?: () => void;
}

interface BlitTileItem {
  readonly tx: number;
  readonly ty: number;
  readonly texW: number;
  readonly texH: number;
  readonly texture: WebGLTexture;
  readonly entry?: CompositeCacheEntry;
  readonly isTransient: boolean;
}

export class WebGLTileCompositor {
  private readonly canvas: HTMLCanvasElement;
  private readonly options?: WebGLTileCompositorOptions;
  private readonly gl: WebGL2RenderingContext;
  private readonly gpuCache: GpuTileCache;
  private readonly compositeCache: CompositeTileCache;
  private readonly overlayCache: OverlayTextureCache;

  private readonly maxTextureSize: number;
  private readonly maxViewportWidth: number;
  private readonly maxViewportHeight: number;
  private readonly premultiplyOutput: boolean;
  private readonly hasDepthBuffer: boolean;

  private readonly camMat3 = new Float32Array(9);

  private fbo!: WebGLFramebuffer;
  private vao!: WebGLVertexArrayObject;
  private vbo!: WebGLBuffer;
  private pingPong!: [WebGLTexture, WebGLTexture];

  private progViewportBackdrop!: CachedProgram;
  private progBlitViewport!: CachedProgram;
  private progBlend2D!: CachedProgram;
  private progBlendArray!: CachedProgram;

  private contextLost = false;
  private disposed = false;

  private readonly boundOnContextLost: (event: Event) => void;
  private readonly boundOnContextRestored: () => void;

  constructor(canvas: HTMLCanvasElement, tiles: TileProvider, options?: WebGLTileCompositorOptions) {
    this.canvas = canvas;
    this.options = options;

    const requestedPremultiply = options?.contextAttributes?.premultipliedAlpha ?? true;
    const gl = canvas.getContext('webgl2', {
      preserveDrawingBuffer: false,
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

    const actualAttrs = gl.getContextAttributes();
    this.premultiplyOutput = actualAttrs?.premultipliedAlpha ?? requestedPremultiply;
    this.hasDepthBuffer = Boolean(actualAttrs?.depth);

    this.maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
    const maxRb = Number(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)) || this.maxTextureSize;
    const maxVpDims = gl.getParameter(gl.MAX_VIEWPORT_DIMS) as Int32Array | number[] | null;
    this.maxViewportWidth = Math.min(this.maxTextureSize, maxRb, Number(maxVpDims?.[0]) || this.maxTextureSize);
    this.maxViewportHeight = Math.min(this.maxTextureSize, maxRb, Number(maxVpDims?.[1]) || this.maxTextureSize);

    const maxHotTiles = options?.maxHotTiles ?? 512;
    const maxCompositeTiles = options?.maxCompositeTiles ?? Math.max(128, maxHotTiles);

    this.gpuCache = new GpuTileCache(gl, tiles, {
      mode: options?.gpuCacheMode ?? 'array-atlas',
      maxHotTiles,
      slotsPerPage: options?.slotsPerPage ?? 64,
    });
    this.compositeCache = new CompositeTileCache(gl, maxCompositeTiles);
    this.overlayCache = new OverlayTextureCache(gl, this.maxTextureSize);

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

  resizeViewport(pixelWidth: number, pixelHeight: number): void {
    const w = Math.max(1, Math.min(this.maxViewportWidth, Math.round(pixelWidth)));
    const h = Math.max(1, Math.min(this.maxViewportHeight, Math.round(pixelHeight)));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  resize(width: number, height: number): void {
    this.resizeViewport(width, height);
  }

  invalidateCache(): void {
    this.compositeCache.invalidate();
    this.overlayCache.releaseAll();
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

    const viewport = options?.viewport ?? createIdentityViewport(scene.canvasSize);
    const pixelW = Math.max(1, Math.round(viewport.pixelWidth));
    const pixelH = Math.max(1, Math.round(viewport.pixelHeight));
    const cssW = Math.max(1e-6, viewport.cssWidth);
    const cssH = Math.max(1e-6, viewport.cssHeight);

    this.resizeViewport(pixelW, pixelH);
    this.overlayCache.resetFrameUploads();

    const gl = this.gl;
    const useCache = options?.useCompositeCache ?? true;
    const overlays = indexOverlays(options?.overlays);
    this.overlayCache.prune(overlays);

    const bottomToTop = collectVisibleBottomToTop(scene.layers);
    const sceneUnchanged = useCache && this.compositeCache.beginFrame(scene, bottomToTop, overlays.hasAny);

    const visFromCamera = computeVisibleCanvasRectFromTransform(viewport.transform, cssW, cssH, width, height);
    const vis = intersectRects(visFromCamera, options?.visibleRect);

    const drawW = gl.drawingBufferWidth || pixelW;
    const drawH = gl.drawingBufferHeight || pixelH;

    if (!vis || vis.width <= 0 || vis.height <= 0) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.disable(gl.BLEND);
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.DEPTH_TEST);
      gl.viewport(0, 0, drawW, drawH);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      this.unbindAllTextureUnits();
      gl.bindVertexArray(null);
      return { drawCalls: 0, tilesEvaluated: 0, tilesRecomposed: 0, tilesCacheHit: 0, overlayUploads: this.overlayCache.getFrameUploads() };
    }

    const maxTx = Math.ceil(width / TILE_SIZE) - 1;
    const maxTy = Math.ceil(height / TILE_SIZE) - 1;
    const tx0 = Math.max(0, Math.floor(vis.x / TILE_SIZE));
    const ty0 = Math.max(0, Math.floor(vis.y / TILE_SIZE));
    const tx1 = Math.min(maxTx, Math.ceil((vis.x + vis.width) / TILE_SIZE) - 1);
    const ty1 = Math.min(maxTy, Math.ceil((vis.y + vis.height) / TILE_SIZE) - 1);

    let drawCalls = 0;
    let tilesEvaluated = 0;
    let tilesRecomposed = 0;
    let tilesCacheHit = 0;

    // Phase 1: Evaluate visible tiles and recompose any dirty/uncached tiles offscreen.
    const tilesToBlit: BlitTileItem[] = [];
    const framePinnedKeys = new Set<TileKey>();

    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        tilesEvaluated++;
        const key = makeTileKey(tx, ty);
        const tileW = Math.min(TILE_SIZE, width - tx * TILE_SIZE);
        const tileH = Math.min(TILE_SIZE, height - ty * TILE_SIZE);

        if (sceneUnchanged) {
          const cached = this.compositeCache.getForUnchangedScene(key, tileW, tileH);
          if (cached) {
            tilesCacheHit++;
            framePinnedKeys.add(key);
            tilesToBlit.push({ tx, ty, texW: cached.texW, texH: cached.texH, texture: cached.texture, entry: cached, isTransient: false });
            continue;
          }
          if (this.compositeCache.isKnownEmpty(key)) {
            continue;
          }
        }

        const evalRes = this.evaluateTileSignature(tx, ty, key, scene, bottomToTop, overlays, useCache);
        if (!evalRes.hasContribution) {
          if (useCache) {
            if (sceneUnchanged) {
              this.compositeCache.markKnownEmpty(key);
            } else if (!overlays.hasAny) {
              this.compositeCache.markKnownEmpty(key);
            } else {
              this.compositeCache.deleteStale(key);
            }
          }
          continue;
        }

        if (useCache) {
          const cached = this.compositeCache.getBySignature(key, evalRes.signature, tileW, tileH);
          if (cached) {
            tilesCacheHit++;
            framePinnedKeys.add(key);
            tilesToBlit.push({ tx, ty, texW: cached.texW, texH: cached.texH, texture: cached.texture, entry: cached, isTransient: false });
            continue;
          }
        }

        tilesRecomposed++;
        // Composite cache tiles are always stored premultiplied so hardware mipmaps never develop dark alpha halos.
        const rendered = this.renderTileToPingPong(tx, ty, key, scene, bottomToTop, overlays, true);
        drawCalls += rendered.drawCalls;

        if (useCache) {
          const stored = this.compositeCache.store(
            key,
            tx,
            ty,
            tileW,
            tileH,
            evalRes.signature,
            rendered.texture,
            this.pingPong,
            this.fbo,
            framePinnedKeys
          );
          if (!stored.isTransient) {
            framePinnedKeys.add(key);
          }
          tilesToBlit.push({
            tx,
            ty,
            texW: stored.texW,
            texH: stored.texH,
            texture: stored.texture,
            entry: stored.entry,
            isTransient: stored.isTransient,
          });
        } else {
          const transient = this.compositeCache.createTransientCopy(tileW, tileH, rendered.texture, this.fbo);
          tilesToBlit.push({ tx, ty, texW: tileW, texH: tileH, texture: transient, isTransient: true });
        }
      }
    }

    // Phase 2: Bind default framebuffer once and present tiles + optional backdrop.
    const [a, b, c, d, e, f] = viewport.transform;
    const camMat3 = this.camMat3;
    camMat3[0] = a;
    camMat3[1] = b;
    camMat3[2] = 0;
    camMat3[3] = c;
    camMat3[4] = d;
    camMat3[5] = 0;
    camMat3[6] = e;
    camMat3[7] = f;
    camMat3[8] = 1;

    const backdropColors = computeViewportBackdropColors(scene.background, viewport.backdrop, this.premultiplyOutput);
    const visibleTileCount = (tx1 - tx0 + 1) * (ty1 - ty0 + 1);
    const hasEmptyVisibleTile = tilesToBlit.length < visibleTileCount;
    const useEarlyZ = hasEmptyVisibleTile && tilesToBlit.length > 0 && this.hasDepthBuffer;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DEPTH_TEST);
    gl.viewport(0, 0, drawW, drawH);
    gl.clearColor(0, 0, 0, 0);
    if (useEarlyZ) {
      gl.depthMask(true);
      gl.clearDepth(1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    } else {
      gl.clear(gl.COLOR_BUFFER_BIT);
    }

    gl.bindVertexArray(this.vao);

    const drawBackdropPass = (depthZ: number) => {
      const prog = this.progViewportBackdrop;
      gl.useProgram(prog.program);
      gl.uniform4f(prog.uniforms.u_rect, 0, 0, width, height);
      gl.uniformMatrix3fv(prog.uniforms.u_cam, false, camMat3);
      gl.uniform2f(prog.uniforms.u_vpCssSize, cssW, cssH);
      gl.uniform1f(prog.uniforms.u_depth, depthZ);
      gl.uniform4f(
        prog.uniforms.u_colorA,
        backdropColors.emptyColorA[0],
        backdropColors.emptyColorA[1],
        backdropColors.emptyColorA[2],
        backdropColors.emptyColorA[3]
      );
      gl.uniform4f(
        prog.uniforms.u_colorB,
        backdropColors.emptyColorB[0],
        backdropColors.emptyColorB[1],
        backdropColors.emptyColorB[2],
        backdropColors.emptyColorB[3]
      );
      gl.uniform1f(prog.uniforms.u_checkerSize, backdropColors.emptyCheckerSize);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      drawCalls++;
    };

    const drawTileBlitPass = (depthZ: number) => {
      if (tilesToBlit.length === 0) return;
      const effectiveFilter: ViewportFilterMode = viewport.filter ?? 'nearest';
      const prog = this.progBlitViewport;
      const uRect = prog.uniforms.u_rect;

      gl.useProgram(prog.program);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniformMatrix3fv(prog.uniforms.u_cam, false, camMat3);
      gl.uniform2f(prog.uniforms.u_vpCssSize, cssW, cssH);
      gl.uniform1f(prog.uniforms.u_depth, depthZ);
      gl.uniform1i(prog.uniforms.u_hasBackdrop, backdropColors.tileHasBackdrop ? 1 : 0);
      gl.uniform4f(
        prog.uniforms.u_bdColorA,
        backdropColors.tileBdColorA[0],
        backdropColors.tileBdColorA[1],
        backdropColors.tileBdColorA[2],
        backdropColors.tileBdColorA[3]
      );
      gl.uniform4f(
        prog.uniforms.u_bdColorB,
        backdropColors.tileBdColorB[0],
        backdropColors.tileBdColorB[1],
        backdropColors.tileBdColorB[2],
        backdropColors.tileBdColorB[3]
      );
      gl.uniform1f(prog.uniforms.u_checkerSize, backdropColors.tileCheckerSize);
      gl.uniform1i(prog.uniforms.u_premultiply, this.premultiplyOutput ? 1 : 0);

      for (const item of tilesToBlit) {
        const originX = item.tx * TILE_SIZE;
        const originY = item.ty * TILE_SIZE;

        gl.bindTexture(gl.TEXTURE_2D, item.texture);
        if (item.entry) {
          if (effectiveFilter === 'mipmap' && !item.entry.mipmapValid) {
            gl.generateMipmap(gl.TEXTURE_2D);
            item.entry.mipmapValid = true;
          }
          if (item.entry.filterMode !== effectiveFilter) {
            setGlTextureFilter(gl, effectiveFilter);
            item.entry.filterMode = effectiveFilter;
          }
        } else {
          if (effectiveFilter === 'mipmap') {
            gl.generateMipmap(gl.TEXTURE_2D);
          }
          setGlTextureFilter(gl, effectiveFilter);
        }

        gl.uniform4f(uRect, originX, originY, item.texW, item.texH);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        drawCalls++;

        if (item.isTransient) {
          this.compositeCache.releaseTransient(item.texture, item.texW, item.texH);
        }
      }
    };

    if (!hasEmptyVisibleTile) {
      drawTileBlitPass(0.0);
    } else if (tilesToBlit.length === 0) {
      drawBackdropPass(0.0);
    } else if (useEarlyZ) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      drawTileBlitPass(0.0);
      gl.depthMask(false);
      drawBackdropPass(0.5);
      gl.depthMask(true);
      gl.disable(gl.DEPTH_TEST);
    } else {
      drawBackdropPass(0.0);
      drawTileBlitPass(0.0);
    }

    this.unbindAllTextureUnits();
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    return { drawCalls, tilesEvaluated, tilesRecomposed, tilesCacheHit, overlayUploads: this.overlayCache.getFrameUploads() };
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
    this.overlayCache.prune(overlays);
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

        const rendered = this.renderTileToPingPong(tx, ty, key, scene, bottomToTop, overlays, false);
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

    this.overlayCache.dispose();
    this.compositeCache.dispose();

    const gl = this.gl;
    if (!gl.isContextLost()) {
      gl.deleteTexture(this.pingPong[0]);
      gl.deleteTexture(this.pingPong[1]);
      gl.deleteProgram(this.progViewportBackdrop.program);
      gl.deleteProgram(this.progBlitViewport.program);
      gl.deleteProgram(this.progBlend2D.program);
      gl.deleteProgram(this.progBlendArray.program);
      gl.deleteBuffer(this.vbo);
      gl.deleteVertexArray(this.vao);
      gl.deleteFramebuffer(this.fbo);
    }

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

    this.pingPong = [createMipmappedTileTexture(gl, TILE_SIZE, TILE_SIZE), createMipmappedTileTexture(gl, TILE_SIZE, TILE_SIZE)];

    this.progViewportBackdrop = compileProgram(gl, VIEWPORT_RECT_VERT_300ES, VIEWPORT_BACKDROP_FRAG_300ES, [
      'u_rect',
      'u_cam',
      'u_vpCssSize',
      'u_depth',
      'u_colorA',
      'u_colorB',
      'u_checkerSize',
    ]);
    this.progBlitViewport = compileProgram(gl, VIEWPORT_RECT_VERT_300ES, BLIT_VIEWPORT_FRAG_300ES, [
      'u_rect',
      'u_cam',
      'u_vpCssSize',
      'u_depth',
      'u_src',
      'u_hasBackdrop',
      'u_bdColorA',
      'u_bdColorB',
      'u_checkerSize',
      'u_premultiply',
    ]);

    const blendUniforms = [
      'u_src',
      'u_srcArray',
      'u_srcLayer',
      'u_hasSrc',
      'u_dst',
      'u_opacity',
      'u_blendMode',
      'u_premultiplyOut',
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

    gl.useProgram(this.progBlitViewport.program);
    gl.uniform1i(this.progBlitViewport.uniforms.u_src, 0);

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
    this.compositeCache.onContextLost();
    this.overlayCache.onContextLost();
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
        srcTag = `P${this.overlayCache.getPatchBufferId(patchRaw)}`;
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
    overlays: IndexedOverlays,
    premultiplyFinal: boolean
  ): { texture: WebGLTexture; drawCalls: number } {
    const pinnedIds = collectTileKeyPinnedIds(key, bottomToTop, overlays);
    const gl = this.gl;
    const originX = tx * TILE_SIZE;
    const originY = ty * TILE_SIZE;
    const tileW = Math.min(TILE_SIZE, scene.canvasSize.width - originX);
    const tileH = Math.min(TILE_SIZE, scene.canvasSize.height - originY);
    const useScissor = tileW < TILE_SIZE || tileH < TILE_SIZE;

    let front = this.pingPong[0];
    let back = this.pingPong[1];
    let drawCalls = 0;

    const activePasses: Array<{
      layer: RenderLayerSpec;
      patchRaw: Uint8Array | null | undefined;
      baseTileId: TileId | undefined;
      stroke: StrokeOverlayView | undefined;
      strokeRawMask: Uint8Array | undefined;
      floatOv: FloatingMoveOverlayView | undefined;
      floatDx: number;
      floatDy: number;
      isFloatTarget: boolean;
    }> = [];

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
      activePasses.push({ layer, patchRaw, baseTileId, stroke, strokeRawMask, floatOv, floatDx, floatDy, isFloatTarget });
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, front, 0);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DEPTH_TEST);
    gl.viewport(0, 0, TILE_SIZE, TILE_SIZE);
    if (useScissor) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(0, 0, tileW, tileH);
    } else {
      gl.disable(gl.SCISSOR_TEST);
    }

    const bgA = scene.background[3] / 255;
    const premulEmpty = activePasses.length === 0 && premultiplyFinal ? bgA / 255 : 1 / 255;
    gl.clearColor(scene.background[0] * premulEmpty, scene.background[1] * premulEmpty, scene.background[2] * premulEmpty, bgA);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindVertexArray(this.vao);

    try {
      for (let passIdx = 0; passIdx < activePasses.length; passIdx++) {
        const { layer, patchRaw, baseTileId, stroke, strokeRawMask, floatOv, floatDx, floatDy, isFloatTarget } = activePasses[passIdx];
        const isFinalPass = passIdx === activePasses.length - 1;

        let patchTex: WebGLTexture | undefined;
        let baseSlot: GpuSlotHandle | undefined;
        if (patchRaw) {
          patchTex = this.overlayCache.ensurePatchTile(layer.id, key, patchRaw);
        } else if (baseTileId) {
          baseSlot = this.gpuCache.ensureSlot(baseTileId, pinnedIds);
        }

        let strokeTex: WebGLTexture | null = null;
        let clipTex: WebGLTexture | null = null;
        if (strokeRawMask && stroke) {
          strokeTex = this.overlayCache.ensureStrokeMask(stroke, key, strokeRawMask);
          if (stroke.selectionMask) {
            const selId = stroke.selectionMask.tiles.get(key);
            const selSlot = selId ? this.gpuCache.ensureSlot(selId, pinnedIds) : undefined;
            clipTex = selSlot?.texture ?? null;
          }
        }

        let floatTex: WebGLTexture | null = null;
        let liftTex: WebGLTexture | null = null;
        if (isFloatTarget && floatOv) {
          floatTex = this.overlayCache.ensureFloatingImage(floatOv);
          const liftRaw = floatOv.getLiftedMaskTiles().get(key);
          liftTex = liftRaw ? this.overlayCache.ensureFloatLift(floatOv.moveId, key, liftRaw) : null;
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
        gl.uniform1i(blendProg.uniforms.u_premultiplyOut, isFinalPass && premultiplyFinal ? 1 : 0);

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
    } finally {
      if (useScissor) {
        gl.disable(gl.SCISSOR_TEST);
      }
    }

    return { texture: front, drawCalls };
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
