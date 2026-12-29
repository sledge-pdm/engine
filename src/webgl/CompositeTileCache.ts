import {
  TILE_SIZE,
  type BlendMode,
  type RenderLayerSpec,
  type RenderScene,
  type RGBA,
  type SparseTileSurface,
  type TileKey,
  type ViewportFilterMode,
} from '../core';
import { createMipmappedTileTexture, setGlTextureFilter } from './glUtils';

const MAX_FREE_FULL_TILE_POOL = 128;

export interface CompositeCacheEntry {
  readonly tx: number;
  readonly ty: number;
  texW: number;
  texH: number;
  signature: string;
  sceneEpoch: number;
  texture: WebGLTexture;
  mipmapValid: boolean;
  filterMode: ViewportFilterMode;
}

export interface StoredTileResult {
  readonly texture: WebGLTexture;
  readonly texW: number;
  readonly texH: number;
  readonly entry?: CompositeCacheEntry;
  readonly isTransient: boolean;
}

interface LayerSnapshot {
  readonly id: string;
  readonly opacity: number;
  readonly blendMode: BlendMode;
  readonly surface: SparseTileSurface;
}

interface SceneSnapshot {
  readonly width: number;
  readonly height: number;
  readonly bg0: number;
  readonly bg1: number;
  readonly bg2: number;
  readonly bg3: number;
  readonly layers: readonly LayerSnapshot[];
}

/**
 * Manages composited per-tile WebGL textures with:
 * - O(1) LRU via Map insertion order
 * - Exact-size mipmap-capable textures for partial edge tiles
 * - In-frame pinning so tiles queued for blitting are never evicted mid-frame
 * - O(L) scene-unchanged epoch tracking to skip per-tile signature evaluation during camera-only frames
 */
export class CompositeTileCache {
  private readonly gl: WebGL2RenderingContext;
  private readonly maxTiles: number;

  // Insertion order encodes LRU (head = oldest, tail = most recently used).
  private readonly entries = new Map<TileKey, CompositeCacheEntry>();
  private freeFullTiles: WebGLTexture[] = [];

  private sceneEpoch = 0;
  private lastSceneSnapshot: SceneSnapshot | null = null;
  private readonly knownEmptyKeys = new Set<TileKey>();

  private lastCanvasW = 0;
  private lastCanvasH = 0;

  constructor(gl: WebGL2RenderingContext, maxTiles: number) {
    this.gl = gl;
    this.maxTiles = Math.max(16, maxTiles);
  }

  /**
   * Begins a frame and returns whether the scene content (excluding camera/viewport) is unchanged
   * from the previous frame with zero active overlays.
   */
  beginFrame(scene: RenderScene, bottomToTop: readonly RenderLayerSpec[], hasOverlays: boolean): boolean {
    const { width, height } = scene.canvasSize;
    if (this.lastCanvasW !== width || this.lastCanvasH !== height) {
      this.pruneOutOfBounds(width, height);
      this.lastCanvasW = width;
      this.lastCanvasH = height;
    }

    if (!hasOverlays && this.matchesLastScene(scene, bottomToTop)) {
      return true;
    }

    this.sceneEpoch++;
    this.knownEmptyKeys.clear();
    this.lastSceneSnapshot = hasOverlays ? null : captureSceneSnapshot(scene, bottomToTop);
    return false;
  }

  isKnownEmpty(key: TileKey): boolean {
    return this.knownEmptyKeys.has(key);
  }

  markKnownEmpty(key: TileKey): void {
    const stale = this.entries.get(key);
    if (stale) {
      this.releaseTexture(stale.texture, stale.texW, stale.texH);
      this.entries.delete(key);
    }
    this.knownEmptyKeys.add(key);
  }

  deleteStale(key: TileKey): void {
    const stale = this.entries.get(key);
    if (stale) {
      this.releaseTexture(stale.texture, stale.texW, stale.texH);
      this.entries.delete(key);
    }
  }

  /** Fast O(1) lookup when the scene is unchanged from the previous frame. */
  getForUnchangedScene(key: TileKey, tileW: number, tileH: number): CompositeCacheEntry | undefined {
    const entry = this.entries.get(key);
    if (!entry || entry.sceneEpoch !== this.sceneEpoch || entry.texW !== tileW || entry.texH !== tileH) {
      return undefined;
    }
    this.touchMru(key, entry);
    return entry;
  }

  /** Exact signature lookup when the scene changed or overlays are active. */
  getBySignature(key: TileKey, signature: string, tileW: number, tileH: number): CompositeCacheEntry | undefined {
    const entry = this.entries.get(key);
    if (!entry || entry.signature !== signature || entry.texW !== tileW || entry.texH !== tileH) {
      return undefined;
    }
    entry.sceneEpoch = this.sceneEpoch;
    this.touchMru(key, entry);
    return entry;
  }

  /**
   * Stores a freshly rendered ping-pong tile into the cache (zero-copy swap for full 256x256 tiles,
   * exact-dimension copy for partial edge tiles). If the cache is full and every entry is pinned by
   * the current frame, returns a transient texture without evicting or corrupting any pinned entry.
   */
  store(
    key: TileKey,
    tx: number,
    ty: number,
    tileW: number,
    tileH: number,
    signature: string,
    renderedTex: WebGLTexture,
    pingPong: [WebGLTexture, WebGLTexture],
    fbo: WebGLFramebuffer,
    pinnedKeys: ReadonlySet<TileKey>
  ): StoredTileResult {
    const existing = this.entries.get(key);
    if (!existing && this.entries.size >= this.maxTiles) {
      const evicted = this.evictOldestUnpinned(pinnedKeys);
      if (!evicted) {
        // Every cached tile is already queued for blitting in this frame: use a transient copy so
        // previously queued tiles are never overwritten or deleted mid-frame.
        const transient = this.createTransientCopy(tileW, tileH, renderedTex, fbo);
        return { texture: transient, texW: tileW, texH: tileH, isTransient: true };
      }
    }

    const isFullTile = tileW === TILE_SIZE && tileH === TILE_SIZE;
    const gl = this.gl;

    if (!isFullTile) {
      let entry = existing;
      if (!entry) {
        const tex = createMipmappedTileTexture(gl, tileW, tileH);
        entry = {
          tx,
          ty,
          texW: tileW,
          texH: tileH,
          signature,
          sceneEpoch: this.sceneEpoch,
          texture: tex,
          mipmapValid: false,
          filterMode: 'nearest',
        };
        this.entries.set(key, entry);
      } else {
        if (entry.texW !== tileW || entry.texH !== tileH) {
          this.releaseTexture(entry.texture, entry.texW, entry.texH);
          entry.texture = createMipmappedTileTexture(gl, tileW, tileH);
          entry.texW = tileW;
          entry.texH = tileH;
          entry.filterMode = 'nearest';
        }
        entry.signature = signature;
        entry.sceneEpoch = this.sceneEpoch;
        entry.mipmapValid = false;
        this.touchMru(key, entry);
      }

      copyFboRectToTexture(gl, fbo, renderedTex, entry.texture, tileW, tileH);
      return { texture: entry.texture, texW: tileW, texH: tileH, entry, isTransient: false };
    }

    let entry = existing;
    if (!entry) {
      const tex = this.acquireFullTile();
      entry = {
        tx,
        ty,
        texW: TILE_SIZE,
        texH: TILE_SIZE,
        signature,
        sceneEpoch: this.sceneEpoch,
        texture: tex,
        mipmapValid: false,
        filterMode: 'nearest',
      };
      this.entries.set(key, entry);
    } else {
      if (entry.texW !== TILE_SIZE || entry.texH !== TILE_SIZE) {
        this.releaseTexture(entry.texture, entry.texW, entry.texH);
        entry.texture = this.acquireFullTile();
        entry.texW = TILE_SIZE;
        entry.texH = TILE_SIZE;
        entry.filterMode = 'nearest';
      }
      entry.signature = signature;
      entry.sceneEpoch = this.sceneEpoch;
      this.touchMru(key, entry);
    }

    const prevCachedTex = entry.texture;
    const prevFilter = entry.filterMode;
    entry.texture = renderedTex;
    entry.mipmapValid = false;
    entry.filterMode = 'nearest';

    if (prevFilter !== 'nearest') {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, prevCachedTex);
      setGlTextureFilter(gl, 'nearest');
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    if (pingPong[0] === renderedTex) pingPong[0] = prevCachedTex;
    else pingPong[1] = prevCachedTex;

    return { texture: entry.texture, texW: TILE_SIZE, texH: TILE_SIZE, entry, isTransient: false };
  }

  createTransientCopy(tileW: number, tileH: number, renderedTex: WebGLTexture, fbo: WebGLFramebuffer): WebGLTexture {
    const isFull = tileW === TILE_SIZE && tileH === TILE_SIZE;
    const copyTex = isFull ? this.acquireFullTile() : createMipmappedTileTexture(this.gl, tileW, tileH);
    copyFboRectToTexture(this.gl, fbo, renderedTex, copyTex, tileW, tileH);
    return copyTex;
  }

  releaseTransient(tex: WebGLTexture, texW: number, texH: number): void {
    this.releaseTexture(tex, texW, texH);
  }

  invalidate(options?: { releaseMemory?: boolean }): void {
    if (options?.releaseMemory) {
      if (!this.gl.isContextLost()) {
        for (const entry of this.entries.values()) {
          this.gl.deleteTexture(entry.texture);
        }
        for (const tex of this.freeFullTiles) {
          this.gl.deleteTexture(tex);
        }
      }
      this.freeFullTiles = [];
    } else {
      for (const entry of this.entries.values()) {
        this.releaseTexture(entry.texture, entry.texW, entry.texH);
      }
    }
    this.entries.clear();
    this.knownEmptyKeys.clear();
    this.lastSceneSnapshot = null;
    this.sceneEpoch++;
  }

  onContextLost(): void {
    this.entries.clear();
    this.freeFullTiles = [];
    this.knownEmptyKeys.clear();
    this.lastSceneSnapshot = null;
    this.sceneEpoch++;
  }

  dispose(): void {
    if (!this.gl.isContextLost()) {
      for (const entry of this.entries.values()) {
        this.gl.deleteTexture(entry.texture);
      }
      for (const tex of this.freeFullTiles) {
        this.gl.deleteTexture(tex);
      }
    }
    this.entries.clear();
    this.freeFullTiles = [];
    this.knownEmptyKeys.clear();
    this.lastSceneSnapshot = null;
  }

  private pruneOutOfBounds(canvasWidth: number, canvasHeight: number): void {
    const maxTx = Math.ceil(canvasWidth / TILE_SIZE) - 1;
    const maxTy = Math.ceil(canvasHeight / TILE_SIZE) - 1;
    for (const [key, entry] of Array.from(this.entries.entries())) {
      const expectedW = Math.min(TILE_SIZE, canvasWidth - entry.tx * TILE_SIZE);
      const expectedH = Math.min(TILE_SIZE, canvasHeight - entry.ty * TILE_SIZE);
      if (entry.tx > maxTx || entry.ty > maxTy || entry.texW !== expectedW || entry.texH !== expectedH) {
        this.releaseTexture(entry.texture, entry.texW, entry.texH);
        this.entries.delete(key);
      }
    }
  }

  private matchesLastScene(scene: RenderScene, bottomToTop: readonly RenderLayerSpec[]): boolean {
    const snap = this.lastSceneSnapshot;
    if (!snap) return false;
    if (snap.width !== scene.canvasSize.width || snap.height !== scene.canvasSize.height) return false;
    const bg: RGBA = scene.background;
    if (snap.bg0 !== bg[0] || snap.bg1 !== bg[1] || snap.bg2 !== bg[2] || snap.bg3 !== bg[3]) return false;
    if (snap.layers.length !== bottomToTop.length) return false;
    for (let i = 0; i < bottomToTop.length; i++) {
      const prev = snap.layers[i];
      const cur = bottomToTop[i];
      if (prev.id !== cur.id || prev.opacity !== cur.opacity || prev.blendMode !== cur.blendMode || prev.surface !== cur.surface) {
        return false;
      }
    }
    return true;
  }

  private touchMru(key: TileKey, entry: CompositeCacheEntry): void {
    this.entries.delete(key);
    this.entries.set(key, entry);
  }

  private evictOldestUnpinned(pinnedKeys: ReadonlySet<TileKey>): boolean {
    for (const [key, entry] of this.entries) {
      if (pinnedKeys.has(key)) continue;
      this.releaseTexture(entry.texture, entry.texW, entry.texH);
      this.entries.delete(key);
      return true;
    }
    return false;
  }

  private acquireFullTile(): WebGLTexture {
    return this.freeFullTiles.pop() ?? createMipmappedTileTexture(this.gl, TILE_SIZE, TILE_SIZE);
  }

  private releaseTexture(tex: WebGLTexture, texW: number, texH: number): void {
    if (texW === TILE_SIZE && texH === TILE_SIZE && this.freeFullTiles.length < MAX_FREE_FULL_TILE_POOL) {
      if (!this.gl.isContextLost()) {
        const gl = this.gl;
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        setGlTextureFilter(gl, 'nearest');
        gl.bindTexture(gl.TEXTURE_2D, null);
      }
      this.freeFullTiles.push(tex);
    } else if (!this.gl.isContextLost()) {
      this.gl.deleteTexture(tex);
    }
  }
}

function captureSceneSnapshot(scene: RenderScene, bottomToTop: readonly RenderLayerSpec[]): SceneSnapshot {
  const layers: LayerSnapshot[] = new Array(bottomToTop.length);
  for (let i = 0; i < bottomToTop.length; i++) {
    const l = bottomToTop[i];
    layers[i] = { id: l.id, opacity: l.opacity, blendMode: l.blendMode, surface: l.surface };
  }
  return {
    width: scene.canvasSize.width,
    height: scene.canvasSize.height,
    bg0: scene.background[0],
    bg1: scene.background[1],
    bg2: scene.background[2],
    bg3: scene.background[3],
    layers,
  };
}

function copyFboRectToTexture(
  gl: WebGL2RenderingContext,
  fbo: WebGLFramebuffer,
  srcTex: WebGLTexture,
  dstTex: WebGLTexture,
  tileW: number,
  tileH: number
): void {
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, srcTex, 0);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, dstTex);
  gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, tileW, tileH);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}
