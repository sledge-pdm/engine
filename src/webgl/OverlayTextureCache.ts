import { TILE_SIZE, type FloatingMoveOverlayView, type LayerPatch, type RenderOverlay, type StrokeOverlayView, type TileKey } from '../core';
import { createSingleLevelTileTexture } from './glUtils';

const MAX_FREE_OVERLAY_TILE_POOL = 128;

export interface IndexedOverlays {
  readonly strokeByLayer: Map<string, StrokeOverlayView>;
  readonly floatByLayer: Map<string, FloatingMoveOverlayView>;
  readonly patchByLayer: Map<string, LayerPatch>;
  readonly hasAny: boolean;
}

export function indexOverlays(overlays?: readonly RenderOverlay[]): IndexedOverlays {
  const strokeByLayer = new Map<string, StrokeOverlayView>();
  const floatByLayer = new Map<string, FloatingMoveOverlayView>();
  const patchByLayer = new Map<string, LayerPatch>();

  let hasAny = false;
  if (overlays && overlays.length > 0) {
    for (const ov of overlays) {
      hasAny = true;
      if (ov.kind === 'stroke') {
        strokeByLayer.set(ov.layerId, ov);
      } else if (ov.kind === 'floatingMove') {
        floatByLayer.set(ov.targetLayerId, ov);
      } else {
        patchByLayer.set(ov.layerId, ov);
      }
    }
  }
  return { strokeByLayer, floatByLayer, patchByLayer, hasAny };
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

/**
 * Manages transient GPU textures for active interactive overlays (Stroke masks, FloatingMove
 * lift masks / floating RGBA images, and LayerPatch previews).
 */
export class OverlayTextureCache {
  private readonly gl: WebGL2RenderingContext;
  private readonly maxTextureSize: number;

  private readonly strokeMaskCache = new Map<string, CachedStrokeMaskTile>();
  private readonly floatLiftCache = new Map<string, CachedFloatLiftTile>();
  private readonly cachedFloatImages = new Map<string, CachedFloatingImage>();
  private readonly patchTileCache = new Map<string, CachedPatchTile>();
  private readonly patchBufferIds = new WeakMap<Uint8Array, number>();
  private nextPatchBufferId = 1;

  private freeRgbaTiles: WebGLTexture[] = [];
  private freeR8Tiles: WebGLTexture[] = [];
  private frameUploads = 0;

  constructor(gl: WebGL2RenderingContext, maxTextureSize: number) {
    this.gl = gl;
    this.maxTextureSize = maxTextureSize;
  }

  resetFrameUploads(): void {
    this.frameUploads = 0;
  }

  getFrameUploads(): number {
    return this.frameUploads;
  }

  getPatchBufferId(buf: Uint8Array): number {
    let id = this.patchBufferIds.get(buf);
    if (id === undefined) {
      id = this.nextPatchBufferId++;
      this.patchBufferIds.set(buf, id);
    }
    return id;
  }

  prune(overlays: IndexedOverlays): void {
    if (this.strokeMaskCache.size === 0 && this.floatLiftCache.size === 0 && this.cachedFloatImages.size === 0 && this.patchTileCache.size === 0) {
      return;
    }

    if (!overlays.hasAny) {
      this.releaseAll();
      return;
    }

    if (this.strokeMaskCache.size > 0) {
      const activeStrokesById = new Map<string, StrokeOverlayView>();
      for (const s of overlays.strokeByLayer.values()) activeStrokesById.set(s.strokeId, s);
      for (const [k, entry] of Array.from(this.strokeMaskCache.entries())) {
        const stroke = activeStrokesById.get(entry.strokeId);
        if (!stroke || !stroke.getMaskTiles().has(entry.tileKey)) {
          this.releaseR8Tile(entry.texture);
          this.strokeMaskCache.delete(k);
        }
      }
    }

    if (this.floatLiftCache.size > 0 || this.cachedFloatImages.size > 0) {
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
    }

    if (this.patchTileCache.size > 0) {
      for (const [k, entry] of Array.from(this.patchTileCache.entries())) {
        const patch = overlays.patchByLayer.get(entry.layerId);
        if (!patch || !patch.tiles.get(entry.tileKey)) {
          this.releaseRgbaTile(entry.texture);
          this.patchTileCache.delete(k);
        }
      }
    }
  }

  ensureStrokeMask(stroke: StrokeOverlayView, key: TileKey, rawMask: Uint8Array): WebGLTexture {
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
    this.frameUploads++;

    this.strokeMaskCache.set(cacheKey, {
      strokeId: stroke.strokeId,
      tileKey: key,
      revision: rev,
      texture: tex,
    });
    return tex;
  }

  ensureFloatLift(moveId: string, key: TileKey, rawMask: Uint8Array): WebGLTexture {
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
    this.frameUploads++;

    this.floatLiftCache.set(cacheKey, { moveId, texture: tex });
    return tex;
  }

  ensureFloatingImage(floatOv: FloatingMoveOverlayView): WebGLTexture {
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
    this.frameUploads++;

    this.cachedFloatImages.set(floatOv.moveId, { moveId: floatOv.moveId, texture: tex });
    return tex;
  }

  ensurePatchTile(layerId: string, key: TileKey, rawRgba: Uint8Array): WebGLTexture {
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
    this.frameUploads++;

    this.patchTileCache.set(cacheKey, {
      layerId,
      tileKey: key,
      rawRef: rawRgba,
      texture: tex,
    });
    return tex;
  }

  releaseAll(options?: { releaseMemory?: boolean }): void {
    const releaseMemory = Boolean(options?.releaseMemory);
    const canDelete = !this.gl.isContextLost();

    for (const entry of this.strokeMaskCache.values()) {
      if (releaseMemory) {
        if (canDelete) this.gl.deleteTexture(entry.texture);
      } else {
        this.releaseR8Tile(entry.texture);
      }
    }
    this.strokeMaskCache.clear();

    for (const entry of this.floatLiftCache.values()) {
      if (releaseMemory) {
        if (canDelete) this.gl.deleteTexture(entry.texture);
      } else {
        this.releaseR8Tile(entry.texture);
      }
    }
    this.floatLiftCache.clear();

    if (canDelete) {
      for (const entry of this.cachedFloatImages.values()) {
        this.gl.deleteTexture(entry.texture);
      }
    }
    this.cachedFloatImages.clear();

    for (const entry of this.patchTileCache.values()) {
      if (releaseMemory) {
        if (canDelete) this.gl.deleteTexture(entry.texture);
      } else {
        this.releaseRgbaTile(entry.texture);
      }
    }
    this.patchTileCache.clear();

    if (releaseMemory) {
      if (canDelete) {
        for (const tex of this.freeRgbaTiles) this.gl.deleteTexture(tex);
        for (const tex of this.freeR8Tiles) this.gl.deleteTexture(tex);
      }
      this.freeRgbaTiles = [];
      this.freeR8Tiles = [];
    }
  }

  onContextLost(): void {
    this.strokeMaskCache.clear();
    this.floatLiftCache.clear();
    this.cachedFloatImages.clear();
    this.patchTileCache.clear();
    this.freeRgbaTiles = [];
    this.freeR8Tiles = [];
  }

  dispose(): void {
    if (!this.gl.isContextLost()) {
      this.releaseAll();
      for (const tex of this.freeRgbaTiles) this.gl.deleteTexture(tex);
      for (const tex of this.freeR8Tiles) this.gl.deleteTexture(tex);
    } else {
      this.onContextLost();
    }
    this.freeRgbaTiles = [];
    this.freeR8Tiles = [];
  }

  private acquireRgbaTile(): WebGLTexture {
    return this.freeRgbaTiles.pop() ?? createSingleLevelTileTexture(this.gl, 'rgba8');
  }

  private acquireR8Tile(): WebGLTexture {
    return this.freeR8Tiles.pop() ?? createSingleLevelTileTexture(this.gl, 'r8');
  }

  private releaseRgbaTile(tex: WebGLTexture): void {
    if (this.freeRgbaTiles.length < MAX_FREE_OVERLAY_TILE_POOL) {
      this.freeRgbaTiles.push(tex);
    } else if (!this.gl.isContextLost()) {
      this.gl.deleteTexture(tex);
    }
  }

  private releaseR8Tile(tex: WebGLTexture): void {
    if (this.freeR8Tiles.length < MAX_FREE_OVERLAY_TILE_POOL) {
      this.freeR8Tiles.push(tex);
    } else if (!this.gl.isContextLost()) {
      this.gl.deleteTexture(tex);
    }
  }
}
