import { TILE_R8_BYTES, TILE_RGBA_BYTES, TILE_SIZE, type TileFormat, type TileId, type TileProvider } from '../core';

export type GpuCacheMode = 'individual' | 'array-atlas';

export interface GpuSlotHandle {
  readonly mode: GpuCacheMode;
  readonly format: TileFormat;
  readonly texture: WebGLTexture;
  readonly layerIndex: number;
  readonly pageIndex: number;
}

export interface GpuTileCacheOptions {
  readonly mode?: GpuCacheMode;
  readonly maxHotTiles?: number;
  readonly slotsPerPage?: number;
}

export interface GpuTileCacheStats {
  readonly hotRgbaTiles: number;
  readonly hotR8Tiles: number;
  readonly atlasPages: number;
  readonly freePoolSlots: number;
  readonly evictions: number;
  readonly uploads: number;
}

export class GpuTileCache {
  private gl: WebGL2RenderingContext;
  private readonly tiles: TileProvider;
  private readonly mode: GpuCacheMode;
  private readonly maxHotTiles: number;
  private readonly maxHotR8Tiles: number;
  private readonly slotsPerPage: number;

  // Insertion order encodes LRU (head = oldest, tail = most recently used).
  private readonly rgbaEntries = new Map<TileId, GpuSlotHandle>();
  private readonly r8Entries = new Map<TileId, GpuSlotHandle>();

  private freeIndividualRgba: WebGLTexture[] = [];
  private freeIndividualR8: WebGLTexture[] = [];
  private atlasPages: AtlasPage[] = [];

  private evictions = 0;
  private uploads = 0;

  constructor(gl: WebGL2RenderingContext, tiles: TileProvider, options?: GpuTileCacheOptions) {
    this.gl = gl;
    this.tiles = tiles;
    this.mode = options?.mode ?? 'array-atlas';
    this.maxHotTiles = Math.max(16, options?.maxHotTiles ?? 512);
    this.maxHotR8Tiles = Math.max(32, Math.floor(this.maxHotTiles / 2));
    const maxArrayLayers = Number(gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS)) || 256;
    this.slotsPerPage = Math.min(options?.slotsPerPage ?? 64, Math.max(16, maxArrayLayers));
  }

  getMode(): GpuCacheMode {
    return this.mode;
  }

  isHot(id: TileId): boolean {
    return this.rgbaEntries.has(id) || this.r8Entries.has(id);
  }

  ensureSlot(id: TileId, pinnedIds?: ReadonlySet<TileId>): GpuSlotHandle | undefined {
    const existingRgba = this.rgbaEntries.get(id);
    if (existingRgba) {
      this.rgbaEntries.delete(id);
      this.rgbaEntries.set(id, existingRgba);
      return existingRgba;
    }
    const existingR8 = this.r8Entries.get(id);
    if (existingR8) {
      this.r8Entries.delete(id);
      this.r8Entries.set(id, existingR8);
      return existingR8;
    }

    const raw = this.tiles.getRawTile(id);
    if (!raw) return undefined;
    const format = this.tiles.getTileFormat(id) ?? (raw.byteLength === TILE_R8_BYTES ? 'r8' : 'rgba8');
    const expected = format === 'rgba8' ? TILE_RGBA_BYTES : TILE_R8_BYTES;
    if (raw.byteLength < expected) return undefined;

    this.evictIfNeeded(format, pinnedIds);

    const slot = this.acquireSlot(format);
    this.uploadRawToSlot(slot, raw);
    if (format === 'rgba8') {
      this.rgbaEntries.set(id, slot);
    } else {
      this.r8Entries.set(id, slot);
    }
    this.uploads++;
    return slot;
  }

  clear(options?: { releaseMemory?: boolean }): void {
    if (options?.releaseMemory) {
      this.dispose();
      return;
    }
    for (const slot of this.rgbaEntries.values()) {
      this.releaseSlot(slot);
    }
    this.rgbaEntries.clear();
    for (const slot of this.r8Entries.values()) {
      this.releaseSlot(slot);
    }
    this.r8Entries.clear();
  }

  onContextLost(): void {
    this.rgbaEntries.clear();
    this.r8Entries.clear();
    this.freeIndividualRgba = [];
    this.freeIndividualR8 = [];
    this.atlasPages = [];
  }

  onContextRestored(gl: WebGL2RenderingContext): void {
    this.gl = gl;
  }

  getStats(): GpuTileCacheStats {
    const freePoolSlots =
      (this.mode === 'individual' ? this.freeIndividualRgba.length : this.atlasPages.reduce((sum, p) => sum + p.freeLayers.length, 0)) +
      this.freeIndividualR8.length;

    return {
      hotRgbaTiles: this.rgbaEntries.size,
      hotR8Tiles: this.r8Entries.size,
      atlasPages: this.atlasPages.length,
      freePoolSlots,
      evictions: this.evictions,
      uploads: this.uploads,
    };
  }

  dispose(): void {
    const gl = this.gl;
    if (!gl.isContextLost()) {
      for (const slot of this.rgbaEntries.values()) {
        if (slot.mode === 'individual') {
          gl.deleteTexture(slot.texture);
        }
      }
      for (const slot of this.r8Entries.values()) {
        gl.deleteTexture(slot.texture);
      }
      for (const tex of this.freeIndividualRgba) gl.deleteTexture(tex);
      for (const tex of this.freeIndividualR8) gl.deleteTexture(tex);
      for (const page of this.atlasPages) gl.deleteTexture(page.texture);
    }
    this.rgbaEntries.clear();
    this.r8Entries.clear();
    this.freeIndividualRgba = [];
    this.freeIndividualR8 = [];
    this.atlasPages = [];
  }

  private evictIfNeeded(format: TileFormat, pinnedIds?: ReadonlySet<TileId>): void {
    const map = format === 'rgba8' ? this.rgbaEntries : this.r8Entries;
    const limit = format === 'rgba8' ? this.maxHotTiles : this.maxHotR8Tiles;
    if (map.size < limit) return;

    let needed = map.size - limit + 1;
    for (const [id, slot] of map) {
      if (needed <= 0) break;
      if (pinnedIds?.has(id)) continue;
      this.releaseSlot(slot);
      map.delete(id);
      this.evictions++;
      needed--;
    }
  }

  private uploadRawToSlot(slot: GpuSlotHandle, rawTopDown: Uint8Array): void {
    const gl = this.gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.activeTexture(gl.TEXTURE0);
    if (slot.format === 'r8') {
      gl.bindTexture(gl.TEXTURE_2D, slot.texture);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TILE_SIZE, TILE_SIZE, gl.RED, gl.UNSIGNED_BYTE, rawTopDown);
      gl.bindTexture(gl.TEXTURE_2D, null);
    } else if (slot.mode === 'individual') {
      gl.bindTexture(gl.TEXTURE_2D, slot.texture);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TILE_SIZE, TILE_SIZE, gl.RGBA, gl.UNSIGNED_BYTE, rawTopDown);
      gl.bindTexture(gl.TEXTURE_2D, null);
    } else {
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, slot.texture);
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, slot.layerIndex, TILE_SIZE, TILE_SIZE, 1, gl.RGBA, gl.UNSIGNED_BYTE, rawTopDown);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    }
  }

  private acquireSlot(format: TileFormat): GpuSlotHandle {
    const gl = this.gl;
    if (format === 'r8') {
      const reused = this.freeIndividualR8.pop();
      if (reused) {
        return { mode: 'individual', format: 'r8', texture: reused, layerIndex: 0, pageIndex: 0 };
      }
      const tex = gl.createTexture();
      if (!tex) throw new Error('GpuTileCache: failed to allocate R8 texture');
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8, TILE_SIZE, TILE_SIZE);
      gl.bindTexture(gl.TEXTURE_2D, null);
      return { mode: 'individual', format: 'r8', texture: tex, layerIndex: 0, pageIndex: 0 };
    }

    if (this.mode === 'individual') {
      const reused = this.freeIndividualRgba.pop();
      if (reused) {
        return { mode: 'individual', format: 'rgba8', texture: reused, layerIndex: 0, pageIndex: 0 };
      }
      const tex = gl.createTexture();
      if (!tex) throw new Error('GpuTileCache: failed to allocate RGBA8 texture');
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, TILE_SIZE, TILE_SIZE);
      gl.bindTexture(gl.TEXTURE_2D, null);
      return { mode: 'individual', format: 'rgba8', texture: tex, layerIndex: 0, pageIndex: 0 };
    }

    for (const page of this.atlasPages) {
      const layerIndex = page.freeLayers.pop();
      if (layerIndex !== undefined) {
        return {
          mode: 'array-atlas',
          format: 'rgba8',
          texture: page.texture,
          layerIndex,
          pageIndex: page.pageIndex,
        };
      }
    }

    const pageIndex = this.atlasPages.length;
    const tex = gl.createTexture();
    if (!tex) throw new Error('GpuTileCache: failed to allocate TEXTURE_2D_ARRAY atlas page');
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, TILE_SIZE, TILE_SIZE, this.slotsPerPage);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);

    const freeLayers: number[] = [];
    for (let i = this.slotsPerPage - 1; i >= 1; i--) {
      freeLayers.push(i);
    }
    this.atlasPages.push({ pageIndex, texture: tex, freeLayers });
    return {
      mode: 'array-atlas',
      format: 'rgba8',
      texture: tex,
      layerIndex: 0,
      pageIndex,
    };
  }

  private releaseSlot(slot: GpuSlotHandle): void {
    if (slot.format === 'r8') {
      this.freeIndividualR8.push(slot.texture);
    } else if (slot.mode === 'individual') {
      this.freeIndividualRgba.push(slot.texture);
    } else {
      const page = this.atlasPages[slot.pageIndex];
      if (page) page.freeLayers.push(slot.layerIndex);
    }
  }
}

interface AtlasPage {
  readonly pageIndex: number;
  readonly texture: WebGLTexture;
  readonly freeLayers: number[];
}
