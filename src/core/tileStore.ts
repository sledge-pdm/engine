import type { RGBA } from './color';
import { gzipDeflate, gzipInflate } from './gzip';
import { computeFastChunkIdSync } from './hash';
import {
  isBufferAllZero,
  isRgbaTileTransparent,
  makeTileKey,
  parseTileKey,
  reassembleR8FromTiles,
  reassembleRgbaFromTiles,
  sliceR8ToTiles,
  sliceRgbaToTiles,
} from './tiles';
import {
  TILE_R8_BYTES,
  TILE_RGBA_BYTES,
  TILE_SIZE,
  toUint8Array,
  toUint8ClampedArray,
  type BlobId,
  type RawPixelData,
  type Rect2D,
  type Size2D,
  type SparseTileSurface,
  type TileFormat,
  type TileId,
  type TileKey,
  type TileProvider,
  type V3ChunkPayload,
} from './types';

export interface TileStoreStats {
  readonly tileCount: number;
  readonly blobCount: number;
  readonly rawResidentTiles: number;
  readonly deflatedResidentTiles: number;
  readonly rawBytes: number;
  readonly deflatedBytes: number;
}

export class TileStore implements TileProvider {
  private readonly tiles = new Map<TileId, CpuTileRecord>();
  private readonly blobs = new Map<BlobId, BlobRecord>();

  hasTile(id: TileId): boolean {
    return this.tiles.has(id);
  }

  getTileFormat(id: TileId): TileFormat | undefined {
    return this.tiles.get(id)?.format;
  }

  getRawTile(id: TileId): Uint8Array | undefined {
    const rec = this.tiles.get(id);
    if (!rec) return undefined;
    if (!rec.raw) {
      if (!rec.deflated) return undefined;
      rec.raw = gzipInflate(rec.deflated);
    }
    return rec.raw;
  }

  getRawTileRequired(id: TileId): Uint8Array {
    const raw = this.getRawTile(id);
    if (!raw) {
      throw new Error(`TileStore: missing tile "${id}"`);
    }
    return raw;
  }

  registerTile(rawBytes: Uint8Array, format: TileFormat = 'rgba8'): TileId {
    const expected = expectedTileBytes(format);
    if (rawBytes.byteLength !== expected) {
      throw new Error(`TileStore.registerTile(${format}): expected ${expected} bytes, got ${rawBytes.byteLength}`);
    }
    const baseId = computeFastChunkIdSync(format, rawBytes);
    let id = baseId;
    let suffix = 0;
    while (true) {
      const existing = this.tiles.get(id);
      if (!existing) {
        this.tiles.set(id, {
          id,
          format,
          raw: new Uint8Array(rawBytes),
        });
        return id;
      }
      if (existing.format === format) {
        const existingRaw = this.getRawTile(id);
        if (existingRaw && bytesEqualFast(existingRaw, rawBytes)) {
          return id;
        }
      }
      suffix++;
      id = `${baseId}#${suffix}`;
    }
  }

  registerBlob(bytes: Uint8Array, codec: 'raw' | 'deflate' = 'raw'): BlobId {
    const baseId = computeFastChunkIdSync('blob', bytes);
    let id = baseId;
    let suffix = 0;
    while (true) {
      const existing = this.blobs.get(id);
      if (!existing) {
        this.blobs.set(id, {
          id,
          codec,
          rawSize: bytes.byteLength,
          bytes: codec === 'deflate' ? gzipDeflate(bytes) : new Uint8Array(bytes),
        });
        return id;
      }
      if (existing.rawSize === bytes.byteLength) {
        const existingBytes = this.getBlobBytes(id);
        if (existingBytes && bytesEqualFast(existingBytes, bytes)) {
          return id;
        }
      }
      suffix++;
      id = `${baseId}#${suffix}`;
    }
  }

  getBlobBytes(id: BlobId): Uint8Array | undefined {
    const rec = this.blobs.get(id);
    if (!rec) return undefined;
    return rec.codec === 'deflate' ? gzipInflate(rec.bytes) : new Uint8Array(rec.bytes);
  }

  registerChunk(id: string, chunk: V3ChunkPayload): void {
    if (chunk.kind === 'blob') {
      this.blobs.set(id, {
        id,
        codec: chunk.codec,
        rawSize: chunk.rawSize,
        bytes: new Uint8Array(chunk.bytes),
      });
      return;
    }

    const format: TileFormat = chunk.kind === 'tile-r8' ? 'r8' : 'rgba8';
    if (this.tiles.has(id)) return;
    if (chunk.codec === 'deflate') {
      this.tiles.set(id, {
        id,
        format,
        deflated: new Uint8Array(chunk.bytes),
      });
    } else {
      this.tiles.set(id, {
        id,
        format,
        raw: new Uint8Array(chunk.bytes),
      });
    }
  }

  exportChunk(id: string): V3ChunkPayload {
    const blob = this.blobs.get(id);
    if (blob) {
      return {
        kind: 'blob',
        codec: blob.codec,
        rawSize: blob.rawSize,
        bytes: new Uint8Array(blob.bytes),
      };
    }

    const rec = this.tiles.get(id);
    if (!rec) {
      throw new Error(`TileStore.exportChunk: missing chunk "${id}"`);
    }
    if (!rec.deflated) {
      if (!rec.raw) {
        throw new Error(`TileStore.exportChunk: corrupt tile "${id}"`);
      }
      rec.deflated = gzipDeflate(rec.raw);
    }
    return {
      kind: rec.format === 'r8' ? 'tile-r8' : 'tile-rgba8',
      codec: 'deflate',
      rawSize: expectedTileBytes(rec.format),
      bytes: new Uint8Array(rec.deflated),
    };
  }

  tileizeRgba(rgbaTopDown: RawPixelData, size: Size2D): SparseTileSurface {
    return sliceRgbaToTiles(toUint8Array(rgbaTopDown), size, (tileRgba) => this.registerTile(tileRgba, 'rgba8'));
  }

  tileizeR8(maskTopDown: Uint8Array, size: Size2D, options?: { normalizeTo255?: boolean }): SparseTileSurface {
    return sliceR8ToTiles(maskTopDown, size, (tileR8) => this.registerTile(tileR8, 'r8'), options);
  }

  materializeRgba(surface: SparseTileSurface, size: Size2D): Uint8ClampedArray {
    const raw = reassembleRgbaFromTiles(surface, size, (id) => this.getRawTileRequired(id));
    return toUint8ClampedArray(raw);
  }

  materializeR8(surface: SparseTileSurface, size: Size2D, binarizeToOne = true): Uint8Array {
    return reassembleR8FromTiles(surface, size, (id) => this.getRawTileRequired(id), { binarizeToOne });
  }

  readPixel(surface: SparseTileSurface, canvasSize: Size2D, x: number, y: number): RGBA {
    const px = Math.floor(x);
    const py = Math.floor(y);
    if (px < 0 || py < 0 || px >= canvasSize.width || py >= canvasSize.height) {
      return [0, 0, 0, 0];
    }
    const tx = Math.floor(px / TILE_SIZE);
    const ty = Math.floor(py / TILE_SIZE);
    const tileId = surface.tiles.get(makeTileKey(tx, ty));
    if (!tileId) return [0, 0, 0, 0];

    const raw = this.getRawTile(tileId);
    if (!raw) return [0, 0, 0, 0];
    const lx = px - tx * TILE_SIZE;
    const ly = py - ty * TILE_SIZE;
    const off = (ly * TILE_SIZE + lx) * 4;
    return [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
  }

  applyTilePatch(baseSurface: SparseTileSurface, patchTiles: ReadonlyMap<TileKey, Uint8Array | null>): SparseTileSurface {
    if (patchTiles.size === 0) return baseSurface;
    const nextTiles = new Map(baseSurface.tiles);
    let mutated = false;

    for (const [key, rawTile] of patchTiles.entries()) {
      const prevId = nextTiles.get(key);
      if (!rawTile || (baseSurface.format === 'rgba8' ? isRgbaTileTransparent(rawTile) : isBufferAllZero(rawTile))) {
        if (prevId !== undefined) {
          nextTiles.delete(key);
          mutated = true;
        }
        continue;
      }
      const nextId = this.registerTile(rawTile, baseSurface.format);
      if (nextId !== prevId) {
        nextTiles.set(key, nextId);
        mutated = true;
      }
    }

    if (!mutated) return baseSurface;
    return {
      tileSize: TILE_SIZE,
      format: baseSurface.format,
      tiles: nextTiles,
    };
  }

  patchSurfaceRgba(baseSurface: SparseTileSurface, fullRgbaTopDown: RawPixelData, canvasSize: Size2D, dirtyRect: Rect2D): SparseTileSurface {
    const x0 = Math.max(0, Math.floor(dirtyRect.x));
    const y0 = Math.max(0, Math.floor(dirtyRect.y));
    const x1 = Math.min(canvasSize.width, Math.ceil(dirtyRect.x + dirtyRect.width));
    const y1 = Math.min(canvasSize.height, Math.ceil(dirtyRect.y + dirtyRect.height));
    if (x1 <= x0 || y1 <= y0) return baseSurface;

    const rgba = toUint8Array(fullRgbaTopDown);
    const tx0 = Math.floor(x0 / TILE_SIZE);
    const ty0 = Math.floor(y0 / TILE_SIZE);
    const tx1 = Math.floor((x1 - 1) / TILE_SIZE);
    const ty1 = Math.floor((y1 - 1) / TILE_SIZE);

    const patch = new Map<TileKey, Uint8Array | null>();
    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        const key = makeTileKey(tx, ty);
        const originX = tx * TILE_SIZE;
        const originY = ty * TILE_SIZE;
        const copyW = Math.min(TILE_SIZE, canvasSize.width - originX);
        const copyH = Math.min(TILE_SIZE, canvasSize.height - originY);
        if (copyW <= 0 || copyH <= 0) {
          patch.set(key, null);
          continue;
        }

        const tileBuf = new Uint8Array(TILE_RGBA_BYTES);
        let nonZero = false;
        for (let row = 0; row < copyH; row++) {
          const srcOff = ((originY + row) * canvasSize.width + originX) * 4;
          const dstOff = row * TILE_SIZE * 4;
          const slice = rgba.subarray(srcOff, srcOff + copyW * 4);
          tileBuf.set(slice, dstOff);
          if (!nonZero) {
            for (let i = 3; i < slice.length; i += 4) {
              if (slice[i] !== 0) {
                nonZero = true;
                break;
              }
            }
          }
        }
        patch.set(key, nonZero ? tileBuf : null);
      }
    }

    return this.applyTilePatch(baseSurface, patch);
  }

  patchSurfaceFromDiff(
    baseSurface: SparseTileSurface,
    beforeRgbaTopDown: RawPixelData,
    afterRgbaTopDown: RawPixelData,
    canvasSize: Size2D
  ): SparseTileSurface {
    const before = toUint8Array(beforeRgbaTopDown);
    const after = toUint8Array(afterRgbaTopDown);
    const tilesX = Math.ceil(canvasSize.width / TILE_SIZE);
    const tilesY = Math.ceil(canvasSize.height / TILE_SIZE);
    const patch = new Map<TileKey, Uint8Array | null>();

    for (let ty = 0; ty < tilesY; ty++) {
      for (let tx = 0; tx < tilesX; tx++) {
        const originX = tx * TILE_SIZE;
        const originY = ty * TILE_SIZE;
        const copyW = Math.min(TILE_SIZE, canvasSize.width - originX);
        const copyH = Math.min(TILE_SIZE, canvasSize.height - originY);
        if (copyW <= 0 || copyH <= 0) continue;

        let changed = false;
        for (let row = 0; row < copyH && !changed; row++) {
          const off = ((originY + row) * canvasSize.width + originX) * 4;
          const rowLen = copyW * 4;
          for (let i = 0; i < rowLen; i++) {
            if (before[off + i] !== after[off + i]) {
              changed = true;
              break;
            }
          }
        }
        if (!changed) continue;

        const key = makeTileKey(tx, ty);
        const tileBuf = new Uint8Array(TILE_RGBA_BYTES);
        let nonZero = false;
        for (let row = 0; row < copyH; row++) {
          const srcOff = ((originY + row) * canvasSize.width + originX) * 4;
          const dstOff = row * TILE_SIZE * 4;
          const slice = after.subarray(srcOff, srcOff + copyW * 4);
          tileBuf.set(slice, dstOff);
          if (!nonZero) {
            for (let i = 3; i < slice.length; i += 4) {
              if (slice[i] !== 0) {
                nonZero = true;
                break;
              }
            }
          }
        }
        patch.set(key, nonZero ? tileBuf : null);
      }
    }

    return this.applyTilePatch(baseSurface, patch);
  }

  deleteSelectionInSurface(baseSurface: SparseTileSurface, mask01: Uint8Array, canvasSize: Size2D): SparseTileSurface {
    if (baseSurface.tiles.size === 0) return baseSurface;
    const patch = new Map<TileKey, Uint8Array | null>();

    for (const [key, tileId] of baseSurface.tiles.entries()) {
      const { tx, ty } = parseTileKey(key);
      const originX = tx * TILE_SIZE;
      const originY = ty * TILE_SIZE;
      const copyW = Math.min(TILE_SIZE, canvasSize.width - originX);
      const copyH = Math.min(TILE_SIZE, canvasSize.height - originY);
      if (copyW <= 0 || copyH <= 0) continue;

      let hit = false;
      for (let row = 0; row < copyH && !hit; row++) {
        const mOff = (originY + row) * canvasSize.width + originX;
        for (let col = 0; col < copyW; col++) {
          if (mask01[mOff + col] !== 0) {
            hit = true;
            break;
          }
        }
      }
      if (!hit) continue;

      const srcRaw = this.getRawTile(tileId);
      if (!srcRaw) continue;
      const nextRaw = new Uint8Array(srcRaw);
      let anyRemaining = false;

      for (let row = 0; row < copyH; row++) {
        const mOff = (originY + row) * canvasSize.width + originX;
        const tOff = row * TILE_SIZE * 4;
        for (let col = 0; col < copyW; col++) {
          const pOff = tOff + col * 4;
          if (mask01[mOff + col] !== 0) {
            nextRaw[pOff] = 0;
            nextRaw[pOff + 1] = 0;
            nextRaw[pOff + 2] = 0;
            nextRaw[pOff + 3] = 0;
          } else if (nextRaw[pOff + 3] !== 0) {
            anyRemaining = true;
          }
        }
      }
      patch.set(key, anyRemaining ? nextRaw : null);
    }

    return this.applyTilePatch(baseSurface, patch);
  }

  sweepUnreachable(reachableIds: ReadonlySet<string>): number {
    let freed = 0;
    for (const id of Array.from(this.tiles.keys())) {
      if (!reachableIds.has(id)) {
        this.tiles.delete(id);
        freed++;
      }
    }
    for (const id of Array.from(this.blobs.keys())) {
      if (!reachableIds.has(id)) {
        this.blobs.delete(id);
        freed++;
      }
    }
    return freed;
  }

  clear(): void {
    this.tiles.clear();
    this.blobs.clear();
  }

  getStats(): TileStoreStats {
    let rawResidentTiles = 0;
    let deflatedResidentTiles = 0;
    let rawBytes = 0;
    let deflatedBytes = 0;
    for (const rec of this.tiles.values()) {
      if (rec.raw) {
        rawResidentTiles++;
        rawBytes += rec.raw.byteLength;
      }
      if (rec.deflated) {
        deflatedResidentTiles++;
        deflatedBytes += rec.deflated.byteLength;
      }
    }
    for (const blob of this.blobs.values()) {
      if (blob.codec === 'deflate') {
        deflatedBytes += blob.bytes.byteLength;
      } else {
        rawBytes += blob.bytes.byteLength;
      }
    }
    return {
      tileCount: this.tiles.size,
      blobCount: this.blobs.size,
      rawResidentTiles,
      deflatedResidentTiles,
      rawBytes,
      deflatedBytes,
    };
  }
}

interface CpuTileRecord {
  readonly id: TileId;
  readonly format: TileFormat;
  raw?: Uint8Array;
  deflated?: Uint8Array;
}

interface BlobRecord {
  readonly id: BlobId;
  readonly codec: 'raw' | 'deflate';
  readonly rawSize: number;
  readonly bytes: Uint8Array;
}

function expectedTileBytes(format: TileFormat): number {
  return format === 'rgba8' ? TILE_RGBA_BYTES : TILE_R8_BYTES;
}

function bytesEqualFast(a: Uint8Array, b: Uint8Array): boolean {
  const len = a.byteLength;
  if (len !== b.byteLength) return false;
  if ((a.byteOffset & 3) === 0 && (b.byteOffset & 3) === 0) {
    const wordCount = len >>> 2;
    const wa = new Uint32Array(a.buffer, a.byteOffset, wordCount);
    const wb = new Uint32Array(b.buffer, b.byteOffset, wordCount);
    for (let i = 0; i < wordCount; i++) {
      if (wa[i] !== wb[i]) return false;
    }
    for (let i = wordCount << 2; i < len; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }
  for (let i = 0; i < len; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}
