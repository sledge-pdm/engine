import { TILE_R8_BYTES, TILE_RGBA_BYTES, TILE_SIZE, type Size2D, type SparseTileSurface, type TileFormat, type TileId, type TileKey } from './types';

export function makeTileKey(tx: number, ty: number): TileKey {
  return `${tx},${ty}`;
}

export function parseTileKey(key: TileKey): { tx: number; ty: number } {
  const comma = key.indexOf(',');
  return {
    tx: Number(key.slice(0, comma)),
    ty: Number(key.slice(comma + 1)),
  };
}

export function createEmptySurface(format: TileFormat = 'rgba8'): SparseTileSurface {
  return {
    tileSize: TILE_SIZE,
    format,
    tiles: new Map<TileKey, TileId>(),
  };
}

export function isBufferAllZero(buf: Uint8Array): boolean {
  const len = buf.byteLength;
  const alignedBytes = len & ~3;
  if (buf.byteOffset % 4 === 0) {
    const u32 = new Uint32Array(buf.buffer, buf.byteOffset, alignedBytes >>> 2);
    for (let i = 0; i < u32.length; i++) {
      if (u32[i] !== 0) return false;
    }
    for (let i = alignedBytes; i < len; i++) {
      if (buf[i] !== 0) return false;
    }
    return true;
  }
  for (let i = 0; i < len; i++) {
    if (buf[i] !== 0) return false;
  }
  return true;
}

export function isRgbaTileTransparent(tileRgba: Uint8Array): boolean {
  for (let i = 3; i < tileRgba.byteLength; i += 4) {
    if (tileRgba[i] !== 0) return false;
  }
  return true;
}

export function sliceRgbaToTiles(
  rgbaTopDown: Uint8Array,
  size: Size2D,
  registerTile: (tileRgba: Uint8Array, tx: number, ty: number) => TileId
): SparseTileSurface {
  const tiles = new Map<TileKey, TileId>();
  const tilesX = Math.ceil(size.width / TILE_SIZE);
  const tilesY = Math.ceil(size.height / TILE_SIZE);

  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      const originX = tx * TILE_SIZE;
      const originY = ty * TILE_SIZE;
      const copyW = Math.min(TILE_SIZE, size.width - originX);
      const copyH = Math.min(TILE_SIZE, size.height - originY);
      if (copyW <= 0 || copyH <= 0) continue;

      const tileBuf = new Uint8Array(TILE_RGBA_BYTES);
      let nonZero = false;
      for (let row = 0; row < copyH; row++) {
        const srcOff = ((originY + row) * size.width + originX) * 4;
        const dstOff = row * TILE_SIZE * 4;
        const slice = rgbaTopDown.subarray(srcOff, srcOff + copyW * 4);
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
      if (!nonZero) continue;
      const id = registerTile(tileBuf, tx, ty);
      tiles.set(makeTileKey(tx, ty), id);
    }
  }
  return { tileSize: TILE_SIZE, format: 'rgba8', tiles };
}

export function sliceR8ToRawTiles(maskTopDown: Uint8Array, size: Size2D, options?: { normalizeTo255?: boolean }): Map<TileKey, Uint8Array> {
  const tiles = new Map<TileKey, Uint8Array>();
  const tilesX = Math.ceil(size.width / TILE_SIZE);
  const tilesY = Math.ceil(size.height / TILE_SIZE);
  const norm = options?.normalizeTo255 ?? false;

  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      const originX = tx * TILE_SIZE;
      const originY = ty * TILE_SIZE;
      const copyW = Math.min(TILE_SIZE, size.width - originX);
      const copyH = Math.min(TILE_SIZE, size.height - originY);
      if (copyW <= 0 || copyH <= 0) continue;

      const tileBuf = new Uint8Array(TILE_R8_BYTES);
      let nonZero = false;
      for (let row = 0; row < copyH; row++) {
        const srcOff = (originY + row) * size.width + originX;
        const dstOff = row * TILE_SIZE;
        for (let col = 0; col < copyW; col++) {
          const v = maskTopDown[srcOff + col];
          if (v !== 0) {
            nonZero = true;
            tileBuf[dstOff + col] = norm ? 255 : v;
          }
        }
      }
      if (!nonZero) continue;
      tiles.set(makeTileKey(tx, ty), tileBuf);
    }
  }
  return tiles;
}

export function sliceR8ToTiles(
  maskTopDown: Uint8Array,
  size: Size2D,
  registerTile: (tileR8: Uint8Array, tx: number, ty: number) => TileId,
  options?: { normalizeTo255?: boolean }
): SparseTileSurface {
  const rawMap = sliceR8ToRawTiles(maskTopDown, size, options);
  const tiles = new Map<TileKey, TileId>();
  for (const [key, tileBuf] of rawMap.entries()) {
    const { tx, ty } = parseTileKey(key);
    tiles.set(key, registerTile(tileBuf, tx, ty));
  }
  return { tileSize: TILE_SIZE, format: 'r8', tiles };
}

export function reassembleRgbaFromTiles(surface: SparseTileSurface, size: Size2D, getTileRgba: (id: TileId) => Uint8Array): Uint8Array {
  const out = new Uint8Array(size.width * size.height * 4);
  for (const [key, id] of surface.tiles.entries()) {
    const { tx, ty } = parseTileKey(key);
    if (tx < 0 || ty < 0) continue;
    const originX = tx * TILE_SIZE;
    const originY = ty * TILE_SIZE;
    const copyW = Math.min(TILE_SIZE, size.width - originX);
    const copyH = Math.min(TILE_SIZE, size.height - originY);
    if (copyW <= 0 || copyH <= 0) continue;

    const tile = getTileRgba(id);
    for (let row = 0; row < copyH; row++) {
      const srcOff = row * TILE_SIZE * 4;
      const dstOff = ((originY + row) * size.width + originX) * 4;
      out.set(tile.subarray(srcOff, srcOff + copyW * 4), dstOff);
    }
  }
  return out;
}

export function reassembleR8FromTiles(
  surface: SparseTileSurface,
  size: Size2D,
  getTileR8: (id: TileId) => Uint8Array,
  options?: { binarizeToOne?: boolean }
): Uint8Array {
  const out = new Uint8Array(size.width * size.height);
  const binarize = options?.binarizeToOne ?? false;
  for (const [key, id] of surface.tiles.entries()) {
    const { tx, ty } = parseTileKey(key);
    if (tx < 0 || ty < 0) continue;
    const originX = tx * TILE_SIZE;
    const originY = ty * TILE_SIZE;
    const copyW = Math.min(TILE_SIZE, size.width - originX);
    const copyH = Math.min(TILE_SIZE, size.height - originY);
    if (copyW <= 0 || copyH <= 0) continue;

    const tile = getTileR8(id);
    for (let row = 0; row < copyH; row++) {
      const srcOff = row * TILE_SIZE;
      const dstOff = (originY + row) * size.width + originX;
      if (binarize) {
        for (let col = 0; col < copyW; col++) {
          if (tile[srcOff + col] !== 0) out[dstOff + col] = 1;
        }
      } else {
        out.set(tile.subarray(srcOff, srcOff + copyW), dstOff);
      }
    }
  }
  return out;
}
