import { makeTileKey, parseTileKey, sliceR8ToRawTiles } from './tiles';
import {
  TILE_RGBA_BYTES,
  TILE_SIZE,
  toUint8Array,
  type FloatingMoveOverlayView,
  type LayerPatch,
  type RawPixelData,
  type Rect2D,
  type Size2D,
  type SparseTileSurface,
  type TileKey,
  type TileProvider,
  type Vec2,
} from './types';

export interface FloatingMoveOptions {
  readonly targetLayerId: string;
  readonly canvasSize: Size2D;
  readonly liftedMask?: Uint8Array | null;
  readonly liftBounds: Rect2D;
  readonly floatingPixels: RawPixelData;
  readonly floatingSize: Size2D;
  readonly origin: Vec2;
  readonly offset?: Vec2;
}

let nextFloatingMoveSeq = 1;

export class FloatingMove implements FloatingMoveOverlayView {
  readonly kind = 'floatingMove' as const;
  readonly moveId = `fm_${nextFloatingMoveSeq++}`;
  readonly targetLayerId: string;
  readonly canvasSize: Size2D;
  readonly liftBounds: Rect2D;
  readonly floatingPixels: Uint8Array;
  readonly floatingSize: Size2D;
  readonly origin: Vec2;

  private readonly liftedMaskTiles: ReadonlyMap<TileKey, Uint8Array>;
  private offset: Vec2;
  private revision = 0;

  constructor(options: FloatingMoveOptions) {
    this.targetLayerId = options.targetLayerId;
    this.canvasSize = { width: options.canvasSize.width, height: options.canvasSize.height };
    this.liftBounds = { ...options.liftBounds };
    const srcView = toUint8Array(options.floatingPixels);
    this.floatingPixels = new Uint8Array(srcView);
    this.floatingSize = { width: options.floatingSize.width, height: options.floatingSize.height };
    this.origin = { x: options.origin.x, y: options.origin.y };
    this.offset = options.offset ? { x: options.offset.x, y: options.offset.y } : { x: 0, y: 0 };
    this.liftedMaskTiles = options.liftedMask
      ? sliceR8ToRawTiles(options.liftedMask, this.canvasSize, { normalizeTo255: true })
      : new Map<TileKey, Uint8Array>();
  }

  getOffset(): Vec2 {
    return { x: this.offset.x, y: this.offset.y };
  }

  setOffset(nextOffset: Vec2): void {
    if (this.offset.x === nextOffset.x && this.offset.y === nextOffset.y) return;
    this.offset = { x: nextOffset.x, y: nextOffset.y };
    this.revision++;
  }

  moveDelta(delta: Vec2): Vec2 {
    this.setOffset({ x: this.offset.x + delta.x, y: this.offset.y + delta.y });
    return this.getOffset();
  }

  getLiftedMaskTiles(): ReadonlyMap<TileKey, Uint8Array> {
    return this.liftedMaskTiles;
  }

  createPatch(tiles: TileProvider, baseSurface: SparseTileSurface): LayerPatch {
    const dirtyKeys = new Set<TileKey>();
    for (const key of this.liftedMaskTiles.keys()) {
      dirtyKeys.add(key);
    }

    const dx = Math.round(this.origin.x + this.offset.x);
    const dy = Math.round(this.origin.y + this.offset.y);
    const landX0 = Math.max(0, dx);
    const landY0 = Math.max(0, dy);
    const landX1 = Math.min(this.canvasSize.width, dx + this.floatingSize.width);
    const landY1 = Math.min(this.canvasSize.height, dy + this.floatingSize.height);

    if (landX1 > landX0 && landY1 > landY0) {
      const tx0 = Math.floor(landX0 / TILE_SIZE);
      const ty0 = Math.floor(landY0 / TILE_SIZE);
      const tx1 = Math.floor((landX1 - 1) / TILE_SIZE);
      const ty1 = Math.floor((landY1 - 1) / TILE_SIZE);
      for (let ty = ty0; ty <= ty1; ty++) {
        for (let tx = tx0; tx <= tx1; tx++) {
          dirtyKeys.add(makeTileKey(tx, ty));
        }
      }
    }

    const outTiles = new Map<TileKey, Uint8Array | null>();

    for (const key of dirtyKeys) {
      const { tx, ty } = parseTileKey(key);
      const originX = tx * TILE_SIZE;
      const originY = ty * TILE_SIZE;
      const validW = Math.min(TILE_SIZE, this.canvasSize.width - originX);
      const validH = Math.min(TILE_SIZE, this.canvasSize.height - originY);
      if (validW <= 0 || validH <= 0) continue;

      const baseTileId = baseSurface.tiles.get(key);
      const baseRaw = baseTileId ? tiles.getRawTile(baseTileId) : undefined;
      const dst = baseRaw ? new Uint8Array(baseRaw) : new Uint8Array(TILE_RGBA_BYTES);

      const liftMask = this.liftedMaskTiles.get(key);
      if (liftMask) {
        for (let ly = 0; ly < validH; ly++) {
          const mRow = ly * TILE_SIZE;
          const pRow = mRow * 4;
          for (let lx = 0; lx < validW; lx++) {
            if (liftMask[mRow + lx] > 127) {
              const o = pRow + lx * 4;
              dst[o] = 0;
              dst[o + 1] = 0;
              dst[o + 2] = 0;
              dst[o + 3] = 0;
            }
          }
        }
      }

      const ix0 = Math.max(originX, landX0);
      const iy0 = Math.max(originY, landY0);
      const ix1 = Math.min(originX + validW, landX1);
      const iy1 = Math.min(originY + validH, landY1);

      if (ix1 > ix0 && iy1 > iy0) {
        for (let gy = iy0; gy < iy1; gy++) {
          const sy = gy - dy;
          const ly = gy - originY;
          const srcRow = sy * this.floatingSize.width;
          const dstRow = ly * TILE_SIZE;
          for (let gx = ix0; gx < ix1; gx++) {
            const sx = gx - dx;
            const lx = gx - originX;
            const sOff = (srcRow + sx) * 4;
            const sa8 = this.floatingPixels[sOff + 3];
            if (sa8 === 0) continue;

            const dOff = (dstRow + lx) * 4;
            const sa = sa8 / 255;
            const da = dst[dOff + 3] / 255;
            const outA = sa + da * (1 - sa);
            if (outA <= 0) continue;

            const invSa = 1 - sa;
            dst[dOff] = Math.min(255, Math.round((this.floatingPixels[sOff] * sa + dst[dOff] * da * invSa) / outA));
            dst[dOff + 1] = Math.min(255, Math.round((this.floatingPixels[sOff + 1] * sa + dst[dOff + 1] * da * invSa) / outA));
            dst[dOff + 2] = Math.min(255, Math.round((this.floatingPixels[sOff + 2] * sa + dst[dOff + 2] * da * invSa) / outA));
            dst[dOff + 3] = Math.min(255, Math.round(outA * 255));
          }
        }
      }

      let hasVisible = false;
      for (let i = 3; i < dst.byteLength; i += 4) {
        if (dst[i] !== 0) {
          hasVisible = true;
          break;
        }
      }
      outTiles.set(key, hasVisible ? dst : null);
    }

    return {
      kind: 'layerPatch',
      layerId: this.targetLayerId,
      tiles: outTiles,
      revision: this.revision,
    };
  }
}
