import { makeTileKey } from './tiles';
import {
  TILE_R8_BYTES,
  TILE_RGBA_BYTES,
  TILE_SIZE,
  type BrushShape,
  type BrushStyle,
  type LayerPatch,
  type Size2D,
  type SparseTileSurface,
  type StrokeOverlayView,
  type TileKey,
  type TileProvider,
  type Vec2,
} from './types';

export interface BrushBitmaskShape {
  readonly width: number;
  readonly height: number;
  readonly offsetX: number;
  readonly offsetY: number;
  readonly mask: Uint8Array;
  readonly prePositionTransform: (pos: Vec2) => Vec2;
}

export function buildBrushPointBitmask(shape: BrushShape, rawSize: number): BrushBitmaskShape {
  const size = Math.max(1, Math.round(rawSize));
  const isEven = size % 2 === 0;
  const isSquare = shape === 'square';
  const extent = isSquare ? (size - 1) / 2 : size / 2;

  const prePositionTransform = isEven
    ? (pos: Vec2): Vec2 => ({ x: Math.round(pos.x), y: Math.round(pos.y) })
    : (pos: Vec2): Vec2 => ({ x: Math.round(pos.x - 0.5), y: Math.round(pos.y - 0.5) });

  const halfSpan = Math.floor(size / 2);
  const centerX = isEven ? halfSpan : halfSpan + 0.5;
  const centerY = isEven ? halfSpan : halfSpan + 0.5;
  const offsetX = -halfSpan;
  const offsetY = -halfSpan;

  const mask = new Uint8Array(size * size);
  const eps = 1e-5;
  for (let y = 0; y < size; y++) {
    const py = y + 0.5;
    for (let x = 0; x < size; x++) {
      const px = x + 0.5;
      const inside = isSquare
        ? Math.max(Math.abs(px - centerX), Math.abs(py - centerY)) <= extent + eps
        : Math.hypot(px - centerX, py - centerY) <= extent + eps;
      if (inside) {
        mask[y * size + x] = 1;
      }
    }
  }

  return {
    width: size,
    height: size,
    offsetX,
    offsetY,
    mask,
    prePositionTransform,
  };
}

export interface StrokeOptions {
  readonly layerId: string;
  readonly style: BrushStyle;
  readonly canvasSize: Size2D;
  readonly selectionMask?: SparseTileSurface | null;
}

let nextStrokeSeq = 1;

export class Stroke implements StrokeOverlayView {
  readonly kind = 'stroke' as const;
  readonly strokeId = `stroke_${nextStrokeSeq++}`;
  readonly layerId: string;
  readonly style: BrushStyle;
  readonly canvasSize: Size2D;
  readonly selectionMask: SparseTileSurface | null;

  private readonly maskTiles = new Map<TileKey, Uint8Array>();
  private readonly tileRevisions = new Map<TileKey, number>();
  private revision = 0;

  constructor(options: StrokeOptions) {
    this.layerId = options.layerId;
    this.style = {
      shape: options.style.shape,
      color: [options.style.color[0], options.style.color[1], options.style.color[2], options.style.color[3]],
      size: options.style.size,
      opacity: options.style.opacity,
    };
    this.canvasSize = { width: options.canvasSize.width, height: options.canvasSize.height };
    this.selectionMask = options.selectionMask ?? null;
  }

  hasMask(): boolean {
    return this.maskTiles.size > 0;
  }

  getRevision(): number {
    return this.revision;
  }

  getMaskTiles(): ReadonlyMap<TileKey, Uint8Array> {
    return this.maskTiles;
  }

  getTileRevision(key: TileKey): number {
    return this.tileRevisions.get(key) ?? 0;
  }

  reset(): void {
    if (this.maskTiles.size === 0) return;
    for (const key of this.maskTiles.keys()) {
      this.tileRevisions.set(key, (this.tileRevisions.get(key) ?? 0) + 1);
    }
    this.maskTiles.clear();
    this.revision++;
  }

  stampPoint(pt: Vec2): void {
    const size = this.style.size;
    if (size <= 0) return;
    const isSquare = this.style.shape === 'square';
    const extent = isSquare ? (size - 1) / 2 : size / 2;
    if (extent < 0) return;

    const center = alignBrushPoint(pt, size);
    const pad = (isSquare ? extent + 0.5 : extent) + 1;
    const bounds = clampPixelBounds(center.x - pad, center.y - pad, center.x + pad, center.y + pad, this.canvasSize);
    if (!bounds) return;

    const tx0 = Math.floor(bounds.x0 / TILE_SIZE);
    const ty0 = Math.floor(bounds.y0 / TILE_SIZE);
    const tx1 = Math.floor((bounds.x1 - 1) / TILE_SIZE);
    const ty1 = Math.floor((bounds.y1 - 1) / TILE_SIZE);
    let anyTouched = false;

    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        const key = makeTileKey(tx, ty);
        if (this.selectionMask && !this.selectionMask.tiles.has(key)) continue;

        const originX = tx * TILE_SIZE;
        const originY = ty * TILE_SIZE;
        const lx0 = Math.max(0, bounds.x0 - originX);
        const ly0 = Math.max(0, bounds.y0 - originY);
        const lx1 = Math.min(TILE_SIZE, bounds.x1 - originX);
        const ly1 = Math.min(TILE_SIZE, bounds.y1 - originY);
        if (lx1 <= lx0 || ly1 <= ly0) continue;

        let tile = this.maskTiles.get(key);
        let tileModified = false;

        for (let ly = ly0; ly < ly1; ly++) {
          const fy = originY + ly + 0.5;
          const dy = Math.abs(fy - center.y);
          const rowOff = ly * TILE_SIZE;
          for (let lx = lx0; lx < lx1; lx++) {
            const fx = originX + lx + 0.5;
            const dx = Math.abs(fx - center.x);
            const inside = isSquare ? Math.max(dx, dy) <= extent + 1e-6 : Math.hypot(dx, dy) <= extent + 1e-6;
            if (!inside) continue;
            if (!tile) {
              tile = new Uint8Array(TILE_R8_BYTES);
              this.maskTiles.set(key, tile);
            }
            if (tile[rowOff + lx] !== 255) {
              tile[rowOff + lx] = 255;
              tileModified = true;
            }
          }
        }

        if (tileModified) {
          this.tileRevisions.set(key, (this.tileRevisions.get(key) ?? 0) + 1);
          anyTouched = true;
        }
      }
    }

    if (anyTouched) {
      this.revision++;
    }
  }

  stampSegment(from: Vec2, to: Vec2): void {
    const size = this.style.size;
    if (size <= 0) return;
    const isSquare = this.style.shape === 'square';
    const extent = isSquare ? (size - 1) / 2 : size / 2;
    if (extent < 0) return;

    const p0 = alignBrushPoint(from, size);
    const p1 = alignBrushPoint(to, size);
    const segDx = p1.x - p0.x;
    const segDy = p1.y - p0.y;
    const segLenSq = segDx * segDx + segDy * segDy;
    const segLen = Math.sqrt(segLenSq);

    let pad = extent + 1;
    if (isSquare) {
      pad = (segLen > 0 ? extent * ((Math.abs(segDx) + Math.abs(segDy)) / segLen) : extent) + 2;
    }

    const bounds = clampPixelBounds(
      Math.min(p0.x, p1.x) - pad,
      Math.min(p0.y, p1.y) - pad,
      Math.max(p0.x, p1.x) + pad,
      Math.max(p0.y, p1.y) + pad,
      this.canvasSize
    );
    if (!bounds) return;

    const tx0 = Math.floor(bounds.x0 / TILE_SIZE);
    const ty0 = Math.floor(bounds.y0 / TILE_SIZE);
    const tx1 = Math.floor((bounds.x1 - 1) / TILE_SIZE);
    const ty1 = Math.floor((bounds.y1 - 1) / TILE_SIZE);
    let anyTouched = false;

    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) {
        const key = makeTileKey(tx, ty);
        if (this.selectionMask && !this.selectionMask.tiles.has(key)) continue;

        const originX = tx * TILE_SIZE;
        const originY = ty * TILE_SIZE;
        const lx0 = Math.max(0, bounds.x0 - originX);
        const ly0 = Math.max(0, bounds.y0 - originY);
        const lx1 = Math.min(TILE_SIZE, bounds.x1 - originX);
        const ly1 = Math.min(TILE_SIZE, bounds.y1 - originY);
        if (lx1 <= lx0 || ly1 <= ly0) continue;

        let tile = this.maskTiles.get(key);
        let tileModified = false;

        for (let ly = ly0; ly < ly1; ly++) {
          const fy = originY + ly + 0.5;
          const rowOff = ly * TILE_SIZE;
          for (let lx = lx0; lx < lx1; lx++) {
            const fx = originX + lx + 0.5;
            const inside = isSquare
              ? testSquareSegment(fx, fy, p0.x, p0.y, segDx, segDy, segLen, extent)
              : testCircleSegment(fx, fy, p0.x, p0.y, segDx, segDy, segLenSq, extent);
            if (!inside) continue;
            if (!tile) {
              tile = new Uint8Array(TILE_R8_BYTES);
              this.maskTiles.set(key, tile);
            }
            if (tile[rowOff + lx] !== 255) {
              tile[rowOff + lx] = 255;
              tileModified = true;
            }
          }
        }

        if (tileModified) {
          this.tileRevisions.set(key, (this.tileRevisions.get(key) ?? 0) + 1);
          anyTouched = true;
        }
      }
    }

    if (anyTouched) {
      this.revision++;
    }
  }

  createPatch(tiles: TileProvider, baseSurface: SparseTileSurface): LayerPatch {
    const outTiles = new Map<TileKey, Uint8Array | null>();
    if (this.maskTiles.size === 0) {
      return { kind: 'layerPatch', layerId: this.layerId, tiles: outTiles, revision: this.revision };
    }

    const [cr, cg, cb, ca] = this.style.color;
    const opacity = clamp01(this.style.opacity);

    for (const [key, strokeMask] of this.maskTiles.entries()) {
      const selTileId = this.selectionMask ? this.selectionMask.tiles.get(key) : undefined;
      if (this.selectionMask && !selTileId) continue;
      const selRaw = selTileId ? tiles.getRawTile(selTileId) : undefined;
      if (this.selectionMask && !selRaw) continue;

      const baseTileId = baseSurface.tiles.get(key);
      const baseRaw = baseTileId ? tiles.getRawTile(baseTileId) : undefined;
      const dst = baseRaw ? new Uint8Array(baseRaw) : new Uint8Array(TILE_RGBA_BYTES);

      let modified = false;
      let hasVisible = false;

      for (let i = 0; i < TILE_R8_BYTES; i++) {
        const o = i * 4;
        const m = strokeMask[i];
        if (m === 0 || (selRaw && selRaw[i] === 0)) {
          if (dst[o + 3] !== 0) hasVisible = true;
          continue;
        }

        const maskNorm = (m / 255) * (selRaw ? selRaw[i] / 255 : 1);
        const t = opacity * maskNorm;
        if (t <= 0) {
          if (dst[o + 3] !== 0) hasVisible = true;
          continue;
        }

        const nr = clamp255(dst[o] + (cr - dst[o]) * t);
        const ng = clamp255(dst[o + 1] + (cg - dst[o + 1]) * t);
        const nb = clamp255(dst[o + 2] + (cb - dst[o + 2]) * t);
        const na = clamp255(dst[o + 3] + (ca - dst[o + 3]) * t);

        if (nr !== dst[o] || ng !== dst[o + 1] || nb !== dst[o + 2] || na !== dst[o + 3]) {
          dst[o] = nr;
          dst[o + 1] = ng;
          dst[o + 2] = nb;
          dst[o + 3] = na;
          modified = true;
        }
        if (dst[o + 3] !== 0) hasVisible = true;
      }

      if (modified) {
        outTiles.set(key, hasVisible ? dst : null);
      }
    }

    return {
      kind: 'layerPatch',
      layerId: this.layerId,
      tiles: outTiles,
      revision: this.revision,
    };
  }
}

function alignBrushPoint(pt: Vec2, size: number): Vec2 {
  if (size % 2 === 0) {
    return { x: Math.round(pt.x), y: Math.round(pt.y) };
  }
  return { x: Math.round(pt.x - 0.5) + 0.5, y: Math.round(pt.y - 0.5) + 0.5 };
}

function clampPixelBounds(
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
  canvasSize: Size2D
): { x0: number; y0: number; x1: number; y1: number } | undefined {
  const x0 = Math.max(0, Math.floor(minX));
  const y0 = Math.max(0, Math.floor(minY));
  const x1 = Math.min(canvasSize.width, Math.ceil(maxX));
  const y1 = Math.min(canvasSize.height, Math.ceil(maxY));
  if (x1 <= x0 || y1 <= y0) return undefined;
  return { x0, y0, x1, y1 };
}

function testCircleSegment(fx: number, fy: number, x0: number, y0: number, dx: number, dy: number, lenSq: number, radius: number): boolean {
  const t = lenSq > 0 ? clamp01(((fx - x0) * dx + (fy - y0) * dy) / lenSq) : 0;
  const cx = x0 + dx * t;
  const cy = y0 + dy * t;
  return Math.hypot(fx - cx, fy - cy) <= radius + 1e-6;
}

function testSquareSegment(fx: number, fy: number, x0: number, y0: number, dx: number, dy: number, len: number, half: number): boolean {
  if (len <= 0) {
    return Math.max(Math.abs(fx - x0), Math.abs(fy - y0)) <= half + 1e-6;
  }

  if (half <= 0) {
    if (Math.abs(dx) >= Math.abs(dy)) {
      const t = (fx - x0) / dx;
      if (t >= -1e-6 && t <= 1 + 1e-6) {
        const d = fy - (y0 + dy * t);
        return d >= -0.5 - 1e-6 && d < 0.5 - 1e-6;
      }
      return false;
    }
    const t = (fy - y0) / dy;
    if (t >= -1e-6 && t <= 1 + 1e-6) {
      const d = fx - (x0 + dx * t);
      return d >= -0.5 - 1e-6 && d < 0.5 - 1e-6;
    }
    return false;
  }

  let tMin = 0;
  let tMax = 1;

  if (Math.abs(dx) < 1e-6) {
    if (Math.abs(fx - x0) > half + 1e-6) return false;
  } else {
    let tx0 = (fx - half - x0) / dx;
    let tx1 = (fx + half - x0) / dx;
    if (tx0 > tx1) {
      const tmp = tx0;
      tx0 = tx1;
      tx1 = tmp;
    }
    if (tx0 > tMin) tMin = tx0;
    if (tx1 < tMax) tMax = tx1;
  }

  if (Math.abs(dy) < 1e-6) {
    if (Math.abs(fy - y0) > half + 1e-6) return false;
  } else {
    let ty0 = (fy - half - y0) / dy;
    let ty1 = (fy + half - y0) / dy;
    if (ty0 > ty1) {
      const tmp = ty0;
      ty0 = ty1;
      ty1 = tmp;
    }
    if (ty0 > tMin) tMin = ty0;
    if (ty1 < tMax) tMax = ty1;
  }

  return tMin <= tMax + 1e-6;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clamp255(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}
