import { isRgbaTileTransparent, makeTileKey, parseTileKey, reassembleRgbaFromTiles } from '../tiles';
import {
  TILE_RGBA_BYTES,
  TILE_SIZE,
  type EffectSpec,
  type ImageTransferParams,
  type LayerPatch,
  type Rect2D,
  type Size2D,
  type SparseTileSurface,
  type TileKey,
  type TileProvider,
} from '../types';

export const MAX_GAUSSIAN_BLUR_RADIUS = 64;

export function computeGaussianWeights(radius: number): Float32Array {
  const r = clampInt(radius, 1, MAX_GAUSSIAN_BLUR_RADIUS);
  const len = r * 2 + 1;
  const w = new Float32Array(len);
  if (r === 1) {
    w[0] = 0.25;
    w[1] = 0.5;
    w[2] = 0.25;
    return w;
  }
  const sigma = Math.max(0.5, r / 2.5);
  let sum = 0;
  for (let i = -r; i <= r; i++) {
    const val = Math.exp(-(i * i) / (2 * sigma * sigma));
    w[i + r] = val;
    sum += val;
  }
  for (let i = 0; i < len; i++) {
    w[i] /= sum;
  }
  return w;
}

export function computeImageTransferBounds(params: ImageTransferParams, canvasSize: Size2D): Rect2D | undefined {
  const sw = params.patchSize.width * params.scale.x;
  const sh = params.patchSize.height * params.scale.y;
  if (sw <= 0 || sh <= 0) return undefined;

  const cx = params.offset.x + sw * 0.5;
  const cy = params.offset.y + sh * 0.5;
  const cos = Math.abs(Math.cos(params.rotationRadians));
  const sin = Math.abs(Math.sin(params.rotationRadians));
  const hw = (sw * cos + sh * sin) * 0.5 + 2;
  const hh = (sw * sin + sh * cos) * 0.5 + 2;

  const x0 = Math.max(0, Math.floor(cx - hw));
  const y0 = Math.max(0, Math.floor(cy - hh));
  const x1 = Math.min(canvasSize.width, Math.ceil(cx + hw));
  const y1 = Math.min(canvasSize.height, Math.ceil(cy + hh));
  if (x1 <= x0 || y1 <= y0) return undefined;

  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

export function applyEffectCpu(layerId: string, surface: SparseTileSurface, canvasSize: Size2D, tiles: TileProvider, spec: EffectSpec): LayerPatch {
  const outTiles = new Map<TileKey, Uint8Array | null>();
  if (surface.tiles.size === 0 || canvasSize.width <= 0 || canvasSize.height <= 0) {
    return { kind: 'layerPatch', layerId, tiles: outTiles };
  }

  switch (spec.kind) {
    case 'invert':
    case 'grayscale':
    case 'brightnessContrast':
    case 'posterize':
    case 'dithering':
      return applyPointEffectCpu(layerId, surface, canvasSize, tiles, spec);
    case 'gaussianBlur':
      return applyGaussianBlurCpu(layerId, surface, canvasSize, tiles, spec.radius ?? 1, spec.alphaMode ?? 'skip');
    case 'flip':
      return applyFlipCpu(layerId, surface, canvasSize, tiles, Boolean(spec.flipX), Boolean(spec.flipY));
    case 'rotate90': {
      const rotated = rotateRgba90Cpu(
        reassembleRgbaFromTiles(surface, canvasSize, (id) => tiles.getRawTile(id) ?? new Uint8Array(TILE_RGBA_BYTES)),
        canvasSize,
        spec.direction ?? 'cw'
      );
      return buildFullReplacementPatch(layerId, surface, rotated.rgba, rotated.size);
    }
  }
}

export function rotateRgba90Cpu(rgba: Uint8Array, size: Size2D, direction: 'cw' | 'ccw'): { rgba: Uint8Array; size: Size2D } {
  const { width, height } = size;
  const cw = direction !== 'ccw';
  const outW = height;
  const outH = width;
  const out = new Uint8Array(outW * outH * 4);

  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const sx = cw ? y : width - 1 - y;
      const sy = cw ? height - 1 - x : x;
      const si = (sy * width + sx) * 4;
      const di = (y * outW + x) * 4;
      out[di] = rgba[si];
      out[di + 1] = rgba[si + 1];
      out[di + 2] = rgba[si + 2];
      out[di + 3] = rgba[si + 3];
    }
  }

  return { rgba: out, size: { width: outW, height: outH } };
}

export function transferImageCpu(
  layerId: string,
  surface: SparseTileSurface,
  canvasSize: Size2D,
  tiles: TileProvider,
  params: ImageTransferParams
): LayerPatch {
  const outTiles = new Map<TileKey, Uint8Array | null>();
  const bounds = computeImageTransferBounds(params, canvasSize);
  if (!bounds) {
    return { kind: 'layerPatch', layerId, tiles: outTiles };
  }

  const tilesX = Math.ceil(canvasSize.width / TILE_SIZE);
  const tilesY = Math.ceil(canvasSize.height / TILE_SIZE);
  const tx0 = Math.floor(bounds.x / TILE_SIZE);
  const ty0 = Math.floor(bounds.y / TILE_SIZE);
  const tx1 = Math.min(tilesX - 1, Math.floor((bounds.x + bounds.width - 1) / TILE_SIZE));
  const ty1 = Math.min(tilesY - 1, Math.floor((bounds.y + bounds.height - 1) / TILE_SIZE));

  const cosr = Math.cos(params.rotationRadians);
  const sinr = Math.sin(params.rotationRadians);
  const patchW = params.patchSize.width;
  const patchH = params.patchSize.height;
  const scx = patchW * params.scale.x * 0.5;
  const scy = patchH * params.scale.y * 0.5;
  const invSx = 1 / params.scale.x;
  const invSy = 1 / params.scale.y;
  const flipX = Boolean(params.flipX);
  const flipY = Boolean(params.flipY);

  for (let ty = ty0; ty <= ty1; ty++) {
    for (let tx = tx0; tx <= tx1; tx++) {
      const key = makeTileKey(tx, ty);
      const baseId = surface.tiles.get(key);
      const baseRaw = baseId ? tiles.getRawTile(baseId) : undefined;
      const dst = baseRaw ? new Uint8Array(baseRaw) : new Uint8Array(TILE_RGBA_BYTES);

      const tileOriginX = tx * TILE_SIZE;
      const tileOriginY = ty * TILE_SIZE;
      const validW = Math.min(TILE_SIZE, canvasSize.width - tileOriginX);
      const validH = Math.min(TILE_SIZE, canvasSize.height - tileOriginY);
      const lx0 = Math.max(0, bounds.x - tileOriginX);
      const ly0 = Math.max(0, bounds.y - tileOriginY);
      const lx1 = Math.min(validW, bounds.x + bounds.width - tileOriginX);
      const ly1 = Math.min(validH, bounds.y + bounds.height - tileOriginY);

      let modified = false;
      for (let ly = ly0; ly < ly1; ly++) {
        const gy = tileOriginY + ly + 0.5;
        const cdy = gy - params.offset.y - scy;
        const rowOff = ly * TILE_SIZE * 4;

        for (let lx = lx0; lx < lx1; lx++) {
          const gx = tileOriginX + lx + 0.5;
          const cdx = gx - params.offset.x - scx;
          const rx = cdx * cosr + cdy * sinr + scx;
          const ry = -cdx * sinr + cdy * cosr + scy;
          let sx = rx * invSx;
          let sy = ry * invSy;
          if (flipX) sx = patchW - sx;
          if (flipY) sy = patchH - sy;
          if (sx < 0 || sy < 0 || sx >= patchW || sy >= patchH) continue;

          const psx = Math.min(patchW - 1, Math.floor(sx));
          const psy = Math.min(patchH - 1, Math.floor(sy));
          const po = (psy * patchW + psx) * 4;
          const sa8 = params.patchPixels[po + 3];
          if (sa8 === 0) continue;

          const o = rowOff + lx * 4;
          const sa = sa8 / 255;
          const da = dst[o + 3] / 255;
          const outA = sa + da * (1 - sa);
          if (outA > 0) {
            const invOutA = 1 / outA;
            const kDst = da * (1 - sa);
            dst[o] = Math.min(255, Math.round((params.patchPixels[po] * sa + dst[o] * kDst) * invOutA));
            dst[o + 1] = Math.min(255, Math.round((params.patchPixels[po + 1] * sa + dst[o + 1] * kDst) * invOutA));
            dst[o + 2] = Math.min(255, Math.round((params.patchPixels[po + 2] * sa + dst[o + 2] * kDst) * invOutA));
            dst[o + 3] = Math.min(255, Math.round(outA * 255));
          }
          modified = true;
        }
      }

      if (modified) {
        outTiles.set(key, isRgbaTileTransparent(dst) ? null : dst);
      }
    }
  }

  return { kind: 'layerPatch', layerId, tiles: outTiles };
}

const BAYER_4X4 = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

function applyPointEffectCpu(
  layerId: string,
  surface: SparseTileSurface,
  canvasSize: Size2D,
  tiles: TileProvider,
  spec: Extract<EffectSpec, { kind: 'invert' | 'grayscale' | 'brightnessContrast' | 'posterize' | 'dithering' }>
): LayerPatch {
  const outTiles = new Map<TileKey, Uint8Array | null>();

  let lut: Uint8Array | undefined;
  if (spec.kind === 'brightnessContrast') {
    const b = clamp(spec.brightness, -100, 100);
    const c = clamp(spec.contrast, -100, 100);
    if (b === 0 && c === 0) return { kind: 'layerPatch', layerId, tiles: outTiles };
    const bOff = (b / 100) * 255;
    const cFac = 1 + c / 100;
    lut = new Uint8Array(256);
    for (let v = 0; v < 256; v++) {
      lut[v] = clampByte(Math.floor((v - 127.5) * cFac + 127.5 + bOff));
    }
  } else if (spec.kind === 'posterize') {
    const levels = clampInt(spec.levels ?? 4, 1, 32);
    lut = new Uint8Array(256);
    if (levels > 1) {
      const stepVal = 255 / (levels - 1);
      const maxLvl = levels - 1;
      for (let v = 0; v < 256; v++) {
        const lvl = Math.min(maxLvl, Math.max(0, Math.round(v / stepVal)));
        lut[v] = clampByte(Math.floor(lvl * stepVal));
      }
    }
  } else if (spec.kind === 'invert') {
    lut = new Uint8Array(256);
    for (let v = 0; v < 256; v++) lut[v] = 255 - v;
  }

  for (const [key, tileId] of surface.tiles.entries()) {
    const src = tiles.getRawTile(tileId);
    if (!src) continue;

    const { tx, ty } = parseTileKey(key);
    const originX = tx * TILE_SIZE;
    const originY = ty * TILE_SIZE;
    const validW = Math.min(TILE_SIZE, canvasSize.width - originX);
    const validH = Math.min(TILE_SIZE, canvasSize.height - originY);
    if (validW <= 0 || validH <= 0) continue;

    const dst = new Uint8Array(TILE_RGBA_BYTES);

    if (lut) {
      for (let y = 0; y < validH; y++) {
        const rowOff = y * TILE_SIZE * 4;
        for (let x = 0; x < validW; x++) {
          const o = rowOff + x * 4;
          const a = src[o + 3];
          if (a === 0) continue;
          dst[o] = lut[src[o]];
          dst[o + 1] = lut[src[o + 1]];
          dst[o + 2] = lut[src[o + 2]];
          dst[o + 3] = a;
        }
      }
    } else if (spec.kind === 'grayscale') {
      const bt601 = spec.standard === 'bt601';
      const wr = bt601 ? 0.299 : 0.2126;
      const wg = bt601 ? 0.587 : 0.7152;
      const wb = bt601 ? 0.114 : 0.0722;
      for (let y = 0; y < validH; y++) {
        const rowOff = y * TILE_SIZE * 4;
        for (let x = 0; x < validW; x++) {
          const o = rowOff + x * 4;
          const a = src[o + 3];
          if (a === 0) continue;
          const gray = clampByte(Math.floor(src[o] * wr + src[o + 1] * wg + src[o + 2] * wb + 0.5));
          dst[o] = gray;
          dst[o + 1] = gray;
          dst[o + 2] = gray;
          dst[o + 3] = a;
        }
      }
    } else if (spec.kind === 'dithering') {
      const levels = clampInt(spec.levels ?? 4, 2, 32);
      const strength = clamp(spec.strength ?? 1, 0, 2);
      const isRandom = spec.mode === 'random';
      const maxLvl = levels - 1;
      const stepVal = 255 / maxLvl;

      for (let y = 0; y < validH; y++) {
        const gy = originY + y;
        const rowOff = y * TILE_SIZE * 4;
        for (let x = 0; x < validW; x++) {
          const o = rowOff + x * 4;
          const a = src[o + 3];
          if (a === 0) continue;
          const gx = originX + x;

          if (isRandom) {
            const noiseScale = 2 * strength * stepVal;
            const n0 = (hashRand2d(gx, gy, 0) - 0.5) * noiseScale;
            const n1 = (hashRand2d(gx, gy, 1) - 0.5) * noiseScale;
            const n2 = (hashRand2d(gx, gy, 2) - 0.5) * noiseScale;
            dst[o] = quantizeDither(src[o], n0, stepVal, maxLvl);
            dst[o + 1] = quantizeDither(src[o + 1], n1, stepVal, maxLvl);
            dst[o + 2] = quantizeDither(src[o + 2], n2, stepVal, maxLvl);
          } else {
            const threshold = BAYER_4X4[(gy & 3) * 4 + (gx & 3)] / 16;
            const noise = (threshold - 0.5) * strength * stepVal;
            dst[o] = quantizeDither(src[o], noise, stepVal, maxLvl);
            dst[o + 1] = quantizeDither(src[o + 1], noise, stepVal, maxLvl);
            dst[o + 2] = quantizeDither(src[o + 2], noise, stepVal, maxLvl);
          }
          dst[o + 3] = a;
        }
      }
    }

    outTiles.set(key, dst);
  }

  return { kind: 'layerPatch', layerId, tiles: outTiles };
}

function applyGaussianBlurCpu(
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

  const padW = TILE_SIZE + radius * 2;
  const padH = TILE_SIZE + radius * 2;
  const padScratch = new Uint8Array(padW * padH * 4);
  const horizScratch = new Float32Array(padH * TILE_SIZE * 4);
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

    clampPadEdgesToCanvas(padScratch, padW, padH, ox, oy, canvasSize);

    for (let py = 0; py < padH; py++) {
      const srcRow = py * padW * 4;
      const dstRow = py * TILE_SIZE * 4;
      for (let x = 0; x < validW; x++) {
        let r = 0;
        let g = 0;
        let b = 0;
        let a = 0;
        const base = srcRow + x * 4;
        for (let k = 0; k < weights.length; k++) {
          const w = weights[k];
          const s = base + k * 4;
          r += padScratch[s] * w;
          g += padScratch[s + 1] * w;
          b += padScratch[s + 2] * w;
          a += padScratch[s + 3] * w;
        }
        const d = dstRow + x * 4;
        horizScratch[d] = r;
        horizScratch[d + 1] = g;
        horizScratch[d + 2] = b;
        horizScratch[d + 3] = a;
      }
    }

    const baseId = surface.tiles.get(key);
    const baseRaw = baseId ? tiles.getRawTile(baseId) : undefined;
    const dst = new Uint8Array(TILE_RGBA_BYTES);
    let nonEmpty = false;

    for (let y = 0; y < validH; y++) {
      const dstRow = y * TILE_SIZE * 4;
      for (let x = 0; x < validW; x++) {
        const xOff = x * 4;
        const d = dstRow + xOff;
        const origA = baseRaw ? baseRaw[d + 3] : 0;
        if (!blurAlpha && origA === 0) continue;

        let r = 0;
        let g = 0;
        let b = 0;
        let a = 0;
        for (let k = 0; k < weights.length; k++) {
          const w = weights[k];
          const s = (y + k) * TILE_SIZE * 4 + xOff;
          r += horizScratch[s] * w;
          g += horizScratch[s + 1] * w;
          b += horizScratch[s + 2] * w;
          a += horizScratch[s + 3] * w;
        }
        const outA = blurAlpha ? clampByte(Math.round(a)) : origA;
        if (outA !== 0) {
          dst[d] = clampByte(Math.round(r));
          dst[d + 1] = clampByte(Math.round(g));
          dst[d + 2] = clampByte(Math.round(b));
          dst[d + 3] = outA;
          nonEmpty = true;
        }
      }
    }

    if (nonEmpty) {
      outTiles.set(key, dst);
    } else if (baseId !== undefined) {
      outTiles.set(key, null);
    }
  }

  return { kind: 'layerPatch', layerId, tiles: outTiles };
}

function applyFlipCpu(
  layerId: string,
  surface: SparseTileSurface,
  canvasSize: Size2D,
  tiles: TileProvider,
  flipX: boolean,
  flipY: boolean
): LayerPatch {
  if (!flipX && !flipY) {
    return { kind: 'layerPatch', layerId, tiles: new Map() };
  }
  const full = reassembleRgbaFromTiles(surface, canvasSize, (id) => tiles.getRawTile(id) ?? new Uint8Array(TILE_RGBA_BYTES));
  const { width, height } = canvasSize;
  const flipped = new Uint8Array(full.byteLength);

  for (let y = 0; y < height; y++) {
    const sy = flipY ? height - 1 - y : y;
    for (let x = 0; x < width; x++) {
      const sx = flipX ? width - 1 - x : x;
      const si = (sy * width + sx) * 4;
      const di = (y * width + x) * 4;
      flipped[di] = full[si];
      flipped[di + 1] = full[si + 1];
      flipped[di + 2] = full[si + 2];
      flipped[di + 3] = full[si + 3];
    }
  }

  return buildFullReplacementPatch(layerId, surface, flipped, canvasSize);
}

function buildFullReplacementPatch(layerId: string, prevSurface: SparseTileSurface, rgbaTopDown: Uint8Array, size: Size2D): LayerPatch {
  const outTiles = new Map<TileKey, Uint8Array | null>();
  for (const oldKey of prevSurface.tiles.keys()) {
    outTiles.set(oldKey, null);
  }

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
      if (nonZero) {
        outTiles.set(makeTileKey(tx, ty), tileBuf);
      }
    }
  }

  return { kind: 'layerPatch', layerId, tiles: outTiles };
}

function clampPadEdgesToCanvas(padScratch: Uint8Array, padW: number, padH: number, ox: number, oy: number, canvasSize: Size2D): void {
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

function hashRand2d(x: number, y: number, ch: number): number {
  let h = (Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(ch | 0, 1442695041)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return (h & 0xffffff) / 16777216;
}

function quantizeDither(ch: number, noise: number, stepVal: number, maxLevel: number): number {
  const lvl = Math.min(maxLevel, Math.max(0, Math.round((ch + noise) / stepVal)));
  return clampByte(Math.floor(lvl * stepVal));
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clampInt(v: number, min: number, max: number): number {
  return Math.round(clamp(v, min, max));
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}
