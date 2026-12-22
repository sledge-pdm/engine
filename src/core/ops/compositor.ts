import type { RGBA } from '../color';
import { makeTileKey } from '../tiles';
import {
  blendModeToIndex,
  TILE_SIZE,
  toUint8ClampedArray,
  type BlendMode,
  type FloatingMoveOverlayView,
  type LayerPatch,
  type RenderOverlay,
  type RenderScene,
  type Size2D,
  type StrokeOverlayView,
  type TileProvider,
  type Vec2,
} from '../types';

export function composeLayersCpu(
  layersTopToBottom: ReadonlyArray<{ visible: boolean; opacity: number; blendMode: BlendMode; rgba: Uint8Array }>,
  canvasSize: Size2D,
  background: RGBA
): Uint8Array {
  const { width, height } = canvasSize;
  if (width <= 0 || height <= 0) return new Uint8Array(0);
  const totalPx = width * height;
  const out = new Uint8Array(totalPx * 4);

  if (background[3] > 0 || background[0] > 0 || background[1] > 0 || background[2] > 0) {
    for (let i = 0; i < totalPx; i++) {
      const o = i * 4;
      out[o] = background[0];
      out[o + 1] = background[1];
      out[o + 2] = background[2];
      out[o + 3] = background[3];
    }
  }

  for (let li = layersTopToBottom.length - 1; li >= 0; li--) {
    const layer = layersTopToBottom[li];
    if (!layer.visible || layer.opacity <= 0) continue;
    const src = layer.rgba;
    const modeIdx = blendModeToIndex(layer.blendMode);
    const opacity = clamp01(layer.opacity);

    for (let i = 0; i < totalPx; i++) {
      const o = i * 4;
      blendPixelInPlace(out, o, src[o], src[o + 1], src[o + 2], src[o + 3], opacity, modeIdx);
    }
  }

  return out;
}

export function composeSceneCpu(scene: RenderScene, tiles: TileProvider, overlays?: readonly RenderOverlay[]): Uint8ClampedArray {
  const { width, height } = scene.canvasSize;
  if (width <= 0 || height <= 0) return toUint8ClampedArray(new Uint8Array(0));
  const totalPx = width * height;
  const out = new Uint8Array(totalPx * 4);

  const bg = scene.background;
  if (bg[3] > 0 || bg[0] > 0 || bg[1] > 0 || bg[2] > 0) {
    for (let i = 0; i < totalPx; i++) {
      const o = i * 4;
      out[o] = bg[0];
      out[o + 1] = bg[1];
      out[o + 2] = bg[2];
      out[o + 3] = bg[3];
    }
  }

  const strokeByLayer = new Map<string, StrokeOverlayView>();
  const floatByLayer = new Map<string, FloatingMoveOverlayView>();
  const patchByLayer = new Map<string, LayerPatch>();

  if (overlays) {
    for (const ov of overlays) {
      if (isStrokeOverlay(ov)) {
        strokeByLayer.set(ov.layerId, ov);
      } else if (isFloatingOverlay(ov)) {
        floatByLayer.set(ov.targetLayerId, ov);
      } else {
        patchByLayer.set(ov.layerId, ov);
      }
    }
  }

  const tilesX = Math.ceil(width / TILE_SIZE);
  const tilesY = Math.ceil(height / TILE_SIZE);

  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      const key = makeTileKey(tx, ty);
      const originX = tx * TILE_SIZE;
      const originY = ty * TILE_SIZE;
      const tileW = Math.min(TILE_SIZE, width - originX);
      const tileH = Math.min(TILE_SIZE, height - originY);
      if (tileW <= 0 || tileH <= 0) continue;

      for (let li = scene.layers.length - 1; li >= 0; li--) {
        const layer = scene.layers[li];
        if (!layer.visible || layer.opacity <= 0) continue;

        const patch = patchByLayer.get(layer.id);
        let tileRaw: Uint8Array | undefined;
        if (patch && patch.tiles.has(key)) {
          tileRaw = patch.tiles.get(key) ?? undefined;
        } else {
          const tileId = layer.surface.tiles.get(key);
          tileRaw = tileId ? tiles.getRawTile(tileId) : undefined;
        }

        const stroke = strokeByLayer.get(layer.id);
        const strokeMask = stroke && (!stroke.selectionMask || stroke.selectionMask.tiles.has(key)) ? stroke.getMaskTiles().get(key) : undefined;
        const strokeSelId = strokeMask && stroke?.selectionMask ? stroke.selectionMask.tiles.get(key) : undefined;
        const strokeSelRaw = strokeSelId ? tiles.getRawTile(strokeSelId) : undefined;

        const floatOv = floatByLayer.get(layer.id);
        const floatOffset = floatOv ? floatOv.getOffset() : undefined;
        const floatDx = floatOv && floatOffset ? Math.round(floatOv.origin.x + floatOffset.x) : 0;
        const floatDy = floatOv && floatOffset ? Math.round(floatOv.origin.y + floatOffset.y) : 0;
        const liftMask = floatOv ? floatOv.getLiftedMaskTiles().get(key) : undefined;
        const floatOverlapsTile =
          floatOv !== undefined &&
          originX < floatDx + floatOv.floatingSize.width &&
          originX + tileW > floatDx &&
          originY < floatDy + floatOv.floatingSize.height &&
          originY + tileH > floatDy;

        if (!tileRaw && !strokeMask && !liftMask && !floatOverlapsTile) continue;

        const modeIdx = blendModeToIndex(layer.blendMode);
        const opacity = clamp01(layer.opacity);

        for (let ly = 0; ly < tileH; ly++) {
          const gy = originY + ly;
          const tRow = ly * TILE_SIZE;
          const outRow = gy * width;

          for (let lx = 0; lx < tileW; lx++) {
            const gx = originX + lx;
            const tIdx = tRow + lx;
            const tOff = tIdx * 4;

            let sr = tileRaw ? tileRaw[tOff] : 0;
            let sg = tileRaw ? tileRaw[tOff + 1] : 0;
            let sb = tileRaw ? tileRaw[tOff + 2] : 0;
            let sa = tileRaw ? tileRaw[tOff + 3] : 0;

            if (strokeMask && stroke) {
              const m = strokeMask[tIdx];
              const clip = strokeSelRaw ? strokeSelRaw[tIdx] : 255;
              if (m > 0 && clip > 0) {
                const t = clamp01(stroke.style.opacity) * (m / 255) * (clip / 255);
                sr = clamp255(sr + (stroke.style.color[0] - sr) * t);
                sg = clamp255(sg + (stroke.style.color[1] - sg) * t);
                sb = clamp255(sb + (stroke.style.color[2] - sb) * t);
                sa = clamp255(sa + (stroke.style.color[3] - sa) * t);
              }
            }

            if (floatOv) {
              if (liftMask && liftMask[tIdx] > 127) {
                sr = 0;
                sg = 0;
                sb = 0;
                sa = 0;
              }
              if (floatOverlapsTile) {
                const fx = gx - floatDx;
                const fy = gy - floatDy;
                if (fx >= 0 && fx < floatOv.floatingSize.width && fy >= 0 && fy < floatOv.floatingSize.height) {
                  const fOff = (fy * floatOv.floatingSize.width + fx) * 4;
                  const fA8 = floatOv.floatingPixels[fOff + 3];
                  if (fA8 > 0) {
                    const fSa = fA8 / 255;
                    const fDa = sa / 255;
                    const fOutA = fSa + fDa * (1 - fSa);
                    if (fOutA > 0) {
                      const inv = 1 - fSa;
                      sr = clamp255((floatOv.floatingPixels[fOff] * fSa + sr * fDa * inv) / fOutA);
                      sg = clamp255((floatOv.floatingPixels[fOff + 1] * fSa + sg * fDa * inv) / fOutA);
                      sb = clamp255((floatOv.floatingPixels[fOff + 2] * fSa + sb * fDa * inv) / fOutA);
                      sa = clamp255(fOutA * 255);
                    }
                  }
                }
              }
            }

            if (sa === 0) continue;
            blendPixelInPlace(out, (outRow + gx) * 4, sr, sg, sb, sa, opacity, modeIdx);
          }
        }
      }
    }
  }

  return toUint8ClampedArray(out);
}

export function readCompositedPixelCpu(scene: RenderScene, tiles: TileProvider, x: number, y: number): RGBA | undefined {
  const px = Math.floor(x);
  const py = Math.floor(y);
  const { width, height } = scene.canvasSize;
  if (px < 0 || py < 0 || px >= width || py >= height) return undefined;

  const out = new Uint8Array([scene.background[0], scene.background[1], scene.background[2], scene.background[3]]);
  const tx = Math.floor(px / TILE_SIZE);
  const ty = Math.floor(py / TILE_SIZE);
  const key = makeTileKey(tx, ty);
  const lx = px - tx * TILE_SIZE;
  const ly = py - ty * TILE_SIZE;
  const tOff = (ly * TILE_SIZE + lx) * 4;

  for (let li = scene.layers.length - 1; li >= 0; li--) {
    const layer = scene.layers[li];
    if (!layer.visible || layer.opacity <= 0) continue;
    const tileId = layer.surface.tiles.get(key);
    if (!tileId) continue;
    const raw = tiles.getRawTile(tileId);
    if (!raw) continue;
    const sa = raw[tOff + 3];
    if (sa === 0) continue;
    blendPixelInPlace(out, 0, raw[tOff], raw[tOff + 1], raw[tOff + 2], sa, clamp01(layer.opacity), blendModeToIndex(layer.blendMode));
  }

  return [out[0], out[1], out[2], out[3]];
}

export function renderThumbnailCpu(rgba: Uint8Array | Uint8ClampedArray, canvasSize: Size2D, thumbSize: Size2D): Uint8ClampedArray {
  const tw = Math.max(1, Math.round(thumbSize.width));
  const th = Math.max(1, Math.round(thumbSize.height));
  const out = new Uint8ClampedArray(tw * th * 4);
  if (canvasSize.width <= 0 || canvasSize.height <= 0 || rgba.byteLength < canvasSize.width * canvasSize.height * 4) {
    return out;
  }

  for (let y = 0; y < th; y++) {
    const sy = Math.min(canvasSize.height - 1, Math.floor(((y + 0.5) / th) * canvasSize.height));
    for (let x = 0; x < tw; x++) {
      const sx = Math.min(canvasSize.width - 1, Math.floor(((x + 0.5) / tw) * canvasSize.width));
      const si = (sy * canvasSize.width + sx) * 4;
      const di = (y * tw + x) * 4;
      out[di] = rgba[si];
      out[di + 1] = rgba[si + 1];
      out[di + 2] = rgba[si + 2];
      out[di + 3] = rgba[si + 3];
    }
  }
  return out;
}

export function resizeRgbaCpu(rgba: Uint8Array, oldSize: Size2D, newSize: Size2D, srcOrigin: Vec2, destOrigin: Vec2): Uint8Array {
  const oldW = Math.floor(oldSize.width);
  const oldH = Math.floor(oldSize.height);
  const newW = Math.floor(newSize.width);
  const newH = Math.floor(newSize.height);
  if (newW <= 0 || newH <= 0) return new Uint8Array(0);
  const out = new Uint8Array(newW * newH * 4);
  if (oldW <= 0 || oldH <= 0 || rgba.byteLength < oldW * oldH * 4) return out;

  const srcX = Math.floor(srcOrigin.x);
  const srcY = Math.floor(srcOrigin.y);
  const destX = Math.floor(destOrigin.x);
  const destY = Math.floor(destOrigin.y);

  const copyLeft = Math.max(0, destX - srcX);
  const copyTop = Math.max(0, destY - srcY);
  const copyRight = Math.min(newW, destX - srcX + oldW);
  const copyBottom = Math.min(newH, destY - srcY + oldH);
  if (copyLeft >= copyRight || copyTop >= copyBottom) return out;

  const rowBytes = (copyRight - copyLeft) * 4;
  for (let dy = copyTop; dy < copyBottom; dy++) {
    const sy = dy - destY + srcY;
    if (sy < 0 || sy >= oldH) continue;
    const sxFirst = copyLeft - destX + srcX;
    if (sxFirst < 0 || sxFirst + (copyRight - copyLeft) > oldW) continue;
    const srcIdx = (sy * oldW + sxFirst) * 4;
    const dstIdx = (dy * newW + copyLeft) * 4;
    out.set(rgba.subarray(srcIdx, srcIdx + rowBytes), dstIdx);
  }
  return out;
}

export function flipPixelsVertically(pixels: Uint8Array, width: number, height: number): void {
  const rowBytes = width * 4;
  if (rowBytes <= 0 || height <= 1 || pixels.length < rowBytes * height) return;

  const tmp = new Uint8Array(rowBytes);
  const half = Math.floor(height / 2);
  for (let y = 0; y < half; y++) {
    const top = y * rowBytes;
    const bottom = (height - 1 - y) * rowBytes;
    tmp.set(pixels.subarray(top, top + rowBytes));
    pixels.copyWithin(top, bottom, bottom + rowBytes);
    pixels.set(tmp, bottom);
  }
}

export function createOpacityMask(buffer: Uint8Array | Uint8ClampedArray, width: number, height: number): Uint8Array {
  const totalPixels = width * height;
  const out = new Uint8Array(totalPixels);
  for (let i = 0; i < totalPixels; i++) {
    out[i] = (buffer[i * 4 + 3] ?? 0) > 0 ? 1 : 0;
  }
  return out;
}

function isStrokeOverlay(ov: RenderOverlay): ov is StrokeOverlayView {
  return ov.kind === 'stroke';
}

function isFloatingOverlay(ov: RenderOverlay): ov is FloatingMoveOverlayView {
  return ov.kind === 'floatingMove';
}

function blendPixelInPlace(out: Uint8Array, o: number, sr8: number, sg8: number, sb8: number, sa8: number, opacity: number, modeIdx: number): void {
  const sa = (sa8 / 255) * opacity;
  if (sa <= 0) return;

  const da = out[o + 3] / 255;
  const outA = sa + da * (1 - sa);
  if (outA <= 0) {
    out[o] = 0;
    out[o + 1] = 0;
    out[o + 2] = 0;
    out[o + 3] = 0;
    return;
  }

  const sr = sr8 / 255;
  const sg = sg8 / 255;
  const sb = sb8 / 255;
  const dr = out[o] / 255;
  const dg = out[o + 1] / 255;
  const db = out[o + 2] / 255;

  const br = modeIdx === 0 ? sr : blendChannel(sr, dr, modeIdx);
  const bg = modeIdx === 0 ? sg : blendChannel(sg, dg, modeIdx);
  const bb = modeIdx === 0 ? sb : blendChannel(sb, db, modeIdx);

  const csR = (1 - da) * sr + da * br;
  const csG = (1 - da) * sg + da * bg;
  const csB = (1 - da) * sb + da * bb;

  out[o] = clamp255(((sa * csR + da * (1 - sa) * dr) / outA) * 255);
  out[o + 1] = clamp255(((sa * csG + da * (1 - sa) * dg) / outA) * 255);
  out[o + 2] = clamp255(((sa * csB + da * (1 - sa) * db) / outA) * 255);
  out[o + 3] = clamp255(outA * 255);
}

function blendChannel(src: number, dst: number, modeIdx: number): number {
  switch (modeIdx) {
    case 1:
      return src * dst;
    case 2:
      return 1 - (1 - src) * (1 - dst);
    case 3:
      return dst < 0.5 ? 2 * src * dst : 1 - 2 * (1 - src) * (1 - dst);
    case 4:
      return dst < 0.5 ? 2 * src * dst + src * src * (1 - 2 * dst) : Math.sqrt(src) * (2 * dst - 1) + 2 * src * (1 - dst);
    case 5:
      return src < 0.5 ? 2 * src * dst : 1 - 2 * (1 - src) * (1 - dst);
    case 6:
      return clamp01(src + 2 * dst - 1);
    case 7:
      if (src < 0.5) {
        return src <= 1e-5 ? 0 : clamp01(1 - (1 - dst) / (2 * src));
      }
      return src >= 1 - 1e-5 ? 1 : clamp01(dst / (2 * (1 - src)));
    default:
      return src;
  }
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function clamp255(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}
