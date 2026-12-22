import { describe, expect, it } from 'vitest';
import {
  applyEffectCpu,
  autoSelectRegionMask,
  BlendMode,
  buildBrushPointBitmask,
  combineSelectionMasks,
  composeSceneCpu,
  computeMaskBounds,
  fillLassoSelection,
  fillMaskArea,
  fillRectMask,
  FloatingMove,
  invertBinaryMask,
  maskToSvgPath,
  readCompositedPixelCpu,
  scanlineFloodFill,
  scanlineFloodFillWithMask,
  selectColorRangeMask,
  Stroke,
  TileStore,
  transferImageCpu,
  transparent,
} from '../../src';

describe('CPU pixel, selection, stroke, and floatingMove operations', () => {
  it('rasterizes Stroke across 256px tile seams and clips against selectionMask', () => {
    const tiles = new TileStore();
    const canvasSize = { width: 512, height: 512 };
    const baseSurface = tiles.tileizeRgba(new Uint8Array(512 * 512 * 4), canvasSize);

    const stroke = new Stroke({
      layerId: 'l1',
      style: { shape: 'circle', color: [255, 64, 128, 255], size: 15, opacity: 1 },
      canvasSize,
    });
    stroke.stampPoint({ x: 240, y: 240 });
    stroke.stampSegment({ x: 240, y: 240 }, { x: 272, y: 272 });
    stroke.stampPoint({ x: 272, y: 272 });
    expect(stroke.getMaskTiles().size).toBe(4);

    const patch = stroke.createPatch(tiles, baseSurface);
    const nextSurface = tiles.applyTilePatch(baseSurface, patch.tiles);
    for (const [px, py] of [
      [255, 255],
      [256, 255],
      [255, 256],
      [256, 256],
    ]) {
      expect(tiles.readPixel(nextSurface, canvasSize, px, py)).toEqual([255, 64, 128, 255]);
    }

    const mask01 = new Uint8Array(512 * 512);
    fillRectMask(mask01, 512, 512, 0, 0, 10, 10);
    const selSurface = tiles.tileizeR8(mask01, canvasSize, { normalizeTo255: true });
    const clipped = new Stroke({
      layerId: 'l1',
      style: { shape: 'square', color: [20, 200, 40, 255], size: 25, opacity: 1 },
      canvasSize,
      selectionMask: selSurface,
    });
    clipped.stampPoint({ x: 10, y: 10 });
    const clippedSurface = tiles.applyTilePatch(baseSurface, clipped.createPatch(tiles, baseSurface).tiles);
    expect(tiles.readPixel(clippedSurface, canvasSize, 5, 5)).toEqual([20, 200, 40, 255]);
    expect(tiles.readPixel(clippedSurface, canvasSize, 15, 15)).toEqual([0, 0, 0, 0]);

    const bitmask = buildBrushPointBitmask('circle', 5);
    expect(bitmask.width).toBe(5);
    expect(bitmask.mask[2 * 5 + 2]).toBe(1);
  });

  it('applies FloatingMove with dirty-tile Copy-on-Write while sharing untouched tiles', () => {
    const tiles = new TileStore();
    const size = { width: 512, height: 256 };
    const rgba = new Uint8Array(size.width * size.height * 4);
    rgba.set([100, 150, 200, 255], (10 * size.width + 10) * 4);
    rgba.set([50, 60, 70, 255], (10 * size.width + 400) * 4);
    const baseSurface = tiles.tileizeRgba(rgba, size);
    const untouchedRightTileId = baseSurface.tiles.get('1,0');

    const liftedMask = new Uint8Array(size.width * size.height);
    liftedMask[10 * size.width + 10] = 1;
    const floatingPixels = new Uint8Array([100, 150, 200, 255]);

    const fm = new FloatingMove({
      targetLayerId: 'l1',
      canvasSize: size,
      liftedMask,
      liftBounds: { x: 10, y: 10, width: 1, height: 1 },
      floatingPixels,
      floatingSize: { width: 1, height: 1 },
      origin: { x: 10, y: 10 },
    });
    fm.moveDelta({ x: 20, y: 5 });

    const patch = fm.createPatch(tiles, baseSurface);
    expect(patch.tiles.has('0,0')).toBe(true);
    expect(patch.tiles.has('1,0')).toBe(false);

    const nextSurface = tiles.applyTilePatch(baseSurface, patch.tiles);
    expect(nextSurface.tiles.get('1,0')).toBe(untouchedRightTileId);
    expect(tiles.readPixel(nextSurface, size, 10, 10)).toEqual([0, 0, 0, 0]);
    expect(tiles.readPixel(nextSurface, size, 30, 15)).toEqual([100, 150, 200, 255]);
  });

  it('runs flood fill, selection masks, lasso polygon fill, and SVG boundary path generation', () => {
    const w = 16;
    const h = 16;
    const buf = new Uint8Array(w * h * 4);
    for (let x = 0; x < w; x++) {
      const o = (8 * w + x) * 4;
      buf.set([255, 255, 255, 255], o);
    }

    scanlineFloodFill(buf, w, h, 2, 2, [255, 0, 0, 255], 0);
    expect(buf[(2 * w + 2) * 4]).toBe(255);
    expect(buf[(12 * w + 2) * 4 + 3]).toBe(0);

    const sel = new Uint8Array(w * h);
    fillRectMask(sel, w, h, 0, 10, 6, 6);
    scanlineFloodFillWithMask(buf, w, h, 2, 12, [0, 255, 0, 255], 0, sel, 'inside');
    expect(buf[(12 * w + 2) * 4 + 1]).toBe(255);
    expect(buf[(12 * w + 10) * 4 + 3]).toBe(0);

    const autoMask = autoSelectRegionMask(buf, w, h, 2, 2, 0);
    expect(autoMask[2 * w + 2]).toBe(1);
    expect(autoMask[8 * w + 2]).toBe(0);

    const colorMask = selectColorRangeMask(buf, w, h, [0, 255, 0, 255], 0);
    expect(computeMaskBounds(colorMask, w, h)).toEqual({ x: 0, y: 10, width: 6, height: 6 });

    const combined = combineSelectionMasks(autoMask, colorMask, 'add');
    const inverted = invertBinaryMask(combined);
    expect(inverted[2 * w + 2]).toBe(0);
    expect(inverted[12 * w + 10]).toBe(1);

    const lassoMask = new Uint8Array(w * h);
    const triangle = new Float32Array([2, 2, 10, 2, 6, 10]);
    expect(fillLassoSelection(lassoMask, w, h, triangle, 'evenodd')).toBe(true);
    expect(lassoMask[4 * w + 6]).toBe(1);

    const rectOnly = new Uint8Array(8 * 8);
    fillRectMask(rectOnly, 8, 8, 2, 2, 3, 2);
    const svg = maskToSvgPath(rectOnly, 8, 8);
    expect(svg.startsWith('M ')).toBe(true);
    expect(svg.endsWith('Z')).toBe(true);

    const fillBuf = new Uint8Array(8 * 8 * 4);
    fillMaskArea(fillBuf, rectOnly, [10, 20, 30, 255]);
    expect(fillBuf[(2 * 8 + 2) * 4]).toBe(10);
  });

  it('matches CPU scene composition with live overlays against committed pixels and runs CPU effects', () => {
    const tiles = new TileStore();
    const size = { width: 64, height: 48 };
    const l1Buf = new Uint8Array(size.width * size.height * 4);
    l1Buf.set([200, 100, 50, 128], (5 * size.width + 5) * 4);
    const s1 = tiles.tileizeRgba(l1Buf, size);

    const stroke = new Stroke({
      layerId: 'l1',
      style: { shape: 'square', color: [40, 220, 180, 255], size: 3, opacity: 0.75 },
      canvasSize: size,
    });
    stroke.stampPoint({ x: 20.5, y: 20.5 });

    const baseScene = {
      canvasSize: size,
      background: transparent,
      layers: [{ id: 'l1', visible: true, opacity: 1, blendMode: BlendMode.normal, surface: s1 }],
    };

    const livePreview = composeSceneCpu(baseScene, tiles, [stroke]);
    const committedSurface = tiles.applyTilePatch(s1, stroke.createPatch(tiles, s1).tiles);
    const committedScene = {
      ...baseScene,
      layers: [{ ...baseScene.layers[0], surface: committedSurface }],
    };
    const committedOut = composeSceneCpu(committedScene, tiles);
    expect(livePreview).toEqual(committedOut);

    // Porter-Duff over transparent background must preserve RGB (200, 100, 50) without darkening!
    expect(readCompositedPixelCpu(committedScene, tiles, 5, 5)).toEqual([200, 100, 50, 128]);

    // CPU rotate90 and transferImage
    const rotPatch = applyEffectCpu('l1', committedSurface, size, tiles, { kind: 'rotate90', direction: 'cw' });
    const rotSurface = tiles.applyTilePatch(committedSurface, rotPatch.tiles);
    expect(tiles.readPixel(rotSurface, { width: 48, height: 64 }, 48 - 1 - 5, 5)).toEqual([200, 100, 50, 128]);

    const patchPx = new Uint8Array(4 * 4 * 4);
    for (let i = 0; i < 16; i++) patchPx.set([10, 90, 240, 255], i * 4);
    const txPatch = transferImageCpu('l1', s1, size, tiles, {
      patchPixels: patchPx,
      patchSize: { width: 4, height: 4 },
      offset: { x: 10, y: 12 },
      scale: { x: 2, y: 2 },
      rotationRadians: 0,
    });
    const txSurface = tiles.applyTilePatch(s1, txPatch.tiles);
    expect(tiles.readPixel(txSurface, size, 12, 14)).toEqual([10, 90, 240, 255]);
  });

  it('matches exact per-pixel reference for Stroke stampPoint and stampSegment across shapes, sizes, and angles', () => {
    const canvasSize = { width: 320, height: 320 };

    const align = (pt: { x: number; y: number }, size: number) =>
      size % 2 === 0 ? { x: Math.round(pt.x), y: Math.round(pt.y) } : { x: Math.round(pt.x - 0.5) + 0.5, y: Math.round(pt.y - 0.5) + 0.5 };

    const refPoint = (shape: 'circle' | 'square', size: number, pt: { x: number; y: number }) => {
      const mask = new Uint8Array(canvasSize.width * canvasSize.height);
      const isSq = shape === 'square';
      const extent = isSq ? (size - 1) / 2 : size / 2;
      const c = align(pt, size);
      for (let y = 0; y < canvasSize.height; y++) {
        const fy = y + 0.5;
        const dy = Math.abs(fy - c.y);
        for (let x = 0; x < canvasSize.width; x++) {
          const fx = x + 0.5;
          const dx = Math.abs(fx - c.x);
          const inside = isSq ? Math.max(dx, dy) <= extent + 1e-6 : Math.hypot(dx, dy) <= extent + 1e-6;
          if (inside) mask[y * canvasSize.width + x] = 255;
        }
      }
      return mask;
    };

    const refSegment = (shape: 'circle' | 'square', size: number, from: { x: number; y: number }, to: { x: number; y: number }) => {
      const mask = new Uint8Array(canvasSize.width * canvasSize.height);
      const isSq = shape === 'square';
      const extent = isSq ? (size - 1) / 2 : size / 2;
      const p0 = align(from, size);
      const p1 = align(to, size);
      const dx = p1.x - p0.x;
      const dy = p1.y - p0.y;
      const lenSq = dx * dx + dy * dy;
      const len = Math.sqrt(lenSq);
      for (let y = 0; y < canvasSize.height; y++) {
        const fy = y + 0.5;
        for (let x = 0; x < canvasSize.width; x++) {
          const fx = x + 0.5;
          let inside = false;
          if (!isSq) {
            const rawT = lenSq > 0 ? ((fx - p0.x) * dx + (fy - p0.y) * dy) / lenSq : 0;
            const t = rawT < 0 ? 0 : rawT > 1 ? 1 : rawT;
            inside = Math.hypot(fx - (p0.x + dx * t), fy - (p0.y + dy * t)) <= extent + 1e-6;
          } else if (len <= 0) {
            inside = Math.max(Math.abs(fx - p0.x), Math.abs(fy - p0.y)) <= extent + 1e-6;
          } else if (extent <= 0) {
            if (Math.abs(dx) >= Math.abs(dy)) {
              const t = (fx - p0.x) / dx;
              if (t >= -1e-6 && t <= 1 + 1e-6) {
                const d = fy - (p0.y + dy * t);
                inside = d >= -0.5 - 1e-6 && d < 0.5 - 1e-6;
              }
            } else {
              const t = (fy - p0.y) / dy;
              if (t >= -1e-6 && t <= 1 + 1e-6) {
                const d = fx - (p0.x + dx * t);
                inside = d >= -0.5 - 1e-6 && d < 0.5 - 1e-6;
              }
            }
          } else {
            let tMin = 0;
            let tMax = 1;
            let ok = true;
            if (Math.abs(dx) < 1e-6) {
              if (Math.abs(fx - p0.x) > extent + 1e-6) ok = false;
            } else {
              let tx0 = (fx - extent - p0.x) / dx;
              let tx1 = (fx + extent - p0.x) / dx;
              if (tx0 > tx1) [tx0, tx1] = [tx1, tx0];
              if (tx0 > tMin) tMin = tx0;
              if (tx1 < tMax) tMax = tx1;
            }
            if (ok) {
              if (Math.abs(dy) < 1e-6) {
                if (Math.abs(fy - p0.y) > extent + 1e-6) ok = false;
              } else {
                let ty0 = (fy - extent - p0.y) / dy;
                let ty1 = (fy + extent - p0.y) / dy;
                if (ty0 > ty1) [ty0, ty1] = [ty1, ty0];
                if (ty0 > tMin) tMin = ty0;
                if (ty1 < tMax) tMax = ty1;
              }
            }
            inside = ok && tMin <= tMax + 1e-6;
          }
          if (inside) mask[y * canvasSize.width + x] = 255;
        }
      }
      return mask;
    };

    const readStrokeMask = (stroke: Stroke) => {
      const out = new Uint8Array(canvasSize.width * canvasSize.height);
      for (const [key, tile] of stroke.getMaskTiles().entries()) {
        const [tx, ty] = key.split(',').map(Number);
        const ox = tx * 256;
        const oy = ty * 256;
        const maxY = Math.min(256, canvasSize.height - oy);
        const maxX = Math.min(256, canvasSize.width - ox);
        for (let ly = 0; ly < maxY; ly++) {
          out.set(tile.subarray(ly * 256, ly * 256 + maxX), (oy + ly) * canvasSize.width + ox);
        }
      }
      return out;
    };

    const sizes = [1, 2, 3, 4, 7, 15, 24, 64, 100];
    const segments: Array<[{ x: number; y: number }, { x: number; y: number }]> = [
      [
        { x: 120.3, y: 120.7 },
        { x: 120.3, y: 120.7 },
      ], // zero-length
      [
        { x: 60.2, y: 150.4 },
        { x: 280.6, y: 150.4 },
      ], // horizontal across tile seam
      [
        { x: 255.4, y: 40.2 },
        { x: 255.4, y: 290.8 },
      ], // vertical along tile seam
      [
        { x: 210.1, y: 210.9 },
        { x: 290.7, y: 295.3 },
      ], // diagonal across 4 tiles
      [
        { x: 280.4, y: 70.1 },
        { x: 60.8, y: 130.6 },
      ], // reverse shallow
      [
        { x: 180.5, y: 290.2 },
        { x: 140.2, y: 20.8 },
      ], // reverse steep
      [
        { x: -10, y: 10 },
        { x: 40, y: 30 },
      ], // clipped at canvas edge
    ];

    const expectMaskEqual = (actual: Uint8Array, expected: Uint8Array, label: string) => {
      expect(actual.byteLength, label).toBe(expected.byteLength);
      for (let i = 0; i < actual.byteLength; i++) {
        if (actual[i] !== expected[i]) {
          const x = i % canvasSize.width;
          const y = Math.floor(i / canvasSize.width);
          throw new Error(`${label}: mismatch at (${x},${y}) actual=${actual[i]} expected=${expected[i]}`);
        }
      }
    };

    for (const shape of ['circle', 'square'] as const) {
      for (const size of sizes) {
        const pt = { x: 254.6, y: 257.2 };
        const sPt = new Stroke({ layerId: 'l1', style: { shape, color: [0, 0, 0, 255], size, opacity: 1 }, canvasSize });
        sPt.stampPoint(pt);
        const revAfterFirst = sPt.getRevision();
        // Repeated identical stamp must not bump revision
        sPt.stampPoint(pt);
        expect(sPt.getRevision()).toBe(revAfterFirst);
        expectMaskEqual(readStrokeMask(sPt), refPoint(shape, size, pt), `point ${shape} ${size}`);

        for (let si = 0; si < segments.length; si++) {
          const [from, to] = segments[si];
          const sSeg = new Stroke({ layerId: 'l1', style: { shape, color: [0, 0, 0, 255], size, opacity: 1 }, canvasSize });
          sSeg.stampSegment(from, to);
          expectMaskEqual(readStrokeMask(sSeg), refSegment(shape, size, from, to), `seg[${si}] ${shape} ${size}`);
        }
      }
    }
  });

  it('compares alpha channel when threshold > 0 in flood fill, auto-select, and color-range select, and returns false on no-op fillMaskArea', () => {
    const w = 4;
    const h = 1;
    const rgba = new Uint8Array(w * h * 4);
    // (0,0): opaque black, (1,0): transparent black, (2,0): semi-transparent black, (3,0): near-opaque black
    rgba.set([0, 0, 0, 255], 0);
    rgba.set([0, 0, 0, 0], 4);
    rgba.set([0, 0, 0, 128], 8);
    rgba.set([0, 0, 0, 250], 12);

    const rangeMask = selectColorRangeMask(rgba, w, h, [0, 0, 0, 255], 10);
    expect(Array.from(rangeMask)).toEqual([1, 0, 0, 1]);

    const autoMask = autoSelectRegionMask(rgba, w, h, 0, 0, 10);
    expect(Array.from(autoMask)).toEqual([1, 0, 0, 0]);

    const fillBuf = new Uint8Array(rgba);
    scanlineFloodFill(fillBuf, w, h, 0, 0, [255, 0, 0, 255], 10);
    expect(Array.from(fillBuf.subarray(0, 4))).toEqual([255, 0, 0, 255]);
    expect(Array.from(fillBuf.subarray(4, 8))).toEqual([0, 0, 0, 0]);

    const emptyMask = new Uint8Array(w * h);
    expect(fillMaskArea(fillBuf, emptyMask, [10, 20, 30, 255])).toBe(false);
    const sameColorMask = new Uint8Array([1, 0, 0, 0]);
    expect(fillMaskArea(fillBuf, sameColorMask, [255, 0, 0, 255])).toBe(false);
    expect(fillMaskArea(fillBuf, sameColorMask, [0, 255, 0, 255])).toBe(true);
  });
});
