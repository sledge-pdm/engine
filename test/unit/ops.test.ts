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
});
