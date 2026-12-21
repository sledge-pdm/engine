import { afterAll, describe, expect, it } from 'vitest';
import { createEmptySurface, Stroke, TileStore, transparent, type BrushShape } from '../../src';
import { WebGLTileCompositor } from '../../src/webgl';

interface LoadedGolden {
  readonly data: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
}

async function loadGoldenPng(url: URL): Promise<LoadedGolden> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load golden PNG: ${url.href}`);
  }
  const blob = await res.blob();
  const bitmap = await createImageBitmap(blob);
  const canvas = document.createElement('canvas');
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return { data: img.data, width: canvas.width, height: canvas.height };
}

function expectPixelsEqual(actual: Uint8ClampedArray, expected: Uint8ClampedArray, width: number): void {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i++) {
    if (actual[i] !== expected[i]) {
      const px = Math.floor(i / 4);
      const x = px % width;
      const y = Math.floor(px / width);
      const ch = ['R', 'G', 'B', 'A'][i & 3];
      throw new Error(`Pixel mismatch at (${x},${y}) ${ch}: actual=${actual[i]}, expected=${expected[i]}`);
    }
  }
}

describe('Stroke + WebGLTileCompositor circle & square brush kernels (golden PNG parity)', () => {
  const tiles = new TileStore();
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const compositor = new WebGLTileCompositor(canvas, tiles, { gpuCacheMode: 'array-atlas', maxHotTiles: 256 });

  afterAll(() => {
    compositor.dispose();
  });

  async function verifyPointGolden(shape: BrushShape, url: URL): Promise<void> {
    const expected = await loadGoldenPng(url);
    const size = expected.width - 2;
    const pos = expected.width / 2;
    const canvasSize = { width: expected.width, height: expected.height };

    const stroke = new Stroke({
      layerId: 'l0',
      style: { shape, color: [0, 0, 0, 255], size, opacity: 1 },
      canvasSize,
    });
    stroke.stampPoint({ x: pos, y: pos });

    const baseSurface = createEmptySurface('rgba8');
    const liveScene = {
      canvasSize,
      background: transparent,
      layers: [{ id: 'l0', visible: true, opacity: 1, blendMode: 'Normal' as any, surface: baseSurface }],
    };
    const liveOut = compositor.renderToRgba(liveScene, { overlays: [stroke] });
    expectPixelsEqual(liveOut, expected.data, expected.width);

    const committedSurface = tiles.applyTilePatch(baseSurface, stroke.createPatch(tiles, baseSurface).tiles);
    const committedOut = compositor.renderToRgba({
      ...liveScene,
      layers: [{ ...liveScene.layers[0], surface: committedSurface }],
    });
    expectPixelsEqual(committedOut, expected.data, expected.width);
    expect(compositor.getGL().getError()).toBe(0);
  }

  async function verifySegmentGolden(shape: BrushShape, size: number, from: [number, number], to: [number, number], url: URL): Promise<void> {
    const expected = await loadGoldenPng(url);
    const canvasSize = { width: expected.width, height: expected.height };

    const stroke = new Stroke({
      layerId: 'l0',
      style: { shape, color: [0, 0, 0, 255], size, opacity: 1 },
      canvasSize,
    });
    stroke.stampSegment({ x: from[0], y: from[1] }, { x: to[0], y: to[1] });

    const baseSurface = createEmptySurface('rgba8');
    const liveScene = {
      canvasSize,
      background: transparent,
      layers: [{ id: 'l0', visible: true, opacity: 1, blendMode: 'Normal' as any, surface: baseSurface }],
    };
    const liveOut = compositor.renderToRgba(liveScene, { overlays: [stroke] });
    expectPixelsEqual(liveOut, expected.data, expected.width);

    const committedSurface = tiles.applyTilePatch(baseSurface, stroke.createPatch(tiles, baseSurface).tiles);
    const committedOut = compositor.renderToRgba({
      ...liveScene,
      layers: [{ ...liveScene.layers[0], surface: committedSurface }],
    });
    expectPixelsEqual(committedOut, expected.data, expected.width);
    expect(compositor.getGL().getError()).toBe(0);
  }

  const sizes = [1, 2, 3, 4, 5, 6, 7];
  for (const shape of ['circle', 'square'] as const) {
    for (const sz of sizes) {
      const dim = sz + 2;
      const filename = `${dim}x${dim}_black_${sz}px.png`;
      it(`${shape} point matches ${filename}`, async () => {
        await verifyPointGolden(shape, new URL(`../fixtures/kernels/${shape}/${filename}`, import.meta.url));
      });
    }

    const seg1px: Array<[string, [number, number], [number, number]]> = [
      ['vert', [1.5, 1.5], [1.5, 5.5]],
      ['hori', [1.5, 1.5], [5.5, 1.5]],
      ['dia', [1.5, 1.5], [5.5, 5.5]],
    ];
    for (const [kind, from, to] of seg1px) {
      it(`${shape} 1px segment matches 7x7_black_1px_${kind}.png`, async () => {
        await verifySegmentGolden(shape, 1, from, to, new URL(`../fixtures/kernels/${shape}/segment/7x7_black_1px_${kind}.png`, import.meta.url));
      });
    }

    const seg4px: Array<[string, [number, number], [number, number]]> = [
      ['vert', [2.0, 2.0], [2.0, 5.0]],
      ['hori', [2.0, 2.0], [5.0, 2.0]],
      ['dia', [2.0, 2.0], [5.0, 5.0]],
    ];
    for (const [kind, from, to] of seg4px) {
      it(`${shape} 4px segment matches 7x7_black_4px_${kind}.png`, async () => {
        await verifySegmentGolden(shape, 4, from, to, new URL(`../fixtures/kernels/${shape}/segment/7x7_black_4px_${kind}.png`, import.meta.url));
      });
    }
  }

  it('maintains zero seam artifacts across 256px tile boundaries', () => {
    const canvasSize = { width: 512, height: 512 };
    const baseSurface = createEmptySurface('rgba8');
    for (const shape of ['circle', 'square'] as const) {
      const stroke = new Stroke({
        layerId: 'l0',
        style: { shape, color: [255, 64, 128, 255], size: 15, opacity: 1 },
        canvasSize,
      });
      stroke.stampPoint({ x: 240, y: 240 });
      stroke.stampSegment({ x: 240, y: 240 }, { x: 272, y: 272 });
      stroke.stampPoint({ x: 272, y: 272 });
      expect(stroke.getMaskTiles().size).toBe(4);

      const live = compositor.renderToRgba(
        {
          canvasSize,
          background: transparent,
          layers: [{ id: 'l0', visible: true, opacity: 1, blendMode: 'Normal' as any, surface: baseSurface }],
        },
        { overlays: [stroke] }
      );
      for (const [px, py] of [
        [255, 255],
        [256, 255],
        [255, 256],
        [256, 256],
      ]) {
        const off = (py * 512 + px) * 4;
        expect([live[off], live[off + 1], live[off + 2], live[off + 3]]).toEqual([255, 64, 128, 255]);
      }
    }
  });
});
