import { describe, expect, it } from 'vitest';
import { applyEffectCpu, BlendMode, composeSceneCpu, FloatingMove, ProjectSession, Stroke } from '../../src';
import { WebGLTileCompositor } from '../../src/webgl';

describe('WebGLTileCompositor: Porter-Duff blend modes, live overlays, caching, and context-loss recovery', () => {
  it('matches composeSceneCpu across all 8 blend modes and preserves RGB over transparent backdrop', () => {
    const project = new ProjectSession();
    const size = { width: 64, height: 64 };
    const bottomBuf = new Uint8Array(64 * 64 * 4);
    const topBuf = new Uint8Array(64 * 64 * 4);

    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const o = (y * 64 + x) * 4;
        if (x < 32) {
          bottomBuf.set([x * 7, y * 4, 180, 160], o);
        }
        if (y < 48) {
          topBuf.set([220, x * 3, y * 5, 140], o);
        }
      }
    }

    project.io.resetWithLayers(
      [
        { id: 'top', name: 'Top', rgba: topBuf, opacity: 0.85, blendMode: BlendMode.normal },
        { id: 'bot', name: 'Bottom', rgba: bottomBuf, opacity: 0.9, blendMode: BlendMode.normal },
      ],
      size
    );

    const canvas = document.createElement('canvas');
    const compositor = new WebGLTileCompositor(canvas, project.tiles);

    try {
      for (const mode of Object.values(BlendMode)) {
        project.layers.setProps('top', { blendMode: mode });
        const scene = project.buildRenderScene();
        const gpuOut = compositor.renderToRgba(scene);
        const cpuOut = composeSceneCpu(scene, project.tiles);
        expect(computeMaxAbsDiff(gpuOut, cpuOut)).toBeLessThanOrEqual(2);
      }
    } finally {
      compositor.dispose();
    }
  });

  it('matches live Stroke, FloatingMove, and LayerPatch overlays against committed surfaces and hits per-tile cache', () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 512, height: 512 });
    const layerId = project.layers.activeId;

    const canvas = document.createElement('canvas');
    const compositor = new WebGLTileCompositor(canvas, project.tiles);

    try {
      // 1. Multi-tile Stroke: untouched tile hits composite cache on subsequent stamp!
      const stroke = new Stroke({
        layerId,
        style: { shape: 'circle', color: [240, 80, 40, 255], size: 12, opacity: 0.75 },
        canvasSize: project.canvas.size,
      });
      stroke.stampPoint({ x: 40, y: 40 });
      stroke.stampPoint({ x: 320, y: 40 });

      const stats1 = compositor.compose(project.buildRenderScene(), { overlays: [stroke] });
      expect(stats1.tilesRecomposed).toBe(2);
      expect(stats1.tilesCacheHit).toBe(0);

      // Stamp only in tile (1, 0) -> tile (0, 0) must be a composite cache hit!
      stroke.stampPoint({ x: 350, y: 60 });
      const stats2 = compositor.compose(project.buildRenderScene(), { overlays: [stroke] });
      expect(stats2.tilesRecomposed).toBe(1);
      expect(stats2.tilesCacheHit).toBe(1);

      const liveStrokeRgba = compositor.renderToRgba(project.buildRenderScene(), { overlays: [stroke] });
      project.layers.applyPatch(stroke.createPatch(project.tiles, project.layers.get(layerId)!.surface));
      const committedStrokeRgba = compositor.renderToRgba(project.buildRenderScene());
      expect(computeMaxAbsDiff(liveStrokeRgba, committedStrokeRgba)).toBeLessThanOrEqual(1);

      // 2. Live FloatingMove overlay === committed FloatingMove pixels
      const mask = new Uint8Array(512 * 512);
      for (let y = 30; y < 50; y++) {
        for (let x = 30; x < 50; x++) {
          mask[y * 512 + x] = 1;
        }
      }
      const fullBefore = project.layers.readRgba(layerId);
      const floatPx = new Uint8Array(20 * 20 * 4);
      for (let y = 0; y < 20; y++) {
        for (let x = 0; x < 20; x++) {
          const sOff = ((30 + y) * 512 + (30 + x)) * 4;
          floatPx.set(fullBefore.subarray(sOff, sOff + 4), (y * 20 + x) * 4);
        }
      }

      const fm = new FloatingMove({
        targetLayerId: layerId,
        canvasSize: project.canvas.size,
        liftedMask: mask,
        liftBounds: { x: 30, y: 30, width: 20, height: 20 },
        floatingPixels: floatPx,
        floatingSize: { width: 20, height: 20 },
        origin: { x: 30, y: 30 },
        offset: { x: 95.4, y: 40.2 },
      });

      const liveFloatRgba = compositor.renderToRgba(project.buildRenderScene(), { overlays: [fm] });
      project.layers.applyPatch(fm.createPatch(project.tiles, project.layers.get(layerId)!.surface));
      const committedFloatRgba = compositor.renderToRgba(project.buildRenderScene());
      expect(computeMaxAbsDiff(liveFloatRgba, committedFloatRgba)).toBeLessThanOrEqual(1);

      // 3. Live LayerPatch overlay === committed LayerPatch pixels
      const fxPatch = applyEffectCpu(layerId, project.layers.get(layerId)!.surface, project.canvas.size, project.tiles, {
        kind: 'invert',
      });
      const livePatchRgba = compositor.renderToRgba(project.buildRenderScene(), { overlays: [fxPatch] });
      project.layers.applyPatch(fxPatch);
      const committedPatchRgba = compositor.renderToRgba(project.buildRenderScene());
      expect(computeMaxAbsDiff(livePatchRgba, committedPatchRgba)).toBe(0);

      // 4. Viewport culling evaluates only visible tiles
      const culled = compositor.compose(project.buildRenderScene(), {
        visibleRect: { x: 0, y: 0, width: 200, height: 200 },
      });
      expect(culled.tilesEvaluated).toBe(1);
    } finally {
      compositor.dispose();
    }
  });

  it('recovers automatically from simulated WEBGL_lose_context without losing a single pixel and evicts LRU tiles cleanly', async () => {
    const project = new ProjectSession();
    const size = { width: 1536, height: 1536 }; // 6x6 = 36 tiles
    const full = new Uint8Array(size.width * size.height * 4);
    for (let ty = 0; ty < 6; ty++) {
      for (let tx = 0; tx < 6; tx++) {
        const px = tx * 256 + 10;
        const py = ty * 256 + 10;
        const off = (py * size.width + px) * 4;
        full.set([tx * 40 + 15, ty * 40 + 25, 180, 255], off);
      }
    }
    project.io.resetWithLayers([{ id: 'l1', name: 'Grid', rgba: full }], size, {
      background: [15, 25, 35, 255],
    });

    const canvas = document.createElement('canvas');
    let lostFired = 0;
    let restoredFired = 0;
    let resolveRestored!: () => void;
    const restoredPromise = new Promise<void>((resolve) => {
      resolveRestored = resolve;
    });

    // Small maxHotTiles (16) forces LRU eviction across the 36-tile render!
    const compositor = new WebGLTileCompositor(canvas, project.tiles, {
      maxHotTiles: 16,
      slotsPerPage: 16,
      onContextLost: () => {
        lostFired++;
      },
      onContextRestored: () => {
        restoredFired++;
        resolveRestored();
      },
    });

    try {
      const beforeLoss = compositor.renderToRgba(project.buildRenderScene());
      expect(compositor.getCacheStats().evictions).toBeGreaterThan(0);

      const loseExt = compositor.getGL().getExtension('WEBGL_lose_context');
      expect(loseExt).not.toBeNull();

      loseExt!.loseContext();
      await new Promise((r) => setTimeout(r, 30));
      expect(compositor.isContextLost()).toBe(true);
      expect(lostFired).toBe(1);

      loseExt!.restoreContext();
      await restoredPromise;
      expect(restoredFired).toBe(1);
      expect(compositor.isContextLost()).toBe(false);

      // Re-rendering after context restore pulls tiles straight from project.tiles and matches bit-for-bit!
      const afterRestore = compositor.renderToRgba(project.buildRenderScene());
      expect(computeMaxAbsDiff(afterRestore, beforeLoss)).toBe(0);
    } finally {
      compositor.dispose();
    }
  });

  it('premultiplies default framebuffer output when premultipliedAlpha is enabled while keeping renderToRgba straight-alpha', () => {
    const project = new ProjectSession();
    const size = { width: 16, height: 16 };
    const buf = new Uint8Array(16 * 16 * 4);
    for (let i = 0; i < 16 * 16; i++) {
      buf.set([255, 128, 64, 128], i * 4);
    }
    project.io.resetWithLayers([{ id: 'l1', name: 'Semi', rgba: buf }], size, {
      background: [0, 0, 0, 0],
    });

    const canvas = document.createElement('canvas');
    const compositor = new WebGLTileCompositor(canvas, project.tiles);
    try {
      const scene = project.buildRenderScene();
      const straight = compositor.renderToRgba(scene);
      expect([straight[0], straight[1], straight[2], straight[3]]).toEqual([255, 128, 64, 128]);

      compositor.compose(scene);
      const gl = compositor.getGL();
      const px = new Uint8Array(4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      // 255 * (128/255) = 128, 128 * (128/255) ~= 64, 64 * (128/255) ~= 32
      expect(Math.abs(px[0] - 128)).toBeLessThanOrEqual(1);
      expect(Math.abs(px[1] - 64)).toBeLessThanOrEqual(1);
      expect(Math.abs(px[2] - 32)).toBeLessThanOrEqual(1);
      expect(px[3]).toBe(128);
    } finally {
      compositor.dispose();
    }
  });

  it('does not clobber TEXTURE0 when uploading Stroke/selection overlays in individual cache mode or with LayerPatch', () => {
    const project = new ProjectSession();
    const size = { width: 32, height: 32 };
    const baseBuf = new Uint8Array(32 * 32 * 4);
    for (let i = 0; i < 32 * 32; i++) {
      baseBuf.set([30, 120, 210, 255], i * 4);
    }
    project.io.resetWithLayers([{ id: 'l1', name: 'Base', rgba: baseBuf }], size, {
      background: [0, 0, 0, 0],
    });

    const selMask = new Uint8Array(32 * 32);
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        selMask[y * 32 + x] = 1;
      }
    }
    project.selection.set(selMask);

    const stroke = new Stroke({
      layerId: 'l1',
      style: { shape: 'square', color: [250, 20, 40, 255], size: 4, opacity: 1 },
      canvasSize: size,
      selectionMask: project.selection.getSurface(),
    });
    stroke.stampPoint({ x: 8, y: 8 });

    const canvas = document.createElement('canvas');
    const compositor = new WebGLTileCompositor(canvas, project.tiles, { gpuCacheMode: 'individual' });
    try {
      const scene = project.buildRenderScene();
      // Case 1: individual mode base tile + fresh Stroke + fresh selection clip texture
      const gpuIndividual = compositor.renderToRgba(scene, { overlays: [stroke] });
      const cpuIndividual = composeSceneCpu(scene, project.tiles, [stroke]);
      expect(computeMaxAbsDiff(gpuIndividual, cpuIndividual)).toBeLessThanOrEqual(1);

      // Case 2: LayerPatch (uses TEXTURE_2D on unit 0) + fresh Stroke with selection clip
      const patch = applyEffectCpu('l1', project.layers.get('l1')!.surface, size, project.tiles, { kind: 'invert' });
      const stroke2 = new Stroke({
        layerId: 'l1',
        style: { shape: 'circle', color: [10, 240, 60, 255], size: 5, opacity: 1 },
        canvasSize: size,
        selectionMask: project.selection.getSurface(),
      });
      stroke2.stampPoint({ x: 10, y: 10 });

      const gpuPatch = compositor.renderToRgba(scene, { overlays: [patch, stroke2] });
      const cpuPatch = composeSceneCpu(scene, project.tiles, [patch, stroke2]);
      expect(computeMaxAbsDiff(gpuPatch, cpuPatch)).toBeLessThanOrEqual(1);
      expect(compositor.getGL().getError()).toBe(0);
    } finally {
      compositor.dispose();
    }
  });
});

function computeMaxAbsDiff(a: Uint8ClampedArray, b: Uint8ClampedArray): number {
  expect(a.length).toBe(b.length);
  let maxDiff = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxDiff) maxDiff = d;
  }
  return maxDiff;
}
