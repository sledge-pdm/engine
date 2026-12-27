import { describe, expect, it } from 'vitest';
import { applyEffectCpu, BlendMode, composeSceneCpu, FloatingMove, ProjectSession, Stroke, type TileKey } from '../../src';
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

  it('renders viewport-fixed transform (pan/zoom/flip/backdrop/mipmap) with preserveDrawingBuffer:false and 8192x8192 canvas', () => {
    const project = new ProjectSession();
    const size = { width: 8192, height: 8192 };
    project.io.initNew(size, { background: [0, 0, 0, 0] });
    const layerId = project.layers.activeId;

    const tile0 = new Uint8Array(256 * 256 * 4);
    for (let y = 20; y < 84; y++) {
      for (let x = 10; x < 74; x++) {
        tile0.set([255, 0, 0, 255], (y * 256 + x) * 4);
      }
    }
    const tileFar = new Uint8Array(256 * 256 * 4);
    for (let y = 160; y < 224; y++) {
      for (let x = 160; x < 224; x++) {
        tileFar.set([0, 80, 255, 255], (y * 256 + x) * 4);
      }
    }
    project.layers.applyPatch(
      {
        kind: 'layerPatch',
        layerId,
        tiles: new Map([
          ['0,0', tile0],
          ['15,15', tileFar],
        ]),
      },
      { register: false }
    );

    const canvas = document.createElement('canvas');
    const compositor = new WebGLTileCompositor(canvas, project.tiles);
    try {
      const gl = compositor.getGL();
      expect(gl.getContextAttributes()?.preserveDrawingBuffer).toBe(false);

      const readViewportPx = (vx: number, vy: number): [number, number, number, number] => {
        const px = new Uint8Array(4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.readPixels(vx, canvas.height - 1 - vy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        return [px[0], px[1], px[2], px[3]];
      };

      // 1. Pan + 2x zoom centered near (4000, 4000) without resizing backing buffer to 8192x8192
      const scene = project.buildRenderScene();
      const stats1 = compositor.compose(scene, {
        viewport: {
          pixelWidth: 200,
          pixelHeight: 200,
          cssWidth: 200,
          cssHeight: 200,
          transform: [2, 0, 0, 2, 100 - 4010 * 2, 100 - 4010 * 2],
          filter: 'nearest',
          backdrop: {
            baseColor: [240, 240, 240, 255],
            checkerColor: [0, 0, 0, 32],
            checkerSize: 16,
          },
        },
      });
      expect(canvas.width).toBe(200);
      expect(canvas.height).toBe(200);
      expect(stats1.tilesEvaluated).toBeLessThanOrEqual(4);
      expect(readViewportPx(100, 100)).toEqual([0, 80, 255, 255]);

      // 2. Semi-transparent background parity between empty tile and empty spot in non-empty tile
      project.canvas.setBackground([100, 0, 200, 128], { register: false });
      const semiScene = project.buildRenderScene();
      compositor.compose(semiScene, {
        viewport: {
          pixelWidth: 200,
          pixelHeight: 200,
          cssWidth: 200,
          cssHeight: 200,
          transform: [0.5, 0, 0, 0.5, 0, 0],
          filter: 'mipmap',
          backdrop: {
            baseColor: [200, 200, 200, 255],
            checkerColor: [0, 0, 0, 0],
            checkerSize: 0,
          },
        },
      });
      const inNonEmptyTile = readViewportPx(1, 1);
      const inEmptyTile = readViewportPx(150, 1);
      for (let ch = 0; ch < 4; ch++) {
        expect(Math.abs(inNonEmptyTile[ch] - inEmptyTile[ch])).toBeLessThanOrEqual(2);
      }

      // 3. Opaque background hides checkerboard identically on empty & non-empty tiles (O3)
      project.canvas.setBackground([30, 60, 90, 255], { register: false });
      const opaqueScene = project.buildRenderScene();
      compositor.compose(opaqueScene, {
        viewport: {
          pixelWidth: 200,
          pixelHeight: 200,
          cssWidth: 200,
          cssHeight: 200,
          transform: [0.5, 0, 0, 0.5, 0, 0],
          filter: 'nearest',
          backdrop: {
            baseColor: [255, 255, 255, 255],
            checkerColor: [255, 0, 0, 255],
            checkerSize: 8,
          },
        },
      });
      expect(readViewportPx(1, 1)).toEqual([30, 60, 90, 255]);
      expect(readViewportPx(150, 1)).toEqual([30, 60, 90, 255]);

      // 4. Horizontal flip (negative determinant) renders without face culling
      project.canvas.setBackground([0, 0, 0, 0], { register: false });
      compositor.compose(project.buildRenderScene(), {
        viewport: {
          pixelWidth: 200,
          pixelHeight: 200,
          cssWidth: 200,
          cssHeight: 200,
          transform: [-1, 0, 0, 1, 100, 0], // cx=20 -> vx=80
          filter: 'nearest',
        },
      });
      expect(readViewportPx(80, 30)).toEqual([255, 0, 0, 255]);
      expect(gl.getError()).toBe(0);
    } finally {
      compositor.dispose();
    }
  });

  it('maintains mipmap luminance continuity and clean boundary texels across partial edge tiles (O2, O6)', () => {
    const project = new ProjectSession();
    const width = 300;
    const height = 300;
    project.io.initNew({ width, height }, { background: [255, 255, 255, 255] });
    const layerId = project.layers.activeId;

    // 4px-period vertical 1px black stripes across 300x300 (theoretical mean = 191.25)
    const buf = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const v = x % 4 === 0 ? 0 : 255;
        const o = (y * width + x) * 4;
        buf[o] = v;
        buf[o + 1] = v;
        buf[o + 2] = v;
        buf[o + 3] = 255;
      }
    }
    project.layers.replaceRgba(layerId, buf, { register: false });

    const canvas = document.createElement('canvas');
    const compositor = new WebGLTileCompositor(canvas, project.tiles);
    try {
      const gl = compositor.getGL();
      const readPx = (vx: number, vy: number): [number, number, number, number] => {
        const px = new Uint8Array(4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.readPixels(vx, canvas.height - 1 - vy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        return [px[0], px[1], px[2], px[3]];
      };

      const renderAtQuarter = (useCompositeCache: boolean) => {
        compositor.compose(project.buildRenderScene(), {
          useCompositeCache,
          viewport: {
            pixelWidth: 100,
            pixelHeight: 100,
            cssWidth: 100,
            cssHeight: 100,
            transform: [0.25, 0, 0, 0.25, 0, 0],
            filter: 'mipmap',
          },
        });
      };

      for (const useCache of [true, false]) {
        renderAtQuarter(useCache);
        const fullSample = readPx(32, 32);
        const edgeSample = readPx(68, 32);
        expect(Math.abs(fullSample[0] - 191)).toBeLessThanOrEqual(3);
        expect(Math.abs(edgeSample[0] - fullSample[0])).toBeLessThanOrEqual(3);
        expect(gl.getError()).toBe(0);
      }

      // Boundary 1px texel accuracy at 1:1 nearest & linear without u_uvClamp (O2)
      compositor.compose(project.buildRenderScene(), {
        viewport: {
          pixelWidth: 300,
          pixelHeight: 300,
          cssWidth: 300,
          cssHeight: 300,
          transform: [1, 0, 0, 1, 0, 0],
          filter: 'nearest',
        },
      });
      // x=0 -> 0 (black), x=255 -> 255 (white), x=256 -> 0 (black), x=299 -> 255 (white)
      expect(readPx(0, 10)).toEqual([0, 0, 0, 255]);
      expect(readPx(255, 10)).toEqual([255, 255, 255, 255]);
      expect(readPx(256, 10)).toEqual([0, 0, 0, 255]);
      expect(readPx(299, 10)).toEqual([255, 255, 255, 255]);

      // Resizing 300x300 -> 280x280 updates partial edge tile dimensions cleanly
      project.canvas.resize({ width: 280, height: 280 }, { register: false });
      renderAtQuarter(true);
      const resizedEdgeSample = readPx(66, 32);
      expect(Math.abs(resizedEdgeSample[0] - 191)).toBeLessThanOrEqual(3);
      expect(gl.getError()).toBe(0);
    } finally {
      compositor.dispose();
    }
  });

  it('skips backdrop pass on full views, handles Early-Z / depth:false, and checks rotated outer edges (D5)', () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 512, height: 256 }, { background: [0, 0, 0, 0] });
    const layerId = project.layers.activeId;

    const tile0 = new Uint8Array(256 * 256 * 4);
    const tile1 = new Uint8Array(256 * 256 * 4);
    for (let i = 0; i < 256 * 256; i++) {
      tile0.set([20, 180, 90, 255], i * 4);
      tile1.set([40, 80, 220, 255], i * 4);
    }

    project.layers.applyPatch(
      {
        kind: 'layerPatch',
        layerId,
        tiles: new Map([
          ['0,0', tile0],
          ['1,0', tile1],
        ]),
      },
      { register: false }
    );

    for (const depth of [true, false]) {
      const canvas = document.createElement('canvas');
      const compositor = new WebGLTileCompositor(canvas, project.tiles, { contextAttributes: { depth } });
      try {
        const gl = compositor.getGL();
        const readPx = (vx: number, vy: number): [number, number, number, number] => {
          const px = new Uint8Array(4);
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.readPixels(vx, canvas.height - 1 - vy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
          return [px[0], px[1], px[2], px[3]];
        };
        const vp = {
          pixelWidth: 512,
          pixelHeight: 256,
          cssWidth: 512,
          cssHeight: 256,
          transform: [1, 0, 0, 1, 0, 0] as const,
          filter: 'nearest' as const,
          backdrop: {
            baseColor: [240, 240, 240, 255] as [number, number, number, number],
            checkerColor: [0, 0, 0, 0] as [number, number, number, number],
            checkerSize: 0,
          },
        };

        const fullScene = project.buildRenderScene();
        compositor.compose(fullScene, { viewport: vp });
        const warmStats = compositor.compose(fullScene, { viewport: vp });
        expect(warmStats.drawCalls).toBe(2); // 2 tiles only, backdrop pass skipped
        expect(readPx(100, 100)).toEqual([20, 180, 90, 255]);
        expect(readPx(350, 100)).toEqual([40, 80, 220, 255]);

        // Mixed non-empty (0,0) + empty (1,0)
        project.layers.applyPatch({ kind: 'layerPatch', layerId, tiles: new Map([['1,0', null]]) }, { register: false });
        const mixedScene = project.buildRenderScene();
        compositor.compose(mixedScene, { viewport: vp });
        const mixedWarmStats = compositor.compose(mixedScene, { viewport: vp });
        expect(mixedWarmStats.drawCalls).toBe(2); // 1 tile + 1 backdrop pass
        expect(readPx(100, 100)).toEqual([20, 180, 90, 255]);
        expect(readPx(350, 100)).toEqual([240, 240, 240, 255]);

        // D5: Compare rotated (30 deg & 37 deg) Early-Z mixed rendering against depth:false reference
        if (depth) {
          for (const deg of [30, 37]) {
            const rad = (deg * Math.PI) / 180;
            const cos = Math.cos(rad) * 0.6;
            const sin = Math.sin(rad) * 0.6;
            const rotVp = {
              pixelWidth: 400,
              pixelHeight: 400,
              cssWidth: 400,
              cssHeight: 400,
              transform: [cos, sin, -sin, cos, 200, 80] as const,
              filter: 'nearest' as const,
              backdrop: {
                baseColor: [255, 255, 255, 255] as [number, number, number, number],
                checkerColor: [0, 0, 0, 0] as [number, number, number, number],
                checkerSize: 0,
              },
            };
            compositor.compose(mixedScene, { viewport: rotVp });
            const ezPixels = new Uint8Array(400 * 400 * 4);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.readPixels(0, 0, 400, 400, gl.RGBA, gl.UNSIGNED_BYTE, ezPixels);

            // Compare against depth:false compositor
            const refCanvas = document.createElement('canvas');
            const refComp = new WebGLTileCompositor(refCanvas, project.tiles, { contextAttributes: { depth: false } });
            try {
              refComp.compose(mixedScene, { viewport: rotVp });
              const refPixels = new Uint8Array(400 * 400 * 4);
              const refGl = refComp.getGL();
              refGl.bindFramebuffer(refGl.FRAMEBUFFER, null);
              refGl.readPixels(0, 0, 400, 400, refGl.RGBA, refGl.UNSIGNED_BYTE, refPixels);

              let differingPx = 0;
              for (let i = 0; i < ezPixels.length; i += 4) {
                if (
                  ezPixels[i] !== refPixels[i] ||
                  ezPixels[i + 1] !== refPixels[i + 1] ||
                  ezPixels[i + 2] !== refPixels[i + 2] ||
                  ezPixels[i + 3] !== refPixels[i + 3]
                ) {
                  differingPx++;
                }
              }
              expect(differingPx).toBe(0);
            } finally {
              refComp.dispose();
            }
          }
        }

        expect(gl.getError()).toBe(0);
        project.layers.applyPatch({ kind: 'layerPatch', layerId, tiles: new Map([['1,0', tile1]]) }, { register: false });
      } finally {
        compositor.dispose();
      }
    }
  });

  it('protects in-frame queued tiles from LRU eviction when visible tiles exceed maxCompositeTiles (D1)', () => {
    const project = new ProjectSession();
    const tilesPerSide = 6; // 36 tiles > maxCompositeTiles (16)
    const size = { width: tilesPerSide * 256, height: tilesPerSide * 256 };
    project.io.initNew(size, { background: [0, 0, 0, 0] });
    const layerId = project.layers.activeId;

    const patchTiles = new Map<TileKey, Uint8Array>();
    for (let ty = 0; ty < tilesPerSide; ty++) {
      for (let tx = 0; tx < tilesPerSide; tx++) {
        const buf = new Uint8Array(256 * 256 * 4);
        const r = tx * 40 + 20;
        const g = ty * 40 + 20;
        const b = ((tx + ty) * 20 + 30) & 255;
        for (let i = 0; i < 256 * 256; i++) {
          const o = i * 4;
          buf[o] = r;
          buf[o + 1] = g;
          buf[o + 2] = b;
          buf[o + 3] = 255;
        }
        patchTiles.set(`${tx},${ty}`, buf);
      }
    }
    project.layers.applyPatch({ kind: 'layerPatch', layerId, tiles: patchTiles }, { register: false });

    const canvas = document.createElement('canvas');
    // Force overflow: 36 visible non-empty tiles in a single frame with maxCompositeTiles=16
    const compositor = new WebGLTileCompositor(canvas, project.tiles, { maxHotTiles: 64, maxCompositeTiles: 16 });
    try {
      const gl = compositor.getGL();
      const vp = {
        pixelWidth: 384,
        pixelHeight: 384,
        cssWidth: 384,
        cssHeight: 384,
        transform: [0.25, 0, 0, 0.25, 0, 0] as const, // 1536 -> 384 (64px per tile)
        filter: 'nearest' as const,
      };
      compositor.compose(project.buildRenderScene(), { viewport: vp });

      const px = new Uint8Array(4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      for (let ty = 0; ty < tilesPerSide; ty++) {
        for (let tx = 0; tx < tilesPerSide; tx++) {
          const vx = tx * 64 + 32;
          const vy = ty * 64 + 32;
          gl.readPixels(vx, canvas.height - 1 - vy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
          const expectedR = tx * 40 + 20;
          const expectedG = ty * 40 + 20;
          const expectedB = ((tx + ty) * 20 + 30) & 255;
          expect([px[0], px[1], px[2], px[3]]).toEqual([expectedR, expectedG, expectedB, 255]);
        }
      }
      expect(gl.getError()).toBe(0);
    } finally {
      compositor.dispose();
    }
  });

  it('skips per-tile signature evaluation on unchanged-scene pan/zoom and invalidates on edits or overlays (O1)', () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 512, height: 256 }, { background: [0, 0, 0, 0] });
    const layerId = project.layers.activeId;

    const tile0 = new Uint8Array(256 * 256 * 4);
    for (let i = 0; i < 256 * 256; i++) tile0.set([200, 40, 40, 255], i * 4);
    project.layers.applyPatch({ kind: 'layerPatch', layerId, tiles: new Map([['0,0', tile0]]) }, { register: false });

    const canvas = document.createElement('canvas');
    const compositor = new WebGLTileCompositor(canvas, project.tiles);
    try {
      const gl = compositor.getGL();
      const readPx = (vx: number, vy: number): [number, number, number, number] => {
        const px = new Uint8Array(4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.readPixels(vx, canvas.height - 1 - vy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        return [px[0], px[1], px[2], px[3]];
      };

      const vpFull = {
        pixelWidth: 512,
        pixelHeight: 256,
        cssWidth: 512,
        cssHeight: 256,
        transform: [1, 0, 0, 1, 0, 0] as const,
        filter: 'nearest' as const,
      };
      const stats1 = compositor.compose(project.buildRenderScene(), { viewport: vpFull });
      expect(stats1.tilesRecomposed).toBe(1);
      expect(stats1.tilesCacheHit).toBe(0);

      // Camera-only pan -> scene unchanged fast path hits cache with 0 recomposes
      const statsPan = compositor.compose(project.buildRenderScene(), {
        viewport: { ...vpFull, transform: [1, 0, 0, 1, 10, 0] },
      });
      expect(statsPan.tilesRecomposed).toBe(0);
      expect(statsPan.tilesCacheHit).toBe(1);
      expect(readPx(20, 20)).toEqual([200, 40, 40, 255]);

      // Off-screen edit on tile (1,0) while viewing only tile (1,0), then pan back to tile (0,0) -> (0,0) still hits signature cache!
      const tile1 = new Uint8Array(256 * 256 * 4);
      for (let i = 0; i < 256 * 256; i++) tile1.set([40, 200, 80, 255], i * 4);
      project.layers.applyPatch({ kind: 'layerPatch', layerId, tiles: new Map([['1,0', tile1]]) }, { register: false });

      const statsRight = compositor.compose(project.buildRenderScene(), {
        viewport: { ...vpFull, pixelWidth: 256, cssWidth: 256, transform: [1, 0, 0, 1, -256, 0] },
      });
      expect(statsRight.tilesRecomposed).toBe(1);

      const statsBackBoth = compositor.compose(project.buildRenderScene(), { viewport: vpFull });
      expect(statsBackBoth.tilesRecomposed).toBe(0);
      expect(statsBackBoth.tilesCacheHit).toBe(2);

      // Active stroke overlay -> recomposes touched tile, and cancelling overlay restores clean tile immediately
      const stroke = new Stroke({
        layerId,
        canvasSize: project.canvas.size,
        style: { shape: 'square', color: [10, 20, 240, 255], size: 16, opacity: 1 },
      });
      stroke.stampPoint({ x: 30, y: 30 });
      const statsStroke = compositor.compose(project.buildRenderScene(), { viewport: vpFull, overlays: [stroke] });
      expect(statsStroke.tilesRecomposed).toBe(1);
      expect(statsStroke.tilesCacheHit).toBe(1);
      expect(readPx(30, 30)).toEqual([10, 20, 240, 255]);

      const statsAfterCancel = compositor.compose(project.buildRenderScene(), { viewport: vpFull });
      expect(statsAfterCancel.tilesRecomposed).toBe(1);
      expect(readPx(30, 30)).toEqual([200, 40, 40, 255]);

      // Opacity change immediately invalidates
      project.layers.setProps(layerId, { opacity: 0.5 }, { register: false });
      const statsOpacity = compositor.compose(project.buildRenderScene(), { viewport: vpFull });
      expect(statsOpacity.tilesRecomposed).toBe(2);
      expect(gl.getError()).toBe(0);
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
