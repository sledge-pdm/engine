import { afterAll, describe, expect, it } from 'vitest';
import { applyEffectCpu, makeTileKey, ProjectSession, transferImageCpu, type EffectSpec, type ImageTransferParams } from '../../src';
import { applyEffectWebGL, transferImageWebGL, WebGLTileCompositor } from '../../src/webgl';

describe('Localized applyEffectWebGL and transferImageWebGL parity and sparsity', () => {
  const canvas = document.createElement('canvas');
  const dummyProject = new ProjectSession();
  const compositor = new WebGLTileCompositor(canvas, dummyProject.tiles);
  const gl = compositor.getGL();

  afterAll(() => {
    compositor.dispose();
  });

  it('matches applyEffectCpu across all 8 effects on non-256 and sparse multi-tile canvases without allocating empty tiles', () => {
    // Non-square, non-multiple-of-256 canvas spanning 2x2 tiles (300x180 -> 2x1 tiles, rotated -> 180x300 -> 1x2 tiles)
    const size = { width: 300, height: 180 };
    const buf = new Uint8Array(size.width * size.height * 4);
    for (let y = 10; y < 160; y++) {
      for (let x = 15; x < 290; x++) {
        if ((x + y) % 3 === 0) continue;
        const o = (y * size.width + x) * 4;
        buf[o] = (x * 5 + 17) & 255;
        buf[o + 1] = (y * 7 + 43) & 255;
        buf[o + 2] = ((x ^ y) * 3) & 255;
        buf[o + 3] = 200;
      }
    }

    const specs: Array<{ spec: EffectSpec; maxMae: number }> = [
      { spec: { kind: 'invert' }, maxMae: 0.01 },
      { spec: { kind: 'grayscale', standard: 'bt709' }, maxMae: 0.05 },
      { spec: { kind: 'grayscale', standard: 'bt601' }, maxMae: 0.05 },
      { spec: { kind: 'brightnessContrast', brightness: 25, contrast: -30 }, maxMae: 0.05 },
      { spec: { kind: 'posterize', levels: 5 }, maxMae: 0.05 },
      { spec: { kind: 'dithering', mode: 'ordered', levels: 4, strength: 1 }, maxMae: 0.05 },
      { spec: { kind: 'dithering', mode: 'random', levels: 6, strength: 0.8 }, maxMae: 0.5 },
      { spec: { kind: 'gaussianBlur', radius: 6, alphaMode: 'skip' }, maxMae: 0.5 },
      { spec: { kind: 'gaussianBlur', radius: 8, alphaMode: 'blur' }, maxMae: 0.5 },
      { spec: { kind: 'flip', flipX: true, flipY: false }, maxMae: 0 },
      { spec: { kind: 'flip', flipX: false, flipY: true }, maxMae: 0 },
      { spec: { kind: 'flip', flipX: true, flipY: true }, maxMae: 0 },
    ];

    for (const { spec, maxMae } of specs) {
      const pGpu = new ProjectSession();
      const pCpu = new ProjectSession();
      pGpu.io.resetWithLayers([{ id: 'l1', name: 'Art', rgba: buf }], size);
      pCpu.io.resetWithLayers([{ id: 'l1', name: 'Art', rgba: buf }], size);

      const gpuPatch = applyEffectWebGL(gl, {
        layerId: 'l1',
        surface: pGpu.layers.get('l1')!.surface,
        canvasSize: size,
        tiles: pGpu.tiles,
        spec,
      });
      const cpuPatch = applyEffectCpu('l1', pCpu.layers.get('l1')!.surface, size, pCpu.tiles, spec);

      pGpu.layers.applyPatch(gpuPatch);
      pCpu.layers.applyPatch(cpuPatch);

      const mae = computeMae(pGpu.layers.readRgba('l1'), pCpu.layers.readRgba('l1'));
      expect(mae).toBeLessThanOrEqual(maxMae);
    }

    // Rotate90 CW and CCW on non-square 300x180 -> 180x300
    for (const direction of ['cw', 'ccw'] as const) {
      const pGpu = new ProjectSession();
      const pCpu = new ProjectSession();
      pGpu.io.resetWithLayers([{ id: 'l1', name: 'Art', rgba: buf }], size);
      pCpu.io.resetWithLayers([{ id: 'l1', name: 'Art', rgba: buf }], size);

      const gpuPatch = applyEffectWebGL(gl, {
        layerId: 'l1',
        surface: pGpu.layers.get('l1')!.surface,
        canvasSize: size,
        tiles: pGpu.tiles,
        spec: { kind: 'rotate90', direction },
      });
      pGpu.canvas.rotate90(direction, { layerPatches: [gpuPatch] });
      pCpu.canvas.rotate90(direction);

      expect(pGpu.canvas.size).toEqual({ width: 180, height: 300 });
      expect(computeMae(pGpu.layers.readRgba('l1'), pCpu.layers.readRgba('l1'))).toBe(0);
    }
  });

  it('keeps sparse 2048x2048 effects and transferImageWebGL strictly localized to touched tiles', () => {
    const size = { width: 2048, height: 2048 }; // 8x8 = 64 tiles total
    const project = new ProjectSession();
    project.io.initNew(size);
    const layerId = project.layers.activeId;

    // Paint a single tile at (3, 3) -> pixel (800, 800)
    const initial = new Uint8Array(size.width * size.height * 4);
    for (let y = 780; y < 860; y++) {
      for (let x = 780; x < 860; x++) {
        initial.set([120, 180, 240, 255], (y * size.width + x) * 4);
      }
    }
    project.layers.replaceRgba(layerId, initial, {
      dirtyRect: { x: 780, y: 780, width: 80, height: 80 },
    });
    expect(project.layers.get(layerId)!.surface.tiles.size).toBe(1);
    expect(project.layers.get(layerId)!.surface.tiles.has(makeTileKey(3, 3))).toBe(true);

    // Point effect touches ONLY that 1 populated tile out of 64!
    const invertPatch = applyEffectWebGL(gl, {
      layerId,
      surface: project.layers.get(layerId)!.surface,
      canvasSize: size,
      tiles: project.tiles,
      spec: { kind: 'invert' },
    });
    expect(invertPatch.tiles.size).toBe(1);

    // Rotated & scaled image transfer localized to ROI around (1000, 1000) touches <= 4 tiles out of 64!
    const patchW = 64;
    const patchH = 48;
    const patchPixels = new Uint8Array(patchW * patchH * 4);
    for (let y = 0; y < patchH; y++) {
      for (let x = 0; x < patchW; x++) {
        const o = (y * patchW + x) * 4;
        patchPixels[o] = (x * 4) & 255;
        patchPixels[o + 1] = (y * 5) & 255;
        patchPixels[o + 2] = 200;
        patchPixels[o + 3] = x > 4 && y > 4 ? 220 : 0;
      }
    }

    const transfer: ImageTransferParams = {
      patchPixels,
      patchSize: { width: patchW, height: patchH },
      offset: { x: 1010, y: 1020 },
      scale: { x: 1.5, y: 1.25 },
      rotationRadians: 0.35,
      flipX: true,
      flipY: false,
    };

    const gpuTx = transferImageWebGL(gl, {
      layerId,
      surface: project.layers.get(layerId)!.surface,
      canvasSize: size,
      tiles: project.tiles,
      transfer,
    });
    const cpuTx = transferImageCpu(layerId, project.layers.get(layerId)!.surface, size, project.tiles, transfer);

    expect(gpuTx.tiles.size).toBeGreaterThan(0);
    expect(gpuTx.tiles.size).toBeLessThanOrEqual(4);
    expect(Array.from(gpuTx.tiles.keys()).sort()).toEqual(Array.from(cpuTx.tiles.keys()).sort());

    const pGpu = new ProjectSession();
    const pCpu = new ProjectSession();
    pGpu.io.resetWithLayers([{ id: layerId, name: 'L', surface: project.layers.get(layerId)!.surface }], size);
    pCpu.io.resetWithLayers([{ id: layerId, name: 'L', surface: project.layers.get(layerId)!.surface }], size);
    pGpu.layers.applyPatch(gpuTx);
    pCpu.layers.applyPatch(cpuTx);

    expect(computeMae(pGpu.layers.readRgba(layerId), pCpu.layers.readRgba(layerId))).toBeLessThanOrEqual(0.05);
    expect(gl.getError()).toBe(0);
  });

  it('recreates cached WebGL2 effect resources cleanly after WEBGL_lose_context and restore', async () => {
    const size = { width: 128, height: 128 };
    const buf = new Uint8Array(size.width * size.height * 4);
    for (let y = 16; y < 80; y++) {
      for (let x = 16; x < 80; x++) {
        const o = (y * size.width + x) * 4;
        buf[o] = (x * 3) & 255;
        buf[o + 1] = (y * 4) & 255;
        buf[o + 2] = 180;
        buf[o + 3] = 255;
      }
    }

    const project = new ProjectSession();
    project.io.resetWithLayers([{ id: 'l1', name: 'Art', rgba: buf }], size);

    const localCanvas = document.createElement('canvas');
    let resolveRestored!: () => void;
    const restoredPromise = new Promise<void>((resolve) => {
      resolveRestored = resolve;
    });
    const localCompositor = new WebGLTileCompositor(localCanvas, project.tiles, {
      onContextRestored: () => resolveRestored(),
    });
    const localGl = localCompositor.getGL();

    try {
      // Populate cached FBO/VAO/programs/textures before context loss
      const beforePatch = applyEffectWebGL(localGl, {
        layerId: 'l1',
        surface: project.layers.get('l1')!.surface,
        canvasSize: size,
        tiles: project.tiles,
        spec: { kind: 'invert' },
      });
      expect(beforePatch.tiles.size).toBe(1);

      const loseExt = localGl.getExtension('WEBGL_lose_context');
      expect(loseExt).not.toBeNull();
      loseExt!.loseContext();
      await new Promise((r) => setTimeout(r, 30));
      loseExt!.restoreContext();
      await restoredPromise;

      // Both point effect and transferImageWebGL must recreate their GL resources and match CPU output
      const pGpu = new ProjectSession();
      const pCpu = new ProjectSession();
      pGpu.io.resetWithLayers([{ id: 'l1', name: 'Art', rgba: buf }], size);
      pCpu.io.resetWithLayers([{ id: 'l1', name: 'Art', rgba: buf }], size);

      const gpuInvert = applyEffectWebGL(localGl, {
        layerId: 'l1',
        surface: pGpu.layers.get('l1')!.surface,
        canvasSize: size,
        tiles: pGpu.tiles,
        spec: { kind: 'invert' },
      });
      const cpuInvert = applyEffectCpu('l1', pCpu.layers.get('l1')!.surface, size, pCpu.tiles, { kind: 'invert' });
      pGpu.layers.applyPatch(gpuInvert);
      pCpu.layers.applyPatch(cpuInvert);
      expect(computeMae(pGpu.layers.readRgba('l1'), pCpu.layers.readRgba('l1'))).toBeLessThanOrEqual(0.01);

      const patchPixels = new Uint8Array(16 * 16 * 4);
      for (let i = 0; i < 16 * 16; i++) {
        patchPixels[i * 4] = 40;
        patchPixels[i * 4 + 1] = 220;
        patchPixels[i * 4 + 2] = 90;
        patchPixels[i * 4 + 3] = 255;
      }
      const transfer: ImageTransferParams = {
        patchPixels,
        patchSize: { width: 16, height: 16 },
        offset: { x: 24, y: 24 },
        scale: { x: 1, y: 1 },
        rotationRadians: 0,
        flipX: false,
        flipY: false,
      };

      const gpuTx = transferImageWebGL(localGl, {
        layerId: 'l1',
        surface: pGpu.layers.get('l1')!.surface,
        canvasSize: size,
        tiles: pGpu.tiles,
        transfer,
      });
      const cpuTx = transferImageCpu('l1', pCpu.layers.get('l1')!.surface, size, pCpu.tiles, transfer);
      pGpu.layers.applyPatch(gpuTx);
      pCpu.layers.applyPatch(cpuTx);
      expect(computeMae(pGpu.layers.readRgba('l1'), pCpu.layers.readRgba('l1'))).toBeLessThanOrEqual(0.05);
      expect(localGl.getError()).toBe(0);
    } finally {
      localCompositor.dispose();
    }
  });
});

function computeMae(a: Uint8ClampedArray, b: Uint8ClampedArray): number {
  expect(a.length).toBe(b.length);
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += Math.abs(a[i] - b[i]);
  }
  return sum / a.length;
}
