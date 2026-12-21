import { Packr } from 'msgpackr';
import { readFile } from 'node:fs/promises';
import { describe, expect, it } from 'vitest';
import { BlendMode, decodeWebp, decodeWebpLosslessSync, ProjectSession } from '../../src';
import type { LegacyProjectV1 } from '../../src/core/io/legacy/types';

const packr = new Packr({ useRecords: true, mapsAsObjects: false, moreTypes: true });

describe('pure-TS lossless WebP (VP8L) decoder', () => {
  it('decodes test.webp in Node without DOM or WASM', async () => {
    const buf = new Uint8Array(await readFile(new URL('../fixtures/webp/test.webp', import.meta.url)));
    const decoded = decodeWebpLosslessSync(buf);
    expect(decoded.width).toBeGreaterThan(0);
    expect(decoded.height).toBeGreaterThan(0);
    expect(decoded.rgba).toBeInstanceOf(Uint8ClampedArray);
    expect(decoded.rgba.byteLength).toBe(decoded.width * decoded.height * 4);

    const viaAsync = await decodeWebp(buf, decoded.width, decoded.height);
    expect(viaAsync).toEqual(decoded.rgba);
  });

  it('decodes embedded imagePool WebP blobs from a V1 project', async () => {
    const webpBuf = new Uint8Array(await readFile(new URL('../fixtures/webp/test.webp', import.meta.url)));
    const expected = decodeWebpLosslessSync(webpBuf);
    const v1: LegacyProjectV1 = {
      projectVersion: 1,
      version: '0.1.5',
      canvas: { store: { canvas: { width: expected.width, height: expected.height } } },
      layers: {
        store: {
          layers: [{ id: 'l1', name: 'Layer 1', opacity: 1, mode: BlendMode.normal, enabled: true }],
          baseLayer: { colorMode: 'transparent' },
          activeLayerId: 'l1',
        },
        buffers: new Map(),
      },
      imagePool: {
        store: {
          entries: [
            {
              id: 'img-1',
              base: { width: expected.width, height: expected.height },
              transform: { x: 0, y: 0, scaleX: 1, scaleY: 1, rotation: 0, flipX: false, flipY: false },
              opacity: 1,
              visible: true,
              webpBuffer: webpBuf,
            },
          ],
        },
      },
    };

    const project = new ProjectSession();
    const loaded = await project.io.loadBytes(new Uint8Array(packr.pack(v1)));
    expect(loaded.sourceVersion).toBe(1);
    expect(project.images.items.length).toBe(1);

    const stored = project.images.getBytes('img-1');
    expect(stored).toBeDefined();
    expect(stored!.mimeType).toBe('image/webp');
    const img = decodeWebpLosslessSync(stored!.bytes);
    expect(img.width).toBe(expected.width);
    expect(img.height).toBe(expected.height);
    expect(img.rgba).toEqual(expected.rgba);
  });

  it('returns zeroed buffer for empty input in decodeWebp and rejects invalid headers in decodeWebpLosslessSync', async () => {
    const empty = await decodeWebp(new Uint8Array(0), 8, 8);
    expect(empty.byteLength).toBe(8 * 8 * 4);
    expect(empty.every((v) => v === 0)).toBe(true);

    expect(() => decodeWebpLosslessSync(new Uint8Array([1, 2, 3]))).toThrow(/buffer too short/);
    expect(() => decodeWebpLosslessSync(new Uint8Array(24))).toThrow(/missing RIFF\/WEBP header/);
  });
});
