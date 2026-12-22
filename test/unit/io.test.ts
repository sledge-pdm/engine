import { Packr } from 'msgpackr';
import { readFile } from 'node:fs/promises';
import { describe, expect, it } from 'vitest';
import {
  BlendMode,
  blendModeToIndex,
  computeChunkIdAsync,
  computeChunkIdSync,
  computeFastChunkIdSync,
  decodeProjectBytes,
  decodeWebpLosslessSync,
  fastHash128HexSync,
  gzipDeflate,
  gzipInflate,
  hexToRGBA,
  hexWithSharpToRGBA,
  indexToBlendMode,
  isLoadedSledgeProject,
  isSledgeV3Bytes,
  ProjectSession,
  reassembleR8FromTiles,
  reassembleRgbaFromTiles,
  RGBAToHex,
  sha256BytesSync,
  sliceR8ToTiles,
  sliceRgbaToTiles,
  TILE_R8_BYTES,
  TILE_RGBA_BYTES,
  TileStore,
  type V3ChunkPayload,
} from '../../src';
import type { LegacyProjectV0, LegacyProjectV1, LegacyProjectV2 } from '../../src/core/io/legacy/types';
import { getLoadedProjectPayload } from '../../src/core/io/loader';
import { packProjectV3, readProjectV3Manifest, sliceV3Chunk, unpackProjectV3, type V3ProjectDocument } from '../../src/core/io/v3Container';

const packr = new Packr({ useRecords: true, mapsAsObjects: false, moreTypes: true });

describe('Core primitives: SHA-256, RGBA, BlendMode, and sparse 256px tiles', () => {
  it('computes standard SHA-256 sync and matches async chunk IDs', async () => {
    const emptyHex = Array.from(sha256BytesSync(new Uint8Array(0)))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
    expect(emptyHex).toBe('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');

    const abcHex = Array.from(sha256BytesSync(new TextEncoder().encode('abc')))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
    expect(abcHex).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');

    const tile = new Uint8Array(TILE_RGBA_BYTES);
    for (let i = 0; i < tile.length; i++) tile[i] = (i * 31 + 17) & 255;
    const syncId = computeChunkIdSync('rgba8', tile);
    const asyncId = await computeChunkIdAsync('rgba8', tile);
    expect(asyncId).toBe(syncId);
    expect(syncId.startsWith('rgba8:')).toBe(true);
  });

  it('computes consistent fast 128-bit hashes across aligned and unaligned views and deduplicates tiles in TileStore', () => {
    const raw = new Uint8Array(TILE_RGBA_BYTES);
    for (let i = 0; i < raw.length; i++) raw[i] = (i * 131 + 7) & 255;

    const padded = new Uint8Array(raw.length + 3);
    padded.set(raw, 1);
    const unaligned = padded.subarray(1, 1 + raw.length);

    expect(fastHash128HexSync(unaligned)).toBe(fastHash128HexSync(raw));
    expect(computeFastChunkIdSync('rgba8', raw).startsWith('rgba8:')).toBe(true);

    const mutated = new Uint8Array(raw);
    mutated[12345] ^= 1;
    expect(fastHash128HexSync(mutated)).not.toBe(fastHash128HexSync(raw));

    const store = new TileStore();
    const id1 = store.registerTile(raw, 'rgba8');
    const id2 = store.registerTile(new Uint8Array(raw), 'rgba8');
    const id3 = store.registerTile(mutated, 'rgba8');
    expect(id2).toBe(id1);
    expect(id3).not.toBe(id1);
    expect(store.getStats().tileCount).toBe(2);
  });

  it('preserves zero alpha in hexToRGBA / hexWithSharpToRGBA and roundtrips RGBAToHex', () => {
    expect(hexToRGBA('11223300')).toEqual([0x11, 0x22, 0x33, 0]);
    expect(hexToRGBA('112233')).toEqual([0x11, 0x22, 0x33, 255]);
    expect(hexWithSharpToRGBA('#11223300')).toEqual([0x11, 0x22, 0x33, 0]);
    expect(hexWithSharpToRGBA('#112233')).toEqual([0x11, 0x22, 0x33, 255]);
    expect(RGBAToHex([0x11, 0x22, 0x33, 0], { excludeAlpha: false, withSharp: true })).toBe('#11223300');
  });

  it('maps all 8 BlendMode values bidirectionally', () => {
    const modes = Object.values(BlendMode);
    expect(modes.length).toBe(8);
    for (const mode of modes) {
      expect(indexToBlendMode(blendModeToIndex(mode))).toBe(mode);
    }
  });

  it('slices and reassembles RGBA8 and R8 across non-256 sizes while omitting empty tiles', () => {
    const size = { width: 513, height: 385 };
    const rgba = new Uint8Array(size.width * size.height * 4);
    rgba.set([255, 80, 40, 255], 0);
    rgba.set([10, 200, 250, 180], (384 * size.width + 512) * 4);

    const store = new Map<string, Uint8Array>();
    const surface = sliceRgbaToTiles(rgba, size, (tile) => {
      const id = computeChunkIdSync('rgba8', tile);
      store.set(id, tile);
      return id;
    });
    expect(surface.tiles.size).toBe(2);
    expect(surface.tiles.has('0,0')).toBe(true);
    expect(surface.tiles.has('2,1')).toBe(true);

    const restored = reassembleRgbaFromTiles(surface, size, (id) => store.get(id)!);
    expectBytesEqual(restored, rgba);

    const mask = new Uint8Array(size.width * size.height);
    mask[0] = 1;
    mask[384 * size.width + 512] = 1;
    const r8Store = new Map<string, Uint8Array>();
    const maskSurface = sliceR8ToTiles(
      mask,
      size,
      (tile) => {
        const id = computeChunkIdSync('r8', tile);
        r8Store.set(id, tile);
        return id;
      },
      { normalizeTo255: true }
    );
    expect(maskSurface.tiles.size).toBe(2);
    const restoredMask = reassembleR8FromTiles(maskSurface, size, (id) => r8Store.get(id)!, { binarizeToOne: true });
    expectBytesEqual(restoredMask, mask);
  });
});

describe('V3 binary container and V0-V2 legacy project import', () => {
  it('packs, prunes unreachable chunks, preserves actionKind & paletteState, and lazily slices chunks', () => {
    const size = { width: 512, height: 256 };
    const rgba = new Uint8Array(size.width * size.height * 4);
    for (let i = 0; i < 1000; i++) {
      rgba[i * 4] = 200;
      rgba[i * 4 + 1] = 100;
      rgba[i * 4 + 2] = 50;
      rgba[i * 4 + 3] = 255;
    }

    const chunks = new Map<string, V3ChunkPayload>();
    const surface = sliceRgbaToTiles(rgba, size, (tile) => {
      const id = computeChunkIdSync('rgba8', tile);
      chunks.set(id, { kind: 'tile-rgba8', codec: 'deflate', rawSize: TILE_RGBA_BYTES, bytes: gzipDeflate(tile) });
      return id;
    });
    chunks.set('rgba8:orphan', {
      kind: 'tile-rgba8',
      codec: 'deflate',
      rawSize: TILE_RGBA_BYTES,
      bytes: new Uint8Array([1, 2, 3]),
    });

    const state = {
      canvasSize: size,
      background: [12, 34, 56, 255] as [number, number, number, number],
      layers: [
        {
          id: 'layer-1',
          name: 'Main',
          kind: 'raster' as const,
          visible: true,
          opacity: 0.8,
          blendMode: BlendMode.multiply,
          surface,
        },
      ],
      selection: null,
      images: [],
    };

    const doc: V3ProjectDocument = {
      metadata: { sledgeVersion: '1.0.0', activeLayerId: 'layer-1', selectedLayerIds: ['layer-1'] },
      timeline: [
        {
          id: 'rev-1',
          timestamp: 1000,
          label: 'init',
          actionKind: 'init',
          state,
          paletteState: { currentPalette: 'primary', palettes: { primary: [0, 0, 0, 255] } },
        },
        {
          id: 'rev-2',
          timestamp: 2000,
          label: 'color change',
          actionKind: 'color',
          state,
          paletteState: { currentPalette: 'primary', palettes: { primary: [255, 0, 128, 255] } },
        },
      ],
      cursor: 1,
      snapshots: [
        {
          id: 'snap-1',
          name: 'tag-1',
          createdAt: 1500,
          ...state,
        },
      ],
    };

    const packed = packProjectV3(doc, chunks);
    expect(isSledgeV3Bytes(packed.bytes)).toBe(true);
    expect(packed.uniqueChunks).toBe(2);

    const manifest = readProjectV3Manifest(packed.bytes);
    expect(manifest.document.cursor).toBe(1);
    expect(manifest.document.timeline[1].actionKind).toBe('color');
    expect(manifest.document.timeline[1].paletteState?.palettes.primary).toEqual([255, 0, 128, 255]);
    expect(manifest.document.timeline[1].state.background).toEqual([12, 34, 56, 255]);
    expect(manifest.chunkIndex.size).toBe(2);

    const entry = Array.from(manifest.chunkIndex.values())[0];
    const sliced = sliceV3Chunk(packed.bytes, manifest.payloadBaseOffset, entry);
    expect(gzipInflate(sliced.bytes).byteLength).toBe(TILE_RGBA_BYTES);

    const unpacked = unpackProjectV3(packed.bytes);
    const restored = reassembleRgbaFromTiles(unpacked.document.timeline[1].state.layers[0].surface, size, (id) =>
      gzipInflate(unpacked.chunks.get(id)!.bytes)
    );
    expectBytesEqual(restored, rgba);
  });

  it('imports a V0 project and roundtrips through V3 bit-for-bit', async () => {
    const size = { width: 300, height: 270 };
    const layer1Buf = new Uint8Array(size.width * size.height * 4);
    layer1Buf.set([255, 40, 20, 255], (10 * size.width + 12) * 4);
    layer1Buf.set([20, 180, 240, 200], (260 * size.width + 290) * 4);
    const layer2Buf = new Uint8Array(size.width * size.height * 4);
    layer2Buf.set([80, 255, 120, 255], (120 * size.width + 150) * 4);

    const v0: LegacyProjectV0 = {
      canvasStore: { canvas: size },
      projectStore: { lastSavedAt: new Date(1690000000000) },
      layerListStore: {
        layers: [
          { id: 'v0-top', name: 'Top', opacity: 0.75, mode: BlendMode.screen, enabled: true },
          { id: 'v0-mid', name: 'Mid', opacity: 1, mode: BlendMode.normal, enabled: false },
          { id: 'v0-empty', name: 'Empty', opacity: 0.5, mode: BlendMode.multiply, enabled: true },
        ],
        baseLayer: { colorMode: 'custom', customColor: '#123456' },
        activeLayerId: 'v0-mid',
      },
      imagePoolStore: { preserveAspectRatio: false },
      layerBuffers: new Map<string, Uint8Array>([
        ['v0-top', layer1Buf],
        ['v0-mid', layer2Buf],
      ]),
    };

    const rawBytes = new Uint8Array(packr.pack(v0));
    expect(isSledgeV3Bytes(rawBytes)).toBe(false);

    const loaded = await decodeProjectBytes(rawBytes);
    expect(isLoadedSledgeProject(loaded)).toBe(true);
    expect(loaded.sourceVersion).toBe(0);
    expect(loaded.sledgeVersion).toBe('0.0.12');
    expect(loaded.legacyHints?.preserveAspectRatio).toBe(false);
    expect('document' in loaded).toBe(false);
    expect('chunks' in loaded).toBe(false);

    const session = new ProjectSession();
    session.io.load(loaded);
    expect(session.canvas.size).toEqual(size);
    expect(session.canvas.background).toEqual([0x12, 0x34, 0x56, 255]);
    expect(session.layers.list.length).toBe(3);
    expect(session.layers.activeId).toBe('v0-mid');
    expect(session.layers.list.every((l) => l.kind === 'raster')).toBe(true);

    const v3Bytes = session.io.exportV3BytesSync({ sledgeVersion: loaded.sledgeVersion });
    const reloaded = new ProjectSession();
    const reloadedHandle = await reloaded.io.loadBytes(v3Bytes);
    expect(reloadedHandle.sourceVersion).toBe(3);

    expectBytesEqual(new Uint8Array(reloaded.layers.readRgba('v0-top')), layer1Buf);
    expectBytesEqual(new Uint8Array(reloaded.layers.readRgba('v0-mid')), layer2Buf);
    expect(reloaded.layers.get('v0-empty')!.surface.tiles.size).toBe(0);
  });

  it('imports V1 projects (synthetic WebP layer/imagePool and real v1_sledgechan.sledge) in pure Node', async () => {
    const webpBuf = new Uint8Array(await readFile(new URL('../fixtures/webp/test.webp', import.meta.url)));
    const decodedWebp = decodeWebpLosslessSync(webpBuf);
    const v1Size = { width: decodedWebp.width, height: decodedWebp.height };

    const syntheticV1: LegacyProjectV1 = {
      projectVersion: 1,
      version: '0.1.5',
      canvas: { store: { canvas: v1Size } },
      layers: {
        store: {
          layers: [{ id: 'l-webp', name: 'WebP Layer', opacity: 1, mode: BlendMode.normal, enabled: true }],
          baseLayer: { colorMode: 'transparent' },
          activeLayerId: 'l-webp',
          selectionEnabled: false,
          selected: new Set(),
        },
        buffers: new Map([['l-webp', { webpBuffer: webpBuf }]]),
      },
      imagePool: {
        store: {
          entries: [
            {
              id: 'img-webp',
              base: v1Size,
              transform: { x: 4, y: 8, scaleX: 1, scaleY: 1, rotation: 0, flipX: false, flipY: false },
              opacity: 0.9,
              visible: true,
              descriptionName: 'ref-webp',
              webpBuffer: webpBuf,
            },
          ],
          selectedEntryId: 'img-webp',
          preserveAspectRatio: true,
        },
      },
    };

    const syntheticBytes = new Uint8Array(packr.pack(syntheticV1));
    const syntheticSession = new ProjectSession();
    const syntheticLoaded = await syntheticSession.io.loadBytes(syntheticBytes);
    expect(syntheticLoaded.sourceVersion).toBe(1);
    expect(syntheticLoaded.sledgeVersion).toBe('0.1.5');
    expect(syntheticSession.canvas.size).toEqual(v1Size);
    expectBytesEqual(new Uint8Array(syntheticSession.layers.readRgba('l-webp')), new Uint8Array(decodedWebp.rgba));
    expect(syntheticSession.images.items.length).toBe(1);
    expect(syntheticSession.images.selectedId).toBe('img-webp');
    expectBytesEqual(syntheticSession.images.getBytes('img-webp')!.bytes, webpBuf);

    const chanBytes = new Uint8Array(await readFile(new URL('../fixtures/project/v1_sledgechan.sledge', import.meta.url)));
    const chan = await decodeProjectBytes(chanBytes);
    expect(chan.sourceVersion).toBe(1);
    const chanPayload = getLoadedProjectPayload(chan);
    expect(chanPayload.document.timeline[0].state.canvasSize).toEqual({ width: 767, height: 995 });
    expect(chanPayload.document.timeline[0].state.layers.length).toBe(10);
    expect(chanPayload.document.snapshots.length).toBe(2);
    expect(chanPayload.document.snapshots[0].name).toBe('2025/10/21 18:01:40');
    expect(chanPayload.document.snapshots[0].canvasSize).toEqual({ width: 704, height: 1197 });

    const packed = packProjectV3(chanPayload.document, chanPayload.chunks);
    const reloaded = await decodeProjectBytes(packed.bytes);
    expect(reloaded.sourceVersion).toBe(3);
    const reloadedPayload = getLoadedProjectPayload(reloaded);
    expect(reloadedPayload.document.snapshots.length).toBe(2);
    expect(reloadedPayload.document.snapshots[0].canvasSize).toEqual({ width: 704, height: 1197 });
  });

  it('imports V2 project with selection mask, white baseLayer -> RGBA background, images, and snapshots', async () => {
    const size = { width: 300, height: 200 };
    const layerBuf = new Uint8Array(size.width * size.height * 4);
    layerBuf.set([255, 0, 128, 255], 40);
    const selMask = new Uint8Array(size.width * size.height);
    selMask[10] = 1;
    selMask[size.width * 199 + 299] = 1;
    const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3, 4]);
    const thumbRgba = new Uint8Array(16 * 16 * 4).fill(180);

    const v2: LegacyProjectV2 = {
      projectVersion: 2,
      version: '0.9.9',
      canvas: { size },
      layers: {
        layers: [
          {
            id: 'l-main',
            name: 'Main',
            opacity: 0.75,
            mode: BlendMode.overlay,
            enabled: true,
          },
        ],
        buffers: new Map([['l-main', { deflatedBuffer: gzipDeflate(layerBuf) }]]),
        state: {
          baseLayer: { colorMode: 'white' },
          activeLayerId: 'l-main',
          selectionEnabled: true,
          selected: new Set(['l-main']),
        },
      },
      selection: { mask: selMask },
      project: { lastSavedAt: new Date(1700000000000) },
      imagePool: {
        entries: [
          {
            id: 'img-1',
            base: { width: 10, height: 10 },
            transform: { x: 5, y: 6, scaleX: 1, scaleY: 1, rotation: 0, flipX: false, flipY: false },
            opacity: 1,
            visible: true,
            descriptionName: 'ref',
          },
        ],
        images: new Map([['img-1', { mimeType: 'image/png', deflatedBuffer: gzipDeflate(fakePng) }]]),
        state: { selectedEntryId: 'img-1', preserveAspectRatio: false },
      },
      snapshots: [],
    };
    const v2Nested: LegacyProjectV2 = { ...v2, snapshots: [] };
    v2.snapshots = [
      {
        id: 'snap-v2',
        name: 'v2-snap',
        createdAt: 1700000001000,
        project: v2Nested,
        thumbnail: { packedBuffer: gzipDeflate(thumbRgba), width: 16, height: 16 },
      },
    ];

    const v2Bytes = new Uint8Array(packr.pack(v2));
    const loaded = await decodeProjectBytes(v2Bytes);
    expect(loaded.sourceVersion).toBe(2);
    expect(loaded.sledgeVersion).toBe('0.9.9');
    expect(loaded.legacyHints?.preserveAspectRatio).toBe(false);
    expect(loaded.legacyHints?.selectedImageId).toBe('img-1');
    expect('lastSavedPath' in (loaded.legacyHints ?? {})).toBe(false);
    expect('thumbnailPath' in (loaded.legacyHints ?? {})).toBe(false);

    const payload = getLoadedProjectPayload(loaded);
    const st = payload.document.timeline[0].state;
    expect(st.background).toEqual([255, 255, 255, 255]);
    expect(st.layers[0].blendMode).toBe(BlendMode.overlay);
    expect(st.layers[0].kind).toBe('raster');
    expect(st.images.length).toBe(1);
    expect(payload.document.snapshots.length).toBe(1);
    expect(st.layers[0].surface.tiles.get('0,0')).toBe(payload.document.snapshots[0].layers[0].surface.tiles.get('0,0'));

    const restoredSel = reassembleR8FromTiles(st.selection!, size, (id) => gzipInflate(payload.chunks.get(id)!.bytes), {
      binarizeToOne: true,
    });
    expectBytesEqual(restoredSel, selMask);
    expectBytesEqual(payload.chunks.get(st.images[0].blobId)!.bytes, fakePng);
    expect(TILE_R8_BYTES).toBe(65536);
  });
});

function expectBytesEqual(actual: Uint8Array, expected: Uint8Array): void {
  expect(actual.byteLength).toBe(expected.byteLength);
  for (let i = 0; i < actual.byteLength; i++) {
    if (actual[i] !== expected[i]) {
      throw new Error(`Byte mismatch at index ${i}: actual=${actual[i]}, expected=${expected[i]}`);
    }
  }
}
