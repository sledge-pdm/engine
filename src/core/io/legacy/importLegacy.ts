import { Packr } from 'msgpackr';
import { hexWithSharpToRGBA, type RGBA } from '../../color';
import { gzipDeflate } from '../../gzip';
import { computeFastChunkIdSync, generateUuid } from '../../hash';
import { createEmptySurface, sliceR8ToTiles, sliceRgbaToTiles } from '../../tiles';
import {
  TILE_R8_BYTES,
  TILE_RGBA_BYTES,
  type ImageItem,
  type Layer,
  type NamedSnapshot,
  type SparseTileSurface,
  type V3ChunkPayload,
} from '../../types';
import type { V3FileMetadata, V3ProjectDocument, V3ProjectState } from '../v3Container';
import { createLegacyReader } from './adapters';
import type { LegacyBaseLayer, LegacyImagePoolState, LegacyLayerListState, LegacyProjectBase, LegacyProjectInfo } from './types';

export interface LegacyImportHints {
  readonly selectionEnabled?: boolean;
  readonly selectedImageId?: string;
  readonly preserveAspectRatio?: boolean;
}

export interface ImportedLegacyProject {
  readonly sourceVersion: 0 | 1 | 2;
  readonly document: V3ProjectDocument;
  readonly chunks: Map<string, V3ChunkPayload>;
  readonly legacyHints: LegacyImportHints;
}

export async function importLegacyProject(source: Uint8Array | LegacyProjectBase): Promise<ImportedLegacyProject> {
  const project = source instanceof Uint8Array ? (legacyPackr.unpack(source) as LegacyProjectBase) : source;
  const chunks = new Map<string, V3ChunkPayload>();
  const converted = await convertLegacyProjectToState(project, chunks, true);

  const lastSavedAtMs = parseTimestampMs(converted.projectInfo.lastSavedAt);
  const metadata: V3FileMetadata = {
    sledgeVersion: converted.sledgeVersion,
    lastSavedAt: lastSavedAtMs,
    activeLayerId: converted.layerListState.activeLayerId || undefined,
    selectedLayerIds: Array.from(converted.layerListState.selected ?? []),
  };

  const document: V3ProjectDocument = {
    metadata,
    timeline: [
      {
        id: `rev_${generateUuid()}`,
        timestamp: Date.now(),
        label: `Import V${converted.sourceVersion}`,
        actionKind: 'init',
        state: converted.state,
      },
    ],
    cursor: 0,
    snapshots: converted.snapshots,
  };

  return {
    sourceVersion: converted.sourceVersion,
    document,
    chunks,
    legacyHints: {
      selectionEnabled: converted.layerListState.selectionEnabled,
      selectedImageId: converted.imagePoolState.selectedEntryId,
      preserveAspectRatio: converted.imagePoolState.preserveAspectRatio,
    },
  };
}

const legacyPackr = new Packr({ useRecords: true, mapsAsObjects: false, moreTypes: true });

function registerTileChunk(chunks: Map<string, V3ChunkPayload>, format: 'rgba8' | 'r8', rawTile: Uint8Array): string {
  const id = computeFastChunkIdSync(format, rawTile);
  if (!chunks.has(id)) {
    chunks.set(id, {
      kind: format === 'rgba8' ? 'tile-rgba8' : 'tile-r8',
      codec: 'deflate',
      rawSize: format === 'rgba8' ? TILE_RGBA_BYTES : TILE_R8_BYTES,
      bytes: gzipDeflate(rawTile),
    });
  }
  return id;
}

function registerBlobChunk(chunks: Map<string, V3ChunkPayload>, rawBlob: Uint8Array, codec: 'deflate' | 'raw' = 'raw'): string {
  const id = computeFastChunkIdSync('blob', rawBlob);
  if (!chunks.has(id)) {
    chunks.set(id, {
      kind: 'blob',
      codec,
      rawSize: rawBlob.byteLength,
      bytes: codec === 'deflate' ? gzipDeflate(rawBlob) : new Uint8Array(rawBlob),
    });
  }
  return id;
}

async function convertLegacyProjectToState(
  project: LegacyProjectBase,
  chunks: Map<string, V3ChunkPayload>,
  includeSnapshots: boolean
): Promise<{
  sourceVersion: 0 | 1 | 2;
  sledgeVersion: string;
  state: V3ProjectState;
  projectInfo: LegacyProjectInfo;
  layerListState: LegacyLayerListState;
  imagePoolState: LegacyImagePoolState;
  snapshots: NamedSnapshot[];
}> {
  const reader = createLegacyReader(project);
  const canvasSize = reader.getCanvasSize();
  const layerListState = reader.getLayerListState();
  const projectInfo = reader.getProjectInfo();
  const imagePoolState = reader.getImagePoolState();

  const layers: Layer[] = [];
  for (const legacyLayer of reader.getLayers()) {
    const rawBuf = await reader.getRawBufferOf(legacyLayer.id);
    let surface: SparseTileSurface;
    const expectedLen = canvasSize.width * canvasSize.height * 4;
    if (rawBuf && rawBuf.byteLength >= expectedLen) {
      const u8 = new Uint8Array(rawBuf.buffer, rawBuf.byteOffset, expectedLen);
      surface = sliceRgbaToTiles(u8, canvasSize, (tileRgba) => registerTileChunk(chunks, 'rgba8', tileRgba));
    } else {
      surface = createEmptySurface('rgba8');
    }

    layers.push({
      id: legacyLayer.id,
      name: legacyLayer.name,
      kind: 'raster',
      visible: legacyLayer.enabled,
      opacity: legacyLayer.opacity,
      blendMode: legacyLayer.mode,
      surface,
    });
  }

  let selection: SparseTileSurface | null = null;
  const legacyMask = reader.getSelectionMask();
  if (legacyMask && legacyMask.byteLength >= canvasSize.width * canvasSize.height) {
    const sliced = sliceR8ToTiles(legacyMask, canvasSize, (tileR8) => registerTileChunk(chunks, 'r8', tileR8), {
      normalizeTo255: true,
    });
    if (sliced.tiles.size > 0) {
      selection = sliced;
    }
  }

  const images: ImageItem[] = [];
  for (const entry of reader.getImageEntries()) {
    const blob = reader.getImageBlobOf(entry.id);
    if (!blob) continue;
    const blobId = registerBlobChunk(chunks, blob.rawBytes, 'raw');
    images.push({
      id: entry.id,
      name: entry.descriptionName,
      blobId,
      mimeType: blob.mimeType,
      base: { width: entry.base.width, height: entry.base.height },
      transform: { ...entry.transform },
      opacity: entry.opacity,
      visible: entry.visible,
    });
  }

  const snapshots: NamedSnapshot[] = [];
  if (includeSnapshots) {
    const legacySnaps = await reader.getSnapshots();
    for (const snap of legacySnaps) {
      if (!snap.project) continue;
      try {
        const convertedSnap = await convertLegacyProjectToState(snap.project, chunks, false);
        let thumbnail: NamedSnapshot['thumbnail'];
        if (snap.thumbnail) {
          const thumbBlobId = registerBlobChunk(chunks, snap.thumbnail.rawRgba, 'deflate');
          thumbnail = {
            blobId: thumbBlobId,
            width: snap.thumbnail.width,
            height: snap.thumbnail.height,
          };
        }
        snapshots.push({
          id: snap.id,
          name: snap.name,
          description: snap.description,
          createdAt: snap.createdAt,
          canvasSize: convertedSnap.state.canvasSize,
          background: convertedSnap.state.background,
          layers: convertedSnap.state.layers,
          selection: convertedSnap.state.selection,
          images: convertedSnap.state.images,
          thumbnail,
        });
      } catch {
        // Ignore corrupt legacy nested snapshots so main project data still loads.
      }
    }
  }

  const state: V3ProjectState = {
    canvasSize,
    background: legacyBaseLayerToRgba(layerListState.baseLayer),
    layers,
    selection,
    images,
  };

  return {
    sourceVersion: reader.version,
    sledgeVersion: reader.getSledgeVersion(),
    state,
    projectInfo,
    layerListState,
    imagePoolState,
    snapshots,
  };
}

function parseTimestampMs(value?: Date | string | number): number | undefined {
  if (value === undefined || value === null) return undefined;
  const ms = value instanceof Date ? value.getTime() : typeof value === 'number' ? value : new Date(value).getTime();
  return Number.isFinite(ms) ? ms : undefined;
}

function legacyBaseLayerToRgba(baseLayer?: LegacyBaseLayer): RGBA {
  if (!baseLayer) return [0, 0, 0, 0];
  switch (baseLayer.colorMode) {
    case 'white':
      return [255, 255, 255, 255];
    case 'black':
      return [0, 0, 0, 255];
    case 'custom':
      return baseLayer.customColor ? hexWithSharpToRGBA(baseLayer.customColor) : [0, 0, 0, 0];
    case 'transparent':
    default:
      return [0, 0, 0, 0];
  }
}
