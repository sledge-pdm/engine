import { Packr } from 'msgpackr';
import type { RGBA } from '../color';
import {
  BlendMode,
  TILE_SIZE,
  type HistoryActionKind,
  type HistoryRevision,
  type ImageItem,
  type Layer,
  type NamedSnapshot,
  type PaletteSnapshot,
  type Size2D,
  type SnapshotThumbnailRef,
  type SparseTileSurface,
  type TileFormat,
  type TileId,
  type TileKey,
  type V3ChunkCodec,
  type V3ChunkIndexEntry,
  type V3ChunkKind,
  type V3ChunkPayload,
} from '../types';

export const SLEDGE_V3_MAGIC = 'SLDG' as const;
export const SLEDGE_V3_FORMAT_VERSION = 3 as const;
export const SLEDGE_V3_HEADER_BYTES = 16 as const;

export interface V3FileMetadata {
  readonly sledgeVersion: string;
  readonly lastSavedAt?: number;
  readonly activeLayerId?: string;
  readonly selectedLayerIds?: readonly string[];
}

export interface V3ProjectState {
  readonly canvasSize: Size2D;
  readonly background: RGBA;
  readonly layers: readonly Layer[];
  readonly selection: SparseTileSurface | null;
  readonly images: readonly ImageItem[];
}

export interface V3HistoryRevision extends HistoryRevision {
  readonly state: V3ProjectState;
}

export interface V3ProjectDocument {
  readonly metadata: V3FileMetadata;
  readonly timeline: readonly V3HistoryRevision[];
  readonly cursor: number;
  readonly snapshots: readonly NamedSnapshot[];
}

export function isSledgeV3Bytes(bytes: Uint8Array): boolean {
  if (bytes.byteLength < SLEDGE_V3_HEADER_BYTES) return false;
  if (bytes[0] !== 0x53 || bytes[1] !== 0x4c || bytes[2] !== 0x44 || bytes[3] !== 0x47) return false;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return view.getUint32(4, true) === SLEDGE_V3_FORMAT_VERSION;
}

export function collectReachableChunkIdsFromState(state: V3ProjectState, out: Set<string>): void {
  for (const layer of state.layers) {
    for (const tid of layer.surface.tiles.values()) {
      out.add(tid);
    }
  }
  if (state.selection) {
    for (const tid of state.selection.tiles.values()) {
      out.add(tid);
    }
  }
  for (const item of state.images) {
    out.add(item.blobId);
  }
}

export function collectReachableChunkIdsFromSnapshot(snapshot: NamedSnapshot, out: Set<string>): void {
  for (const layer of snapshot.layers) {
    for (const tid of layer.surface.tiles.values()) {
      out.add(tid);
    }
  }
  if (snapshot.selection) {
    for (const tid of snapshot.selection.tiles.values()) {
      out.add(tid);
    }
  }
  for (const item of snapshot.images) {
    out.add(item.blobId);
  }
  if (snapshot.thumbnail) {
    out.add(snapshot.thumbnail.blobId);
  }
}

export function collectReachableChunkIds(doc: V3ProjectDocument): Set<string> {
  const ids = new Set<string>();
  for (const rev of doc.timeline) {
    collectReachableChunkIdsFromState(rev.state, ids);
  }
  for (const snap of doc.snapshots) {
    collectReachableChunkIdsFromSnapshot(snap, ids);
  }
  return ids;
}

export function packProjectV3(
  doc: V3ProjectDocument,
  chunks: ReadonlyMap<string, V3ChunkPayload>
): { bytes: Uint8Array; uniqueChunks: number; manifestBytes: number; payloadBytes: number } {
  if (doc.timeline.length === 0) {
    throw new Error('packProjectV3: timeline must contain at least one revision');
  }
  const cursor = Math.max(0, Math.min(doc.cursor, doc.timeline.length - 1));
  const reachable = collectReachableChunkIds(doc);

  const chunkIndex: SerializedChunkIndexTuple[] = [];
  const orderedPayloads: Uint8Array[] = [];
  let payloadOffset = 0;

  for (const id of reachable) {
    const chunk = chunks.get(id);
    if (!chunk) {
      throw new Error(`packProjectV3: missing reachable chunk "${id}"`);
    }
    chunkIndex.push([id, chunk.kind, chunk.codec, payloadOffset, chunk.bytes.byteLength, chunk.rawSize]);
    orderedPayloads.push(chunk.bytes);
    payloadOffset += chunk.bytes.byteLength;
  }

  const manifestObj: SerializedV3Manifest = {
    metadata: {
      sledgeVersion: doc.metadata.sledgeVersion,
      lastSavedAt: doc.metadata.lastSavedAt,
      activeLayerId: doc.metadata.activeLayerId,
      selectedLayerIds: doc.metadata.selectedLayerIds ? [...doc.metadata.selectedLayerIds] : undefined,
    },
    timeline: doc.timeline.map((rev) => ({
      id: rev.id,
      timestamp: rev.timestamp,
      label: rev.label,
      actionKind: rev.actionKind,
      state: serializeState(rev.state),
      paletteState: rev.paletteState ? clonePaletteSnapshot(rev.paletteState) : undefined,
    })),
    cursor,
    snapshots: doc.snapshots.map((snap) => ({
      id: snap.id,
      name: snap.name,
      description: snap.description,
      createdAt: snap.createdAt,
      state: serializeState({
        canvasSize: snap.canvasSize,
        background: snap.background,
        layers: snap.layers,
        selection: snap.selection,
        images: snap.images,
      }),
      thumbnail: snap.thumbnail ? { ...snap.thumbnail } : undefined,
    })),
    chunkIndex,
  };

  const manifestPacked = packr.pack(manifestObj);
  const manifestBytes = new Uint8Array(manifestPacked.buffer, manifestPacked.byteOffset, manifestPacked.byteLength);
  const totalBytes = SLEDGE_V3_HEADER_BYTES + manifestBytes.byteLength + payloadOffset;

  const out = new Uint8Array(totalBytes);
  out[0] = 0x53;
  out[1] = 0x4c;
  out[2] = 0x44;
  out[3] = 0x47;
  const view = new DataView(out.buffer);
  view.setUint32(4, SLEDGE_V3_FORMAT_VERSION, true);
  view.setUint32(8, 0, true);
  view.setUint32(12, manifestBytes.byteLength, true);

  out.set(manifestBytes, SLEDGE_V3_HEADER_BYTES);
  let writePos = SLEDGE_V3_HEADER_BYTES + manifestBytes.byteLength;
  for (const chunkBytes of orderedPayloads) {
    out.set(chunkBytes, writePos);
    writePos += chunkBytes.byteLength;
  }

  return {
    bytes: out,
    uniqueChunks: orderedPayloads.length,
    manifestBytes: manifestBytes.byteLength,
    payloadBytes: payloadOffset,
  };
}

export function readProjectV3Manifest(bytes: Uint8Array): {
  document: V3ProjectDocument;
  chunkIndex: Map<string, V3ChunkIndexEntry>;
  payloadBaseOffset: number;
} {
  if (!isSledgeV3Bytes(bytes)) {
    throw new Error('readProjectV3Manifest: invalid .sledge V3 header');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const manifestLen = view.getUint32(12, true);
  const payloadBaseOffset = SLEDGE_V3_HEADER_BYTES + manifestLen;
  if (payloadBaseOffset > bytes.byteLength) {
    throw new Error(`readProjectV3Manifest: truncated manifest (need ${payloadBaseOffset}, got ${bytes.byteLength})`);
  }

  const manifestSlice = bytes.subarray(SLEDGE_V3_HEADER_BYTES, payloadBaseOffset);
  const rawManifest = packr.unpack(manifestSlice) as RawV3Manifest;

  const timeline: V3HistoryRevision[] = (rawManifest.timeline ?? []).map((rev, idx) => normalizeRevision(rev, idx));
  const snapshots: NamedSnapshot[] = (rawManifest.snapshots ?? []).map((snap, idx) => normalizeSnapshot(snap, idx));

  const chunkIndex = new Map<string, V3ChunkIndexEntry>();
  for (const tuple of rawManifest.chunkIndex ?? []) {
    const [id, kind, codec, offset, byteLength, rawSize] = tuple;
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(byteLength) ||
      offset < 0 ||
      byteLength < 0 ||
      payloadBaseOffset + offset + byteLength > bytes.byteLength
    ) {
      throw new Error(`readProjectV3Manifest: chunk "${id}" out of bounds`);
    }
    chunkIndex.set(id, { id, kind, codec, offset, byteLength, rawSize });
  }

  return {
    document: {
      metadata: normalizeMetadata(rawManifest.metadata),
      timeline,
      cursor: Math.max(0, Math.min(rawManifest.cursor ?? 0, Math.max(0, timeline.length - 1))),
      snapshots,
    },
    chunkIndex,
    payloadBaseOffset,
  };
}

export function sliceV3Chunk(bytes: Uint8Array, payloadBaseOffset: number, entry: V3ChunkIndexEntry, copy = true): V3ChunkPayload {
  const start = payloadBaseOffset + entry.offset;
  const sub = bytes.subarray(start, start + entry.byteLength);
  return {
    kind: entry.kind,
    codec: entry.codec,
    rawSize: entry.rawSize,
    bytes: copy ? new Uint8Array(sub) : sub,
  };
}

export function unpackProjectV3(bytes: Uint8Array): { document: V3ProjectDocument; chunks: Map<string, V3ChunkPayload> } {
  const { document, chunkIndex, payloadBaseOffset } = readProjectV3Manifest(bytes);
  const chunks = new Map<string, V3ChunkPayload>();
  for (const [id, entry] of chunkIndex.entries()) {
    chunks.set(id, sliceV3Chunk(bytes, payloadBaseOffset, entry, true));
  }
  return { document, chunks };
}

const packr = new Packr({ useRecords: true, mapsAsObjects: false, moreTypes: true });

interface SerializedSurface {
  format: TileFormat;
  tiles: Array<[TileKey, TileId]>;
}

interface SerializedLayer {
  id: string;
  name: string;
  kind: 'raster';
  visible: boolean;
  opacity: number;
  blendMode: BlendMode;
  surface: SerializedSurface;
}

interface SerializedState {
  canvasSize: { width: number; height: number };
  background: RGBA;
  layers: SerializedLayer[];
  selection: SerializedSurface | null;
  images: ImageItem[];
}

interface SerializedRevision {
  id: string;
  timestamp: number;
  label: string;
  actionKind?: HistoryActionKind;
  state: SerializedState;
  paletteState?: PaletteSnapshot;
}

interface SerializedSnapshot {
  id: string;
  name: string;
  description?: string;
  createdAt: number;
  state: SerializedState;
  thumbnail?: SnapshotThumbnailRef;
}

type SerializedChunkIndexTuple = [id: string, kind: V3ChunkKind, codec: V3ChunkCodec, offset: number, byteLength: number, rawSize: number];

interface SerializedV3Manifest {
  metadata: V3FileMetadata;
  timeline: SerializedRevision[];
  cursor: number;
  snapshots: SerializedSnapshot[];
  chunkIndex: SerializedChunkIndexTuple[];
}

interface RawV3Layer {
  id?: string;
  name?: string;
  kind?: string;
  visible?: boolean;
  opacity?: number;
  blendMode?: BlendMode;
  surface?: SerializedSurface;
}

interface RawV3State {
  canvasSize?: { width?: number; height?: number };
  background?: readonly number[];
  layers?: RawV3Layer[];
  selection?: SerializedSurface | null;
  images?: ImageItem[];
}

interface RawV3Revision {
  id?: string;
  timestamp?: number;
  label?: string;
  actionKind?: HistoryActionKind;
  state?: RawV3State;
  paletteState?: PaletteSnapshot;
}

interface RawV3Snapshot {
  id?: string;
  name?: string;
  description?: string;
  createdAt?: number;
  state?: RawV3State;
  canvasSize?: { width?: number; height?: number };
  background?: readonly number[];
  layers?: RawV3Layer[];
  selection?: SerializedSurface | null;
  images?: ImageItem[];
  thumbnail?: SnapshotThumbnailRef;
}

interface RawV3Manifest {
  metadata?: Partial<V3FileMetadata>;
  timeline?: RawV3Revision[];
  cursor?: number;
  snapshots?: RawV3Snapshot[];
  chunkIndex?: SerializedChunkIndexTuple[];
}

function serializeSurface(s: SparseTileSurface): SerializedSurface {
  return {
    format: s.format,
    tiles: Array.from(s.tiles.entries()),
  };
}

function deserializeSurface(s: SerializedSurface | undefined, fallbackFormat: TileFormat): SparseTileSurface {
  return {
    tileSize: TILE_SIZE,
    format: s?.format === 'r8' ? 'r8' : s?.format === 'rgba8' ? 'rgba8' : fallbackFormat,
    tiles: new Map<TileKey, TileId>(s?.tiles ?? []),
  };
}

function serializeState(state: V3ProjectState): SerializedState {
  return {
    canvasSize: { width: state.canvasSize.width, height: state.canvasSize.height },
    background: [state.background[0], state.background[1], state.background[2], state.background[3]],
    layers: state.layers.map((l) => ({
      id: l.id,
      name: l.name,
      kind: 'raster',
      visible: l.visible,
      opacity: l.opacity,
      blendMode: l.blendMode,
      surface: serializeSurface(l.surface),
    })),
    selection: state.selection ? serializeSurface(state.selection) : null,
    images: state.images.map((item) => ({
      id: item.id,
      name: item.name,
      blobId: item.blobId,
      mimeType: item.mimeType,
      base: { width: item.base.width, height: item.base.height },
      transform: { ...item.transform },
      opacity: item.opacity,
      visible: item.visible,
    })),
  };
}

function normalizeMetadata(raw?: Partial<V3FileMetadata>): V3FileMetadata {
  return {
    sledgeVersion: typeof raw?.sledgeVersion === 'string' ? raw.sledgeVersion : '0.0.0',
    lastSavedAt: typeof raw?.lastSavedAt === 'number' ? raw.lastSavedAt : undefined,
    activeLayerId: typeof raw?.activeLayerId === 'string' ? raw.activeLayerId : undefined,
    selectedLayerIds: Array.isArray(raw?.selectedLayerIds) ? raw.selectedLayerIds.filter((id): id is string => typeof id === 'string') : undefined,
  };
}

function normalizeRgba(raw?: readonly number[]): RGBA | undefined {
  if (!Array.isArray(raw) || raw.length < 4) return undefined;
  return [clampByte(Number(raw[0]) || 0), clampByte(Number(raw[1]) || 0), clampByte(Number(raw[2]) || 0), clampByte(Number(raw[3]) || 0)];
}

function normalizeState(raw?: RawV3State): V3ProjectState {
  const width = Math.max(1, Math.floor(Number(raw?.canvasSize?.width) || 1));
  const height = Math.max(1, Math.floor(Number(raw?.canvasSize?.height) || 1));
  const background = normalizeRgba(raw?.background) ?? [0, 0, 0, 0];

  const layers: Layer[] = (raw?.layers ?? []).map((l, idx) => ({
    id: typeof l.id === 'string' && l.id.length > 0 ? l.id : `layer_${idx + 1}`,
    name: typeof l.name === 'string' ? l.name : `layer ${idx + 1}`,
    kind: 'raster',
    visible: typeof l.visible === 'boolean' ? l.visible : true,
    opacity: typeof l.opacity === 'number' ? Math.max(0, Math.min(1, l.opacity)) : 1,
    blendMode: l.blendMode ?? BlendMode.normal,
    surface: deserializeSurface(l.surface, 'rgba8'),
  }));

  const rawImages = raw?.images ?? [];
  const images: ImageItem[] = rawImages.map((item, idx) => ({
    id: item.id || `img_${idx + 1}`,
    name: item.name,
    blobId: item.blobId,
    mimeType: item.mimeType ?? 'image/webp',
    base: {
      width: Math.max(0, Math.floor(Number(item.base?.width) || 0)),
      height: Math.max(0, Math.floor(Number(item.base?.height) || 0)),
    },
    transform: {
      x: Number(item.transform?.x) || 0,
      y: Number(item.transform?.y) || 0,
      scaleX: typeof item.transform?.scaleX === 'number' ? item.transform.scaleX : 1,
      scaleY: typeof item.transform?.scaleY === 'number' ? item.transform.scaleY : 1,
      rotation: Number(item.transform?.rotation) || 0,
      flipX: Boolean(item.transform?.flipX),
      flipY: Boolean(item.transform?.flipY),
    },
    opacity: typeof item.opacity === 'number' ? Math.max(0, Math.min(1, item.opacity)) : 1,
    visible: typeof item.visible === 'boolean' ? item.visible : true,
  }));

  const selection = raw?.selection ? deserializeSurface(raw.selection, 'r8') : null;

  return {
    canvasSize: { width, height },
    background,
    layers,
    selection: selection && selection.tiles.size > 0 ? selection : null,
    images,
  };
}

function normalizeRevision(raw: RawV3Revision, idx: number): V3HistoryRevision {
  return {
    id: typeof raw.id === 'string' && raw.id.length > 0 ? raw.id : `rev_${idx}`,
    timestamp: typeof raw.timestamp === 'number' ? raw.timestamp : 0,
    label: typeof raw.label === 'string' ? raw.label : 'Revision',
    actionKind: raw.actionKind,
    state: normalizeState(raw.state),
    paletteState: raw.paletteState ? clonePaletteSnapshot(raw.paletteState) : undefined,
  };
}

function normalizeSnapshot(raw: RawV3Snapshot, idx: number): NamedSnapshot {
  const state = normalizeState(
    raw.state ?? {
      canvasSize: raw.canvasSize,
      background: raw.background,
      layers: raw.layers,
      selection: raw.selection,
      images: raw.images,
    }
  );
  return {
    id: typeof raw.id === 'string' && raw.id.length > 0 ? raw.id : `snap_${idx}`,
    name: typeof raw.name === 'string' ? raw.name : `Snapshot ${idx + 1}`,
    description: typeof raw.description === 'string' ? raw.description : undefined,
    createdAt: typeof raw.createdAt === 'number' ? raw.createdAt : 0,
    canvasSize: state.canvasSize,
    background: state.background,
    layers: state.layers,
    selection: state.selection,
    images: state.images,
    thumbnail: raw.thumbnail
      ? {
          blobId: raw.thumbnail.blobId,
          width: raw.thumbnail.width,
          height: raw.thumbnail.height,
        }
      : undefined,
  };
}

function clonePaletteSnapshot(p: PaletteSnapshot): PaletteSnapshot {
  const palettes: Record<string, RGBA> = {};
  for (const [k, v] of Object.entries(p.palettes)) {
    palettes[k] = [v[0], v[1], v[2], v[3]];
  }
  return {
    currentPalette: p.currentPalette,
    palettes,
  };
}

function clampByte(v: number): number {
  const n = Math.round(v);
  return n < 0 ? 0 : n > 255 ? 255 : n;
}
