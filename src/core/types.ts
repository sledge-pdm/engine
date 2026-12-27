import type { RGBA } from './color';

export interface Vec2 {
  x: number;
  y: number;
}

export interface Point {
  x: number;
  y: number;
}

export interface Size2D {
  width: number;
  height: number;
}

export interface Rect2D {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export type RawPixelData = Uint8Array | Uint8ClampedArray;

export function toUint8Array(buffer: RawPixelData): Uint8Array {
  if (buffer instanceof Uint8Array) {
    return buffer;
  }
  return new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
}

export function toUint8ClampedArray(buffer: RawPixelData): Uint8ClampedArray {
  if (buffer instanceof Uint8ClampedArray) {
    if (buffer.byteOffset === 0 && buffer.byteLength === buffer.buffer.byteLength) {
      return buffer;
    }
    return new Uint8ClampedArray(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  }
  return new Uint8ClampedArray(buffer.buffer, buffer.byteOffset, buffer.byteLength);
}

export enum BlendMode {
  normal = 'Normal',
  multiply = 'Multiply',
  screen = 'Screen',
  overlay = 'Overlay',
  softLight = 'Soft Light',
  hardLight = 'Hard Light',
  linearLight = 'Linear Light',
  vividLight = 'Vivid Light',
}

export type BlendModeIndex = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;

export function blendModeToIndex(mode: BlendMode): BlendModeIndex {
  return MODE_TO_INDEX[mode] ?? 0;
}

export function indexToBlendMode(index: number): BlendMode {
  return INDEX_TO_MODE[index] ?? BlendMode.normal;
}

export const TILE_SIZE = 256 as const;
export const TILE_PIXELS = TILE_SIZE * TILE_SIZE;
export const TILE_RGBA_BYTES = TILE_PIXELS * 4;
export const TILE_R8_BYTES = TILE_PIXELS;

export type TileId = string;
export type BlobId = string;
export type TileKey = `${number},${number}`;
export type TileFormat = 'rgba8' | 'r8';

export interface SparseTileSurface {
  readonly tileSize: typeof TILE_SIZE;
  readonly format: TileFormat;
  readonly tiles: ReadonlyMap<TileKey, TileId>;
}

export interface SurfaceTilePatch {
  readonly tiles: ReadonlyMap<TileKey, Uint8Array | null>;
}

export interface LayerPatch {
  readonly kind?: 'layerPatch';
  readonly layerId: string;
  readonly tiles: ReadonlyMap<TileKey, Uint8Array | null>;
  readonly revision?: number;
}

export interface TileProvider {
  getRawTile(id: TileId): Uint8Array | undefined;
  getTileFormat(id: TileId): TileFormat | undefined;
  hasTile(id: TileId): boolean;
}

export type BrushShape = 'circle' | 'square';

export interface BrushStyle {
  readonly shape: BrushShape;
  readonly color: RGBA;
  readonly size: number;
  readonly opacity: number;
}

export type EffectSpec =
  | { readonly kind: 'brightnessContrast'; readonly brightness: number; readonly contrast: number }
  | { readonly kind: 'dithering'; readonly mode?: 'ordered' | 'random'; readonly levels?: number; readonly strength?: number }
  | { readonly kind: 'flip'; readonly flipX?: boolean; readonly flipY?: boolean }
  | { readonly kind: 'gaussianBlur'; readonly radius?: number; readonly alphaMode?: 'skip' | 'blur' }
  | { readonly kind: 'grayscale'; readonly standard?: 'bt601' | 'bt709' }
  | { readonly kind: 'invert' }
  | { readonly kind: 'posterize'; readonly levels?: number }
  | { readonly kind: 'rotate90'; readonly direction?: 'cw' | 'ccw' };

export interface ImageTransferParams {
  readonly patchPixels: Uint8Array;
  readonly patchSize: Size2D;
  readonly offset: Vec2;
  readonly scale: { readonly x: number; readonly y: number };
  readonly rotationRadians: number;
  readonly flipX?: boolean;
  readonly flipY?: boolean;
}

export type LayerKind = 'raster';

export interface Layer {
  readonly id: string;
  readonly name: string;
  readonly kind: LayerKind;
  readonly visible: boolean;
  readonly opacity: number;
  readonly blendMode: BlendMode;
  readonly surface: SparseTileSurface;
}

export type ImageMimeType = 'image/png' | 'image/jpeg' | 'image/webp';

export interface ImageTransform2D {
  readonly x: number;
  readonly y: number;
  readonly scaleX: number;
  readonly scaleY: number;
  readonly rotation: number;
  readonly flipX: boolean;
  readonly flipY: boolean;
}

export interface ImageItem {
  readonly id: string;
  readonly name?: string;
  readonly blobId: BlobId;
  readonly mimeType: ImageMimeType;
  readonly base: Size2D;
  readonly transform: ImageTransform2D;
  readonly opacity: number;
  readonly visible: boolean;
}

export interface PaletteSnapshot {
  readonly currentPalette: string;
  readonly palettes: Readonly<Record<string, RGBA>>;
}

export type HistoryActionKind =
  | 'init'
  | 'stroke'
  | 'eraser'
  | 'fill'
  | 'layer'
  | 'merge'
  | 'clear'
  | 'selection'
  | 'move'
  | 'effect'
  | 'image'
  | 'canvas'
  | 'color'
  | 'snapshot'
  | (string & {});

export interface HistoryRevision {
  readonly id: string;
  readonly timestamp: number;
  readonly label: string;
  readonly actionKind?: HistoryActionKind;
  readonly paletteState?: PaletteSnapshot;
}

export interface HistoryCommitOptions {
  readonly register?: boolean;
  readonly label?: string;
  readonly actionKind?: HistoryActionKind;
  readonly markDirty?: boolean;
  readonly replaceRevisionId?: string;
  readonly paletteState?: PaletteSnapshot;
}

export interface SnapshotThumbnailRef {
  readonly blobId: BlobId;
  readonly width: number;
  readonly height: number;
}

export interface NamedSnapshot {
  readonly id: string;
  readonly name: string;
  readonly description?: string;
  readonly createdAt: number;
  readonly canvasSize: Size2D;
  readonly background: RGBA;
  readonly layers: readonly Layer[];
  readonly selection: SparseTileSurface | null;
  readonly images: readonly ImageItem[];
  readonly thumbnail?: SnapshotThumbnailRef;
}

export interface StrokeOverlayView {
  readonly kind: 'stroke';
  readonly strokeId: string;
  readonly layerId: string;
  readonly style: BrushStyle;
  readonly selectionMask: SparseTileSurface | null;
  getMaskTiles(): ReadonlyMap<TileKey, Uint8Array>;
  getTileRevision(key: TileKey): number;
}

export interface FloatingMoveOverlayView {
  readonly kind: 'floatingMove';
  readonly moveId: string;
  readonly targetLayerId: string;
  readonly liftBounds: Rect2D;
  readonly floatingPixels: Uint8Array;
  readonly floatingSize: Size2D;
  readonly origin: Vec2;
  getOffset(): Vec2;
  getLiftedMaskTiles(): ReadonlyMap<TileKey, Uint8Array>;
}

export type RenderOverlay = StrokeOverlayView | FloatingMoveOverlayView | LayerPatch;

export interface RenderLayerSpec {
  readonly id: string;
  readonly visible: boolean;
  readonly opacity: number;
  readonly blendMode: BlendMode;
  readonly surface: SparseTileSurface;
}

export interface RenderScene {
  readonly canvasSize: Size2D;
  readonly background: RGBA;
  readonly layers: readonly RenderLayerSpec[];
}

export type ViewportFilterMode = 'nearest' | 'linear' | 'mipmap';

export interface ViewportBackdropSpec {
  /** Base canvas color behind transparent pixels (RGBA 0..255). */
  readonly baseColor: RGBA;
  /** Checkerboard overlay color drawn over baseColor (RGBA 0..255). */
  readonly checkerColor: RGBA;
  /** Checker cell size in logical canvas pixels (<= 0 disables checkerboard). */
  readonly checkerSize: number;
}

export interface ViewportRenderSpec {
  /** Backing buffer width in physical pixels. */
  readonly pixelWidth: number;
  /** Backing buffer height in physical pixels. */
  readonly pixelHeight: number;
  /** Logical viewport width in CSS pixels (coordinate space of `transform`). */
  readonly cssWidth: number;
  /** Logical viewport height in CSS pixels (coordinate space of `transform`). */
  readonly cssHeight: number;
  /**
   * 2D affine matrix [a, b, c, d, e, f] mapping canvas space (cx, cy) -> viewport CSS space (vx, vy):
   *   vx = a * cx + c * cy + e
   *   vy = b * cx + d * cy + f
   */
  readonly transform: readonly [number, number, number, number, number, number];
  /** Sampling filter when blitting tiles to the viewport. Defaults to 'nearest'. */
  readonly filter?: ViewportFilterMode;
  /** Optional backdrop (base color + checkerboard) rendered inside [0, 0, canvasW, canvasH]. */
  readonly backdrop?: ViewportBackdropSpec;
}

export interface ComposeOptions {
  readonly useCompositeCache?: boolean;
  readonly visibleRect?: Rect2D;
  readonly overlays?: readonly RenderOverlay[];
  /** When set, renders into a viewport-fixed backing buffer using the given 2D camera transform. Defaults to 1:1 identity canvas viewport. */
  readonly viewport?: ViewportRenderSpec;
}

export interface ComposeStats {
  readonly drawCalls: number;
  readonly tilesEvaluated: number;
  readonly tilesRecomposed: number;
  readonly tilesCacheHit: number;
  readonly overlayUploads: number;
}

export type V3ChunkKind = 'tile-rgba8' | 'tile-r8' | 'blob' | (string & {});
export type V3ChunkCodec = 'deflate' | 'raw';

export interface V3ChunkPayload {
  readonly kind: V3ChunkKind;
  readonly codec: V3ChunkCodec;
  readonly rawSize: number;
  readonly bytes: Uint8Array;
}

export interface V3ChunkIndexEntry {
  readonly id: TileId | BlobId;
  readonly kind: V3ChunkKind;
  readonly codec: V3ChunkCodec;
  readonly offset: number;
  readonly byteLength: number;
  readonly rawSize: number;
}

export interface CancelSignal {
  readonly aborted: boolean;
  throwIfAborted?(): void;
}

export type SaveAssemblyPhase = 'layers' | 'history' | 'snapshots' | 'pack';

export interface ProjectChangeEvent {
  readonly kind: 'commit' | 'replace' | 'silent' | 'undo' | 'redo' | 'load' | 'ui' | 'snapshot' | 'historyClear';
  readonly markDirty: boolean;
  readonly selectionChanged?: boolean;
  readonly layersChanged?: boolean;
  readonly historyChanged?: boolean;
  readonly snapshotsChanged?: boolean;
  readonly imagesChanged?: boolean;
  readonly canvasSizeChanged?: boolean;
  readonly backgroundChanged?: boolean;
}

export type ProjectListener = (event: ProjectChangeEvent) => void;
export type PaletteChangeApplier = (updates: Array<{ palette: string; color: RGBA }>) => void;

const MODE_TO_INDEX: Readonly<Record<BlendMode, BlendModeIndex>> = {
  [BlendMode.normal]: 0,
  [BlendMode.multiply]: 1,
  [BlendMode.screen]: 2,
  [BlendMode.overlay]: 3,
  [BlendMode.softLight]: 4,
  [BlendMode.hardLight]: 5,
  [BlendMode.linearLight]: 6,
  [BlendMode.vividLight]: 7,
};

const INDEX_TO_MODE: readonly BlendMode[] = [
  BlendMode.normal,
  BlendMode.multiply,
  BlendMode.screen,
  BlendMode.overlay,
  BlendMode.softLight,
  BlendMode.hardLight,
  BlendMode.linearLight,
  BlendMode.vividLight,
];
