import { rgbaEqual, transparent, type RGBA } from '../color';
import { gzipInflate } from '../gzip';
import { generateUuid } from '../hash';
import { decodeProjectBytes, getLoadedProjectPayload, type LoadedSledgeProject } from '../io/loader';
import {
  collectReachableChunkIds,
  collectReachableChunkIdsFromSnapshot,
  collectReachableChunkIdsFromState,
  packProjectV3,
  type V3FileMetadata,
  type V3HistoryRevision,
  type V3ProjectDocument,
  type V3ProjectState,
} from '../io/v3Container';
import { composeSceneCpu, readCompositedPixelCpu, renderThumbnailCpu, resizeRgbaCpu } from '../ops/compositor';
import { applyEffectCpu } from '../ops/effects';
import { hasMaskPixels, invertBinaryMask } from '../ops/selection';
import { createEmptySurface, parseTileKey } from '../tiles';
import { TileStore, type TileStoreStats } from '../tileStore';
import {
  BlendMode,
  TILE_SIZE,
  toUint8Array,
  toUint8ClampedArray,
  type CancelSignal,
  type HistoryActionKind,
  type HistoryCommitOptions,
  type HistoryRevision,
  type ImageItem,
  type ImageMimeType,
  type ImageTransform2D,
  type Layer,
  type LayerPatch,
  type NamedSnapshot,
  type PaletteChangeApplier,
  type PaletteSnapshot,
  type ProjectChangeEvent,
  type ProjectListener,
  type RawPixelData,
  type Rect2D,
  type RenderLayerSpec,
  type RenderOverlay,
  type RenderScene,
  type SaveAssemblyPhase,
  type Size2D,
  type SparseTileSurface,
  type TileProvider,
  type V3ChunkPayload,
  type Vec2,
} from '../types';

export interface LayerAddProps {
  readonly id?: string;
  readonly name: string;
  readonly visible?: boolean;
  readonly opacity?: number;
  readonly blendMode?: BlendMode;
}

export interface LayerAddOptions extends HistoryCommitOptions {
  readonly initRgba?: RawPixelData;
  readonly initSurface?: SparseTileSurface;
  readonly activate?: boolean;
}

export interface LayerDuplicateOptions extends HistoryCommitOptions {
  readonly id?: string;
  readonly name?: string;
  readonly insertIndex?: number;
  readonly activate?: boolean;
}

export interface LayerRemoveOptions extends HistoryCommitOptions {
  readonly preserveActive?: boolean;
  readonly allowEmpty?: boolean;
}

export interface LayerReplaceRgbaOptions extends HistoryCommitOptions {
  readonly dirtyRect?: Rect2D;
  readonly beforeRgba?: RawPixelData;
}

export interface LayerApplyPatchesOptions extends HistoryCommitOptions {
  readonly selectionMask?: Uint8Array | null;
  readonly removeImageIds?: readonly string[];
}

export interface ImageAddInput {
  readonly id?: string;
  readonly name?: string;
  readonly bytes: Uint8Array;
  readonly mimeType: ImageMimeType;
  readonly base: Size2D;
  readonly transform: ImageTransform2D;
  readonly opacity?: number;
  readonly visible?: boolean;
}

export interface ImageAddOptions extends HistoryCommitOptions {
  readonly index?: number;
  readonly select?: boolean;
  readonly clearLayerSelectionPixels?: {
    readonly layerId: string;
    readonly mask: Uint8Array;
  };
  readonly clearSelection?: boolean;
}

export interface SnapshotCreateOptions {
  readonly id?: string;
  readonly name?: string;
  readonly description?: string;
  readonly thumbnailRgba?: RawPixelData;
  readonly thumbnailSize?: Size2D;
}

export interface SnapshotRestoreOptions extends HistoryCommitOptions {
  readonly backup?: boolean;
  readonly backupThumbnail?: {
    readonly rgba: RawPixelData;
    readonly size: Size2D;
  };
}

export interface ColorChangeRecordParams {
  readonly palette: string;
  readonly oldColor: RGBA;
  readonly newColor: RGBA;
  readonly currentPalettes: Readonly<Record<string, RGBA>>;
  readonly currentPaletteName: string;
  readonly label?: string;
  readonly replaceRevisionId?: string;
}

export interface InitNewProjectOptions {
  readonly sledgeVersion?: string;
  readonly initialLayerName?: string;
  readonly background?: RGBA;
}

export interface ResetLayerInit {
  readonly id?: string;
  readonly name: string;
  readonly visible?: boolean;
  readonly opacity?: number;
  readonly blendMode?: BlendMode;
  readonly rgba?: RawPixelData;
  readonly surface?: SparseTileSurface;
}

export interface ExportV3SyncOptions {
  readonly sledgeVersion?: string;
  readonly includeSnapshots?: boolean;
  readonly lastSavedAt?: number;
}

export interface ExportV3AsyncOptions extends ExportV3SyncOptions {
  readonly signal?: CancelSignal;
  readonly onProgress?: (phase: SaveAssemblyPhase, done: number, total: number) => void;
}

export interface ProjectCanvasHandle {
  readonly size: Size2D;
  readonly width: number;
  readonly height: number;
  readonly background: RGBA;
  setBackground(color: RGBA, options?: HistoryCommitOptions): string | undefined;
  resize(newSize: Size2D, options?: HistoryCommitOptions & { srcOrigin?: Vec2; destOrigin?: Vec2 }): string | undefined;
  rotate90(direction: 'cw' | 'ccw', options?: HistoryCommitOptions & { layerPatches?: readonly LayerPatch[] }): string | undefined;
  readCompositedRgba(options?: { includeBackground?: boolean; layers?: readonly Layer[]; overlays?: readonly RenderOverlay[] }): Uint8ClampedArray;
  readCompositedPixel(x: number, y: number, options?: { includeBackground?: boolean }): RGBA | undefined;
  renderThumbnailRgba(
    thumbSize: Size2D,
    options?: { includeBackground?: boolean }
  ): { rgba: Uint8ClampedArray; width: number; height: number } | undefined;
}

export interface ProjectLayersHandle {
  readonly list: readonly Layer[];
  readonly activeId: string;
  readonly selectedIds: ReadonlySet<string>;
  readonly selectionEnabled: boolean;
  get(layerId: string): Layer | undefined;
  getActive(): Layer | undefined;
  getSurfaceRevision(layerId: string): number;
  setActive(layerId: string): void;
  setSelected(selectionEnabled: boolean, selectedIds: Iterable<string>): void;
  setMaxLayerCountGetter(fn: () => number): void;
  add(index: number, props: LayerAddProps, options?: LayerAddOptions): { layer: Layer; revisionId: string };
  duplicate(layerId: string, options?: LayerDuplicateOptions): { layer: Layer; revisionId: string } | undefined;
  remove(layerId: string, options?: LayerRemoveOptions): string | undefined;
  reorder(afterOrder: readonly string[], options?: HistoryCommitOptions): string | undefined;
  moveToIndex(layerId: string, insertIndex: number, options?: HistoryCommitOptions & { activate?: boolean }): string | undefined;
  setProps(
    layerId: string,
    patch: Partial<Pick<Layer, 'name' | 'visible' | 'opacity' | 'blendMode'>>,
    options?: HistoryCommitOptions
  ): string | undefined;
  readRgba(layerId: string): Uint8ClampedArray;
  readPixel(layerId: string, x: number, y: number): RGBA | undefined;
  renderThumbnailRgba(layerId: string, thumbSize: Size2D): { rgba: Uint8ClampedArray; width: number; height: number } | undefined;
  replaceRgba(layerId: string, rgbaTopDown: RawPixelData, options?: LayerReplaceRgbaOptions): string | undefined;
  applyPatch(patch: LayerPatch, options?: LayerApplyPatchesOptions): string | undefined;
  applyPatches(patches: Iterable<LayerPatch>, options?: LayerApplyPatchesOptions): string | undefined;
  clear(layerId: string, options?: HistoryCommitOptions): string | undefined;
  clearAll(options?: HistoryCommitOptions): string | undefined;
  mergeDown(originId: string, targetId?: string, options?: HistoryCommitOptions): string | undefined;
  flip(
    layerIds: readonly string[],
    options: HistoryCommitOptions & { flipX?: boolean; flipY?: boolean; layerPatches?: readonly LayerPatch[] }
  ): string | undefined;
}

export interface ProjectSelectionHandle {
  readonly hasSelection: boolean;
  getSurface(): SparseTileSurface | null;
  getBinaryMask(): Uint8Array | undefined;
  getBounds(): Rect2D | undefined;
  set(mask: Uint8Array | null | undefined, options?: HistoryCommitOptions): string | undefined;
  clear(options?: HistoryCommitOptions): string | undefined;
  invert(options?: HistoryCommitOptions): string | undefined;
  deletePixels(
    layerIds?: string | readonly string[],
    options?: HistoryCommitOptions & { mask?: Uint8Array; clearSelection?: boolean }
  ): string | undefined;
}

export interface ProjectImagesHandle {
  readonly items: readonly ImageItem[];
  readonly selectedId: string | undefined;
  get(imageId: string): ImageItem | undefined;
  getBytes(imageId: string): { bytes: Uint8Array; mimeType: ImageMimeType } | undefined;
  setSelected(imageId: string | undefined): void;
  add(input: ImageAddInput, options?: ImageAddOptions): { item: ImageItem; revisionId: string };
  update(
    imageId: string,
    patch: Partial<Pick<ImageItem, 'name' | 'base' | 'transform' | 'opacity' | 'visible'>>,
    options?: HistoryCommitOptions
  ): string | undefined;
  remove(imageId: string, options?: HistoryCommitOptions): string | undefined;
}

export interface ProjectSnapshotsHandle {
  readonly list: readonly NamedSnapshot[];
  get(snapshotId: string): NamedSnapshot | undefined;
  create(options?: SnapshotCreateOptions): NamedSnapshot;
  addRecord(snapshot: NamedSnapshot): void;
  overwriteByName(name: string, snapshot: NamedSnapshot): void;
  restore(snapshotId: string, options?: SnapshotRestoreOptions): string | undefined;
  delete(snapshotId: string): boolean;
  getThumbnailRgba(snapshotOrId: NamedSnapshot | string): { rgba: Uint8ClampedArray; width: number; height: number } | undefined;
}

export interface ProjectHistoryHandle {
  readonly timeline: readonly HistoryRevision[];
  readonly cursor: number;
  readonly current: HistoryRevision;
  readonly currentId: string;
  readonly canUndo: boolean;
  readonly canRedo: boolean;
  getUndoRevisions(): HistoryRevision[];
  getRedoRevisions(): HistoryRevision[];
  undo(): boolean;
  redo(): boolean;
  jumpTo(targetIndex: number): boolean;
  discardCurrentRevision(revisionId: string): boolean;
  clear(): void;
  recordColorChange(params: ColorChangeRecordParams): string | undefined;
  setPaletteApplier(fn: PaletteChangeApplier | undefined): void;
  setMaxHistoryGetter(fn: () => number): void;
}

export interface ProjectIOHandle {
  readonly sledgeVersion: string;
  readonly lastSavedAt: number | undefined;
  setSledgeVersion(version: string): void;
  setLastSavedAt(timestamp: number | undefined): void;
  initNew(canvasSize: Size2D, options?: InitNewProjectOptions): void;
  resetEmpty(canvasSize?: Size2D, options?: { background?: RGBA }): void;
  resetWithLayers(layers: readonly ResetLayerInit[], canvasSize: Size2D, options?: { background?: RGBA; sledgeVersion?: string }): void;
  load(loaded: LoadedSledgeProject): void;
  loadBytes(bytes: Uint8Array): Promise<LoadedSledgeProject>;
  exportV3BytesSync(options?: ExportV3SyncOptions): Uint8Array;
  exportV3Bytes(options?: ExportV3AsyncOptions): Promise<Uint8Array>;
}

export class ProjectSession {
  private readonly tileStore = new TileStore();
  readonly tiles: TileProvider = this.tileStore;

  readonly canvas: ProjectCanvasHandle;
  readonly layers: ProjectLayersHandle;
  readonly selection: ProjectSelectionHandle;
  readonly images: ProjectImagesHandle;
  readonly snapshots: ProjectSnapshotsHandle;
  readonly history: ProjectHistoryHandle;
  readonly io: ProjectIOHandle;

  private timeline: V3HistoryRevision[] = [createInitialRevision(createEmptyProjectState())];
  private cursor = 0;
  private snapshotList: NamedSnapshot[] = [];
  private sledgeVer = '0.0.0';
  private savedAt: number | undefined = undefined;

  private activeLayerId = '';
  private layerSelectionEnabled = false;
  private selectedLayerIds = new Set<string>();
  private selectedImageId: string | undefined = undefined;

  private version = 0;
  private readonly layerSurfaceRef = new Map<string, SparseTileSurface>();
  private readonly layerSurfaceRev = new Map<string, number>();
  private readonly activeExportPinSets = new Set<ReadonlySet<string>>();

  private readonly listeners = new Set<ProjectListener>();
  private paletteApplier?: PaletteChangeApplier;
  private maxHistoryGetter: () => number = () => 50;
  private maxLayerCountGetter: () => number = () => 64;

  constructor() {
    this.canvas = this.createCanvasHandle();
    this.layers = this.createLayersHandle();
    this.selection = this.createSelectionHandle();
    this.images = this.createImagesHandle();
    this.snapshots = this.createSnapshotsHandle();
    this.history = this.createHistoryHandle();
    this.io = this.createIOHandle();
  }

  subscribe(listener: ProjectListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  getVersion(): number {
    return this.version;
  }

  getStats(): TileStoreStats {
    return this.tileStore.getStats();
  }

  collectGarbage(): number {
    return this.tileStore.sweepUnreachable(this.collectReachableIds());
  }

  buildRenderScene(options?: { includeBackground?: boolean; layers?: readonly Layer[]; backgroundOverride?: RGBA }): RenderScene {
    const st = this.currentState();
    const maxLayers = Math.max(1, this.maxLayerCountGetter());
    const sourceLayers = options?.layers ?? st.layers;
    const capped = sourceLayers.slice(0, maxLayers);
    const renderLayers: RenderLayerSpec[] = capped.map((l) => ({
      id: l.id,
      visible: l.visible,
      opacity: l.opacity,
      blendMode: l.blendMode,
      surface: l.surface,
    }));

    const bg: RGBA = options?.backgroundOverride
      ? cloneRgba(options.backgroundOverride)
      : options?.includeBackground === false
        ? [0, 0, 0, 0]
        : cloneRgba(st.background);

    return {
      canvasSize: { width: st.canvasSize.width, height: st.canvasSize.height },
      background: bg,
      layers: renderLayers,
    };
  }

  private currentState(): V3ProjectState {
    return this.timeline[this.cursor].state;
  }

  private emit(event: ProjectChangeEvent): void {
    this.version++;
    this.refreshLayerSurfaceRevisions();
    for (const listener of this.listeners) {
      listener(event);
    }
  }

  private refreshLayerSurfaceRevisions(): void {
    const layers = this.currentState().layers;
    const liveIds = new Set<string>();
    for (const layer of layers) {
      liveIds.add(layer.id);
      const prev = this.layerSurfaceRef.get(layer.id);
      if (prev !== layer.surface) {
        this.layerSurfaceRef.set(layer.id, layer.surface);
        this.layerSurfaceRev.set(layer.id, (this.layerSurfaceRev.get(layer.id) ?? 0) + 1);
      }
    }
    for (const id of Array.from(this.layerSurfaceRef.keys())) {
      if (!liveIds.has(id)) {
        this.layerSurfaceRef.delete(id);
        this.layerSurfaceRev.delete(id);
      }
    }
  }

  private ensureValidCursorRefs(state: V3ProjectState): void {
    const validIds = new Set(state.layers.map((l) => l.id));
    if (!validIds.has(this.activeLayerId)) {
      this.activeLayerId = state.layers[0]?.id ?? '';
    }
    for (const id of Array.from(this.selectedLayerIds)) {
      if (!validIds.has(id)) {
        this.selectedLayerIds.delete(id);
      }
    }
    if (this.selectedImageId && !state.images.some((img) => img.id === this.selectedImageId)) {
      this.selectedImageId = undefined;
    }
  }

  private collectReachableIds(): Set<string> {
    const doc: V3ProjectDocument = {
      metadata: { sledgeVersion: this.sledgeVer, lastSavedAt: this.savedAt },
      timeline: this.timeline,
      cursor: this.cursor,
      snapshots: this.snapshotList,
    };
    const ids = collectReachableChunkIds(doc);
    for (const pinned of this.activeExportPinSets) {
      for (const id of pinned) ids.add(id);
    }
    return ids;
  }

  private applyStateChange(
    nextState: V3ProjectState,
    options: HistoryCommitOptions | undefined,
    defaults: {
      label: string;
      actionKind?: HistoryActionKind;
      defaultRegister?: boolean;
      defaultMarkDirty?: boolean;
      mayDropChunks?: boolean;
    },
    explicitFlags?: Partial<
      Pick<ProjectChangeEvent, 'layersChanged' | 'selectionChanged' | 'imagesChanged' | 'canvasSizeChanged' | 'backgroundChanged'>
    >
  ): string {
    const prevState = this.currentState();
    const layersChanged = explicitFlags?.layersChanged ?? prevState.layers !== nextState.layers;
    const selectionChanged = explicitFlags?.selectionChanged ?? prevState.selection !== nextState.selection;
    const imagesChanged = explicitFlags?.imagesChanged ?? prevState.images !== nextState.images;
    const canvasSizeChanged =
      explicitFlags?.canvasSizeChanged ??
      (prevState.canvasSize.width !== nextState.canvasSize.width || prevState.canvasSize.height !== nextState.canvasSize.height);
    const backgroundChanged = explicitFlags?.backgroundChanged ?? !rgbaEqual(prevState.background, nextState.background);
    const mayDropChunks = defaults.mayDropChunks ?? true;

    const cur = this.timeline[this.cursor];
    if (options?.replaceRevisionId && cur.id === options.replaceRevisionId) {
      const nextLabel = options.label ?? cur.label;
      const labelChanged = nextLabel !== cur.label;
      this.timeline[this.cursor] = {
        ...cur,
        timestamp: Date.now(),
        label: nextLabel,
        actionKind: options.actionKind ?? cur.actionKind,
        state: nextState,
        paletteState: options.paletteState ? clonePaletteSnapshot(options.paletteState) : cur.paletteState,
      };
      this.ensureValidCursorRefs(nextState);
      if (mayDropChunks) {
        this.collectGarbage();
      }
      this.emit({
        kind: 'replace',
        markDirty: options.markDirty ?? defaults.defaultMarkDirty ?? true,
        historyChanged: labelChanged,
        layersChanged,
        selectionChanged,
        imagesChanged,
        canvasSizeChanged,
        backgroundChanged,
      });
      return cur.id;
    }

    const register = options?.register ?? defaults.defaultRegister ?? true;
    if (!register) {
      this.timeline[this.cursor] = {
        ...cur,
        state: nextState,
      };
      this.ensureValidCursorRefs(nextState);
      if (mayDropChunks) {
        this.collectGarbage();
      }
      this.emit({
        kind: 'silent',
        markDirty: options?.markDirty ?? defaults.defaultMarkDirty ?? false,
        layersChanged,
        selectionChanged,
        imagesChanged,
        canvasSizeChanged,
        backgroundChanged,
      });
      return cur.id;
    }

    const truncatedRedo = this.cursor < this.timeline.length - 1;
    if (truncatedRedo) {
      this.timeline = this.timeline.slice(0, this.cursor + 1);
    }

    const rev: V3HistoryRevision = {
      id: `rev_${generateUuid()}`,
      timestamp: Date.now(),
      label: options?.label ?? defaults.label,
      actionKind: options?.actionKind ?? defaults.actionKind,
      state: nextState,
      paletteState: options?.paletteState ? clonePaletteSnapshot(options.paletteState) : undefined,
    };
    this.timeline.push(rev);
    this.cursor = this.timeline.length - 1;

    const maxHistory = Math.max(1, Math.floor(this.maxHistoryGetter()));
    const excess = this.timeline.length - 1 - maxHistory;
    if (excess > 0) {
      this.timeline.splice(0, excess);
      this.cursor = Math.max(0, this.cursor - excess);
    }

    this.ensureValidCursorRefs(nextState);
    if (mayDropChunks || excess > 0 || truncatedRedo) {
      this.collectGarbage();
    }
    this.emit({
      kind: 'commit',
      markDirty: options?.markDirty ?? defaults.defaultMarkDirty ?? true,
      historyChanged: true,
      layersChanged,
      selectionChanged,
      imagesChanged,
      canvasSizeChanged,
      backgroundChanged,
    });
    return rev.id;
  }

  private createCanvasHandle(): ProjectCanvasHandle {
    const self = this;
    return {
      get size(): Size2D {
        const s = self.currentState().canvasSize;
        return { width: s.width, height: s.height };
      },
      get width(): number {
        return self.currentState().canvasSize.width;
      },
      get height(): number {
        return self.currentState().canvasSize.height;
      },
      get background(): RGBA {
        return cloneRgba(self.currentState().background);
      },

      setBackground(color: RGBA, options?: HistoryCommitOptions): string | undefined {
        const st = self.currentState();
        const nextBg = cloneRgba(color);
        if (rgbaEqual(st.background, nextBg)) return undefined;
        return self.applyStateChange(
          { ...st, background: nextBg },
          options,
          {
            label: 'change background',
            actionKind: 'canvas',
            defaultRegister: false,
            defaultMarkDirty: true,
            mayDropChunks: false,
          },
          { backgroundChanged: true, layersChanged: true }
        );
      },

      resize(newSize: Size2D, options?: HistoryCommitOptions & { srcOrigin?: Vec2; destOrigin?: Vec2 }): string | undefined {
        const st = self.currentState();
        const oldSize = st.canvasSize;
        const targetW = Math.max(1, Math.floor(newSize.width));
        const targetH = Math.max(1, Math.floor(newSize.height));
        const srcOrigin = options?.srcOrigin ?? { x: 0, y: 0 };
        const destOrigin = options?.destOrigin ?? { x: 0, y: 0 };

        if (
          oldSize.width === targetW &&
          oldSize.height === targetH &&
          srcOrigin.x === 0 &&
          srcOrigin.y === 0 &&
          destOrigin.x === 0 &&
          destOrigin.y === 0
        ) {
          return undefined;
        }

        const targetSize: Size2D = { width: targetW, height: targetH };
        const nextLayers = st.layers.map((layer) => {
          if (layer.surface.tiles.size === 0) return layer;
          const oldRgba = self.tileStore.materializeRgba(layer.surface, oldSize);
          const resized = resizeRgbaCpu(toUint8Array(oldRgba), oldSize, targetSize, srcOrigin, destOrigin);
          return { ...layer, surface: self.tileStore.tileizeRgba(resized, targetSize) };
        });

        return self.applyStateChange(
          {
            ...st,
            canvasSize: targetSize,
            layers: nextLayers,
            selection: null,
          },
          options,
          {
            label: `${oldSize.width}x${oldSize.height} -> ${targetW}x${targetH}`,
            actionKind: 'canvas',
          },
          {
            layersChanged: true,
            selectionChanged: st.selection !== null,
            canvasSizeChanged: true,
          }
        );
      },

      rotate90(direction: 'cw' | 'ccw', options?: HistoryCommitOptions & { layerPatches?: readonly LayerPatch[] }): string | undefined {
        const st = self.currentState();
        const afterSize: Size2D = { width: st.canvasSize.height, height: st.canvasSize.width };
        const patchByLayer = new Map<string, LayerPatch>();
        if (options?.layerPatches) {
          for (const p of options.layerPatches) {
            patchByLayer.set(p.layerId, p);
          }
        }

        const nextLayers = st.layers.map((layer) => {
          const patch =
            patchByLayer.get(layer.id) ?? applyEffectCpu(layer.id, layer.surface, st.canvasSize, self.tileStore, { kind: 'rotate90', direction });
          return {
            ...layer,
            surface: self.tileStore.applyTilePatch(layer.surface, patch.tiles),
          };
        });

        return self.applyStateChange(
          {
            ...st,
            canvasSize: afterSize,
            layers: nextLayers,
            selection: null,
          },
          options,
          {
            label: 'rotate canvas',
            actionKind: 'canvas',
          },
          {
            layersChanged: true,
            selectionChanged: st.selection !== null,
            canvasSizeChanged: true,
          }
        );
      },

      readCompositedRgba(options?: {
        includeBackground?: boolean;
        layers?: readonly Layer[];
        overlays?: readonly RenderOverlay[];
      }): Uint8ClampedArray {
        const scene = self.buildRenderScene({
          includeBackground: options?.includeBackground,
          layers: options?.layers,
        });
        return composeSceneCpu(scene, self.tileStore, options?.overlays);
      },

      readCompositedPixel(x: number, y: number, options?: { includeBackground?: boolean }): RGBA | undefined {
        const scene = self.buildRenderScene({
          includeBackground: options?.includeBackground,
        });
        return readCompositedPixelCpu(scene, self.tileStore, x, y);
      },

      renderThumbnailRgba(
        thumbSize: Size2D,
        options?: { includeBackground?: boolean }
      ): { rgba: Uint8ClampedArray; width: number; height: number } | undefined {
        const st = self.currentState();
        if (thumbSize.width <= 0 || thumbSize.height <= 0 || st.canvasSize.width <= 0 || st.canvasSize.height <= 0) {
          return undefined;
        }
        const width = Math.max(1, Math.round(thumbSize.width));
        const height = Math.max(1, Math.round(thumbSize.height));
        const full = this.readCompositedRgba({ includeBackground: options?.includeBackground });
        const rgba = renderThumbnailCpu(full, st.canvasSize, { width, height });
        return { rgba, width, height };
      },
    };
  }

  private createLayersHandle(): ProjectLayersHandle {
    const self = this;
    return {
      get list(): readonly Layer[] {
        return self.currentState().layers;
      },
      get activeId(): string {
        return self.activeLayerId;
      },
      get selectedIds(): ReadonlySet<string> {
        return self.selectedLayerIds;
      },
      get selectionEnabled(): boolean {
        return self.layerSelectionEnabled;
      },

      get(layerId: string): Layer | undefined {
        return self.currentState().layers.find((l) => l.id === layerId);
      },

      getActive(): Layer | undefined {
        return self.currentState().layers.find((l) => l.id === self.activeLayerId);
      },

      getSurfaceRevision(layerId: string): number {
        return self.layerSurfaceRev.get(layerId) ?? 0;
      },

      setActive(layerId: string): void {
        if (self.activeLayerId === layerId) return;
        if (layerId && !this.get(layerId)) return;
        self.activeLayerId = layerId;
        self.emit({ kind: 'ui', markDirty: false });
      },

      setSelected(selectionEnabled: boolean, selectedIds: Iterable<string>): void {
        const validIds = new Set(self.currentState().layers.map((l) => l.id));
        const filtered = new Set<string>();
        for (const id of selectedIds) {
          if (validIds.has(id)) filtered.add(id);
        }
        self.layerSelectionEnabled = selectionEnabled;
        self.selectedLayerIds = filtered;
        self.emit({ kind: 'ui', markDirty: false });
      },

      setMaxLayerCountGetter(fn: () => number): void {
        self.maxLayerCountGetter = fn;
      },

      add(index: number, props: LayerAddProps, options?: LayerAddOptions): { layer: Layer; revisionId: string } {
        const st = self.currentState();
        if (props.id !== undefined && st.layers.some((l) => l.id === props.id)) {
          throw new Error(`ProjectSession.layers.add: duplicate layer id "${props.id}"`);
        }
        const surface = options?.initSurface
          ? options.initSurface
          : options?.initRgba
            ? self.tileStore.tileizeRgba(options.initRgba, st.canvasSize)
            : createEmptySurface('rgba8');

        const layer: Layer = {
          id: props.id ?? generateUuid(),
          name: props.name,
          kind: 'raster',
          visible: props.visible ?? true,
          opacity: clamp01(props.opacity ?? 1),
          blendMode: props.blendMode ?? BlendMode.normal,
          surface,
        };

        const nextLayers = [...st.layers];
        const clamped = Math.max(0, Math.min(index, nextLayers.length));
        nextLayers.splice(clamped, 0, layer);

        if (options?.activate !== false) {
          self.activeLayerId = layer.id;
        }

        const revisionId = self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: `add layer / ${layer.name}`,
            actionKind: 'layer',
            mayDropChunks: false,
          },
          { layersChanged: true }
        );
        return { layer, revisionId };
      },

      duplicate(layerId: string, options?: LayerDuplicateOptions): { layer: Layer; revisionId: string } | undefined {
        const st = self.currentState();
        const idx = st.layers.findIndex((l) => l.id === layerId);
        if (idx < 0) return undefined;
        const src = st.layers[idx];
        const insertAt = options?.insertIndex ?? idx;
        return this.add(
          insertAt,
          {
            id: options?.id,
            name: options?.name ?? `${src.name} copy`,
            visible: src.visible,
            opacity: src.opacity,
            blendMode: src.blendMode,
          },
          {
            ...options,
            initSurface: src.surface,
            label: options?.label ?? `duplicate layer / ${src.name}`,
            actionKind: options?.actionKind ?? 'layer',
          }
        );
      },

      remove(layerId: string, options?: LayerRemoveOptions): string | undefined {
        const st = self.currentState();
        if (!options?.allowEmpty && st.layers.length <= 1) return undefined;
        const idx = st.layers.findIndex((l) => l.id === layerId);
        if (idx < 0) return undefined;

        const removed = st.layers[idx];
        const nextLayers = st.layers.filter((l) => l.id !== layerId);
        if (!options?.preserveActive && self.activeLayerId === layerId) {
          const nextIdx = idx === 0 ? 0 : idx - 1;
          self.activeLayerId = nextLayers[nextIdx]?.id ?? nextLayers[0]?.id ?? '';
        }
        self.selectedLayerIds.delete(layerId);

        return self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: `remove layer / ${removed.name}`,
            actionKind: 'layer',
          },
          { layersChanged: true }
        );
      },

      reorder(afterOrder: readonly string[], options?: HistoryCommitOptions): string | undefined {
        const st = self.currentState();
        const byId = new Map(st.layers.map((l) => [l.id, l]));
        const seen = new Set<string>();
        const nextLayers: Layer[] = [];
        for (const id of afterOrder) {
          if (seen.has(id)) return undefined;
          const layer = byId.get(id);
          if (!layer) return undefined;
          seen.add(id);
          nextLayers.push(layer);
        }
        if (nextLayers.length !== st.layers.length) return undefined;
        if (nextLayers.every((l, i) => l.id === st.layers[i].id)) return undefined;

        return self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: 'reorder layer',
            actionKind: 'layer',
            mayDropChunks: false,
          },
          { layersChanged: true }
        );
      },

      moveToIndex(layerId: string, insertIndex: number, options?: HistoryCommitOptions & { activate?: boolean }): string | undefined {
        const st = self.currentState();
        const currentIdx = st.layers.findIndex((l) => l.id === layerId);
        if (currentIdx < 0) return undefined;
        const target = st.layers[currentIdx];
        const without = st.layers.filter((l) => l.id !== layerId);
        const clamped = Math.max(0, Math.min(insertIndex, without.length));
        without.splice(clamped, 0, target);
        if (without.every((l, i) => l.id === st.layers[i].id)) return undefined;

        if (options?.activate !== false) {
          self.activeLayerId = target.id;
        }

        return self.applyStateChange(
          { ...st, layers: without },
          options,
          {
            label: `move layer / ${target.name}`,
            actionKind: 'layer',
            mayDropChunks: false,
          },
          { layersChanged: true }
        );
      },

      setProps(
        layerId: string,
        patch: Partial<Pick<Layer, 'name' | 'visible' | 'opacity' | 'blendMode'>>,
        options?: HistoryCommitOptions
      ): string | undefined {
        const st = self.currentState();
        const idx = st.layers.findIndex((l) => l.id === layerId);
        if (idx < 0) return undefined;
        const prev = st.layers[idx];
        const next: Layer = {
          ...prev,
          name: patch.name !== undefined ? patch.name : prev.name,
          visible: patch.visible !== undefined ? patch.visible : prev.visible,
          opacity: patch.opacity !== undefined ? Math.max(0, Math.min(1, patch.opacity)) : prev.opacity,
          blendMode: patch.blendMode !== undefined ? patch.blendMode : prev.blendMode,
        };
        if (prev.name === next.name && prev.visible === next.visible && prev.opacity === next.opacity && prev.blendMode === next.blendMode) {
          return undefined;
        }

        const nextLayers = st.layers.map((l, i) => (i === idx ? next : l));
        return self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: `${prev.name} / props change`,
            actionKind: 'layer',
            mayDropChunks: false,
          },
          { layersChanged: true }
        );
      },

      readRgba(layerId: string): Uint8ClampedArray {
        const st = self.currentState();
        const layer = st.layers.find((l) => l.id === layerId);
        if (!layer) {
          throw new Error(`ProjectSession.layers.readRgba: layer not found "${layerId}"`);
        }
        return self.tileStore.materializeRgba(layer.surface, st.canvasSize);
      },

      readPixel(layerId: string, x: number, y: number): RGBA | undefined {
        const st = self.currentState();
        const layer = st.layers.find((l) => l.id === layerId);
        if (!layer) return undefined;
        const px = Math.floor(x);
        const py = Math.floor(y);
        if (px < 0 || py < 0 || px >= st.canvasSize.width || py >= st.canvasSize.height) return undefined;
        return self.tileStore.readPixel(layer.surface, st.canvasSize, px, py);
      },

      renderThumbnailRgba(layerId: string, thumbSize: Size2D): { rgba: Uint8ClampedArray; width: number; height: number } | undefined {
        const st = self.currentState();
        const layer = st.layers.find((l) => l.id === layerId);
        if (!layer || thumbSize.width <= 0 || thumbSize.height <= 0) return undefined;
        const width = Math.max(1, Math.round(thumbSize.width));
        const height = Math.max(1, Math.round(thumbSize.height));
        const full = self.tileStore.materializeRgba(layer.surface, st.canvasSize);
        const rgba = renderThumbnailCpu(full, st.canvasSize, { width, height });
        return { rgba, width, height };
      },

      replaceRgba(layerId: string, rgbaTopDown: RawPixelData, options?: LayerReplaceRgbaOptions): string | undefined {
        const st = self.currentState();
        const idx = st.layers.findIndex((l) => l.id === layerId);
        if (idx < 0) return undefined;
        const baseSurface = st.layers[idx].surface;
        const nextSurface = options?.dirtyRect
          ? self.tileStore.patchSurfaceRgba(baseSurface, rgbaTopDown, st.canvasSize, options.dirtyRect)
          : options?.beforeRgba
            ? self.tileStore.patchSurfaceFromDiff(baseSurface, options.beforeRgba, rgbaTopDown, st.canvasSize)
            : self.tileStore.tileizeRgba(rgbaTopDown, st.canvasSize);

        const nextLayers = st.layers.map((l, i) => (i === idx ? { ...l, surface: nextSurface } : l));
        return self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: 'edit layer',
            actionKind: 'layer',
          },
          { layersChanged: true }
        );
      },

      applyPatch(patch: LayerPatch, options?: LayerApplyPatchesOptions): string | undefined {
        return this.applyPatches([patch], options);
      },

      applyPatches(patches: Iterable<LayerPatch>, options?: LayerApplyPatchesOptions): string | undefined {
        const st = self.currentState();
        const patchMap = new Map<string, LayerPatch>();
        for (const p of patches) {
          patchMap.set(p.layerId, p);
        }

        let layersMutated = false;
        const nextLayers = st.layers.map((layer) => {
          const patch = patchMap.get(layer.id);
          if (!patch || patch.tiles.size === 0) return layer;
          const nextSurface = self.tileStore.applyTilePatch(layer.surface, patch.tiles);
          if (nextSurface === layer.surface) return layer;
          layersMutated = true;
          return { ...layer, surface: nextSurface };
        });

        let nextSelection = st.selection;
        let selectionMutated = false;
        if (options?.selectionMask !== undefined) {
          const nextMask = options.selectionMask;
          if (nextMask && nextMask.length === st.canvasSize.width * st.canvasSize.height && hasMaskPixels(nextMask)) {
            const tiled = self.tileStore.tileizeR8(nextMask, st.canvasSize, { normalizeTo255: true });
            nextSelection = tiled.tiles.size > 0 ? tiled : null;
          } else {
            nextSelection = null;
          }
          selectionMutated = nextSelection !== st.selection;
        }

        let nextImages = st.images;
        let imagesMutated = false;
        if (options?.removeImageIds && options.removeImageIds.length > 0) {
          const removeSet = new Set(options.removeImageIds);
          const filtered = st.images.filter((img) => !removeSet.has(img.id));
          if (filtered.length !== st.images.length) {
            nextImages = filtered;
            imagesMutated = true;
            if (self.selectedImageId && removeSet.has(self.selectedImageId)) {
              self.selectedImageId = undefined;
            }
          }
        }

        if (!layersMutated && !selectionMutated && !imagesMutated) {
          return undefined;
        }

        return self.applyStateChange(
          {
            ...st,
            layers: layersMutated ? nextLayers : st.layers,
            selection: nextSelection,
            images: nextImages,
          },
          options,
          {
            label: 'edit layer',
            actionKind: 'layer',
          },
          {
            layersChanged: layersMutated,
            selectionChanged: selectionMutated,
            imagesChanged: imagesMutated,
          }
        );
      },

      clear(layerId: string, options?: HistoryCommitOptions): string | undefined {
        const st = self.currentState();
        const idx = st.layers.findIndex((l) => l.id === layerId);
        if (idx < 0) return undefined;
        const target = st.layers[idx];
        const nextLayers = st.layers.map((l, i) => (i === idx ? { ...l, surface: createEmptySurface('rgba8') } : l));
        return self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: `clear / ${target.name}`,
            actionKind: 'clear',
          },
          { layersChanged: true }
        );
      },

      clearAll(options?: HistoryCommitOptions): string | undefined {
        const st = self.currentState();
        const nextLayers = st.layers.map((l) => ({ ...l, surface: createEmptySurface('rgba8') }));
        return self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: 'reset all layers',
            actionKind: 'clear',
            defaultRegister: false,
          },
          { layersChanged: true }
        );
      },

      mergeDown(originId: string, targetId?: string, options?: HistoryCommitOptions): string | undefined {
        const st = self.currentState();
        const originIdx = st.layers.findIndex((l) => l.id === originId);
        if (originIdx < 0) return undefined;
        const resolvedTargetId = targetId ?? st.layers[originIdx + 1]?.id;
        if (!resolvedTargetId || resolvedTargetId === originId) return undefined;
        const targetIdx = st.layers.findIndex((l) => l.id === resolvedTargetId);
        if (targetIdx < 0) return undefined;

        const origin = st.layers[originIdx];
        const target = st.layers[targetIdx];
        const mergedRgba = composeSceneCpu(
          {
            canvasSize: st.canvasSize,
            background: transparent,
            layers: [
              { ...origin, visible: true },
              { ...target, visible: true },
            ],
          },
          self.tileStore
        );
        const mergedSurface = self.tileStore.tileizeRgba(mergedRgba, st.canvasSize);

        const nextLayers = st.layers
          .filter((l) => l.id !== originId)
          .map((l) =>
            l.id === resolvedTargetId
              ? {
                  ...l,
                  blendMode: BlendMode.normal,
                  opacity: 1,
                  surface: mergedSurface,
                }
              : l
          );

        if (self.activeLayerId === originId) {
          self.activeLayerId = resolvedTargetId;
        }
        self.selectedLayerIds.delete(originId);

        return self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: `merge / ${origin.name} > ${target.name}`,
            actionKind: 'merge',
          },
          { layersChanged: true }
        );
      },

      flip(
        layerIds: readonly string[],
        options: HistoryCommitOptions & { flipX?: boolean; flipY?: boolean; layerPatches?: readonly LayerPatch[] }
      ): string | undefined {
        if (!options.flipX && !options.flipY) return undefined;
        const st = self.currentState();
        const targetSet = new Set(layerIds);
        const patchByLayer = new Map<string, LayerPatch>();
        if (options.layerPatches) {
          for (const p of options.layerPatches) patchByLayer.set(p.layerId, p);
        }

        let changed = false;
        const nextLayers = st.layers.map((layer) => {
          if (!targetSet.has(layer.id)) return layer;
          changed = true;
          const patch =
            patchByLayer.get(layer.id) ??
            applyEffectCpu(layer.id, layer.surface, st.canvasSize, self.tileStore, {
              kind: 'flip',
              flipX: options.flipX,
              flipY: options.flipY,
            });
          return {
            ...layer,
            surface: self.tileStore.applyTilePatch(layer.surface, patch.tiles),
          };
        });
        if (!changed) return undefined;

        return self.applyStateChange(
          { ...st, layers: nextLayers },
          options,
          {
            label: 'fx / flip',
            actionKind: 'effect',
          },
          { layersChanged: true }
        );
      },
    };
  }

  private createSelectionHandle(): ProjectSelectionHandle {
    const self = this;
    return {
      get hasSelection(): boolean {
        const sel = self.currentState().selection;
        return sel !== null && sel.tiles.size > 0;
      },

      getSurface(): SparseTileSurface | null {
        return self.currentState().selection;
      },

      getBinaryMask(): Uint8Array | undefined {
        const st = self.currentState();
        if (!st.selection || st.selection.tiles.size === 0) return undefined;
        return self.tileStore.materializeR8(st.selection, st.canvasSize, true);
      },

      getBounds(): Rect2D | undefined {
        const st = self.currentState();
        const sel = st.selection;
        if (!sel || sel.tiles.size === 0) return undefined;
        const { width, height } = st.canvasSize;

        let minX = width;
        let minY = height;
        let maxX = -1;
        let maxY = -1;

        for (const [key, tileId] of sel.tiles.entries()) {
          const raw = self.tileStore.getRawTile(tileId);
          if (!raw) continue;
          const { tx, ty } = parseTileKey(key);
          const ox = tx * TILE_SIZE;
          const oy = ty * TILE_SIZE;
          const validW = Math.min(TILE_SIZE, width - ox);
          const validH = Math.min(TILE_SIZE, height - oy);

          for (let ly = 0; ly < validH; ly++) {
            const rowOff = ly * TILE_SIZE;
            const gy = oy + ly;
            for (let lx = 0; lx < validW; lx++) {
              if (raw[rowOff + lx] !== 0) {
                const gx = ox + lx;
                if (gx < minX) minX = gx;
                if (gy < minY) minY = gy;
                if (gx > maxX) maxX = gx;
                if (gy > maxY) maxY = gy;
              }
            }
          }
        }

        if (maxX < minX || maxY < minY) return undefined;
        return {
          x: minX,
          y: minY,
          width: maxX - minX + 1,
          height: maxY - minY + 1,
        };
      },

      set(mask: Uint8Array | null | undefined, options?: HistoryCommitOptions): string | undefined {
        const st = self.currentState();
        let nextSelection: SparseTileSurface | null = null;
        if (mask && mask.length === st.canvasSize.width * st.canvasSize.height && hasMaskPixels(mask)) {
          const tiled = self.tileStore.tileizeR8(mask, st.canvasSize, { normalizeTo255: true });
          if (tiled.tiles.size > 0) nextSelection = tiled;
        }
        if (st.selection === null && nextSelection === null) {
          return undefined;
        }

        return self.applyStateChange(
          { ...st, selection: nextSelection },
          options,
          {
            label: nextSelection ? 'selection change' : 'clear selection',
            actionKind: 'selection',
          },
          { selectionChanged: true }
        );
      },

      clear(options?: HistoryCommitOptions): string | undefined {
        return this.set(null, {
          ...options,
          label: options?.label ?? 'clear selection',
        });
      },

      invert(options?: HistoryCommitOptions): string | undefined {
        const st = self.currentState();
        const current = this.getBinaryMask();
        const next = current ? invertBinaryMask(current) : new Uint8Array(st.canvasSize.width * st.canvasSize.height).fill(1);
        return this.set(hasMaskPixels(next) ? next : null, {
          ...options,
          label: options?.label ?? 'invert selection',
        });
      },

      deletePixels(
        layerIds?: string | readonly string[],
        options?: HistoryCommitOptions & { mask?: Uint8Array; clearSelection?: boolean }
      ): string | undefined {
        const st = self.currentState();
        const mask = options?.mask ?? this.getBinaryMask();
        if (!mask || mask.length !== st.canvasSize.width * st.canvasSize.height) return undefined;

        const targetIds =
          typeof layerIds === 'string' ? [layerIds] : Array.isArray(layerIds) ? layerIds : self.activeLayerId ? [self.activeLayerId] : [];
        if (targetIds.length === 0) return undefined;

        const targetSet = new Set(targetIds);
        let mutated = false;
        const nextLayers = st.layers.map((layer) => {
          if (!targetSet.has(layer.id)) return layer;
          const nextSurface = self.tileStore.deleteSelectionInSurface(layer.surface, mask, st.canvasSize);
          if (nextSurface !== layer.surface) mutated = true;
          return { ...layer, surface: nextSurface };
        });

        const clearSel = Boolean(options?.clearSelection) && st.selection !== null;
        if (!mutated && !clearSel) return undefined;

        return self.applyStateChange(
          {
            ...st,
            layers: mutated ? nextLayers : st.layers,
            selection: options?.clearSelection ? null : st.selection,
          },
          options,
          {
            label: 'delete selection',
            actionKind: 'selection',
          },
          {
            layersChanged: mutated,
            selectionChanged: clearSel,
          }
        );
      },
    };
  }

  private createImagesHandle(): ProjectImagesHandle {
    const self = this;
    return {
      get items(): readonly ImageItem[] {
        return self.currentState().images;
      },
      get selectedId(): string | undefined {
        return self.selectedImageId;
      },

      get(imageId: string): ImageItem | undefined {
        return self.currentState().images.find((e) => e.id === imageId);
      },

      getBytes(imageId: string): { bytes: Uint8Array; mimeType: ImageMimeType } | undefined {
        const item = this.get(imageId);
        if (!item) return undefined;
        const bytes = self.tileStore.getBlobBytes(item.blobId);
        if (!bytes) return undefined;
        return { bytes, mimeType: item.mimeType };
      },

      setSelected(imageId: string | undefined): void {
        if (self.selectedImageId === imageId) return;
        if (imageId && !this.get(imageId)) return;
        self.selectedImageId = imageId;
        self.emit({ kind: 'ui', markDirty: false });
      },

      add(input: ImageAddInput, options?: ImageAddOptions): { item: ImageItem; revisionId: string } {
        const st = self.currentState();
        const blobId = self.tileStore.registerBlob(input.bytes, 'raw');
        const item: ImageItem = {
          id: input.id ?? generateUuid(),
          name: input.name,
          blobId,
          mimeType: input.mimeType,
          base: { width: input.base.width, height: input.base.height },
          transform: { ...input.transform },
          opacity: input.opacity ?? 1,
          visible: input.visible ?? true,
        };

        const filtered = st.images.filter((e) => e.id !== item.id);
        const insertAt = options?.index !== undefined ? Math.max(0, Math.min(options.index, filtered.length)) : filtered.length;
        filtered.splice(insertAt, 0, item);

        let nextLayers = st.layers;
        let layersChanged = false;
        if (options?.clearLayerSelectionPixels) {
          const { layerId, mask } = options.clearLayerSelectionPixels;
          const idx = st.layers.findIndex((l) => l.id === layerId);
          if (idx >= 0 && mask.length === st.canvasSize.width * st.canvasSize.height) {
            const nextSurface = self.tileStore.deleteSelectionInSurface(st.layers[idx].surface, mask, st.canvasSize);
            if (nextSurface !== st.layers[idx].surface) {
              nextLayers = st.layers.map((l, i) => (i === idx ? { ...l, surface: nextSurface } : l));
              layersChanged = true;
            }
          }
        }

        const clearSelection = Boolean(options?.clearSelection);
        const nextSelection = clearSelection ? null : st.selection;

        if (options?.select !== false) {
          self.selectedImageId = item.id;
        }

        const revisionId = self.applyStateChange(
          {
            ...st,
            layers: nextLayers,
            images: filtered,
            selection: nextSelection,
          },
          options,
          {
            label: `add image / ${item.name ?? item.id}`,
            actionKind: 'image',
          },
          {
            imagesChanged: true,
            layersChanged,
            selectionChanged: clearSelection && st.selection !== null,
          }
        );

        return { item, revisionId };
      },

      update(
        imageId: string,
        patch: Partial<Pick<ImageItem, 'name' | 'base' | 'transform' | 'opacity' | 'visible'>>,
        options?: HistoryCommitOptions
      ): string | undefined {
        const st = self.currentState();
        const idx = st.images.findIndex((e) => e.id === imageId);
        if (idx < 0) return undefined;
        const prev = st.images[idx];
        const next: ImageItem = {
          ...prev,
          name: patch.name !== undefined ? patch.name : prev.name,
          base: patch.base ? { width: patch.base.width, height: patch.base.height } : prev.base,
          transform: patch.transform ? { ...patch.transform } : prev.transform,
          opacity: patch.opacity !== undefined ? Math.max(0, Math.min(1, patch.opacity)) : prev.opacity,
          visible: patch.visible !== undefined ? patch.visible : prev.visible,
        };

        if (
          prev.name === next.name &&
          prev.base.width === next.base.width &&
          prev.base.height === next.base.height &&
          prev.transform.x === next.transform.x &&
          prev.transform.y === next.transform.y &&
          prev.transform.scaleX === next.transform.scaleX &&
          prev.transform.scaleY === next.transform.scaleY &&
          prev.transform.rotation === next.transform.rotation &&
          prev.transform.flipX === next.transform.flipX &&
          prev.transform.flipY === next.transform.flipY &&
          prev.opacity === next.opacity &&
          prev.visible === next.visible
        ) {
          return undefined;
        }

        const nextImages = st.images.map((e, i) => (i === idx ? next : e));
        return self.applyStateChange(
          { ...st, images: nextImages },
          options,
          {
            label: `update image / ${next.name ?? next.id}`,
            actionKind: 'image',
            mayDropChunks: false,
          },
          { imagesChanged: true }
        );
      },

      remove(imageId: string, options?: HistoryCommitOptions): string | undefined {
        const st = self.currentState();
        const idx = st.images.findIndex((e) => e.id === imageId);
        if (idx < 0) return undefined;
        const removed = st.images[idx];
        const nextImages = st.images.filter((e) => e.id !== imageId);
        if (self.selectedImageId === imageId) {
          self.selectedImageId = nextImages[Math.max(0, idx - 1)]?.id;
        }

        return self.applyStateChange(
          { ...st, images: nextImages },
          options,
          {
            label: `remove image / ${removed.name ?? removed.id}`,
            actionKind: 'image',
          },
          { imagesChanged: true }
        );
      },
    };
  }

  private createSnapshotsHandle(): ProjectSnapshotsHandle {
    const self = this;
    return {
      get list(): readonly NamedSnapshot[] {
        return self.snapshotList;
      },

      get(snapshotId: string): NamedSnapshot | undefined {
        return self.snapshotList.find((s) => s.id === snapshotId);
      },

      create(options?: SnapshotCreateOptions): NamedSnapshot {
        const st = self.currentState();
        const now = new Date();
        let thumbnail: NamedSnapshot['thumbnail'];
        if (options?.thumbnailRgba && options.thumbnailSize && options.thumbnailSize.width > 0 && options.thumbnailSize.height > 0) {
          const blobId = self.tileStore.registerBlob(toUint8Array(options.thumbnailRgba), 'deflate');
          thumbnail = {
            blobId,
            width: options.thumbnailSize.width,
            height: options.thumbnailSize.height,
          };
        }

        const snap: NamedSnapshot = {
          id: options?.id ?? `snap_${generateUuid()}`,
          name: options?.name ?? `${now.toLocaleDateString()} ${now.toLocaleTimeString()}`,
          description: options?.description,
          createdAt: Date.now(),
          canvasSize: { width: st.canvasSize.width, height: st.canvasSize.height },
          background: cloneRgba(st.background),
          layers: st.layers,
          selection: st.selection,
          images: st.images,
          thumbnail,
        };

        self.snapshotList = [...self.snapshotList, snap];
        self.emit({ kind: 'snapshot', markDirty: true, snapshotsChanged: true });
        return snap;
      },

      addRecord(snapshot: NamedSnapshot): void {
        self.snapshotList = [...self.snapshotList, snapshot];
        self.emit({ kind: 'snapshot', markDirty: true, snapshotsChanged: true });
      },

      overwriteByName(name: string, snapshot: NamedSnapshot): void {
        const exists = self.snapshotList.some((s) => s.name === name);
        self.snapshotList = exists ? self.snapshotList.map((s) => (s.name === name ? snapshot : s)) : [...self.snapshotList, snapshot];
        self.collectGarbage();
        self.emit({ kind: 'snapshot', markDirty: true, snapshotsChanged: true });
      },

      restore(snapshotId: string, options?: SnapshotRestoreOptions): string | undefined {
        const snap = this.get(snapshotId);
        if (!snap) return undefined;

        if (options?.backup) {
          const now = new Date();
          this.create({
            name: `backup: ${now.toLocaleDateString()}-${now.toLocaleTimeString()}`,
            thumbnailRgba: options.backupThumbnail?.rgba,
            thumbnailSize: options.backupThumbnail?.size,
          });
        }

        const targetState: V3ProjectState = {
          canvasSize: { width: snap.canvasSize.width, height: snap.canvasSize.height },
          background: cloneRgba(snap.background),
          layers: snap.layers,
          selection: snap.selection,
          images: snap.images,
        };

        return self.applyStateChange(
          targetState,
          options,
          {
            label: `restore snapshot / ${snap.name}`,
            actionKind: 'snapshot',
          },
          {
            layersChanged: true,
            selectionChanged: true,
            imagesChanged: true,
            canvasSizeChanged: true,
            backgroundChanged: true,
          }
        );
      },

      delete(snapshotId: string): boolean {
        const before = self.snapshotList.length;
        self.snapshotList = self.snapshotList.filter((s) => s.id !== snapshotId);
        if (self.snapshotList.length === before) return false;
        self.collectGarbage();
        self.emit({ kind: 'snapshot', markDirty: true, snapshotsChanged: true });
        return true;
      },

      getThumbnailRgba(snapshotOrId: NamedSnapshot | string): { rgba: Uint8ClampedArray; width: number; height: number } | undefined {
        const snap = typeof snapshotOrId === 'string' ? this.get(snapshotOrId) : snapshotOrId;
        if (!snap?.thumbnail) return undefined;
        const rawBytes = self.tileStore.getBlobBytes(snap.thumbnail.blobId);
        if (!rawBytes) return undefined;
        const expected = snap.thumbnail.width * snap.thumbnail.height * 4;
        try {
          const decoded = rawBytes.byteLength === expected ? rawBytes : gzipInflate(rawBytes);
          if (decoded.byteLength < expected) return undefined;
          return {
            rgba: toUint8ClampedArray(decoded.subarray(0, expected)),
            width: snap.thumbnail.width,
            height: snap.thumbnail.height,
          };
        } catch {
          return undefined;
        }
      },
    };
  }

  private createHistoryHandle(): ProjectHistoryHandle {
    const self = this;
    return {
      get timeline(): readonly HistoryRevision[] {
        return self.timeline.map(toPublicRevision);
      },
      get cursor(): number {
        return self.cursor;
      },
      get current(): HistoryRevision {
        return toPublicRevision(self.timeline[self.cursor]);
      },
      get currentId(): string {
        return self.timeline[self.cursor].id;
      },
      get canUndo(): boolean {
        return self.cursor > 0;
      },
      get canRedo(): boolean {
        return self.cursor < self.timeline.length - 1;
      },

      getUndoRevisions(): HistoryRevision[] {
        return self.timeline.slice(1, self.cursor + 1).map(toPublicRevision);
      },

      getRedoRevisions(): HistoryRevision[] {
        return self.timeline
          .slice(self.cursor + 1)
          .reverse()
          .map(toPublicRevision);
      },

      undo(): boolean {
        if (!this.canUndo) return false;
        return this.jumpTo(self.cursor - 1);
      },

      redo(): boolean {
        if (!this.canRedo) return false;
        return this.jumpTo(self.cursor + 1);
      },

      jumpTo(targetIndex: number): boolean {
        if (!Number.isInteger(targetIndex) || targetIndex < 0 || targetIndex >= self.timeline.length) return false;
        if (targetIndex === self.cursor) return false;

        const prevCursor = self.cursor;
        const fromRev = self.timeline[prevCursor];
        const kind: 'undo' | 'redo' = targetIndex < prevCursor ? 'undo' : 'redo';

        if (self.paletteApplier) {
          const step = targetIndex > prevCursor ? 1 : -1;
          const paletteUpdates = new Map<string, RGBA>();
          for (let i = prevCursor; i !== targetIndex; i += step) {
            const curRev = self.timeline[i];
            const nextRev = self.timeline[i + step];
            if (curRev.paletteState && nextRev.paletteState) {
              for (const [palette, toColor] of Object.entries(nextRev.paletteState.palettes)) {
                const fromColor = curRev.paletteState.palettes[palette];
                if (!rgbaEqual(fromColor, toColor)) {
                  paletteUpdates.set(palette, cloneRgba(toColor));
                }
              }
            }
          }
          if (paletteUpdates.size > 0) {
            self.paletteApplier(Array.from(paletteUpdates.entries()).map(([palette, color]) => ({ palette, color })));
          }
        }

        self.cursor = targetIndex;
        const toRev = self.timeline[self.cursor];
        self.ensureValidCursorRefs(toRev.state);
        self.emit({
          kind,
          markDirty: true,
          historyChanged: true,
          layersChanged: fromRev.state.layers !== toRev.state.layers || !rgbaEqual(fromRev.state.background, toRev.state.background),
          selectionChanged: fromRev.state.selection !== toRev.state.selection,
          imagesChanged: fromRev.state.images !== toRev.state.images,
          canvasSizeChanged:
            fromRev.state.canvasSize.width !== toRev.state.canvasSize.width || fromRev.state.canvasSize.height !== toRev.state.canvasSize.height,
          backgroundChanged: !rgbaEqual(fromRev.state.background, toRev.state.background),
        });
        return true;
      },

      discardCurrentRevision(revisionId: string): boolean {
        if (self.cursor <= 0) return false;
        const cur = self.timeline[self.cursor];
        if (cur.id !== revisionId) return false;

        const prevRev = self.timeline[self.cursor - 1];
        if (self.paletteApplier && cur.paletteState && prevRev.paletteState) {
          const paletteUpdates: Array<{ palette: string; color: RGBA }> = [];
          for (const [palette, toColor] of Object.entries(prevRev.paletteState.palettes)) {
            const fromColor = cur.paletteState.palettes[palette];
            if (!rgbaEqual(fromColor, toColor)) {
              paletteUpdates.push({ palette, color: cloneRgba(toColor) });
            }
          }
          if (paletteUpdates.length > 0) {
            self.paletteApplier(paletteUpdates);
          }
        }

        self.timeline = self.timeline.slice(0, self.cursor);
        self.cursor = self.timeline.length - 1;
        self.ensureValidCursorRefs(prevRev.state);
        self.collectGarbage();
        self.emit({
          kind: 'undo',
          markDirty: false,
          historyChanged: true,
          layersChanged: cur.state.layers !== prevRev.state.layers || !rgbaEqual(cur.state.background, prevRev.state.background),
          selectionChanged: cur.state.selection !== prevRev.state.selection,
          imagesChanged: cur.state.images !== prevRev.state.images,
          canvasSizeChanged:
            cur.state.canvasSize.width !== prevRev.state.canvasSize.width || cur.state.canvasSize.height !== prevRev.state.canvasSize.height,
          backgroundChanged: !rgbaEqual(cur.state.background, prevRev.state.background),
        });
        return true;
      },

      clear(): void {
        const cur = self.timeline[self.cursor];
        self.timeline = [{ ...cur, id: `rev_${generateUuid()}`, label: 'Initial', actionKind: 'init' }];
        self.cursor = 0;
        self.collectGarbage();
        self.emit({ kind: 'historyClear', markDirty: false, historyChanged: true });
      },

      recordColorChange(params: ColorChangeRecordParams): string | undefined {
        if (rgbaEqual(params.oldColor, params.newColor)) return undefined;

        const afterPalettes: Record<string, RGBA> = {};
        for (const [k, v] of Object.entries(params.currentPalettes)) {
          afterPalettes[k] = cloneRgba(v);
        }
        afterPalettes[params.palette] = cloneRgba(params.newColor);
        const afterSnap: PaletteSnapshot = {
          currentPalette: params.currentPaletteName,
          palettes: afterPalettes,
        };

        const cur = self.timeline[self.cursor];
        if (!params.replaceRevisionId || cur.id !== params.replaceRevisionId) {
          const beforePalettes: Record<string, RGBA> = {};
          for (const [k, v] of Object.entries(params.currentPalettes)) {
            beforePalettes[k] = cloneRgba(v);
          }
          beforePalettes[params.palette] = cloneRgba(params.oldColor);
          self.timeline[self.cursor] = {
            ...cur,
            paletteState: {
              currentPalette: params.currentPaletteName,
              palettes: beforePalettes,
            },
          };
        }

        return self.applyStateChange(
          self.currentState(),
          {
            register: true,
            label: params.label ?? `${params.palette} color change`,
            actionKind: 'color',
            replaceRevisionId: params.replaceRevisionId,
            paletteState: afterSnap,
          },
          {
            label: `${params.palette} color change`,
            actionKind: 'color',
            mayDropChunks: false,
          }
        );
      },

      setPaletteApplier(fn: PaletteChangeApplier | undefined): void {
        self.paletteApplier = fn;
      },

      setMaxHistoryGetter(fn: () => number): void {
        self.maxHistoryGetter = fn;
      },
    };
  }

  private createIOHandle(): ProjectIOHandle {
    const self = this;
    return {
      get sledgeVersion(): string {
        return self.sledgeVer;
      },
      get lastSavedAt(): number | undefined {
        return self.savedAt;
      },

      setSledgeVersion(version: string): void {
        self.sledgeVer = version;
      },

      setLastSavedAt(timestamp: number | undefined): void {
        if (self.savedAt === timestamp) return;
        self.savedAt = timestamp;
        self.emit({ kind: 'ui', markDirty: false });
      },

      resetEmpty(canvasSize: Size2D = { width: 1024, height: 1024 }, options?: { background?: RGBA }): void {
        const state = createEmptyProjectState(canvasSize, options?.background);
        self.timeline = [createInitialRevision(state, 'New Project')];
        self.cursor = 0;
        self.snapshotList = [];
        self.sledgeVer = '0.0.0';
        self.savedAt = undefined;
        self.activeLayerId = '';
        self.layerSelectionEnabled = false;
        self.selectedLayerIds = new Set<string>();
        self.selectedImageId = undefined;
        self.collectGarbage();
        self.emit({
          kind: 'load',
          markDirty: false,
          layersChanged: true,
          selectionChanged: true,
          historyChanged: true,
          snapshotsChanged: true,
          imagesChanged: true,
          canvasSizeChanged: true,
          backgroundChanged: true,
        });
      },

      initNew(canvasSize: Size2D, options?: InitNewProjectOptions): void {
        const firstLayer: Layer = {
          id: generateUuid(),
          name: options?.initialLayerName ?? 'layer 1',
          kind: 'raster',
          visible: true,
          opacity: 1,
          blendMode: BlendMode.normal,
          surface: createEmptySurface('rgba8'),
        };
        const state: V3ProjectState = {
          canvasSize: { width: canvasSize.width, height: canvasSize.height },
          background: options?.background ? cloneRgba(options.background) : [0, 0, 0, 0],
          layers: [firstLayer],
          selection: null,
          images: [],
        };
        self.timeline = [createInitialRevision(state, 'New Project')];
        self.cursor = 0;
        self.snapshotList = [];
        self.sledgeVer = options?.sledgeVersion ?? '0.0.0';
        self.savedAt = undefined;
        self.activeLayerId = firstLayer.id;
        self.layerSelectionEnabled = false;
        self.selectedLayerIds = new Set<string>();
        self.selectedImageId = undefined;
        self.collectGarbage();
        self.emit({
          kind: 'load',
          markDirty: false,
          layersChanged: true,
          selectionChanged: true,
          historyChanged: true,
          snapshotsChanged: true,
          imagesChanged: true,
          canvasSizeChanged: true,
          backgroundChanged: true,
        });
      },

      resetWithLayers(layers: readonly ResetLayerInit[], canvasSize: Size2D, options?: { background?: RGBA; sledgeVersion?: string }): void {
        const seenIds = new Set<string>();
        const builtLayers: Layer[] = layers.map((l) => {
          const id = l.id ?? generateUuid();
          if (seenIds.has(id)) {
            throw new Error(`ProjectSession.io.resetWithLayers: duplicate layer id "${id}"`);
          }
          seenIds.add(id);

          let surface: SparseTileSurface;
          if (l.surface) {
            for (const tileId of l.surface.tiles.values()) {
              if (!self.tileStore.hasTile(tileId)) {
                throw new Error(`ProjectSession.io.resetWithLayers: surface references missing tile "${tileId}"`);
              }
            }
            surface = l.surface;
          } else if (l.rgba) {
            surface = self.tileStore.tileizeRgba(l.rgba, canvasSize);
          } else {
            surface = createEmptySurface('rgba8');
          }

          return {
            id,
            name: l.name,
            kind: 'raster',
            visible: l.visible ?? true,
            opacity: clamp01(l.opacity ?? 1),
            blendMode: l.blendMode ?? BlendMode.normal,
            surface,
          };
        });

        const state: V3ProjectState = {
          canvasSize: { width: canvasSize.width, height: canvasSize.height },
          background: options?.background ? cloneRgba(options.background) : [0, 0, 0, 0],
          layers: builtLayers,
          selection: null,
          images: [],
        };
        self.timeline = [createInitialRevision(state, 'Initial')];
        self.cursor = 0;
        self.snapshotList = [];
        self.sledgeVer = options?.sledgeVersion ?? '0.0.0';
        self.savedAt = undefined;
        self.activeLayerId = builtLayers[0]?.id ?? '';
        self.layerSelectionEnabled = false;
        self.selectedLayerIds = new Set<string>();
        self.selectedImageId = undefined;
        self.collectGarbage();
        self.emit({
          kind: 'load',
          markDirty: false,
          layersChanged: true,
          selectionChanged: true,
          historyChanged: true,
          snapshotsChanged: true,
          imagesChanged: true,
          canvasSizeChanged: true,
          backgroundChanged: true,
        });
      },

      load(loaded: LoadedSledgeProject): void {
        const { document: doc, chunks } = getLoadedProjectPayload(loaded);
        for (const [id, chunk] of chunks.entries()) {
          self.tileStore.registerChunk(id, chunk);
        }

        const timeline = doc.timeline.length > 0 ? [...doc.timeline] : [createInitialRevision(createEmptyProjectState())];
        const cursor = Math.max(0, Math.min(doc.cursor, timeline.length - 1));
        const currentState = timeline[cursor].state;

        self.timeline = timeline;
        self.cursor = cursor;
        self.snapshotList = [...doc.snapshots];
        self.sledgeVer = doc.metadata.sledgeVersion;
        self.savedAt = doc.metadata.lastSavedAt;

        const validLayerIds = new Set(currentState.layers.map((l) => l.id));
        self.activeLayerId =
          doc.metadata.activeLayerId && validLayerIds.has(doc.metadata.activeLayerId)
            ? doc.metadata.activeLayerId
            : (currentState.layers[0]?.id ?? '');
        self.selectedLayerIds = new Set((doc.metadata.selectedLayerIds ?? []).filter((id) => validLayerIds.has(id)));
        self.layerSelectionEnabled = loaded.legacyHints?.selectionEnabled ?? self.selectedLayerIds.size > 0;
        self.collectGarbage();
        self.selectedImageId =
          loaded.legacyHints?.selectedImageId && currentState.images.some((img) => img.id === loaded.legacyHints?.selectedImageId)
            ? loaded.legacyHints.selectedImageId
            : undefined;

        self.collectGarbage();
        self.emit({
          kind: 'load',
          markDirty: false,
          layersChanged: true,
          selectionChanged: true,
          historyChanged: true,
          snapshotsChanged: true,
          imagesChanged: true,
          canvasSizeChanged: true,
          backgroundChanged: true,
        });
      },

      async loadBytes(bytes: Uint8Array): Promise<LoadedSledgeProject> {
        const decoded = await decodeProjectBytes(bytes);
        this.load(decoded);
        return decoded;
      },

      exportV3BytesSync(options?: ExportV3SyncOptions): Uint8Array {
        const includeSnapshots = options?.includeSnapshots !== false;
        const timelineSnapshot = [...self.timeline];
        const cursorSnapshot = self.cursor;
        const snapshotsToSave = includeSnapshots ? [...self.snapshotList] : [];
        const metadata: V3FileMetadata = {
          sledgeVersion: options?.sledgeVersion ?? self.sledgeVer,
          lastSavedAt: options?.lastSavedAt ?? Date.now(),
          activeLayerId: self.activeLayerId || undefined,
          selectedLayerIds: Array.from(self.selectedLayerIds),
        };

        const doc: V3ProjectDocument = {
          metadata,
          timeline: timelineSnapshot,
          cursor: cursorSnapshot,
          snapshots: snapshotsToSave,
        };

        const reachable = collectReachableChunkIds(doc);
        const chunks = new Map<string, V3ChunkPayload>();
        for (const id of reachable) {
          chunks.set(id, self.tileStore.exportChunk(id));
        }

        return packProjectV3(doc, chunks).bytes;
      },

      async exportV3Bytes(options?: ExportV3AsyncOptions): Promise<Uint8Array> {
        const { signal, onProgress } = options ?? {};
        checkAborted(signal);

        const includeSnapshots = options?.includeSnapshots !== false;
        const timelineSnapshot = [...self.timeline];
        const cursorSnapshot = self.cursor;
        const currentState = timelineSnapshot[cursorSnapshot]?.state ?? self.currentState();
        const snapshotsToSave = includeSnapshots ? [...self.snapshotList] : [];
        const metadata: V3FileMetadata = {
          sledgeVersion: options?.sledgeVersion ?? self.sledgeVer,
          lastSavedAt: options?.lastSavedAt ?? Date.now(),
          activeLayerId: self.activeLayerId || undefined,
          selectedLayerIds: Array.from(self.selectedLayerIds),
        };

        const currentIds = new Set<string>();
        collectReachableChunkIdsFromState(currentState, currentIds);

        const historyExtraIds = new Set<string>();
        for (const rev of timelineSnapshot) {
          collectReachableChunkIdsFromState(rev.state, historyExtraIds);
        }
        for (const id of currentIds) historyExtraIds.delete(id);

        const snapshotExtraIds = new Set<string>();
        for (const snap of snapshotsToSave) {
          collectReachableChunkIdsFromSnapshot(snap, snapshotExtraIds);
        }
        for (const id of currentIds) snapshotExtraIds.delete(id);
        for (const id of historyExtraIds) snapshotExtraIds.delete(id);

        const exportPinSet = new Set<string>([...currentIds, ...historyExtraIds, ...snapshotExtraIds]);
        self.activeExportPinSets.add(exportPinSet);

        try {
          const chunks = new Map<string, V3ChunkPayload>();

          const exportGroup = async (phase: 'layers' | 'history' | 'snapshots', ids: Set<string>): Promise<void> => {
            const list = Array.from(ids);
            onProgress?.(phase, 0, list.length);
            for (let i = 0; i < list.length; i++) {
              checkAborted(signal);
              const id = list[i];
              if (!chunks.has(id)) {
                chunks.set(id, self.tileStore.exportChunk(id));
              }
              onProgress?.(phase, i + 1, list.length);
              if ((i & 31) === 31) {
                await Promise.resolve();
              }
            }
          };

          await exportGroup('layers', currentIds);
          await exportGroup('history', historyExtraIds);
          await exportGroup('snapshots', snapshotExtraIds);

          checkAborted(signal);
          onProgress?.('pack', 0, 1);

          const doc: V3ProjectDocument = {
            metadata,
            timeline: timelineSnapshot,
            cursor: cursorSnapshot,
            snapshots: snapshotsToSave,
          };

          const packed = packProjectV3(doc, chunks);
          onProgress?.('pack', 1, 1);
          return packed.bytes;
        } finally {
          self.activeExportPinSets.delete(exportPinSet);
          self.collectGarbage();
        }
      },
    };
  }
}

function cloneRgba(c: RGBA): RGBA {
  return [c[0], c[1], c[2], c[3]];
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

function createEmptyProjectState(size: Size2D = { width: 1024, height: 1024 }, background?: RGBA): V3ProjectState {
  return {
    canvasSize: { width: size.width, height: size.height },
    background: background ? cloneRgba(background) : [0, 0, 0, 0],
    layers: [],
    selection: null,
    images: [],
  };
}

function createInitialRevision(state: V3ProjectState, label = 'Initial'): V3HistoryRevision {
  return {
    id: `rev_${generateUuid()}`,
    timestamp: Date.now(),
    label,
    actionKind: 'init',
    state,
  };
}

function toPublicRevision(rev: V3HistoryRevision): HistoryRevision {
  return {
    id: rev.id,
    timestamp: rev.timestamp,
    label: rev.label,
    actionKind: rev.actionKind,
    paletteState: rev.paletteState ? clonePaletteSnapshot(rev.paletteState) : undefined,
  };
}

function checkAborted(signal?: CancelSignal): void {
  if (!signal?.aborted) return;
  if (signal.throwIfAborted) {
    signal.throwIfAborted();
  }
  throw new Error('Operation aborted');
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}
