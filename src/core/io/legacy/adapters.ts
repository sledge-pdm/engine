import { gzipInflate } from '../../gzip';
import { toUint8Array, toUint8ClampedArray, type Size2D } from '../../types';
import { decodeWebp } from '../../webp';
import type {
  LegacyImageBlob,
  LegacyImageEntry,
  LegacyImagePoolState,
  LegacyLayer,
  LegacyLayerListState,
  LegacyProjectBase,
  LegacyProjectInfo,
  LegacyProjectV0,
  LegacyProjectV1,
  LegacyProjectV2,
  LegacySnapshotRecord,
} from './types';

export interface LegacyProjectReader {
  readonly version: 0 | 1 | 2;
  getSledgeVersion(): string;
  getCanvasSize(): Size2D;
  getLayers(): LegacyLayer[];
  getLayerListState(): LegacyLayerListState;
  getRawBufferOf(layerId: string): Promise<Uint8ClampedArray | undefined>;
  getSelectionMask(): Uint8Array | undefined;
  getProjectInfo(): LegacyProjectInfo;
  getImageEntries(): LegacyImageEntry[];
  getImageBlobOf(entryId: string): LegacyImageBlob | undefined;
  getImagePoolState(): LegacyImagePoolState;
  getSnapshots(): Promise<LegacySnapshotRecord[]>;
}

export function getLegacyProjectVersion(project: LegacyProjectBase): number {
  return project?.projectVersion === undefined ? 0 : project.projectVersion;
}

export function createLegacyReader(project: LegacyProjectBase): LegacyProjectReader {
  const version = getLegacyProjectVersion(project);
  switch (version) {
    case 0:
      return new V0Reader(project as LegacyProjectV0);
    case 1:
      return new V1Reader(project as LegacyProjectV1);
    case 2:
      return new V2Reader(project as LegacyProjectV2);
    default:
      throw new Error(`Unsupported legacy .sledge projectVersion: ${version}`);
  }
}

class V0Reader implements LegacyProjectReader {
  readonly version = 0 as const;
  private readonly project: LegacyProjectV0;

  constructor(project: LegacyProjectV0) {
    this.project = project;
  }

  getSledgeVersion(): string {
    return '0.0.12';
  }

  getCanvasSize(): Size2D {
    return {
      width: this.project.canvasStore.canvas.width,
      height: this.project.canvasStore.canvas.height,
    };
  }

  getLayers(): LegacyLayer[] {
    return (this.project.layerListStore.layers ?? []).map((l) => ({
      id: l.id,
      name: l.name,
      opacity: l.opacity,
      mode: l.mode,
      enabled: l.enabled,
    }));
  }

  getLayerListState(): LegacyLayerListState {
    return {
      activeLayerId: this.project.layerListStore.activeLayerId ?? '',
      baseLayer: {
        colorMode: this.project.layerListStore.baseLayer?.colorMode ?? 'transparent',
        customColor: this.project.layerListStore.baseLayer?.customColor,
      },
      selectionEnabled: false,
      selected: new Set<string>(),
    };
  }

  async getRawBufferOf(layerId: string): Promise<Uint8ClampedArray | undefined> {
    const buf = this.project.layerBuffers?.get(layerId);
    return buf ? toUint8ClampedArray(buf) : undefined;
  }

  getSelectionMask(): Uint8Array | undefined {
    return undefined;
  }

  getProjectInfo(): LegacyProjectInfo {
    return {
      lastSavedAt: this.project.projectStore?.lastSavedAt,
    };
  }

  getImageEntries(): LegacyImageEntry[] {
    return [];
  }

  getImageBlobOf(_entryId: string): LegacyImageBlob | undefined {
    return undefined;
  }

  getImagePoolState(): LegacyImagePoolState {
    return {
      selectedEntryId: this.project.imagePoolStore?.selectedEntryId,
      preserveAspectRatio: this.project.imagePoolStore?.preserveAspectRatio ?? true,
    };
  }

  async getSnapshots(): Promise<LegacySnapshotRecord[]> {
    return [];
  }
}

class V1Reader implements LegacyProjectReader {
  readonly version = 1 as const;
  private readonly project: LegacyProjectV1;

  constructor(project: LegacyProjectV1) {
    this.project = project;
  }

  getSledgeVersion(): string {
    return this.project.version ?? '0.1.5';
  }

  getCanvasSize(): Size2D {
    return {
      width: this.project.canvas.store.canvas.width,
      height: this.project.canvas.store.canvas.height,
    };
  }

  getLayers(): LegacyLayer[] {
    return (this.project.layers.store.layers ?? []).map((l) => ({
      id: l.id,
      name: l.name,
      opacity: l.opacity,
      mode: l.mode,
      enabled: l.enabled,
    }));
  }

  getLayerListState(): LegacyLayerListState {
    const st = this.project.layers.store;
    return {
      baseLayer: {
        colorMode: st.baseLayer?.colorMode ?? 'transparent',
        customColor: st.baseLayer?.customColor,
      },
      activeLayerId: st.activeLayerId ?? '',
      selectionEnabled: st.selectionEnabled ?? false,
      selected: st.selected ? new Set(st.selected) : new Set<string>(),
    };
  }

  async getRawBufferOf(layerId: string): Promise<Uint8ClampedArray | undefined> {
    const buffer = this.project.layers.buffers?.get(layerId);
    if (!buffer) return undefined;
    const size = this.getCanvasSize();
    return decodeWebp(buffer.webpBuffer, size.width, size.height);
  }

  getSelectionMask(): Uint8Array | undefined {
    return undefined;
  }

  getProjectInfo(): LegacyProjectInfo {
    const st = this.project.project?.store;
    return {
      lastSavedAt: st?.lastSavedAt,
    };
  }

  getImageEntries(): LegacyImageEntry[] {
    const entries = this.project.imagePool?.store?.entries;
    return Array.isArray(entries) ? entries : [];
  }

  getImageBlobOf(entryId: string): LegacyImageBlob | undefined {
    const entry = this.getImageEntries().find((e) => e.id === entryId);
    if (!entry?.webpBuffer) return undefined;
    return {
      mimeType: 'image/webp',
      rawBytes: new Uint8Array(entry.webpBuffer),
    };
  }

  getImagePoolState(): LegacyImagePoolState {
    const st = this.project.imagePool?.store;
    return {
      selectedEntryId: st?.selectedEntryId,
      preserveAspectRatio: st?.preserveAspectRatio ?? true,
    };
  }

  async getSnapshots(): Promise<LegacySnapshotRecord[]> {
    const snaps = this.project.snapshots?.store?.snapshots ?? [];
    const out: LegacySnapshotRecord[] = [];
    for (const snap of snaps) {
      let thumbnail: LegacySnapshotRecord['thumbnail'];
      if (snap.thumbnail?.webpBuffer) {
        const { webpBuffer, width, height } = snap.thumbnail;
        const decoded = await decodeWebp(webpBuffer, width, height);
        thumbnail = {
          rawRgba: toUint8Array(decoded),
          width,
          height,
        };
      }
      out.push({
        id: snap.id,
        name: snap.name,
        description: snap.description,
        createdAt: snap.createdAt,
        project: snap.snapshot,
        thumbnail,
      });
    }
    return out;
  }
}

class V2Reader implements LegacyProjectReader {
  readonly version = 2 as const;
  private readonly project: LegacyProjectV2;

  constructor(project: LegacyProjectV2) {
    this.project = project;
  }

  getSledgeVersion(): string {
    return this.project.version ?? '0.2.0';
  }

  getCanvasSize(): Size2D {
    return {
      width: this.project.canvas.size.width,
      height: this.project.canvas.size.height,
    };
  }

  getLayers(): LegacyLayer[] {
    return this.project.layers.layers ?? [];
  }

  getLayerListState(): LegacyLayerListState {
    const st = this.project.layers.state;
    return {
      baseLayer: {
        colorMode: st?.baseLayer?.colorMode ?? 'transparent',
        customColor: st?.baseLayer?.customColor,
      },
      activeLayerId: st?.activeLayerId ?? '',
      selectionEnabled: st?.selectionEnabled ?? false,
      selected: st?.selected ? new Set(st.selected) : new Set<string>(),
    };
  }

  async getRawBufferOf(layerId: string): Promise<Uint8ClampedArray | undefined> {
    const buffer = this.project.layers.buffers?.get(layerId);
    if (!buffer) return undefined;
    return toUint8ClampedArray(gzipInflate(buffer.deflatedBuffer));
  }

  getSelectionMask(): Uint8Array | undefined {
    return this.project.selection?.mask;
  }

  getProjectInfo(): LegacyProjectInfo {
    return {
      lastSavedAt: this.project.project?.lastSavedAt,
    };
  }

  getImageEntries(): LegacyImageEntry[] {
    const entries = this.project.imagePool?.entries;
    return Array.isArray(entries) ? entries : [];
  }

  getImageBlobOf(entryId: string): LegacyImageBlob | undefined {
    const img = this.project.imagePool?.images?.get(entryId);
    if (!img) return undefined;
    let rawBytes: Uint8Array;
    try {
      rawBytes = gzipInflate(img.deflatedBuffer);
    } catch {
      rawBytes = new Uint8Array(img.deflatedBuffer);
    }
    return {
      mimeType: img.mimeType,
      rawBytes,
    };
  }

  getImagePoolState(): LegacyImagePoolState {
    return {
      selectedEntryId: this.project.imagePool?.state?.selectedEntryId,
      preserveAspectRatio: this.project.imagePool?.state?.preserveAspectRatio ?? true,
    };
  }

  async getSnapshots(): Promise<LegacySnapshotRecord[]> {
    const snaps = this.project.snapshots ?? [];
    const out: LegacySnapshotRecord[] = [];
    for (const snap of snaps) {
      let thumbnail: LegacySnapshotRecord['thumbnail'];
      if (snap.thumbnail?.packedBuffer) {
        const expected = snap.thumbnail.width * snap.thumbnail.height * 4;
        let rawRgba: Uint8Array;
        if (snap.thumbnail.packedBuffer.byteLength === expected) {
          rawRgba = new Uint8Array(snap.thumbnail.packedBuffer);
        } else {
          try {
            rawRgba = gzipInflate(snap.thumbnail.packedBuffer);
          } catch {
            rawRgba = new Uint8Array(snap.thumbnail.packedBuffer);
          }
        }
        thumbnail = {
          rawRgba,
          width: snap.thumbnail.width,
          height: snap.thumbnail.height,
        };
      }
      out.push({
        id: snap.id,
        name: snap.name,
        description: snap.description,
        createdAt: snap.createdAt,
        project: snap.project ?? snap.snapshot,
        thumbnail,
      });
    }
    return out;
  }
}
