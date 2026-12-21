import type { BlendMode, ImageMimeType, ImageTransform2D, Size2D } from '../../types';

export interface LegacyProjectBase {
  version?: string;
  projectVersion?: number;
}

export interface LegacyBaseLayer {
  colorMode: 'transparent' | 'white' | 'black' | 'custom';
  customColor?: string;
}

export interface LegacyLayer {
  id: string;
  name: string;
  opacity: number;
  mode: BlendMode;
  enabled: boolean;
}

export interface LegacyLayerListState {
  baseLayer: LegacyBaseLayer;
  activeLayerId: string;
  selectionEnabled: boolean;
  selected: Set<string>;
}

export interface LegacyProjectInfo {
  lastSavedAt?: Date | string | number;
}

export interface LegacyImageEntry {
  id: string;
  base: Size2D;
  transform: ImageTransform2D;
  opacity: number;
  visible: boolean;
  descriptionName?: string;
  webpBuffer?: Uint8Array;
}

export interface LegacyImageBlob {
  mimeType: ImageMimeType;
  rawBytes: Uint8Array;
}

export interface LegacyImagePoolState {
  selectedEntryId?: string;
  preserveAspectRatio: boolean;
}

export interface LegacySnapshotRecord {
  id: string;
  name: string;
  description?: string;
  createdAt: number;
  project?: LegacyProjectBase;
  thumbnail?: {
    rawRgba: Uint8Array;
    width: number;
    height: number;
  };
}

export interface LegacyProjectV0 extends LegacyProjectBase {
  canvasStore: {
    canvas: Size2D;
  };
  projectStore?: {
    lastSavedAt?: Date;
  };
  layerListStore: {
    layers: LegacyLayer[];
    baseLayer?: LegacyBaseLayer;
    activeLayerId?: string;
  };
  imagePoolStore?: {
    selectedEntryId?: string;
    preserveAspectRatio?: boolean;
  };
  layerBuffers: Map<string, Uint8ClampedArray | Uint8Array>;
  imagePool?: Array<{
    id: string;
    base?: Size2D;
    transform?: { x?: number; y?: number; scaleX?: number; scaleY?: number };
    opacity?: number;
    visible?: boolean;
  }>;
}

export interface LegacyProjectV1 extends LegacyProjectBase {
  canvas: {
    store: {
      canvas: Size2D;
    };
  };
  layers: {
    store: {
      layers: LegacyLayer[];
      baseLayer?: LegacyBaseLayer;
      activeLayerId?: string;
      selectionEnabled?: boolean;
      selected?: Set<string>;
    };
    buffers: Map<string, { webpBuffer: Uint8Array }>;
  };
  project?: {
    store?: {
      lastSavedAt?: Date;
    };
  };
  imagePool?: {
    store?: {
      entries?: LegacyImageEntry[];
      selectedEntryId?: string;
      preserveAspectRatio?: boolean;
    };
  };
  snapshots?: {
    store?: {
      snapshots?: Array<{
        id: string;
        name: string;
        description?: string;
        createdAt: number;
        snapshot: LegacyProjectBase;
        thumbnail?: {
          webpBuffer: Uint8Array;
          width: number;
          height: number;
        };
      }>;
    };
  };
}

export interface LegacyProjectV2 extends LegacyProjectBase {
  canvas: {
    size: Size2D;
  };
  layers: {
    layers: LegacyLayer[];
    buffers: Map<string, { deflatedBuffer: Uint8Array }>;
    state: LegacyLayerListState;
  };
  selection?: {
    mask?: Uint8Array;
  };
  project?: LegacyProjectInfo;
  imagePool?: {
    entries?: LegacyImageEntry[];
    images?: Map<string, { mimeType: ImageMimeType; deflatedBuffer: Uint8Array }>;
    state?: LegacyImagePoolState;
  };
  snapshots?: Array<{
    id: string;
    name: string;
    description?: string;
    createdAt: number;
    project?: LegacyProjectBase;
    snapshot?: LegacyProjectBase;
    thumbnail?: {
      packedBuffer: Uint8Array;
      width: number;
      height: number;
    };
  }>;
}
