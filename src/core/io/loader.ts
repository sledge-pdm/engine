import type { V3ChunkPayload } from '../types';
import { importLegacyProject, type LegacyImportHints } from './legacy/importLegacy';
import type { LegacyProjectBase } from './legacy/types';
import { isSledgeV3Bytes, unpackProjectV3, type V3ProjectDocument } from './v3Container';

export interface LoadedSledgeProject {
  readonly sourceVersion: 0 | 1 | 2 | 3;
  readonly sledgeVersion: string;
  readonly legacyHints?: LegacyImportHints;
}

export interface LoadedSledgeProjectPayload {
  readonly document: V3ProjectDocument;
  readonly chunks: Map<string, V3ChunkPayload>;
}

const LOADED_PAYLOADS = new WeakMap<LoadedSledgeProject, LoadedSledgeProjectPayload>();

export function isLoadedSledgeProject(value: unknown): value is LoadedSledgeProject {
  return typeof value === 'object' && value !== null && LOADED_PAYLOADS.has(value as LoadedSledgeProject);
}

export function getLoadedProjectPayload(loaded: LoadedSledgeProject): LoadedSledgeProjectPayload {
  const payload = LOADED_PAYLOADS.get(loaded);
  if (!payload) {
    throw new Error('Invalid LoadedSledgeProject handle: construct it via decodeProjectBytes or decodeLegacyProjectObject');
  }
  return payload;
}

export async function decodeProjectBytes(bytes: Uint8Array): Promise<LoadedSledgeProject> {
  if (isSledgeV3Bytes(bytes)) {
    const { document, chunks } = unpackProjectV3(bytes);
    return wrapLoadedProject(3, document, chunks);
  }
  const imported = await importLegacyProject(bytes);
  return wrapLoadedProject(imported.sourceVersion, imported.document, imported.chunks, imported.legacyHints);
}

export async function decodeLegacyProjectObject(project: LegacyProjectBase): Promise<LoadedSledgeProject> {
  const imported = await importLegacyProject(project);
  return wrapLoadedProject(imported.sourceVersion, imported.document, imported.chunks, imported.legacyHints);
}

function wrapLoadedProject(
  sourceVersion: 0 | 1 | 2 | 3,
  document: V3ProjectDocument,
  chunks: Map<string, V3ChunkPayload>,
  legacyHints?: LegacyImportHints
): LoadedSledgeProject {
  const handle: LoadedSledgeProject = {
    sourceVersion,
    sledgeVersion: document.metadata.sledgeVersion,
    legacyHints,
  };
  LOADED_PAYLOADS.set(handle, { document, chunks });
  return handle;
}
