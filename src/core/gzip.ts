import * as pako from 'pako';
import type { RawPixelData } from './types';

export function gzipDeflate(rawBuffer: RawPixelData): Uint8Array {
  const view = new Uint8Array(rawBuffer.buffer, rawBuffer.byteOffset, rawBuffer.byteLength);
  return pako.deflate(view);
}

export function gzipInflate(compressed: RawPixelData): Uint8Array {
  const view = new Uint8Array(compressed.buffer, compressed.byteOffset, compressed.byteLength);
  return pako.inflate(view);
}

export async function gzipDeflateAsync(rawBuffer: RawPixelData): Promise<Uint8Array> {
  return gzipDeflate(rawBuffer);
}

export async function gzipInflateAsync(compressed: RawPixelData): Promise<Uint8Array> {
  return gzipInflate(compressed);
}
