export function sha256BytesSync(data: Uint8Array): Uint8Array {
  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const byteLen = data.byteLength;
  const totalBlocks = Math.floor((byteLen + 9 + 63) / 64);
  const padded = new Uint8Array(totalBlocks * 64);
  padded.set(data);
  padded[byteLen] = 0x80;

  const view = new DataView(padded.buffer);
  const bitLenHi = Math.floor(byteLen / 0x20000000);
  const bitLenLo = (byteLen << 3) >>> 0;
  view.setUint32(padded.length - 8, bitLenHi, false);
  view.setUint32(padded.length - 4, bitLenLo, false);

  for (let offset = 0; offset < padded.length; offset += 64) {
    for (let i = 0; i < 16; i++) {
      W[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const w15 = W[i - 15];
      const w2 = W[i - 2];
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + K[i] + W[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  const out = new Uint8Array(32);
  const outView = new DataView(out.buffer);
  outView.setUint32(0, h0, false);
  outView.setUint32(4, h1, false);
  outView.setUint32(8, h2, false);
  outView.setUint32(12, h3, false);
  outView.setUint32(16, h4, false);
  outView.setUint32(20, h5, false);
  outView.setUint32(24, h6, false);
  outView.setUint32(28, h7, false);
  return out;
}

export function computeChunkIdSync(prefix: 'rgba8' | 'r8' | 'blob', data: Uint8Array): string {
  const digest = sha256BytesSync(data);
  return `${prefix}:${bytesToHex(digest, 16)}`;
}

export function fastHash128HexSync(data: Uint8Array): string {
  const byteLen = data.byteLength;
  let h0 = (0x243f6a88 ^ byteLen) >>> 0;
  let h1 = (0x85a308d3 ^ Math.imul(byteLen, HASH_P1)) >>> 0;
  let h2 = (0x13198a2e ^ Math.imul(byteLen, HASH_P2)) >>> 0;
  let h3 = (0x03707344 ^ Math.imul(byteLen, HASH_P3)) >>> 0;

  let offset = 0;
  if ((data.byteOffset & 3) === 0) {
    const wordCount = byteLen >>> 2;
    const words = new Uint32Array(data.buffer, data.byteOffset, wordCount);
    const limit = wordCount & ~3;
    let i = 0;
    for (; i < limit; i += 4) {
      h0 = Math.imul(h0 ^ Math.imul(words[i], HASH_P1), HASH_P2);
      h0 = (h0 << 13) | (h0 >>> 19);
      h1 = Math.imul(h1 ^ Math.imul(words[i + 1], HASH_P2), HASH_P3);
      h1 = (h1 << 15) | (h1 >>> 17);
      h2 = Math.imul(h2 ^ Math.imul(words[i + 2], HASH_P3), HASH_P4);
      h2 = (h2 << 11) | (h2 >>> 21);
      h3 = Math.imul(h3 ^ Math.imul(words[i + 3], HASH_P4), HASH_P1);
      h3 = (h3 << 17) | (h3 >>> 15);
    }
    for (; i < wordCount; i++) {
      const w = words[i];
      const lane = i & 3;
      if (lane === 0) {
        h0 = Math.imul(h0 ^ Math.imul(w, HASH_P1), HASH_P2);
        h0 = (h0 << 13) | (h0 >>> 19);
      } else if (lane === 1) {
        h1 = Math.imul(h1 ^ Math.imul(w, HASH_P2), HASH_P3);
        h1 = (h1 << 15) | (h1 >>> 17);
      } else if (lane === 2) {
        h2 = Math.imul(h2 ^ Math.imul(w, HASH_P3), HASH_P4);
        h2 = (h2 << 11) | (h2 >>> 21);
      } else {
        h3 = Math.imul(h3 ^ Math.imul(w, HASH_P4), HASH_P1);
        h3 = (h3 << 17) | (h3 >>> 15);
      }
    }
    offset = wordCount << 2;
  } else {
    const limit = byteLen & ~3;
    for (; offset < limit; offset += 4) {
      const w = (data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16) | (data[offset + 3] << 24)) >>> 0;
      const lane = (offset >>> 2) & 3;
      if (lane === 0) {
        h0 = Math.imul(h0 ^ Math.imul(w, HASH_P1), HASH_P2);
        h0 = (h0 << 13) | (h0 >>> 19);
      } else if (lane === 1) {
        h1 = Math.imul(h1 ^ Math.imul(w, HASH_P2), HASH_P3);
        h1 = (h1 << 15) | (h1 >>> 17);
      } else if (lane === 2) {
        h2 = Math.imul(h2 ^ Math.imul(w, HASH_P3), HASH_P4);
        h2 = (h2 << 11) | (h2 >>> 21);
      } else {
        h3 = Math.imul(h3 ^ Math.imul(w, HASH_P4), HASH_P1);
        h3 = (h3 << 17) | (h3 >>> 15);
      }
    }
  }

  for (; offset < byteLen; offset++) {
    h3 = Math.imul(h3 ^ Math.imul(data[offset], HASH_P5), HASH_P1);
    h3 = (h3 << 11) | (h3 >>> 21);
  }

  h0 = (h0 + h1 + h2 + h3) | 0;
  h1 = (h1 + h0) | 0;
  h2 = (h2 + h0) | 0;
  h3 = (h3 + h0) | 0;

  h0 = fmix32(h0);
  h1 = fmix32(h1 ^ h0);
  h2 = fmix32(h2 ^ h1);
  h3 = fmix32(h3 ^ h2);

  return h0.toString(16).padStart(8, '0') + h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0') + h3.toString(16).padStart(8, '0');
}

export function computeFastChunkIdSync(prefix: 'rgba8' | 'r8' | 'blob', data: Uint8Array): string {
  return `${prefix}:${fastHash128HexSync(data)}`;
}

export async function computeChunkIdAsync(prefix: 'rgba8' | 'r8' | 'blob', data: Uint8Array): Promise<string> {
  const subtle = getSubtleCrypto();
  if (!subtle) {
    return computeChunkIdSync(prefix, data);
  }
  const buf = data.byteOffset === 0 && data.byteLength === data.buffer.byteLength ? data : data.slice();
  const hashBuf = await subtle.digest('SHA-256', buf);
  return `${prefix}:${bytesToHex(new Uint8Array(hashBuf), 16)}`;
}

export function generateUuid(): string {
  const cryptoObj = (globalThis as { crypto?: { randomUUID?: () => string; getRandomValues?: (arr: Uint8Array) => Uint8Array } }).crypto;
  if (cryptoObj && typeof cryptoObj.randomUUID === 'function') {
    return cryptoObj.randomUUID();
  }
  const bytes = new Uint8Array(16);
  if (cryptoObj && typeof cryptoObj.getRandomValues === 'function') {
    cryptoObj.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i++) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = bytesToHex(bytes, 16);
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20, 32)}`;
}

interface SubtleDigest {
  digest(algorithm: string, data: Uint8Array): Promise<ArrayBuffer>;
}

function getSubtleCrypto(): SubtleDigest | undefined {
  const cryptoObj = (globalThis as { crypto?: { subtle?: SubtleDigest } }).crypto;
  if (cryptoObj?.subtle && typeof cryptoObj.subtle.digest === 'function') {
    return cryptoObj.subtle;
  }
  return undefined;
}

function bytesToHex(bytes: Uint8Array, byteLimit: number): string {
  const len = Math.min(bytes.length, byteLimit);
  let hex = '';
  for (let i = 0; i < len; i++) {
    hex += bytes[i].toString(16).padStart(2, '0');
  }
  return hex;
}

const HASH_P1 = 0x9e3779b1;
const HASH_P2 = 0x85ebca77;
const HASH_P3 = 0xc2b2ae3d;
const HASH_P4 = 0x27d4eb2f;
const HASH_P5 = 0x165667b1;

function fmix32(h: number): number {
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

const W = new Uint32Array(64);

const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
  0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);
