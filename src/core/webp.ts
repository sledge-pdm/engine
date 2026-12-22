import { toUint8Array, type RawPixelData } from './types';

export interface DecodedWebpImage {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8ClampedArray;
}

export function decodeWebpLosslessSync(webpBuffer: RawPixelData): DecodedWebpImage {
  const bytes = toUint8Array(webpBuffer);
  const vp8l = extractVp8lChunk(bytes);
  const reader = new BitReader(vp8l);

  const signature = reader.readBits(8);
  if (signature !== 0x2f) {
    throw new Error(`decodeWebpLosslessSync: invalid VP8L signature 0x${signature.toString(16)}`);
  }

  const width = reader.readBits(14) + 1;
  const height = reader.readBits(14) + 1;
  const _alphaIsUsed = reader.readBits(1);
  const version = reader.readBits(3);
  if (version !== 0) {
    throw new Error(`decodeWebpLosslessSync: unsupported VP8L version ${version}`);
  }

  const transforms: Transform[] = [];
  let currentWidth = width;

  while (reader.readBits(1) === 1) {
    const type = reader.readBits(2);
    switch (type) {
      case PREDICTOR_TRANSFORM:
      case COLOR_TRANSFORM: {
        const sizeBits = reader.readBits(3) + 2;
        const blockW = subsampleSize(currentWidth, sizeBits);
        const blockH = subsampleSize(height, sizeBits);
        const data = decodeImageStream(reader, blockW, blockH, false);
        transforms.push({ type, sizeBits, width: currentWidth, data });
        break;
      }
      case SUBTRACT_GREEN_TRANSFORM: {
        transforms.push({ type });
        break;
      }
      case COLOR_INDEXING_TRANSFORM: {
        const tableSize = reader.readBits(8) + 1;
        const colorMap = decodeImageStream(reader, tableSize, 1, false);
        for (let i = 1; i < tableSize; i++) {
          const prev = colorMap[i - 1];
          const cur = colorMap[i];
          const a = (((prev >>> 24) + (cur >>> 24)) & 0xff) >>> 0;
          const r = (((prev >>> 16) + (cur >>> 16)) & 0xff) >>> 0;
          const g = (((prev >>> 8) + (cur >>> 8)) & 0xff) >>> 0;
          const b = ((prev + cur) & 0xff) >>> 0;
          colorMap[i] = ((a << 24) | (r << 16) | (g << 8) | b) >>> 0;
        }
        const widthBits = tableSize <= 2 ? 3 : tableSize <= 4 ? 2 : tableSize <= 16 ? 1 : 0;
        const origWidth = currentWidth;
        currentWidth = subsampleSize(currentWidth, widthBits);
        transforms.push({ type, widthBits, origWidth, tableSize, colorMap });
        break;
      }
    }
  }

  let argb = decodeImageStream(reader, currentWidth, height, true);
  let activeWidth = currentWidth;

  for (let i = transforms.length - 1; i >= 0; i--) {
    const tr = transforms[i];
    switch (tr.type) {
      case SUBTRACT_GREEN_TRANSFORM:
        inverseSubtractGreen(argb, activeWidth * height);
        break;
      case COLOR_TRANSFORM:
        inverseColorTransform(argb, activeWidth, height, tr.sizeBits, tr.data);
        break;
      case PREDICTOR_TRANSFORM:
        inversePredictorTransform(argb, activeWidth, height, tr.sizeBits, tr.data);
        break;
      case COLOR_INDEXING_TRANSFORM:
        argb = inverseColorIndexing(argb, activeWidth, tr.origWidth, height, tr.widthBits, tr.colorMap);
        activeWidth = tr.origWidth;
        break;
    }
  }

  const rgba = new Uint8ClampedArray(width * height * 4);
  const total = width * height;
  for (let i = 0; i < total; i++) {
    const px = argb[i];
    const o = i * 4;
    rgba[o] = (px >>> 16) & 0xff;
    rgba[o + 1] = (px >>> 8) & 0xff;
    rgba[o + 2] = px & 0xff;
    rgba[o + 3] = (px >>> 24) & 0xff;
  }

  return { width, height, rgba };
}

export async function decodeWebp(webpBuffer: RawPixelData, width: number, height: number): Promise<Uint8ClampedArray> {
  const bytes = toUint8Array(webpBuffer);
  if (bytes.byteLength === 0) {
    return new Uint8ClampedArray(width * height * 4);
  }
  const decoded = decodeWebpLosslessSync(bytes);
  return decoded.rgba;
}

const PREDICTOR_TRANSFORM = 0;
const COLOR_TRANSFORM = 1;
const SUBTRACT_GREEN_TRANSFORM = 2;
const COLOR_INDEXING_TRANSFORM = 3;

type Transform =
  | {
      readonly type: typeof PREDICTOR_TRANSFORM | typeof COLOR_TRANSFORM;
      readonly sizeBits: number;
      readonly width: number;
      readonly data: Uint32Array;
    }
  | { readonly type: typeof SUBTRACT_GREEN_TRANSFORM }
  | {
      readonly type: typeof COLOR_INDEXING_TRANSFORM;
      readonly widthBits: number;
      readonly origWidth: number;
      readonly tableSize: number;
      readonly colorMap: Uint32Array;
    };

const CODE_LENGTH_CODE_ORDER = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

const DISTANCE_MAP_XY: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [1, 0],
  [1, 1],
  [-1, 1],
  [0, 2],
  [2, 0],
  [1, 2],
  [-1, 2],
  [2, 1],
  [-2, 1],
  [2, 2],
  [-2, 2],
  [0, 3],
  [3, 0],
  [1, 3],
  [-1, 3],
  [3, 1],
  [-3, 1],
  [2, 3],
  [-2, 3],
  [3, 2],
  [-3, 2],
  [0, 4],
  [4, 0],
  [1, 4],
  [-1, 4],
  [4, 1],
  [-4, 1],
  [3, 3],
  [-3, 3],
  [2, 4],
  [-2, 4],
  [4, 2],
  [-4, 2],
  [0, 5],
  [3, 4],
  [-3, 4],
  [4, 3],
  [-4, 3],
  [5, 0],
  [1, 5],
  [-1, 5],
  [5, 1],
  [-5, 1],
  [2, 5],
  [-2, 5],
  [5, 2],
  [-5, 2],
  [4, 4],
  [-4, 4],
  [3, 5],
  [-3, 5],
  [5, 3],
  [-5, 3],
  [0, 6],
  [6, 0],
  [1, 6],
  [-1, 6],
  [6, 1],
  [-6, 1],
  [2, 6],
  [-2, 6],
  [6, 2],
  [-6, 2],
  [4, 5],
  [-4, 5],
  [5, 4],
  [-5, 4],
  [3, 6],
  [-3, 6],
  [6, 3],
  [-6, 3],
  [0, 7],
  [7, 0],
  [1, 7],
  [-1, 7],
  [5, 5],
  [-5, 5],
  [7, 1],
  [-7, 1],
  [4, 6],
  [-4, 6],
  [6, 4],
  [-6, 4],
  [2, 7],
  [-2, 7],
  [7, 2],
  [-7, 2],
  [3, 7],
  [-3, 7],
  [7, 3],
  [-7, 3],
  [5, 6],
  [-5, 6],
  [6, 5],
  [-6, 5],
  [8, 0],
  [4, 7],
  [-4, 7],
  [7, 4],
  [-7, 4],
  [8, 1],
  [8, 2],
  [6, 6],
  [-6, 6],
  [8, 3],
  [5, 7],
  [-5, 7],
  [7, 5],
  [-7, 5],
  [8, 4],
  [6, 7],
  [-6, 7],
  [7, 6],
  [-7, 6],
  [8, 5],
  [7, 7],
  [-7, 7],
  [8, 6],
  [8, 7],
];

function extractVp8lChunk(bytes: Uint8Array): Uint8Array {
  if (bytes.byteLength < 20) {
    throw new Error('decodeWebpLosslessSync: buffer too short for RIFF WEBP');
  }
  if (
    bytes[0] !== 0x52 ||
    bytes[1] !== 0x49 ||
    bytes[2] !== 0x46 ||
    bytes[3] !== 0x46 ||
    bytes[8] !== 0x57 ||
    bytes[9] !== 0x45 ||
    bytes[10] !== 0x42 ||
    bytes[11] !== 0x50
  ) {
    throw new Error('decodeWebpLosslessSync: missing RIFF/WEBP header');
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 12;
  while (offset + 8 <= bytes.byteLength) {
    const c0 = bytes[offset];
    const c1 = bytes[offset + 1];
    const c2 = bytes[offset + 2];
    const c3 = bytes[offset + 3];
    const chunkSize = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    const dataEnd = Math.min(bytes.byteLength, dataStart + chunkSize);

    if (c0 === 0x56 && c1 === 0x50 && c2 === 0x38 && c3 === 0x4c) {
      return bytes.subarray(dataStart, dataEnd);
    }
    offset = dataStart + chunkSize + (chunkSize & 1);
  }
  throw new Error('decodeWebpLosslessSync: VP8L chunk not found (lossy VP8 is unsupported)');
}

function subsampleSize(size: number, bits: number): number {
  return (size + (1 << bits) - 1) >>> bits;
}

class BitReader {
  private readonly buf: Uint8Array;
  private bytePos = 0;
  private bitBuf = 0;
  private bitCount = 0;

  constructor(buf: Uint8Array) {
    this.buf = buf;
  }

  private fill(): void {
    while (this.bitCount <= 24 && this.bytePos < this.buf.byteLength) {
      this.bitBuf |= this.buf[this.bytePos++] << this.bitCount;
      this.bitCount += 8;
    }
  }

  readBits(n: number): number {
    if (n === 0) return 0;
    this.fill();
    const val = n === 32 ? this.bitBuf >>> 0 : (this.bitBuf & ((1 << n) - 1)) >>> 0;
    this.bitBuf >>>= n;
    this.bitCount -= n;
    return val;
  }

  peekBits(n: number): number {
    this.fill();
    return (this.bitBuf & ((1 << n) - 1)) >>> 0;
  }

  dropBits(n: number): void {
    this.bitBuf >>>= n;
    this.bitCount -= n;
  }
}

interface HuffmanTree {
  readonly singleSymbol: number;
  readonly maxLen: number;
  readonly tableSym?: Int32Array;
  readonly tableLen?: Uint8Array;
}

function buildHuffmanTree(codeLengths: Int32Array, alphabetSize: number): HuffmanTree {
  let maxLen = 0;
  let nonZeroCount = 0;
  let lastSym = 0;
  const blCount = new Int32Array(16);

  for (let sym = 0; sym < alphabetSize; sym++) {
    const len = codeLengths[sym];
    if (len > 0) {
      nonZeroCount++;
      lastSym = sym;
      blCount[len]++;
      if (len > maxLen) maxLen = len;
    }
  }

  if (nonZeroCount === 0) {
    return { singleSymbol: 0, maxLen: 0 };
  }
  if (nonZeroCount === 1) {
    return { singleSymbol: lastSym, maxLen: 0 };
  }

  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }

  const tableSize = 1 << maxLen;
  const tableSym = new Int32Array(tableSize);
  const tableLen = new Uint8Array(tableSize);

  for (let sym = 0; sym < alphabetSize; sym++) {
    const len = codeLengths[sym];
    if (len === 0) continue;
    const c = nextCode[len]++;
    const rev = reverseBits(c, len);
    const step = 1 << len;
    for (let idx = rev; idx < tableSize; idx += step) {
      tableSym[idx] = sym;
      tableLen[idx] = len;
    }
  }

  return { singleSymbol: -1, maxLen, tableSym, tableLen };
}

function reverseBits(v: number, len: number): number {
  let out = 0;
  for (let i = 0; i < len; i++) {
    out = (out << 1) | ((v >>> i) & 1);
  }
  return out;
}

function readSymbol(reader: BitReader, tree: HuffmanTree): number {
  if (tree.singleSymbol >= 0) return tree.singleSymbol;
  const bits = reader.peekBits(tree.maxLen);
  const len = tree.tableLen![bits];
  reader.dropBits(len);
  return tree.tableSym![bits];
}

function readHuffmanCode(reader: BitReader, alphabetSize: number): HuffmanTree {
  const isSimple = reader.readBits(1) === 1;
  if (isSimple) {
    const numSymbols = reader.readBits(1) + 1;
    const isFirst8Bits = reader.readBits(1) === 1;
    const sym0 = reader.readBits(isFirst8Bits ? 8 : 1);
    if (numSymbols === 1) {
      return { singleSymbol: sym0, maxLen: 0 };
    }
    const sym1 = reader.readBits(8);
    const lengths = new Int32Array(Math.max(alphabetSize, sym0 + 1, sym1 + 1));
    lengths[sym0] = 1;
    lengths[sym1] = 1;
    return buildHuffmanTree(lengths, lengths.length);
  }

  const numCodeLengths = reader.readBits(4) + 4;
  const codeLengthCodeLengths = new Int32Array(19);
  for (let i = 0; i < numCodeLengths; i++) {
    codeLengthCodeLengths[CODE_LENGTH_CODE_ORDER[i]] = reader.readBits(3);
  }
  const codeLengthTree = buildHuffmanTree(codeLengthCodeLengths, 19);

  let maxSymbol = alphabetSize;
  if (reader.readBits(1) === 1) {
    const lengthNbits = 2 + 2 * reader.readBits(3);
    maxSymbol = Math.min(alphabetSize, 2 + reader.readBits(lengthNbits));
  }

  const codeLengths = new Int32Array(alphabetSize);
  let prevCodeLen = 8;
  let sym = 0;
  let remaining = maxSymbol;

  while (sym < alphabetSize && remaining > 0) {
    remaining--;
    const codeLen = readSymbol(reader, codeLengthTree);
    if (codeLen < 16) {
      codeLengths[sym++] = codeLen;
      if (codeLen !== 0) prevCodeLen = codeLen;
    } else if (codeLen === 16) {
      const repeat = reader.readBits(2) + 3;
      for (let r = 0; r < repeat && sym < alphabetSize; r++) {
        codeLengths[sym++] = prevCodeLen;
      }
    } else if (codeLen === 17) {
      const repeat = reader.readBits(3) + 3;
      sym = Math.min(alphabetSize, sym + repeat);
    } else {
      const repeat = reader.readBits(7) + 11;
      sym = Math.min(alphabetSize, sym + repeat);
    }
  }

  return buildHuffmanTree(codeLengths, alphabetSize);
}

type HuffmanGroup = readonly [HuffmanTree, HuffmanTree, HuffmanTree, HuffmanTree, HuffmanTree];

function decodePrefixValue(reader: BitReader, prefixCode: number): number {
  if (prefixCode < 4) {
    return prefixCode + 1;
  }
  const extraBits = (prefixCode - 2) >>> 1;
  const offset = (2 + (prefixCode & 1)) << extraBits;
  return offset + reader.readBits(extraBits) + 1;
}

function decodeImageStream(reader: BitReader, width: number, height: number, isTopLevel: boolean): Uint32Array {
  let colorCacheBits = 0;
  if (reader.readBits(1) === 1) {
    colorCacheBits = reader.readBits(4);
  }
  const colorCache = colorCacheBits > 0 ? new Uint32Array(1 << colorCacheBits) : undefined;
  const cacheShift = 32 - colorCacheBits;

  let huffmanBits = 0;
  let huffmanXSize = 1;
  let huffmanImage: Uint32Array | undefined;
  let numGroups = 1;

  if (isTopLevel && reader.readBits(1) === 1) {
    huffmanBits = reader.readBits(3) + 2;
    huffmanXSize = subsampleSize(width, huffmanBits);
    const huffmanYSize = subsampleSize(height, huffmanBits);
    huffmanImage = decodeImageStream(reader, huffmanXSize, huffmanYSize, false);
    for (let i = 0; i < huffmanImage.length; i++) {
      const grp = (huffmanImage[i] >>> 8) & 0xffff;
      huffmanImage[i] = grp;
      if (grp + 1 > numGroups) numGroups = grp + 1;
    }
  }

  const greenAlphabetSize = 256 + 24 + (colorCacheBits > 0 ? 1 << colorCacheBits : 0);
  const groups: HuffmanGroup[] = [];
  for (let g = 0; g < numGroups; g++) {
    groups.push([
      readHuffmanCode(reader, greenAlphabetSize),
      readHuffmanCode(reader, 256),
      readHuffmanCode(reader, 256),
      readHuffmanCode(reader, 256),
      readHuffmanCode(reader, 40),
    ]);
  }

  const totalPixels = width * height;
  const out = new Uint32Array(totalPixels);
  let pos = 0;

  while (pos < totalPixels) {
    let group = groups[0];
    if (huffmanImage) {
      const x = pos % width;
      const y = Math.floor(pos / width);
      const metaIdx = (y >>> huffmanBits) * huffmanXSize + (x >>> huffmanBits);
      group = groups[huffmanImage[metaIdx]];
    }

    const greenOrLen = readSymbol(reader, group[0]);
    if (greenOrLen < 256) {
      const red = readSymbol(reader, group[1]);
      const blue = readSymbol(reader, group[2]);
      const alpha = readSymbol(reader, group[3]);
      const px = ((alpha << 24) | (red << 16) | (greenOrLen << 8) | blue) >>> 0;
      out[pos++] = px;
      if (colorCache) {
        colorCache[Math.imul(0x1e35a7bd, px) >>> cacheShift] = px;
      }
    } else if (greenOrLen < 280) {
      const length = decodePrefixValue(reader, greenOrLen - 256);
      const distPrefix = readSymbol(reader, group[4]);
      const distCode = decodePrefixValue(reader, distPrefix);
      let dist: number;
      if (distCode <= 120) {
        const [xi, yi] = DISTANCE_MAP_XY[distCode - 1];
        dist = yi * width + xi;
        if (dist < 1) dist = 1;
      } else {
        dist = distCode - 120;
      }

      const end = Math.min(totalPixels, pos + length);
      while (pos < end) {
        const srcIdx = pos - dist;
        const px = srcIdx >= 0 ? out[srcIdx] : 0xff000000;
        out[pos++] = px;
        if (colorCache) {
          colorCache[Math.imul(0x1e35a7bd, px) >>> cacheShift] = px;
        }
      }
    } else {
      const cacheIdx = greenOrLen - 280;
      const px = colorCache![cacheIdx];
      out[pos++] = px;
    }
  }

  return out;
}

function addPixelsMod256(a: number, b: number): number {
  const pa = (((a >>> 24) + (b >>> 24)) & 0xff) >>> 0;
  const pr = (((a >>> 16) + (b >>> 16)) & 0xff) >>> 0;
  const pg = (((a >>> 8) + (b >>> 8)) & 0xff) >>> 0;
  const pb = ((a + b) & 0xff) >>> 0;
  return ((pa << 24) | (pr << 16) | (pg << 8) | pb) >>> 0;
}

function average2(a: number, b: number): number {
  return ((((a ^ b) & 0xfefefefe) >>> 1) + (a & b)) >>> 0;
}

function clampAddSubtractFull(a: number, b: number, c: number): number {
  const ca = clampByte(((a >>> 24) & 0xff) + ((b >>> 24) & 0xff) - ((c >>> 24) & 0xff));
  const cr = clampByte(((a >>> 16) & 0xff) + ((b >>> 16) & 0xff) - ((c >>> 16) & 0xff));
  const cg = clampByte(((a >>> 8) & 0xff) + ((b >>> 8) & 0xff) - ((c >>> 8) & 0xff));
  const cb = clampByte((a & 0xff) + (b & 0xff) - (c & 0xff));
  return ((ca << 24) | (cr << 16) | (cg << 8) | cb) >>> 0;
}

function clampAddSubtractHalf(a: number, b: number): number {
  const ca = clampByte(((a >>> 24) & 0xff) + (((((a >>> 24) & 0xff) - ((b >>> 24) & 0xff)) / 2) | 0));
  const cr = clampByte(((a >>> 16) & 0xff) + (((((a >>> 16) & 0xff) - ((b >>> 16) & 0xff)) / 2) | 0));
  const cg = clampByte(((a >>> 8) & 0xff) + (((((a >>> 8) & 0xff) - ((b >>> 8) & 0xff)) / 2) | 0));
  const cb = clampByte((a & 0xff) + ((((a & 0xff) - (b & 0xff)) / 2) | 0));
  return ((ca << 24) | (cr << 16) | (cg << 8) | cb) >>> 0;
}

function selectPredictor(t: number, l: number, tl: number): number {
  const pa = ((l >>> 24) & 0xff) + ((t >>> 24) & 0xff) - ((tl >>> 24) & 0xff);
  const pr = ((l >>> 16) & 0xff) + ((t >>> 16) & 0xff) - ((tl >>> 16) & 0xff);
  const pg = ((l >>> 8) & 0xff) + ((t >>> 8) & 0xff) - ((tl >>> 8) & 0xff);
  const pb = (l & 0xff) + (t & 0xff) - (tl & 0xff);

  const pLeft =
    Math.abs(pa - ((l >>> 24) & 0xff)) + Math.abs(pr - ((l >>> 16) & 0xff)) + Math.abs(pg - ((l >>> 8) & 0xff)) + Math.abs(pb - (l & 0xff));
  const pTop =
    Math.abs(pa - ((t >>> 24) & 0xff)) + Math.abs(pr - ((t >>> 16) & 0xff)) + Math.abs(pg - ((t >>> 8) & 0xff)) + Math.abs(pb - (t & 0xff));

  return pLeft < pTop ? l : t;
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

function predictPixel(mode: number, left: number, top: number, topLeft: number, topRight: number): number {
  switch (mode) {
    case 0:
      return 0xff000000;
    case 1:
      return left;
    case 2:
      return top;
    case 3:
      return topRight;
    case 4:
      return topLeft;
    case 5:
      return average2(average2(left, topRight), top);
    case 6:
      return average2(left, topLeft);
    case 7:
      return average2(left, top);
    case 8:
      return average2(topLeft, top);
    case 9:
      return average2(top, topRight);
    case 10:
      return average2(average2(left, topLeft), average2(top, topRight));
    case 11:
      return selectPredictor(top, left, topLeft);
    case 12:
      return clampAddSubtractFull(left, top, topLeft);
    case 13:
      return clampAddSubtractHalf(average2(left, top), topLeft);
    default:
      return 0xff000000;
  }
}

function inversePredictorTransform(argb: Uint32Array, width: number, height: number, sizeBits: number, predData: Uint32Array): void {
  const tilesPerRow = subsampleSize(width, sizeBits);
  argb[0] = addPixelsMod256(argb[0], 0xff000000);
  for (let x = 1; x < width; x++) {
    argb[x] = addPixelsMod256(argb[x], argb[x - 1]);
  }

  for (let y = 1; y < height; y++) {
    const row = y * width;
    argb[row] = addPixelsMod256(argb[row], argb[row - width]);
    for (let x = 1; x < width; x++) {
      const idx = row + x;
      const mode = (predData[(y >>> sizeBits) * tilesPerRow + (x >>> sizeBits)] >>> 8) & 0xf;
      const left = argb[idx - 1];
      const top = argb[idx - width];
      const topLeft = argb[idx - width - 1];
      const topRight = x === width - 1 ? argb[row] : argb[idx - width + 1];
      const pred = predictPixel(mode, left, top, topLeft, topRight);
      argb[idx] = addPixelsMod256(argb[idx], pred);
    }
  }
}

function signExtend8(v: number): number {
  return (v << 24) >> 24;
}

function colorTransformDelta(t: number, c: number): number {
  return (signExtend8(t) * signExtend8(c)) >> 5;
}

function inverseColorTransform(argb: Uint32Array, width: number, height: number, sizeBits: number, colorData: Uint32Array): void {
  const tilesPerRow = subsampleSize(width, sizeBits);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const tileRow = (y >>> sizeBits) * tilesPerRow;
    for (let x = 0; x < width; x++) {
      const mult = colorData[tileRow + (x >>> sizeBits)];
      const greenToRed = mult & 0xff;
      const greenToBlue = (mult >>> 8) & 0xff;
      const redToBlue = (mult >>> 16) & 0xff;

      const px = argb[row + x];
      const green = (px >>> 8) & 0xff;
      let red = (px >>> 16) & 0xff;
      let blue = px & 0xff;

      red = (red + colorTransformDelta(greenToRed, green)) & 0xff;
      blue = (blue + colorTransformDelta(greenToBlue, green)) & 0xff;
      blue = (blue + colorTransformDelta(redToBlue, red)) & 0xff;

      argb[row + x] = ((px & 0xff00ff00) | (red << 16) | blue) >>> 0;
    }
  }
}

function inverseSubtractGreen(argb: Uint32Array, length: number): void {
  for (let i = 0; i < length; i++) {
    const px = argb[i];
    const g = (px >>> 8) & 0xff;
    const r = (((px >>> 16) & 0xff) + g) & 0xff;
    const b = ((px & 0xff) + g) & 0xff;
    argb[i] = ((px & 0xff00ff00) | (r << 16) | b) >>> 0;
  }
}

function inverseColorIndexing(
  argb: Uint32Array,
  packedWidth: number,
  origWidth: number,
  height: number,
  widthBits: number,
  colorMap: Uint32Array
): Uint32Array {
  const out = new Uint32Array(origWidth * height);
  const tableLen = colorMap.length;

  if (widthBits === 0) {
    for (let i = 0; i < out.length; i++) {
      const idx = (argb[i] >>> 8) & 0xff;
      out[i] = idx < tableLen ? colorMap[idx] : 0;
    }
    return out;
  }

  const bitsPerPixel = 8 >>> widthBits;
  const pixelsPerByte = 1 << widthBits;
  const bitMask = (1 << bitsPerPixel) - 1;

  for (let y = 0; y < height; y++) {
    const srcRow = y * packedWidth;
    const dstRow = y * origWidth;
    for (let x = 0; x < origWidth; x++) {
      const packed = (argb[srcRow + (x >>> widthBits)] >>> 8) & 0xff;
      const shift = (x & (pixelsPerByte - 1)) * bitsPerPixel;
      const idx = (packed >>> shift) & bitMask;
      out[dstRow + x] = idx < tableLen ? colorMap[idx] : 0;
    }
  }
  return out;
}
