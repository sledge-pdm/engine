import type { RGBA } from '../color';
import type { Point, Rect2D } from '../types';

export type SelectionCombineMode = 'replace' | 'add' | 'subtract';

export function combineSelectionMasks(baseMask: Uint8Array | undefined, nextMask: Uint8Array, mode: SelectionCombineMode): Uint8Array {
  if (mode === 'replace') {
    return new Uint8Array(nextMask);
  }

  const merged = new Uint8Array(nextMask.length);
  if (baseMask && baseMask.length === nextMask.length) {
    merged.set(baseMask);
  } else if (baseMask) {
    merged.set(baseMask.subarray(0, Math.min(baseMask.length, nextMask.length)));
  }

  if (mode === 'add') {
    for (let i = 0; i < nextMask.length; i++) {
      if (nextMask[i] !== 0) merged[i] = 1;
    }
    return merged;
  }

  for (let i = 0; i < nextMask.length; i++) {
    if (nextMask[i] !== 0) merged[i] = 0;
  }
  return merged;
}

export function invertBinaryMask(mask: Uint8Array): Uint8Array {
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    out[i] = mask[i] === 0 ? 1 : 0;
  }
  return out;
}

export function hasMaskPixels(mask: Uint8Array): boolean {
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] !== 0) return true;
  }
  return false;
}

export function computeMaskBounds(mask: Uint8Array, width: number, height: number): Rect2D | undefined {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      if (mask[rowOff + x] !== 0) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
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
}

export function fillRectMask(
  mask: Uint8Array,
  width: number,
  height: number,
  startX: number,
  startY: number,
  rectWidth: number,
  rectHeight: number
): void {
  const w = width | 0;
  const h = height | 0;
  const x0 = Math.max(0, Math.floor(startX));
  const y0 = Math.max(0, Math.floor(startY));
  const maxX = Math.min(w, Math.floor(startX + rectWidth));
  const maxY = Math.min(h, Math.floor(startY + rectHeight));
  for (let y = y0; y < maxY; y++) {
    for (let x = x0; x < maxX; x++) {
      const idx = y * w + x;
      if (idx >= 0 && idx < mask.length) {
        mask[idx] = 1;
      }
    }
  }
}

export function applyMaskOffset(mask: Uint8Array, width: number, height: number, offsetX: number, offsetY: number): Uint8Array {
  const w = width | 0;
  const h = height | 0;
  const ox = Math.round(offsetX);
  const oy = Math.round(offsetY);
  const result = new Uint8Array(w * h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const oldIdx = y * w + x;
      if (oldIdx < mask.length && mask[oldIdx] !== 0) {
        const newX = x + ox;
        const newY = y + oy;
        if (newX >= 0 && newX < w && newY >= 0 && newY < h) {
          result[newY * w + newX] = 1;
        }
      }
    }
  }
  return result;
}

export function trimMaskWithBox(
  mask: Uint8Array,
  maskWidth: number,
  _maskHeight: number,
  boxX: number,
  boxY: number,
  boxWidth: number,
  boxHeight: number
): Uint8Array {
  const mw = maskWidth | 0;
  const bw = boxWidth | 0;
  const bh = boxHeight | 0;
  const result = new Uint8Array(bw * bh);
  const ox = boxX | 0;
  const oy = boxY | 0;

  for (let y = 0; y < bh; y++) {
    for (let x = 0; x < bw; x++) {
      const srcX = ox + x;
      const srcY = oy + y;
      const si = srcY * mw + srcX;
      if (srcX >= 0 && srcX < mw && si >= 0 && si < mask.length) {
        result[y * bw + x] = mask[si];
      }
    }
  }
  return result;
}

export function autoSelectRegionMask(
  buffer: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  startX: number,
  startY: number,
  threshold: number,
  _connectivity = 4
): Uint8Array {
  if (width <= 0 || height <= 0) return new Uint8Array(0);
  const sx = Math.floor(startX);
  const sy = Math.floor(startY);
  if (sx < 0 || sy < 0 || sx >= width || sy >= height) return new Uint8Array(width * height);
  if (threshold === 255) return new Uint8Array(width * height).fill(1);

  const si = (sy * width + sx) * 4;
  const tr = buffer[si] ?? 0;
  const tg = buffer[si + 1] ?? 0;
  const tb = buffer[si + 2] ?? 0;
  const ta = buffer[si + 3] ?? 0;

  const mask = new Uint8Array(width * height);
  const visited = new Uint8Array(width * height);
  const stackX: number[] = [sx];
  const stackY: number[] = [sy];

  while (stackX.length) {
    const x = stackX.pop()!;
    const y = stackY.pop()!;
    if (x < 0 || y < 0 || x >= width || y >= height) continue;
    const flat = y * width + x;
    if (visited[flat]) continue;

    const idx = flat * 4;
    if (!colorsMatch(buffer[idx], buffer[idx + 1], buffer[idx + 2], buffer[idx + 3], tr, tg, tb, ta, threshold)) continue;

    let left = x;
    let right = x;

    while (left > 0) {
      const lf = y * width + (left - 1);
      if (visited[lf]) break;
      const li = lf * 4;
      if (colorsMatch(buffer[li], buffer[li + 1], buffer[li + 2], buffer[li + 3], tr, tg, tb, ta, threshold)) left--;
      else break;
    }

    while (right + 1 < width) {
      const rf = y * width + (right + 1);
      if (visited[rf]) break;
      const ri = rf * 4;
      if (colorsMatch(buffer[ri], buffer[ri + 1], buffer[ri + 2], buffer[ri + 3], tr, tg, tb, ta, threshold)) right++;
      else break;
    }

    for (let scanX = left; scanX <= right; scanX++) {
      const f = y * width + scanX;
      visited[f] = 1;
      mask[f] = 1;
    }

    if (y > 0) {
      const upY = y - 1;
      for (let scanX = left; scanX <= right; scanX++) {
        const f = upY * width + scanX;
        if (visited[f]) continue;
        const i = f * 4;
        if (colorsMatch(buffer[i], buffer[i + 1], buffer[i + 2], buffer[i + 3], tr, tg, tb, ta, threshold)) {
          stackX.push(scanX);
          stackY.push(upY);
        }
      }
    }

    if (y + 1 < height) {
      const downY = y + 1;
      for (let scanX = left; scanX <= right; scanX++) {
        const f = downY * width + scanX;
        if (visited[f]) continue;
        const i = f * 4;
        if (colorsMatch(buffer[i], buffer[i + 1], buffer[i + 2], buffer[i + 3], tr, tg, tb, ta, threshold)) {
          stackX.push(scanX);
          stackY.push(downY);
        }
      }
    }
  }

  return mask;
}

export function selectColorRangeMask(
  buffer: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  targetColor: RGBA,
  threshold: number
): Uint8Array {
  const pixelCount = width * height;
  const mask = new Uint8Array(pixelCount);
  if (pixelCount === 0) return mask;

  const [tr, tg, tb, ta] = targetColor;
  const normalizedThreshold = Math.max(0, Math.min(255, Math.round(threshold)));

  for (let i = 0; i < pixelCount; i++) {
    const idx = i * 4;
    const r = buffer[idx] ?? 0;
    const g = buffer[idx + 1] ?? 0;
    const b = buffer[idx + 2] ?? 0;
    const a = buffer[idx + 3] ?? 0;

    if (normalizedThreshold === 0) {
      if (r === tr && g === tg && b === tb && a === ta) {
        mask[i] = 1;
      }
      continue;
    }

    if (
      Math.abs(r - tr) <= normalizedThreshold &&
      Math.abs(g - tg) <= normalizedThreshold &&
      Math.abs(b - tb) <= normalizedThreshold &&
      Math.abs(a - ta) <= normalizedThreshold
    ) {
      mask[i] = 1;
    }
  }

  return mask;
}

export function fillLassoSelection(
  mask: Uint8Array,
  width: number,
  height: number,
  points: Float32Array,
  fillRule: 'evenodd' | 'nonzero' | string = 'evenodd'
): boolean {
  const w = width | 0;
  const h = height | 0;
  if (points.length < 6 || points.length % 2 !== 0) return false;

  const bounds = calculateLassoBounds(points);
  const startX = Math.max(0, Math.min(w, Math.floor(bounds.minX) - 1));
  const endX = Math.max(0, Math.min(w, Math.ceil(bounds.maxX) + 2));
  const startY = Math.max(0, Math.min(h, Math.floor(bounds.minY) - 1));
  const endY = Math.max(0, Math.min(h, Math.ceil(bounds.maxY) + 2));

  if (fillRule === 'nonzero') {
    for (let y = startY; y < endY; y++) {
      const intersections = findLassoIntersectionsWithDirection(points, y);
      fillLassoScanlineNonzero(mask, w, y, intersections, startX, endX);
    }
  } else {
    for (let y = startY; y < endY; y++) {
      const intersections = findLassoIntersections(points, y);
      fillLassoScanlineEvenOdd(mask, w, y, intersections, startX, endX);
    }
  }

  return true;
}

export function maskToSvgPath(mask: Uint8Array, width: number, height: number, offsetX = 0, offsetY = 0): string {
  const w = width | 0;
  const h = height | 0;
  if (w <= 0 || h <= 0) return '';

  const segments = mergeSegments(extractBoundarySegments(mask, w, h));
  const loops = buildLoops(segments);

  const parts: string[] = [];
  for (const loop of loops) {
    for (let i = 0; i < loop.length; i++) {
      const pt = loop[i];
      parts.push(`${i === 0 ? 'M' : 'L'} ${pt.x + offsetX} ${pt.y + offsetY}`);
    }
    parts.push('Z');
  }
  return parts.join(' ');
}

interface Segment {
  p1: Point;
  p2: Point;
}

function colorsMatch(
  c1r: number,
  c1g: number,
  c1b: number,
  c1a: number,
  c2r: number,
  c2g: number,
  c2b: number,
  c2a: number,
  threshold: number
): boolean {
  if (threshold === 0) {
    return c1r === c2r && c1g === c2g && c1b === c2b && c1a === c2a;
  }
  return Math.abs(c1r - c2r) <= threshold && Math.abs(c1g - c2g) <= threshold && Math.abs(c1b - c2b) <= threshold && Math.abs(c1a - c2a) <= threshold;
}

function calculateLassoBounds(points: Float32Array): { minX: number; maxX: number; minY: number; maxY: number } {
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;

  for (let i = 0; i < points.length; i += 2) {
    const x = points[i];
    const y = points[i + 1];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { minX, maxX, minY, maxY };
}

function findLassoIntersections(points: Float32Array, y: number): number[] {
  const intersections: number[] = [];
  const n = points.length / 2;

  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const x1 = points[i * 2];
    const y1 = points[i * 2 + 1];
    const x2 = points[j * 2];
    const y2 = points[j * 2 + 1];

    const dy = y2 - y1;
    if (((y1 <= y && y < y2) || (y2 <= y && y < y1)) && Math.abs(dy) > Number.EPSILON) {
      intersections.push(x1 + ((y - y1) * (x2 - x1)) / dy);
    }
  }

  intersections.sort((a, b) => a - b);
  return intersections;
}

function findLassoIntersectionsWithDirection(points: Float32Array, y: number): Array<[number, number]> {
  const intersections: Array<[number, number]> = [];
  const n = points.length / 2;

  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const x1 = points[i * 2];
    const y1 = points[i * 2 + 1];
    const x2 = points[j * 2];
    const y2 = points[j * 2 + 1];

    const dy = y2 - y1;
    if (((y1 <= y && y < y2) || (y2 <= y && y < y1)) && Math.abs(dy) > Number.EPSILON) {
      intersections.push([x1 + ((y - y1) * (x2 - x1)) / dy, y2 > y1 ? 1 : -1]);
    }
  }

  intersections.sort((a, b) => a[0] - b[0]);
  return intersections;
}

function fillLassoScanlineEvenOdd(mask: Uint8Array, width: number, y: number, intersections: number[], startX: number, endX: number): void {
  for (let i = 0; i + 1 < intersections.length; i += 2) {
    const left = Math.max(startX, Math.min(width, Math.floor(intersections[i])));
    const right = Math.max(startX, Math.min(endX, Math.min(width, Math.ceil(intersections[i + 1]))));
    for (let x = left; x < right; x++) {
      mask[y * width + x] = 1;
    }
  }
}

function fillLassoScanlineNonzero(
  mask: Uint8Array,
  width: number,
  y: number,
  intersections: Array<[number, number]>,
  startX: number,
  endX: number
): void {
  let winding = 0;
  let lastX = startX;

  for (const [x, direction] of intersections) {
    if (winding !== 0) {
      const fillStart = Math.max(startX, Math.min(width, Math.floor(lastX)));
      const fillEnd = Math.max(startX, Math.min(endX, Math.min(width, Math.ceil(x))));
      for (let fx = fillStart; fx < fillEnd; fx++) {
        mask[y * width + fx] = 1;
      }
    }
    winding += direction;
    lastX = x;
  }

  if (winding !== 0) {
    const fillStart = Math.max(startX, Math.min(width, Math.floor(lastX)));
    const fillEnd = Math.min(endX, width);
    for (let fx = fillStart; fx < fillEnd; fx++) {
      mask[y * width + fx] = 1;
    }
  }
}

function extractBoundarySegments(mask: Uint8Array, w: number, h: number): Segment[] {
  const keySet = new Map<string, Segment>();

  const addOrRemove = (a: Point, b: Point) => {
    let p1 = a;
    let p2 = b;
    if (p1.x > p2.x || (p1.x === p2.x && p1.y > p2.y)) {
      const tmp = p1;
      p1 = p2;
      p2 = tmp;
    }
    const key = `${p1.x},${p1.y}-${p2.x},${p2.y}`;
    if (keySet.has(key)) keySet.delete(key);
    else keySet.set(key, { p1, p2 });
  };

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (idx >= mask.length || mask[idx] === 0) continue;

      if (y === 0 || mask[(y - 1) * w + x] === 0) addOrRemove({ x, y }, { x: x + 1, y });
      if (y === h - 1 || mask[(y + 1) * w + x] === 0) addOrRemove({ x: x + 1, y: y + 1 }, { x, y: y + 1 });
      if (x === 0 || mask[y * w + x - 1] === 0) addOrRemove({ x, y: y + 1 }, { x, y });
      if (x === w - 1 || mask[y * w + x + 1] === 0) addOrRemove({ x: x + 1, y }, { x: x + 1, y: y + 1 });
    }
  }

  return Array.from(keySet.values());
}

function mergeSegments(segs: Segment[]): Segment[] {
  const horizGroups = new Map<number, Segment[]>();
  const vertGroups = new Map<number, Segment[]>();

  for (const s of segs) {
    if (s.p1.y === s.p2.y) {
      const ordered = s.p1.x <= s.p2.x ? s : { p1: s.p2, p2: s.p1 };
      const list = horizGroups.get(ordered.p1.y) ?? [];
      list.push(ordered);
      horizGroups.set(ordered.p1.y, list);
    } else {
      const ordered = s.p1.y <= s.p2.y ? s : { p1: s.p2, p2: s.p1 };
      const list = vertGroups.get(ordered.p1.x) ?? [];
      list.push(ordered);
      vertGroups.set(ordered.p1.x, list);
    }
  }

  const result: Segment[] = [];
  for (const group of horizGroups.values()) result.push(...mergeLine(group, true));
  for (const group of vertGroups.values()) result.push(...mergeLine(group, false));
  return result;
}

function mergeLine(list: Segment[], isHorizontal: boolean): Segment[] {
  if (list.length === 0) return [];
  list.sort((a, b) => (isHorizontal ? a.p1.x - b.p1.x : a.p1.y - b.p1.y));

  const result: Segment[] = [];
  let current: Segment = { p1: { ...list[0].p1 }, p2: { ...list[0].p2 } };

  for (let i = 1; i < list.length; i++) {
    const seg = list[i];
    const canMerge = isHorizontal ? current.p2.x >= seg.p1.x : current.p2.y >= seg.p1.y;
    if (canMerge) {
      if (isHorizontal) current.p2.x = Math.max(current.p2.x, seg.p2.x);
      else current.p2.y = Math.max(current.p2.y, seg.p2.y);
    } else {
      result.push(current);
      current = { p1: { ...seg.p1 }, p2: { ...seg.p2 } };
    }
  }

  result.push(current);
  return result;
}

function buildLoops(segs: Segment[]): Point[][] {
  const used = new Set<string>();
  const idxByPt = new Map<string, Segment[]>();

  for (const seg of segs) {
    for (const pt of [seg.p1, seg.p2]) {
      const key = `${pt.x},${pt.y}`;
      const list = idxByPt.get(key) ?? [];
      list.push(seg);
      idxByPt.set(key, list);
    }
  }

  const loops: Point[][] = [];
  for (const s0 of segs) {
    const id0 = segKey(s0.p1, s0.p2);
    if (used.has(id0)) continue;

    const loopPoints: Point[] = [s0.p1, s0.p2];
    used.add(id0);
    let prev = s0.p1;
    let cur = s0.p2;

    for (;;) {
      const candidates = idxByPt.get(`${cur.x},${cur.y}`) ?? [];
      const next = candidates.find((s) => !used.has(segKey(s.p1, s.p2)) && !samePoint(s.p1, prev) && !samePoint(s.p2, prev));
      if (!next) break;

      used.add(segKey(next.p1, next.p2));
      const nextPt = samePoint(next.p1, cur) ? next.p2 : next.p1;
      loopPoints.push(nextPt);
      prev = cur;
      cur = nextPt;
      if (samePoint(cur, loopPoints[0])) break;
    }

    loops.push(loopPoints);
  }

  return loops;
}

function segKey(a: Point, b: Point): string {
  return `${a.x},${a.y}-${b.x},${b.y}`;
}

function samePoint(a: Point, b: Point): boolean {
  return a.x === b.x && a.y === b.y;
}
