import type { RGBA } from '../color';

export type FillLimitMode = 'inside' | 'outside' | 'none';

export function fillMaskArea(buffer: Uint8Array, mask: Uint8Array, fillColor: RGBA): boolean {
  const [r, g, b, a] = fillColor;
  const pixels = Math.min(mask.length, Math.floor(buffer.length / 4));
  let changed = false;
  for (let i = 0; i < pixels; i++) {
    if (!mask[i]) continue;
    const bi = i * 4;
    if (buffer[bi] !== r || buffer[bi + 1] !== g || buffer[bi + 2] !== b || buffer[bi + 3] !== a) {
      buffer[bi] = r;
      buffer[bi + 1] = g;
      buffer[bi + 2] = b;
      buffer[bi + 3] = a;
      changed = true;
    }
  }
  return changed;
}

export function scanlineFloodFill(
  buffer: Uint8Array,
  width: number,
  height: number,
  startX: number,
  startY: number,
  fillColor: RGBA,
  threshold: number
): boolean {
  const sx = Math.floor(startX);
  const sy = Math.floor(startY);
  if (sx < 0 || sy < 0 || sx >= width || sy >= height) return false;

  const [fr, fg, fb, fa] = fillColor;
  const startIndex = (sy * width + sx) * 4;
  const tr = buffer[startIndex] ?? 0;
  const tg = buffer[startIndex + 1] ?? 0;
  const tb = buffer[startIndex + 2] ?? 0;
  const ta = buffer[startIndex + 3] ?? 0;

  if (threshold === 0 && tr === fr && tg === fg && tb === fb && ta === fa) {
    return true;
  }

  if (threshold === 255) {
    const pixels = width * height;
    for (let i = 0; i < pixels; i++) {
      const idx = i * 4;
      buffer[idx] = fr;
      buffer[idx + 1] = fg;
      buffer[idx + 2] = fb;
      buffer[idx + 3] = fa;
    }
    return true;
  }

  const visited = new Uint8Array(width * height);
  const stackX: number[] = [sx];
  const stackY: number[] = [sy];

  while (stackX.length) {
    const x = stackX.pop()!;
    const y = stackY.pop()!;
    if (x < 0 || y < 0 || x >= width || y >= height) continue;

    const flat = y * width + x;
    if (visited[flat]) continue;

    const pi = flat * 4;
    if (!colorsMatch(buffer[pi], buffer[pi + 1], buffer[pi + 2], buffer[pi + 3], tr, tg, tb, ta, threshold)) continue;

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
      const si = f * 4;
      buffer[si] = fr;
      buffer[si + 1] = fg;
      buffer[si + 2] = fb;
      buffer[si + 3] = fa;
    }

    for (let scanX = left; scanX <= right; scanX++) {
      if (y > 0) {
        const upY = y - 1;
        const upF = upY * width + scanX;
        if (!visited[upF]) {
          const ui = upF * 4;
          if (colorsMatch(buffer[ui], buffer[ui + 1], buffer[ui + 2], buffer[ui + 3], tr, tg, tb, ta, threshold)) {
            stackX.push(scanX);
            stackY.push(upY);
          }
        }
      }
      if (y + 1 < height) {
        const downY = y + 1;
        const downF = downY * width + scanX;
        if (!visited[downF]) {
          const di = downF * 4;
          if (colorsMatch(buffer[di], buffer[di + 1], buffer[di + 2], buffer[di + 3], tr, tg, tb, ta, threshold)) {
            stackX.push(scanX);
            stackY.push(downY);
          }
        }
      }
    }
  }

  return true;
}

export function scanlineFloodFillWithMask(
  buffer: Uint8Array,
  width: number,
  height: number,
  startX: number,
  startY: number,
  fillColor: RGBA,
  threshold: number,
  selectionMask: Uint8Array,
  limitMode: FillLimitMode
): boolean {
  const sx = Math.floor(startX);
  const sy = Math.floor(startY);
  if (sx < 0 || sy < 0 || sx >= width || sy >= height) return false;

  const isAllowed = (x: number, y: number): boolean => {
    const isSelected = selectionMask[y * width + x] !== 0;
    if (limitMode === 'inside') return isSelected;
    if (limitMode === 'outside') return !isSelected;
    return true;
  };

  const [fr, fg, fb, fa] = fillColor;
  const startIndex = (sy * width + sx) * 4;
  const tr = buffer[startIndex] ?? 0;
  const tg = buffer[startIndex + 1] ?? 0;
  const tb = buffer[startIndex + 2] ?? 0;
  const ta = buffer[startIndex + 3] ?? 0;

  if (!isAllowed(sx, sy)) return false;

  if (threshold === 255) {
    const pixels = width * height;
    for (let i = 0; i < pixels; i++) {
      const x = i % width;
      const y = Math.floor(i / width);
      if (!isAllowed(x, y)) continue;
      const idx = i * 4;
      buffer[idx] = fr;
      buffer[idx + 1] = fg;
      buffer[idx + 2] = fb;
      buffer[idx + 3] = fa;
    }
    return true;
  }

  const visited = new Uint8Array(width * height);
  const stackX: number[] = [sx];
  const stackY: number[] = [sy];

  while (stackX.length) {
    const x = stackX.pop()!;
    const y = stackY.pop()!;
    if (x < 0 || y < 0 || x >= width || y >= height) continue;

    const flat = y * width + x;
    if (visited[flat]) continue;
    visited[flat] = 1;
    if (!isAllowed(x, y)) continue;

    const pi = flat * 4;
    if (!colorsMatch(buffer[pi], buffer[pi + 1], buffer[pi + 2], buffer[pi + 3], tr, tg, tb, ta, threshold)) continue;

    let left = x;
    let right = x;

    while (left > 0 && !visited[y * width + (left - 1)] && isAllowed(left - 1, y)) {
      const li = (y * width + (left - 1)) * 4;
      if (colorsMatch(buffer[li], buffer[li + 1], buffer[li + 2], buffer[li + 3], tr, tg, tb, ta, threshold)) {
        left--;
        visited[y * width + left] = 1;
      } else {
        break;
      }
    }

    while (right + 1 < width && !visited[y * width + (right + 1)] && isAllowed(right + 1, y)) {
      const ri = (y * width + (right + 1)) * 4;
      if (colorsMatch(buffer[ri], buffer[ri + 1], buffer[ri + 2], buffer[ri + 3], tr, tg, tb, ta, threshold)) {
        right++;
        visited[y * width + right] = 1;
      } else {
        break;
      }
    }

    for (let scanX = left; scanX <= right; scanX++) {
      const si = (y * width + scanX) * 4;
      buffer[si] = fr;
      buffer[si + 1] = fg;
      buffer[si + 2] = fb;
      buffer[si + 3] = fa;
    }

    for (let scanX = left; scanX <= right; scanX++) {
      if (y > 0) {
        const upY = y - 1;
        const upFlat = upY * width + scanX;
        if (!visited[upFlat] && isAllowed(scanX, upY)) {
          const ui = upFlat * 4;
          if (colorsMatch(buffer[ui], buffer[ui + 1], buffer[ui + 2], buffer[ui + 3], tr, tg, tb, ta, threshold)) {
            stackX.push(scanX);
            stackY.push(upY);
          }
        }
      }
      if (y + 1 < height) {
        const downY = y + 1;
        const downFlat = downY * width + scanX;
        if (!visited[downFlat] && isAllowed(scanX, downY)) {
          const di = downFlat * 4;
          if (colorsMatch(buffer[di], buffer[di + 1], buffer[di + 2], buffer[di + 3], tr, tg, tb, ta, threshold)) {
            stackX.push(scanX);
            stackY.push(downY);
          }
        }
      }
    }
  }

  return true;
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
