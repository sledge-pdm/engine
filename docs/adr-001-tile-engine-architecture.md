# ADR 001: Headless 256px Tile Engine and WebGL2 Compositor Boundary

## Context

`@sledge-pdm/engine` consolidates project modeling, history, binary file I/O, pixel/mask operations, and WebGL2 rendering into a single package with an explicit compile-time boundary between headless CPU state and browser GPU acceleration.

## Decisions

### 1. Subpath and TypeScript Project Boundary

- `@sledge-pdm/engine` (`.` and `./core`) is compiled under `tsconfig.core.json` with `lib: ["ES2023"]` and `types: []`. DOM, Canvas, and WebGL types are unavailable at compile time.
- `@sledge-pdm/engine/webgl` (`./webgl`) is compiled under `tsconfig.webgl.json` with a one-way TypeScript project reference to `./tsconfig.core.json`.
- Legacy V1 lossless WebP buffers are decoded in `core` via an embedded RFC 9649 VP8L decoder (`decodeWebpLosslessSync`), removing browser `ImageDecoder` / `<canvas>` and Rust/WASM dependencies from project loading and pixel/selection operations.

### 2. CPU `TileStore` as Single Source of Truth

- `TileStore` stores immutable 256x256 `rgba8` (262,144 B) and `r8` (65,536 B) tiles and binary image/thumbnail blobs addressed by synchronous 128-bit content IDs (`<format>:<hex>`, verified byte-for-byte on hash hit with `#<suffix>` disambiguation), with on-demand gzip inflation and mark-and-sweep reachability garbage collection across the history timeline and named snapshots.
- Fully transparent RGBA tiles and all-zero R8 mask tiles are omitted from `SparseTileSurface.tiles`.
- `WebGLTileCompositor` treats VRAM (`TEXTURE_2D_ARRAY` atlas pages for `rgba8` and pooled `TEXTURE_2D` textures for `r8`) strictly as an LRU cache backed by `TileProvider`. WebGL context loss discards GPU handles without data loss; subsequent `compose()` or `renderToRgba()` calls repopulate textures from `TileProvider`.

### 3. Committed-Only `ProjectSession` and Render Overlays

- `ProjectSession` stores only committed document state, exposed through domain sub-handles (`canvas`, `layers`, `selection`, `images`, `snapshots`, `history`, `io`) and `tiles` (`TileProvider`).
- High-frequency property updates (such as opacity sliders or image transform drags) coalesce into a single history entry by passing the initial revision ID as `replaceRevisionId` on subsequent updates. When tile and blob references cannot become unreachable, reachability GC and redundant history-list notifications are skipped.
- Uncommitted interactive visuals live outside `ProjectSession` and are passed to `WebGLTileCompositor.compose(scene, { overlays })` (or `composeSceneCpu`):
  - `Stroke`: CPU brush rasterizer accumulating per-tile R8 masks (`stampPoint`, `stampSegment`, `reset`) with per-tile revision counters so `WebGLTileCompositor` re-uploads and recomposes only tiles touched since the previous frame. `stroke.createPatch(tiles, baseSurface)` produces a `LayerPatch` for atomic application.
  - `FloatingMove`: CPU floating selection state holding lifted R8 mask tiles and floating RGBA pixels. `floatingMove.createPatch(tiles, baseSurface)` produces a dirty-tile Copy-on-Write `LayerPatch` applied atomically alongside the updated selection mask.
  - `LayerPatch`: Tile replacement map (`ReadonlyMap<TileKey, Uint8Array | null>`) used both for live effect/adjustment previews and for committing tile mutations via `project.layers.applyPatch` / `applyPatches`.

### 4. Tile/ROI-Localized WebGL Effects and Image Transfer

- `applyEffectWebGL` and `transferImageWebGL` are exported as stateless functions caching shader programs and bounded scratch FBOs per `WebGL2RenderingContext` via `WeakMap` (released explicitly via `disposeEffectGlContext` and `WebGLTileCompositor.dispose()`).
- Full-canvas scratch textures are avoided:
  - Point effects (`invert`, `grayscale`, `brightnessContrast`, `posterize`, `dithering`) process only populated tiles packed into bounded 4x4 tile sheets (up to 1024x1024 px per batch readback).
  - `gaussianBlur` runs a two-pass 1D separable kernel (`radius <= 64`) over per-tile padded neighborhoods (`(256 + 2r) x (256 + 2r)`).
  - `flip` and `rotate90` remap only destination tiles whose overlapping source tile neighborhood (at most 2x2 source tiles) is non-empty.
  - `transferImageWebGL` restricts rendering and chunked readback to the transformed image bounding box (`computeImageTransferBounds`).
- Equivalent CPU implementations (`applyEffectCpu`, `transferImageCpu`) remain in `core` for headless execution and WebGL context-loss fallback.

## Verification Notes (Benchmark Scope)

During design verification on 1024x1024 to 4096x4096 canvases (25% and 100% tile occupancy) across hardware D3D11 (NVIDIA GeForce RTX 3060) and headless CPU rasterization (SwiftShader):

- Full-canvas WebGL scratch allocation consumed 128-192 MB VRAM at 4096x4096 and degraded localized 512x512 rotated image transfer by 12x on RTX 3060 and 18x on SwiftShader compared to ROI-localized execution.
- Tile/ROI-localized WebGL kept scratch VRAM within <= 8 MB regardless of canvas dimensions and outperformed CPU execution across live preview (0.45-6.86 ms at 4K on RTX 3060; 1.7-4.1x faster than CPU on SwiftShader) and commit readback for multi-sample kernels (`gaussianBlur`, `dithering`, `transferImage`).
