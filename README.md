# @sledge-pdm/engine

Headless 256px content-addressed tile document engine (`@sledge-pdm/engine` / `@sledge-pdm/engine/core`) and WebGL2 tile compositor and ROI effect runner (`@sledge-pdm/engine/webgl`) for Sledge.

## Boundaries

- `src/core` (`tsconfig.core.json`): Pure ES2023 headless engine. Zero DOM or WebGL dependencies. Owns `ProjectSession`, CPU `TileStore`, `Stroke`, `FloatingMove`, pixel/mask operations, and V0-V3 project I/O.
- `src/webgl` (`tsconfig.webgl.json`): One-way WebGL2 adapter over `src/core`. Owns `WebGLTileCompositor`, `applyEffectWebGL`, and `transferImageWebGL`.
