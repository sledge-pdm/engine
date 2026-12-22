import { describe, expect, it } from 'vitest';
import { BlendMode, FloatingMove, ProjectSession, Stroke, type ProjectChangeEvent, type RGBA } from '../../src';

describe('ProjectSession sub-handle API, replaceRevisionId coalescing, Color Undo, and V3 roundtrip', () => {
  it('manages layers, zero-copy duplicate, mergeDown, canvas resize/rotate90, and background without pending state', () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 300, height: 200 }, { sledgeVersion: '1.2.3', initialLayerName: 'Base Art' });

    expect(project.canvas.size).toEqual({ width: 300, height: 200 });
    expect(project.canvas.background).toEqual([0, 0, 0, 0]);
    expect(project.layers.list.length).toBe(1);
    const l1Id = project.layers.activeId;

    const stroke = new Stroke({
      layerId: l1Id,
      style: { shape: 'square', color: [255, 50, 50, 255], size: 1, opacity: 1 },
      canvasSize: project.canvas.size,
    });
    stroke.stampPoint({ x: 10.5, y: 20.5 });
    project.layers.applyPatch(stroke.createPatch(project.tiles, project.layers.get(l1Id)!.surface), {
      label: 'pen',
      actionKind: 'stroke',
    });
    expect(project.layers.readPixel(l1Id, 10, 20)).toEqual([255, 50, 50, 255]);

    // Zero-copy duplicate shares exact tile IDs
    const dup = project.layers.duplicate(l1Id, { name: 'Top Copy' })!;
    expect(dup.layer.surface.tiles.get('0,0')).toBe(project.layers.get(l1Id)!.surface.tiles.get('0,0'));

    // Paint green pixel on top layer and mergeDown
    const s2 = new Stroke({
      layerId: dup.layer.id,
      style: { shape: 'square', color: [0, 200, 100, 255], size: 1, opacity: 1 },
      canvasSize: project.canvas.size,
    });
    s2.stampPoint({ x: 15.5, y: 25.5 });
    project.layers.applyPatch(s2.createPatch(project.tiles, project.layers.get(dup.layer.id)!.surface));

    project.layers.mergeDown(dup.layer.id);
    expect(project.layers.list.length).toBe(1);
    expect(project.layers.readPixel(l1Id, 10, 20)).toEqual([255, 50, 50, 255]);
    expect(project.layers.readPixel(l1Id, 15, 25)).toEqual([0, 200, 100, 255]);

    // Background color & includeBackground option
    project.canvas.setBackground([255, 255, 255, 255]);
    expect(project.canvas.readCompositedPixel(0, 0)).toEqual([255, 255, 255, 255]);
    expect(project.canvas.readCompositedPixel(0, 0, { includeBackground: false })).toEqual([0, 0, 0, 0]);

    // Atomic rotate90 CW: (300, 200) -> (200, 300), pixel (10, 20) -> (200 - 1 - 20, 10) = (179, 10)
    project.canvas.rotate90('cw');
    expect(project.canvas.size).toEqual({ width: 200, height: 300 });
    expect(project.layers.readPixel(l1Id, 179, 10)).toEqual([255, 50, 50, 255]);

    // Single undo restores both canvasSize (300, 200) and unrotated pixels!
    expect(project.history.undo()).toBe(true);
    expect(project.canvas.size).toEqual({ width: 300, height: 200 });
    expect(project.layers.readPixel(l1Id, 10, 20)).toEqual([255, 50, 50, 255]);
  });

  it('coalesces continuous slider and image transform drags in-place via replaceRevisionId', () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 256, height: 256 });
    const layerId = project.layers.activeId;

    const events: ProjectChangeEvent[] = [];
    project.subscribe((ev) => events.push(ev));

    // Simulate 5-tick opacity slider drag
    const rev1 = project.layers.setProps(layerId, { opacity: 0.9 }, { label: 'opacity', actionKind: 'layer' });
    expect(rev1).toBeDefined();
    expect(project.history.timeline.length).toBe(2);

    for (const op of [0.7, 0.5, 0.35, 0.25]) {
      const r = project.layers.setProps(layerId, { opacity: op }, { replaceRevisionId: rev1 });
      expect(r).toBe(rev1);
    }

    // Only ONE revision added across the entire drag, and ticks 2..5 emitted kind='replace' with historyChanged=false!
    expect(project.history.timeline.length).toBe(2);
    expect(project.layers.get(layerId)!.opacity).toBe(0.25);
    expect(events[0].kind).toBe('commit');
    expect(events[0].historyChanged).toBe(true);
    expect(events.slice(1).every((e) => e.kind === 'replace' && !e.historyChanged)).toBe(true);

    // Single Undo returns straight to initial opacity 1.0!
    project.history.undo();
    expect(project.layers.get(layerId)!.opacity).toBe(1);

    // Same for image transform drag
    const added = project.images.add({
      name: 'ref.png',
      bytes: new Uint8Array([1, 2, 3, 4]),
      mimeType: 'image/png',
      base: { width: 32, height: 32 },
      transform: { x: 0, y: 0, scaleX: 1, scaleY: 1, rotation: 0, flipX: false, flipY: false },
    });
    const baseLen = project.history.timeline.length;

    const dragRev = project.images.update(added.item.id, {
      transform: { ...added.item.transform, x: 10, y: 15 },
    });
    project.images.update(added.item.id, { transform: { ...added.item.transform, x: 40, y: 60 } }, { replaceRevisionId: dragRev });
    expect(project.history.timeline.length).toBe(baseLen + 1);
    expect(project.images.get(added.item.id)!.transform.x).toBe(40);
  });

  it('commits FloatingMove + updated selectionMask atomically in one revision and computes sparse selection bounds', () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 1024, height: 1024 });
    const l1 = project.layers.activeId;

    const rgba = new Uint8Array(1024 * 1024 * 4);
    rgba.set([10, 20, 250, 255], (500 * 1024 + 600) * 4);
    project.layers.replaceRgba(l1, rgba, { dirtyRect: { x: 600, y: 500, width: 1, height: 1 } });

    const sel = new Uint8Array(1024 * 1024);
    sel[500 * 1024 + 600] = 1;
    project.selection.set(sel);
    expect(project.selection.getBounds()).toEqual({ x: 600, y: 500, width: 1, height: 1 });

    const fm = new FloatingMove({
      targetLayerId: l1,
      canvasSize: project.canvas.size,
      liftedMask: sel,
      liftBounds: { x: 600, y: 500, width: 1, height: 1 },
      floatingPixels: new Uint8Array([10, 20, 250, 255]),
      floatingSize: { width: 1, height: 1 },
      origin: { x: 600, y: 500 },
      offset: { x: 50, y: 30 },
    });

    const movedSel = new Uint8Array(1024 * 1024);
    movedSel[530 * 1024 + 650] = 1;

    const countBefore = project.history.timeline.length;
    project.layers.applyPatch(fm.createPatch(project.tiles, project.layers.get(l1)!.surface), {
      selectionMask: movedSel,
      label: 'move selection',
      actionKind: 'move',
    });

    expect(project.history.timeline.length).toBe(countBefore + 1);
    expect(project.layers.readPixel(l1, 600, 500)).toEqual([0, 0, 0, 0]);
    expect(project.layers.readPixel(l1, 650, 530)).toEqual([10, 20, 250, 255]);
    expect(project.selection.getBounds()).toEqual({ x: 650, y: 530, width: 1, height: 1 });

    // Single Undo restores both layer pixel AND original selection bounds!
    project.history.undo();
    expect(project.layers.readPixel(l1, 600, 500)).toEqual([10, 20, 250, 255]);
    expect(project.selection.getBounds()).toEqual({ x: 600, y: 500, width: 1, height: 1 });
  });

  it('replays Color Undo across multi-step timeline jumps, manages snapshots + GC, and roundtrips exportV3Bytes', async () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 128, height: 128 }, { sledgeVersion: '3.0.0' });

    const palettes: Record<string, RGBA> = {
      primary: [0, 0, 0, 255],
      secondary: [255, 255, 255, 255],
    };
    project.history.setPaletteApplier((updates) => {
      for (const u of updates) palettes[u.palette] = u.color;
    });

    palettes.primary = [255, 0, 0, 255];
    project.history.recordColorChange({
      palette: 'primary',
      oldColor: [0, 0, 0, 255],
      newColor: [255, 0, 0, 255],
      currentPalettes: palettes,
      currentPaletteName: 'primary',
    });

    palettes.secondary = [0, 128, 255, 255];
    project.history.recordColorChange({
      palette: 'secondary',
      oldColor: [255, 255, 255, 255],
      newColor: [0, 128, 255, 255],
      currentPalettes: palettes,
      currentPaletteName: 'secondary',
    });

    // Jump straight from cursor 2 back to 0 -> both primary and secondary restore!
    expect(project.history.jumpTo(0)).toBe(true);
    expect(palettes.primary).toEqual([0, 0, 0, 255]);
    expect(palettes.secondary).toEqual([255, 255, 255, 255]);
    expect(project.history.jumpTo(2)).toBe(true);
    expect(palettes.primary).toEqual([255, 0, 0, 255]);
    expect(palettes.secondary).toEqual([0, 128, 255, 255]);

    // Create snapshot with thumbnail, clear layer, export V3, and reload into a fresh ProjectSession
    const l1 = project.layers.activeId;
    const stroke = new Stroke({
      layerId: l1,
      style: { shape: 'square', color: [12, 222, 88, 255], size: 4, opacity: 1 },
      canvasSize: project.canvas.size,
    });
    stroke.stampPoint({ x: 32, y: 32 });
    project.layers.applyPatch(stroke.createPatch(project.tiles, project.layers.get(l1)!.surface));

    const thumb = project.canvas.renderThumbnailRgba({ width: 16, height: 16 })!;
    const snap = project.snapshots.create({
      name: 'milestone-1',
      thumbnailRgba: thumb.rgba,
      thumbnailSize: { width: thumb.width, height: thumb.height },
    });
    project.layers.clear(l1);
    expect(project.layers.readPixel(l1, 32, 32)).toEqual([0, 0, 0, 0]);

    const v3Bytes = await project.io.exportV3Bytes({ sledgeVersion: '3.0.0' });

    const reloaded = new ProjectSession();
    await reloaded.io.loadBytes(v3Bytes);
    expect(reloaded.io.sledgeVersion).toBe('3.0.0');
    expect(reloaded.snapshots.list.length).toBe(1);
    expect(reloaded.snapshots.getThumbnailRgba(snap.id)?.rgba).toEqual(thumb.rgba);

    // Restoring snapshot brings back the painted pixels as an undoable revision
    reloaded.snapshots.restore(snap.id);
    expect(reloaded.layers.readPixel(l1, 32, 32)).toEqual([12, 222, 88, 255]);

    // History clear + snapshot delete sweeps unreachable tiles via GC
    reloaded.layers.clear(l1);
    reloaded.snapshots.delete(snap.id);
    reloaded.history.clear();
    expect(reloaded.getStats().tileCount).toBe(0);
    expect(reloaded.getStats().blobCount).toBe(0);

    // BlendMode props check
    reloaded.layers.setProps(l1, { blendMode: BlendMode.screen });
    expect(reloaded.layers.get(l1)!.blendMode).toBe(BlendMode.screen);
  });

  it('sanitizes public HistoryRevision objects and supports discardCurrentRevision without leaving a redo entry', () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 128, height: 128 });
    const added = project.images.add({
      name: 'ref.png',
      bytes: new Uint8Array([1, 2, 3, 4]),
      mimeType: 'image/png',
      base: { width: 16, height: 16 },
      transform: { x: 10, y: 20, scaleX: 1, scaleY: 1, rotation: 0, flipX: false, flipY: false },
    });

    // Public history views must not expose internal state snapshots
    expect('state' in project.history.current).toBe(false);
    expect(project.history.timeline.every((rev) => !('state' in rev))).toBe(true);
    expect(project.history.getUndoRevisions().every((rev) => !('state' in rev))).toBe(true);

    const dragRev = project.images.update(added.item.id, {
      transform: { ...added.item.transform, x: 50, y: 60 },
    })!;
    expect(project.images.get(added.item.id)!.transform.x).toBe(50);

    // Mismatched ID is rejected
    expect(project.history.discardCurrentRevision('rev_nonexistent')).toBe(false);
    // Matching current tip revision is reverted and dropped from timeline (no redo entry left behind)
    expect(project.history.discardCurrentRevision(dragRev)).toBe(true);
    expect(project.images.get(added.item.id)!.transform.x).toBe(10);
    expect(project.history.canRedo).toBe(false);
    expect(project.history.getRedoRevisions()).toHaveLength(0);
    expect(project.history.timeline.every((rev) => rev.id !== dragRev)).toBe(true);

    // Cannot discard the initial revision at cursor 0
    project.history.clear();
    expect(project.history.discardCurrentRevision(project.history.currentId)).toBe(false);
  });

  it('preserves tiles on resetWithLayers, rejects duplicate layer IDs, and GCs truncated redo branches', () => {
    const project = new ProjectSession();
    project.io.initNew({ width: 64, height: 64 });
    const l1 = project.layers.activeId;

    const painted = new Uint8Array(64 * 64 * 4);
    painted.set([200, 40, 20, 255], 0);
    project.layers.replaceRgba(l1, painted);
    const savedSurface = project.layers.get(l1)!.surface;
    expect(project.getStats().tileCount).toBe(1);

    // Passing a surface from the same session into resetWithLayers must keep its tiles intact
    project.io.resetWithLayers([{ id: 'kept', name: 'Kept', surface: savedSurface }], { width: 64, height: 64 });
    expect(project.layers.readPixel('kept', 0, 0)).toEqual([200, 40, 20, 255]);

    // Passing a surface referencing tiles missing from this session must fail explicitly
    const other = new ProjectSession();
    other.io.initNew({ width: 64, height: 64 });
    const otherLayer = other.layers.activeId;
    const otherRgba = new Uint8Array(64 * 64 * 4);
    otherRgba.set([10, 20, 30, 255], 0);
    other.layers.replaceRgba(otherLayer, otherRgba);
    expect(() =>
      project.io.resetWithLayers([{ id: 'bad', name: 'Bad', surface: other.layers.get(otherLayer)!.surface }], { width: 64, height: 64 })
    ).toThrow(/missing tile/);

    // Duplicate IDs on add / reorder must be rejected
    expect(() => project.layers.add(0, { id: 'kept', name: 'Dup' })).toThrow(/duplicate layer id/);
    const added = project.layers.add(0, { id: 'second', name: 'Second' });
    expect(project.layers.reorder(['kept', 'kept'])).toBeUndefined();
    expect(project.layers.list.map((l) => l.id)).toEqual([added.layer.id, 'kept']);

    // Truncating a redo branch via a mayDropChunks:false commit (layers.add) must still GC dropped redo tiles
    const redoRgba = new Uint8Array(64 * 64 * 4);
    redoRgba.set([99, 88, 77, 255], 4);
    project.layers.replaceRgba(added.layer.id, redoRgba);
    expect(project.getStats().tileCount).toBe(2);
    expect(project.history.undo()).toBe(true);
    project.layers.add(0, { id: 'third', name: 'Third' });
    expect(project.getStats().tileCount).toBe(1);
  });
});
