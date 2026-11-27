import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import {
  AtlasData,
  BIT_EN,
  LensConfig,
  SE_LANGS,
  TreeMap,
  maskHasTarget,
} from '../types';
import { DIFF_COLORS, LANG_COLORS } from '../colors';

interface AtlasViewProps {
  atlas: AtlasData | null;
  tree: TreeMap;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onHover: (id: string | null) => void;
  lens: LensConfig;
}

interface Camera {
  tx: number;
  ty: number;
  scale: number;
}

export const AtlasView: React.FC<AtlasViewProps> = ({
  atlas,
  tree,
  selectedId,
  onSelect,
  onHover,
  lens,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 960, h: 640 });
  const [cam, setCam] = useState<Camera>({ tx: 0, ty: 0, scale: 1 });
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [showRegionLabels, setShowRegionLabels] = useState(true);
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; tx0: number; ty0: number; moved: boolean }>({
    active: false,
    startX: 0,
    startY: 0,
    tx0: 0,
    ty0: 0,
    moved: false,
  });

  // Fast ID -> index lookup for drawing WordNet parent/child edges & focusing selected node
  const idToIndex = useMemo(() => {
    const map = new Map<string, number>();
    if (!atlas) return map;
    for (let i = 0; i < atlas.ids.length; i++) {
      map.set(atlas.ids[i], i);
    }
    return map;
  }, [atlas]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 100 && height > 100) {
          setSize({ w: Math.floor(width), h: Math.floor(height) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Coordinate transforms: normalized [0,1] -> screen pixels
  const pad = 36;
  const worldToScreen = useCallback(
    (nx: number, ny: number, c: Camera = cam): [number, number] => {
      const plotW = Math.max(100, size.w - pad * 2);
      const plotH = Math.max(100, size.h - pad * 2);
      const side = Math.min(plotW, plotH);
      const ox = (size.w - side) / 2;
      const oy = (size.h - side) / 2;
      const bx = ox + nx * side;
      const by = oy + (1 - ny) * side;
      return [bx * c.scale + c.tx, by * c.scale + c.ty];
    },
    [size.w, size.h, cam]
  );

  // Render canvas whenever camera, size, lens, selection, or hover changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !atlas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(size.w * dpr);
    canvas.height = Math.floor(size.h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear dark cartographic ocean
    ctx.fillStyle = '#090e18';
    ctx.fillRect(0, 0, size.w, size.h);

    const plotW = Math.max(100, size.w - pad * 2);
    const plotH = Math.max(100, size.h - pad * 2);
    const side = Math.min(plotW, plotH);
    const ox = (size.w - side) / 2;
    const oy = (size.h - side) / 2;

    const { x, y, m } = atlas;
    const n = atlas.ids.length;
    const baseSize = Math.max(1.0, Math.min(2.6, 1.15 * Math.sqrt(cam.scale)));
    const hiSize = Math.max(2.6, Math.min(7.5, 3.0 * Math.sqrt(cam.scale)));

    // Pass 1: Estonian WordNet base meaning space (all 92k points)
    const bgAlpha = Math.max(0.04, Math.min(0.85, lens.bgOpacity));
    ctx.fillStyle = `rgba(100, 116, 139, ${bgAlpha.toFixed(2)})`;
    const enPts: number[] = [];

    // Highlight buckets collected during Pass 1 so we render them cleanly on top
    const highlightBuckets = new Map<string, number[]>();
    const addHighlight = (color: string, idx: number) => {
      let arr = highlightBuckets.get(color);
      if (!arr) {
        arr = [];
        highlightBuckets.set(color, arr);
      }
      arr.push(idx);
    };

    const enabledLangIdx = SE_LANGS.map((l, i) => (lens.enabledLangs[l] ? i : -1)).filter((i) => i >= 0);

    for (let i = 0; i < n; i++) {
      const sx = (ox + x[i] * side) * cam.scale + cam.tx;
      const sy = (oy + (1 - y[i]) * side) * cam.scale + cam.ty;
      if (sx < -8 || sx > size.w + 8 || sy < -8 || sy > size.h + 8) continue;

      const mask = m[i];

      if (lens.mode === 'heatmap') {
        if (maskHasTarget(mask, lens.heatmapTarget)) {
          addHighlight(LANG_COLORS[lens.heatmapTarget], i);
          continue;
        }
      } else if (lens.mode === 'diff') {
        const hasA = maskHasTarget(mask, lens.diffA);
        const hasB = maskHasTarget(mask, lens.diffB);
        if (hasA && hasB) {
          addHighlight(DIFF_COLORS.shared, i);
          continue;
        } else if (hasA) {
          addHighlight(DIFF_COLORS.onlyA, i);
          continue;
        } else if (hasB) {
          addHighlight(DIFF_COLORS.onlyB, i);
          continue;
        }
      } else {
        // 'languages' mode: plot each enabled South Estonian variety
        let matched = false;
        for (const li of enabledLangIdx) {
          if (mask & (1 << li)) {
            addHighlight(LANG_COLORS[SE_LANGS[li]], i);
            matched = true;
            break;
          }
        }
        if (matched) continue;
      }

      if (lens.showEnBackbone && (mask & BIT_EN)) {
        enPts.push(i);
      } else {
        ctx.fillRect(sx - baseSize / 2, sy - baseSize / 2, baseSize, baseSize);
      }
    }

    // Pass 1b: Optional English ILI backbone tint
    if (lens.showEnBackbone && enPts.length > 0) {
      ctx.fillStyle = `rgba(148, 163, 184, ${Math.min(0.9, bgAlpha + 0.14).toFixed(2)})`;
      for (const i of enPts) {
        const sx = (ox + x[i] * side) * cam.scale + cam.tx;
        const sy = (oy + (1 - y[i]) * side) * cam.scale + cam.ty;
        ctx.fillRect(sx - baseSize / 2, sy - baseSize / 2, baseSize, baseSize);
      }
    }

    // Pass 2: Soft radial glow under highlighted South Estonian "islands"
    for (const [color, idxs] of highlightBuckets.entries()) {
      // Soft halo pass when zoomed out
      if (idxs.length < 12000) {
        ctx.save();
        ctx.globalAlpha = 0.16;
        ctx.fillStyle = color;
        const haloR = hiSize * 2.4;
        for (const i of idxs) {
          const sx = (ox + x[i] * side) * cam.scale + cam.tx;
          const sy = (oy + (1 - y[i]) * side) * cam.scale + cam.ty;
          ctx.beginPath();
          ctx.arc(sx, sy, haloR, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // Crisp point pass
      ctx.fillStyle = color;
      for (const i of idxs) {
        const sx = (ox + x[i] * side) * cam.scale + cam.tx;
        const sy = (oy + (1 - y[i]) * side) * cam.scale + cam.ty;
        ctx.beginPath();
        ctx.arc(sx, sy, hiSize * 0.65, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Pass 3: Semantic region labels (auto-fade when zoomed in deeply)
    if (showRegionLabels && atlas.regions.length > 0) {
      const labelAlpha = cam.scale < 3 ? 0.78 : Math.max(0.18, 0.78 - (cam.scale - 3) * 0.12);
      ctx.font = '600 11px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (const r of atlas.regions) {
        const [sx, sy] = worldToScreen(r.x, r.y);
        if (sx < -60 || sx > size.w + 60 || sy < -30 || sy > size.h + 30) continue;
        const text = r.label;
        const tw = ctx.measureText(text).width;
        ctx.fillStyle = `rgba(9, 14, 24, ${(labelAlpha * 0.72).toFixed(2)})`;
        ctx.beginPath();
        ctx.roundRect(sx - tw / 2 - 6, sy - 9, tw + 12, 18, 5);
        ctx.fill();
        ctx.fillStyle = `rgba(226, 232, 240, ${labelAlpha.toFixed(2)})`;
        ctx.fillText(text, sx, sy);
      }
    }

    // Pass 4: WordNet hypernym/hyponym edges for selected synset
    if (selectedId && idToIndex.has(selectedId)) {
      const sIdx = idToIndex.get(selectedId)!;
      const [sx, sy] = worldToScreen(x[sIdx], y[sIdx]);
      const raw = tree[selectedId];
      if (raw) {
        // Parent edge (amber)
        const parId = raw[3];
        if (parId && idToIndex.has(parId)) {
          const pIdx = idToIndex.get(parId)!;
          const [px, py] = worldToScreen(x[pIdx], y[pIdx]);
          ctx.strokeStyle = 'rgba(251, 191, 36, 0.85)';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(px, py);
          ctx.stroke();
          ctx.fillStyle = '#fbbf24';
          ctx.beginPath();
          ctx.arc(px, py, 4, 0, Math.PI * 2);
          ctx.fill();
        }
        // Children edges (cyan)
        if (raw.length === 7) {
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
          ctx.lineWidth = 1.2;
          for (const cid of raw[5].slice(0, 40)) {
            const cIdx = idToIndex.get(cid);
            if (cIdx === undefined) continue;
            const [cx, cy] = worldToScreen(x[cIdx], y[cIdx]);
            ctx.beginPath();
            ctx.moveTo(sx, sy);
            ctx.lineTo(cx, cy);
            ctx.stroke();
            ctx.fillStyle = '#38bdf8';
            ctx.beginPath();
            ctx.arc(cx, cy, 3, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      // Selected reticle
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, 8, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Pass 5: Hovered tooltip marker
    if (hoveredIdx !== null) {
      const [hx, hy] = worldToScreen(x[hoveredIdx], y[hoveredIdx]);
      const sid = atlas.ids[hoveredIdx];
      const lbl = tree[sid]?.[0] || sid;
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(hx, hy, 6, 0, Math.PI * 2);
      ctx.stroke();

      ctx.font = '600 12px Inter, system-ui, sans-serif';
      const tw = ctx.measureText(lbl).width;
      const bx = Math.min(size.w - tw - 20, Math.max(10, hx + 12));
      const by = Math.max(14, hy - 22);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.4)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx - 6, by - 10, tw + 12, 22, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(lbl, bx, by + 1);
    }
  }, [atlas, size, cam, lens, selectedId, hoveredIdx, showRegionLabels, tree, idToIndex, worldToScreen]);

  // Nearest-point hit test
  const findNearest = useCallback(
    (mx: number, my: number): number | null => {
      if (!atlas) return null;
      const plotW = Math.max(100, size.w - pad * 2);
      const plotH = Math.max(100, size.h - pad * 2);
      const side = Math.min(plotW, plotH);
      const ox = (size.w - side) / 2;
      const oy = (size.h - side) / 2;
      const { x, y, m } = atlas;
      const n = atlas.ids.length;
      const maxDist2 = 14 * 14;
      let bestIdx = -1;
      let bestScore = Infinity;

      for (let i = 0; i < n; i++) {
        const sx = (ox + x[i] * side) * cam.scale + cam.tx;
        const sy = (oy + (1 - y[i]) * side) * cam.scale + cam.ty;
        const dx = sx - mx;
        const dy = sy - my;
        const d2 = dx * dx + dy * dy;
        if (d2 < maxDist2) {
          // Slightly prioritize South Estonian mapped points so they're easy to click
          const isSe = (m[i] & 0x7f) !== 0;
          const score = isSe ? d2 * 0.35 : d2;
          if (score < bestScore) {
            bestScore = score;
            bestIdx = i;
          }
        }
      }
      return bestIdx >= 0 ? bestIdx : null;
    },
    [atlas, size, cam]
  );

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.22 : 1 / 1.22;
    setCam((prev) => {
      const nextScale = Math.max(0.75, Math.min(40, prev.scale * factor));
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        tx: mx - (mx - prev.tx) * ratio,
        ty: my - (my - prev.ty) * ratio,
      };
    });
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      tx0: cam.tx,
      ty0: cam.ty,
      moved: false,
    };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragRef.current.moved = true;
      setCam((prev) => ({ ...prev, tx: dragRef.current.tx0 + dx, ty: dragRef.current.ty0 + dy }));
      return;
    }
    const idx = findNearest(e.clientX - rect.left, e.clientY - rect.top);
    setHoveredIdx(idx);
    onHover(idx !== null && atlas ? atlas.ids[idx] : null);
  };

  const handleMouseUp = (e: React.MouseEvent) => {
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    if (!wasMoved && atlas) {
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect) return;
      const idx = findNearest(e.clientX - rect.left, e.clientY - rect.top);
      if (idx !== null) {
        onSelect(atlas.ids[idx]);
      }
    }
  };

  const zoomBy = (factor: number) => {
    const cx = size.w / 2;
    const cy = size.h / 2;
    setCam((prev) => {
      const nextScale = Math.max(0.75, Math.min(40, prev.scale * factor));
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        tx: cx - (cx - prev.tx) * ratio,
        ty: cy - (cy - prev.ty) * ratio,
      };
    });
  };

  if (!atlas) {
    return (
      <div className="empty-atlas">
        <h3>Semantic Atlas not generated yet</h3>
        <p>Run <code>uv run --with numpy --with scikit-learn --with umap-learn scripts/embed_project.py</code> and then <code>make export-viz</code>.</p>
      </div>
    );
  }

  return (
    <div className="atlas-shell" ref={containerRef}>
      <canvas
        ref={canvasRef}
        className="atlas-canvas"
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          dragRef.current.active = false;
          setHoveredIdx(null);
          onHover(null);
        }}
      />

      <div className="atlas-controls">
        <button onClick={() => zoomBy(1.4)} title="Zoom in"><ZoomIn size={15} /></button>
        <button onClick={() => zoomBy(1 / 1.4)} title="Zoom out"><ZoomOut size={15} /></button>
        <button onClick={() => setCam({ tx: 0, ty: 0, scale: 1 })} title="Reset view"><Maximize2 size={15} /></button>
        <button
          className={showRegionLabels ? 'active' : ''}
          onClick={() => setShowRegionLabels((v) => !v)}
          title="Toggle semantic region labels"
          style={{ width: 'auto', padding: '0 8px', fontSize: 11 }}
        >
          Labels
        </button>
      </div>

      <div className="map-hint">
        Estonian WordNet meaning space (Voyage-4-Large UMAP · 92,492 synsets) · Scroll to zoom · Drag to pan · Click any dot to show hypernym/hyponym links
      </div>
    </div>
  );
};
