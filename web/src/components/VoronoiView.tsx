import React, { useCallback, useEffect, useRef, useState } from 'react';
import { hierarchy } from 'd3-hierarchy';
import { polygonArea, polygonCentroid, polygonContains } from 'd3-polygon';
import { voronoiTreemap, VoronoiHierarchyNode } from 'd3-voronoi-treemap';
import { ChevronRight, Home, Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import {
  LensConfig,
  NodeStats,
  SE_LANGS,
  TreeMap,
  getNodeStats,
  getTargetCount,
} from '../types';
import { LANG_COLORS, getCellColor } from '../colors';

interface VoronoiViewProps {
  tree: TreeMap;
  worldId: string;
  flyToTarget: { id: string; seq: number } | null;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onOpenGraph: (id: string) => void;
  onHover: (id: string | null) => void;
  lens: LensConfig;
}

interface LayoutDatum {
  id: string;
  label: string;
  enLabel: string;
  pos: string;
  stats: NodeStats;
  hasChildren: boolean;
  isTailGroup?: boolean;
  tailIds?: string[];
  value?: number;
  children?: LayoutDatum[];
}

interface CachedPoly {
  id: string;
  parentId: string;
  poly: [number, number][];
  area: number;
  cx: number;
  cy: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  label: string;
  enLabel: string;
  pos: string;
  stats: NodeStats;
  hasChildren: boolean;
  isTailGroup?: boolean;
  tailIds?: string[];
  depth: number;
}

interface Camera {
  tx: number;
  ty: number;
  scale: number;
}

const WORLD_W = 1000;
const WORLD_H = 680;
const MAX_SUB_CELLS = 34;
const SUBDIVIDE_AREA_PX = 26000; // ~160x160px on screen triggers recursive subdivision

function hashSeed(str: string): () => number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return function mulberry32() {
    h += 0x6d2b79f5;
    let t = Math.imul(h ^ (h >>> 15), 1 | h);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeWorldClip(w: number, h: number, r = 28): [number, number][] {
  const pts: [number, number][] = [];
  const steps = 6;
  const corners: [number, number, number, number][] = [
    [w - r, r, -Math.PI / 2, 0],
    [w - r, h - r, 0, Math.PI / 2],
    [r, h - r, Math.PI / 2, Math.PI],
    [r, r, Math.PI, (3 * Math.PI) / 2],
  ];
  for (const [cx, cy, a0, a1] of corners) {
    for (let i = 0; i <= steps; i++) {
      const a = a0 + ((a1 - a0) * i) / steps;
      pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
    }
  }
  return pts;
}

function polyBounds(poly: [number, number][]) {
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of poly) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { minX, maxX, minY, maxY };
}

function sumStats(list: NodeStats[]): NodeStats {
  const acc: NodeStats = {
    total: 0, en: 0, any_se: 0,
    vro: 0, mulgi: 0, seto: 0, tartu: 0, lutsi: 0, leivu: 0, kraasna: 0,
    gap: 0,
  };
  for (const s of list) {
    acc.total += s.total;
    acc.en += s.en;
    acc.any_se += s.any_se;
    acc.vro += s.vro;
    acc.mulgi += s.mulgi;
    acc.seto += s.seto;
    acc.tartu += s.tartu;
    acc.lutsi += s.lutsi;
    acc.leivu += s.leivu;
    acc.kraasna += s.kraasna;
    acc.gap += s.gap;
  }
  return acc;
}

function computeFitCamera(viewW: number, viewH: number, minX: number, maxX: number, minY: number, maxY: number, fillRatio = 0.92): Camera {
  const bw = Math.max(1e-6, maxX - minX);
  const bh = Math.max(1e-6, maxY - minY);
  const scale = Math.min((viewW * fillRatio) / bw, (viewH * fillRatio) / bh);
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  return {
    scale,
    tx: viewW / 2 - cx * scale,
    ty: viewH / 2 - cy * scale,
  };
}

export const VoronoiView: React.FC<VoronoiViewProps> = ({
  tree,
  worldId,
  flyToTarget,
  selectedId,
  onSelect,
  onOpenGraph,
  onHover,
  lens,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 960, h: 640 });
  const [cam, setCam] = useState<Camera>(() => computeFitCamera(960, 640, 0, WORLD_W, 0, WORLD_H, 0.94));
  const camRef = useRef<Camera>(cam);
  camRef.current = cam;
  const [isDragging, setIsDragging] = useState(false);
  const [hoveredPolyId, setHoveredPolyId] = useState<string | null>(null);
  const [centerPath, setCenterPath] = useState<{ id: string; label: string }[]>([{ id: worldId, label: 'World' }]);
  const [subdivideTick, setSubdivideTick] = useState(0);

  // Persistent polygon caches across pan/zoom frames
  const childrenCacheRef = useRef<Map<string, CachedPoly[]>>(new Map());
  const polyByIdRef = useRef<Map<string, CachedPoly>>(new Map());
  const visibleLeavesRef = useRef<CachedPoly[]>([]);
  const animRef = useRef<number | null>(null);
  const didInitFitRef = useRef(false);

  const dragRef = useRef({
    active: false,
    startX: 0,
    startY: 0,
    tx0: 0,
    ty0: 0,
    moved: false,
  });

  // Resize observer
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 120 && height > 120) {
          const nw = Math.floor(width);
          const nh = Math.floor(height);
          setSize({ w: nw, h: nh });
          if (!didInitFitRef.current) {
            didInitFitRef.current = true;
            setCam(computeFitCamera(nw, nh, 0, WORLD_W, 0, WORLD_H, 0.94));
          }
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Subdivide any parent polygon into its Voronoi children (normalized to 1000px for deep-zoom numerical stability!)
  const subdivide = useCallback(
    (parent: CachedPoly): CachedPoly[] => {
      const existing = childrenCacheRef.current.get(parent.id);
      if (existing) return existing;

      const raw = tree[parent.id];
      const childIds = parent.isTailGroup
        ? parent.tailIds ?? []
        : raw && raw.length === 7
          ? raw[5]
          : [];

      if (childIds.length === 0) {
        childrenCacheRef.current.set(parent.id, []);
        return [];
      }

      // Single child inherits the parent's exact polygon directly
      if (childIds.length === 1) {
        const cid = childIds[0];
        const craw = tree[cid];
        const cstats = getNodeStats(craw);
        const item: CachedPoly = {
          id: cid,
          parentId: parent.id,
          poly: parent.poly,
          area: parent.area,
          cx: parent.cx,
          cy: parent.cy,
          minX: parent.minX,
          maxX: parent.maxX,
          minY: parent.minY,
          maxY: parent.maxY,
          label: craw[0],
          enLabel: craw[1],
          pos: craw[2],
          stats: cstats,
          hasChildren: craw.length === 7 && craw[5].length > 0,
          depth: parent.depth + 1,
        };
        childrenCacheRef.current.set(parent.id, [item]);
        polyByIdRef.current.set(cid, item);
        return [item];
      }

      const directIds = childIds.length > MAX_SUB_CELLS ? childIds.slice(0, MAX_SUB_CELLS - 1) : childIds;
      const overflowIds = childIds.length > MAX_SUB_CELLS ? childIds.slice(MAX_SUB_CELLS - 1) : [];

      const items: LayoutDatum[] = directIds.map((cid) => {
        const craw = tree[cid];
        const cstats = getNodeStats(craw);
        return {
          id: cid,
          label: craw[0],
          enLabel: craw[1],
          pos: craw[2],
          stats: cstats,
          hasChildren: craw.length === 7 && craw[5].length > 0,
          value: Math.max(1, cstats.total),
        };
      });

      if (overflowIds.length > 0) {
        const tailStats = sumStats(overflowIds.map((oid) => getNodeStats(tree[oid])));
        items.push({
          id: `__tail_${parent.id}_${overflowIds.length}`,
          label: `+${overflowIds.length} smaller`,
          enLabel: `${tailStats.total.toLocaleString()} synsets`,
          pos: parent.pos,
          stats: tailStats,
          hasChildren: true,
          isTailGroup: true,
          tailIds: overflowIds,
          value: Math.max(1, tailStats.total),
        });
      }

      // Normalize parent polygon to [0..1000] so Voronoi works cleanly even at depth 12 / 5000x zoom
      const bw = Math.max(1e-9, parent.maxX - parent.minX);
      const bh = Math.max(1e-9, parent.maxY - parent.minY);
      const normScale = 1000 / Math.max(bw, bh);
      const normClip: [number, number][] = parent.poly.map(([px, py]) => [
        (px - parent.minX) * normScale,
        (py - parent.minY) * normScale,
      ]);

      const rootDatum: LayoutDatum = {
        id: parent.id,
        label: parent.label,
        enLabel: parent.enLabel,
        pos: parent.pos,
        stats: parent.stats,
        hasChildren: true,
        children: items,
      };

      const hRoot = hierarchy<LayoutDatum>(rootDatum).sum((d) => (d.children ? 0 : d.value ?? 1));
      try {
        const layout = voronoiTreemap()
          .clip(normClip)
          .convergenceRatio(0.02)
          .maxIterationCount(35)
          .minWeightRatio(0.0025)
          .prng(hashSeed(parent.id));
        layout(hRoot);
      } catch {
        childrenCacheRef.current.set(parent.id, []);
        return [];
      }

      const vRoot = hRoot as VoronoiHierarchyNode<LayoutDatum>;
      const result: CachedPoly[] = [];
      for (const child of (vRoot.children ?? []) as VoronoiHierarchyNode<LayoutDatum>[]) {
        if (!child.polygon || child.polygon.length < 3) continue;
        // Transform back to canonical world coordinates
        const worldPoly: [number, number][] = child.polygon.map(([nx, ny]) => [
          parent.minX + nx / normScale,
          parent.minY + ny / normScale,
        ]);
        const area = Math.abs(polygonArea(worldPoly));
        if (area <= 1e-12) continue;
        const [cx, cy] = polygonCentroid(worldPoly);
        const b = polyBounds(worldPoly);
        const cp: CachedPoly = {
          id: child.data.id,
          parentId: parent.id,
          poly: worldPoly,
          area,
          cx,
          cy,
          minX: b.minX,
          maxX: b.maxX,
          minY: b.minY,
          maxY: b.maxY,
          label: child.data.label,
          enLabel: child.data.enLabel,
          pos: child.data.pos,
          stats: child.data.stats,
          hasChildren: child.data.hasChildren,
          isTailGroup: child.data.isTailGroup,
          tailIds: child.data.tailIds,
          depth: parent.depth + 1,
        };
        result.push(cp);
        if (!cp.isTailGroup) {
          polyByIdRef.current.set(cp.id, cp);
        }
      }

      childrenCacheRef.current.set(parent.id, result);
      return result;
    },
    [tree]
  );

  // Initialize root World polygon once
  const worldPolyRef = useRef<CachedPoly | null>(null);
  useEffect(() => {
    childrenCacheRef.current.clear();
    polyByIdRef.current.clear();
    const raw = tree[worldId];
    if (!raw) return;
    const poly = makeWorldClip(WORLD_W, WORLD_H, 26);
    const wp: CachedPoly = {
      id: worldId,
      parentId: '',
      poly,
      area: Math.abs(polygonArea(poly)),
      cx: WORLD_W / 2,
      cy: WORLD_H / 2,
      minX: 0,
      maxX: WORLD_W,
      minY: 0,
      maxY: WORLD_H,
      label: 'World',
      enLabel: '',
      pos: 'root',
      stats: getNodeStats(raw),
      hasChildren: true,
      depth: 0,
    };
    worldPolyRef.current = wp;
    polyByIdRef.current.set(worldId, wp);
    subdivide(wp);
    setSubdivideTick((t) => t + 1);
  }, [tree, worldId, subdivide]);

  // Smoothly animate camera to target (reads camRef directly so React StrictMode never spawns duplicate RAF loops)
  const animateToCamera = useCallback((target: Camera, durationMs = 300) => {
    if (animRef.current !== null) {
      cancelAnimationFrame(animRef.current);
      animRef.current = null;
    }
    const startCam = { ...camRef.current };
    const startTime = performance.now();
    const step = (now: number) => {
      const rawT = Math.min(1, (now - startTime) / durationMs);
      const t = 1 - Math.pow(1 - rawT, 3); // cubic ease-out
      const logScale = Math.log(startCam.scale) + (Math.log(target.scale) - Math.log(startCam.scale)) * t;
      const scale = Math.exp(logScale);
      const sCx = (size.w / 2 - startCam.tx) / startCam.scale;
      const sCy = (size.h / 2 - startCam.ty) / startCam.scale;
      const eCx = (size.w / 2 - target.tx) / target.scale;
      const eCy = (size.h / 2 - target.ty) / target.scale;
      const cx = sCx + (eCx - sCx) * t;
      const cy = sCy + (eCy - sCy) * t;
      const nextCam: Camera = {
        scale,
        tx: size.w / 2 - cx * scale,
        ty: size.h / 2 - cy * scale,
      };
      camRef.current = nextCam;
      setCam(nextCam);
      if (rawT < 1) {
        animRef.current = requestAnimationFrame(step);
      } else {
        animRef.current = null;
      }
    };
    animRef.current = requestAnimationFrame(step);
  }, [size.w, size.h]);

  // Fly to any synset ID (walks from World down, subdividing along the path if needed!)
  const flyToNodeId = useCallback(
    (targetId: string) => {
      if (targetId === worldId) {
        animateToCamera(computeFitCamera(size.w, size.h, 0, WORLD_W, 0, WORLD_H, 0.94));
        return;
      }
      // Build ancestor path from worldId -> targetId
      const chain: string[] = [];
      let cur: string | undefined = targetId;
      const seen = new Set<string>();
      while (cur && tree[cur] && !seen.has(cur)) {
        seen.add(cur);
        chain.push(cur);
        const par: string = tree[cur][3];
        cur = par || undefined;
      }
      chain.reverse();

      // Ensure every polygon along the chain is computed
      let currentPoly: CachedPoly | undefined = worldPolyRef.current ?? undefined;
      for (let i = 1; i < chain.length && currentPoly; i++) {
        const nextId = chain[i];
        let kids = subdivide(currentPoly);
        let found = kids.find((k) => k.id === nextId);
        // If hidden inside a tail group, unwrap the tail group(s) until found
        while (!found) {
          const tail = kids.find((k) => k.isTailGroup && k.tailIds?.includes(nextId));
          if (!tail) break;
          kids = subdivide(tail);
          found = kids.find((k) => k.id === nextId);
        }
        if (found) currentPoly = found;
        else break;
      }

      if (currentPoly) {
        const fillRatio = currentPoly.hasChildren ? 0.78 : 0.45;
        animateToCamera(
          computeFitCamera(size.w, size.h, currentPoly.minX, currentPoly.maxX, currentPoly.minY, currentPoly.maxY, fillRatio)
        );
      }
    },
    [tree, worldId, subdivide, animateToCamera, size.w, size.h]
  );

  // Respond to external flyToTarget (from Search or Inspector) — strictly once per seq!
  const lastHandledFlySeqRef = useRef<number>(-1);
  useEffect(() => {
    if (flyToTarget && flyToTarget.seq !== lastHandledFlySeqRef.current) {
      lastHandledFlySeqRef.current = flyToTarget.seq;
      flyToNodeId(flyToTarget.id);
    }
  }, [flyToTarget, flyToNodeId]);

  // Main Canvas Render Loop (Frustum Culling + Continuous Recursive Subdivision)
  useEffect(() => {
    const canvas = canvasRef.current;
    const worldPoly = worldPolyRef.current;
    if (!canvas || !worldPoly) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(size.w * dpr);
    canvas.height = Math.floor(size.h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear ocean background
    ctx.fillStyle = '#070b14';
    ctx.fillRect(0, 0, size.w, size.h);

    const leaves: CachedPoly[] = [];
    const containers: CachedPoly[] = [];
    let newSubdivisions = 0;
    const MAX_NEW_SUBS_PER_FRAME = 5;
    let needsMoreFrames = false;

    // Collect visible polygons via recursive LOD traversal
    const visit = (node: CachedPoly) => {
      // Frustum cull in screen space
      const sx0 = node.minX * cam.scale + cam.tx;
      const sx1 = node.maxX * cam.scale + cam.tx;
      const sy0 = node.minY * cam.scale + cam.ty;
      const sy1 = node.maxY * cam.scale + cam.ty;
      if (sx1 < -20 || sx0 > size.w + 20 || sy1 < -20 || sy0 > size.h + 20) return;

      const screenArea = node.area * cam.scale * cam.scale;
      const shouldSubdivide = node.hasChildren && (node.depth === 0 || screenArea > SUBDIVIDE_AREA_PX);

      if (shouldSubdivide) {
        let kids = childrenCacheRef.current.get(node.id);
        if (!kids) {
          if (newSubdivisions < MAX_NEW_SUBS_PER_FRAME) {
            kids = subdivide(node);
            newSubdivisions++;
          } else {
            needsMoreFrames = true;
            leaves.push(node);
            return;
          }
        }
        if (kids.length > 0) {
          if (node.depth > 0) containers.push(node);
          for (const k of kids) visit(k);
          return;
        }
      }

      leaves.push(node);
    };

    visit(worldPoly);
    visibleLeavesRef.current = leaves;

    // Compute maxRate across visible leaves for auto-scaled Heatmap / Diff contrast
    let maxRateInView = 0.001;
    for (const p of leaves) {
      const denom = Math.max(1, p.stats.total);
      if (lens.mode === 'heatmap') {
        const r = getTargetCount(p.stats, lens.heatmapTarget) / denom;
        if (r > maxRateInView) maxRateInView = r;
      } else if (lens.mode === 'diff') {
        const r = (getTargetCount(p.stats, lens.diffA) + getTargetCount(p.stats, lens.diffB)) / denom;
        if (r > maxRateInView) maxRateInView = r;
      } else {
        const r = p.stats.any_se / denom;
        if (r > maxRateInView) maxRateInView = r;
      }
    }

    // Pass 1: Draw all visible leaf polygons (fills + borders)
    for (const p of leaves) {
      const { fill, stroke } = getCellColor(p.stats, lens, maxRateInView);
      const isHovered = hoveredPolyId === p.id;
      const isSelected = selectedId === p.id;

      ctx.beginPath();
      for (let i = 0; i < p.poly.length; i++) {
        const sx = p.poly[i][0] * cam.scale + cam.tx;
        const sy = p.poly[i][1] * cam.scale + cam.ty;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.closePath();

      ctx.fillStyle = fill;
      ctx.fill();
      if (isHovered) {
        ctx.fillStyle = 'rgba(255, 255, 255, 0.09)';
        ctx.fill();
      }

      ctx.strokeStyle = isSelected ? '#ffffff' : isHovered ? '#e2e8f0' : stroke;
      ctx.lineWidth = isSelected ? 2.4 : isHovered ? 1.8 : 1.0;
      ctx.stroke();
    }

    // Pass 2: Draw stronger parent/continent borders around subdivided containers so hierarchy is crystal clear
    for (const c of containers) {
      ctx.beginPath();
      for (let i = 0; i < c.poly.length; i++) {
        const sx = c.poly[i][0] * cam.scale + cam.tx;
        const sy = c.poly[i][1] * cam.scale + cam.ty;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.closePath();
      ctx.strokeStyle = c.depth === 1 ? 'rgba(226, 232, 240, 0.45)' : 'rgba(148, 163, 184, 0.28)';
      ctx.lineWidth = c.depth === 1 ? 2.0 : 1.3;
      ctx.stroke();
    }

    // Pass 3: Labels + 7 Fixed-Position Language Dots (in Languages mode) OR Clean Heatmap/Diff metric
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (const p of leaves) {
      const screenArea = p.area * cam.scale * cam.scale;
      if (screenArea < 1600) continue;

      const screenW = (p.maxX - p.minX) * cam.scale;
      const screenH = (p.maxY - p.minY) * cam.scale;
      if (screenW < 48 || screenH < 30) continue;

      const sx = p.cx * cam.scale + cam.tx;
      const sy = p.cy * cam.scale + cam.ty;
      if (sx < -40 || sx > size.w + 40 || sy < -40 || sy > size.h + 40) continue;

      const { badgeText, isHole } = getCellColor(p.stats, lens, maxRateInView);
      const fontSize = screenArea > 20000 ? 13.5 : screenArea > 7500 ? 11.5 : 10;
      const maxChars = Math.max(5, Math.floor((screenW * 0.66) / (fontSize * 0.56)));
      const title = p.label.length > maxChars ? p.label.slice(0, maxChars - 1) + '…' : p.label;

      const showEn = screenH > 62 && screenW > 86 && Boolean(p.enLabel);
      const showDetailRow = screenH > 46 && screenW > 64;

      // Label with crisp dark halo
      ctx.font = `${isHole ? '600' : '700'} ${fontSize}px Inter, system-ui, sans-serif`;
      ctx.lineJoin = 'round';
      ctx.lineWidth = 3.2;
      ctx.strokeStyle = 'rgba(7, 11, 20, 0.88)';
      const titleY = sy - (showDetailRow ? 8 : 0);
      ctx.strokeText(title, sx, titleY);
      ctx.fillStyle = isHole ? '#94a3b8' : '#f8fafc';
      ctx.fillText(title, sx, titleY);

      if (showEn) {
        const enText = p.enLabel.length > maxChars + 2 ? p.enLabel.slice(0, maxChars + 1) + '…' : p.enLabel;
        ctx.font = '500 10px Inter, system-ui, sans-serif';
        ctx.lineWidth = 2.5;
        ctx.strokeText(enText, sx, titleY + 13);
        ctx.fillStyle = '#cbd5e1';
        ctx.fillText(enText, sx, titleY + 13);
      }

      if (showDetailRow) {
        const detailY = titleY + (showEn ? 26 : 15);

        if (lens.mode === 'languages') {
          // 7 Fixed-Position Language Presence Dots: Võr · Mul · Set · Tar · Lut · Lei · Kra
          const dotSpacing = Math.min(11, (screenW * 0.52) / 7);
          const startX = sx - ((SE_LANGS.length - 1) * dotSpacing) / 2;
          for (let li = 0; li < SE_LANGS.length; li++) {
            const lang = SE_LANGS[li];
            const dx = startX + li * dotSpacing;
            const count = p.stats[lang];
            const enabled = lens.enabledLangs[lang];

            if (count > 0 && enabled) {
              // Scale dot radius slightly by share among SE-mapped synsets in this branch
              const rel = p.stats.any_se > 0 ? count / p.stats.any_se : 0;
              const r = 2.6 + rel * 1.4;
              ctx.beginPath();
              ctx.arc(dx, detailY, r, 0, Math.PI * 2);
              ctx.fillStyle = LANG_COLORS[lang];
              ctx.fill();
              ctx.strokeStyle = 'rgba(7, 11, 20, 0.85)';
              ctx.lineWidth = 1;
              ctx.stroke();
            } else {
              // Dim hollow ring = missing in this language (lexical hole!)
              ctx.beginPath();
              ctx.arc(dx, detailY, 2.2, 0, Math.PI * 2);
              ctx.strokeStyle = enabled ? 'rgba(148, 163, 184, 0.32)' : 'rgba(148, 163, 184, 0.12)';
              ctx.lineWidth = 1;
              ctx.stroke();
            }
          }
          if (screenH > 72) {
            ctx.font = '600 9.5px Inter, system-ui, sans-serif';
            ctx.lineWidth = 2.2;
            ctx.strokeStyle = 'rgba(7, 11, 20, 0.88)';
            const countTxt = `${p.stats.any_se} / ${p.stats.total.toLocaleString()}`;
            ctx.strokeText(countTxt, sx, detailY + 12);
            ctx.fillStyle = '#94a3b8';
            ctx.fillText(countTxt, sx, detailY + 12);
          }
        } else {
          // Heatmap & A vs B Diff: clean, uncluttered metric badge
          ctx.font = '600 10px Inter, system-ui, sans-serif';
          ctx.lineWidth = 2.5;
          ctx.strokeStyle = 'rgba(7, 11, 20, 0.88)';
          const subTxt = `${badgeText} · ${p.stats.total.toLocaleString()}`;
          ctx.strokeText(subTxt, sx, detailY);
          ctx.fillStyle = isHole ? '#64748b' : '#e2e8f0';
          ctx.fillText(subTxt, sx, detailY);
        }
      }
    }

    // Update live breadcrumb from the polygon currently under the viewport center
    const centerWx = (size.w / 2 - cam.tx) / cam.scale;
    const centerWy = (size.h / 2 - cam.ty) / cam.scale;
    let centerLeaf: CachedPoly | null = null;
    for (const p of leaves) {
      if (centerWx >= p.minX && centerWx <= p.maxX && centerWy >= p.minY && centerWy <= p.maxY) {
        if (polygonContains(p.poly, [centerWx, centerWy])) {
          centerLeaf = p;
          break;
        }
      }
    }
    if (centerLeaf && !centerLeaf.isTailGroup) {
      const path: { id: string; label: string }[] = [];
      let cur: string | undefined = centerLeaf.parentId || worldId;
      const seen = new Set<string>();
      while (cur && tree[cur] && !seen.has(cur)) {
        seen.add(cur);
        path.push({ id: cur, label: cur === worldId ? 'World' : tree[cur][0] });
        const par: string = tree[cur][3];
        cur = par || undefined;
      }
      path.reverse();
      setCenterPath((prev) => {
        if (prev.length === path.length && prev.every((item, i) => item.id === path[i].id)) return prev;
        return path;
      });
    }

    // If more polygons need lazy subdivision, continue smoothly on next animation frame
    if (needsMoreFrames) {
      const raf = requestAnimationFrame(() => setSubdivideTick((t) => t + 1));
      return () => cancelAnimationFrame(raf);
    }
  }, [size, cam, lens, hoveredPolyId, selectedId, subdivide, subdivideTick, tree, worldId]);

  // Hit-test visible leaf polygon under mouse
  const hitTest = useCallback(
    (mx: number, my: number): CachedPoly | null => {
      const wx = (mx - cam.tx) / cam.scale;
      const wy = (my - cam.ty) / cam.scale;
      for (const p of visibleLeavesRef.current) {
        if (wx >= p.minX && wx <= p.maxX && wy >= p.minY && wy <= p.maxY) {
          if (polygonContains(p.poly, [wx, wy])) return p;
        }
      }
      return null;
    },
    [cam]
  );

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    if (animRef.current) {
      cancelAnimationFrame(animRef.current);
      animRef.current = null;
    }
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.2 : 1 / 1.2;
    setCam((prev) => {
      const nextScale = Math.max(0.4, Math.min(5000, prev.scale * factor));
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        tx: mx - (mx - prev.tx) * ratio,
        ty: my - (my - prev.ty) * ratio,
      };
    });
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    if (animRef.current) {
      cancelAnimationFrame(animRef.current);
      animRef.current = null;
    }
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
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
        if (!dragRef.current.moved) {
          dragRef.current.moved = true;
          setIsDragging(true);
        }
        setCam((prev) => ({
          ...prev,
          tx: dragRef.current.tx0 + dx,
          ty: dragRef.current.ty0 + dy,
        }));
      }
      return;
    }
    const hit = hitTest(e.clientX - rect.left, e.clientY - rect.top);
    const nextId = hit ? hit.id : null;
    setHoveredPolyId(nextId);
    onHover(hit && !hit.isTailGroup ? hit.id : null);
  };

  const handleMouseUp = (e: React.MouseEvent) => {
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    setIsDragging(false);
    if (!wasMoved) {
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect) return;
      const hit = hitTest(e.clientX - rect.left, e.clientY - rect.top);
      if (hit && !hit.isTailGroup) {
        onSelect(hit.id);
      }
    }
  };

  const handleDoubleClick = (e: React.MouseEvent) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const hit = hitTest(e.clientX - rect.left, e.clientY - rect.top);
    if (hit) {
      if (!hit.isTailGroup) onSelect(hit.id);
      if (!hit.hasChildren && !hit.isTailGroup) {
        onOpenGraph(hit.id);
        return;
      }
      animateToCamera(computeFitCamera(size.w, size.h, hit.minX, hit.maxX, hit.minY, hit.maxY, 0.72));
    }
  };

  const zoomBy = (factor: number) => {
    const cx = size.w / 2;
    const cy = size.h / 2;
    setCam((prev) => {
      const nextScale = Math.max(0.4, Math.min(5000, prev.scale * factor));
      const ratio = nextScale / prev.scale;
      return {
        scale: nextScale,
        tx: cx - (cx - prev.tx) * ratio,
        ty: cy - (cy - prev.ty) * ratio,
      };
    });
  };

  return (
    <div className="voronoi-shell">
      {/* Live "You Are Here" Breadcrumb Bar (click any ancestor to smoothly fly out) */}
      <div className="voronoi-topbar">
        <div className="breadcrumbs">
          {centerPath.map((b, idx) => (
            <React.Fragment key={b.id}>
              {idx > 0 && <ChevronRight size={14} className="crumb-sep" />}
              <button
                className={`crumb-btn ${idx === centerPath.length - 1 ? 'active' : ''}`}
                onClick={() => flyToNodeId(b.id)}
              >
                {idx === 0 && <Home size={13} style={{ marginRight: 4 }} />}
                {b.label}
              </button>
            </React.Fragment>
          ))}
        </div>

        <div className="zoom-readout">
          {cam.scale >= 10 ? `${Math.round(cam.scale)}×` : `${cam.scale.toFixed(1)}×`}
        </div>
      </div>

      {/* Continuous Zoomable Canvas */}
      <div className="voronoi-canvas-wrap" ref={containerRef}>
        <canvas
          ref={canvasRef}
          className={`voronoi-canvas ${isDragging ? 'dragging' : ''}`}
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onDoubleClick={handleDoubleClick}
          onMouseLeave={() => {
            dragRef.current.active = false;
            setIsDragging(false);
            setHoveredPolyId(null);
            onHover(null);
          }}
        />

        <div className="atlas-controls">
          <button onClick={() => zoomBy(1.5)} title="Zoom in"><ZoomIn size={15} /></button>
          <button onClick={() => zoomBy(1 / 1.5)} title="Zoom out"><ZoomOut size={15} /></button>
          <button onClick={() => flyToNodeId(worldId)} title="Reset to World view"><Maximize2 size={15} /></button>
        </div>

        <div className="map-hint">
          Scroll to zoom smoothly into sub-concepts · Drag to pan anywhere · Double-click to fly into a region · Click to pin in Inspector
        </div>
      </div>
    </div>
  );
};
