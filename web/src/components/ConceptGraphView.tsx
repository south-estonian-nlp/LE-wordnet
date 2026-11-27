import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Globe2,
  Hexagon,
  Maximize2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  LensConfig,
  NodeStats,
  RelationsMap,
  SE_LANGS,
  TreeMap,
  getNodeStats,
  getTargetCount,
} from '../types';
import { LANG_COLORS, getCellColor } from '../colors';

interface ConceptGraphViewProps {
  tree: TreeMap;
  worldId: string;
  relations: RelationsMap | null;
  centerId: string;
  onCenterChange: (id: string) => void;
  onLocateVoronoi: (id: string) => void;
  onLocateAtlas: (id: string) => void;
  onHover: (id: string | null) => void;
  lens: LensConfig;
}

type Sector = 'center' | 'parent' | 'child' | 'similar' | 'domain';

interface SimNode {
  id: string;
  label: string;
  enLabel: string;
  pos: string;
  stats: NodeStats;
  sector: Sector;
  isCenter: boolean;
  r: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
}

interface SimEdge {
  src: string;
  tgt: string;
  relLabel: string;
  relColor: string;
  isCrossEdge?: boolean;
}

interface Camera {
  tx: number;
  ty: number;
  scale: number;
}

const REL_META: Record<string, { label: string; color: string; sector: Sector }> = {
  hypernym: { label: 'hypernym', color: '#fbbf24', sector: 'parent' },
  hyp2: { label: 'hypernym', color: '#fbbf24', sector: 'parent' },
  hyponym: { label: 'hyponym', color: '#38bdf8', sector: 'child' },
  sim: { label: 'similar', color: '#a855f7', sector: 'similar' },
  also: { label: 'see also', color: '#c084fc', sector: 'similar' },
  ant: { label: 'antonym', color: '#f43f5e', sector: 'similar' },
  mero: { label: 'part of', color: '#10b981', sector: 'domain' },
  holo: { label: 'whole of', color: '#34d399', sector: 'domain' },
  dom: { label: 'domain', color: '#64748b', sector: 'domain' },
  hdom: { label: 'domain', color: '#64748b', sector: 'domain' },
  caus: { label: 'causes', color: '#fb923c', sector: 'domain' },
  causby: { label: 'caused by', color: '#fb923c', sector: 'domain' },
  agnt: { label: 'agent', color: '#94a3b8', sector: 'domain' },
  role: { label: 'role', color: '#94a3b8', sector: 'domain' },
  inv: { label: 'involved', color: '#94a3b8', sector: 'domain' },
  state: { label: 'state', color: '#94a3b8', sector: 'domain' },
};

export const ConceptGraphView: React.FC<ConceptGraphViewProps> = ({
  tree,
  worldId,
  relations,
  centerId,
  onCenterChange,
  onLocateVoronoi,
  onLocateAtlas,
  onHover,
  lens,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 960, h: 640 });
  const [cam, setCam] = useState<Camera>({ tx: 0, ty: 0, scale: 1 });
  const camRef = useRef<Camera>(cam);
  camRef.current = cam;

  const [history, setHistory] = useState<string[]>([centerId]);
  const [histIdx, setHistIdx] = useState(0);
  const [showTreeRels, setShowTreeRels] = useState(true);
  const [showSimilarRels, setShowSimilarRels] = useState(true);
  const [showDomainRels, setShowDomainRels] = useState(true);
  const [cursorStyle, setCursorStyle] = useState<'grab' | 'grabbing' | 'pointer'>('grab');

  // Physics simulation state in refs for buttery 60fps canvas animation
  const nodesRef = useRef<SimNode[]>([]);
  const edgesRef = useRef<SimEdge[]>([]);
  const hoveredIdRef = useRef<string | null>(null);
  const lensRef = useRef<LensConfig>(lens);
  lensRef.current = lens;
  const maxRateRef = useRef<number>(0.01);

  const dragRef = useRef<{
    mode: 'none' | 'pan' | 'node';
    nodeId: string | null;
    startX: number;
    startY: number;
    tx0: number;
    ty0: number;
    moved: boolean;
  }>({
    mode: 'none',
    nodeId: null,
    startX: 0,
    startY: 0,
    tx0: 0,
    ty0: 0,
    moved: false,
  });

  // Track click history
  useEffect(() => {
    setHistory((prev) => {
      if (prev[histIdx] === centerId) return prev;
      const next = prev.slice(0, histIdx + 1);
      next.push(centerId);
      setHistIdx(next.length - 1);
      return next;
    });
  }, [centerId]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 120 && height > 120) {
          setSize({ w: Math.floor(width), h: Math.floor(height) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const jumpHistory = (nextIdx: number) => {
    if (nextIdx < 0 || nextIdx >= history.length) return;
    setHistIdx(nextIdx);
    onCenterChange(history[nextIdx]);
  };

  // Build graph topology & initialize/preserve node positions for organic morphing!
  const { centerLabel, hiddenChildren } = useMemo(() => {
    const effectiveId = tree[centerId] ? centerId : worldId;
    const raw = tree[effectiveId];
    const prevPos = new Map<string, { x: number; y: number; vx: number; vy: number }>();
    for (const n of nodesRef.current) {
      prevPos.set(n.id, { x: n.x, y: n.y, vx: n.vx, vy: n.vy });
    }

    const newNodes: SimNode[] = [];
    const newEdges: SimEdge[] = [];
    const nodeSet = new Set<string>([effectiveId]);

    const cStats = getNodeStats(raw);
    const cLabel = effectiveId === worldId ? 'World (EstWN Root)' : raw[0];
    const oldCenter = prevPos.get(effectiveId);
    newNodes.push({
      id: effectiveId,
      label: cLabel,
      enLabel: raw[1],
      pos: raw[2],
      stats: cStats,
      sector: 'center',
      isCenter: true,
      r: 22,
      x: oldCenter ? oldCenter.x * 0.25 : 0,
      y: oldCenter ? oldCenter.y * 0.25 : 0,
      vx: 0,
      vy: 0,
    });

    const addNeighbor = (nid: string, relLabel: string, relColor: string, sector: Sector, angleHint: number) => {
      if (!tree[nid]) return;
      newEdges.push({ src: effectiveId, tgt: nid, relLabel, relColor });
      if (nodeSet.has(nid)) return;
      nodeSet.add(nid);
      const nr = tree[nid];
      const nStats = getNodeStats(nr);
      const old = prevPos.get(nid);
      const dist = 165 + Math.random() * 45;
      const jitter = (Math.random() - 0.5) * 0.6;
      const r = Math.max(9, Math.min(18, 9 + Math.log10(Math.max(1, nStats.total)) * 2.3));
      newNodes.push({
        id: nid,
        label: nid === worldId ? 'World' : nr[0],
        enLabel: nr[1],
        pos: nr[2],
        stats: nStats,
        sector,
        isCenter: false,
        r,
        x: old ? old.x : Math.cos(angleHint + jitter) * dist,
        y: old ? old.y : Math.sin(angleHint + jitter) * dist,
        vx: old ? old.vx * 0.4 : 0,
        vy: old ? old.vy * 0.4 : 0,
      });
    };

    // 1. Parent (hypernym -> floats up, -PI/2)
    if (showTreeRels) {
      const parId = raw[3];
      if (parId && tree[parId]) {
        addNeighbor(parId, 'hypernym', REL_META.hypernym.color, 'parent', -Math.PI / 2);
      }
    }

    // 2. Children (hyponyms -> float down, +PI/2)
    let hiddenKids = 0;
    if (showTreeRels && raw.length === 7) {
      const kids = raw[5];
      const sortedKids = [...kids].sort((a, b) => {
        const sa = getNodeStats(tree[a]);
        const sb = getNodeStats(tree[b]);
        if (sa.any_se !== sb.any_se) return sb.any_se - sa.any_se;
        return sb.total - sa.total;
      });
      const cap = 16;
      if (sortedKids.length > cap) hiddenKids = sortedKids.length - cap;
      sortedKids.slice(0, cap).forEach((cid, i) => {
        const a = Math.PI * 0.2 + (Math.PI * 0.6 * i) / Math.max(1, Math.min(cap, sortedKids.length) - 1);
        addNeighbor(cid, 'hyponym', REL_META.hyponym.color, 'child', a);
      });
    }

    // 3. Extra lexical relations (similar left, domain/parts right)
    const extra = relations?.[effectiveId] ?? [];
    let simCount = 0;
    let domCount = 0;
    for (const [code, tgtId] of extra) {
      const meta = REL_META[code];
      if (!meta || !tree[tgtId]) continue;
      if (meta.sector === 'parent' && !showTreeRels) continue;
      if (meta.sector === 'similar') {
        if (!showSimilarRels || simCount >= 12) continue;
        simCount++;
        addNeighbor(tgtId, meta.label, meta.color, 'similar', Math.PI);
      } else if (meta.sector === 'domain') {
        if (!showDomainRels || domCount >= 12) continue;
        domCount++;
        addNeighbor(tgtId, meta.label, meta.color, 'domain', 0);
      } else {
        addNeighbor(tgtId, meta.label, meta.color, meta.sector, -Math.PI / 2);
      }
    }

    // 4. Obsidian touch: add cross-edges between neighbors that are also linked to each other!
    const crossSeen = new Set<string>();
    for (const n of newNodes) {
      if (n.isCenter) continue;
      const nExtra = relations?.[n.id];
      if (!nExtra) continue;
      for (const [code, tgtId] of nExtra) {
        if (tgtId === effectiveId || !nodeSet.has(tgtId)) continue;
        const pairKey = n.id < tgtId ? `${n.id}|${tgtId}` : `${tgtId}|${n.id}`;
        if (crossSeen.has(pairKey)) continue;
        crossSeen.add(pairKey);
        const meta = REL_META[code];
        newEdges.push({
          src: n.id,
          tgt: tgtId,
          relLabel: meta?.label || '',
          relColor: meta?.color || '#475569',
          isCrossEdge: true,
        });
      }
    }

    nodesRef.current = newNodes;
    edgesRef.current = newEdges;
    setCam({ tx: 0, ty: 0, scale: 1 });
    return { centerLabel: cLabel, hiddenChildren: hiddenKids };
  }, [tree, worldId, relations, centerId, showTreeRels, showSimilarRels, showDomainRels]);

  // Update maxRate whenever lens or graph changes
  useEffect(() => {
    let maxRate = 0.001;
    for (const n of nodesRef.current) {
      const denom = Math.max(1, n.stats.total);
      const r =
        lens.mode === 'heatmap'
          ? getTargetCount(n.stats, lens.heatmapTarget) / denom
          : lens.mode === 'diff'
            ? (getTargetCount(n.stats, lens.diffA) + getTargetCount(n.stats, lens.diffB)) / denom
            : n.stats.any_se / denom;
      if (r > maxRate) maxRate = r;
    }
    maxRateRef.current = maxRate;
  }, [lens, centerLabel]);

  // Coordinate helpers: simulation space (centered at 0,0) <-> screen space
  const simToScreen = useCallback(
    (wx: number, wy: number): [number, number] => {
      const c = camRef.current;
      return [size.w / 2 + wx * c.scale + c.tx, size.h / 2 + wy * c.scale + c.ty];
    },
    [size.w, size.h]
  );

  const screenToSim = useCallback(
    (sx: number, sy: number): [number, number] => {
      const c = camRef.current;
      return [(sx - size.w / 2 - c.tx) / c.scale, (sy - size.h / 2 - c.ty) / c.scale];
    },
    [size.w, size.h]
  );

  // Live 60fps Obsidian-style Force-Directed Physics + Canvas Renderer
  useEffect(() => {
    let rafId = 0;

    const tickAndDraw = () => {
      const nodes = nodesRef.current;
      const edges = edgesRef.current;
      const nodeMap = new Map<string, SimNode>();
      for (const n of nodes) nodeMap.set(n.id, n);

      const draggedId = dragRef.current.mode === 'node' ? dragRef.current.nodeId : null;

      // --- Physics Step ---
      // 1. Repulsion between all node pairs
      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < nodes.length; j++) {
          const b = nodes[j];
          let dx = b.x - a.x;
          let dy = b.y - a.y;
          let d2 = dx * dx + dy * dy;
          if (d2 < 1) {
            dx = (Math.random() - 0.5) * 2;
            dy = (Math.random() - 0.5) * 2;
            d2 = 4;
          }
          const d = Math.sqrt(d2);
          const repulse = 6200 / d2;
          const fx = (dx / d) * repulse;
          const fy = (dy / d) * repulse;
          if (a.id !== draggedId) {
            a.vx -= fx;
            a.vy -= fy;
          }
          if (b.id !== draggedId) {
            b.vx += fx;
            b.vy += fy;
          }
        }
      }

      // 2. Spring forces along edges
      for (const e of edges) {
        const a = nodeMap.get(e.src);
        const b = nodeMap.get(e.tgt);
        if (!a || !b) continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const d = Math.sqrt(dx * dx + dy * dy) || 1;
        const restLen = e.isCrossEdge ? 140 : 185;
        const k = e.isCrossEdge ? 0.008 : 0.032;
        const f = (d - restLen) * k;
        const fx = (dx / d) * f;
        const fy = (dy / d) * f;
        if (a.id !== draggedId) {
          a.vx += fx;
          a.vy += fy;
        }
        if (b.id !== draggedId) {
          b.vx -= fx;
          b.vy -= fy;
        }
      }

      // 3. Gentle centering & subtle vertical taxonomy gravity (hypernyms drift up, hyponyms drift down)
      for (const n of nodes) {
        if (n.id === draggedId) {
          n.vx = 0;
          n.vy = 0;
          continue;
        }
        const pull = n.isCenter ? 0.045 : 0.004;
        n.vx -= n.x * pull;
        n.vy -= n.y * pull;
        if (n.sector === 'parent') n.vy -= 0.55;
        else if (n.sector === 'child') n.vy += 0.35;
        else if (n.sector === 'similar') n.vx -= 0.25;
        else if (n.sector === 'domain') n.vx += 0.25;

        // Damping
        n.vx *= 0.84;
        n.vy *= 0.84;
        n.x += n.vx;
        n.y += n.vy;
      }

      // --- Canvas Render ---
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const dpr = window.devicePixelRatio || 1;
          const targetW = Math.floor(size.w * dpr);
          const targetH = Math.floor(size.h * dpr);
          if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
          }
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

          // Deep Obsidian-like dark canvas
          ctx.fillStyle = '#070b14';
          ctx.fillRect(0, 0, size.w, size.h);

          const curLens = lensRef.current;
          const hoveredId = hoveredIdRef.current;
          const c = camRef.current;

          // Build set of nodes connected to hovered node (for Obsidian hover-focus effect)
          const connectedToHover = new Set<string>();
          if (hoveredId) {
            connectedToHover.add(hoveredId);
            for (const e of edges) {
              if (e.src === hoveredId) connectedToHover.add(e.tgt);
              if (e.tgt === hoveredId) connectedToHover.add(e.src);
            }
          }

          // Pass 1: Edges
          for (const e of edges) {
            const a = nodeMap.get(e.src);
            const b = nodeMap.get(e.tgt);
            if (!a || !b) continue;
            const [ax, ay] = simToScreen(a.x, a.y);
            const [bx, by] = simToScreen(b.x, b.y);
            const isHighlighted = hoveredId && (e.src === hoveredId || e.tgt === hoveredId);
            const isDimmed = hoveredId && !isHighlighted;

            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(bx, by);
            ctx.strokeStyle = e.relColor;
            ctx.globalAlpha = isHighlighted ? 0.9 : isDimmed ? 0.1 : e.isCrossEdge ? 0.22 : 0.45;
            ctx.lineWidth = isHighlighted ? 2.2 : e.isCrossEdge ? 1 : 1.5;
            ctx.stroke();

            // Show edge relation label when hovered or for primary edges when not cluttered
            if (!e.isCrossEdge && (isHighlighted || (!hoveredId && edges.length <= 24))) {
              ctx.globalAlpha = isHighlighted ? 0.95 : 0.58;
              ctx.font = '600 9.5px Inter, system-ui, sans-serif';
              ctx.textAlign = 'center';
              ctx.textBaseline = 'middle';
              ctx.fillStyle = e.relColor;
              ctx.fillText(e.relLabel, (ax + bx) / 2, (ay + by) / 2 - 5);
            }
          }
          ctx.globalAlpha = 1;

          // Pass 2: Glowing Obsidian Nodes + Labels + 7-Dot Indicators
          for (const n of nodes) {
            const [sx, sy] = simToScreen(n.x, n.y);
            const isHovered = hoveredId === n.id;
            const isDimmed = hoveredId && !connectedToHover.has(n.id);
            const col = getCellColor(n.stats, curLens, maxRateRef.current);
            const r = n.r * Math.max(0.75, Math.min(1.6, Math.sqrt(c.scale)));

            ctx.save();
            ctx.globalAlpha = isDimmed ? 0.22 : 1;

            // Soft outer glow for center or hovered node
            if (n.isCenter || isHovered) {
              ctx.beginPath();
              ctx.arc(sx, sy, r + 7, 0, Math.PI * 2);
              ctx.fillStyle = n.isCenter ? 'rgba(56, 189, 248, 0.22)' : 'rgba(248, 250, 252, 0.18)';
              ctx.fill();
            }

            // Node circle
            ctx.beginPath();
            ctx.arc(sx, sy, r, 0, Math.PI * 2);
            ctx.fillStyle = col.isHole ? '#162033' : col.fill;
            ctx.fill();
            ctx.strokeStyle = n.isCenter ? '#ffffff' : isHovered ? '#f8fafc' : col.stroke;
            ctx.lineWidth = n.isCenter ? 2.4 : isHovered ? 2 : 1.4;
            ctx.stroke();

            // Label underneath node
            const shortLbl = n.label.length > 22 ? n.label.slice(0, 21) + '…' : n.label;
            ctx.font = `${n.isCenter || isHovered ? '700' : '600'} ${n.isCenter ? 13 : 11}px Inter, system-ui, sans-serif`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'top';
            ctx.lineJoin = 'round';
            ctx.lineWidth = 3;
            ctx.strokeStyle = 'rgba(7, 11, 20, 0.9)';
            const labelY = sy + r + 5;
            ctx.strokeText(shortLbl, sx, labelY);
            ctx.fillStyle = n.isCenter || isHovered ? '#ffffff' : col.isHole ? '#94a3b8' : '#e2e8f0';
            ctx.fillText(shortLbl, sx, labelY);

            // 7 fixed-position dots in Languages mode, or compact metric in Heatmap/Diff mode
            const subY = labelY + (n.isCenter ? 19 : 16);
            if (curLens.mode === 'languages') {
              const spacing = 7.5;
              const startX = sx - ((SE_LANGS.length - 1) * spacing) / 2;
              for (let li = 0; li < SE_LANGS.length; li++) {
                const lang = SE_LANGS[li];
                const dx = startX + li * spacing;
                const count = n.stats[lang];
                const enabled = curLens.enabledLangs[lang];
                ctx.beginPath();
                if (count > 0 && enabled) {
                  ctx.arc(dx, subY, 2.5, 0, Math.PI * 2);
                  ctx.fillStyle = LANG_COLORS[lang];
                  ctx.fill();
                } else {
                  ctx.arc(dx, subY, 1.9, 0, Math.PI * 2);
                  ctx.strokeStyle = enabled ? 'rgba(148,163,184,0.3)' : 'rgba(148,163,184,0.12)';
                  ctx.lineWidth = 0.9;
                  ctx.stroke();
                }
              }
            } else if (n.isCenter || isHovered || !col.isHole) {
              ctx.font = '600 9.5px Inter, system-ui, sans-serif';
              ctx.lineWidth = 2.4;
              ctx.strokeText(col.badgeText, sx, subY - 3);
              ctx.fillStyle = '#94a3b8';
              ctx.fillText(col.badgeText, sx, subY - 3);
            }

            ctx.restore();
          }
        }
      }

      rafId = requestAnimationFrame(tickAndDraw);
    };

    rafId = requestAnimationFrame(tickAndDraw);
    return () => cancelAnimationFrame(rafId);
  }, [size, simToScreen]);

  // Hit-test node under screen cursor
  const hitNode = useCallback(
    (mx: number, my: number): SimNode | null => {
      const c = camRef.current;
      // Search top-to-bottom (reverse draw order)
      const nodes = nodesRef.current;
      for (let i = nodes.length - 1; i >= 0; i--) {
        const n = nodes[i];
        const [sx, sy] = simToScreen(n.x, n.y);
        const r = n.r * Math.max(0.75, Math.min(1.6, Math.sqrt(c.scale))) + 6;
        const dx = sx - mx;
        const dy = sy - my;
        if (dx * dx + dy * dy <= r * r) return n;
      }
      return null;
    },
    [simToScreen]
  );

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left - size.w / 2;
    const my = e.clientY - rect.top - size.h / 2;
    const factor = e.deltaY < 0 ? 1.16 : 1 / 1.16;
    setCam((prev) => {
      const nextScale = Math.max(0.35, Math.min(5, prev.scale * factor));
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
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = hitNode(mx, my);
    if (hit) {
      dragRef.current = {
        mode: 'node',
        nodeId: hit.id,
        startX: e.clientX,
        startY: e.clientY,
        tx0: 0,
        ty0: 0,
        moved: false,
      };
      setCursorStyle('grabbing');
    } else {
      dragRef.current = {
        mode: 'pan',
        nodeId: null,
        startX: e.clientX,
        startY: e.clientY,
        tx0: camRef.current.tx,
        ty0: camRef.current.ty,
        moved: false,
      };
      setCursorStyle('grabbing');
    }
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    if (dragRef.current.mode === 'node' && dragRef.current.nodeId) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
        dragRef.current.moved = true;
      }
      if (dragRef.current.moved) {
        const [wx, wy] = screenToSim(mx, my);
        const node = nodesRef.current.find((n) => n.id === dragRef.current.nodeId);
        if (node) {
          node.x = wx;
          node.y = wy;
          node.vx = 0;
          node.vy = 0;
        }
      }
      return;
    }

    if (dragRef.current.mode === 'pan') {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
        dragRef.current.moved = true;
      }
      setCam((prev) => ({ ...prev, tx: dragRef.current.tx0 + dx, ty: dragRef.current.ty0 + dy }));
      return;
    }

    const hit = hitNode(mx, my);
    hoveredIdRef.current = hit ? hit.id : null;
    onHover(hit ? hit.id : null);
    setCursorStyle(hit ? 'pointer' : 'grab');
  };

  const handleMouseUp = () => {
    const { mode, nodeId, moved } = dragRef.current;
    dragRef.current.mode = 'none';
    dragRef.current.nodeId = null;

    // Quick click on a neighbor node (without dragging) -> jump graph to that node!
    if (mode === 'node' && !moved && nodeId && nodeId !== centerId) {
      onCenterChange(nodeId);
    }
    setCursorStyle(hoveredIdRef.current ? 'pointer' : 'grab');
  };

  const handleDoubleClick = (e: React.MouseEvent) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect) return;
    const hit = hitNode(e.clientX - rect.left, e.clientY - rect.top);
    if (hit) {
      onLocateVoronoi(hit.id);
    }
  };

  return (
    <div className="voronoi-shell">
      {/* Top Graph Navigation & Relation Filters */}
      <div className="voronoi-topbar">
        <div className="graph-nav-left">
          <button
            className="mini-toggle"
            disabled={histIdx <= 0}
            onClick={() => jumpHistory(histIdx - 1)}
            title="Previous concept"
          >
            <ArrowLeft size={13} />
          </button>
          <button
            className="mini-toggle"
            disabled={histIdx >= history.length - 1}
            onClick={() => jumpHistory(histIdx + 1)}
            title="Next concept"
          >
            <ArrowRight size={13} />
          </button>

          <span className="graph-center-pill">{centerLabel}</span>

          <button
            className="mini-toggle on"
            onClick={() => onLocateVoronoi(centerId)}
            title="Fly to this concept on the Voronoi Tree map"
          >
            <Hexagon size={12} />
            Show on Voronoi Map
          </button>
          <button
            className="mini-toggle"
            onClick={() => onLocateAtlas(centerId)}
            title="Locate on the Semantic Atlas"
          >
            <Globe2 size={12} />
            Atlas
          </button>
        </div>

        <div className="voronoi-actions">
          <button
            className={`mini-toggle ${showTreeRels ? 'on' : ''}`}
            onClick={() => setShowTreeRels((v) => !v)}
          >
            Hyper/Hyponyms
          </button>
          <button
            className={`mini-toggle ${showSimilarRels ? 'on' : ''}`}
            onClick={() => setShowSimilarRels((v) => !v)}
          >
            Similar
          </button>
          <button
            className={`mini-toggle ${showDomainRels ? 'on' : ''}`}
            onClick={() => setShowDomainRels((v) => !v)}
          >
            Parts & Domains
          </button>
        </div>
      </div>

      {/* Live Obsidian-style Force Graph Canvas */}
      <div className="voronoi-canvas-wrap" ref={containerRef}>
        <canvas
          ref={canvasRef}
          className="voronoi-canvas"
          style={{ cursor: cursorStyle }}
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onDoubleClick={handleDoubleClick}
          onMouseLeave={() => {
            dragRef.current.mode = 'none';
            dragRef.current.nodeId = null;
            hoveredIdRef.current = null;
            onHover(null);
            setCursorStyle('grab');
          }}
        />

        <div className="atlas-controls">
          <button onClick={() => setCam((p) => ({ ...p, scale: Math.min(5, p.scale * 1.25) }))} title="Zoom in">
            <ZoomIn size={15} />
          </button>
          <button onClick={() => setCam((p) => ({ ...p, scale: Math.max(0.35, p.scale / 1.25) }))} title="Zoom out">
            <ZoomOut size={15} />
          </button>
          <button onClick={() => setCam({ tx: 0, ty: 0, scale: 1 })} title="Reset view">
            <Maximize2 size={15} />
          </button>
        </div>

        <div className="map-hint">
          Hold & drag any node to tug the spring graph · Quick-click a neighbor to jump to it · Double-click any node to fly to it on the Voronoi Map
          {hiddenChildren > 0 ? ` · (+${hiddenChildren} more hyponyms in Inspector)` : ''}
        </div>
      </div>
    </div>
  );
};
