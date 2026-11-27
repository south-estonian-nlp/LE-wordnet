import React, { useEffect, useMemo, useState } from 'react';
import {
  Flame,
  GitCompareArrows,
  Globe2,
  Hexagon,
  Languages,
  Network,
  Search,
  X,
} from 'lucide-react';
import {
  AnyLangTarget,
  AtlasData,
  LANG_LABELS,
  LensConfig,
  LensMode,
  MappedDetail,
  MetaData,
  RelationsMap,
  SE_LANGS,
  SeLang,
  TreeMap,
  ViewMode,
} from './types';
import { DIFF_COLORS, LANG_COLORS } from './colors';
import { VoronoiView } from './components/VoronoiView';
import { AtlasView } from './components/AtlasView';
import { ConceptGraphView } from './components/ConceptGraphView';
import { InspectorPanel } from './components/InspectorPanel';

type SeSearchRow = [string, SeLang, string]; // [lemma, lang, synset_id]

interface SearchHit {
  id: string;
  label: string;
  sub: string;
  badge: string;
  badgeColor: string;
}

const TARGET_OPTIONS: AnyLangTarget[] = [
  'any_se',
  'vro',
  'mulgi',
  'seto',
  'tartu',
  'lutsi',
  'leivu',
  'kraasna',
  'en',
];

export const App: React.FC = () => {
  const [meta, setMeta] = useState<MetaData | null>(null);
  const [tree, setTree] = useState<TreeMap | null>(null);
  const [mappedDetails, setMappedDetails] = useState<Record<string, MappedDetail>>({});
  const [seSearch, setSeSearch] = useState<SeSearchRow[]>([]);
  const [atlas, setAtlas] = useState<AtlasData | null>(null);
  const [relations, setRelations] = useState<RelationsMap | null>(null);
  const [loadingMsg, setLoadingMsg] = useState('Loading EstWN & South Estonian WordNet...');
  const [error, setError] = useState<string | null>(null);

  const [viewMode, setViewMode] = useState<ViewMode>('voronoi');
  const [flyToTarget, setFlyToTarget] = useState<{ id: string; seq: number } | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [searchFocused, setSearchFocused] = useState(false);

  const [lens, setLens] = useState<LensConfig>({
    mode: 'heatmap',
    heatmapTarget: 'any_se',
    diffA: 'vro',
    diffB: 'mulgi',
    autoScale: true,
    enabledLangs: {
      vro: true,
      mulgi: true,
      seto: true,
      tartu: true,
      lutsi: true,
      leivu: true,
      kraasna: true,
    },
    showEnBackbone: false,
    bgOpacity: 0.24,
  });

  useEffect(() => {
    let cancelled = false;
    async function loadAll() {
      try {
        setLoadingMsg('Loading metadata & WordNet hierarchy...');
        const [metaRes, treeRes, detailsRes, seRes] = await Promise.all([
          fetch('/data/meta.json'),
          fetch('/data/tree.json'),
          fetch('/data/mapped_details.json'),
          fetch('/data/se_search.json'),
        ]);
        if (!metaRes.ok || !treeRes.ok) {
          throw new Error('Could not load /data/meta.json or /data/tree.json. Run `make export-viz` first.');
        }
        const [metaData, treeData, detailsData, seData] = await Promise.all([
          metaRes.json() as Promise<MetaData>,
          treeRes.json() as Promise<TreeMap>,
          detailsRes.ok ? (detailsRes.json() as Promise<Record<string, MappedDetail>>) : Promise.resolve({}),
          seRes.ok ? (seRes.json() as Promise<SeSearchRow[]>) : Promise.resolve([]),
        ]);
        if (cancelled) return;
        setMeta(metaData);
        setTree(treeData);
        setMappedDetails(detailsData);
        setSeSearch(seData);

        if (metaData.has_atlas) {
          fetch('/data/atlas.json')
            .then((r) => (r.ok ? r.json() : null))
            .then((a) => {
              if (!cancelled && a) setAtlas(a as AtlasData);
            })
            .catch(() => {});
        }
        fetch('/data/relations.json')
          .then((r) => (r.ok ? r.json() : null))
          .then((rel) => {
            if (!cancelled && rel) setRelations(rel as RelationsMap);
          })
          .catch(() => {});
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }
    }
    loadAll();
    return () => {
      cancelled = true;
    };
  }, []);

  // Fast multi-language search (SE lemmas first, then EstWN / English labels)
  const searchHits = useMemo<SearchHit[]>(() => {
    const q = query.trim().toLowerCase();
    if (q.length < 2 || !tree) return [];
    const hits: SearchHit[] = [];
    const seen = new Set<string>();

    // 1. South Estonian lemmas
    for (let i = 0; i < seSearch.length && hits.length < 10; i++) {
      const [lem, lang, sid] = seSearch[i];
      if (lem.toLowerCase().includes(q) && !seen.has(`${sid}_${lang}`)) {
        seen.add(`${sid}_${lang}`);
        const raw = tree[sid];
        hits.push({
          id: sid,
          label: lem,
          sub: raw ? `${raw[0]}${raw[1] ? ` · ${raw[1]}` : ''}` : sid,
          badge: LANG_LABELS[lang],
          badgeColor: LANG_COLORS[lang],
        });
      }
    }

    // 2. Estonian & English WordNet synsets
    if (hits.length < 18) {
      for (const [sid, raw] of Object.entries(tree)) {
        if (sid.startsWith('__')) continue;
        const et = raw[0].toLowerCase();
        const en = raw[1].toLowerCase();
        if (et.includes(q) || en.includes(q)) {
          if (!seen.has(sid)) {
            seen.add(sid);
            hits.push({
              id: sid,
              label: raw[0],
              sub: raw[1] || sid,
              badge: et.includes(q) ? 'ET' : 'EN',
              badgeColor: et.includes(q) ? '#64748b' : LANG_COLORS.en,
            });
            if (hits.length >= 18) break;
          }
        }
      }
    }
    return hits;
  }, [query, seSearch, tree]);

  // Keyboard shortcuts: G = Concept Graph, V = Voronoi Tree, A = Semantic Atlas
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === 'g') setViewMode('graph');
      else if (k === 'v') setViewMode('voronoi');
      else if (k === 'a') setViewMode('atlas');
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const triggerFlyTo = (id: string) => {
    setFlyToTarget((prev) => ({ id, seq: (prev?.seq ?? 0) + 1 }));
  };

  const openVoronoiAt = (id: string) => {
    setSelectedId(id);
    setViewMode('voronoi');
    triggerFlyTo(id);
  };

  const openGraphAt = (id: string) => {
    setSelectedId(id);
    setViewMode('graph');
  };

  const openAtlasAt = (id: string) => {
    setSelectedId(id);
    setViewMode('atlas');
  };

  const handleJumpToSynset = (sid: string) => {
    if (!tree || !tree[sid]) return;
    setSelectedId(sid);
    setQuery('');
    setSearchFocused(false);
    if (viewMode === 'voronoi') {
      triggerFlyTo(sid);
    }
  };

  const toggleLang = (lang: SeLang) => {
    setLens((prev) => ({
      ...prev,
      enabledLangs: { ...prev.enabledLangs, [lang]: !prev.enabledLangs[lang] },
    }));
  };

  if (error) {
    return (
      <div className="splash-screen">
        <h2>Failed to load WordNet data</h2>
        <p>{error}</p>
      </div>
    );
  }

  if (!meta || !tree) {
    return (
      <div className="splash-screen">
        <div className="spinner" />
        <p>{loadingMsg}</p>
      </div>
    );
  }

  const activeInspectorId = hoveredId || selectedId || meta.world_id;

  return (
    <div className="app-shell">
      {/* Top Navigation & Search Header */}
      <header className="top-header">
        <div className="brand">
          <div className="brand-mark">LE</div>
          <div>
            <div className="brand-title">Lõuna-Eesti WordNet</div>
            <div className="brand-sub">
              {meta.stats.total.toLocaleString()} EstWN · {meta.stats.en.toLocaleString()} EN ·{' '}
              <span className="accent-text">{meta.stats.any_se.toLocaleString()} South Estonian mapped</span>
            </div>
          </div>
        </div>

        {/* View Switcher */}
        <div className="view-tabs">
          <button
            className={`view-tab ${viewMode === 'voronoi' ? 'active' : ''}`}
            onClick={() => setViewMode('voronoi')}
            title="Voronoi Tree Map (shortcut: V)"
          >
            <Hexagon size={15} />
            Voronoi Tree
          </button>
          <button
            className={`view-tab ${viewMode === 'atlas' ? 'active' : ''}`}
            onClick={() => setViewMode('atlas')}
            title="Semantic Embedding Atlas (shortcut: A)"
          >
            <Globe2 size={15} />
            Semantic Atlas
          </button>
          <button
            className={`view-tab ${viewMode === 'graph' ? 'active' : ''}`}
            onClick={() => setViewMode('graph')}
            title="Individual Concept Graph (shortcut: G)"
          >
            <Network size={15} />
            Concept Graph
          </button>
        </div>

        {/* Multi-Language Search */}
        <div className="search-wrap">
          <Search size={14} className="search-icon" />
          <input
            type="text"
            className="search-input"
            placeholder="Search Võru, Mulgi, Seto, Estonian, English..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onFocus={() => setSearchFocused(true)}
            onBlur={() => setTimeout(() => setSearchFocused(false), 180)}
          />
          {query && (
            <button className="search-clear" onClick={() => setQuery('')}>
              <X size={13} />
            </button>
          )}
          {searchFocused && searchHits.length > 0 && (
            <div className="search-dropdown">
              {searchHits.map((hit, i) => (
                <button
                  key={`${hit.id}_${i}`}
                  className="search-item"
                  onMouseDown={() => handleJumpToSynset(hit.id)}
                >
                  <div className="search-item-main">
                    <span className="search-item-label">{hit.label}</span>
                    <span className="search-item-sub">{hit.sub}</span>
                  </div>
                  <span
                    className="search-badge"
                    style={{ background: `${hit.badgeColor}22`, color: hit.badgeColor, borderColor: `${hit.badgeColor}55` }}
                  >
                    {hit.badge}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
      </header>

      {/* Lens Controls Bar */}
      <div className="lens-bar">
        <div className="lens-modes">
          {([
            ['heatmap', 'Coverage Heatmap', Flame],
            ['diff', 'A vs B Diff', GitCompareArrows],
            ['languages', 'Language Islands', Languages],
          ] as [LensMode, string, React.FC<{ size?: number }>][]).map(([mode, label, Icon]) => (
            <button
              key={mode}
              className={`lens-mode-btn ${lens.mode === mode ? 'active' : ''}`}
              onClick={() => setLens((prev) => ({ ...prev, mode }))}
            >
              <Icon size={14} />
              {label}
            </button>
          ))}
        </div>

        <div className="lens-divider" />

        {/* Mode-specific controls */}
        {lens.mode === 'heatmap' && (
          <div className="lens-params">
            <label className="param-label">Target:</label>
            <select
              className="lens-select"
              value={lens.heatmapTarget}
              onChange={(e) =>
                setLens((prev) => ({ ...prev, heatmapTarget: e.target.value as AnyLangTarget }))
              }
            >
              {TARGET_OPTIONS.map((t) => (
                <option key={t} value={t}>
                  {LANG_LABELS[t]}
                </option>
              ))}
            </select>

            {viewMode === 'voronoi' && (
              <label className="checkbox-pill" title="Scale color intensity to the highest branch in the current view so sparse pockets stand out">
                <input
                  type="checkbox"
                  checked={lens.autoScale}
                  onChange={(e) => setLens((prev) => ({ ...prev, autoScale: e.target.checked }))}
                />
                Auto-scale contrast
              </label>
            )}

            <div className="legend-inline">
              <span className="legend-swatch" style={{ background: '#0f1623', border: '1px solid #334155' }} />
              <span>Hole (0%)</span>
              <span className="legend-grad" style={{ background: `linear-gradient(90deg, #172554, ${LANG_COLORS[lens.heatmapTarget]})` }} />
              <span>Covered</span>
            </div>
          </div>
        )}

        {lens.mode === 'diff' && (
          <div className="lens-params">
            <select
              className="lens-select lang-a"
              value={lens.diffA}
              onChange={(e) => setLens((prev) => ({ ...prev, diffA: e.target.value as AnyLangTarget }))}
            >
              {TARGET_OPTIONS.map((t) => (
                <option key={t} value={t}>
                  A: {LANG_LABELS[t]}
                </option>
              ))}
            </select>
            <span className="vs-label">vs</span>
            <select
              className="lens-select lang-b"
              value={lens.diffB}
              onChange={(e) => setLens((prev) => ({ ...prev, diffB: e.target.value as AnyLangTarget }))}
            >
              {TARGET_OPTIONS.map((t) => (
                <option key={t} value={t}>
                  B: {LANG_LABELS[t]}
                </option>
              ))}
            </select>

            <div className="legend-inline">
              <span className="legend-swatch" style={{ background: DIFF_COLORS.onlyA }} />
              <span>Only A</span>
              <span className="legend-swatch" style={{ background: DIFF_COLORS.shared }} />
              <span>Shared</span>
              <span className="legend-swatch" style={{ background: DIFF_COLORS.onlyB }} />
              <span>Only B</span>
              <span className="legend-swatch" style={{ background: '#0f1623', border: '1px solid #334155' }} />
              <span>Neither</span>
            </div>
          </div>
        )}

        {lens.mode === 'languages' && (
          <div className="lens-params lang-pills">
            {SE_LANGS.map((lang) => {
              const on = lens.enabledLangs[lang];
              return (
                <button
                  key={lang}
                  className={`lang-pill ${on ? 'on' : ''}`}
                  onClick={() => toggleLang(lang)}
                  style={{
                    borderColor: on ? LANG_COLORS[lang] : '#1e293b',
                    background: on ? `${LANG_COLORS[lang]}20` : 'transparent',
                    color: on ? '#f8fafc' : '#64748b',
                  }}
                >
                  <span className="lang-dot" style={{ background: LANG_COLORS[lang], opacity: on ? 1 : 0.3 }} />
                  {LANG_LABELS[lang]}
                  <small>{meta.stats.by_lang[lang]}</small>
                </button>
              );
            })}
          </div>
        )}

        {viewMode === 'atlas' && (
          <div className="atlas-lens-extras">
            <label className="slider-label" title="Estonian WordNet background opacity">
              EstWN
              <input
                type="range"
                min={0.05}
                max={0.75}
                step={0.05}
                value={lens.bgOpacity}
                onChange={(e) => setLens((prev) => ({ ...prev, bgOpacity: parseFloat(e.target.value) }))}
              />
            </label>
            <label className="checkbox-pill">
              <input
                type="checkbox"
                checked={lens.showEnBackbone}
                onChange={(e) => setLens((prev) => ({ ...prev, showEnBackbone: e.target.checked }))}
              />
              EN ILI
            </label>
          </div>
        )}
      </div>

      {/* Main Content Area: Map + Inspector */}
      <div className="workspace-body">
        <main className="map-stage">
          {viewMode === 'voronoi' ? (
            <VoronoiView
              tree={tree}
              worldId={meta.world_id}
              flyToTarget={flyToTarget}
              selectedId={selectedId}
              onSelect={setSelectedId}
              onOpenGraph={openGraphAt}
              onHover={setHoveredId}
              lens={lens}
            />
          ) : viewMode === 'atlas' ? (
            <AtlasView
              atlas={atlas}
              tree={tree}
              selectedId={selectedId}
              onSelect={setSelectedId}
              onHover={setHoveredId}
              lens={lens}
            />
          ) : (
            <ConceptGraphView
              tree={tree}
              worldId={meta.world_id}
              relations={relations}
              centerId={selectedId || meta.world_id}
              onCenterChange={setSelectedId}
              onLocateVoronoi={openVoronoiAt}
              onLocateAtlas={openAtlasAt}
              onHover={setHoveredId}
              lens={lens}
            />
          )}
        </main>

        <InspectorPanel
          tree={tree}
          worldId={meta.world_id}
          activeId={activeInspectorId}
          isHoverPreview={Boolean(hoveredId)}
          mappedDetails={mappedDetails}
          onNavigateVoronoi={openVoronoiAt}
          onNavigateGraph={openGraphAt}
          onNavigateAtlas={openAtlasAt}
          onSelect={setSelectedId}
        />
      </div>
    </div>
  );
};
