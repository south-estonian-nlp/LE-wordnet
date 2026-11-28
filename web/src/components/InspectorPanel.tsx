import React from 'react';
import { ArrowUpRight, Globe2, Hexagon, Network, Sparkles } from 'lucide-react';
import {
  LANG_LABELS,
  MappedDetail,
  SE_LANGS,
  SeLang,
  TreeMap,
  getNodeStats,
} from '../types';
import { LANG_COLORS } from '../colors';

interface InspectorPanelProps {
  tree: TreeMap;
  worldId: string;
  activeId: string;
  isHoverPreview: boolean;
  mappedDetails: Record<string, MappedDetail>;
  onNavigateVoronoi: (id: string) => void;
  onNavigateGraph: (id: string) => void;
  onNavigateAtlas: (id: string) => void;
  onSelect: (id: string) => void;
}

const POS_NAMES: Record<string, string> = {
  n: 'Noun',
  v: 'Verb',
  a: 'Adjective',
  b: 'Adverb',
  root: 'WordNet Root',
};

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  tree,
  worldId,
  activeId,
  isHoverPreview,
  mappedDetails,
  onNavigateVoronoi,
  onNavigateGraph,
  onNavigateAtlas,
  onSelect,
}) => {
  const raw = tree[activeId] || tree[worldId];
  if (!raw) return null;

  const [etLabel, enLabel, pos, parentId] = raw;
  const childrenIds = raw.length === 7 ? raw[5] : [];
  const stats = getNodeStats(raw);
  const detail = mappedDetails[activeId];
  const isLeaf = childrenIds.length === 0;
  const total = Math.max(1, stats.total);

  // Group SE senses by language for clean display
  const sensesByLang: Partial<Record<SeLang, MappedDetail['se']>> = {};
  if (detail) {
    for (const s of detail.se) {
      if (!sensesByLang[s.lang]) sensesByLang[s.lang] = [];
      sensesByLang[s.lang]!.push(s);
    }
  }

  return (
    <aside className="inspector">
      <div className="inspector-header">
        <div className="inspector-eyebrow">
          <span className="pos-pill">{POS_NAMES[pos] || pos}</span>
          {isHoverPreview && <span className="preview-pill">Hover preview</span>}
        </div>
        <h2 className="inspector-title">{etLabel}</h2>
        {enLabel && <div className="inspector-en">{enLabel}</div>}
        <div className="inspector-id">{activeId}</div>

        {/* Seamless Cross-View Jump Bar */}
        <div className="inspector-jump-bar">
          <button
            className="jump-pill primary"
            onClick={() => onNavigateGraph(activeId)}
            title="Open connected WordNet Concept Graph (shortcut: G)"
          >
            <Network size={12} />
            Graph
          </button>
          <button
            className="jump-pill"
            onClick={() => onNavigateVoronoi(activeId)}
            title="Fly to this concept on the Voronoi Tree map (shortcut: V)"
          >
            <Hexagon size={12} />
            Voronoi
          </button>
          <button
            className="jump-pill"
            onClick={() => onNavigateAtlas(activeId)}
            title="Locate on the Semantic Atlas (shortcut: A)"
          >
            <Globe2 size={12} />
            Atlas
          </button>
        </div>
      </div>

      {/* Coverage & Language Representation Breakdown */}
      <div className="inspector-section">
        <div className="section-label">
          <span>Language Representation</span>
          <span className="section-meta">{stats.total.toLocaleString()} EstWN synsets</span>
        </div>

        <div className="lang-bars">
          {/* English ILI */}
          <div className="lang-bar-row">
            <div className="lang-bar-head">
              <span className="lang-dot" style={{ background: LANG_COLORS.en }} />
              <span className="lang-name">English (ILI)</span>
              <span className="lang-val">
                {stats.en.toLocaleString()} <em>({((stats.en / total) * 100).toFixed(1)}%)</em>
              </span>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${Math.min(100, (stats.en / total) * 100)}%`,
                  background: LANG_COLORS.en,
                }}
              />
            </div>
          </div>

          {/* Any South Estonian */}
          <div className="lang-bar-row highlight-row">
            <div className="lang-bar-head">
              <span className="lang-dot" style={{ background: LANG_COLORS.any_se }} />
              <span className="lang-name">Any South Estonian</span>
              <span className="lang-val">
                {stats.any_se.toLocaleString()} <em>({((stats.any_se / total) * 100).toFixed(2)}%)</em>
              </span>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${stats.any_se > 0 ? Math.max(2, (stats.any_se / total) * 100) : 0}%`,
                  background: LANG_COLORS.any_se,
                }}
              />
            </div>
          </div>

          <div className="bar-divider" />

          {/* Individual 7 South Estonian Varieties */}
          {SE_LANGS.map((lang) => {
            const count = stats[lang];
            const pct = (count / total) * 100;
            // Relative to Any SE so you can see share among mapped concepts too
            const relPct = stats.any_se > 0 ? (count / stats.any_se) * 100 : 0;
            return (
              <div className={`lang-bar-row ${count === 0 ? 'zero-row' : ''}`} key={lang}>
                <div className="lang-bar-head">
                  <span className="lang-dot" style={{ background: LANG_COLORS[lang] }} />
                  <span className="lang-name">{LANG_LABELS[lang]}</span>
                  <span className="lang-val">
                    {count.toLocaleString()}{' '}
                    <em>
                      ({pct >= 1 ? pct.toFixed(1) : pct.toFixed(2)}%)
                    </em>
                  </span>
                </div>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: `${count > 0 ? Math.max(3, relPct) : 0}%`,
                      background: LANG_COLORS[lang],
                      opacity: count > 0 ? 0.9 : 0,
                    }}
                    title={`${count} synsets (${relPct.toFixed(0)}% of SE-mapped synsets in this branch)`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Synset Definitions & Mapped South Estonian Senses */}
      {detail && (
        <div className="inspector-section">
          <div className="section-label">
            <span><Sparkles size={12} style={{ marginRight: 4, verticalAlign: -1 }} />South Estonian Mappings</span>
            <span className="section-meta">{detail.se.length} senses</span>
          </div>

          {detail.def_et && (
            <p className="synset-def">
              <strong>ET:</strong> {detail.def_et}
            </p>
          )}
          {detail.def_en && (
            <p className="synset-def muted">
              <strong>EN:</strong> {detail.def_en}
            </p>
          )}

          <div className="se-sense-groups">
            {SE_LANGS.filter((l) => sensesByLang[l]?.length).map((lang) => (
              <div className="se-group" key={lang}>
                <div className="se-group-title" style={{ color: LANG_COLORS[lang] }}>
                  {LANG_LABELS[lang]}
                </div>
                <div className="se-chips">
                  {sensesByLang[lang]!.map((s, i) => (
                    <span
                      key={`${s.lemma}_${i}`}
                      className="se-chip"
                      style={{ borderColor: `${LANG_COLORS[lang]}55` }}
                      title={`match: ${s.match || 'n/a'} · confidence: ${s.conf}${s.src ? ` · source: ${s.src}` : ''} · connection: ${s.model || 'unrecorded'}${s.harness_version ? ` · pipeline ${s.harness_version}` : ''}`}
                    >
                      {s.lemma}
                      {s.match && <small>{s.match.replace('_dict', '')}</small>}
                      {s.model && <small>{s.model}</small>}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* WordNet Tree Navigation (Parent & Top Children) */}
      <div className="inspector-section">
        <div className="section-label">
          <span><Network size={12} style={{ marginRight: 4, verticalAlign: -1 }} />WordNet Hierarchy</span>
        </div>

        {parentId && tree[parentId] && (
          <div className="tree-rel-block">
            <div className="rel-heading">Hypernym (Parent)</div>
            <button
              className="rel-link"
              onClick={() => {
                onSelect(parentId);
                onNavigateVoronoi(parentId);
              }}
            >
              <span>{tree[parentId][0]}</span>
              <ArrowUpRight size={13} />
            </button>
          </div>
        )}

        {childrenIds.length > 0 && (
          <div className="tree-rel-block">
            <div className="rel-heading">Hyponyms ({childrenIds.length} direct children)</div>
            <div className="children-list">
              {childrenIds.slice(0, 14).map((cid) => {
                const craw = tree[cid];
                if (!craw) return null;
                const cstats = getNodeStats(craw);
                return (
                  <button
                    key={cid}
                    className="child-row-btn"
                    onClick={() => {
                      onSelect(cid);
                      if (craw.length === 7 && craw[5].length > 0) {
                        onNavigateVoronoi(cid);
                      }
                    }}
                  >
                    <span className="child-name">{craw[0]}</span>
                    <span className="child-meta">
                      {cstats.any_se > 0 && (
                        <span className="child-se-pill">{cstats.any_se} SE</span>
                      )}
                      <span>{cstats.total.toLocaleString()}</span>
                    </span>
                  </button>
                );
              })}
              {childrenIds.length > 14 && (
                <div className="more-children-note">
                  + {childrenIds.length - 14} more children in this branch
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
