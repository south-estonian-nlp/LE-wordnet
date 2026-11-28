export const SE_LANGS = ['vro', 'mulgi', 'seto', 'tartu', 'lutsi', 'leivu', 'kraasna'] as const;
export type SeLang = (typeof SE_LANGS)[number];
export type AnyLangTarget = 'any_se' | 'en' | SeLang;

export const LANG_LABELS: Record<AnyLangTarget, string> = {
  any_se: 'Any South Estonian',
  en: 'English (ILI)',
  vro: 'Võru',
  mulgi: 'Mulgi',
  seto: 'Seto',
  tartu: 'Tartu',
  lutsi: 'Lutsi',
  leivu: 'Leivu',
  kraasna: 'Kraasna',
};

export const BIT_EN = 1 << 7;
export const BIT_MAPPED = 1 << 8;
export const BIT_GAP = 1 << 9;

// Compact serialized format from export_viz.py:
// Internal node: [etLabel, enLabel, pos, parentId, mask, childrenIds, statsArray]
// Leaf node:     [etLabel, enLabel, pos, parentId, mask]
// statsArray: [total, en, any_se, vro, mulgi, seto, tartu, lutsi, leivu, kraasna, gap]
export type RawTreeNode =
  | [string, string, string, string, number]
  | [string, string, string, string, number, string[], number[]];

export type TreeMap = Record<string, RawTreeNode>;

export interface NodeStats {
  total: number;
  en: number;
  any_se: number;
  vro: number;
  mulgi: number;
  seto: number;
  tartu: number;
  lutsi: number;
  leivu: number;
  kraasna: number;
  gap: number;
}

export function getNodeStats(raw: RawTreeNode): NodeStats {
  if (raw.length === 7) {
    const s = raw[6];
    return {
      total: s[0],
      en: s[1],
      any_se: s[2],
      vro: s[3],
      mulgi: s[4],
      seto: s[5],
      tartu: s[6],
      lutsi: s[7],
      leivu: s[8],
      kraasna: s[9],
      gap: s[10],
    };
  }
  const m = raw[4];
  return {
    total: 1,
    en: m & BIT_EN ? 1 : 0,
    any_se: m & BIT_MAPPED ? 1 : 0,
    vro: m & (1 << 0) ? 1 : 0,
    mulgi: m & (1 << 1) ? 1 : 0,
    seto: m & (1 << 2) ? 1 : 0,
    tartu: m & (1 << 3) ? 1 : 0,
    lutsi: m & (1 << 4) ? 1 : 0,
    leivu: m & (1 << 5) ? 1 : 0,
    kraasna: m & (1 << 6) ? 1 : 0,
    gap: m & BIT_GAP ? 1 : 0,
  };
}

export function getTargetCount(stats: NodeStats, target: AnyLangTarget): number {
  return stats[target];
}

export function maskHasTarget(mask: number, target: AnyLangTarget): boolean {
  if (target === 'any_se') return (mask & BIT_MAPPED) !== 0;
  if (target === 'en') return (mask & BIT_EN) !== 0;
  const idx = SE_LANGS.indexOf(target);
  return idx >= 0 && (mask & (1 << idx)) !== 0;
}

export interface SeSense {
  lang: SeLang;
  lemma: string;
  match: string;
  conf: number;
  src?: string;
  model?: string;
  harness_version?: string;
}

export interface MappedDetail {
  et: string[];
  def_et: string;
  ili: string;
  en: string;
  def_en: string;
  status: string;
  se: SeSense[];
}

export interface MetaData {
  generated_at: string;
  world_id: string;
  langs: SeLang[];
  stats: {
    total: number;
    en: number;
    any_se: number;
    by_lang: Record<SeLang, number>;
    gap: number;
  };
  has_atlas: boolean;
}

export interface AtlasRegion {
  id: number;
  label: string;
  x: number;
  y: number;
  count: number;
}

export interface AtlasData {
  ids: string[];
  x: number[];
  y: number[];
  m: number[];
  c: number[];
  continents: { id: string; label: string; en: string; pos: string }[];
  regions: AtlasRegion[];
}

export type ViewMode = 'voronoi' | 'atlas' | 'graph';
export type LensMode = 'heatmap' | 'diff' | 'languages';
export type RelationsMap = Record<string, [string, string][]>;

export interface LensConfig {
  mode: LensMode;
  heatmapTarget: AnyLangTarget;
  diffA: AnyLangTarget;
  diffB: AnyLangTarget;
  autoScale: boolean;
  enabledLangs: Record<SeLang, boolean>;
  showEnBackbone: boolean;
  bgOpacity: number;
}
