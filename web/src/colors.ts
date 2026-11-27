import { AnyLangTarget, LensConfig, NodeStats, SE_LANGS, SeLang, getTargetCount } from './types';

export const LANG_COLORS: Record<AnyLangTarget, string> = {
  any_se: '#22d3ee',
  en: '#94a3b8',
  vro: '#38bdf8',     // Sky Blue
  mulgi: '#f59e0b',   // Amber
  seto: '#f43f5e',    // Rose
  tartu: '#a855f7',   // Violet
  lutsi: '#10b981',   // Emerald
  leivu: '#ec4899',   // Pink
  kraasna: '#eab308', // Gold
};

export const DIFF_COLORS = {
  onlyA: '#38bdf8',   // Blue
  onlyB: '#f59e0b',   // Amber/Orange
  shared: '#10b981',  // Emerald/Teal
  hole: '#111827',    // Deep Slate
};

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * Math.max(0, Math.min(1, t));
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const n = parseInt(clean, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgbStr(r: number, g: number, b: number, alpha = 1): string {
  if (alpha < 1) {
    return `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${alpha.toFixed(2)})`;
  }
  return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
}

export function mixHex(hexA: string, hexB: string, t: number): string {
  const [r1, g1, b1] = hexToRgb(hexA);
  const [r2, g2, b2] = hexToRgb(hexB);
  return rgbStr(lerp(r1, r2, t), lerp(g1, g2, t), lerp(b1, b2, t));
}

/**
 * Compute fill color for a Voronoi cell based on the active LensConfig.
 */
export function getCellColor(
  stats: NodeStats,
  lens: LensConfig,
  maxRateInView: number
): { fill: string; stroke: string; badgeText: string; isHole: boolean } {
  const total = Math.max(1, stats.total);

  if (lens.mode === 'heatmap') {
    const count = getTargetCount(stats, lens.heatmapTarget);
    const rate = count / total;
    if (count === 0) {
      return {
        fill: '#0f1623',
        stroke: '#1e293b',
        badgeText: '0%',
        isHole: true,
      };
    }
    const denom = lens.autoScale ? Math.max(maxRateInView, 0.001) : 1.0;
    // Perceptual power curve so 1%-10% pockets stand out clearly against 0% holes
    const t = Math.pow(Math.min(1, rate / denom), 0.45);
    const targetHex = LANG_COLORS[lens.heatmapTarget] || '#22d3ee';
    // Blend from deep indigo-slate -> mid tone -> bright target accent
    const midHex = mixHex('#172554', targetHex, 0.45);
    const fill = t < 0.5 ? mixHex('#131c31', midHex, t * 2) : mixHex(midHex, targetHex, (t - 0.5) * 2);
    const stroke = mixHex('#334155', targetHex, 0.55);
    const pct = rate * 100;
    const badgeText = pct >= 10 ? `${pct.toFixed(0)}%` : pct >= 1 ? `${pct.toFixed(1)}%` : `${pct.toFixed(2)}%`;
    return { fill, stroke, badgeText, isHole: false };
  }

  if (lens.mode === 'diff') {
    const countA = getTargetCount(stats, lens.diffA);
    const countB = getTargetCount(stats, lens.diffB);
    if (countA === 0 && countB === 0) {
      return {
        fill: '#0f1623',
        stroke: '#1e293b',
        badgeText: 'hole',
        isHole: true,
      };
    }
    const rateSum = (countA + countB) / total;
    const denom = lens.autoScale ? Math.max(maxRateInView, 0.002) : 1.0;
    const intensity = 0.25 + 0.75 * Math.pow(Math.min(1, rateSum / denom), 0.45);

    // Balance in [-1, 1]: -1 = 100% B (amber), 0 = equal (emerald), +1 = 100% A (blue)
    const balance = (countA - countB) / (countA + countB);
    let hueHex: string;
    if (balance > 0) {
      hueHex = mixHex(DIFF_COLORS.shared, DIFF_COLORS.onlyA, balance);
    } else {
      hueHex = mixHex(DIFF_COLORS.shared, DIFF_COLORS.onlyB, -balance);
    }
    const fill = mixHex('#131b2c', hueHex, intensity);
    const stroke = mixHex('#334155', hueHex, 0.65);
    const badgeText = `${countA} vs ${countB}`;
    return { fill, stroke, badgeText, isHole: false };
  }

  // 'languages' mode: tint by dominant enabled South Estonian language
  let bestLang: SeLang | null = null;
  let bestCount = 0;
  let sumEnabled = 0;
  for (const lang of SE_LANGS) {
    if (!lens.enabledLangs[lang]) continue;
    const c = stats[lang];
    sumEnabled += c;
    if (c > bestCount) {
      bestCount = c;
      bestLang = lang;
    }
  }
  if (!bestLang || sumEnabled === 0) {
    return {
      fill: '#0f1623',
      stroke: '#1e293b',
      badgeText: '0',
      isHole: true,
    };
  }
  const rate = stats.any_se / total;
  const denom = lens.autoScale ? Math.max(maxRateInView, 0.001) : 1.0;
  const t = 0.28 + 0.65 * Math.pow(Math.min(1, rate / denom), 0.45);
  const domColor = LANG_COLORS[bestLang];
  const fill = mixHex('#131b2c', domColor, t);
  const stroke = mixHex('#334155', domColor, 0.65);
  return {
    fill,
    stroke,
    badgeText: `${stats.any_se} SE`,
    isHole: false,
  };
}
