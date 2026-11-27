declare module 'd3-voronoi-treemap' {
  import type { HierarchyNode } from 'd3-hierarchy';

  export interface VoronoiPolygon extends Array<[number, number]> {
    site?: { x: number; y: number; weight: number };
  }

  export interface VoronoiHierarchyNode<T> extends HierarchyNode<T> {
    polygon?: VoronoiPolygon;
  }

  export interface VoronoiTreemapLayout {
    <T>(root: HierarchyNode<T>): void;
    clip(): [number, number][];
    clip(polygon: [number, number][]): this;
    convergenceRatio(): number;
    convergenceRatio(ratio: number): this;
    maxIterationCount(): number;
    maxIterationCount(count: number): this;
    minWeightRatio(): number;
    minWeightRatio(ratio: number): this;
    prng(): () => number;
    prng(fn: () => number): this;
  }

  export function voronoiTreemap(): VoronoiTreemapLayout;
}
