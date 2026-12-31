export type ToolMode = 'orbit' | 'tape' | 'area' | 'laser' | 'calibrate';
export type ViewMode = 'dollhouse' | 'walkthrough';
export type RenderLayer = 'hybrid' | 'splat' | 'xray';
export type UnitSystem = 'metric' | 'imperial';

export interface StageRun {
  id: string;
  stage_name: string;
  duration_sec: number;
  vram_peak_gb: number;
  metrics: Record<string, unknown>;
  error_log?: string | null;
}

export interface Calibration {
  id: string;
  method: 'arkit' | 'unidepth' | 'manual_reference' | 'synthetic_metric' | 'camera_height_prior';
  scale_multiplier: number;
  reference_points: number[][];
  reference_distance_m?: number | null;
}

export interface Measurement {
  id: string;
  type: 'distance' | 'area' | 'laser' | 'height' | 'note';
  label: string;
  points_3d: number[][];
  value_metric: number;
  created_at: string;
}

export interface SceneAsset {
  id: string;
  splat_url?: string | null;
  splat_ply_url?: string | null;
  mesh_url?: string | null;
  floorplan_url?: string | null;
  floorplan_json_url?: string | null;
  thumbnail_url?: string | null;
  bounds_min_max: { min?: number[]; max?: number[] };
  estimated_floor_area_sqm: number;
  calibration?: Calibration | null;
  measurements: Measurement[];
}

export interface ScanJob {
  id: string;
  title: string;
  status: string;
  progress_pct: number;
  profile: 'fast' | 'production';
  video_object_key?: string | null;
  video_metadata: Record<string, unknown>;
  created_at: string;
  completed_at?: string | null;
  stage_runs: StageRun[];
  scene_asset?: SceneAsset | null;
}

export interface WallSegment2D {
  x1: number;
  z1: number;
  x2: number;
  z2: number;
  length_m: number;
}

export interface FurnitureFootprint {
  label: string;
  x: number;
  z: number;
  width: number;
  depth: number;
}

export interface FloorplanData {
  bounds_min: number[];
  bounds_max: number[];
  floor_area_sqm: number;
  perimeter_m: number;
  ceiling_height_m: number;
  polygon_xz: number[][];
  walls: WallSegment2D[];
  furniture_footprints: FurnitureFootprint[];
}

export interface CameraPose2D {
  x: number;
  y: number;
  z: number;
  yawRad: number;
}

export interface HealthResponse {
  status: string;
  service: string;
  gpu_mode: 'cloud_webhook' | 'local_cpu_sfm' | 'local_preview';
  gpu_webhook_configured: boolean;
}

export function formatLength(meters: number, unit: UnitSystem): string {
  if (unit === 'imperial') {
    const totalInches = meters * 39.3701;
    const feet = Math.floor(totalInches / 12);
    const inches = totalInches - feet * 12;
    return `${feet}' ${inches.toFixed(1)}"`;
  }
  return `${meters.toFixed(2)} m`;
}

export function formatArea(sqm: number, unit: UnitSystem): string {
  if (unit === 'imperial') {
    return `${(sqm * 10.7639).toFixed(1)} ft²`;
  }
  return `${sqm.toFixed(2)} m²`;
}
