import type {
  Calibration,
  FloorplanData,
  HealthResponse,
  Measurement,
  ScanJob,
} from '../types';

const BASE = '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${BASE}${path}`, init);
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`API ${resp.status}: ${text || resp.statusText}`);
  }
  if (resp.status === 204) {
    return undefined as unknown as T;
  }
  return (await resp.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>('/api/health'),
  listScans: () => requestJson<ScanJob[]>('/api/scans'),
  getScan: (scanId: string) => requestJson<ScanJob>(`/api/scans/${scanId}`),
  createScan: (title: string, profile: 'fast' | 'production') =>
    requestJson<ScanJob>('/api/scans', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, profile }),
    }),
  uploadVideo: (scanId: string, file: File) => {
    const form = new FormData();
    form.append('file', file);
    return requestJson<ScanJob>(`/api/scans/${scanId}/upload`, {
      method: 'POST',
      body: form,
    });
  },
  reprocessScan: (scanId: string) =>
    requestJson<ScanJob>(`/api/scans/${scanId}/reprocess`, { method: 'POST' }),
  importBundle: (scanId: string, file: File) => {
    const form = new FormData();
    form.append('file', file);
    return requestJson<ScanJob>(`/api/scans/${scanId}/import-bundle`, {
      method: 'POST',
      body: form,
    });
  },
  getFloorplan: (scanId: string) =>
    requestJson<FloorplanData>(`/api/scans/${scanId}/floorplan`),
  createMeasurement: (
    scanId: string,
    payload: {
      type: Measurement['type'];
      label: string;
      points_3d: number[][];
      value_metric: number;
    },
  ) =>
    requestJson<Measurement>(`/api/scans/${scanId}/measurements`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  deleteMeasurement: (scanId: string, measurementId: string) =>
    requestJson<void>(`/api/scans/${scanId}/measurements/${measurementId}`, {
      method: 'DELETE',
    }),
  updateCalibration: (
    scanId: string,
    payload: {
      method: Calibration['method'];
      scale_multiplier: number;
      reference_points: number[][];
      reference_distance_m?: number;
    },
  ) =>
    requestJson<Calibration>(`/api/scans/${scanId}/calibration`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  subscribeScanEvents: (
    scanId: string,
    onEvent: (event: {
      scan_id: string;
      stage: string;
      status: string;
      progress_pct: number;
      metrics?: Record<string, unknown>;
    }) => void,
  ) => {
    const es = new EventSource(`${BASE}/api/scans/${scanId}/events`);
    es.onmessage = (ev) => {
      try {
        onEvent(JSON.parse(ev.data));
      } catch {
        // Ignore malformed heartbeat frames
      }
    };
    return () => es.close();
  },
};
