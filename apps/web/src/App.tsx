import React, { useCallback, useEffect, useState } from 'react';
import {
  Box,
  Compass,
  Crosshair,
  Eye,
  Footprints,
  Layers,
  MousePointer2,
  Pentagon,
  Plus,
  Ruler,
  Scale,
  SlidersHorizontal,
  Trash2,
  Zap,
} from 'lucide-react';
import { api } from './api/client';
import { CalibrationModal } from './components/CalibrationModal';
import { FloorplanMinimap } from './components/FloorplanMinimap';
import { UploadQueueModal } from './components/UploadQueueModal';
import { RoomViewport } from './viewer/RoomViewport';
import {
  formatArea,
  formatLength,
  type CameraPose2D,
  type FloorplanData,
  type HealthResponse,
  type Measurement,
  type RenderLayer,
  type ScanJob,
  type ToolMode,
  type UnitSystem,
  type ViewMode,
} from './types';

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [scans, setScans] = useState<ScanJob[]>([]);
  const [activeScanId, setActiveScanId] = useState<string | null>(null);
  const [floorplan, setFloorplan] = useState<FloorplanData | null>(null);

  const [toolMode, setToolMode] = useState<ToolMode>('orbit');
  const [viewMode, setViewMode] = useState<ViewMode>('dollhouse');
  const [renderLayer, setRenderLayer] = useState<RenderLayer>('hybrid');
  const [unitSystem, setUnitSystem] = useState<UnitSystem>('metric');
  const [clipY, setClipY] = useState<number>(2.55); // slices ceiling off by default for crisp dollhouse peek
  const [clipMaxY, setClipMaxY] = useState<number>(3.4);

  const [cameraPose, setCameraPose] = useState<CameraPose2D>({ x: 3.5, y: 3.2, z: 3.5, yawRad: -2.35 });
  const [cursorCoords, setCursorCoords] = useState<{ x: number; y: number; z: number } | null>(null);
  const [showUpload, setShowUpload] = useState(false);
  const [calDraft, setCalDraft] = useState<{ p1: number[]; p2: number[]; measuredMeters: number } | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const activeScan = scans.find((s) => s.id === activeScanId) || null;
  const asset = activeScan?.scene_asset || null;
  const scaleMultiplier = asset?.calibration?.scale_multiplier ?? 1.0;
  const measurements = asset?.measurements ?? [];

  const refreshScans = useCallback(async (selectId?: string) => {
    try {
      const [h, list] = await Promise.all([api.health(), api.listScans()]);
      setHealth(h);
      setScans(list);
      setApiError(null);
      if (selectId) {
        setActiveScanId(selectId);
      } else if (list.length > 0) {
        setActiveScanId((prev) => prev || list[0].id);
      }
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Unable to reach FastAPI control plane');
    }
  }, []);

  useEffect(() => {
    refreshScans();
  }, [refreshScans]);

  useEffect(() => {
    if (!activeScanId) return;
    api
      .getFloorplan(activeScanId)
      .then(setFloorplan)
      .catch(() => setFloorplan(null));
  }, [activeScanId]);

  const handleCreateMeasurement = useCallback(
    async (payload: {
      type: Measurement['type'];
      label: string;
      points_3d: number[][];
      value_metric: number;
    }) => {
      if (!activeScanId) return;
      try {
        const created = await api.createMeasurement(activeScanId, payload);
        setScans((prev) =>
          prev.map((scan) =>
            scan.id === activeScanId && scan.scene_asset
              ? {
                  ...scan,
                  scene_asset: {
                    ...scan.scene_asset,
                    measurements: [...scan.scene_asset.measurements, created],
                  },
                }
              : scan,
          ),
        );
      } catch (err) {
        setApiError(err instanceof Error ? err.message : 'Failed to save measurement');
      }
    },
    [activeScanId],
  );

  const handleDeleteMeasurement = async (mid: string) => {
    if (!activeScanId) return;
    await api.deleteMeasurement(activeScanId, mid);
    setScans((prev) =>
      prev.map((scan) =>
        scan.id === activeScanId && scan.scene_asset
          ? {
              ...scan,
              scene_asset: {
                ...scan.scene_asset,
                measurements: scan.scene_asset.measurements.filter((m) => m.id !== mid),
              },
            }
          : scan,
      ),
    );
  };

  const handleConfirmCalibration = async (trueMeters: number) => {
    if (!activeScanId || !calDraft) return;
    const newMultiplier = Number(
      (scaleMultiplier * (trueMeters / Math.max(calDraft.measuredMeters, 1e-4))).toFixed(5),
    );
    const updated = await api.updateCalibration(activeScanId, {
      method: 'manual_reference',
      scale_multiplier: newMultiplier,
      reference_points: [calDraft.p1, calDraft.p2],
      reference_distance_m: trueMeters,
    });
    setScans((prev) =>
      prev.map((scan) =>
        scan.id === activeScanId && scan.scene_asset
          ? {
              ...scan,
              scene_asset: {
                ...scan.scene_asset,
                calibration: updated,
              },
            }
          : scan,
      ),
    );
    setCalDraft(null);
    setToolMode('orbit');
  };

  const handleResetScale = async () => {
    if (!activeScanId) return;
    const updated = await api.updateCalibration(activeScanId, {
      method: 'synthetic_metric',
      scale_multiplier: 1.0,
      reference_points: [],
    });
    setScans((prev) =>
      prev.map((scan) =>
        scan.id === activeScanId && scan.scene_asset
          ? { ...scan, scene_asset: { ...scan.scene_asset, calibration: updated } }
          : scan,
      ),
    );
  };

  return (
    <div className="app-shell">
      {/* Top Studio Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">ÌA</div>
          <div>
            <h1>Ìran-Àyè</h1>
            <span className="brand-sub">Spatial Vision · 3DGS + Metric Mesh Studio</span>
          </div>
        </div>

        <div className="topbar-center">
          <select
            className="scan-select"
            value={activeScanId || ''}
            onChange={(e) => setActiveScanId(e.target.value)}
            aria-label="Active Room Scan"
          >
            {scans.map((s) => (
              <option key={s.id} value={s.id}>
                {s.title} ({s.status})
              </option>
            ))}
          </select>

          <div className="segmented">
            <button
              className={unitSystem === 'metric' ? 'active' : ''}
              onClick={() => setUnitSystem('metric')}
            >
              Metric (m)
            </button>
            <button
              className={unitSystem === 'imperial' ? 'active' : ''}
              onClick={() => setUnitSystem('imperial')}
            >
              Imperial (ft)
            </button>
          </div>
        </div>

        <div className="topbar-right">
          <span className={`status-chip ${health?.gpu_webhook_configured ? 'cloud' : 'local'}`}>
            <Zap size={12} />
            {health?.gpu_webhook_configured ? 'Cloud GPU Ready' : 'Local CPU SfM + MVS'}
          </span>
          <button className="btn btn-primary" onClick={() => setShowUpload(true)}>
            <Plus size={15} /> New Phone Scan
          </button>
        </div>
      </header>

      {apiError && <div className="global-error">{apiError}</div>}

      {/* Main Workspace */}
      <main className="workspace">
        {/* Left Floating Tool Dock */}
        <aside className="tool-dock" aria-label="Spatial Measurement Tools">
          <button
            className={`dock-btn ${toolMode === 'orbit' ? 'active' : ''}`}
            onClick={() => setToolMode('orbit')}
            title="Navigate / Orbit"
          >
            <MousePointer2 size={18} />
            <span>Orbit</span>
          </button>
          <button
            className={`dock-btn ${toolMode === 'tape' ? 'active' : ''}`}
            onClick={() => setToolMode('tape')}
            title="Point-to-Point Tape Measure"
          >
            <Ruler size={18} />
            <span>Tape</span>
          </button>
          <button
            className={`dock-btn ${toolMode === 'area' ? 'active' : ''}`}
            onClick={() => setToolMode('area')}
            title="Floor Polygon Area"
          >
            <Pentagon size={18} />
            <span>Area</span>
          </button>
          <button
            className={`dock-btn ${toolMode === 'laser' ? 'active' : ''}`}
            onClick={() => setToolMode('laser')}
            title="Wall-to-Wall Normal Laser"
          >
            <Crosshair size={18} />
            <span>Laser</span>
          </button>
          <div className="dock-divider" />
          <button
            className={`dock-btn ${toolMode === 'calibrate' ? 'active' : ''}`}
            onClick={() => setToolMode('calibrate')}
            title="1-Click Reference Scale Calibration"
          >
            <Scale size={18} />
            <span>Calibrate</span>
          </button>
        </aside>

        {/* Center Hybrid 3D Viewport */}
        <section className="stage-area">
          <RoomViewport
            meshUrl={asset?.mesh_url}
            splatUrl={asset?.splat_url}
            scaleMultiplier={scaleMultiplier}
            clipY={clipY}
            viewMode={viewMode}
            renderLayer={renderLayer}
            toolMode={toolMode}
            unitSystem={unitSystem}
            measurements={measurements}
            onCreateMeasurement={handleCreateMeasurement}
            onCalibrationPointsPicked={(p1, p2, measuredMeters) =>
              setCalDraft({ p1, p2, measuredMeters })
            }
            onCameraMove={setCameraPose}
            onCursorCoords={setCursorCoords}
            onSceneBounds={(b) => {
              const topY = Math.max(2.4, Number((b.max[1] + 0.35).toFixed(2)));
              setClipMaxY(topY);
              setClipY(Number(Math.min(topY, Math.max(2.1, b.max[1] - 0.12)).toFixed(2)));
            }}
          />

          {/* Bottom Viewport Control Bar */}
          <div className="viewport-hud">
            <div className="segmented">
              <button
                className={viewMode === 'dollhouse' ? 'active' : ''}
                onClick={() => setViewMode('dollhouse')}
              >
                <Compass size={14} /> Dollhouse
              </button>
              <button
                className={viewMode === 'walkthrough' ? 'active' : ''}
                onClick={() => {
                  setViewMode('walkthrough');
                  setClipY(3.1);
                }}
              >
                <Footprints size={14} /> Walkthrough
              </button>
            </div>

            <div className="segmented">
              <button
                className={renderLayer === 'hybrid' ? 'active' : ''}
                onClick={() => setRenderLayer('hybrid')}
              >
                <Layers size={14} /> Hybrid
              </button>
              <button
                className={renderLayer === 'splat' ? 'active' : ''}
                onClick={() => setRenderLayer('splat')}
              >
                <Eye size={14} /> Splat Only
              </button>
              <button
                className={renderLayer === 'xray' ? 'active' : ''}
                onClick={() => setRenderLayer('xray')}
              >
                <Box size={14} /> X-Ray Mesh
              </button>
            </div>

            <div className="clip-control">
              <SlidersHorizontal size={14} className="accent-cyan" />
              <span>Ceiling Y-Cut</span>
              <input
                type="range"
                min={0.5}
                max={clipMaxY}
                step={0.05}
                value={Math.min(clipY, clipMaxY)}
                onChange={(e) => setClipY(Number(e.target.value))}
              />
              <span className="mono-val">{formatLength(clipY, unitSystem)}</span>
            </div>

            <div className="cursor-readout">
              {cursorCoords ? (
                <span>
                  X {cursorCoords.x.toFixed(2)} · Y {cursorCoords.y.toFixed(2)} · Z{' '}
                  {cursorCoords.z.toFixed(2)} m
                </span>
              ) : (
                <span>Hover mesh surface for XYZ</span>
              )}
            </div>
          </div>
        </section>

        {/* Right Inspector Sidebar */}
        <aside className="inspector">
          {/* Synchronized 2D Floorplan Minimap */}
          <FloorplanMinimap
            floorplan={floorplan}
            floorplanSvgUrl={asset?.floorplan_url}
            cameraPose={cameraPose}
            measurements={measurements}
            scaleMultiplier={scaleMultiplier}
            unitSystem={unitSystem}
          />

          {/* Calibration Status Card */}
          <div className="panel-card">
            <div className="panel-head">
              <h4>Metric Scale Calibration</h4>
              {Math.abs(scaleMultiplier - 1.0) > 0.001 && (
                <button className="btn btn-ghost btn-xs" onClick={handleResetScale}>
                  Reset 1.0×
                </button>
              )}
            </div>
            <div className="metric-grid">
              <div>
                <span className="label-muted">Method</span>
                <strong>{asset?.calibration?.method ?? 'unidepth'}</strong>
              </div>
              <div>
                <span className="label-muted">Scale Factor</span>
                <strong className="accent-cyan">{scaleMultiplier.toFixed(4)}×</strong>
              </div>
              <div>
                <span className="label-muted">Floor Area</span>
                <strong>
                  {formatArea(
                    (asset?.estimated_floor_area_sqm ?? 0) * scaleMultiplier * scaleMultiplier,
                    unitSystem,
                  )}
                </strong>
              </div>
              <div>
                <span className="label-muted">Profile</span>
                <strong>{activeScan?.profile ?? 'fast'}</strong>
              </div>
            </div>
          </div>

          {/* Saved Measurements List */}
          <div className="panel-card grow-panel">
            <div className="panel-head">
              <h4>Measurements ({measurements.length})</h4>
              <span className="mono-sub">BVH Raycast</span>
            </div>
            {measurements.length === 0 ? (
              <p className="empty-copy">
                Pick <strong>Tape</strong>, <strong>Area</strong>, or <strong>Laser</strong> on the left
                dock to measure directly on the metric room mesh.
              </p>
            ) : (
              <ul className="measure-list">
                {measurements.map((m) => {
                  const displayVal =
                    m.type === 'area'
                      ? formatArea(m.value_metric * scaleMultiplier * scaleMultiplier, unitSystem)
                      : formatLength(m.value_metric * scaleMultiplier, unitSystem);
                  return (
                    <li key={m.id} className="measure-item">
                      <div>
                        <span className={`tag tag-${m.type}`}>{m.type}</span>
                        <span className="measure-name">{m.label}</span>
                      </div>
                      <div className="measure-right">
                        <strong className="mono-val">{displayVal}</strong>
                        <button
                          className="icon-btn danger"
                          onClick={() => handleDeleteMeasurement(m.id)}
                          title="Delete measurement"
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </aside>
      </main>

      {showUpload && (
        <UploadQueueModal
          health={health}
          onScanCompleted={(scan) => {
            setShowUpload(false);
            refreshScans(scan.id);
          }}
          onClose={() => setShowUpload(false)}
        />
      )}

      {calDraft && (
        <CalibrationModal
          measuredMeters={calDraft.measuredMeters}
          currentScale={scaleMultiplier}
          onConfirm={handleConfirmCalibration}
          onClose={() => setCalDraft(null)}
        />
      )}
    </div>
  );
};

export default App;
