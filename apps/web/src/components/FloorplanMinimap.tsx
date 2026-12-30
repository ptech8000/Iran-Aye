import React from 'react';
import { Download } from 'lucide-react';
import {
  formatArea,
  formatLength,
  type CameraPose2D,
  type FloorplanData,
  type Measurement,
  type UnitSystem,
} from '../types';

interface FloorplanMinimapProps {
  floorplan: FloorplanData | null;
  floorplanSvgUrl?: string | null;
  cameraPose: CameraPose2D;
  measurements: Measurement[];
  scaleMultiplier: number;
  unitSystem: UnitSystem;
}

export const FloorplanMinimap: React.FC<FloorplanMinimapProps> = ({
  floorplan,
  floorplanSvgUrl,
  cameraPose,
  measurements,
  scaleMultiplier,
  unitSystem,
}) => {
  if (!floorplan) {
    return (
      <div className="minimap-empty">
        <p>No 2D floorplan sliced yet.</p>
      </div>
    );
  }

  const width = 300;
  const height = 220;
  const pad = 28;
  const [minX, , minZ] = floorplan.bounds_min;
  const [maxX, , maxZ] = floorplan.bounds_max;
  const spanX = Math.max(maxX - minX, 0.5);
  const spanZ = Math.max(maxZ - minZ, 0.5);
  const scale = Math.min((width - pad * 2) / spanX, (height - pad * 2) / spanZ);
  const ox = (width - spanX * scale) * 0.5 - minX * scale;
  const oz = (height - spanZ * scale) * 0.5 - minZ * scale;

  const tx = (x: number) => ox + x * scale;
  const tz = (z: number) => oz + z * scale;

  const polyPoints = floorplan.polygon_xz.map((p) => `${tx(p[0]).toFixed(1)},${tz(p[1]).toFixed(1)}`).join(' ');

  // Camera frustum triangle in 2D map coordinates
  const cx = tx(cameraPose.x);
  const cz = tz(cameraPose.z);
  const coneLen = 28;
  const fovHalf = 0.45;
  const leftX = cx + Math.sin(cameraPose.yawRad - fovHalf) * coneLen;
  const leftZ = cz + Math.cos(cameraPose.yawRad - fovHalf) * coneLen;
  const rightX = cx + Math.sin(cameraPose.yawRad + fovHalf) * coneLen;
  const rightZ = cz + Math.cos(cameraPose.yawRad + fovHalf) * coneLen;

  const scaledArea = floorplan.floor_area_sqm * scaleMultiplier * scaleMultiplier;
  const scaledHeight = floorplan.ceiling_height_m * scaleMultiplier;

  return (
    <div className="minimap-card">
      <div className="minimap-header">
        <div>
          <h4>2D Floorplan Slice</h4>
          <span className="mono-sub">
            {formatArea(scaledArea, unitSystem)} · H {formatLength(scaledHeight, unitSystem)}
          </span>
        </div>
        {floorplanSvgUrl && (
          <a
            href={floorplanSvgUrl}
            download="iran-aye-floorplan.svg"
            className="btn btn-ghost btn-xs"
            title="Download Vector SVG Floorplan"
          >
            <Download size={13} /> SVG
          </a>
        )}
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="minimap-svg">
        <rect width={width} height={height} rx={8} fill="#0b1120" />
        <polygon points={polyPoints} fill="#0f172a" stroke="#38bdf8" strokeWidth={2.2} />

        {/* Furniture footprints */}
        {floorplan.furniture_footprints.map((item, idx) => {
          const rx = tx(item.x - item.width / 2);
          const rz = tz(item.z - item.depth / 2);
          const rw = item.width * scale;
          const rh = item.depth * scale;
          return (
            <g key={idx}>
              <rect
                x={rx}
                y={rz}
                width={rw}
                height={rh}
                rx={2.5}
                fill="#1e293b"
                stroke="#475569"
                strokeWidth={1}
              />
              <text
                x={rx + rw / 2}
                y={rz + rh / 2 + 3}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize="8"
              >
                {item.label}
              </text>
            </g>
          );
        })}

        {/* Wall length labels */}
        {floorplan.walls.map((w, i) => {
          const mx = tx((w.x1 + w.x2) / 2);
          const mz = tz((w.z1 + w.z2) / 2);
          const isHoriz = Math.abs(w.z2 - w.z1) < 0.05;
          const labelY = isHoriz ? (w.z1 < 0 ? mz - 7 : mz + 12) : mz + 3;
          const labelX = isHoriz ? mx : w.x1 < 0 ? mx - 14 : mx + 14;
          return (
            <text
              key={i}
              x={labelX}
              y={labelY}
              textAnchor="middle"
              fill="#cbd5e1"
              fontSize="8.5"
              fontFamily="JetBrains Mono, monospace"
            >
              {formatLength(w.length_m * scaleMultiplier, unitSystem)}
            </text>
          );
        })}

        {/* Saved distance/laser measurement lines projected on XZ */}
        {measurements
          .filter((m) => m.points_3d.length >= 2 && m.type !== 'area')
          .map((m) => (
            <line
              key={m.id}
              x1={tx(m.points_3d[0][0])}
              y1={tz(m.points_3d[0][2])}
              x2={tx(m.points_3d[1][0])}
              y2={tz(m.points_3d[1][2])}
              stroke={m.type === 'laser' ? '#f59e0b' : '#38bdf8'}
              strokeWidth={1.5}
              strokeDasharray="3 2"
            />
          ))}

        {/* Live camera frustum */}
        <polygon
          points={`${cx},${cz} ${leftX},${leftZ} ${rightX},${rightZ}`}
          fill="#38bdf8"
          fillOpacity={0.28}
        />
        <circle cx={cx} cy={cz} r={4} fill="#38bdf8" stroke="#0b1120" strokeWidth={1.5} />
      </svg>
    </div>
  );
};
