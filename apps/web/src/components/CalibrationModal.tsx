import React, { useState } from 'react';
import { Ruler, X } from 'lucide-react';

interface CalibrationModalProps {
  measuredMeters: number;
  currentScale: number;
  onConfirm: (trueDistanceMeters: number) => void;
  onClose: () => void;
}

const PRESETS = [
  { label: 'Standard Door Height', meters: 2.1 },
  { label: 'Standard Door Width', meters: 0.9 },
  { label: 'Work Desk Height', meters: 0.74 },
  { label: 'A4 Sheet Length', meters: 0.297 },
];

export const CalibrationModal: React.FC<CalibrationModalProps> = ({
  measuredMeters,
  currentScale,
  onConfirm,
  onClose,
}) => {
  const [trueMeters, setTrueMeters] = useState<string>(measuredMeters.toFixed(2));
  const parsed = Number.parseFloat(trueMeters);
  const valid = Number.isFinite(parsed) && parsed > 0.05 && parsed < 50;
  const newMultiplier = valid ? currentScale * (parsed / Math.max(measuredMeters, 1e-4)) : currentScale;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal-card">
        <div className="modal-head">
          <div className="modal-title-row">
            <Ruler size={18} className="accent-cyan" />
            <h3>1-Click Reference Scale Calibration</h3>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="Close">
            <X size={16} />
          </button>
        </div>

        <p className="modal-desc">
          Snap the global metric coordinate space in real time (Tier 3 calibration, ~1% accuracy) without
          retraining the Gaussian Splat.
        </p>

        <div className="cal-readout">
          <div>
            <span>Current Measured Span</span>
            <strong>{measuredMeters.toFixed(3)} m</strong>
          </div>
          <div>
            <span>Resulting Scale Multiplier</span>
            <strong className="accent-cyan">{newMultiplier.toFixed(4)}×</strong>
          </div>
        </div>

        <label className="field-label">
          True Physical Length (meters)
          <input
            type="number"
            step="0.01"
            min="0.05"
            max="50"
            value={trueMeters}
            onChange={(e) => setTrueMeters(e.target.value)}
            className="text-input"
          />
        </label>

        <div className="preset-row">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              className="chip-btn"
              onClick={() => setTrueMeters(String(p.meters))}
            >
              {p.label} ({p.meters}m)
            </button>
          ))}
        </div>

        <div className="modal-actions">
          <button className="btn btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button
            className="btn btn-primary"
            disabled={!valid}
            onClick={() => valid && onConfirm(parsed)}
          >
            Apply Metric Scale
          </button>
        </div>
      </div>
    </div>
  );
};
