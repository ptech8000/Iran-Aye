import React, { useState } from 'react';
import { CheckCircle2, Cloud, Film, Upload, X } from 'lucide-react';
import { api } from '../api/client';
import type { HealthResponse, ScanJob } from '../types';

interface UploadQueueModalProps {
  health: HealthResponse | null;
  onScanCompleted: (scan: ScanJob) => void;
  onClose: () => void;
}

const PIPELINE_STAGES = [
  { key: '01_keyframes', label: 'Stage 1 · Sharpness & Optical Flow Keyframes' },
  { key: '02_sfm', label: 'Stage 2 · HLOC (SuperPoint + LightGlue) + COLMAP' },
  { key: '03_metric_align', label: 'Stage 3 · Gravity Floor RANSAC + UniDepth v2 Scale' },
  { key: '04_train_splat', label: 'Stage 4 · 2DGS / MCMC Splat + Bilateral Grid' },
  { key: '05_export', label: 'Stage 5 · .spz Splat + TSDF .glb + 2D Floorplan' },
];

export const UploadQueueModal: React.FC<UploadQueueModalProps> = ({
  health,
  onScanCompleted,
  onClose,
}) => {
  const [title, setTitle] = useState('My Room Walkthrough');
  const [profile, setProfile] = useState<'fast' | 'production'>('fast');
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [currentStage, setCurrentStage] = useState<string>('');
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setError(null);
    setUploading(true);
    setProgressPct(5);
    setCurrentStage('uploading');

    try {
      const created = await api.createScan(title.trim() || 'Room Scan', profile);
      if (file.name.toLowerCase().endsWith('.zip')) {
        setProgressPct(60);
        setCurrentStage('05_export');
        const imported = await api.importBundle(created.id, file);
        setProgressPct(100);
        setUploading(false);
        onScanCompleted(imported);
        return;
      }

      const unsubscribe = api.subscribeScanEvents(created.id, async (ev) => {
        setProgressPct(ev.progress_pct);
        setCurrentStage(ev.stage);
        if (ev.status === 'ready') {
          unsubscribe();
          const full = await api.getScan(created.id);
          setUploading(false);
          onScanCompleted(full);
        } else if (ev.status === 'failed') {
          unsubscribe();
          setUploading(false);
          setError('GPU pipeline reported a failure. Check stage logs.');
        }
      });

      await api.uploadVideo(created.id, file);
    } catch (err) {
      setUploading(false);
      setError(err instanceof Error ? err.message : 'Upload failed');
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal-card modal-wide">
        <div className="modal-head">
          <div className="modal-title-row">
            <Film size={18} className="accent-cyan" />
            <h3>New Phone Video Room Scan</h3>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="Close">
            <X size={16} />
          </button>
        </div>

        <div className="cloud-banner">
          <Cloud size={16} className="accent-cyan" />
          <div>
            <strong>
              Compute Mode:{' '}
              {health?.gpu_webhook_configured
                ? 'Cloud GPU Webhook (Modal / RunPod · 2DGS)'
                : 'Local CPU Reconstruction (OpenCV SIFT SfM + StereoSGBM)'}
            </strong>
            <p>
              {health?.gpu_webhook_configured
                ? 'Uploads dispatch automatically to your deployed NVIDIA CUDA serverless worker.'
                : 'Uploads reconstruct your actual video locally via SIFT SfM + Left-Right StereoSGBM + voxel surface meshing. For photorealistic 2DGS, deploy infra/modal_worker.py or import a Colab .zip bundle.'}
            </p>
          </div>
        </div>

        {!uploading ? (
          <form onSubmit={handleSubmit} className="upload-form">
            <div className="form-grid">
              <label className="field-label">
                Room Name
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="text-input"
                  required
                />
              </label>

              <label className="field-label">
                Compute Profile
                <select
                  value={profile}
                  onChange={(e) => setProfile(e.target.value as 'fast' | 'production')}
                  className="text-input"
                >
                  <option value="fast">Fast (56 keyframes · CPU / T4 GPU)</option>
                  <option value="production">Production (76–200 keyframes · L40S / RTX 4090)</option>
                </select>
              </label>
            </div>

            <label className="dropzone">
              <Upload size={22} className="accent-cyan" />
              <span>
                {file
                  ? `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`
                  : 'Select phone video (.mp4 / .mov) OR Colab GPU bundle (.zip)'}
              </span>
              <input
                type="file"
                accept=".mp4,.mov,.m4v,.webm,.zip,video/*"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
              />
            </label>

            <div className="capture-tips">
              <h5>Quick Capture Checklist (Android / iPhone)</h5>
              <ul>
                <li>1080p or 4K @ 30fps · 1× wide lens (no mid-clip zoom)</li>
                <li>Walk slowly around perimeter with 60–70% wall overlap and close the loop</li>
                <li>Keep ceiling fans/people still and note 1 known length (e.g., 2.10m door)</li>
              </ul>
            </div>

            {error && <div className="error-box">{error}</div>}

            <div className="modal-actions">
              <button type="button" className="btn btn-ghost" onClick={onClose}>
                Cancel
              </button>
              <button type="submit" className="btn btn-primary" disabled={!file}>
                Upload &amp; Start 5-Stage Pipeline
              </button>
            </div>
          </form>
        ) : (
          <div className="progress-panel">
            <div className="progress-header">
              <span>Reconstructing &ldquo;{title}&rdquo;</span>
              <strong>{progressPct}%</strong>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${progressPct}%` }} />
            </div>
            <div className="stage-list">
              {PIPELINE_STAGES.map((st, idx) => {
                const threshold = (idx + 1) * 18;
                const done = progressPct >= threshold;
                const active = currentStage === st.key;
                return (
                  <div key={st.key} className={`stage-row ${done ? 'done' : active ? 'active' : ''}`}>
                    <CheckCircle2 size={15} />
                    <span>{st.label}</span>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
