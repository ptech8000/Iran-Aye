import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from 'three-mesh-bvh';
import { createGaussianSplatObject, loadSpzCloud } from './spzLoader';
import {
  formatArea,
  formatLength,
  type CameraPose2D,
  type Measurement,
  type RenderLayer,
  type ToolMode,
  type UnitSystem,
  type ViewMode,
} from '../types';

// Enable three-mesh-bvh accelerated raycasting on Three.js meshes once
(THREE.BufferGeometry.prototype as unknown as Record<string, unknown>).computeBoundsTree = computeBoundsTree;
(THREE.BufferGeometry.prototype as unknown as Record<string, unknown>).disposeBoundsTree = disposeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

interface RoomViewportProps {
  meshUrl?: string | null;
  splatUrl?: string | null;
  scaleMultiplier: number;
  clipY: number;
  viewMode: ViewMode;
  renderLayer: RenderLayer;
  toolMode: ToolMode;
  unitSystem: UnitSystem;
  measurements: Measurement[];
  onCreateMeasurement: (m: {
    type: Measurement['type'];
    label: string;
    points_3d: number[][];
    value_metric: number;
  }) => void;
  onCalibrationPointsPicked: (p1: number[], p2: number[], measuredMeters: number) => void;
  onCameraMove: (pose: CameraPose2D) => void;
  onCursorCoords: (coords: { x: number; y: number; z: number } | null) => void;
  onSceneBounds?: (bounds: { min: number[]; max: number[] }) => void;
}

interface ProjectedLabel {
  id: string;
  text: string;
  subtext?: string;
  color: string;
  worldPos: THREE.Vector3;
}

function polygonAreaXZ(pts: THREE.Vector3[]): number {
  if (pts.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += a.x * b.z - b.x * a.z;
  }
  return Math.abs(sum) * 0.5;
}

export const RoomViewport: React.FC<RoomViewportProps> = ({
  meshUrl,
  splatUrl,
  scaleMultiplier,
  clipY,
  viewMode,
  renderLayer,
  toolMode,
  unitSystem,
  measurements,
  onCreateMeasurement,
  onCalibrationPointsPicked,
  onCameraMove,
  onCursorCoords,
  onSceneBounds,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const labelLayerRef = useRef<HTMLDivElement>(null);

  const [loadingState, setLoadingState] = useState<{ mesh: boolean; splat: boolean; splatCount: number }>({
    mesh: false,
    splat: false,
    splatCount: 0,
  });
  const [draftPoints, setDraftPoints] = useState<THREE.Vector3[]>([]);
  const [statusHint, setStatusHint] = useState<string>('');

  // Mutable refs accessed cleanly from animation & pointer handlers without rebuilding WebGL context
  const stateRef = useRef({
    toolMode,
    viewMode,
    renderLayer,
    unitSystem,
    scaleMultiplier,
    clipY,
    draftPoints,
    measurements,
  });
  stateRef.current = {
    toolMode,
    viewMode,
    renderLayer,
    unitSystem,
    scaleMultiplier,
    clipY,
    draftPoints,
    measurements,
  };

  const callbacksRef = useRef({
    onCreateMeasurement,
    onCalibrationPointsPicked,
    onCameraMove,
    onCursorCoords,
    onSceneBounds,
  });
  callbacksRef.current = {
    onCreateMeasurement,
    onCalibrationPointsPicked,
    onCameraMove,
    onCursorCoords,
    onSceneBounds,
  };

  // Three.js object refs
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const sceneRootRef = useRef<THREE.Group | null>(null);
  const bvhMeshesRef = useRef<THREE.Mesh[]>([]);
  const wireframeGroupRef = useRef<THREE.Group | null>(null);
  const splatMatRef = useRef<THREE.ShaderMaterial | null>(null);
  const splatObjRef = useRef<THREE.Points | null>(null);
  const clipPlaneRef = useRef<THREE.Plane>(new THREE.Plane(new THREE.Vector3(0, -1, 0), clipY));
  const overlayGroupRef = useRef<THREE.Group | null>(null);
  const hoverMarkerRef = useRef<THREE.Mesh | null>(null);
  const labelsRef = useRef<ProjectedLabel[]>([]);

  // Reset draft points when switching tools
  useEffect(() => {
    setDraftPoints([]);
    if (toolMode === 'tape') setStatusHint('Click point A, then point B on any surface');
    else if (toolMode === 'area') setStatusHint('Click floor corners (3+ pts) · Click "Finish Area" or double-click');
    else if (toolMode === 'laser') setStatusHint('Click any wall to shoot a normal-aligned laser to the opposite wall');
    else if (toolMode === 'calibrate') setStatusHint('Click 2 ends of a known object (e.g., 2.10m door frame)');
    else setStatusHint('');
  }, [toolMode]);

  // Initialize Three.js WebGL2 renderer, lighting, controls, and walkthrough physics once
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#090d16');
    scene.fog = new THREE.Fog('#090d16', 16, 36);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(48, el.clientWidth / Math.max(el.clientHeight, 1), 0.05, 80);
    camera.position.set(4.3, 5.2, 4.6);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.localClippingEnabled = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    el.appendChild(renderer.domElement);

    // Architectural studio lighting
    const hemi = new THREE.HemisphereLight('#e2ecff', '#27201a', 1.15);
    scene.add(hemi);
    const keyLight = new THREE.DirectionalLight('#fff6ea', 1.35);
    keyLight.position.set(5.5, 7.5, 4.0);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight('#7dd3fc', 0.45);
    fillLight.position.set(-5.0, 4.0, -4.5);
    scene.add(fillLight);

    // Metric ground reference grid (1 square = 0.5m)
    const grid = new THREE.GridHelper(16, 32, '#1e3a5f', '#131d31');
    grid.position.y = -0.045;
    scene.add(grid);

    const root = new THREE.Group();
    root.name = 'MetricSceneRoot';
    scene.add(root);
    sceneRootRef.current = root;

    const overlayGroup = new THREE.Group();
    overlayGroup.name = 'MeasurementOverlays';
    scene.add(overlayGroup);
    overlayGroupRef.current = overlayGroup;

    // Hover snap ring / dot
    const hoverGeo = new THREE.SphereGeometry(0.035, 16, 16);
    const hoverMat = new THREE.MeshBasicMaterial({ color: '#38bdf8', depthTest: false });
    const hoverMarker = new THREE.Mesh(hoverGeo, hoverMat);
    hoverMarker.visible = false;
    hoverMarker.renderOrder = 999;
    scene.add(hoverMarker);
    hoverMarkerRef.current = hoverMarker;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.55, 0);
    controls.maxDistance = 20;
    controls.minDistance = 0.5;
    controlsRef.current = controls;

    // First-person walkthrough keyboard & drag-look state
    const keys = new Set<string>();
    let fpYaw = Math.PI * 0.25;
    let fpPitch = -0.08;
    let isLooking = false;
    let lastPointer = { x: 0, y: 0 };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      keys.add(e.code);
    };
    const onKeyUp = (e: KeyboardEvent) => keys.delete(e.code);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);

    const raycaster = new THREE.Raycaster();
    (raycaster as unknown as { firstHitOnly: boolean }).firstHitOnly = true;
    const pointerNdc = new THREE.Vector2();

    const castToMesh = (clientX: number, clientY: number): THREE.Intersection | null => {
      if (!bvhMeshesRef.current.length) return null;
      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(bvhMeshesRef.current, false);
      // Respect Y-clipping plane so user clicks visible interior geometry rather than clipped ceiling
      const maxY = stateRef.current.clipY;
      for (const hit of hits) {
        if (hit.point.y <= maxY + 0.02) {
          return hit;
        }
      }
      return null;
    };

    let pointerDownPos = { x: 0, y: 0 };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
      if (stateRef.current.viewMode === 'walkthrough' && stateRef.current.toolMode === 'orbit') {
        isLooking = true;
        lastPointer = { x: e.clientX, y: e.clientY };
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      if (isLooking && stateRef.current.viewMode === 'walkthrough') {
        const dx = e.clientX - lastPointer.x;
        const dy = e.clientY - lastPointer.y;
        lastPointer = { x: e.clientX, y: e.clientY };
        fpYaw -= dx * 0.004;
        fpPitch = Math.max(-1.1, Math.min(1.1, fpPitch - dy * 0.004));
        return;
      }

      const hit = castToMesh(e.clientX, e.clientY);
      if (hit) {
        callbacksRef.current.onCursorCoords({
          x: hit.point.x,
          y: hit.point.y,
          z: hit.point.z,
        });
        if (stateRef.current.toolMode !== 'orbit') {
          const p = hit.point.clone();
          if (stateRef.current.toolMode === 'area') p.y = 0.02;
          hoverMarker.position.copy(p);
          hoverMarker.visible = true;
        } else {
          hoverMarker.visible = false;
        }
      } else {
        callbacksRef.current.onCursorCoords(null);
        hoverMarker.visible = false;
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      isLooking = false;
      const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (moved > 5 || stateRef.current.toolMode === 'orbit') return;

      const hit = castToMesh(e.clientX, e.clientY);
      if (!hit) return;

      const mode = stateRef.current.toolMode;
      const scale = stateRef.current.scaleMultiplier;
      // Store unscaled base coordinates so rescaling updates everything cleanly
      const worldPt = hit.point.clone();
      const basePt = worldPt.clone().divideScalar(scale);

      if (mode === 'tape') {
        const prev = stateRef.current.draftPoints;
        if (prev.length === 0) {
          setDraftPoints([worldPt]);
        } else {
          const p1World = prev[0];
          const p1Base = p1World.clone().divideScalar(scale);
          const distBase = p1Base.distanceTo(basePt);
          const count = stateRef.current.measurements.filter((m) => m.type === 'distance').length + 1;
          callbacksRef.current.onCreateMeasurement({
            type: 'distance',
            label: `Tape #${count}`,
            points_3d: [
              [p1Base.x, p1Base.y, p1Base.z],
              [basePt.x, basePt.y, basePt.z],
            ],
            value_metric: Number(distBase.toFixed(4)),
          });
          setDraftPoints([]);
        }
      } else if (mode === 'calibrate') {
        const prev = stateRef.current.draftPoints;
        if (prev.length === 0) {
          setDraftPoints([worldPt]);
        } else {
          const p1Base = prev[0].clone().divideScalar(scale);
          const distWorld = prev[0].distanceTo(worldPt);
          callbacksRef.current.onCalibrationPointsPicked(
            [p1Base.x, p1Base.y, p1Base.z],
            [basePt.x, basePt.y, basePt.z],
            distWorld,
          );
          setDraftPoints([]);
        }
      } else if (mode === 'area') {
        const floorPt = new THREE.Vector3(worldPt.x, 0.02, worldPt.z);
        setDraftPoints((pts) => [...pts, floorPt]);
      } else if (mode === 'laser') {
        // Shoot ray along clicked surface normal to find opposite wall
        if (!hit.face) return;
        const normalMatrix = new THREE.Matrix3().getNormalMatrix(hit.object.matrixWorld);
        const worldNormal = hit.face.normal.clone().applyMatrix3(normalMatrix).normalize();
        // Ensure ray points into the room (toward camera)
        const toCam = camera.position.clone().sub(worldPt).normalize();
        if (worldNormal.dot(toCam) < 0) worldNormal.negate();

        const origin = worldPt.clone().addScaledVector(worldNormal, 0.03);
        const laserRay = new THREE.Raycaster(origin, worldNormal, 0.02, 20.0);
        const oppHits = laserRay.intersectObjects(bvhMeshesRef.current, false);
        const opp = oppHits.find((h) => h.point.y <= stateRef.current.clipY + 0.05);
        if (opp) {
          const p1Base = worldPt.clone().divideScalar(scale);
          const p2Base = opp.point.clone().divideScalar(scale);
          const spanBase = p1Base.distanceTo(p2Base);
          const count = stateRef.current.measurements.filter((m) => m.type === 'laser').length + 1;
          callbacksRef.current.onCreateMeasurement({
            type: 'laser',
            label: `Laser Span #${count}`,
            points_3d: [
              [p1Base.x, p1Base.y, p1Base.z],
              [p2Base.x, p2Base.y, p2Base.z],
            ],
            value_metric: Number(spanBase.toFixed(4)),
          });
        }
      }
    };

    const onDoubleClick = () => {
      if (stateRef.current.toolMode === 'area' && stateRef.current.draftPoints.length >= 3) {
        const scale = stateRef.current.scaleMultiplier;
        const basePts = stateRef.current.draftPoints.map((p) => p.clone().divideScalar(scale));
        const area = polygonAreaXZ(basePts);
        const count = stateRef.current.measurements.filter((m) => m.type === 'area').length + 1;
        callbacksRef.current.onCreateMeasurement({
          type: 'area',
          label: `Floor Area #${count}`,
          points_3d: basePts.map((p) => [p.x, 0.02, p.z]),
          value_metric: Number(area.toFixed(4)),
        });
        setDraftPoints([]);
      }
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('dblclick', onDoubleClick);

    const resizeObserver = new ResizeObserver(() => {
      if (!el) return;
      camera.aspect = el.clientWidth / Math.max(el.clientHeight, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(el.clientWidth, el.clientHeight);
    });
    resizeObserver.observe(el);

    let rafId = 0;
    let lastTime = performance.now();
    let frameCount = 0;
    const forward = new THREE.Vector3();
    const right = new THREE.Vector3();
    const moveVec = new THREE.Vector3();
    const projVec = new THREE.Vector3();

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min((now - lastTime) / 1000, 0.1);
      lastTime = now;

      if (stateRef.current.viewMode === 'walkthrough') {
        controls.enabled = false;
        const eyeY = 1.6 * stateRef.current.scaleMultiplier;
        camera.position.y = eyeY;

        const lookDir = new THREE.Vector3(
          Math.sin(fpYaw) * Math.cos(fpPitch),
          Math.sin(fpPitch),
          Math.cos(fpYaw) * Math.cos(fpPitch),
        );
        camera.lookAt(camera.position.clone().add(lookDir));

        forward.set(Math.sin(fpYaw), 0, Math.cos(fpYaw)).normalize();
        right.set(forward.z, 0, -forward.x).normalize();
        moveVec.set(0, 0, 0);
        if (keys.has('KeyW') || keys.has('ArrowUp')) moveVec.add(forward);
        if (keys.has('KeyS') || keys.has('ArrowDown')) moveVec.sub(forward);
        if (keys.has('KeyD') || keys.has('ArrowRight')) moveVec.add(right);
        if (keys.has('KeyA') || keys.has('ArrowLeft')) moveVec.sub(right);

        if (moveVec.lengthSq() > 0) {
          moveVec.normalize();
          const step = moveVec.clone().multiplyScalar(2.4 * dt);
          // BVH wall collision check
          const colRay = new THREE.Raycaster(camera.position, moveVec, 0.05, 0.55);
          const blocked = colRay.intersectObjects(bvhMeshesRef.current, false).length > 0;
          if (!blocked) {
            camera.position.add(step);
          }
        }
      } else {
        controls.enabled = true;
        controls.update();
      }

      renderer.render(scene, camera);

      // Update projected 2D labels directly on DOM for smooth 60fps overlays
      if (labelLayerRef.current) {
        const w = el.clientWidth;
        const h = el.clientHeight;
        const children = labelLayerRef.current.children;
        for (let i = 0; i < labelsRef.current.length && i < children.length; i++) {
          const item = labelsRef.current[i];
          const node = children[i] as HTMLElement;
          projVec.copy(item.worldPos).project(camera);
          if (projVec.z > 1 || projVec.z < -1) {
            node.style.display = 'none';
          } else {
            const x = (projVec.x * 0.5 + 0.5) * w;
            const y = (-projVec.y * 0.5 + 0.5) * h;
            node.style.display = 'flex';
            node.style.transform = `translate(-50%, -100%) translate(${x.toFixed(1)}px, ${(y - 8).toFixed(1)}px)`;
          }
        }
      }

      // Emit camera pose to 2D floorplan minimap (~15Hz)
      frameCount++;
      if (frameCount % 4 === 0) {
        const dir = new THREE.Vector3();
        camera.getWorldDirection(dir);
        const scale = stateRef.current.scaleMultiplier;
        callbacksRef.current.onCameraMove({
          x: camera.position.x / scale,
          y: camera.position.y / scale,
          z: camera.position.z / scale,
          yawRad: Math.atan2(dir.x, dir.z),
        });
      }
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('dblclick', onDoubleClick);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) {
        el.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Load `.glb` collision mesh + compute BVH acceleration tree
  useEffect(() => {
    const root = sceneRootRef.current;
    if (!root || !meshUrl) return;

    let cancelled = false;
    setLoadingState((s) => ({ ...s, mesh: true }));

    // Clean previous mesh objects
    const prevMesh = root.getObjectByName('CollisionMeshGroup');
    if (prevMesh) root.remove(prevMesh);
    const prevWire = root.getObjectByName('XRayWireframeGroup');
    if (prevWire) root.remove(prevWire);
    bvhMeshesRef.current = [];

    const loader = new GLTFLoader();
    loader.load(
      meshUrl,
      (gltf) => {
        if (cancelled) return;
        const meshGroup = gltf.scene;
        meshGroup.name = 'CollisionMeshGroup';

        const wireGroup = new THREE.Group();
        wireGroup.name = 'XRayWireframeGroup';
        const collected: THREE.Mesh[] = [];

        meshGroup.traverse((obj) => {
          if (obj instanceof THREE.Mesh) {
            (obj.geometry as unknown as { computeBoundsTree: () => void }).computeBoundsTree();
            const hasVertexColor = Boolean(obj.geometry.attributes.color);
            obj.material = new THREE.MeshStandardMaterial({
              vertexColors: hasVertexColor,
              color: hasVertexColor ? '#ffffff' : '#cbd5e1',
              roughness: 0.82,
              metalness: 0.04,
              side: THREE.DoubleSide,
              clippingPlanes: [clipPlaneRef.current],
            });
            collected.push(obj);

            // Build crisp X-Ray wireframe twin
            const wireMat = new THREE.MeshBasicMaterial({
              color: '#38bdf8',
              wireframe: true,
              transparent: true,
              opacity: 0.45,
              clippingPlanes: [clipPlaneRef.current],
            });
            const wireMesh = new THREE.Mesh(obj.geometry, wireMat);
            wireMesh.position.copy(obj.position);
            wireMesh.rotation.copy(obj.rotation);
            wireMesh.scale.copy(obj.scale);
            wireGroup.add(wireMesh);
          }
        });

        bvhMeshesRef.current = collected;
        wireframeGroupRef.current = wireGroup;
        root.add(meshGroup);
        root.add(wireGroup);

        // Auto-frame camera cleanly around the loaded metric room bounds
        const box = new THREE.Box3().setFromObject(meshGroup);
        if (!box.isEmpty()) {
          const center = box.getCenter(new THREE.Vector3());
          const size = box.getSize(new THREE.Vector3());
          const radius = Math.max(size.length() * 0.65, 2.2);
          const cam = cameraRef.current;
          const ctrls = controlsRef.current;
          if (cam && ctrls && stateRef.current.viewMode === 'dollhouse') {
            cam.position.set(center.x + radius * 0.72, center.y + radius * 0.85, center.z + radius * 0.78);
            ctrls.target.set(center.x, Math.max(0.4, center.y * 0.55), center.z);
            ctrls.update();
          }
          callbacksRef.current.onSceneBounds?.({
            min: [box.min.x, box.min.y, box.min.z],
            max: [box.max.x, box.max.y, box.max.z],
          });
        }
        setLoadingState((s) => ({ ...s, mesh: false }));
      },
      undefined,
      () => {
        if (!cancelled) setLoadingState((s) => ({ ...s, mesh: false }));
      },
    );

    return () => {
      cancelled = true;
    };
  }, [meshUrl]);

  // Load `.spz` compressed Gaussian Splat cloud
  useEffect(() => {
    const root = sceneRootRef.current;
    if (!root || !splatUrl) return;

    let cancelled = false;
    setLoadingState((s) => ({ ...s, splat: true }));

    const prev = root.getObjectByName('GaussianSplatLayer');
    if (prev) root.remove(prev);
    splatObjRef.current = null;
    splatMatRef.current = null;

    loadSpzCloud(splatUrl)
      .then((cloud) => {
        if (cancelled) return;
        const { points, material } = createGaussianSplatObject(cloud, stateRef.current.clipY);
        splatObjRef.current = points;
        splatMatRef.current = material;
        root.add(points);
        setLoadingState((s) => ({ ...s, splat: false, splatCount: cloud.numPoints }));
      })
      .catch(() => {
        if (!cancelled) setLoadingState((s) => ({ ...s, splat: false }));
      });

    return () => {
      cancelled = true;
    };
  }, [splatUrl]);

  // Sync live scaleMultiplier, clipY, viewMode, and renderLayer
  useEffect(() => {
    if (sceneRootRef.current) {
      sceneRootRef.current.scale.setScalar(scaleMultiplier);
    }
    clipPlaneRef.current.constant = clipY;
    if (splatMatRef.current) {
      splatMatRef.current.uniforms.uClipY.value = clipY;
    }

    // Update render layer visibility while keeping BVH raycast meshes active
    for (const mesh of bvhMeshesRef.current) {
      const mat = mesh.material as THREE.MeshStandardMaterial;
      if (renderLayer === 'splat') {
        mat.colorWrite = false;
        mat.depthWrite = false;
        mat.transparent = true;
        mat.opacity = 0;
      } else if (renderLayer === 'xray') {
        mat.colorWrite = true;
        mat.depthWrite = true;
        mat.transparent = true;
        mat.opacity = 0.22;
      } else {
        mat.colorWrite = true;
        mat.depthWrite = true;
        mat.transparent = false;
        mat.opacity = 1.0;
      }
      mat.needsUpdate = true;
    }
    if (wireframeGroupRef.current) {
      wireframeGroupRef.current.visible = renderLayer === 'xray';
    }
    if (splatObjRef.current) {
      splatObjRef.current.visible = renderLayer !== 'xray';
    }
  }, [scaleMultiplier, clipY, renderLayer, loadingState.mesh, loadingState.splat]);

  // Position camera sensibly when switching Dollhouse <-> Walkthrough
  useEffect(() => {
    const cam = cameraRef.current;
    const ctrls = controlsRef.current;
    if (!cam || !ctrls) return;
    if (viewMode === 'walkthrough') {
      cam.position.set(0.0, 1.6 * scaleMultiplier, 1.35 * scaleMultiplier);
    } else {
      cam.position.set(4.3 * scaleMultiplier, 5.2 * scaleMultiplier, 4.6 * scaleMultiplier);
      ctrls.target.set(0, 0.55 * scaleMultiplier, 0);
      ctrls.update();
    }
  }, [viewMode, scaleMultiplier]);

  // Rebuild 3D measurement & draft geometry + projected label list
  const [renderedLabels, setRenderedLabels] = useState<ProjectedLabel[]>([]);

  useEffect(() => {
    const grp = overlayGroupRef.current;
    if (!grp) return;
    while (grp.children.length) grp.remove(grp.children[0]);

    const nextLabels: ProjectedLabel[] = [];
    const sphereGeo = new THREE.SphereGeometry(0.04, 14, 14);

    // Saved measurements
    for (const m of measurements) {
      const pts = m.points_3d.map(
        (p) => new THREE.Vector3(p[0] * scaleMultiplier, p[1] * scaleMultiplier, p[2] * scaleMultiplier),
      );
      if (!pts.length) continue;

      const color = m.type === 'area' ? '#10b981' : m.type === 'laser' ? '#f59e0b' : '#38bdf8';
      const dotMat = new THREE.MeshBasicMaterial({ color, depthTest: false });
      pts.forEach((pt) => {
        const dot = new THREE.Mesh(sphereGeo, dotMat);
        dot.position.copy(pt);
        dot.renderOrder = 990;
        grp.add(dot);
      });

      if (m.type === 'area' && pts.length >= 3) {
        const loopPts = [...pts, pts[0]];
        const line = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(loopPts),
          new THREE.LineBasicMaterial({ color, depthTest: false }),
        );
        line.renderOrder = 985;
        grp.add(line);

        const shape = new THREE.Shape(pts.map((p) => new THREE.Vector2(p.x, -p.z)));
        const polyGeo = new THREE.ShapeGeometry(shape);
        polyGeo.rotateX(-Math.PI / 2);
        const poly = new THREE.Mesh(
          polyGeo,
          new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.22, side: THREE.DoubleSide }),
        );
        poly.position.y = 0.025;
        grp.add(poly);

        const centroid = pts.reduce((acc, p) => acc.add(p), new THREE.Vector3()).divideScalar(pts.length);
        const scaledArea = m.value_metric * scaleMultiplier * scaleMultiplier;
        nextLabels.push({
          id: m.id,
          text: formatArea(scaledArea, unitSystem),
          subtext: m.label,
          color,
          worldPos: centroid,
        });
      } else if (pts.length >= 2) {
        const line = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({ color, depthTest: false }),
        );
        line.renderOrder = 985;
        grp.add(line);

        const mid = pts[0].clone().add(pts[1]).multiplyScalar(0.5);
        const scaledDist = m.value_metric * scaleMultiplier;
        const dx = Math.abs(pts[1].x - pts[0].x);
        const dy = Math.abs(pts[1].y - pts[0].y);
        const dz = Math.abs(pts[1].z - pts[0].z);
        nextLabels.push({
          id: m.id,
          text: formatLength(scaledDist, unitSystem),
          subtext: `${m.label} · Δ(${dx.toFixed(2)}, ${dy.toFixed(2)}, ${dz.toFixed(2)})`,
          color,
          worldPos: mid,
        });
      }
    }

    // Active draft points
    if (draftPoints.length > 0) {
      const draftMat = new THREE.MeshBasicMaterial({ color: '#f43f5e', depthTest: false });
      draftPoints.forEach((pt) => {
        const dot = new THREE.Mesh(sphereGeo, draftMat);
        dot.position.copy(pt);
        dot.renderOrder = 995;
        grp.add(dot);
      });
      if (draftPoints.length >= 2) {
        const line = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(draftPoints),
          new THREE.LineBasicMaterial({ color: '#f43f5e', depthTest: false }),
        );
        line.renderOrder = 994;
        grp.add(line);
      }
    }

    labelsRef.current = nextLabels;
    setRenderedLabels(nextLabels);
  }, [measurements, draftPoints, scaleMultiplier, unitSystem]);

  const finishAreaDraft = () => {
    if (draftPoints.length < 3) return;
    const basePts = draftPoints.map((p) => p.clone().divideScalar(scaleMultiplier));
    const area = polygonAreaXZ(basePts);
    const count = measurements.filter((m) => m.type === 'area').length + 1;
    onCreateMeasurement({
      type: 'area',
      label: `Floor Area #${count}`,
      points_3d: basePts.map((p) => [p.x, 0.02, p.z]),
      value_metric: Number(area.toFixed(4)),
    });
    setDraftPoints([]);
  };

  return (
    <div className="viewport-wrapper">
      <div ref={containerRef} className="viewport-canvas" />

      {/* 3D-projected floating measurement callouts */}
      <div ref={labelLayerRef} className="label-layer" aria-hidden="true">
        {renderedLabels.map((lbl) => (
          <div key={lbl.id} className="measure-pill" style={{ borderColor: lbl.color }}>
            <span className="measure-pill-val" style={{ color: lbl.color }}>
              {lbl.text}
            </span>
            {lbl.subtext && <span className="measure-pill-sub">{lbl.subtext}</span>}
          </div>
        ))}
      </div>

      {/* Active tool instruction banner */}
      {statusHint && (
        <div className="tool-banner">
          <span>{statusHint}</span>
          {toolMode === 'area' && draftPoints.length >= 3 && (
            <button className="btn btn-primary btn-xs" onClick={finishAreaDraft}>
              Finish Area ({draftPoints.length} pts)
            </button>
          )}
          {draftPoints.length > 0 && (
            <button className="btn btn-ghost btn-xs" onClick={() => setDraftPoints([])}>
              Cancel
            </button>
          )}
        </div>
      )}

      {/* Walkthrough helper tip */}
      {viewMode === 'walkthrough' && (
        <div className="walkthrough-badge">
          WASD / Arrows to walk (eye height 1.60m · BVH wall collision) · Drag to look
        </div>
      )}

      {/* Asset telemetry badge */}
      <div className="viewport-stats">
        {loadingState.mesh || loadingState.splat ? (
          <span>Loading hybrid .spz + .glb…</span>
        ) : (
          <span>
            SPZ Splats: <strong>{loadingState.splatCount.toLocaleString()}</strong> · BVH Raycaster Active
          </span>
        )}
      </div>
    </div>
  );
};
