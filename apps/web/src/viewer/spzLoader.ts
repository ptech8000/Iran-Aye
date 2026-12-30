import * as THREE from 'three';

export interface ParsedSpzCloud {
  numPoints: number;
  positions: Float32Array;
  colors: Float32Array;
  alphas: Float32Array;
  sizes: Float32Array;
}

/**
 * Decode a Niantic `.spz` v2 compressed Gaussian Splat file using native browser gzip decompression.
 */
export async function loadSpzCloud(url: string): Promise<ParsedSpzCloud> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch SPZ splat (${resp.status}): ${url}`);
  }

  let rawBuffer: ArrayBuffer;
  const compressed = await resp.arrayBuffer();

  // Gzip header check (0x1f 0x8b)
  const magicBytes = new Uint8Array(compressed, 0, 2);
  if (magicBytes[0] === 0x1f && magicBytes[1] === 0x8b && typeof DecompressionStream !== 'undefined') {
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([compressed]).stream().pipeThrough(ds);
    rawBuffer = await new Response(stream).arrayBuffer();
  } else {
    rawBuffer = compressed;
  }

  const view = new DataView(rawBuffer);
  const magic = view.getUint32(0, true);
  if (magic !== 0x5053474e) {
    throw new Error(`Invalid SPZ header magic: 0x${magic.toString(16)}`);
  }

  const numPoints = view.getUint32(8, true);
  const fractionalBits = view.getUint8(13);
  const scaleInv = 1.0 / (1 << fractionalBits);

  const bytes = new Uint8Array(rawBuffer);
  let offset = 16;

  // 1. Fixed-point 24-bit signed XYZ positions (9 bytes per splat)
  const positions = new Float32Array(numPoints * 3);
  for (let i = 0; i < numPoints; i++) {
    for (let axis = 0; axis < 3; axis++) {
      const b0 = bytes[offset++];
      const b1 = bytes[offset++];
      const b2 = bytes[offset++];
      let v = b0 | (b1 << 8) | (b2 << 16);
      if (v & 0x800000) v |= ~0xffffff; // sign-extend 24-bit
      positions[i * 3 + axis] = v * scaleInv;
    }
  }

  // 2. Alpha (1 byte per splat)
  const alphas = new Float32Array(numPoints);
  for (let i = 0; i < numPoints; i++) {
    alphas[i] = bytes[offset++] / 255.0;
  }

  // 3. RGB Color (3 bytes per splat)
  const colors = new Float32Array(numPoints * 3);
  for (let i = 0; i < numPoints * 3; i++) {
    colors[i] = bytes[offset++] / 255.0;
  }

  // 4. Quantized log-scales (3 bytes per splat -> isotropic screen size radius)
  const sizes = new Float32Array(numPoints);
  for (let i = 0; i < numPoints; i++) {
    const sx = Math.exp(bytes[offset++] / 16.0 - 10.0);
    const sy = Math.exp(bytes[offset++] / 16.0 - 10.0);
    const sz = Math.exp(bytes[offset++] / 16.0 - 10.0);
    sizes[i] = Math.max(0.015, Math.min(0.12, (sx + sy + sz) / 3.0));
  }

  return { numPoints, positions, colors, alphas, sizes };
}

/**
 * Create a WebGL2 Gaussian Splat Points object with soft radial Gaussian falloff
 * and a synchronized Y-axis ceiling clipping uniform (`uClipY`).
 */
export function createGaussianSplatObject(cloud: ParsedSpzCloud, initialClipY: number): {
  points: THREE.Points;
  material: THREE.ShaderMaterial;
} {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(cloud.positions, 3));
  geometry.setAttribute('aColor', new THREE.BufferAttribute(cloud.colors, 3));
  geometry.setAttribute('aAlpha', new THREE.BufferAttribute(cloud.alphas, 1));
  geometry.setAttribute('aSize', new THREE.BufferAttribute(cloud.sizes, 1));

  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: true,
    uniforms: {
      uClipY: { value: initialClipY },
      uOpacityBoost: { value: 0.92 },
      uPointScale: { value: 520.0 },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aColor;
      attribute float aAlpha;
      attribute float aSize;
      uniform float uClipY;
      uniform float uPointScale;
      varying vec3 vColor;
      varying float vAlpha;
      varying float vClipped;

      void main() {
        vec4 worldPos = modelMatrix * vec4(position, 1.0);
        vClipped = worldPos.y > uClipY ? 1.0 : 0.0;
        vec4 mvPosition = viewMatrix * worldPos;
        gl_Position = projectionMatrix * mvPosition;
        float dist = max(0.35, -mvPosition.z);
        gl_PointSize = clamp((aSize * uPointScale) / dist, 2.0, 26.0);
        vColor = aColor;
        vAlpha = aAlpha;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uOpacityBoost;
      varying vec3 vColor;
      varying float vAlpha;
      varying float vClipped;

      void main() {
        if (vClipped > 0.5) discard;
        vec2 c = gl_PointCoord * 2.0 - 1.0;
        float r2 = dot(c, c);
        if (r2 > 1.0) discard;
        // 2D Gaussian radial kernel exp(-2.8 * r^2)
        float gauss = exp(-2.8 * r2);
        float alpha = clamp(gauss * vAlpha * uOpacityBoost, 0.0, 1.0);
        if (alpha < 0.03) discard;
        gl_FragColor = vec4(vColor, alpha);
      }
    `,
  });

  const points = new THREE.Points(geometry, material);
  points.name = 'GaussianSplatLayer';
  points.frustumCulled = false;
  return { points, material };
}
