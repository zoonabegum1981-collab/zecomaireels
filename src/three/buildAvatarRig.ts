import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import {
  createFabricWeaveTextures,
  createHairStrandTextures,
  createLipTextures,
  createRealisticEyeTexture,
  createRealisticSkinTextures,
} from './realisticTextures';
import type { AvatarConfig, BrandConfig } from '../types/studio';

export interface AvatarRig {
  root: THREE.Group;
  bodyPivot: THREE.Group;
  headPivot: THREE.Group;
  leftArmPivot: THREE.Group;
  rightArmPivot: THREE.Group;
  leftForearmPivot: THREE.Group;
  rightForearmPivot: THREE.Group;
  leftLegPivot?: THREE.Group;
  rightLegPivot?: THREE.Group;
  eyePivots: THREE.Group[];
  mouthUpper: THREE.Mesh;
  mouthLower: THREE.Mesh;
  mouthCavity: THREE.Mesh;
  teethArc: THREE.Mesh;
  eyelids: THREE.Group[];
  eyebrows: THREE.Object3D[];
  accentMeshes: THREE.Mesh[];
  deskEqBars: THREE.Mesh[];
  floatingProp?: THREE.Group;
  applyRealismParams?: (cfg: AvatarConfig) => void;
  dispose: () => void;
}

function gauss(d: number, sigma: number): number {
  return Math.exp(-(d * d) / (2 * sigma * sigma));
}

function gauss2(dx: number, dy: number, sx: number, sy: number): number {
  return Math.exp(-(dx * dx) / (2 * sx * sx) - (dy * dy) / (2 * sy * sy));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Extends a MeshPhysicalMaterial with dual-lobe warm subsurface scattering (SSS)
 * wrap-lighting, backlit Fresnel peach ear/nose glow, and subtle micro-oil grazing
 * specular so human skin reads alive and photographic in close-up 4K renders.
 */
function applySkinSubsurfaceShader(
  mat: THREE.MeshPhysicalMaterial,
  sssHex = '#FF7B57',
  strength = 0.24
): { uSssStrength: { value: number }; uSssColor: { value: THREE.Color } } {
  const sssColor = new THREE.Color(sssHex);
  const uniforms = {
    uSssColor: { value: sssColor },
    uSssStrength: { value: strength },
  };
  mat.customProgramCacheKey = () => `zedcom-sss-skin-v2-${sssColor.getHexString()}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSssColor = uniforms.uSssColor;
    shader.uniforms.uSssStrength = uniforms.uSssStrength;
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uSssColor;
        uniform float uSssStrength;`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        {
          vec3 sssN = normalize(normal);
          vec3 sssV = normalize(vViewPosition);
          float ndv = max(dot(sssN, sssV), 0.0);
          float sssRim = pow(1.0 - ndv, 2.8);
          vec3 keyDir = normalize(vec3(0.45, 0.65, 0.6));
          float ndl = dot(sssN, keyDir);
          float sssWrap = smoothstep(-0.42, 0.52, ndl);
          // Warm dermal scatter along shadow terminator & backlit silhouette
          float terminator = exp(-pow(ndl - 0.06, 2.0) * 14.0);
          reflectedLight.directDiffuse += uSssColor * diffuseColor.rgb * (sssRim * 0.56 + terminator * 0.36 + (1.0 - sssWrap) * 0.2) * uSssStrength;
          // Subtle biological sebum Fresnel sheen at grazing angles
          float skinOil = pow(1.0 - ndv, 4.2) * smoothstep(-0.15, 0.75, sssN.y) * 0.14;
          reflectedLight.directSpecular += vec3(1.0, 0.96, 0.92) * skinOil * (0.45 + uSssStrength * 0.9);
        }`
      );
  };
  return uniforms;
}

/**
 * Extends hair MeshPhysicalMaterial with NaN-safe Kajiya-Kay-inspired dual-lobe
 * anisotropic specular (crisp primary strand highlight + shifted warm secondary lobe).
 */
function applyHairSheenShader(
  mat: THREE.MeshPhysicalMaterial,
  tintHex = '#FFD89C'
): { uHairSheenColor: { value: THREE.Color }; uHairSheenStrength: { value: number } } {
  const sheenTint = new THREE.Color(tintHex);
  const uniforms = {
    uHairSheenColor: { value: sheenTint },
    uHairSheenStrength: { value: 0.38 },
  };
  mat.customProgramCacheKey = () => `zedcom-hair-sheen-v2-${sheenTint.getHexString()}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uHairSheenColor = uniforms.uHairSheenColor;
    shader.uniforms.uHairSheenStrength = uniforms.uHairSheenStrength;
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec3 uHairSheenColor;
        uniform float uHairSheenStrength;`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        {
          vec3 hN = normalize(normal);
          vec3 hV = normalize(vViewPosition);
          vec3 hL = normalize(vec3(0.45, 0.85, 0.52));
          vec3 hH = normalize(hL + hV);
          // Project vertical strand flow onto tangent plane (NaN-safe on tube tips)
          vec3 tProj = vec3(0.0, 1.0, 0.0) - hN * hN.y;
          float tLen = length(tProj);
          vec3 hT = tLen > 0.001 ? tProj / tLen : vec3(1.0, 0.0, 0.0);
          // Dual-lobe shifted Kajiya-Kay strand specular
          vec3 hT1 = normalize(hT + hN * 0.08);
          vec3 hT2 = normalize(hT - hN * 0.16);
          float dotTH1 = dot(hT1, hH);
          float dotTH2 = dot(hT2, hH);
          float sinTH1 = sqrt(max(0.0, 1.0 - dotTH1 * dotTH1));
          float sinTH2 = sqrt(max(0.0, 1.0 - dotTH2 * dotTH2));
          float specPrimary = pow(sinTH1, 56.0) * 0.55;
          float specSecondary = pow(sinTH2, 18.0) * 0.36;
          float rimBand = pow(1.0 - max(dot(hN, hV), 0.0), 2.4);
          float topGlow = smoothstep(-0.25, 0.9, hN.y) * 0.65 + 0.35;
          reflectedLight.directSpecular += (vec3(1.0, 0.97, 0.93) * specPrimary + uHairSheenColor * (specSecondary + rimBand * topGlow * 0.8)) * uHairSheenStrength;
          reflectedLight.indirectDiffuse += uHairSheenColor * rimBand * (uHairSheenStrength * 0.22);
        }`
      );
  };
  return uniforms;
}

/**
 * Generates a high-resolution sculpted head mesh blending smoothly from Stylized Pixar
 * (humanAmt = 0) through Balanced 3D (0.5) to true Anatomical Human (1.0):
 * oval cranium, temple planes, zygomatic cheekbones, buccal contour, defined mandible
 * jawline & chin, brow ridge/glabella, almond orbital recesses, sculpted nose bridge,
 * philtrum groove, and labiomental crease.
 */
function createCartoonHeadGeometry(
  personaId: AvatarConfig['id'],
  realismMode: AvatarConfig['realismMode'] = 'human'
): THREE.BufferGeometry {
  const humanAmt = realismMode === 'human' ? 1.0 : realismMode === 'balanced' ? 0.5 : 0.0;
  const isGirl = personaId === 'mina';
  const geo = new THREE.SphereGeometry(1, 128, 96);
  // Align UV u=0.5 forward along +Z so blush/freckles/pores/hairline line up cleanly
  geo.rotateY(-Math.PI / 2);

  const pos = geo.attributes.position as THREE.BufferAttribute;
  const v = new THREE.Vector3();

  const wScale = (isGirl ? 0.214 : personaId === 'rex' ? 0.222 : 0.22) * (1 - humanAmt * 0.14);
  const hScale = (isGirl ? 0.206 : 0.21) * (1 + humanAmt * 0.08);
  const dScale = 0.202 * (1 + humanAmt * 0.02);

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const nx = v.x;
    const ny = v.y;
    const nz = v.z;
    const ax = Math.abs(nx);

    let x = nx * wScale;
    let y = ny * hScale;
    let z = nz * dScale;

    // Rounded occipital back cranium
    if (nz < 0) {
      z -= Math.pow(-nz, 1.3) * (0.018 + humanAmt * 0.01) * gauss(ny - 0.14, 0.55);
    }

    // Subtle temporal flattening on human skull sides (removes balloon silhouette)
    if (humanAmt > 0 && ny > 0.12 && ny < 0.72) {
      const temple = gauss2(ax - 0.78, ny - 0.36, 0.22, 0.24) * smoothstep(-0.15, 0.55, nz);
      x -= Math.sign(nx) * temple * 0.011 * humanAmt;
    }

    // Blend from plump Pixar apple cheeks (humanAmt=0) to sculpted zygomatic arches + buccal hollow (humanAmt=1)
    if (ny < 0.12 && ny > -0.62) {
      const pixarCheek = gauss2(ax - 0.56, ny + 0.22, 0.34, 0.24);
      x += Math.sign(nx) * pixarCheek * (isGirl ? 0.019 : 0.017) * (1 - humanAmt * 0.85);
      z += pixarCheek * Math.max(0, nz + 0.2) * 0.022 * (1 - humanAmt * 0.85);

      if (humanAmt > 0) {
        // High sculpted cheekbone arch
        const zygo = gauss2(ax - 0.54, ny + 0.08, 0.24, 0.14) * smoothstep(-0.1, 0.55, nz);
        x += Math.sign(nx) * zygo * (isGirl ? 0.0085 : 0.0075) * humanAmt;
        z += zygo * 0.009 * humanAmt;
        // Soft buccal hollow beneath cheekbones for mature sculpted structure
        const buccal = gauss2(ax - 0.56, ny + 0.34, 0.2, 0.16) * smoothstep(-0.1, 0.5, nz);
        x -= Math.sign(nx) * buccal * (isGirl ? 0.007 : 0.0085) * humanAmt;
        z -= buccal * 0.005 * humanAmt;
      }
    }

    // Defined human mandible jawline & chin taper vs soft rounded cartoon oval
    if (ny < -0.3) {
      const chinT = Math.min(1, (-0.3 - ny) / 0.7);
      const jawTaper = (isGirl ? 0.44 : 0.37) * humanAmt + 0.38 * (1 - humanAmt);
      x *= 1 - Math.pow(chinT, 1.3 + humanAmt * 0.2) * jawTaper;
      // Gently fuller jaw corners (gonion) on male human faces
      if (humanAmt > 0 && !isGirl) {
        const gonion = gauss2(ax - 0.62, ny + 0.44, 0.16, 0.12) * smoothstep(-0.4, 0.1, nz);
        x += Math.sign(nx) * gonion * 0.008 * humanAmt;
      }
      y += Math.pow(chinT, 1.6) * (0.028 * (1 - humanAmt * 0.58));
    }

    // Slightly flatter natural front face plane
    if (nz > 0.3) {
      z -= (nz - 0.3) * (0.018 + humanAmt * 0.008) * gauss(ny, 0.58) * gauss(nx, 0.62);
    }

    if (nz > 0.08) {
      const front = Math.min(1, (nz - 0.08) / 0.42);

      // Brow ridge & glabella contour framing orbital sockets
      const brow = gauss2(ax - 0.28, ny - 0.25, 0.26, 0.075) * front;
      z += brow * (0.008 + humanAmt * (isGirl ? 0.007 : 0.012));
      if (humanAmt > 0) {
        const glabella = gauss2(nx, ny - 0.21, 0.09, 0.055) * front;
        z += glabella * (isGirl ? 0.003 : 0.006) * humanAmt;
      }

      // Deeper almond orbital recesses to cradle realistic eyes cleanly inside skull
      const orbit = gauss2(ax - 0.34, ny - 0.02, 0.21 - humanAmt * 0.03, 0.15 - humanAmt * 0.035) * front;
      z -= orbit * (0.022 + humanAmt * 0.012);

      // Sculpted human nose (slender bridge + refined tip + alar flare) vs cartoon button nose
      const noseBtn = gauss2(nx, ny + 0.16, 0.098 - humanAmt * 0.032, 0.072 - humanAmt * 0.02) * front;
      z += noseBtn * (0.046 - humanAmt * 0.008);
      y -= noseBtn * (0.004 + humanAmt * 0.006);

      const noseBridge = gauss2(nx, ny + 0.02, 0.068 - humanAmt * 0.026, 0.1 + humanAmt * 0.04) * front;
      z += noseBridge * (0.014 + humanAmt * 0.018);

      if (humanAmt > 0) {
        // Subtle flared nostril wings (alae)
        const alae = gauss2(ax - 0.1, ny + 0.19, 0.052, 0.042) * front;
        z += alae * 0.013 * humanAmt;
        x += Math.sign(nx) * alae * 0.006 * humanAmt;
        // Soft philtrum dip below nose septum
        const philtrum = gauss2(nx, ny + 0.29, 0.036, 0.055) * front;
        z -= philtrum * 0.0045 * humanAmt;
        // Labiomental groove between lower lip & chin
        const labio = gauss2(nx, ny + 0.53, 0.13, 0.048) * front;
        z -= labio * 0.007 * humanAmt;
      }

      // Apple cheeks scaled back smoothly in human mode
      const appleCheek = gauss2(ax - 0.48, ny + 0.24, 0.22, 0.13) * front;
      z += appleCheek * 0.018 * (1 - humanAmt * 0.65);

      // Soft mouth muzzle mound supporting lips & smile
      const muzzle = gauss2(nx, ny + 0.38, 0.29 - humanAmt * 0.04, 0.11) * front;
      z += muzzle * (0.01 + humanAmt * 0.003);

      // Balanced rounded human chin projection
      const chin = gauss2(nx, ny + 0.65, 0.18 - humanAmt * 0.03, 0.12) * front;
      z += chin * (0.014 + humanAmt * 0.011);
    }

    pos.setXYZ(i, x, y, z);
  }

  geo.computeVertexNormals();
  // Assign uv1 for Three.js r151+ aoMap support
  if (geo.attributes.uv) {
    geo.setAttribute('uv1', geo.attributes.uv.clone());
  }
  return geo;
}

/**
 * Generates a snug contoured hair volume shell derived directly from the cartoon head mesh.
 */
function createCartoonHairShell(
  headGeo: THREE.BufferGeometry,
  personaId: AvatarConfig['id']
): THREE.BufferGeometry {
  const geo = headGeo.clone();
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const norm = geo.attributes.normal as THREE.BufferAttribute;
  const v = new THREE.Vector3();
  const n = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    n.fromBufferAttribute(norm, i);
    const { x, y, z } = v;
    const ax = Math.abs(x);

    // Swept playful forehead hairline curve
    let frontLineY = 0.078 - Math.pow(ax / 0.18, 2.0) * 0.056;
    if (personaId === 'nova') {
      frontLineY = 0.082 + Math.exp(-Math.pow((x - 0.03) / 0.07, 2)) * 0.02 - Math.pow(ax / 0.185, 2) * 0.068;
    } else if (personaId === 'mina') {
      frontLineY = 0.074 - Math.pow(ax / 0.18, 2.2) * 0.072;
    } else if (personaId === 'rex') {
      frontLineY = 0.088 - Math.pow(ax / 0.18, 1.9) * 0.062;
    }

    const backCutY = personaId === 'mina' ? -0.105 : -0.078;
    const frontFactor = smoothstep(-0.04, 0.04, z);
    const sideBurn = smoothstep(0.145, 0.185, ax) * smoothstep(-0.035, 0.02, y) * (1 - smoothstep(0.06, 0.1, z));
    const frontCov = Math.max(smoothstep(frontLineY - 0.015, frontLineY + 0.02, y), sideBurn);
    const backCov = smoothstep(backCutY - 0.018, backCutY + 0.032, y);
    const cov = frontFactor * frontCov + (1 - frontFactor) * backCov;

    const crownVolume = smoothstep(0.04, 0.2, y) * (personaId === 'rex' ? 0.026 : 0.02);
    const sideVolume = smoothstep(0.12, 0.21, ax) * 0.012;
    const offset = cov > 0.02 ? -0.004 + cov * (0.018 + crownVolume + sideVolume) : -0.028;

    v.addScaledVector(n, offset);
    pos.setXYZ(i, v.x, v.y, v.z);
  }

  geo.computeVertexNormals();
  return geo;
}

/**
 * Queries deformed head BufferGeometry for frontmost Z near (x, y).
 */
function sampleHeadSurfaceZ(geo: THREE.BufferGeometry, x: number, y: number, radius = 0.025): number {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const r2 = radius * radius;
  let maxZ = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const vz = pos.getZ(i);
    if (vz < 0.04) continue;
    const dx = pos.getX(i) - x;
    const dy = pos.getY(i) - y;
    if (dx * dx + dy * dy <= r2 && vz > maxZ) {
      maxZ = vz;
    }
  }
  return Number.isFinite(maxZ) ? maxZ : 0.19;
}

/**
 * Sculpts a smooth tapered curved cartoon hair spike / wave tuft along a 3D Catmull-Rom curve.
 * Uses a plump root tapering to a crisp animated-film tip!
 */
function buildSculptedTuft(
  points: THREE.Vector3[],
  baseRadius: number,
  tipTaper = 0.08,
  flattenY = 0.72,
  radialSegments = 12,
  tubularSegments = 24
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points);
  const geo = new THREE.TubeGeometry(curve, tubularSegments, baseRadius, radialSegments, false);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const center = new THREE.Vector3();
  const offset = new THREE.Vector3();

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    curve.getPointAt(t, center);
    // Swells softly near root then tapers gracefully to a crisp spiky Pixar tip!
    const profile = Math.sin(Math.min(1, t * 1.15) * Math.PI * 0.48 + 0.18) * (1 - Math.pow(t, 1.45) * (1 - tipTaper));
    for (let j = 0; j <= radialSegments; j++) {
      const idx = i * (radialSegments + 1) + j;
      offset.fromBufferAttribute(pos, idx).sub(center);
      offset.x *= profile;
      offset.y *= profile * flattenY;
      offset.z *= profile;
      pos.setXYZ(idx, center.x + offset.x, center.y + offset.y, center.z + offset.z);
    }
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Helper to sculpt a plump rounded tube (eyebrows, lashes, lips, jacket trim, hood collar, straps).
 */
function buildHairLock(
  points: THREE.Vector3[],
  radius: number,
  flattenX = 1.0,
  flattenY = 0.65,
  radialSegments = 12,
  tubularSegments = 24
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points);
  const geo = new THREE.TubeGeometry(curve, tubularSegments, radius, radialSegments, false);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const center = new THREE.Vector3();
  const offset = new THREE.Vector3();

  for (let i = 0; i <= tubularSegments; i++) {
    const t = i / tubularSegments;
    curve.getPointAt(t, center);
    const taper = Math.sin(Math.pow(t, 0.72) * Math.PI) * 0.62 + 0.38;
    for (let j = 0; j <= radialSegments; j++) {
      const idx = i * (radialSegments + 1) + j;
      offset.fromBufferAttribute(pos, idx).sub(center);
      offset.x *= taper * flattenX;
      offset.y *= taper * flattenY;
      offset.z *= taper;
      pos.setXYZ(idx, center.x + offset.x, center.y + offset.y, center.z + offset.z);
    }
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Smooth bright sky-blue / silver studio cyclorama backdrop matching the reference image.
 */
export function createBrightCycloramaTexture(
  topHex = '#B9CADE',
  centerHex = '#DFE8F2',
  maxAnisotropy = 8
): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  const midHex = `#${new THREE.Color(topHex).lerp(new THREE.Color(centerHex), 0.48).getHexString()}`;
  const grad = ctx.createRadialGradient(size * 0.5, size * 0.44, size * 0.06, size * 0.5, size * 0.46, size * 0.68);
  grad.addColorStop(0, centerHex);
  grad.addColorStop(0.55, midHex);
  grad.addColorStop(1, topHex);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

/**
 * Dreamy golden-hour sunlit room backdrop with soft out-of-focus sage & golden
 * botanical bokeh foliage along the left edge (inspired by the uploaded portrait!).
 */
export function createGoldenBokehBackdropTexture(maxAnisotropy = 8): THREE.CanvasTexture {
  const w = 1280;
  const h = 720;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  // Warm creamy window-lit interior wall gradient
  const baseGrad = ctx.createLinearGradient(0, 0, w, h * 0.95);
  baseGrad.addColorStop(0, '#DFD2BC');
  baseGrad.addColorStop(0.42, '#EFE8DA');
  baseGrad.addColorStop(0.75, '#CBBAA2');
  baseGrad.addColorStop(1, '#A69076');
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, w, h);

  // Soft sunlit window bloom coming from top-left
  const sunGlow = ctx.createRadialGradient(w * 0.28, h * 0.14, 18, w * 0.32, h * 0.22, w * 0.56);
  sunGlow.addColorStop(0, 'rgba(255,248,228,0.88)');
  sunGlow.addColorStop(0.45, 'rgba(255,232,190,0.34)');
  sunGlow.addColorStop(1, 'rgba(255,220,170,0)');
  ctx.fillStyle = sunGlow;
  ctx.fillRect(0, 0, w, h);

  // Subtle soft right-side interior depth shadow
  const rightShade = ctx.createRadialGradient(w * 0.92, h * 0.65, 30, w * 0.88, h * 0.62, w * 0.45);
  rightShade.addColorStop(0, 'rgba(92,74,56,0.28)');
  rightShade.addColorStop(1, 'rgba(92,74,56,0)');
  ctx.fillStyle = rightShade;
  ctx.fillRect(0, 0, w, h);

  // Out-of-focus sage green & warm yellow-gold botanical bokeh foliage on the left frame
  const drawBokehBlob = (cx: number, cy: number, r: number, color: string, alpha: number) => {
    ctx.save();
    const g = ctx.createRadialGradient(cx, cy, r * 0.12, cx, cy, r);
    g.addColorStop(0, color);
    g.addColorStop(0.68, color);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.globalAlpha = alpha;
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  const leaves: Array<[number, number, number, string, number]> = [
    [-20, 120, 145, '#5E7238', 0.48],
    [70, 210, 125, '#6C7D3E', 0.42],
    [-10, 320, 155, '#4F632E', 0.5],
    [105, 390, 115, '#7A8644', 0.36],
    [35, 500, 140, '#4E602D', 0.48],
    [125, 610, 130, '#69783B', 0.34],
    [18, 650, 115, '#465627', 0.44],
    [165, 290, 95, '#8A9652', 0.22],
    [180, 480, 100, '#85904F', 0.2],
  ];
  for (const [bx, by, br, bc, ba] of leaves) {
    drawBokehBlob(bx, by, br, bc, ba);
  }

  // Luminous golden-yellow sunlit blossom bokeh circles sparkling in the blurred plant
  const blooms: Array<[number, number, number, string, number]> = [
    [62, 185, 42, '#F7D864', 0.52],
    [122, 245, 36, '#FCE68A', 0.46],
    [28, 285, 48, '#F2C94C', 0.48],
    [95, 355, 38, '#FDE68A', 0.42],
    [52, 435, 44, '#F5CF5A', 0.5],
    [118, 495, 34, '#FFEAA0', 0.44],
    [152, 395, 28, '#FFF0B8', 0.36],
    [74, 575, 40, '#EBC448', 0.42],
    [138, 135, 32, '#FFF3CC', 0.34],
    [260, 120, 62, '#FFF7DF', 0.24],
    [1040, 220, 88, '#FFF6E0', 0.16],
  ];
  for (const [bx, by, br, bc, ba] of blooms) {
    drawBokehBlob(bx, by, br, bc, ba);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

/**
 * Subtle brushed studio floor CanvasTexture (seamlessly blends into both bright & dark cycloramas).
 */
export function createStudioFloorTexture(baseHex: string, maxAnisotropy: number): THREE.CanvasTexture {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);

  const c = new THREE.Color(baseHex);
  const isLight = c.r * 0.299 + c.g * 0.587 + c.b * 0.114 > 0.45;
  ctx.strokeStyle = isLight ? 'rgba(255,255,255,0.08)' : 'rgba(255,255,255,0.038)';
  ctx.lineWidth = 2;
  ctx.strokeRect(2, 2, size - 4, size - 4);

  for (let i = 0; i < 8000; i++) {
    const x = Math.random() * size;
    const y = Math.random() * size;
    const a = isLight ? Math.random() * 0.015 : Math.random() * 0.028;
    ctx.fillStyle = i % 2 === 0 ? `rgba(255,255,255,${a})` : `rgba(0,0,0,${a * 1.2})`;
    ctx.fillRect(x, y, 3, 1);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.anisotropy = maxAnisotropy;
  return tex;
}

export function createContactShadowTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(size / 2, size / 2, 18, size / 2, size / 2, size / 2);
  grad.addColorStop(0, 'rgba(32,42,58,0.52)');
  grad.addColorStop(0.45, 'rgba(32,42,58,0.2)');
  grad.addColorStop(1, 'rgba(32,42,58,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(canvas);
}

/**
 * Generates crisp procedural CanvasTexture for the studio backdrop acoustic panel (used on dark stages).
 */
export function createBackdropPanelTexture(
  brand: BrandConfig,
  maxAnisotropy: number
): THREE.CanvasTexture {
  const w = 1024;
  const h = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  const bgGrad = ctx.createRadialGradient(w * 0.5, h * 0.42, 80, w * 0.5, h * 0.5, w * 0.72);
  bgGrad.addColorStop(0, '#202A3C');
  bgGrad.addColorStop(0.58, '#131A26');
  bgGrad.addColorStop(1, '#0B0F16');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, w, h);

  for (let x = 24; x < w; x += 32) {
    ctx.fillStyle = 'rgba(255,255,255,0.025)';
    ctx.fillRect(x, 0, 6, h);
    ctx.fillStyle = 'rgba(0,0,0,0.22)';
    ctx.fillRect(x + 6, 0, 3, h);
  }

  ctx.strokeStyle = brand.accentColor;
  ctx.globalAlpha = 0.28;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(w / 2, h / 2 - 44, 304, 0, Math.PI * 2);
  ctx.stroke();

  ctx.globalAlpha = 0.12;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(w / 2, h / 2 - 44, 384, 0, Math.PI * 2);
  ctx.stroke();
  ctx.globalAlpha = 1;

  const initials = (brand.channelName || 'ZC')
    .split(/\s+/)
    .slice(0, 2)
    .map((p) => p[0] || '')
    .join('')
    .toUpperCase();
  ctx.fillStyle = 'rgba(255,255,255,0.08)';
  ctx.font = '700 168px Outfit, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(initials, w / 2, h / 2 - 40);

  ctx.fillStyle = 'rgba(255,255,255,0.46)';
  ctx.font = '500 34px JetBrains Mono, monospace';
  ctx.fillText(brand.handle || '@zedcomai', w / 2, h - 108);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

/**
 * Builds a lovable, feature-film Pixar-style full-body 3D cartoon character standing
 * firmly grounded at y = 0.0 (~1.52m tall), inspired by the uploaded reference image:
 * - nova (Aarav): Cream open zip hoodie, blue inner tee, cargo shorts w/ striped cuffs, red sneakers, spiky brown hair
 * - kai  (Rohan): Amber varsity hoodie, studio neck headphones, teal shorts, blue sneakers, wavy skater hair
 * - mina (Ananya): Coral cropped hoodie, denim pleated skirt, mint sneakers, high bouncing ponytail & star clip
 * - rex  (Kabir): Mint explorer jacket, crossbody strap, charcoal shorts, round glasses, tousled curly hair
 */
export function buildAvatarRig(config: AvatarConfig, maxAnisotropy = 8): AvatarRig {
  const root = new THREE.Group();
  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];
  const disposables: Array<{ dispose: () => void }> = [];

  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    geometries.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    materials.push(m);
    return m;
  };

  const persona = config.id;
  const isGirl = persona === 'mina';
  const eyeHex =
    config.eyeColor ||
    (persona === 'nova'
      ? '#5F7C76'
      : persona === 'kai'
        ? '#69442B'
        : persona === 'mina'
          ? '#543425'
          : '#3D6B5E');

  const shortsHex =
    persona === 'nova'
      ? '#5C5755'
      : persona === 'kai'
        ? '#2B4C59'
        : persona === 'mina'
          ? '#3F567E'
          : '#3A424D';
  const shoeHex =
    persona === 'nova'
      ? '#D64531'
      : persona === 'kai'
        ? '#0284C7'
        : persona === 'mina'
          ? '#2DD4BF'
          : '#F97316';

  const realismMode = config.realismMode || 'human';
  const humanAmt = realismMode === 'human' ? 1.0 : realismMode === 'balanced' ? 0.5 : 0.0;
  const hasStubble = !isGirl && config.facialHair === 'stubble';

  const skinTex = createRealisticSkinTextures(
    config.skinTone,
    hasStubble,
    maxAnisotropy,
    config.hairColor,
    persona,
    realismMode
  );
  const hairTex = createHairStrandTextures(config.hairColor, maxAnisotropy);
  const hoodieTex = createFabricWeaveTextures(config.primaryColor, maxAnisotropy, 'twill');
  const cuffTex = createFabricWeaveTextures(
    `#${new THREE.Color(config.primaryColor).multiplyScalar(0.88).getHexString()}`,
    maxAnisotropy,
    'knit'
  );
  const innerShirtTex = createFabricWeaveTextures(
    persona === 'mina' ? '#F4F6F9' : config.accentColor,
    maxAnisotropy,
    'knit'
  );
  const shortsTex = createFabricWeaveTextures(shortsHex, maxAnisotropy, 'denim');
  const sockTex = createFabricWeaveTextures('#F4F5F7', maxAnisotropy, 'knit');
  const shoeTex = createFabricWeaveTextures(shoeHex, maxAnisotropy, 'leather');
  const eyeTex = createRealisticEyeTexture(eyeHex, maxAnisotropy, realismMode);
  const lipColor = new THREE.Color(config.skinTone).lerp(
    new THREE.Color(isGirl ? '#C95E6D' : '#AE6861'),
    isGirl ? 0.54 : 0.44
  );
  const lipTex = createLipTextures(`#${lipColor.getHexString()}`, maxAnisotropy);
  disposables.push(
    skinTex,
    hairTex,
    hoodieTex,
    cuffTex,
    innerShirtTex,
    shortsTex,
    sockTex,
    shoeTex,
    eyeTex,
    lipTex
  );

  // Calibrated cinematic human/Pixar PBR materials with dual-lobe SSS & Kajiya-Kay hair sheen
  const skinMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: skinTex.map,
      roughnessMap: skinTex.roughnessMap,
      normalMap: skinTex.normalMap,
      aoMap: skinTex.aoMap,
      aoMapIntensity: 0.72 + humanAmt * 0.2,
      normalScale: new THREE.Vector2(0.24 + humanAmt * 0.14, 0.24 + humanAmt * 0.14),
      roughness: 0.64,
      metalness: 0.0,
      clearcoat: 0.05,
      clearcoatRoughness: 0.52,
      sheen: 0.34,
      sheenRoughness: 0.6,
      sheenColor: new THREE.Color('#FFD9C2'),
      envMapIntensity: 0.94,
    })
  );
  const skinSssUniforms = applySkinSubsurfaceShader(skinMat, '#FF7D5C', 0.26);

  const plainSkinColor = new THREE.Color(config.skinTone).multiplyScalar(0.95);
  const skinPlainMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: plainSkinColor,
      normalMap: skinTex.normalMap,
      normalScale: new THREE.Vector2(0.12 + humanAmt * 0.08, 0.12 + humanAmt * 0.08),
      roughness: 0.58,
      metalness: 0.0,
      sheen: 0.28,
      sheenRoughness: 0.62,
      sheenColor: new THREE.Color('#FFD9C2'),
    })
  );
  const plainSssUniforms = applySkinSubsurfaceShader(skinPlainMat, '#FF7D5C', 0.2);

  const nailMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: plainSkinColor.clone().lerp(new THREE.Color('#F2C1B8'), 0.58),
      roughness: 0.2,
      clearcoat: 0.78,
      clearcoatRoughness: 0.18,
    })
  );

  const hairMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: hairTex.map,
      normalMap: hairTex.normalMap,
      roughnessMap: hairTex.roughnessMap,
      normalScale: new THREE.Vector2(1.75, 1.75),
      roughness: 0.42,
      metalness: 0.08,
      clearcoat: 0.26,
      clearcoatRoughness: 0.26,
      sheen: 0.68,
      sheenRoughness: 0.24,
      sheenColor: new THREE.Color(config.hairColor).lerp(new THREE.Color('#FFE2AE'), 0.52),
      envMapIntensity: 1.55,
    })
  );
  const hairSheenUniforms = applyHairSheenShader(hairMat, '#FFDC9E');

  // Dedicated matte velvet eyebrow material (never washed out by golden rim sheen)
  const browMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(config.hairColor).multiplyScalar(0.76),
      roughness: 0.66,
      metalness: 0.0,
      sheen: 0.24,
      sheenRoughness: 0.72,
      sheenColor: new THREE.Color(config.hairColor).lerp(new THREE.Color('#E8C4A0'), 0.25),
    })
  );

  const hoodieMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: hoodieTex.map,
      normalMap: hoodieTex.normalMap,
      normalScale: new THREE.Vector2(0.58, 0.58),
      roughnessMap: hoodieTex.roughnessMap,
      roughness: 0.92,
      metalness: 0.01,
      sheen: 0.36,
      sheenRoughness: 0.72,
      sheenColor: new THREE.Color(config.primaryColor).offsetHSL(0, -0.04, 0.2),
    })
  );

  const hoodieCuffMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: cuffTex.map,
      normalMap: cuffTex.normalMap,
      normalScale: new THREE.Vector2(0.65, 0.65),
      roughnessMap: cuffTex.roughnessMap,
      roughness: 0.94,
      sheen: 0.3,
      sheenRoughness: 0.76,
    })
  );

  const innerShirtMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: innerShirtTex.map,
      normalMap: innerShirtTex.normalMap,
      normalScale: new THREE.Vector2(0.42, 0.42),
      roughnessMap: innerShirtTex.roughnessMap,
      roughness: 0.84,
      sheen: 0.26,
      sheenRoughness: 0.72,
    })
  );

  // Separate matte knit sock material vs semi-matte vulcanized rubber outsole
  const sockMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: sockTex.map,
      normalMap: sockTex.normalMap,
      normalScale: new THREE.Vector2(0.6, 0.6),
      roughness: 0.94,
      sheen: 0.22,
    })
  );

  const whiteMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#F4F5F7',
      roughness: 0.46,
      metalness: 0.02,
      clearcoat: 0.12,
      clearcoatRoughness: 0.55,
    })
  );

  const shortsMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: shortsTex.map,
      normalMap: shortsTex.normalMap,
      normalScale: new THREE.Vector2(0.68, 0.68),
      roughnessMap: shortsTex.roughnessMap,
      roughness: 0.88,
      sheen: 0.24,
      sheenRoughness: 0.74,
    })
  );

  const shoeMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: shoeTex.map,
      normalMap: shoeTex.normalMap,
      normalScale: new THREE.Vector2(0.55, 0.55),
      roughnessMap: shoeTex.roughnessMap,
      roughness: 0.34,
      clearcoat: 0.36,
      clearcoatRoughness: 0.32,
    })
  );

  const soleAccentMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: persona === 'nova' ? '#2563EB' : persona === 'mina' ? '#E86C84' : '#1E293B',
      roughness: 0.42,
    })
  );

  const darkTrimMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#1E242E',
      roughness: 0.4,
      metalness: 0.35,
    })
  );

  const metalMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: '#C7CFD9',
      roughness: 0.22,
      metalness: 0.88,
    })
  );

  const accentMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: config.accentColor,
      roughness: 0.34,
      metalness: 0.22,
    })
  );

  const accentMeshes: THREE.Mesh[] = [];
  const deskEqBars: THREE.Mesh[] = [];

  // =========================================================
  // 1. GROUNDED LEGS, RIBBED SOCKS & CHUNKY PIXAR SNEAKERS (y = 0.0 -> 0.65)
  // =========================================================
  const buildSneaker = (side: -1 | 1) => {
    const shoeGroup = new THREE.Group();
    shoeGroup.position.set(side * 0.118, 0, 0.025);
    shoeGroup.rotation.y = side * 0.14;

    // Beveled white rubber outsole (bottom sits flush at y = 0.0!)
    const sole = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.118, 0.028, 0.218, 4, 0.011)),
      whiteMat
    );
    sole.position.set(0, 0.014, 0.024);
    sole.castShadow = true;
    sole.receiveShadow = true;
    shoeGroup.add(sole);

    // Subtle colored heel bumper accent tab
    const heelTab = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.088, 0.022, 0.022, 3, 0.007)),
      soleAccentMat
    );
    heelTab.position.set(0, 0.036, -0.072);
    shoeGroup.add(heelTab);

    // Colored front toe bumper matching reference sneakers
    const toeCap = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(0.056, 28, 18, 0, Math.PI * 2, 0, Math.PI * 0.55)),
      soleAccentMat
    );
    toeCap.scale.set(1.04, 0.46, 0.88);
    toeCap.position.set(0, 0.014, 0.11);
    shoeGroup.add(toeCap);

    // Chunky pebbled-leather upper body
    const upperPts = [
      new THREE.Vector2(0, 0),
      new THREE.Vector2(0.058, 0.008),
      new THREE.Vector2(0.06, 0.036),
      new THREE.Vector2(0.05, 0.072),
      new THREE.Vector2(0.044, 0.088),
      new THREE.Vector2(0, 0.088),
    ];
    const upper = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(upperPts, 32)), shoeMat);
    upper.scale.set(0.98, 1, 1.56);
    upper.position.set(0, 0.022, 0.012);
    upper.castShadow = true;
    shoeGroup.add(upper);

    // Crisp white rounded vamp & beveled side stripe band
    const vamp = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.052, 28, 18)), whiteMat);
    vamp.scale.set(0.96, 0.56, 1.24);
    vamp.position.set(0, 0.042, 0.065);
    shoeGroup.add(vamp);

    const stripe = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.123, 0.016, 0.046, 3, 0.006)),
      whiteMat
    );
    stripe.position.set(0, 0.052, 0.035);
    shoeGroup.add(stripe);

    // Rounded sneaker tongue & 3 curved woven shoelaces
    const tongue = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.052, 0.052, 0.016, 3, 0.006)),
      shoeMat
    );
    tongue.position.set(0, 0.095, 0.035);
    tongue.rotation.x = -0.35;
    shoeGroup.add(tongue);

    for (let l = 0; l < 3; l++) {
      const ly = 0.064 + l * 0.015;
      const lz = 0.078 - l * 0.02;
      const lacePts = [
        new THREE.Vector3(-0.029, ly - 0.002, lz - 0.004),
        new THREE.Vector3(0, ly + 0.003, lz + 0.006),
        new THREE.Vector3(0.029, ly - 0.002, lz - 0.004),
      ];
      shoeGroup.add(new THREE.Mesh(trackGeo(buildHairLock(lacePts, 0.0044, 1.0, 0.72, 8, 12)), whiteMat));
    }

    // Matte ribbed knit crew sock rising out of sneaker collar
    const sockPts = [
      new THREE.Vector2(0, 0),
      new THREE.Vector2(0.044, 0),
      new THREE.Vector2(0.046, 0.1),
      new THREE.Vector2(0.048, 0.13),
      new THREE.Vector2(0, 0.13),
    ];
    const sock = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(sockPts, 32)), sockMat);
    sock.position.set(0, 0.088, -0.026);
    sock.castShadow = true;
    shoeGroup.add(sock);

    const sockBand = new THREE.Mesh(
      trackGeo(new THREE.TorusGeometry(0.0465, 0.0055, 12, 32)),
      hoodieCuffMat
    );
    sockBand.rotation.x = Math.PI / 2;
    sockBand.position.set(0, 0.214, -0.026);
    shoeGroup.add(sockBand);

    return shoeGroup;
  };

  const legPivots: { left: THREE.Group | null; right: THREE.Group | null } = { left: null, right: null };
  for (const side of [-1, 1] as const) {
    // Articulated hip pivot at y = 0.54 so entire leg + sock + sneaker swings cleanly during walking/jogging
    const hipPivot = new THREE.Group();
    hipPivot.position.set(side * 0.118, 0.54, 0);

    const shoe = buildSneaker(side);
    shoe.position.x -= side * 0.118;
    shoe.position.y -= 0.54;
    hipPivot.add(shoe);

    // Smooth slightly tapered kid leg from sock top up into shorts/skirt
    const legPts = [
      new THREE.Vector2(0, 0),
      new THREE.Vector2(0.042, 0),
      new THREE.Vector2(0.048, 0.14),
      new THREE.Vector2(0.052, 0.26),
      new THREE.Vector2(0.058, 0.34),
      new THREE.Vector2(0, 0.34),
    ];
    const leg = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(legPts, 32)), skinPlainMat);
    leg.position.set(0, 0.205 - 0.54, 0.0);
    leg.rotation.z = side * 0.035;
    leg.castShadow = true;
    hipPivot.add(leg);

    root.add(hipPivot);
    if (side === -1) legPivots.left = hipPivot;
    else legPivots.right = hipPivot;
  }

  // Shorts or cute pleated denim skirt (grounded to root hips)
  if (persona === 'mina') {
    const skirtPts = [
      new THREE.Vector2(0, 0),
      new THREE.Vector2(0.245, 0.0),
      new THREE.Vector2(0.225, 0.08),
      new THREE.Vector2(0.188, 0.19),
      new THREE.Vector2(0.155, 0.24),
      new THREE.Vector2(0, 0.24),
    ];
    const skirt = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(skirtPts, 48)), shortsMat);
    skirt.scale.set(1.06, 1, 0.88);
    skirt.position.set(0, 0.43, 0);
    skirt.castShadow = true;
    skirt.receiveShadow = true;
    root.add(skirt);

    // Subtle crisp white skirt hem stitch line
    const hem = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.243, 0.0045, 8, 48)), whiteMat);
    hem.rotation.x = Math.PI / 2;
    hem.scale.set(1.06, 0.88, 1);
    hem.position.set(0, 0.438, 0);
    root.add(hem);
  } else {
    // Pelvis bridge block joining both shorts legs smoothly
    const pelvis = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.158, 32, 24)), shortsMat);
    pelvis.scale.set(1.12, 0.68, 0.84);
    pelvis.position.set(0, 0.59, 0);
    pelvis.castShadow = true;
    root.add(pelvis);

    for (const side of [-1, 1] as const) {
      const legShortPts = [
        new THREE.Vector2(0, 0),
        new THREE.Vector2(0.095, 0.0),
        new THREE.Vector2(0.104, 0.12),
        new THREE.Vector2(0.112, 0.25),
        new THREE.Vector2(0, 0.25),
      ];
      const legShort = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(legShortPts, 36)), shortsMat);
      legShort.position.set(side * 0.104, 0.39, 0);
      legShort.rotation.z = side * 0.04;
      legShort.castShadow = true;
      legShort.receiveShadow = true;
      root.add(legShort);

      // Cute sporty striped cuff bands on shorts hem (exact reference image vibe!)
      const cuffBase = new THREE.Mesh(
        trackGeo(new THREE.CylinderGeometry(0.097, 0.095, 0.036, 32)),
        persona === 'nova' ? whiteMat : soleAccentMat
      );
      cuffBase.position.set(side * 0.108, 0.405, 0);
      cuffBase.rotation.z = side * 0.04;
      root.add(cuffBase);

      const stripe1 = new THREE.Mesh(
        trackGeo(new THREE.TorusGeometry(0.0975, 0.0045, 8, 32)),
        persona === 'nova' ? darkTrimMat : whiteMat
      );
      stripe1.rotation.x = Math.PI / 2;
      stripe1.rotation.y = side * -0.04;
      stripe1.position.set(side * 0.108, 0.415, 0);
      root.add(stripe1);

      const stripe2 = new THREE.Mesh(
        trackGeo(new THREE.TorusGeometry(0.0965, 0.004, 8, 32)),
        persona === 'nova' ? darkTrimMat : whiteMat
      );
      stripe2.rotation.x = Math.PI / 2;
      stripe2.rotation.y = side * -0.04;
      stripe2.position.set(side * 0.108, 0.396, 0);
      root.add(stripe2);

      // Side beveled cargo flap pocket + metallic snap button on Aarav & Kabir
      if (persona === 'nova' || persona === 'rex') {
        const pocketMat = trackMat(
          new THREE.MeshPhysicalMaterial({
            color: new THREE.Color(shortsHex).multiplyScalar(0.86),
            roughness: 0.9,
          })
        );
        const pocket = new THREE.Mesh(
          trackGeo(new RoundedBoxGeometry(0.032, 0.105, 0.095, 3, 0.009)),
          pocketMat
        );
        pocket.position.set(side * 0.195, 0.515, 0.01);
        pocket.rotation.z = side * 0.06;
        root.add(pocket);

        const flap = new THREE.Mesh(
          trackGeo(new RoundedBoxGeometry(0.036, 0.028, 0.098, 3, 0.008)),
          pocketMat
        );
        flap.position.set(side * 0.198, 0.556, 0.01);
        flap.rotation.z = side * 0.06;
        root.add(flap);

        const snap = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.0055, 10, 8)), metalMat);
        snap.position.set(side * 0.216, 0.548, 0.01);
        root.add(snap);
      }
    }

    // White waistband drawstrings on Aarav & Rohan; khaki belt on Kabir
    if (persona === 'rex') {
      const belt = new THREE.Mesh(
        trackGeo(new THREE.TorusGeometry(0.165, 0.014, 12, 40)),
        trackMat(new THREE.MeshStandardMaterial({ color: '#A38B6D', roughness: 0.72 }))
      );
      belt.rotation.x = Math.PI / 2;
      belt.scale.set(1.06, 0.82, 1);
      belt.position.set(0, 0.64, 0);
      root.add(belt);
      const buckle = new THREE.Mesh(
        trackGeo(new RoundedBoxGeometry(0.044, 0.032, 0.018, 3, 0.005)),
        metalMat
      );
      buckle.position.set(0, 0.64, 0.138);
      root.add(buckle);
    } else {
      for (const side of [-1, 1] as const) {
        const drawPts = [
          new THREE.Vector3(side * 0.018, 0.625, 0.134),
          new THREE.Vector3(side * 0.022, 0.555, 0.145),
        ];
        root.add(new THREE.Mesh(trackGeo(buildHairLock(drawPts, 0.0045, 1, 1, 8, 10)), sockMat));
      }
    }
  }

  // =========================================================
  // 2. UPPER BODY PIVOT AT HIP HEIGHT (y = 0.62) — feet stay planted!
  // =========================================================
  const bodyPivot = new THREE.Group();
  bodyPivot.position.set(0, 0.62, 0);
  root.add(bodyPivot);

  // Inner fitted tee/henley shirt torso (blue on Aarav, white on Ananya, etc.)
  const torsoPts = [
    new THREE.Vector2(0, 0),
    new THREE.Vector2(0.145, 0.02),
    new THREE.Vector2(0.15, 0.18),
    new THREE.Vector2(0.156, 0.31),
    new THREE.Vector2(0.125, 0.37),
    new THREE.Vector2(0.072, 0.4),
    new THREE.Vector2(0, 0.4),
  ];
  const innerTorso = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(torsoPts, 48)), innerShirtMat);
  innerTorso.scale.set(1.02, 1, 0.8);
  innerTorso.position.y = 0.02;
  innerTorso.castShadow = true;
  innerTorso.receiveShadow = true;
  bodyPivot.add(innerTorso);
  accentMeshes.push(innerTorso);

  // Subtle white undershirt collar peeking at neck + zip pull tab on Aarav (matches reference image!)
  const innerTeeRim = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.068, 0.012, 12, 32)), whiteMat);
  innerTeeRim.rotation.x = Math.PI / 2 + 0.16;
  innerTeeRim.position.set(0, 0.398, 0.01);
  bodyPivot.add(innerTeeRim);

  if (persona === 'nova' || persona === 'kai') {
    const zipLine = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.011, 0.15, 0.012, 2, 0.003)),
      whiteMat
    );
    zipLine.position.set(0, 0.305, 0.126);
    zipLine.rotation.x = -0.06;
    bodyPivot.add(zipLine);

    const zipPull = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.015, 0.056, 0.016, 3, 0.004)),
      metalMat
    );
    zipPull.position.set(0, 0.285, 0.132);
    bodyPivot.add(zipPull);
  }

  // Open zip-up OUTER HOODIE / JACKET (two rounded left/right panels flanking the inner shirt!)
  const jacketScale = persona === 'mina' ? 0.88 : 1.0;
  for (const side of [-1, 1] as const) {
    // Open curved front hoodie panel hugging the torso
    const panel = new THREE.Mesh(
      trackGeo(
        new THREE.CylinderGeometry(
          0.148,
          0.168,
          0.37 * jacketScale,
          32,
          1,
          false,
          side === 1 ? -0.18 : Math.PI * 0.72,
          Math.PI * 0.92
        )
      ),
      hoodieMat
    );
    panel.scale.set(1.06, 1, 0.88);
    panel.position.set(side * 0.016, 0.215 + (1 - jacketScale) * 0.08, -0.008);
    panel.castShadow = true;
    panel.receiveShadow = true;
    bodyPivot.add(panel);

    // Puffy front vertical hoodie edge seam
    const seamPts = [
      new THREE.Vector3(side * 0.072, 0.04 + (1 - jacketScale) * 0.08, 0.118),
      new THREE.Vector3(side * 0.076, 0.22, 0.124),
      new THREE.Vector3(side * 0.068, 0.388, 0.088),
    ];
    const edgeSeam = new THREE.Mesh(trackGeo(buildHairLock(seamPts, 0.018, 0.95, 0.85, 12, 20)), hoodieMat);
    edgeSeam.castShadow = true;
    bodyPivot.add(edgeSeam);

    // Bottom beveled ribbed hoodie hem band segment
    const hemBand = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.114, 0.042, 0.062, 3, 0.011)),
      hoodieCuffMat
    );
    hemBand.position.set(side * 0.115, 0.042 + (1 - jacketScale) * 0.09, 0.078);
    hemBand.rotation.y = side * -0.52;
    bodyPivot.add(hemBand);
  }

  // Solid puffy back hoodie panel
  const backPanel = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.15, 0.168, 0.37 * jacketScale, 32, 1, false, Math.PI * 0.55, Math.PI * 0.9)),
    hoodieMat
  );
  backPanel.scale.set(1.06, 1, 0.88);
  backPanel.position.set(0, 0.215 + (1 - jacketScale) * 0.08, -0.01);
  backPanel.castShadow = true;
  bodyPivot.add(backPanel);

  // Iconic puffy folded HOOD COLLAR resting around neck/shoulders (exact reference image shape!)
  const hoodPts = [
    new THREE.Vector3(-0.088, 0.372, 0.088),
    new THREE.Vector3(-0.145, 0.398, 0.006),
    new THREE.Vector3(-0.085, 0.388, -0.115),
    new THREE.Vector3(0.0, 0.365, -0.148),
    new THREE.Vector3(0.085, 0.388, -0.115),
    new THREE.Vector3(0.145, 0.398, 0.006),
    new THREE.Vector3(0.088, 0.372, 0.088),
  ];
  const hoodCollar = new THREE.Mesh(trackGeo(buildHairLock(hoodPts, 0.044, 1.0, 0.88, 16, 36)), hoodieMat);
  hoodCollar.castShadow = true;
  bodyPivot.add(hoodCollar);

  // Character-specific torso accessories!
  if (persona === 'kai') {
    // Sleek studio over-ear headphones resting around Rohan's neck
    const band = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.1, 0.014, 12, 32, Math.PI * 1.15)), darkTrimMat);
    band.rotation.x = Math.PI / 2 + 0.35;
    band.rotation.z = -0.18;
    band.position.set(0, 0.382, 0.02);
    bodyPivot.add(band);
    for (const side of [-1, 1] as const) {
      const cup = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.042, 0.042, 0.026, 24)), accentMat);
      cup.rotation.z = Math.PI / 2;
      cup.rotation.y = side * 0.45;
      cup.position.set(side * 0.095, 0.352, 0.085);
      bodyPivot.add(cup);
      accentMeshes.push(cup);
    }
  } else if (persona === 'rex') {
    // Crossbody explorer strap across Kabir's chest
    const strapPts = [
      new THREE.Vector3(-0.11, 0.39, 0.08),
      new THREE.Vector3(0.0, 0.24, 0.142),
      new THREE.Vector3(0.12, 0.06, 0.115),
    ];
    const strapMat = trackMat(new THREE.MeshStandardMaterial({ color: '#A38B6D', roughness: 0.72 }));
    const strap = new THREE.Mesh(trackGeo(buildHairLock(strapPts, 0.018, 1.15, 0.32, 10, 20)), strapMat);
    bodyPivot.add(strap);

    const clip = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.032, 0.032, 0.016)), metalMat);
    clip.position.set(0.0, 0.24, 0.15);
    clip.rotation.z = -0.58;
    bodyPivot.add(clip);
  }

  // Smooth short cute kid neck
  const neckPts = [
    new THREE.Vector2(0, 0),
    new THREE.Vector2(0.06, 0),
    new THREE.Vector2(0.052, 0.06),
    new THREE.Vector2(0.058, 0.12),
    new THREE.Vector2(0, 0.12),
  ];
  const neck = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(neckPts, 32)), skinPlainMat);
  neck.position.set(0, 0.388, 0.0);
  bodyPivot.add(neck);

  // =========================================================
  // 3. BUNCHED HOODIE SLEEVES, RIBBED CUFFS & CHUNKY CARTOON HANDS
  // =========================================================
  const createCartoonArm = (side: -1 | 1) => {
    const armPivot = new THREE.Group();
    armPivot.position.set(side * 0.182, 0.345, -0.005);

    const shoulderBall = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.068, 28, 20)), hoodieMat);
    shoulderBall.castShadow = true;
    armPivot.add(shoulderBall);

    // Subtle bunched hoodie fabric fold ripples (matching reference image!)
    const upperPts = [
      new THREE.Vector2(0, 0),
      new THREE.Vector2(0.052, 0.01),
      new THREE.Vector2(0.064, 0.05),
      new THREE.Vector2(0.052, 0.095),
      new THREE.Vector2(0.065, 0.145),
      new THREE.Vector2(0.058, 0.2),
      new THREE.Vector2(0, 0.22),
    ];
    const upperSleeve = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(upperPts, 32)), hoodieMat);
    upperSleeve.position.set(side * 0.032, -0.19, 0.01);
    upperSleeve.rotation.z = side * 0.16;
    upperSleeve.castShadow = true;
    armPivot.add(upperSleeve);

    const forearmPivot = new THREE.Group();
    forearmPivot.position.set(side * 0.058, -0.19, 0.012);

    const elbowBall = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.052, 24, 18)), hoodieMat);
    forearmPivot.add(elbowBall);

    const forePts = [
      new THREE.Vector2(0, 0),
      new THREE.Vector2(0.044, 0.01),
      new THREE.Vector2(0.058, 0.05),
      new THREE.Vector2(0.046, 0.095),
      new THREE.Vector2(0.055, 0.14),
      new THREE.Vector2(0.046, 0.175),
      new THREE.Vector2(0, 0.18),
    ];
    const foreSleeve = new THREE.Mesh(trackGeo(new THREE.LatheGeometry(forePts, 32)), hoodieMat);
    foreSleeve.position.set(side * 0.016, -0.155, 0.072);
    foreSleeve.rotation.x = -0.45;
    foreSleeve.rotation.z = side * 0.1;
    foreSleeve.castShadow = true;
    forearmPivot.add(foreSleeve);

    // Ribbed knit hoodie wrist cuff
    const cuff = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.04, 0.043, 0.048, 28)), hoodieCuffMat);
    cuff.position.set(side * 0.025, -0.168, 0.09);
    cuff.rotation.x = -0.45;
    cuff.rotation.z = side * 0.1;
    forearmPivot.add(cuff);

    // Proportionally refined human vs stylized rounded hand
    const handGroup = new THREE.Group();
    handGroup.position.set(side * 0.032, -0.215, 0.118);
    handGroup.rotation.x = -0.28;
    handGroup.rotation.z = side * 0.1;

    const palm = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.042, 24, 18)), skinPlainMat);
    palm.scale.set(0.92 - humanAmt * 0.08, 1.05 + humanAmt * 0.06, 0.62 - humanAmt * 0.08);
    palm.castShadow = true;
    handGroup.add(palm);

    const fingerRadius = 0.0102 * (1 - humanAmt * 0.16);
    const thumb = new THREE.Mesh(
      trackGeo(new THREE.CapsuleGeometry(0.012 * (1 - humanAmt * 0.14), 0.032 + humanAmt * 0.008, 10, 14)),
      skinPlainMat
    );
    thumb.position.set(-side * (0.038 - humanAmt * 0.003), -0.008, 0.014);
    thumb.rotation.z = side * -0.55;
    thumb.rotation.x = 0.25;
    handGroup.add(thumb);

    for (let f = 0; f < 4; f++) {
      const fx = (f - 1.5) * (0.0185 - humanAmt * 0.0018);
      const baseLen = f === 1 || f === 2 ? 0.038 : f === 3 ? 0.028 : 0.032;
      const fLen = baseLen + humanAmt * 0.011;
      const finger = new THREE.Mesh(trackGeo(new THREE.CapsuleGeometry(fingerRadius, fLen, 10, 14)), skinPlainMat);
      finger.position.set(fx, -0.044 - humanAmt * 0.004, 0.012);
      finger.rotation.x = 0.36;
      handGroup.add(finger);

      // Subtle sculpted knuckle bump in human mode
      if (humanAmt > 0.25) {
        const knuckle = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(fingerRadius * 1.12, 10, 8)), skinPlainMat);
        knuckle.position.set(fx, -0.032, 0.008);
        handGroup.add(knuckle);
      }

      // Glossy natural fingernail cap
      const nail = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.0062 * (1 - humanAmt * 0.1), 10, 8)), nailMat);
      nail.scale.set(0.92, 1.15, 0.35);
      nail.position.set(fx, -0.044 - humanAmt * 0.004 - fLen * 0.56, 0.025 + fLen * 0.14);
      nail.rotation.x = 0.36;
      handGroup.add(nail);
    }

    forearmPivot.add(handGroup);
    armPivot.add(forearmPivot);
    bodyPivot.add(armPivot);
    return { armPivot, forearmPivot };
  };

  const leftArm = createCartoonArm(-1);
  const rightArm = createCartoonArm(1);

  // =========================================================
  // 4. ANATOMICALLY SCULPTED HEAD (Human-Like Best Graphics / Balanced / Stylized)
  // =========================================================
  const headScale =
    realismMode === 'human'
      ? { x: 0.85, y: 0.9, z: 0.87, py: 0.548, eyeScale: 0.72 }
      : realismMode === 'balanced'
        ? { x: 0.92, y: 0.95, z: 0.93, py: 0.554, eyeScale: 0.84 }
        : { x: 1.0, y: 1.0, z: 1.0, py: 0.56, eyeScale: 1.0 };

  if (realismMode === 'human') {
    bodyPivot.scale.set(1.06, 1.05, 1.0);
  } else if (realismMode === 'balanced') {
    bodyPivot.scale.set(1.03, 1.02, 1.0);
  }

  const headPivot = new THREE.Group();
  headPivot.position.set(0, headScale.py, 0.01);
  headPivot.scale.set(headScale.x, headScale.y, headScale.z);
  bodyPivot.add(headPivot);

  const headGeo = trackGeo(createCartoonHeadGeometry(persona, realismMode));
  const head = new THREE.Mesh(headGeo, skinMat);
  head.castShadow = true;
  head.receiveShadow = true;
  headPivot.add(head);

  // Subtle sculpted 3D nostril wings (alae) & dark nostril recesses for sharp profile realism
  if (humanAmt > 0.25) {
    const nostrilCavMat = trackMat(new THREE.MeshStandardMaterial({ color: '#3A1E19', roughness: 0.92 }));
    const tipZ = sampleHeadSurfaceZ(headGeo, 0, -0.042, 0.018);
    for (const side of [-1, 1] as const) {
      const wing = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.0115 * (0.65 + humanAmt * 0.35), 14, 12)), skinPlainMat);
      wing.scale.set(0.85, 0.78, 1.05);
      wing.position.set(side * 0.0145, -0.046, tipZ - 0.012);
      headPivot.add(wing);

      const opening = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.0052, 10, 8)), nostrilCavMat);
      opening.scale.set(1.1, 0.58, 0.85);
      opening.position.set(side * 0.0095, -0.052, tipZ - 0.01);
      headPivot.add(opening);
    }
  }

  // Sculpted anatomical ears (outer helix rim, antihelix fold, recessed concha, tragus & earlobe)
  const earX = (isGirl ? 0.214 : 0.22) * (1 - humanAmt * 0.14) - (humanAmt > 0 ? 0.004 : 0);
  const earInnerMat = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(config.skinTone).lerp(new THREE.Color('#B56D59'), 0.5),
      roughness: 0.82,
    })
  );
  for (const side of [-1, 1] as const) {
    const earGroup = new THREE.Group();
    earGroup.position.set(side * earX, -0.014, -0.014);
    earGroup.rotation.y = side * -0.24;
    earGroup.rotation.z = side * -0.14;
    earGroup.scale.setScalar(1 - humanAmt * 0.12);

    const earOuter = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.044, 24, 18)), skinPlainMat);
    earOuter.scale.set(0.42, 1.04, 0.82);
    earOuter.castShadow = true;
    earGroup.add(earOuter);

    const innerConcha = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.025, 18, 14)), earInnerMat);
    innerConcha.scale.set(0.38, 0.88, 0.72);
    innerConcha.position.set(side * 0.008, -0.002, 0.008);
    earGroup.add(innerConcha);

    if (humanAmt > 0.2) {
      // Curved outer helix rim
      const helix = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.032, 0.0072, 10, 22, Math.PI * 1.45)), skinPlainMat);
      helix.rotation.y = Math.PI / 2;
      helix.rotation.x = -0.35;
      helix.position.set(side * 0.008, 0.004, -0.002);
      earGroup.add(helix);

      // Soft lower earlobe
      const lobe = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.0145, 14, 10)), skinPlainMat);
      lobe.scale.set(0.65, 1.0, 0.88);
      lobe.position.set(side * 0.004, -0.039, 0.004);
      earGroup.add(lobe);

      // Delicate tragus cartilage bump
      const tragus = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.0075, 10, 8)), skinPlainMat);
      tragus.scale.set(0.7, 1.1, 0.8);
      tragus.position.set(side * 0.013, -0.01, 0.022);
      earGroup.add(tragus);
    }

    headPivot.add(earGroup);
  }

  // HUGE Expressive Glossy Pixar Cartoon Eyes + Wet Cornea + Blinking Eyelids & Lashes
  const eyeX = 0.072;
  const eyeY = 0.005;
  const eyeRadius = 0.056;

  const eyeBallMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: eyeTex,
      roughness: 0.06,
      metalness: 0.0,
      clearcoat: 0.9,
      clearcoatRoughness: 0.03,
    })
  );

  const corneaMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      roughness: 0.015,
      metalness: 0.0,
      clearcoat: 1.0,
      clearcoatRoughness: 0.01,
      transparent: true,
      opacity: 0.09,
      depthWrite: false,
      envMapIntensity: 2.6,
    })
  );

  const tearMeniscusMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      roughness: 0.02,
      metalness: 0.0,
      clearcoat: 1.0,
      clearcoatRoughness: 0.01,
      transparent: true,
      opacity: 0.42,
      envMapIntensity: 2.2,
    })
  );

  const eyelidSkinMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: plainSkinColor.clone().multiplyScalar(0.98),
      roughness: 0.56,
      sheen: 0.28,
      sheenRoughness: 0.6,
      sheenColor: new THREE.Color('#FFD9C2'),
    })
  );
  applySkinSubsurfaceShader(eyelidSkinMat, '#FF7D5C', 0.2);

  const lashMat = trackMat(new THREE.MeshStandardMaterial({ color: '#160F0E', roughness: 0.46 }));

  const eyePivots: THREE.Group[] = [];
  const eyelids: THREE.Group[] = [];
  const eyebrows: THREE.Object3D[] = [];

  for (const side of [-1, 1] as const) {
    const ex = side * eyeX;
    const ey = eyeY;
    const surfZ = sampleHeadSurfaceZ(headGeo, ex, ey, 0.035);
    const ez = surfZ - 0.038;

    const socketGroup = new THREE.Group();
    socketGroup.position.set(ex, ey, ez);
    socketGroup.scale.setScalar(headScale.eyeScale);

    const eyePivot = new THREE.Group();
    const eyeball = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(eyeRadius, 48, 36)), eyeBallMat);
    eyeball.rotation.y = -Math.PI / 2;
    eyePivot.add(eyeball);

    const cornea = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(eyeRadius + 0.0012, 36, 28)), corneaMat);
    eyePivot.add(cornea);

    eyePivots.push(eyePivot);
    socketGroup.add(eyePivot);

    // Animated upper eyelid + snug lashline + 13 individually sculpted fanned eyelashes!
    const upperLidPivot = new THREE.Group();
    upperLidPivot.rotation.x = -0.14;

    const upperLid = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(eyeRadius + 0.0032, 36, 24, 0, Math.PI * 2, 0, Math.PI * 0.42)),
      eyelidSkinMat
    );
    upperLid.scale.set(1.03, 1.0, 1.02);
    upperLidPivot.add(upperLid);

    const lashPts = [
      new THREE.Vector3(-0.048, 0.011 - humanAmt * 0.002, 0.034),
      new THREE.Vector3(-0.018, 0.017 - humanAmt * 0.001, 0.056),
      new THREE.Vector3(0.018, 0.017 - humanAmt * 0.001, 0.056),
      new THREE.Vector3(0.048, 0.011 - humanAmt * 0.002, 0.034),
    ];
    const lashBase = new THREE.Mesh(
      trackGeo(buildHairLock(lashPts, isGirl ? 0.0048 : 0.0038, 1.1, 0.62, 10, 22)),
      lashMat
    );
    upperLidPivot.add(lashBase);

    // Subtle supratarsal upper eyelid crease fold in human/balanced modes
    if (humanAmt > 0.25) {
      const creasePts = [
        new THREE.Vector3(-0.044, 0.028, 0.032),
        new THREE.Vector3(0, 0.036, 0.054),
        new THREE.Vector3(0.044, 0.028, 0.032),
      ];
      const creaseMat = trackMat(
        new THREE.MeshStandardMaterial({
          color: new THREE.Color(config.skinTone).lerp(new THREE.Color('#7B4E42'), 0.42),
          roughness: 0.76,
        })
      );
      upperLidPivot.add(new THREE.Mesh(trackGeo(buildHairLock(creasePts, 0.0024, 1.0, 0.52, 8, 18)), creaseMat));
    }

    // Individual curved fanned upper eyelashes (lush & delicate on Ananya, crisp natural on boys)
    const lashCount = isGirl ? Math.round(13 + humanAmt * 3) : Math.round(9 + humanAmt * 2);
    const lashCurve = new THREE.CatmullRomCurve3(lashPts);
    const rootPt = new THREE.Vector3();
    for (let li = 0; li < lashCount; li++) {
      const t = 0.08 + (li / (lashCount - 1)) * 0.84;
      lashCurve.getPointAt(t, rootPt);
      const outerBoost = side === 1 ? t : 1 - t;
      const len = (isGirl ? 0.0135 : 0.0085) + outerBoost * (isGirl ? 0.011 : 0.005);
      const splayX = (t - 0.5) * 0.016;
      const midPt = new THREE.Vector3(rootPt.x + splayX * 0.6, rootPt.y + len * 0.35, rootPt.z + len * 0.55);
      const tipPt = new THREE.Vector3(rootPt.x + splayX * 1.35, rootPt.y + len * 0.92, rootPt.z + len * 0.72);
      const lashWisp = new THREE.Mesh(
        trackGeo(buildSculptedTuft([rootPt.clone(), midPt, tipPt], isGirl ? 0.0016 : 0.0013, 0.06, 0.95, 6, 8)),
        lashMat
      );
      upperLidPivot.add(lashWisp);
    }

    eyelids.push(upperLidPivot);
    socketGroup.add(upperLidPivot);

    // Delicate outer lower eyelashes for photoreal close-up depth
    const lowerLashCount = isGirl ? 6 : 3;
    for (let li = 0; li < lowerLashCount; li++) {
      const lt = side === 1 ? 0.55 + li * 0.075 : 0.45 - li * 0.075;
      const ang = (lt - 0.5) * 1.35;
      const lx = Math.sin(ang) * eyeRadius * 0.92;
      const lz = Math.cos(ang) * eyeRadius * 0.94;
      const ly = -eyeRadius * 0.36;
      const tip = new THREE.Vector3(lx * 1.09, ly - (isGirl ? 0.0075 : 0.0045), lz + 0.0055);
      const lowerWisp = new THREE.Mesh(
        trackGeo(buildSculptedTuft([new THREE.Vector3(lx, ly, lz), tip], 0.00095, 0.08, 0.9, 5, 6)),
        lashMat
      );
      socketGroup.add(lowerWisp);
    }

    // Soft snug lower eyelid rim + glossy wet tear-line meniscus + pink inner eye caruncle
    const lowerLid = new THREE.Mesh(
      trackGeo(new THREE.SphereGeometry(eyeRadius + 0.0028, 36, 18, 0, Math.PI * 2, Math.PI * 0.67, Math.PI * 0.33)),
      eyelidSkinMat
    );
    socketGroup.add(lowerLid);

    const tearPts = [
      new THREE.Vector3(-eyeRadius * 0.72, -eyeRadius * 0.34, eyeRadius * 0.68),
      new THREE.Vector3(0, -eyeRadius * 0.38, eyeRadius * 0.96),
      new THREE.Vector3(eyeRadius * 0.72, -eyeRadius * 0.34, eyeRadius * 0.68),
    ];
    const tearMeniscus = new THREE.Mesh(
      trackGeo(buildHairLock(tearPts, 0.0014, 1.0, 0.85, 6, 18)),
      tearMeniscusMat
    );
    socketGroup.add(tearMeniscus);

    const caruncleMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: '#D9857E',
        roughness: 0.14,
        clearcoat: 0.9,
        clearcoatRoughness: 0.08,
      })
    );
    const caruncle = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.0068, 12, 10)), caruncleMat);
    caruncle.position.set(-side * eyeRadius * 0.8, -0.011, eyeRadius * 0.58);
    caruncle.scale.set(0.95, 0.72, 0.75);
    socketGroup.add(caruncle);

    headPivot.add(socketGroup);

    // Feathered multi-tuft sculpted eyebrows wrapped in a single group so talking lifts stay cohesive!
    const browGroup = new THREE.Group();
    const bInnerX = ex - side * 0.044;
    const bMidX = ex + side * 0.005;
    const bOuterX = ex + side * 0.05;
    const bInnerZ = sampleHeadSurfaceZ(headGeo, bInnerX, ey + 0.068, 0.025) + 0.011;
    const bMidZ = sampleHeadSurfaceZ(headGeo, bMidX, ey + 0.08, 0.025) + 0.013;
    const bOuterZ = sampleHeadSurfaceZ(headGeo, bOuterX, ey + 0.062, 0.025) + 0.01;

    const browPts = [
      new THREE.Vector3(bInnerX, ey + 0.068, bInnerZ),
      new THREE.Vector3(bMidX, ey + (isGirl ? 0.081 : 0.077), bMidZ),
      new THREE.Vector3(bOuterX, ey + 0.061, bOuterZ),
    ];
    const browBase = new THREE.Mesh(
      trackGeo(buildSculptedTuft(browPts, isGirl ? 0.0085 : 0.011, 0.25, 0.56, 10, 22)),
      browMat
    );
    browGroup.add(browBase);

    const browCurve = new THREE.CatmullRomCurve3(browPts);
    const bp = new THREE.Vector3();
    const browHairCount = Math.round(12 + humanAmt * 8);
    for (let bi = 0; bi < browHairCount; bi++) {
      const bt = 0.03 + (bi / (browHairCount - 1)) * 0.9;
      browCurve.getPointAt(bt, bp);
      const liftY = (isGirl ? 0.0068 : 0.0082) * (1 - bt * 0.44);
      const sweepX = side * (0.0095 + bt * 0.0055);
      const bTip = new THREE.Vector3(bp.x + sweepX, bp.y + liftY - bt * 0.005, bp.z + 0.0012);
      const browHair = new THREE.Mesh(
        trackGeo(
          buildSculptedTuft(
            [bp.clone().add(new THREE.Vector3(0, -0.003, 0)), bTip],
            isGirl ? 0.0017 : 0.0021,
            0.08,
            0.6,
            6,
            8
          )
        ),
        browMat
      );
      browGroup.add(browHair);
    }
    eyebrows.push(browGroup);
    headPivot.add(browGroup);
  }

  // Cute warm smiling Pixar/human-like lips with subtle cupid's bow & hydrated sheen
  const lipMat = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: '#FFFFFF',
      map: lipTex.map,
      normalMap: lipTex.normalMap,
      normalScale: new THREE.Vector2(0.45, 0.45),
      roughness: 0.36,
      clearcoat: isGirl ? 0.48 : 0.2,
      clearcoatRoughness: 0.26,
      sheen: 0.18,
      sheenColor: new THREE.Color('#FFD2CC'),
    })
  );

  const mouthY = -0.095;
  const mHalfW = 0.056;
  const mCenterZ = sampleHeadSurfaceZ(headGeo, 0, mouthY, 0.025) + 0.004;
  const mCornerZ = sampleHeadSurfaceZ(headGeo, mHalfW, mouthY + 0.012, 0.022) + 0.002;
  const mMidZ = sampleHeadSurfaceZ(headGeo, 0.028, mouthY + 0.004, 0.022) + 0.004;

  const mouthCavity = new THREE.Mesh(
    trackGeo(new THREE.SphereGeometry(0.044, 24, 16)),
    trackMat(new THREE.MeshStandardMaterial({ color: '#45141C', roughness: 0.92 }))
  );
  mouthCavity.position.set(0, mouthY - 0.004, mCenterZ - 0.016);
  mouthCavity.scale.set(1.18, 0.06, 0.48);
  mouthCavity.visible = false;
  headPivot.add(mouthCavity);

  const teethArc = new THREE.Mesh(
    trackGeo(new THREE.CylinderGeometry(0.042, 0.04, 0.016, 28, 1, true, -0.82, 1.64)),
    trackMat(new THREE.MeshStandardMaterial({ color: '#FAF8F5', roughness: 0.2 }))
  );
  teethArc.position.set(0, mouthY + 0.003, mCenterZ - 0.026);
  teethArc.scale.set(1, 0.72, 1);
  teethArc.visible = false;
  headPivot.add(teethArc);

  const upperLipPts = [
    new THREE.Vector3(-mHalfW, mouthY + 0.014, mCornerZ),
    new THREE.Vector3(-0.024, mouthY + 0.005, mMidZ),
    new THREE.Vector3(-0.008, mouthY + 0.0055, mCenterZ + 0.002),
    new THREE.Vector3(0.0, mouthY + 0.0015, mCenterZ + 0.0035),
    new THREE.Vector3(0.008, mouthY + 0.0055, mCenterZ + 0.002),
    new THREE.Vector3(0.024, mouthY + 0.005, mMidZ),
    new THREE.Vector3(mHalfW, mouthY + 0.014, mCornerZ),
  ];
  const mouthUpper = new THREE.Mesh(
    trackGeo(buildHairLock(upperLipPts, isGirl ? 0.0072 : 0.006, 1.0, 0.72, 12, 28)),
    lipMat
  );
  headPivot.add(mouthUpper);

  const lowerLipPts = [
    new THREE.Vector3(-(mHalfW - 0.006), mouthY + 0.01, mCornerZ - 0.001),
    new THREE.Vector3(-0.02, mouthY - 0.0085, mMidZ + 0.001),
    new THREE.Vector3(0.0, mouthY - 0.0105, mCenterZ + 0.002),
    new THREE.Vector3(0.02, mouthY - 0.0085, mMidZ + 0.001),
    new THREE.Vector3(mHalfW - 0.006, mouthY + 0.01, mCornerZ - 0.001),
  ];
  const mouthLower = new THREE.Mesh(
    trackGeo(buildHairLock(lowerLipPts, isGirl ? 0.0078 : 0.0066, 1.0, 0.82, 12, 28)),
    lipMat
  );
  headPivot.add(mouthLower);

  // =========================================================
  // 5. VOLUMINOUS SCULPTED PIXAR CARTOON HAIRSTYLES (4 DISTINCT DESIGNS!)
  // =========================================================
  const hairShell = new THREE.Mesh(trackGeo(createCartoonHairShell(headGeo, persona)), hairMat);
  hairShell.castShadow = true;
  headPivot.add(hairShell);

  const addTuft = (pts: THREE.Vector3[], radius: number, tipTaper = 0.08, flattenY = 0.72) => {
    const mesh = new THREE.Mesh(trackGeo(buildSculptedTuft(pts, radius, tipTaper, flattenY)), hairMat);
    mesh.castShadow = true;
    headPivot.add(mesh);
  };

  let floatingProp: THREE.Group | undefined;

  if (persona === 'nova') {
    // AARAV: Finely layered spiky chestnut-brown hair inspired by first uploaded image (zero blobby cones!)
    addTuft([new THREE.Vector3(-0.02, 0.19, 0.06), new THREE.Vector3(-0.055, 0.275, 0.05), new THREE.Vector3(-0.015, 0.345, -0.02)], 0.052, 0.05);
    addTuft([new THREE.Vector3(0.02, 0.195, 0.04), new THREE.Vector3(0.052, 0.295, 0.02), new THREE.Vector3(0.115, 0.318, -0.06)], 0.05, 0.05);
    addTuft([new THREE.Vector3(-0.06, 0.175, 0.02), new THREE.Vector3(-0.14, 0.265, 0.01), new THREE.Vector3(-0.185, 0.285, -0.07)], 0.048, 0.06);
    addTuft([new THREE.Vector3(0.06, 0.175, 0.05), new THREE.Vector3(0.15, 0.245, 0.02), new THREE.Vector3(0.22, 0.235, -0.06)], 0.048, 0.06);
    // Secondary fine feathered crown wisps for rich 4K silhouette detail
    addTuft([new THREE.Vector3(-0.01, 0.2, 0.09), new THREE.Vector3(-0.025, 0.285, 0.095), new THREE.Vector3(0.04, 0.318, 0.05)], 0.028, 0.04);
    addTuft([new THREE.Vector3(0.045, 0.19, 0.08), new THREE.Vector3(0.095, 0.262, 0.07), new THREE.Vector3(0.165, 0.265, 0.01)], 0.028, 0.04);
    addTuft([new THREE.Vector3(-0.075, 0.185, 0.07), new THREE.Vector3(-0.125, 0.25, 0.07), new THREE.Vector3(-0.17, 0.23, 0.01)], 0.026, 0.04);
    addTuft([new THREE.Vector3(0.0, 0.205, 0.0), new THREE.Vector3(0.01, 0.3, -0.05), new THREE.Vector3(0.065, 0.288, -0.15)], 0.046, 0.06);
    // Mid-crown layered volume locks
    addTuft([new THREE.Vector3(0.0, 0.19, -0.03), new THREE.Vector3(0.03, 0.27, -0.08), new THREE.Vector3(0.08, 0.25, -0.17)], 0.05, 0.07);
    addTuft([new THREE.Vector3(-0.08, 0.16, -0.04), new THREE.Vector3(-0.16, 0.22, -0.1), new THREE.Vector3(-0.195, 0.16, -0.19)], 0.048, 0.07);
    addTuft([new THREE.Vector3(0.08, 0.16, -0.04), new THREE.Vector3(0.17, 0.21, -0.09), new THREE.Vector3(0.205, 0.15, -0.18)], 0.048, 0.07);
    // Playful sculpted bangs sweeping cleanly across forehead with feather tips
    addTuft([new THREE.Vector3(-0.06, 0.19, 0.12), new THREE.Vector3(0.0, 0.165, 0.185), new THREE.Vector3(0.06, 0.115, 0.202)], 0.044, 0.06, 0.6);
    addTuft([new THREE.Vector3(-0.1, 0.175, 0.1), new THREE.Vector3(-0.075, 0.135, 0.18), new THREE.Vector3(-0.035, 0.092, 0.2)], 0.038, 0.06, 0.6);
    addTuft([new THREE.Vector3(-0.015, 0.188, 0.125), new THREE.Vector3(0.038, 0.155, 0.188), new THREE.Vector3(0.098, 0.115, 0.182)], 0.03, 0.05, 0.58);
    addTuft([new THREE.Vector3(0.05, 0.18, 0.12), new THREE.Vector3(0.13, 0.145, 0.16), new THREE.Vector3(0.175, 0.088, 0.14)], 0.038, 0.06, 0.6);
    addTuft([new THREE.Vector3(-0.135, 0.15, 0.078), new THREE.Vector3(-0.165, 0.105, 0.145), new THREE.Vector3(-0.142, 0.07, 0.17)], 0.026, 0.05, 0.62);
    // Fine side wisps framing ears
    addTuft([new THREE.Vector3(-0.17, 0.11, 0.03), new THREE.Vector3(-0.228, 0.08, 0.02), new THREE.Vector3(-0.215, 0.025, 0.01)], 0.032, 0.06);
    addTuft([new THREE.Vector3(0.17, 0.11, 0.03), new THREE.Vector3(0.228, 0.08, 0.02), new THREE.Vector3(0.215, 0.025, 0.01)], 0.032, 0.06);
    // Back fullness layered locks
    addTuft([new THREE.Vector3(0, 0.12, -0.15), new THREE.Vector3(0, 0.06, -0.22), new THREE.Vector3(0.0, -0.025, -0.215)], 0.058, 0.1);
    addTuft([new THREE.Vector3(-0.11, 0.1, -0.13), new THREE.Vector3(-0.17, 0.05, -0.19), new THREE.Vector3(-0.16, -0.025, -0.17)], 0.048, 0.1);
    addTuft([new THREE.Vector3(0.11, 0.1, -0.13), new THREE.Vector3(0.17, 0.05, -0.19), new THREE.Vector3(0.16, -0.025, -0.17)], 0.048, 0.1);
  } else if (persona === 'kai') {
    // ROHAN: Layered wavy skater quiff curving coolly to the side with feathered strands
    for (let k = -3; k <= 3; k++) {
      const kx = k * 0.038;
      addTuft(
        [
          new THREE.Vector3(kx - 0.015, 0.172, 0.035),
          new THREE.Vector3(kx + 0.032, 0.258 - Math.abs(k) * 0.016, 0.108),
          new THREE.Vector3(kx + 0.095, 0.195 - Math.abs(k) * 0.018, 0.162),
        ],
        0.042 - Math.abs(k) * 0.003,
        0.05,
        0.66
      );
    }
    addTuft([new THREE.Vector3(-0.16, 0.12, 0.02), new THREE.Vector3(-0.22, 0.09, -0.01), new THREE.Vector3(-0.21, 0.02, -0.02)], 0.036, 0.06);
    addTuft([new THREE.Vector3(0.16, 0.12, 0.02), new THREE.Vector3(0.225, 0.1, -0.01), new THREE.Vector3(0.215, 0.02, -0.02)], 0.036, 0.06);
    addTuft([new THREE.Vector3(0, 0.15, -0.12), new THREE.Vector3(0, 0.08, -0.22), new THREE.Vector3(0, -0.02, -0.21)], 0.058, 0.1);
  } else if (persona === 'mina') {
    // ANANYA: Lush center-parted flowing wavy honey-chestnut hair framing cheeks & shoulders
    // Directly inspired by the newly uploaded golden-hour portrait!
    for (const side of [-1, 1] as const) {
      // Soft voluminous parted forehead sweep arcing gracefully past brow & temple
      addTuft(
        [
          new THREE.Vector3(side * 0.01, 0.212, 0.068),
          new THREE.Vector3(side * 0.105, 0.188, 0.152),
          new THREE.Vector3(side * 0.195, 0.068, 0.148),
          new THREE.Vector3(side * 0.232, -0.115, 0.105),
          new THREE.Vector3(side * 0.205, -0.325, 0.072),
          new THREE.Vector3(side * 0.175, -0.465, 0.095),
        ],
        0.048,
        0.16,
        0.82
      );
      // Inner silk cheek-framing wave lock
      addTuft(
        [
          new THREE.Vector3(side * 0.015, 0.208, 0.088),
          new THREE.Vector3(side * 0.125, 0.16, 0.148),
          new THREE.Vector3(side * 0.202, 0.022, 0.118),
          new THREE.Vector3(side * 0.198, -0.175, 0.078),
          new THREE.Vector3(side * 0.148, -0.39, 0.11),
        ],
        0.036,
        0.12,
        0.78
      );
      // Outer sunlit flowing wave curtain sweeping wider over shoulders
      addTuft(
        [
          new THREE.Vector3(side * 0.035, 0.21, 0.02),
          new THREE.Vector3(side * 0.165, 0.165, 0.07),
          new THREE.Vector3(side * 0.255, -0.01, 0.04),
          new THREE.Vector3(side * 0.275, -0.22, -0.02),
          new THREE.Vector3(side * 0.255, -0.44, -0.015),
        ],
        0.056,
        0.18,
        0.88
      );
      // Delicate golden silhouette flyaway highlight strand
      addTuft(
        [
          new THREE.Vector3(side * 0.028, 0.218, 0.05),
          new THREE.Vector3(side * 0.155, 0.195, 0.11),
          new THREE.Vector3(side * 0.262, 0.02, 0.085),
          new THREE.Vector3(side * 0.292, -0.19, 0.03),
          new THREE.Vector3(side * 0.26, -0.38, 0.055),
        ],
        0.02,
        0.08,
        0.72
      );
      // Side-mid flowing ribbon for seamless full volume behind ears
      addTuft(
        [
          new THREE.Vector3(side * 0.04, 0.2, -0.04),
          new THREE.Vector3(side * 0.18, 0.135, -0.03),
          new THREE.Vector3(side * 0.245, -0.08, -0.065),
          new THREE.Vector3(side * 0.24, -0.33, -0.095),
          new THREE.Vector3(side * 0.215, -0.5, -0.07),
        ],
        0.06,
        0.22,
        0.92
      );
      // Front-right shoulder drape lock (subtle asymmetry like real wind-swept hair!)
      if (side === 1) {
        addTuft(
          [
            new THREE.Vector3(0.085, 0.185, 0.12),
            new THREE.Vector3(0.185, 0.04, 0.13),
            new THREE.Vector3(0.165, -0.2, 0.115),
            new THREE.Vector3(0.115, -0.44, 0.128),
          ],
          0.034,
          0.1,
          0.74
        );
      }
    }

    // Lush full cascading back hair curtain (7 layered wave ribbons behind shoulders!)
    for (let bi = -3; bi <= 3; bi++) {
      const bx = bi * 0.06;
      const sway = Math.sin(bi * 0.9) * 0.025;
      addTuft(
        [
          new THREE.Vector3(bx * 0.65, 0.19, -0.085),
          new THREE.Vector3(bx * 1.15, 0.04, -0.195),
          new THREE.Vector3(bx * 1.25 + sway, -0.19, -0.215),
          new THREE.Vector3(bx * 1.18 - sway, -0.46, -0.175),
        ],
        0.062,
        0.24,
        0.92
      );
    }

    // Cute sparkling gold hair clip tucked lightly behind left crown sweep
    const goldMat = trackMat(new THREE.MeshStandardMaterial({ color: '#FBBF24', roughness: 0.24, metalness: 0.78 }));
    const starClip = new THREE.Mesh(trackGeo(new THREE.OctahedronGeometry(0.018, 0)), goldMat);
    starClip.scale.set(1, 1, 0.42);
    starClip.position.set(0.138, 0.145, 0.148);
    starClip.rotation.z = 0.4;
    headPivot.add(starClip);
  } else {
    // KABIR: Sculpted animated-film comma & spiral curl locks (no plain spheres!)
    const curlAnchors: Array<[number, number, number, number]> = [
      [0, 0.22, 0.02, 0.062],
      [-0.08, 0.205, 0.06, 0.056],
      [0.08, 0.205, 0.06, 0.056],
      [-0.148, 0.155, 0.015, 0.054],
      [0.148, 0.155, 0.015, 0.054],
      [-0.048, 0.198, 0.125, 0.048],
      [0.048, 0.198, 0.125, 0.048],
      [0, 0.19, -0.085, 0.058],
      [-0.11, 0.16, -0.095, 0.054],
      [0.11, 0.16, -0.095, 0.054],
      [0, 0.105, -0.17, 0.056],
      [-0.12, 0.085, -0.155, 0.05],
      [0.12, 0.085, -0.155, 0.05],
    ];
    curlAnchors.forEach(([px, py, pz, pr], idx) => {
      const s = idx % 2 === 0 ? 1 : -1;
      addTuft(
        [
          new THREE.Vector3(px, py - pr * 0.35, pz),
          new THREE.Vector3(px + s * pr * 0.65, py + pr * 0.72, pz + pr * 0.22),
          new THREE.Vector3(px + s * pr * 0.95, py + pr * 0.25, pz - pr * 0.25),
          new THREE.Vector3(px + s * pr * 0.3, py - pr * 0.22, pz - pr * 0.35),
        ],
        pr * 0.78,
        0.18,
        0.95
      );
    });

    // Chunky rounded explorer eyeglasses perched cleanly across button nose
    const frameMat = trackMat(new THREE.MeshStandardMaterial({ color: '#1F2937', roughness: 0.34, metalness: 0.25 }));
    const lensMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: '#E0F2FE',
        roughness: 0.03,
        transparent: true,
        opacity: 0.14,
        clearcoat: 1.0,
      })
    );
    const frameZ = sampleHeadSurfaceZ(headGeo, 0.0, 0.0, 0.025) + 0.032;
    for (const side of [-1, 1] as const) {
      const rim = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.068, 0.0082, 12, 36)), frameMat);
      rim.position.set(side * eyeX, eyeY, frameZ);
      headPivot.add(rim);

      const lens = new THREE.Mesh(trackGeo(new THREE.CircleGeometry(0.065, 28)), lensMat);
      lens.position.set(side * eyeX, eyeY, frameZ);
      headPivot.add(lens);

      const arm = new THREE.Mesh(
        trackGeo(new RoundedBoxGeometry(0.007, 0.009, 0.21, 2, 0.0025)),
        frameMat
      );
      arm.position.set(side * (eyeX + 0.068), eyeY + 0.005, frameZ - 0.105);
      arm.rotation.y = side * 0.22;
      headPivot.add(arm);
    }
    const bridge = new THREE.Mesh(
      trackGeo(new RoundedBoxGeometry(0.026, 0.009, 0.008, 2, 0.0025)),
      frameMat
    );
    bridge.position.set(0, eyeY + 0.008, frameZ + 0.003);
    headPivot.add(bridge);
  }

  const applyRealismParams = (cfg: AvatarConfig) => {
    const warmth = typeof cfg.skinWarmth === 'number' ? cfg.skinWarmth : 0.58;
    const detail = typeof cfg.skinDetail === 'number' ? cfg.skinDetail : 0.65;
    const gloss = typeof cfg.hairGloss === 'number' ? cfg.hairGloss : 0.72;
    const sparkle = typeof cfg.eyeSparkle === 'number' ? cfg.eyeSparkle : 0.75;
    const finish = cfg.skinFinish || 'natural';

    const finishPreset =
      finish === 'dewy'
        ? { rough: 0.48, coat: 0.18, coatRough: 0.34, sheen: 0.42, sssBase: 0.16, sssTint: '#FF8A65' }
        : finish === 'matte'
          ? { rough: 0.78, coat: 0.01, coatRough: 0.72, sheen: 0.18, sssBase: 0.08, sssTint: '#F29A7E' }
          : finish === 'golden'
            ? { rough: 0.58, coat: 0.09, coatRough: 0.46, sheen: 0.38, sssBase: 0.2, sssTint: '#FF9E57' }
            : { rough: 0.64, coat: 0.05, coatRough: 0.52, sheen: 0.34, sssBase: 0.14, sssTint: '#FF7D5C' };

    skinMat.roughness = finishPreset.rough;
    skinMat.clearcoat = finishPreset.coat;
    skinMat.clearcoatRoughness = finishPreset.coatRough;
    skinMat.sheen = finishPreset.sheen;
    skinMat.normalScale.set(0.08 + detail * 0.48, 0.08 + detail * 0.48);
    skinMat.aoMapIntensity = 0.62 + detail * 0.36;
    skinSssUniforms.uSssStrength.value = finishPreset.sssBase + warmth * 0.3;
    skinSssUniforms.uSssColor.value.set(finishPreset.sssTint);

    skinPlainMat.roughness = Math.min(0.84, finishPreset.rough - 0.02);
    skinPlainMat.normalScale.set(0.04 + detail * 0.24, 0.04 + detail * 0.24);
    plainSssUniforms.uSssStrength.value = (finishPreset.sssBase + warmth * 0.24) * 0.75;
    plainSssUniforms.uSssColor.value.set(finishPreset.sssTint);

    hairMat.roughness = 0.56 - gloss * 0.26;
    hairMat.clearcoat = 0.08 + gloss * 0.34;
    hairMat.clearcoatRoughness = 0.42 - gloss * 0.22;
    hairMat.sheen = 0.3 + gloss * 0.52;
    hairMat.envMapIntensity = 1.0 + gloss * 0.85;
    hairSheenUniforms.uHairSheenStrength.value = 0.16 + gloss * 0.44;

    corneaMat.opacity = 0.04 + sparkle * 0.14;
    corneaMat.envMapIntensity = 1.4 + sparkle * 1.9;
    eyeBallMat.clearcoat = 0.55 + sparkle * 0.45;
    tearMeniscusMat.opacity = 0.2 + sparkle * 0.42;
  };

  applyRealismParams(config);

  return {
    root,
    bodyPivot,
    headPivot,
    leftArmPivot: leftArm.armPivot,
    rightArmPivot: rightArm.armPivot,
    leftForearmPivot: leftArm.forearmPivot,
    rightForearmPivot: rightArm.forearmPivot,
    leftLegPivot: legPivots.left || undefined,
    rightLegPivot: legPivots.right || undefined,
    eyePivots,
    mouthUpper,
    mouthLower,
    mouthCavity,
    teethArc,
    eyelids,
    eyebrows,
    accentMeshes,
    deskEqBars,
    floatingProp,
    applyRealismParams,
    dispose: () => {
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      disposables.forEach((d) => d.dispose());
    },
  };
}
