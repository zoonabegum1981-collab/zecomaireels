import * as THREE from 'three';

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((c) => c + c)
          .join('')
      : clean;
  const num = parseInt(full, 16) || 0xd6a484;
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function clampByte(n: number): number {
  return Math.max(0, Math.min(255, Math.round(n)));
}

function seededRand(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Converts a grayscale heightfield canvas into a true tangent-space RGB normal map
 * using a Sobel edge filter for crisp 4K micro-surface shading.
 */
function heightCanvasToNormalCanvas(
  heightCanvas: HTMLCanvasElement,
  strength = 1.6,
  wrap = false
): HTMLCanvasElement {
  const w = heightCanvas.width;
  const h = heightCanvas.height;
  const srcCtx = heightCanvas.getContext('2d')!;
  const src = srcCtx.getImageData(0, 0, w, h).data;

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const outCtx = outCanvas.getContext('2d')!;
  const outImg = outCtx.createImageData(w, h);
  const dst = outImg.data;

  const sample = (x: number, y: number): number => {
    const sx = wrap ? ((x % w) + w) % w : Math.max(0, Math.min(w - 1, x));
    const sy = wrap ? ((y % h) + h) % h : Math.max(0, Math.min(h - 1, y));
    return src[(sy * w + sx) * 4] / 255;
  };

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tl = sample(x - 1, y - 1);
      const t = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const l = sample(x - 1, y);
      const r = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const b = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const dX = (tr + 2 * r + br) - (tl + 2 * l + bl);
      const dY = (bl + 2 * b + br) - (tl + 2 * t + tr);

      let nx = -dX * strength;
      let ny = -dY * strength;
      let nz = 1.0;
      const len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
      nx /= len;
      ny /= len;
      nz /= len;

      const idx = (y * w + x) * 4;
      dst[idx] = clampByte((nx * 0.5 + 0.5) * 255);
      dst[idx + 1] = clampByte((ny * 0.5 + 0.5) * 255);
      dst[idx + 2] = clampByte((nz * 0.5 + 0.5) * 255);
      dst[idx + 3] = 255;
    }
  }

  outCtx.putImageData(outImg, 0, 0);
  return outCanvas;
}

export interface SkinTextureSet {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  aoMap: THREE.CanvasTexture;
  dispose: () => void;
}

/**
 * Generates 2048×2048 albedo + 1024×1024 normal/roughness/AO procedural PBR skin textures
 * with anatomical capillary variation, subsurface warmth, zoned micro-pores, orbital/alar/jaw AO,
 * delicate expression micro-lines, smooth hairline feathering, and crisp groomed stubble follicles.
 */
export function createRealisticSkinTextures(
  baseHex: string,
  hasStubble: boolean,
  maxAnisotropy = 8,
  hairHex = '#181418',
  personaId: 'nova' | 'kai' | 'mina' | 'rex' = 'nova',
  realism: 'stylized' | 'balanced' | 'human' = 'human'
): SkinTextureSet {
  const humanAmt = realism === 'human' ? 1.0 : realism === 'balanced' ? 0.5 : 0.0;
  const colorSize = 2048;
  const size = 1024;
  const [rawR, rawG, rawB] = hexToRgb(baseHex);
  const [hr, hg, hb] = hexToRgb(hairHex);
  // Rich natural subsurface tone balanced for ACES filmic lighting
  const r = clampByte(rawR * (0.94 - humanAmt * 0.03));
  const g = clampByte(rawG * (0.91 - humanAmt * 0.03));
  const b = clampByte(rawB * (0.87 - humanAmt * 0.02));
  const personaSalt = personaId === 'nova' ? 11 : personaId === 'kai' ? 37 : personaId === 'mina' ? 73 : 109;
  const rand = seededRand(rawR * 7 + rawG * 13 + rawB * 29 + personaSalt + (hasStubble ? 99 : 0) + Math.round(humanAmt * 50));

  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = colorSize;
  colorCanvas.height = colorSize;
  const cCtx = colorCanvas.getContext('2d')!;
  cCtx.fillStyle = `rgb(${r},${g},${b})`;
  cCtx.fillRect(0, 0, colorSize, colorSize);

  // Classic facial tonal zones: golden forehead, rosy sunlit mid-face, softly shaded jaw
  const vGrad = cCtx.createLinearGradient(0, 0, 0, colorSize);
  vGrad.addColorStop(0, `rgba(${clampByte(r + 12)},${clampByte(g + 8)},${clampByte(b - 4)},0.18)`);
  vGrad.addColorStop(0.45, `rgba(${clampByte(r + 22)},${clampByte(g - 4)},${clampByte(b - 10)},0.14)`);
  vGrad.addColorStop(0.75, `rgba(${clampByte(r - 7)},${clampByte(g - 9)},${clampByte(b - 6)},0.14)`);
  vGrad.addColorStop(1, `rgba(${clampByte(r - 18)},${clampByte(g - 18)},${clampByte(b - 15)},0.22)`);
  cCtx.fillStyle = vGrad;
  cCtx.fillRect(0, 0, colorSize, colorSize);

  // Equirectangular UV maps 2:1 horizontally — keep ellipses 0.5x wide so zones stay round on the head
  const drawZone = (
    cx: number,
    cy: number,
    rx: number,
    ry: number,
    alpha: number,
    dr: number,
    dg: number,
    db: number
  ) => {
    cCtx.save();
    cCtx.translate(cx, cy);
    cCtx.scale(rx, ry);
    const grad = cCtx.createRadialGradient(0, 0, 0.06, 0, 0, 1);
    grad.addColorStop(0, `rgba(${clampByte(r + dr)},${clampByte(g + dg)},${clampByte(b + db)},${alpha})`);
    grad.addColorStop(1, `rgba(${clampByte(r + dr)},${clampByte(g + dg)},${clampByte(b + db)},0)`);
    cCtx.fillStyle = grad;
    cCtx.beginPath();
    cCtx.arc(0, 0, 1, 0, Math.PI * 2);
    cCtx.fill();
    cCtx.restore();
  };

  const s = colorSize;
  // Natural blood-flow circulation (calmer & photoreal in human mode, lush peach in stylized)
  const rawBlush = personaId === 'mina' ? 0.42 : personaId === 'nova' ? 0.34 : 0.26;
  const blushBoost = rawBlush * (1 - humanAmt * 0.46);
  drawZone(s * 0.444, s * 0.538, s * 0.06, s * 0.062, blushBoost, 62, -20, -24);
  drawZone(s * 0.556, s * 0.538, s * 0.06, s * 0.062, blushBoost, 62, -20, -24);
  drawZone(s * 0.5, s * 0.526, s * 0.04, s * 0.028, blushBoost * 0.72, 58, -16, -20);
  drawZone(s * 0.5, s * 0.534, s * 0.022, s * 0.022, 0.3 - humanAmt * 0.12, 52, -14, -18);
  drawZone(s * 0.365, s * 0.51, s * 0.03, s * 0.056, 0.18 + humanAmt * 0.06, 40, -10, -12);
  drawZone(s * 0.635, s * 0.51, s * 0.03, s * 0.056, 0.18 + humanAmt * 0.06, 40, -10, -12);

  // Subtle anatomical human skin-tone zones: cooler olive-slate temples/jaw/eye-corners vs warm nose/midface
  if (humanAmt > 0.01) {
    // Temples & lateral forehead cool depth
    drawZone(s * 0.39, s * 0.37, s * 0.04, s * 0.065, 0.14 * humanAmt, -14, -10, 4);
    drawZone(s * 0.61, s * 0.37, s * 0.04, s * 0.065, 0.14 * humanAmt, -14, -10, 4);
    // Lower jaw & chin subtle cool-muted beard-zone undertone (male & neutral human realism)
    drawZone(s * 0.5, s * 0.695, s * 0.072, s * 0.088, (personaId === 'mina' ? 0.05 : 0.12) * humanAmt, -14, -10, 2);
    // Soft zygomatic cheekbone contour hollow beneath cheeks
    drawZone(s * 0.422, s * 0.59, s * 0.032, s * 0.052, 0.18 * humanAmt, -28, -26, -24);
    drawZone(s * 0.578, s * 0.59, s * 0.032, s * 0.052, 0.18 * humanAmt, -28, -26, -24);
    // Sub-jawline separation shadow
    drawZone(s * 0.5, s * 0.77, s * 0.12, s * 0.06, 0.28 * humanAmt, -36, -34, -30);
    // Delicate alar nostril wing crease & subtle dark nostril recesses under nose tip
    drawZone(s * 0.483, s * 0.544, s * 0.008, s * 0.014, 0.36 * humanAmt, -46, -42, -38);
    drawZone(s * 0.517, s * 0.544, s * 0.008, s * 0.014, 0.36 * humanAmt, -46, -42, -38);
    drawZone(s * 0.491, s * 0.556, s * 0.0045, s * 0.0055, 0.55 * humanAmt, -86, -80, -76);
    drawZone(s * 0.509, s * 0.556, s * 0.0045, s * 0.0055, 0.55 * humanAmt, -86, -80, -76);
    // Soft philtrum vertical trough & cupid's bow highlight
    drawZone(s * 0.5, s * 0.588, s * 0.005, s * 0.022, 0.14 * humanAmt, -24, -22, -18);
    // Subtle nasolabial smile-line warmth/depth
    for (const side of [-1, 1] as const) {
      cCtx.save();
      cCtx.strokeStyle = `rgba(${clampByte(r - 40)},${clampByte(g - 38)},${clampByte(b - 34)},${0.11 * humanAmt})`;
      cCtx.lineWidth = s * 0.0045;
      cCtx.lineCap = 'round';
      cCtx.beginPath();
      cCtx.moveTo(s * (0.5 + side * 0.019), s * 0.548);
      cCtx.quadraticCurveTo(s * (0.5 + side * 0.033), s * 0.585, s * (0.5 + side * 0.036), s * 0.625);
      cCtx.stroke();
      cCtx.restore();
    }
  }

  // Soft beauty-dish highlights on forehead, nose bridge, cheekbones, cupid's bow, and chin
  drawZone(s * 0.5, s * 0.352, s * 0.056, s * 0.06, 0.22, 26, 20, 16);
  drawZone(s * 0.5, s * 0.482, s * 0.009, s * 0.058, 0.24 + humanAmt * 0.06, 32, 25, 20);
  drawZone(s * 0.5, s * 0.526, s * 0.012, s * 0.016, 0.2, 26, 14, 10);
  drawZone(s * 0.445, s * 0.496, s * 0.026, s * 0.026, 0.18 + humanAmt * 0.05, 26, 18, 14);
  drawZone(s * 0.555, s * 0.496, s * 0.026, s * 0.026, 0.18 + humanAmt * 0.05, 26, 18, 14);
  drawZone(s * 0.5, s * 0.625, s * 0.01, s * 0.012, 0.14, 26, 19, 15);
  drawZone(s * 0.5, s * 0.695, s * 0.02, s * 0.022, 0.15, 22, 16, 12);

  // Soft warm upper-eyelid crease & delicate under-eye depth
  drawZone(s * 0.456, s * 0.452, s * 0.026, s * 0.028, 0.22 + humanAmt * 0.14, -26, -30, -26);
  drawZone(s * 0.544, s * 0.452, s * 0.026, s * 0.028, 0.22 + humanAmt * 0.14, -26, -30, -26);
  drawZone(s * 0.456, s * 0.492, s * 0.022, s * 0.012, 0.1 + humanAmt * 0.09, -22, -24, -18);
  drawZone(s * 0.544, s * 0.492, s * 0.022, s * 0.012, 0.1 + humanAmt * 0.09, -22, -24, -18);
  drawZone(s * 0.5, s * 0.558, s * 0.016, s * 0.012, 0.18 + humanAmt * 0.1, -30, -28, -24);
  drawZone(s * 0.5, s * 0.654, s * 0.022, s * 0.014, 0.14 + humanAmt * 0.12, -26, -24, -20);

  // Delicate warm smile-corner dimple shading
  drawZone(s * 0.464, s * 0.635, s * 0.008, s * 0.016, 0.14 + humanAmt * 0.08, -36, -30, -26);
  drawZone(s * 0.536, s * 0.635, s * 0.008, s * 0.016, 0.14 + humanAmt * 0.08, -36, -30, -26);

  // Temple blend beneath contoured hairline cap
  const hairlineGrad = cCtx.createLinearGradient(0, s * 0.1, 0, s * 0.245);
  hairlineGrad.addColorStop(0, `rgba(${clampByte(hr * 0.9)},${clampByte(hg * 0.9)},${clampByte(hb * 0.9)},0.84)`);
  hairlineGrad.addColorStop(0.58, `rgba(${clampByte(hr)},${clampByte(hg)},${clampByte(hb)},0.22)`);
  hairlineGrad.addColorStop(1, `rgba(${clampByte(hr)},${clampByte(hg)},${clampByte(hb)},0)`);
  cCtx.fillStyle = hairlineGrad;
  cCtx.fillRect(0, 0, s, s * 0.245);

  // Painted fine eyebrow shadow + ultra-crisp individual brow hair strokes underneath 3D brows
  for (const side of [-1, 1] as const) {
    cCtx.save();
    cCtx.strokeStyle = `rgba(${clampByte(hr * 0.72)},${clampByte(hg * 0.7)},${clampByte(hb * 0.68)},${0.18 + humanAmt * 0.08})`;
    cCtx.lineWidth = s * (0.011 - humanAmt * 0.002);
    cCtx.lineCap = 'round';
    cCtx.beginPath();
    cCtx.moveTo(s * (0.5 + side * 0.02), s * 0.402);
    cCtx.quadraticCurveTo(s * (0.5 + side * 0.047), s * 0.39, s * (0.5 + side * 0.072), s * 0.407);
    cCtx.stroke();

    const strokeCount = Math.round(28 + humanAmt * 36);
    for (let bi = 0; bi < strokeCount; bi++) {
      const t = bi / (strokeCount - 1);
      const bx = s * (0.5 + side * (0.02 + t * 0.052));
      const arch = Math.sin(t * Math.PI) * 0.011;
      const by = s * (0.405 - arch + t * 0.002 + (rand() - 0.5) * 0.004);
      const len = s * (0.0045 + rand() * 0.0035);
      cCtx.strokeStyle = `rgba(${clampByte(hr * (0.55 + rand() * 0.35))},${clampByte(hg * (0.55 + rand() * 0.35))},${clampByte(hb * (0.55 + rand() * 0.35))},${0.22 + humanAmt * 0.22})`;
      cCtx.lineWidth = 0.8 + rand() * 0.9;
      cCtx.beginPath();
      cCtx.moveTo(bx, by);
      cCtx.lineTo(bx + side * len * 0.55, by - len * (0.65 - t * 0.55));
      cCtx.stroke();
    }
    cCtx.restore();
  }

  // Organic broadband skin mottling (sub-dermis hemoglobin & melanin variance)
  for (let i = 0; i < 260; i++) {
    const mx = rand() * s;
    const my = s * (0.22 + rand() * 0.64);
    const rad = (12 + rand() * 34) * (s / 1024);
    const warm = rand() > 0.46;
    drawZone(
      mx,
      my,
      rad * 0.62,
      rad,
      0.022 + rand() * 0.02,
      warm ? 20 : -14,
      warm ? -4 : -10,
      warm ? -8 : -2
    );
  }

  // Ultra-fine 4K velvety skin micro-variation (melanin + capillary flecks)
  const grainCount = humanAmt > 0 ? 28000 : 18000;
  for (let i = 0; i < grainCount; i++) {
    const x = rand() * s;
    const y = rand() * s;
    const warm = rand() > 0.48;
    const a = (0.009 + rand() * 0.015) * (1 + humanAmt * 0.25);
    cCtx.fillStyle = warm ? `rgba(255,240,224,${a})` : `rgba(104,56,42,${a})`;
    cCtx.fillRect(x, y, 2, 2);
  }

  // Photographic nose-bridge & cheek freckles (softly scattered & natural in human mode)
  if (personaId === 'nova' || personaId === 'mina' || personaId === 'rex') {
    const count = personaId === 'mina' ? 110 : personaId === 'nova' ? 84 : 38;
    for (let i = 0; i < count; i++) {
      const side = rand() > 0.5 ? 1 : -1;
      const spread = personaId === 'mina' ? 0.068 : 0.056;
      const fx = s * (0.5 + side * (rand() * spread));
      const fy = s * (0.526 + (rand() - 0.5) * 0.046);
      const fr = (0.8 + rand() * (1.8 - humanAmt * 0.45)) * (s / 1024);
      const alpha = (0.08 + rand() * 0.14) * (1 - humanAmt * 0.32);
      cCtx.fillStyle = `rgba(${clampByte(r - 68)},${clampByte(g - 74)},${clampByte(b - 68)},${alpha})`;
      cCtx.beginPath();
      cCtx.arc(fx, fy, fr, 0, Math.PI * 2);
      cCtx.fill();
    }
  }

  // Anatomically zoned 1024×1024 pore & micro-relief heightfield
  const heightCanvas = document.createElement('canvas');
  heightCanvas.width = size;
  heightCanvas.height = size;
  const hCtx = heightCanvas.getContext('2d')!;
  hCtx.fillStyle = '#808080';
  hCtx.fillRect(0, 0, size, size);

  const poreBaseCount = humanAmt > 0 ? 18000 : 9000;
  for (let i = 0; i < poreBaseCount; i++) {
    const u = rand();
    const v = rand();
    const x = u * size;
    const y = v * size;
    // Denser natural pores on T-zone (nose wings, inner cheeks, chin, center forehead)
    const dx = Math.abs(u - 0.5);
    const inTZone =
      (dx < 0.055 && v > 0.3 && v < 0.72) || (dx < 0.095 && v > 0.48 && v < 0.62);
    const amp = inTZone ? 24 + humanAmt * 22 : 12 + humanAmt * 8;
    const val = clampByte(128 - (rand() * 0.65 + 0.15) * amp);
    hCtx.fillStyle = `rgb(${val},${val},${val})`;
    const pSize = inTZone && humanAmt > 0.4 && rand() > 0.6 ? 2 : 1.5;
    hCtx.fillRect(x, y, pSize, pSize);
  }

  // Ultra-subtle organic forehead micro-lines & under-eye creases in human mode
  if (humanAmt > 0.25) {
    hCtx.save();
    for (let li = 0; li < 4; li++) {
      const ly = size * (0.318 + li * 0.017);
      hCtx.strokeStyle = `rgba(98,98,98,${0.18 * humanAmt})`;
      hCtx.lineWidth = 1.1;
      hCtx.beginPath();
      hCtx.moveTo(size * 0.43, ly + 2);
      hCtx.quadraticCurveTo(size * 0.5, ly - 3, size * 0.57, ly + 2);
      hCtx.stroke();
    }
    hCtx.restore();
  }

  // Groomed 5 o'clock shadow stubble follicles for masculine hosts (in albedo + height!)
  if (hasStubble) {
    drawZone(size * 0.5, size * 0.705, size * 0.068, size * 0.095, 0.26, -48, -44, -38);
    drawZone(size * 0.5, size * 0.605, size * 0.032, size * 0.014, 0.2, -44, -40, -34);
    drawZone(size * 0.432, size * 0.642, size * 0.025, size * 0.075, 0.19, -44, -40, -34);
    drawZone(size * 0.568, size * 0.642, size * 0.025, size * 0.075, 0.19, -44, -40, -34);

    for (let i = 0; i < 11000; i++) {
      const ang = rand() * Math.PI * 2;
      const rad = Math.sqrt(rand());
      const dx = Math.cos(ang) * rad * 0.066;
      const dy = Math.sin(ang) * rad * 0.09;
      const x = (0.5 + dx) * s;
      const y = (0.695 + dy) * s;
      if (Math.abs(dx) < 0.028 && dy > -0.075 && dy < -0.045) continue;
      const fade = Math.max(0, 1 - rad * 1.04);
      cCtx.fillStyle = `rgba(24,16,14,${fade * (0.06 + rand() * 0.08)})`;
      cCtx.fillRect(x, y, 1.5, rand() > 0.6 ? 3 : 2);

      const fv = clampByte(128 + fade * 52);
      hCtx.fillStyle = `rgb(${fv},${fv},${fv})`;
      hCtx.fillRect((0.5 + dx) * size, (0.695 + dy) * size, 1, 2);
    }
  }

  // 1024×1024 calibrated roughness map (velvety matte jaw/neck ~0.72, satin human T-zone sheen ~0.32)
  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;
  rCtx.fillStyle = humanAmt > 0 ? '#C2C2C2' : '#B6B6B6';
  rCtx.fillRect(0, 0, size, size);

  const glossZone = (cx: number, cy: number, rx: number, ry: number, alpha: number) => {
    rCtx.save();
    rCtx.translate(cx, cy);
    rCtx.scale(rx, ry);
    const gr = rCtx.createRadialGradient(0, 0, 0.08, 0, 0, 1);
    gr.addColorStop(0, `rgba(68,68,68,${alpha})`);
    gr.addColorStop(1, 'rgba(182,182,182,0)');
    rCtx.fillStyle = gr;
    rCtx.beginPath();
    rCtx.arc(0, 0, 1, 0, Math.PI * 2);
    rCtx.fill();
    rCtx.restore();
  };
  glossZone(size * 0.5, size * 0.355, size * 0.08, size * 0.1, 0.56);
  glossZone(size * 0.5, size * 0.5, size * 0.024, size * 0.06, 0.78);
  glossZone(size * 0.438, size * 0.515, size * 0.042, size * 0.048, 0.46);
  glossZone(size * 0.562, size * 0.515, size * 0.042, size * 0.048, 0.46);
  glossZone(size * 0.5, size * 0.655, size * 0.032, size * 0.038, 0.48);

  // Subtle high-frequency pore roughness breakup so specular highlights sparkle organically
  const rBreakup = humanAmt > 0 ? 22000 : 14000;
  for (let i = 0; i < rBreakup; i++) {
    const x = rand() * size;
    const y = rand() * size;
    const v = clampByte(154 + (rand() - 0.5) * 74);
    rCtx.fillStyle = `rgba(${v},${v},${v},0.18)`;
    rCtx.fillRect(x, y, 2, 2);
  }

  // Anatomical facial Ambient Occlusion map (orbital recesses, under-nose, mouth corners, hairline, sub-jaw)
  const aoCanvas = document.createElement('canvas');
  aoCanvas.width = size;
  aoCanvas.height = size;
  const aoCtx = aoCanvas.getContext('2d')!;
  aoCtx.fillStyle = '#FFFFFF';
  aoCtx.fillRect(0, 0, size, size);
  const drawAo = (cx: number, cy: number, rx: number, ry: number, darkAlpha: number) => {
    aoCtx.save();
    aoCtx.translate(cx, cy);
    aoCtx.scale(rx, ry);
    const gr = aoCtx.createRadialGradient(0, 0, 0.08, 0, 0, 1);
    gr.addColorStop(0, `rgba(0,0,0,${darkAlpha})`);
    gr.addColorStop(1, 'rgba(0,0,0,0)');
    aoCtx.fillStyle = gr;
    aoCtx.beginPath();
    aoCtx.arc(0, 0, 1, 0, Math.PI * 2);
    aoCtx.fill();
    aoCtx.restore();
  };
  const aoBoost = 0.72 + humanAmt * 0.28;
  drawAo(size * 0.456, size * 0.465, size * 0.032, size * 0.038, 0.34 * aoBoost);
  drawAo(size * 0.544, size * 0.465, size * 0.032, size * 0.038, 0.34 * aoBoost);
  drawAo(size * 0.5, size * 0.556, size * 0.022, size * 0.018, 0.36 * aoBoost);
  drawAo(size * 0.5, size * 0.656, size * 0.026, size * 0.016, 0.24 * aoBoost);
  drawAo(size * 0.462, size * 0.635, size * 0.012, size * 0.018, 0.22 * aoBoost);
  drawAo(size * 0.538, size * 0.635, size * 0.012, size * 0.018, 0.22 * aoBoost);
  drawAo(size * 0.5, size * 0.79, size * 0.14, size * 0.08, 0.32 * aoBoost);
  const aoHairGrad = aoCtx.createLinearGradient(0, 0, 0, size * 0.26);
  aoHairGrad.addColorStop(0, `rgba(0,0,0,${0.48 * aoBoost})`);
  aoHairGrad.addColorStop(1, 'rgba(0,0,0,0)');
  aoCtx.fillStyle = aoHairGrad;
  aoCtx.fillRect(0, 0, size, size * 0.26);

  const normalCanvas = heightCanvasToNormalCanvas(
    heightCanvas,
    (hasStubble ? 1.75 : 1.35) + humanAmt * 0.85,
    true
  );

  const map = new THREE.CanvasTexture(colorCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.anisotropy = maxAnisotropy;

  const normalMap = new THREE.CanvasTexture(normalCanvas);
  normalMap.colorSpace = THREE.NoColorSpace;
  normalMap.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(heightCanvas);
  bumpMap.colorSpace = THREE.NoColorSpace;
  bumpMap.anisotropy = maxAnisotropy;

  const aoMap = new THREE.CanvasTexture(aoCanvas);
  aoMap.colorSpace = THREE.NoColorSpace;
  aoMap.anisotropy = maxAnisotropy;

  return {
    map,
    roughnessMap,
    normalMap,
    bumpMap,
    aoMap,
    dispose: () => {
      map.dispose();
      roughnessMap.dispose();
      normalMap.dispose();
      bumpMap.dispose();
      aoMap.dispose();
    },
  };
}

export interface LipTextureSet {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  dispose: () => void;
}

/**
 * Generates high-resolution 512×256 hydrated lip albedo + tangent-space normal map
 * with natural vertical micro-lines so close-ups look lush and organic.
 */
export function createLipTextures(baseHex: string, maxAnisotropy = 8): LipTextureSet {
  const w = 512;
  const h = 256;
  const [r, g, b] = hexToRgb(baseHex);
  const rand = seededRand(r * 17 + g * 31 + b * 43);

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  const hCanvas = document.createElement('canvas');
  hCanvas.width = w;
  hCanvas.height = h;
  const hCtx = hCanvas.getContext('2d')!;
  hCtx.fillStyle = '#808080';
  hCtx.fillRect(0, 0, w, h);

  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, `rgb(${clampByte(r - 6)},${clampByte(g - 8)},${clampByte(b - 7)})`);
  grad.addColorStop(0.42, `rgb(${clampByte(r + 22)},${clampByte(g + 10)},${clampByte(b + 10)})`);
  grad.addColorStop(0.84, `rgb(${clampByte(r + 4)},${clampByte(g - 2)},${clampByte(b - 2)})`);
  grad.addColorStop(1, `rgb(${clampByte(r - 12)},${clampByte(g - 12)},${clampByte(b - 10)})`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  for (let i = 0; i < 110; i++) {
    const x = rand() * w;
    const isCrease = rand() > 0.42;
    ctx.strokeStyle = isCrease
      ? `rgba(${clampByte(r - 22)},${clampByte(g - 20)},${clampByte(b - 20)},${0.09 + rand() * 0.12})`
      : `rgba(${clampByte(r + 36)},${clampByte(g + 22)},${clampByte(b + 20)},${0.08 + rand() * 0.11})`;
    ctx.lineWidth = 0.8 + rand() * 1.4;
    const cxOff = (rand() - 0.5) * 6;
    const endOff = (rand() - 0.5) * 8;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.quadraticCurveTo(x + cxOff, h * 0.5, x + endOff, h);
    ctx.stroke();

    const hv = isCrease ? clampByte(96 + rand() * 20) : clampByte(142 + rand() * 20);
    hCtx.strokeStyle = `rgb(${hv},${hv},${hv})`;
    hCtx.lineWidth = 1.0 + rand() * 1.3;
    hCtx.beginPath();
    hCtx.moveTo(x, 0);
    hCtx.quadraticCurveTo(x + cxOff, h * 0.5, x + endOff, h);
    hCtx.stroke();
  }

  const normalCanvas = heightCanvasToNormalCanvas(hCanvas, 1.5, true);

  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = maxAnisotropy;

  const normalMap = new THREE.CanvasTexture(normalCanvas);
  normalMap.colorSpace = THREE.NoColorSpace;
  normalMap.anisotropy = maxAnisotropy;

  return {
    map,
    normalMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
    },
  };
}

export function createLipTexture(baseHex: string, maxAnisotropy = 8): THREE.CanvasTexture {
  return createLipTextures(baseHex, maxAnisotropy).map;
}

/**
 * Generates a crisp 1024×1024 anatomically proportioned adult human iris + natural
 * sclera texture with faint peripheral vessels, deep limbal ring, layered stroma fibers,
 * golden collarette ring, and rectangular beauty-softbox catchlights.
 */
export function createRealisticEyeTexture(
  irisHex: string,
  maxAnisotropy = 8,
  realism: 'stylized' | 'balanced' | 'human' = 'human'
): THREE.CanvasTexture {
  const humanAmt = realism === 'human' ? 1.0 : realism === 'balanced' ? 0.5 : 0.0;
  const size = 1024;
  const cx = size / 2;
  const cy = size / 2;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const rand = seededRand(4217);

  ctx.fillStyle = humanAmt > 0.5 ? '#EBE7E0' : '#F3F0EB';
  ctx.fillRect(0, 0, size, size);

  const sclGrad = ctx.createRadialGradient(cx, cy, size * 0.11, cx, cy, size * 0.44);
  sclGrad.addColorStop(0, 'rgba(255,253,250,0)');
  sclGrad.addColorStop(0.7, 'rgba(210,190,182,0.28)');
  sclGrad.addColorStop(1, 'rgba(170,136,128,0.48)');
  ctx.fillStyle = sclGrad;
  ctx.fillRect(0, 0, size, size);

  // Fine realistic scleral micro-vessels creeping inward from outer corners
  const vesselCount = Math.round(28 + humanAmt * 18);
  for (let i = 0; i < vesselCount; i++) {
    const side = i % 2 === 0 ? 1 : -1;
    const baseY = cy + (rand() - 0.5) * size * 0.24;
    const startX = cx + side * size * (0.26 + rand() * 0.17);
    const endX = cx + side * size * (0.13 + rand() * 0.06);
    ctx.strokeStyle = `rgba(178,104,102,${0.08 + rand() * (0.09 + humanAmt * 0.05)})`;
    ctx.lineWidth = 0.7 + rand() * 1.1;
    ctx.beginPath();
    ctx.moveTo(startX, baseY);
    ctx.bezierCurveTo(
      (startX + endX) * 0.5,
      baseY + (rand() - 0.5) * 32,
      (startX + endX) * 0.55,
      baseY + (rand() - 0.5) * 24,
      endX,
      baseY + (rand() - 0.5) * 18
    );
    ctx.stroke();
  }

  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(0.5, 1.0);

  const irisR = size * (0.255 - humanAmt * 0.032);
  const [ir, ig, ib] = hexToRgb(irisHex);

  // Deep feathered limbal ring framing the iris
  const limbGrad = ctx.createRadialGradient(0, 0, irisR * 0.82, 0, 0, irisR + 14);
  limbGrad.addColorStop(0, 'rgba(0,0,0,0)');
  limbGrad.addColorStop(0.56, `rgba(${clampByte(ir * 0.09)},${clampByte(ig * 0.09)},${clampByte(ib * 0.12)},0.98)`);
  limbGrad.addColorStop(1, 'rgba(14,12,18,0)');
  ctx.fillStyle = limbGrad;
  ctx.beginPath();
  ctx.arc(0, 0, irisR + 14, 0, Math.PI * 2);
  ctx.fill();

  const iGrad = ctx.createRadialGradient(0, irisR * 0.12, irisR * 0.15, 0, 0, irisR);
  iGrad.addColorStop(0, `rgb(${clampByte(ir * 1.68 + 42)},${clampByte(ig * 1.48 + 32)},${clampByte(ib * 1.2 + 20)})`);
  iGrad.addColorStop(0.4, `rgb(${clampByte(ir * 1.22 + 12)},${clampByte(ig * 1.15 + 8)},${clampByte(ib * 1.1 + 6)})`);
  iGrad.addColorStop(0.76, `rgb(${clampByte(ir * 0.36)},${clampByte(ig * 0.36)},${clampByte(ib * 0.4)})`);
  iGrad.addColorStop(1, `rgb(${clampByte(ir * 0.1)},${clampByte(ig * 0.1)},${clampByte(ib * 0.14)})`);
  ctx.beginPath();
  ctx.arc(0, 0, irisR, 0, Math.PI * 2);
  ctx.fillStyle = iGrad;
  ctx.fill();

  // Layered dark iris crypts for rich close-up organic structure
  const cryptCount = Math.round(48 + humanAmt * 28);
  for (let i = 0; i < cryptCount; i++) {
    const a = rand() * Math.PI * 2;
    const dist = irisR * (0.42 + rand() * 0.38);
    ctx.save();
    ctx.translate(Math.cos(a) * dist, Math.sin(a) * dist);
    ctx.rotate(a);
    ctx.fillStyle = `rgba(${clampByte(ir * 0.14)},${clampByte(ig * 0.12)},${clampByte(ib * 0.14)},${0.22 + rand() * 0.24})`;
    ctx.beginPath();
    ctx.ellipse(0, 0, irisR * (0.05 + rand() * 0.08), irisR * (0.016 + rand() * 0.024), 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // Ultra-crisp luminous radial stroma fibers (high-definition 4K human iris texture)
  const fiberCount = Math.round(420 + humanAmt * 140);
  for (let i = 0; i < fiberCount; i++) {
    const a = (i / fiberCount) * Math.PI * 2 + (rand() - 0.5) * 0.011;
    const bright = rand() > 0.38;
    ctx.strokeStyle = bright
      ? `rgba(${clampByte(ir + 98)},${clampByte(ig + 78)},${clampByte(ib + 54)},${0.22 + rand() * 0.28})`
      : `rgba(${clampByte(ir * 0.16)},${clampByte(ig * 0.14)},${clampByte(ib * 0.16)},${0.24 + rand() * 0.22})`;
    ctx.lineWidth = 0.75 + rand() * 1.45;
    ctx.beginPath();
    ctx.moveTo(Math.cos(a) * irisR * 0.34, Math.sin(a) * irisR * 0.34);
    ctx.quadraticCurveTo(
      Math.cos(a + (rand() - 0.5) * 0.028) * irisR * 0.62,
      Math.sin(a + (rand() - 0.5) * 0.028) * irisR * 0.62,
      Math.cos(a + (rand() - 0.5) * 0.018) * irisR * (0.89 + rand() * 0.09),
      Math.sin(a + (rand() - 0.5) * 0.018) * irisR * (0.89 + rand() * 0.09)
    );
    ctx.stroke();
  }

  // Warm inner golden-amber collarette ring hugging the pupil
  const collGrad = ctx.createRadialGradient(0, 0, irisR * 0.36, 0, 0, irisR * 0.54);
  collGrad.addColorStop(0, 'rgba(0,0,0,0)');
  collGrad.addColorStop(0.5, `rgba(${clampByte(ir * 1.55 + 62)},${clampByte(ig * 1.32 + 40)},${clampByte(ib * 0.85 + 16)},${0.34 + humanAmt * 0.12})`);
  collGrad.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = collGrad;
  ctx.beginPath();
  ctx.arc(0, 0, irisR * 0.54, 0, Math.PI * 2);
  ctx.fill();

  // Subtle anterior-chamber caustic bounce glow in lower iris hemisphere
  const bounceGlow = ctx.createRadialGradient(0, irisR * 0.48, 4, 0, irisR * 0.44, irisR * 0.52);
  bounceGlow.addColorStop(0, `rgba(${clampByte(ir * 1.75 + 56)},${clampByte(ig * 1.65 + 50)},${clampByte(ib * 1.48 + 42)},${0.42 - humanAmt * 0.14})`);
  bounceGlow.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = bounceGlow;
  ctx.beginPath();
  ctx.arc(0, 0, irisR * 0.94, 0, Math.PI * 2);
  ctx.fill();

  const pupilR = irisR * (0.44 - humanAmt * 0.075);
  ctx.beginPath();
  ctx.arc(0, 0, pupilR, 0, Math.PI * 2);
  ctx.fillStyle = '#030407';
  ctx.fill();

  // Studio softbox window catchlight (refined tighter size in human mode)
  const glintScale = 1 - humanAmt * 0.3;
  ctx.save();
  ctx.translate(irisR * 0.27, -irisR * 0.26);
  ctx.rotate(-0.28);
  ctx.fillStyle = 'rgba(255,255,255,0.98)';
  ctx.beginPath();
  ctx.roundRect(
    -irisR * 0.165 * glintScale,
    -irisR * 0.125 * glintScale,
    irisR * 0.33 * glintScale,
    irisR * 0.25 * glintScale,
    irisR * 0.065 * glintScale
  );
  ctx.fill();
  ctx.restore();

  ctx.fillStyle = 'rgba(255,250,242,0.88)';
  ctx.beginPath();
  ctx.arc(-irisR * 0.25, irisR * 0.24, irisR * 0.072 * glintScale, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = 'rgba(255,255,255,0.75)';
  ctx.beginPath();
  ctx.arc(-irisR * 0.1, -irisR * 0.4, irisR * 0.036 * glintScale, 0, Math.PI * 2);
  ctx.fill();

  // Upper eyelid soft ambient shadow across top of iris for natural socket seating
  const lidShadow = ctx.createLinearGradient(0, -irisR * 1.15, 0, -irisR * 0.05);
  lidShadow.addColorStop(0, `rgba(18,12,14,${0.44 + humanAmt * 0.14})`);
  lidShadow.addColorStop(1, 'rgba(18,12,14,0)');
  ctx.fillStyle = lidShadow;
  ctx.beginPath();
  ctx.arc(0, 0, irisR * 1.25, Math.PI, Math.PI * 2);
  ctx.fill();

  ctx.restore();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

export interface HairTextureSet {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  dispose: () => void;
}

export function createHairStrandTextures(baseHex: string, maxAnisotropy = 8): HairTextureSet {
  const w = 2048;
  const h = 1024;
  const normW = 1024;
  const normH = 512;
  const [rawR, rawG, rawB] = hexToRgb(baseHex);
  const r = clampByte(rawR * 0.94);
  const g = clampByte(rawG * 0.92);
  const b = clampByte(rawB * 0.89);
  const rand = seededRand(rawR * 3 + rawG * 19 + rawB * 41);

  const cCanvas = document.createElement('canvas');
  cCanvas.width = w;
  cCanvas.height = h;
  const cCtx = cCanvas.getContext('2d')!;
  cCtx.fillStyle = `rgb(${r},${g},${b})`;
  cCtx.fillRect(0, 0, w, h);

  // Rich root-to-tip melanin gradient & silky studio anisotropic highlight band
  const bandGrad = cCtx.createLinearGradient(0, 0, 0, h);
  bandGrad.addColorStop(0, 'rgba(14,8,5,0.52)');
  bandGrad.addColorStop(0.22, 'rgba(255,222,165,0.1)');
  bandGrad.addColorStop(0.42, 'rgba(255,246,224,0.26)');
  bandGrad.addColorStop(0.56, 'rgba(255,232,190,0.15)');
  bandGrad.addColorStop(0.78, 'rgba(255,212,155,0.1)');
  bandGrad.addColorStop(1, 'rgba(12,6,4,0.34)');
  cCtx.fillStyle = bandGrad;
  cCtx.fillRect(0, 0, w, h);

  const bCanvas = document.createElement('canvas');
  bCanvas.width = normW;
  bCanvas.height = normH;
  const bCtx = bCanvas.getContext('2d')!;
  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, normW, normH);

  const rCanvas = document.createElement('canvas');
  rCanvas.width = normW;
  rCanvas.height = normH;
  const rCtx = rCanvas.getContext('2d')!;
  rCtx.fillStyle = '#6A6A6A';
  rCtx.fillRect(0, 0, normW, normH);

  // 11,000 crisp individual multi-tone hair strands (shadow, body & warm specular fibers)
  for (let i = 0; i < 11000; i++) {
    const x = rand() * w;
    const isHighlight = rand() > 0.78;
    const isDeepShadow = !isHighlight && rand() > 0.6;
    const shift = isHighlight ? 60 + rand() * 54 : isDeepShadow ? -46 - rand() * 28 : (rand() - 0.5) * 44;
    const cp1 = (rand() - 0.5) * 26;
    const cp2 = (rand() - 0.5) * 26;
    cCtx.strokeStyle = isHighlight
      ? `rgba(${clampByte(r + shift * 1.12)},${clampByte(g + shift * 0.9)},${clampByte(b + shift * 0.54)},${0.32 + rand() * 0.4})`
      : `rgba(${clampByte(r + shift)},${clampByte(g + shift * 0.92)},${clampByte(b + shift * 0.85)},${0.38 + rand() * 0.46})`;
    cCtx.lineWidth = isHighlight ? 0.65 + rand() * 1.25 : 0.75 + rand() * 1.75;
    cCtx.beginPath();
    cCtx.moveTo(x, 0);
    cCtx.bezierCurveTo(x + cp1, h * 0.34, x + cp2, h * 0.68, x, h);
    cCtx.stroke();

    if (i % 2 === 0) {
      const nx = (x / w) * normW;
      const bv = clampByte(128 + shift * 2.55);
      bCtx.strokeStyle = `rgb(${bv},${bv},${bv})`;
      bCtx.lineWidth = 0.7 + rand() * 1.2;
      bCtx.beginPath();
      bCtx.moveTo(nx, 0);
      bCtx.bezierCurveTo(nx + cp1 * 0.5, normH * 0.34, nx + cp2 * 0.5, normH * 0.68, nx, normH);
      bCtx.stroke();

      const rv = isHighlight ? clampByte(58 + rand() * 30) : isDeepShadow ? clampByte(142 + rand() * 44) : clampByte(96 + rand() * 36);
      rCtx.strokeStyle = `rgb(${rv},${rv},${rv})`;
      rCtx.lineWidth = 0.9 + rand() * 1.1;
      rCtx.beginPath();
      rCtx.moveTo(nx, 0);
      rCtx.bezierCurveTo(nx + cp1 * 0.5, normH * 0.34, nx + cp2 * 0.5, normH * 0.68, nx, normH);
      rCtx.stroke();
    }
  }

  const normalCanvas = heightCanvasToNormalCanvas(bCanvas, 3.8, true);

  const map = new THREE.CanvasTexture(cCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(2, 1);
  map.anisotropy = maxAnisotropy;

  const normalMap = new THREE.CanvasTexture(normalCanvas);
  normalMap.colorSpace = THREE.NoColorSpace;
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(2, 1);
  normalMap.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(rCanvas);
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(2, 1);
  roughnessMap.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bCanvas);
  bumpMap.colorSpace = THREE.NoColorSpace;
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(2, 1);
  bumpMap.anisotropy = maxAnisotropy;

  return {
    map,
    normalMap,
    roughnessMap,
    bumpMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
      bumpMap.dispose();
    },
  };
}

/**
 * Soft radial bokeh sprite texture for floating atmospheric movie dust/light motes.
 */
export function createBokehParticleTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(size / 2, size / 2, 1, size / 2, size / 2, size / 2);
  grad.addColorStop(0, 'rgba(255,250,240,0.95)');
  grad.addColorStop(0.35, 'rgba(255,235,210,0.45)');
  grad.addColorStop(0.75, 'rgba(220,235,255,0.08)');
  grad.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Volumetric-style radial backlight halo glow behind the presenter for cinematic depth.
 */
export function createHaloGlowTexture(hexColor: string): THREE.CanvasTexture {
  const size = 512;
  const [r, g, b] = hexToRgb(hexColor);
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(size / 2, size / 2, 18, size / 2, size / 2, size / 2);
  grad.addColorStop(0, `rgba(${r},${g},${b},0.65)`);
  grad.addColorStop(0.42, `rgba(${r},${g},${b},0.22)`);
  grad.addColorStop(0.75, `rgba(${r},${g},${b},0.05)`);
  grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export interface FabricTextureSet {
  map: THREE.CanvasTexture;
  normalMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  dispose: () => void;
}

export type FabricPattern = 'twill' | 'knit' | 'denim' | 'leather';

/**
 * High-resolution 512×512 procedural garment & sneaker PBR texture generator
 * with albedo, roughness, and Sobel tangent-space normal map.
 */
export function createFabricWeaveTextures(
  baseHex: string,
  maxAnisotropy = 8,
  pattern: FabricPattern = 'twill'
): FabricTextureSet {
  const size = 512;
  const [r, g, b] = hexToRgb(baseHex);
  const rand = seededRand(r * 11 + g * 23 + b * 37 + pattern.charCodeAt(0) * 17);

  const cCanvas = document.createElement('canvas');
  cCanvas.width = size;
  cCanvas.height = size;
  const cCtx = cCanvas.getContext('2d')!;
  cCtx.fillStyle = `rgb(${r},${g},${b})`;
  cCtx.fillRect(0, 0, size, size);

  const bCanvas = document.createElement('canvas');
  bCanvas.width = size;
  bCanvas.height = size;
  const bCtx = bCanvas.getContext('2d')!;
  bCtx.fillStyle = '#787878';
  bCtx.fillRect(0, 0, size, size);

  const rCanvas = document.createElement('canvas');
  rCanvas.width = size;
  rCanvas.height = size;
  const rCtx = rCanvas.getContext('2d')!;
  rCtx.fillStyle = pattern === 'leather' ? '#686868' : '#CFCFCF';
  rCtx.fillRect(0, 0, size, size);

  if (pattern === 'knit') {
    // Crisp ribbed knit jersey pattern for cuffs, crew socks, and inner tees
    for (let x = 0; x < size; x += 6) {
      const ridge = (x / 6) % 2 === 0;
      const d = ridge ? 10 : -11;
      cCtx.fillStyle = `rgb(${clampByte(r + d)},${clampByte(g + d)},${clampByte(b + d)})`;
      cCtx.fillRect(x, 0, 4, size);
      const bv = ridge ? 182 : 84;
      bCtx.fillStyle = `rgb(${bv},${bv},${bv})`;
      bCtx.fillRect(x, 0, 4, size);
      const rv = ridge ? 210 : 242;
      rCtx.fillStyle = `rgb(${rv},${rv},${rv})`;
      rCtx.fillRect(x, 0, 4, size);
    }
    for (let y = 0; y < size; y += 8) {
      cCtx.fillStyle = 'rgba(0,0,0,0.035)';
      cCtx.fillRect(0, y, size, 2);
      bCtx.fillStyle = 'rgba(90,90,90,0.28)';
      bCtx.fillRect(0, y, size, 2);
    }
  } else if (pattern === 'denim') {
    // Fine diagonal cotton denim weave with subtle cross-slub threads
    for (let y = 0; y < size; y += 3) {
      for (let x = 0; x < size; x += 3) {
        const diag = ((x + y) / 3) % 3 === 0;
        const d = (diag ? 14 : -8) + (rand() - 0.5) * 8;
        cCtx.fillStyle = `rgb(${clampByte(r + d)},${clampByte(g + d)},${clampByte(b + d * 1.15)})`;
        cCtx.fillRect(x, y, 2, 2);
        const bv = clampByte((diag ? 172 : 96) + (rand() - 0.5) * 18);
        bCtx.fillStyle = `rgb(${bv},${bv},${bv})`;
        bCtx.fillRect(x, y, 2, 2);
        const rv = diag ? 194 : 232;
        rCtx.fillStyle = `rgb(${rv},${rv},${rv})`;
        rCtx.fillRect(x, y, 2, 2);
      }
    }
    for (let i = 0; i < 420; i++) {
      const sy = Math.floor(rand() * size);
      const sx = Math.floor(rand() * size);
      const len = 10 + rand() * 34;
      cCtx.fillStyle = `rgba(255,255,255,${0.03 + rand() * 0.04})`;
      cCtx.fillRect(sx, sy, len, 1);
    }
  } else if (pattern === 'leather') {
    // Subtle pebbled sneaker leather micro-grain
    for (let i = 0; i < 6500; i++) {
      const px = rand() * size;
      const py = rand() * size;
      const rad = 1.6 + rand() * 2.4;
      const lift = rand() > 0.45 ? 10 : -12;
      cCtx.fillStyle = `rgba(${clampByte(r + lift)},${clampByte(g + lift)},${clampByte(b + lift)},0.22)`;
      cCtx.beginPath();
      cCtx.arc(px, py, rad, 0, Math.PI * 2);
      cCtx.fill();

      const bv = clampByte(128 + (lift > 0 ? 48 : -44));
      bCtx.fillStyle = `rgba(${bv},${bv},${bv},0.48)`;
      bCtx.beginPath();
      bCtx.arc(px, py, rad, 0, Math.PI * 2);
      bCtx.fill();

      const rv = clampByte(96 + (rand() - 0.5) * 44);
      rCtx.fillStyle = `rgba(${rv},${rv},${rv},0.3)`;
      rCtx.beginPath();
      rCtx.arc(px, py, rad, 0, Math.PI * 2);
      rCtx.fill();
    }
  } else {
    for (let y = 0; y < size; y += 4) {
      for (let x = 0; x < size; x += 4) {
        const diag = ((x + y) / 4) % 2 === 0;
        const d = (diag ? 11 : -9) + (rand() - 0.5) * 4;
        cCtx.fillStyle = `rgb(${clampByte(r + d)},${clampByte(g + d)},${clampByte(b + d)})`;
        cCtx.fillRect(x, y, 3, 2);

        const bv = clampByte((diag ? 162 : 96) + (rand() - 0.5) * 12);
        bCtx.fillStyle = `rgb(${bv},${bv},${bv})`;
        bCtx.fillRect(x, y, 3, 2);

        const rv = diag ? 196 : 228;
        rCtx.fillStyle = `rgb(${rv},${rv},${rv})`;
        rCtx.fillRect(x, y, 3, 2);
      }
    }
  }

  const normalCanvas = heightCanvasToNormalCanvas(
    bCanvas,
    pattern === 'denim' ? 2.1 : pattern === 'knit' ? 2.3 : pattern === 'leather' ? 1.4 : 1.8,
    true
  );

  const map = new THREE.CanvasTexture(cCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(6, 6);
  map.anisotropy = maxAnisotropy;

  const normalMap = new THREE.CanvasTexture(normalCanvas);
  normalMap.colorSpace = THREE.NoColorSpace;
  normalMap.wrapS = THREE.RepeatWrapping;
  normalMap.wrapT = THREE.RepeatWrapping;
  normalMap.repeat.set(6, 6);
  normalMap.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(rCanvas);
  roughnessMap.colorSpace = THREE.NoColorSpace;
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(6, 6);
  roughnessMap.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bCanvas);
  bumpMap.colorSpace = THREE.NoColorSpace;
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.RepeatWrapping;
  bumpMap.repeat.set(6, 6);
  bumpMap.anisotropy = maxAnisotropy;

  return {
    map,
    normalMap,
    roughnessMap,
    bumpMap,
    dispose: () => {
      map.dispose();
      normalMap.dispose();
      roughnessMap.dispose();
      bumpMap.dispose();
    },
  };
}
