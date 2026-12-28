import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export interface ExternalAvatarInfo {
  fileName: string;
  meshCount: number;
  morphTargetCount: number;
  hasLipSync: boolean;
  hasBlink: boolean;
  hasBones: boolean;
  animationCount: number;
}

export interface ExternalAvatarRig {
  root: THREE.Group;
  modelRoot: THREE.Group;
  info: ExternalAvatarInfo;
  setFacingFlip: (flip: boolean) => void;
  update: (params: {
    dt: number;
    elapsed: number;
    speaking: boolean;
    lipOpen: number;
    blinkWeight: number;
    gestureIntensity: number;
    isSong: boolean;
  }) => void;
  dispose: () => void;
}

interface MorphBinding {
  influences: number[];
  index: number;
  weight: number;
}

interface BoneRest {
  bone: THREE.Object3D;
  rx: number;
  ry: number;
  rz: number;
}

const LIP_PATTERNS: Array<{ re: RegExp; weight: number }> = [
  { re: /^jawopen$/i, weight: 0.72 },
  { re: /mouthopen/i, weight: 0.82 },
  { re: /viseme_aa/i, weight: 0.92 },
  { re: /^aa$/i, weight: 0.9 },
  { re: /vrc\.v_aa/i, weight: 0.92 },
  { re: /fcl_mth_a/i, weight: 0.9 },
  { re: /mouthfunnel/i, weight: 0.35 },
  { re: /viseme_o$/i, weight: 0.45 },
];

const SMILE_PATTERNS: RegExp[] = [
  /mouthsmile(left|right)?$/i,
  /^smile$/i,
  /^joy$/i,
  /fcl_mth_joy/i,
  /vrc\.v_happy/i,
];

const BLINK_PATTERNS: RegExp[] = [
  /eyeblink(left|right)$/i,
  /^blink(_l|_r|left|right)?$/i,
  /eyeclose/i,
  /fcl_eye_close/i,
];

function normalizeBoneName(name: string): string {
  return name.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function findBone(root: THREE.Object3D, candidates: RegExp[]): BoneRest | null {
  let matched: THREE.Object3D | null = null;
  root.traverse((obj) => {
    if (matched) return;
    const isBoneLike = (obj as THREE.Bone).isBone || /bone|head|neck|spine|arm|hips/i.test(obj.name);
    if (!isBoneLike) return;
    const clean = normalizeBoneName(obj.name);
    if (candidates.some((re) => re.test(clean))) {
      matched = obj;
    }
  });
  if (!matched) return null;
  const bone = matched as THREE.Object3D;
  return { bone, rx: bone.rotation.x, ry: bone.rotation.y, rz: bone.rotation.z };
}

function disposeMaterialTextures(mat: THREE.Material) {
  const std = mat as THREE.MeshStandardMaterial;
  const texKeys: Array<keyof THREE.MeshStandardMaterial> = [
    'map',
    'normalMap',
    'roughnessMap',
    'metalnessMap',
    'emissiveMap',
    'aoMap',
    'alphaMap',
    'bumpMap',
    'lightMap',
  ];
  const seen = new Set<THREE.Texture>();
  for (const key of texKeys) {
    const val = std[key];
    if (val && typeof val === 'object' && 'isTexture' in val && (val as THREE.Texture).isTexture) {
      const tex = val as THREE.Texture;
      if (!seen.has(tex)) {
        seen.add(tex);
        tex.dispose();
      }
    }
  }
}

/**
 * Loads a user-supplied photorealistic or stylized .glb / .gltf / .vrm 3D character
 * model purely client-side via GLTFLoader, auto-scales to 1.54m studio height, grounds
 * feet firmly at y = 0.0, upgrades texture anisotropy for 4K clarity, and auto-binds
 * ARKit/Oculus/VRM morph targets + humanoid bones for live lip-sync, blinking, and gestures.
 */
export async function loadExternalAvatarFromFile(
  file: File,
  maxAnisotropy = 8
): Promise<ExternalAvatarRig> {
  const objectUrl = URL.createObjectURL(file);
  const loader = new GLTFLoader();

  try {
    const gltf = await loader.loadAsync(objectUrl);
    const root = new THREE.Group();
    const modelRoot = new THREE.Group();
    const sceneObj = gltf.scene;

    // Auto-scale & ground model cleanly at y = 0.0 with target height 1.54m
    sceneObj.updateMatrixWorld(true);
    const rawBox = new THREE.Box3().setFromObject(sceneObj);
    const rawSize = new THREE.Vector3();
    const rawCenter = new THREE.Vector3();
    rawBox.getSize(rawSize);
    rawBox.getCenter(rawCenter);

    const safeHeight = rawSize.y > 0.01 ? rawSize.y : 1.7;
    const scaleFactor = 1.54 / safeHeight;
    sceneObj.scale.multiplyScalar(scaleFactor);
    sceneObj.position.set(
      -rawCenter.x * scaleFactor,
      -rawBox.min.y * scaleFactor,
      -rawCenter.z * scaleFactor
    );
    modelRoot.add(sceneObj);
    root.add(modelRoot);

    const lipBindings: MorphBinding[] = [];
    const smileBindings: MorphBinding[] = [];
    const blinkBindings: MorphBinding[] = [];
    let meshCount = 0;
    let morphTargetCount = 0;

    sceneObj.traverse((node) => {
      if ((node as THREE.Mesh).isMesh) {
        const mesh = node as THREE.Mesh;
        meshCount += 1;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.frustumCulled = false;

        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        mats.forEach((m) => {
          if (!m) return;
          const std = m as THREE.MeshStandardMaterial;
          if (std.map) {
            std.map.anisotropy = maxAnisotropy;
            std.map.colorSpace = THREE.SRGBColorSpace;
          }
          if (std.normalMap) std.normalMap.anisotropy = maxAnisotropy;
          if (std.roughnessMap) std.roughnessMap.anisotropy = maxAnisotropy;
          if ('envMapIntensity' in std && typeof std.envMapIntensity === 'number') {
            std.envMapIntensity = Math.max(std.envMapIntensity, 0.95);
          }
          std.needsUpdate = true;
        });

        const dict = mesh.morphTargetDictionary;
        const influences = mesh.morphTargetInfluences;
        if (dict && influences) {
          for (const [targetName, idx] of Object.entries(dict)) {
            morphTargetCount += 1;
            for (const rule of LIP_PATTERNS) {
              if (rule.re.test(targetName)) {
                lipBindings.push({ influences, index: idx, weight: rule.weight });
                break;
              }
            }
            if (SMILE_PATTERNS.some((re) => re.test(targetName))) {
              smileBindings.push({ influences, index: idx, weight: 0.22 });
            }
            if (BLINK_PATTERNS.some((re) => re.test(targetName))) {
              blinkBindings.push({ influences, index: idx, weight: 1.0 });
            }
          }
        }
      }
    });

    // Bind humanoid skeleton bones for breathing, talking nods & gesturing
    const spine = findBone(sceneObj, [/spine2$/, /spine1$/, /upperchest$/, /chest$/, /spine$/]);
    const neck = findBone(sceneObj, [/neck$/]);
    const head = findBone(sceneObj, [/head$/]);
    const leftArm = findBone(sceneObj, [/leftupperarm$/, /leftarm$/, /upperarml$/]);
    const rightArm = findBone(sceneObj, [/rightupperarm$/, /rightarm$/, /upperarmr$/]);
    const leftForeArm = findBone(sceneObj, [/leftlowerarm$/, /leftforearm$/, /lowerarml$/]);
    const rightForeArm = findBone(sceneObj, [/rightlowerarm$/, /rightforearm$/, /lowerarmr$/]);

    const hasBones = Boolean(head || spine || leftArm || rightArm);

    let mixer: THREE.AnimationMixer | null = null;
    if (gltf.animations && gltf.animations.length > 0) {
      mixer = new THREE.AnimationMixer(sceneObj);
      const idleClip =
        gltf.animations.find((c) => /idle|breathe|talk|stand/i.test(c.name)) || gltf.animations[0];
      if (idleClip) {
        mixer.clipAction(idleClip).play();
      }
    }

    const info: ExternalAvatarInfo = {
      fileName: file.name,
      meshCount,
      morphTargetCount,
      hasLipSync: lipBindings.length > 0,
      hasBlink: blinkBindings.length > 0,
      hasBones,
      animationCount: gltf.animations?.length || 0,
    };

    let facingFlip = false;
    const setFacingFlip = (flip: boolean) => {
      facingFlip = flip;
      modelRoot.rotation.y = facingFlip ? Math.PI : 0;
    };

    const update: ExternalAvatarRig['update'] = ({
      dt,
      elapsed,
      speaking,
      lipOpen,
      blinkWeight,
      gestureIntensity,
      isSong,
    }) => {
      if (mixer) {
        mixer.update(dt);
      }

      // Morph target lip-sync, warm subtle smile, and natural blink
      for (const b of lipBindings) {
        const target = Math.min(1, lipOpen * b.weight);
        b.influences[b.index] = THREE.MathUtils.damp(b.influences[b.index] || 0, target, 18, dt);
      }
      for (const b of smileBindings) {
        const target = speaking ? 0.16 + lipOpen * 0.12 : 0.24;
        b.influences[b.index] = THREE.MathUtils.damp(b.influences[b.index] || 0, target, 8, dt);
      }
      for (const b of blinkBindings) {
        b.influences[b.index] = blinkWeight;
      }

      const g = gestureIntensity;
      // Gentle breathing + talking sway (fallback on modelRoot when no embedded bones/clips exist)
      if (!mixer) {
        if (spine) {
          const sway = Math.sin(elapsed * (isSong && speaking ? 2.4 : 0.9)) * (speaking ? 0.035 * g : 0.015);
          const breathe = Math.sin(elapsed * 2.0) * 0.012;
          spine.bone.rotation.x = THREE.MathUtils.damp(spine.bone.rotation.x, spine.rx + breathe, 6, dt);
          spine.bone.rotation.y = THREE.MathUtils.damp(spine.bone.rotation.y, spine.ry + sway, 6, dt);
        } else {
          modelRoot.position.y = Math.sin(elapsed * (isSong && speaking ? 4.2 : 2.0)) * (speaking ? 0.01 : 0.004);
          modelRoot.rotation.y =
            (facingFlip ? Math.PI : 0) +
            Math.sin(elapsed * 0.7) * (speaking ? 0.045 * g : 0.018);
        }

        if (head) {
          const nodX = speaking
            ? Math.sin(elapsed * (isSong ? 4.5 : 3.6)) * 0.055 * g - lipOpen * 0.035
            : Math.sin(elapsed * 1.1) * 0.015;
          const turnY = speaking
            ? Math.sin(elapsed * 1.65) * 0.09 * g
            : Math.sin(elapsed * 0.55) * 0.035;
          const tiltZ = speaking ? Math.cos(elapsed * 2.3) * 0.04 * g : Math.sin(elapsed * 0.48) * 0.015;
          head.bone.rotation.x = THREE.MathUtils.damp(head.bone.rotation.x, head.rx + nodX, 8, dt);
          head.bone.rotation.y = THREE.MathUtils.damp(head.bone.rotation.y, head.ry + turnY, 6, dt);
          head.bone.rotation.z = THREE.MathUtils.damp(head.bone.rotation.z, head.rz + tiltZ, 6, dt);
        }

        if (neck) {
          neck.bone.rotation.y = THREE.MathUtils.damp(
            neck.bone.rotation.y,
            neck.ry + (speaking ? Math.sin(elapsed * 1.2) * 0.035 * g : 0.0),
            5,
            dt
          );
        }

        if (leftArm && rightArm && speaking) {
          const wave = Math.sin(elapsed * 3.0) * 0.14 * g;
          leftArm.bone.rotation.x = THREE.MathUtils.damp(leftArm.bone.rotation.x, leftArm.rx - 0.18 - wave, 6, dt);
          rightArm.bone.rotation.x = THREE.MathUtils.damp(rightArm.bone.rotation.x, rightArm.rx - 0.18 + wave, 6, dt);
        } else if (leftArm && rightArm) {
          leftArm.bone.rotation.x = THREE.MathUtils.damp(leftArm.bone.rotation.x, leftArm.rx, 5, dt);
          rightArm.bone.rotation.x = THREE.MathUtils.damp(rightArm.bone.rotation.x, rightArm.rx, 5, dt);
        }

        if (leftForeArm && rightForeArm && speaking) {
          leftForeArm.bone.rotation.x = THREE.MathUtils.damp(
            leftForeArm.bone.rotation.x,
            leftForeArm.rx - 0.24 - lipOpen * 0.2 * g,
            7,
            dt
          );
          rightForeArm.bone.rotation.x = THREE.MathUtils.damp(
            rightForeArm.bone.rotation.x,
            rightForeArm.rx - 0.26 + Math.cos(elapsed * 2.5) * 0.16 * g,
            7,
            dt
          );
        } else if (leftForeArm && rightForeArm) {
          leftForeArm.bone.rotation.x = THREE.MathUtils.damp(leftForeArm.bone.rotation.x, leftForeArm.rx, 5, dt);
          rightForeArm.bone.rotation.x = THREE.MathUtils.damp(rightForeArm.bone.rotation.x, rightForeArm.rx, 5, dt);
        }
      }
    };

    const dispose = () => {
      if (mixer) {
        mixer.stopAllAction();
        mixer.uncacheRoot(sceneObj);
      }
      sceneObj.traverse((node) => {
        if ((node as THREE.Mesh).isMesh) {
          const mesh = node as THREE.Mesh;
          mesh.geometry?.dispose();
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          mats.forEach((m) => {
            if (m) {
              disposeMaterialTextures(m);
              m.dispose();
            }
          });
        }
      });
    };

    return { root, modelRoot, info, setFacingFlip, update, dispose };
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}
