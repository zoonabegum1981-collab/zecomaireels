import * as THREE from 'three';
import type { AvatarRig } from './buildAvatarRig';
import type { CharacterAction, WalkDirection } from '../types/studio';

export const CHARACTER_ACTION_OPTIONS: Array<{ id: CharacterAction; label: string }> = [
  { id: 'idle_talk', label: 'Speak & Gesture' },
  { id: 'walk_in', label: 'Walk In' },
  { id: 'walk_across', label: 'Walk Across' },
  { id: 'walk_out', label: 'Walk Out' },
  { id: 'jog', label: 'Jog / Rush' },
  { id: 'wave', label: 'Wave Hello' },
  { id: 'point_explain', label: 'Point & Explain' },
  { id: 'think', label: 'Think & Pace' },
  { id: 'celebrate', label: 'Celebrate' },
  { id: 'work_desk', label: 'Work / Type' },
  { id: 'look_around', label: 'Look Around' },
];

export const WALK_DIRECTION_OPTIONS: Array<{ id: WalkDirection; label: string }> = [
  { id: 'left_to_right', label: 'Left → Right' },
  { id: 'right_to_left', label: 'Right → Left' },
  { id: 'to_camera', label: 'Toward Camera' },
  { id: 'center', label: 'In Place' },
];

/**
 * Infers a realistic 3D character action (locomotion or activity) from
 * English, Hindi, or Hinglish stage directions and dialogue lines.
 */
export function inferActionFromDirection(text: string, sceneIndex = 0): CharacterAction {
  const s = (text || '').toLowerCase();
  if (/(jog|run|sprint|rush|hurry|chase|दौड़|भाग|जल्दी)/.test(s)) return 'jog';
  if (/(walk\s*in|enter|arrive|step\s*in|अंदर|आता|आती|प्रवेश)/.test(s)) return 'walk_in';
  if (/(walk\s*out|exit|leave|depart|जाता|जाती|निकल)/.test(s)) return 'walk_out';
  if (/(walk|stroll|stride|move\s*across|pace|चल|टहल|घूम|कदम)/.test(s)) return 'walk_across';
  if (/(wave|greet|hello|hi |bye|नमस्ते|हाथ हिला|सलाम)/.test(s)) return 'wave';
  if (/(celebrat|cheer|jump|victory|won|success|happy|खुश|जीत|जश्न)/.test(s)) return 'celebrate';
  if (/(type|laptop|computer|desk|work|code|repair|screen|काम|टाइप|कंप्यूटर|स्क्रीन)/.test(s)) return 'work_desk';
  if (/(think|wonder|ponder|puzzle|mystery|doubt|सोच|विचार|संदेह)/.test(s)) return 'think';
  if (/(point|show|reveal|look at|there|दिखा|इशारा|देखो|यहाँ)/.test(s)) return 'point_explain';
  if (/(look\s*around|search|scan|check|around|चारों ओर|खोज|देख रहा|देख रही)/.test(s)) return 'look_around';

  const cycle: CharacterAction[] = [
    'walk_in',
    'point_explain',
    'walk_across',
    'look_around',
    'think',
    'work_desk',
    'wave',
    'celebrate',
  ];
  return cycle[sceneIndex % cycle.length];
}

export function isLocomotionAction(action: CharacterAction): boolean {
  return action === 'walk_in' || action === 'walk_across' || action === 'walk_out' || action === 'jog';
}

export interface ActionPoseParams {
  dt: number;
  elapsed: number;
  sceneProgress: number; // 0..1 within current scene
  action: CharacterAction;
  walkDirection: WalkDirection;
  baseX: number;
  baseZ: number;
  baseYaw: number;
  speaking: boolean;
  lipOpen: number;
  gestureIntensity: number;
  isSong: boolean;
  moodTiltZ: number;
  /** True for secondary co-star listener (keeps subtle range and avoids exaggerated front-exit) */
  isSecondary?: boolean;
}

/**
 * Applies smooth, physically grounded full-body locomotion (walking stride,
 * hip bob, leg swing, arm counter-swing, body turning) and script-driven
 * activities (wave, point, think, work, celebrate, look around) to an AvatarRig.
 * Returns the actor's computed world anchor X/Z so cameras can gently follow.
 */
export function applyCharacterActionPose(
  rig: AvatarRig,
  p: ActionPoseParams
): { targetX: number; targetZ: number } {
  const {
    dt,
    elapsed,
    sceneProgress,
    action,
    walkDirection,
    baseX,
    baseZ,
    baseYaw,
    speaking,
    lipOpen,
    gestureIntensity: g,
    isSong,
    moodTiltZ,
    isSecondary = false,
  } = p;

  const prog = Math.max(0, Math.min(1, sceneProgress));
  const ease = prog * prog * (3 - 2 * prog);
  const sign = walkDirection === 'right_to_left' ? -1 : 1;

  // Compute root translation + facing yaw based on locomotion & direction
  let targetX = baseX;
  let targetZ = baseZ;
  let targetYaw = baseYaw;
  let walkingBlend = 0; // 0 = standing, 1 = walking stride active
  let strideFreq = 5.4;
  let strideAmp = 0.42;
  let torsoLeanX = 0;

  if (action === 'walk_in') {
    const startOffset = isSecondary ? 0.55 : 0.95;
    if (walkDirection === 'to_camera') {
      targetZ = baseZ - (1 - ease) * 0.95;
      targetYaw = baseYaw;
    } else if (walkDirection === 'center') {
      targetZ = baseZ - (1 - ease) * 0.45;
    } else {
      targetX = baseX - sign * (1 - ease) * startOffset;
      targetYaw = THREE.MathUtils.lerp(sign * 0.72, baseYaw, Math.min(1, ease * 1.25));
    }
    walkingBlend = prog < 0.86 ? 1 : Math.max(0, (1 - prog) / 0.14);
    torsoLeanX = 0.06 * walkingBlend;
  } else if (action === 'walk_out') {
    const endOffset = isSecondary ? 0.5 : 0.92;
    if (walkDirection === 'to_camera') {
      targetZ = baseZ + ease * 0.72;
    } else if (walkDirection === 'center') {
      targetZ = baseZ - ease * 0.65;
      targetYaw = THREE.MathUtils.lerp(baseYaw, Math.PI * 0.92, ease);
    } else {
      targetX = baseX + sign * ease * endOffset;
      targetYaw = THREE.MathUtils.lerp(baseYaw, sign * 0.82, Math.min(1, ease * 1.4));
    }
    walkingBlend = prog > 0.1 ? 1 : prog / 0.1;
    torsoLeanX = 0.07 * walkingBlend;
  } else if (action === 'walk_across') {
    const travel = isSecondary ? 0.36 : 0.58;
    if (walkDirection === 'to_camera') {
      targetZ = baseZ - 0.35 + ease * 0.7;
    } else if (walkDirection === 'center') {
      targetX = baseX + Math.sin(elapsed * 0.7) * 0.22;
      targetYaw = baseYaw + Math.cos(elapsed * 0.7) * 0.18;
    } else {
      targetX = baseX + sign * (-travel + ease * travel * 2);
      targetYaw = baseYaw + sign * 0.36;
    }
    walkingBlend = 0.95;
    torsoLeanX = 0.055;
  } else if (action === 'jog') {
    strideFreq = 9.4;
    strideAmp = 0.62;
    walkingBlend = 1;
    torsoLeanX = 0.16;
    if (walkDirection === 'to_camera') {
      targetZ = baseZ - 0.3 + Math.sin(ease * Math.PI) * 0.55;
    } else if (walkDirection !== 'center') {
      const span = isSecondary ? 0.3 : 0.55;
      targetX = baseX + sign * (-span + ease * span * 2);
      targetYaw = baseYaw + sign * 0.44;
    }
  } else if (action === 'think') {
    // Gentle thoughtful pacing sway
    targetX = baseX + Math.sin(elapsed * 0.65) * (isSecondary ? 0.04 : 0.09);
    walkingBlend = Math.abs(Math.cos(elapsed * 0.65)) * 0.18;
    strideFreq = 3.2;
    strideAmp = 0.18;
  }

  const moveDamp = Math.max(4, isLocomotionAction(action) ? 5.2 : 6.0);
  rig.root.position.x = THREE.MathUtils.damp(rig.root.position.x, targetX, moveDamp, dt);
  rig.root.position.z = THREE.MathUtils.damp(rig.root.position.z, targetZ, moveDamp, dt);
  rig.root.rotation.y = THREE.MathUtils.damp(rig.root.rotation.y, targetYaw, 5.2, dt);

  // Full articulated stride cycle for hips/legs + vertical double-frequency bob
  const gaitPhase = elapsed * strideFreq + (isSecondary ? 1.4 : 0);
  const legSwing = Math.sin(gaitPhase) * strideAmp * walkingBlend;
  const gaitBob = Math.abs(Math.sin(gaitPhase)) * (action === 'jog' ? 0.044 : 0.022) * walkingBlend;
  const celebrateBob = action === 'celebrate' ? Math.abs(Math.sin(elapsed * 6.2)) * 0.036 : 0;
  const breathBob = Math.sin(elapsed * (isSong && speaking ? 4.4 : 2.1)) * (isSong && speaking ? 0.014 : 0.007);

  if (rig.leftLegPivot && rig.rightLegPivot) {
    rig.leftLegPivot.rotation.x = THREE.MathUtils.damp(rig.leftLegPivot.rotation.x, legSwing, 12, dt);
    rig.rightLegPivot.rotation.x = THREE.MathUtils.damp(rig.rightLegPivot.rotation.x, -legSwing, 12, dt);
    // Subtle knee/foot out-roll for natural human stride feel
    rig.leftLegPivot.rotation.z = THREE.MathUtils.damp(rig.leftLegPivot.rotation.z, walkingBlend * 0.018, 10, dt);
    rig.rightLegPivot.rotation.z = THREE.MathUtils.damp(rig.rightLegPivot.rotation.z, -walkingBlend * 0.018, 10, dt);
  }

  // Torso bob, lean, and organic counter-twist during walking
  rig.bodyPivot.position.y = THREE.MathUtils.damp(
    rig.bodyPivot.position.y,
    0.62 + breathBob + gaitBob + celebrateBob,
    12,
    dt
  );
  rig.bodyPivot.rotation.x = THREE.MathUtils.damp(
    rig.bodyPivot.rotation.x,
    torsoLeanX + (action === 'work_desk' ? 0.14 : 0) + (action === 'look_around' ? -0.02 : 0),
    8,
    dt
  );
  rig.bodyPivot.rotation.y = THREE.MathUtils.damp(
    rig.bodyPivot.rotation.y,
    (walkingBlend > 0.1
      ? -Math.sin(gaitPhase) * 0.095 * walkingBlend
      : action === 'look_around'
        ? Math.sin(elapsed * 1.35) * 0.28
        : Math.sin(elapsed * (isSong && speaking ? 1.65 : 0.65)) *
          (isSong && speaking ? 0.055 : 0.032) *
          (speaking ? g : 0.45)),
    7,
    dt
  );

  // Script-driven arm, forearm & head choreography
  const gestureWave = speaking ? Math.sin(elapsed * 3.2) * 0.18 * g : Math.sin(elapsed * 1.15) * 0.02;
  let lArmX = speaking ? -0.24 - gestureWave * 0.8 : 0.06;
  let rArmX = speaking ? -0.3 + gestureWave * 0.85 : -0.04;
  let lArmZ = 0.06;
  let rArmZ = -0.06;
  let lForeX = speaking ? -0.44 - lipOpen * 0.24 * g : -0.18;
  let rForeX = speaking ? -0.5 + Math.cos(elapsed * 2.7) * 0.22 * g : -0.18;
  let headX = speaking
    ? Math.sin(elapsed * (isSong ? 4.8 : 3.8)) * (isSong ? 0.07 : 0.046) * g - lipOpen * 0.034
    : Math.sin(elapsed * 1.1) * 0.015;
  let headY = speaking
    ? Math.sin(elapsed * (isSong ? 2.1 : 1.7)) * (isSong ? 0.11 : 0.088) * g
    : Math.sin(elapsed * 0.6) * 0.04;
  let headZ = moodTiltZ + (speaking ? Math.cos(elapsed * 2.2) * 0.035 * g : Math.sin(elapsed * 0.5) * 0.015);

  if (walkingBlend > 0.25) {
    // Natural opposite-phase arm swing while walking/jogging
    const armAmp = action === 'jog' ? 0.72 : 0.48;
    const armSwing = Math.sin(gaitPhase) * armAmp * walkingBlend;
    lArmX = -armSwing;
    rArmX = speaking ? -0.22 + armSwing * 0.55 : armSwing;
    lForeX = action === 'jog' ? -1.18 : -0.32 - Math.max(0, -armSwing) * 0.35;
    rForeX = action === 'jog' ? -1.18 : speaking ? -0.52 - lipOpen * 0.2 : -0.32 - Math.max(0, armSwing) * 0.35;
    headY = speaking ? headY * 0.65 : Math.sin(elapsed * 0.9) * 0.07;
  } else if (action === 'wave') {
    rArmX = -2.35;
    rArmZ = -0.32 + Math.sin(elapsed * 8.2) * 0.22;
    rForeX = -0.28 + Math.sin(elapsed * 8.2 + 0.6) * 0.26;
    lArmX = 0.08;
    lForeX = -0.18;
    headZ = -0.09;
    headY = Math.sin(elapsed * 1.6) * 0.06;
  } else if (action === 'point_explain') {
    rArmX = -1.15 + Math.sin(elapsed * 2.8) * 0.09;
    rArmZ = -0.22 + Math.sin(elapsed * 1.6) * 0.08;
    rForeX = -0.22 + Math.cos(elapsed * 3.1) * 0.1;
    lArmX = speaking ? -0.36 - gestureWave * 0.5 : -0.18;
    lForeX = -0.55;
    headY = -0.08 + Math.sin(elapsed * 1.2) * 0.06;
  } else if (action === 'think') {
    rArmX = -1.05;
    rArmZ = 0.12;
    rForeX = -1.42 + Math.sin(elapsed * 1.8) * 0.08;
    lArmX = -0.45;
    lArmZ = -0.18;
    lForeX = -0.95;
    headX = 0.09 + Math.sin(elapsed * 1.1) * 0.03;
    headZ = 0.11;
    headY = Math.sin(elapsed * 0.75) * 0.12;
  } else if (action === 'celebrate') {
    const cheer = Math.sin(elapsed * 6.2) * 0.18;
    lArmX = -2.55 + cheer;
    rArmX = -2.55 - cheer;
    lArmZ = 0.28;
    rArmZ = -0.28;
    lForeX = -0.25;
    rForeX = -0.25;
    headX = -0.12 + Math.sin(elapsed * 6.2) * 0.06;
    headY = Math.sin(elapsed * 2.8) * 0.12;
  } else if (action === 'work_desk') {
    lArmX = -0.78;
    rArmX = -0.78;
    lForeX = -0.82 + Math.sin(elapsed * 11.5) * 0.08;
    rForeX = -0.82 + Math.cos(elapsed * 10.2) * 0.08;
    headX = 0.2 + Math.sin(elapsed * 2.0) * 0.035;
    headY = Math.sin(elapsed * 1.1) * 0.09;
  } else if (action === 'look_around') {
    lArmX = -0.12;
    rArmX = -0.16;
    lForeX = -0.42;
    rForeX = -0.48;
    headY = Math.sin(elapsed * 1.35) * 0.42;
    headX = Math.cos(elapsed * 0.9) * 0.06;
  }

  rig.leftArmPivot.rotation.x = THREE.MathUtils.damp(rig.leftArmPivot.rotation.x, lArmX, 8, dt);
  rig.rightArmPivot.rotation.x = THREE.MathUtils.damp(rig.rightArmPivot.rotation.x, rArmX, 8, dt);
  rig.leftArmPivot.rotation.z = THREE.MathUtils.damp(rig.leftArmPivot.rotation.z, lArmZ, 8, dt);
  rig.rightArmPivot.rotation.z = THREE.MathUtils.damp(rig.rightArmPivot.rotation.z, rArmZ, 8, dt);
  rig.leftForearmPivot.rotation.x = THREE.MathUtils.damp(rig.leftForearmPivot.rotation.x, lForeX, 9, dt);
  rig.rightForearmPivot.rotation.x = THREE.MathUtils.damp(rig.rightForearmPivot.rotation.x, rForeX, 9, dt);

  rig.headPivot.rotation.x = THREE.MathUtils.damp(rig.headPivot.rotation.x, headX, 8, dt);
  rig.headPivot.rotation.y = THREE.MathUtils.damp(rig.headPivot.rotation.y, headY, 6, dt);
  rig.headPivot.rotation.z = THREE.MathUtils.damp(rig.headPivot.rotation.z, headZ, 6, dt);

  return { targetX, targetZ };
}
