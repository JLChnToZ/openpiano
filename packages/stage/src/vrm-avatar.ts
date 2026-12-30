import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm'
import { Group, Matrix4, Object3D, Quaternion, Vector3 } from 'three'
import type { Angle, HandPose, Performer } from '@openpiano/motion'

/** Reference dimensions of OpenPiano's stage rig in millimetres. */
export const STAGE_SHOULDER_WIDTH_MM = 334
export const STAGE_SHOULDER_Y_MM = 266
export const STAGE_SHOULDER_Z_MM = 394
export const STAGE_FOREARM_MM = 266
export const STAGE_HAND_LENGTH_MM = 171
/** Minimum total arm reach (upper + forearm) in mm so avatars comfortably reach the keys. */
export const STAGE_MIN_ARM_REACH_MM = 560
/** Distance (mm) below which `auto` mode hides the head/hair from the camera. */
export const AUTO_HIDE_HEAD_DIST_MM = 420

/** Clamp bounds for VRM scale (millimetres per VRM metre). */
const MIN_SCALE = 500
const MAX_SCALE = 1800

/** Target world-X pitch angles (radians) for the seated leg pose. */
const SEATED_UPPER_LEG_PITCH = 1.45
const SEATED_LOWER_LEG_PITCH = -1.5
const SEATED_FOOT_PITCH = 0.05

const V = (x = 0, y = 0, z = 0) => new Vector3(x, y, z)
const Q = () => new Quaternion()

export type AvatarBodyMode = 'auto' | 'full' | 'arms'

export interface AvatarOffset {
  y: number
  z: number
}

export interface VrmDimensions {
  shoulderWidth: number
  forearmLength: number
  upperArmLength: number
  handLength: number
}

/**
 * Compute a uniform scale factor (stage mm per VRM metre) that aligns the avatar's
 * arm and hand proportions to OpenPiano's keyboard rig.
 */
export function computeVrmFitScale(dims: VrmDimensions): number {
  const candidates: Array<{ value: number; weight: number }> = []
  if (dims.shoulderWidth > 0.05) {
    candidates.push({ value: STAGE_SHOULDER_WIDTH_MM / dims.shoulderWidth, weight: 0.35 })
  }
  if (dims.forearmLength > 0.05) {
    candidates.push({ value: STAGE_FOREARM_MM / dims.forearmLength, weight: 0.45 })
  }
  if (dims.handLength > 0.03) {
    candidates.push({ value: STAGE_HAND_LENGTH_MM / dims.handLength, weight: 0.2 })
  }
  if (!candidates.length) return 1000
  let sum = 0
  let weight = 0
  for (const c of candidates) {
    sum += c.value * c.weight
    weight += c.weight
  }
  let scale = sum / weight
  const totalReach = dims.upperArmLength + dims.forearmLength
  if (totalReach > 0.1) {
    scale = Math.max(scale, STAGE_MIN_ARM_REACH_MM / totalReach)
  }
  return Math.max(MIN_SCALE, Math.min(MAX_SCALE, scale))
}

/**
 * Decide whether the avatar's head/hair should be hidden for the current camera angle and distance.
 */
export function shouldHideHeadForCamera(
  mode: AvatarBodyMode,
  angle: Angle,
  cameraToHeadDistMm: number,
): boolean {
  if (mode === 'full') return false
  if (mode === 'arms') return true
  return angle === 'pov' || cameraToHeadDistMm < AUTO_HIDE_HEAD_DIST_MM
}

/**
 * Compute a clamped wrist offset vector (in mm) that shifts actual fingertip positions
 * onto the target key contact points, weighted by finger contact strength (`0..1` or boolean).
 */
export function computeContactOffset(
  targetTips: readonly Vector3[],
  actualTips: readonly Vector3[],
  weights: readonly (boolean | number)[],
  out: Vector3,
  maxOffsetMm = 90,
): Vector3 {
  out.set(0, 0, 0)
  let weight = 0
  let maxW = 0
  for (let i = 0; i < targetTips.length && i < actualTips.length; i++) {
    const raw = weights[i]
    const w = typeof raw === 'number' ? Math.max(0, Math.min(1, raw)) : raw ? 1 : 0
    if (w <= 0) continue
    out.x += (targetTips[i].x - actualTips[i].x) * w
    out.y += (targetTips[i].y - actualTips[i].y) * w
    out.z += (targetTips[i].z - actualTips[i].z) * w
    weight += w
    if (w > maxW) maxW = w
  }
  if (weight > 0) {
    out.divideScalar(weight)
    // Scale the whole offset by the strongest active contact weight so approach/release fades smoothly.
    out.multiplyScalar(maxW)
  }
  const len = out.length()
  if (len > maxOffsetMm && len > 1e-6) out.multiplyScalar(maxOffsetMm / len)
  return out
}

/** Maximum wrist shift (mm) allowed when snapping VRM fingertips onto target key contacts. */
const MAX_CONTACT_OFFSET_MM = 65

function smooth01(x: number): number {
  const t = Math.max(0, Math.min(1, x))
  return t * t * (3 - 2 * t)
}

/**
 * Smooth per-finger contact weights (`0..1`) without lagging a stale 3D wrist offset vector
 * across chord changes or fast hand jumps.
 */
export function smoothContactWeights(
  prev: number[],
  raw: readonly number[],
  dt: number,
  snap: boolean,
): void {
  const alpha = snap || dt <= 0 ? 1 : 1 - Math.exp(-Math.min(0.05, dt) * 22)
  for (let i = 0; i < prev.length && i < raw.length; i++) {
    prev[i] = alpha >= 1 ? raw[i] : prev[i] + (raw[i] - prev[i]) * alpha
  }
}

/**
 * Smoothly nudge withdrawn/resting wrists outward beside the thighs and keep elbows
 * relaxed outside the ribs instead of hovering above the thighs or shooting behind the back.
 * Normal playing poses are left untouched.
 */
export function adjustRestWristAndElbow(
  wrist: Vector3,
  elbow: Vector3,
  side: -1 | 1,
  lapY = -135,
): void {
  const pullBack = smooth01((wrist.z - 220) / 135)
  const drop = smooth01((10 - wrist.y) / 96)
  const w = Math.max(pullBack, drop)
  if (w <= 0) return

  const targetX = side * 235
  const targetY = Math.min(wrist.y, lapY - 25)
  const targetZ = Math.min(wrist.z, 265)
  wrist.x += (targetX - wrist.x) * w
  wrist.y += (targetY - wrist.y) * w
  wrist.z += (targetZ - wrist.z) * w

  const elbowTargetX = side * Math.max(Math.abs(elbow.x), 270)
  const elbowTargetY = Math.min(elbow.y, lapY + 120)
  const elbowTargetZ = Math.min(elbow.z, 380)
  elbow.x += (elbowTargetX - elbow.x) * w
  elbow.y += (elbowTargetY - elbow.y) * w
  elbow.z += (elbowTargetZ - elbow.z) * w
}

export interface SpringBonePhysicsTarget {
  joints: Iterable<{
    settings: { stiffness: number; gravityPower: number; hitRadius: number }
    colliderGroups?: Iterable<{ colliders: Iterable<{ shape: object }> }>
  }>
  colliders?: Iterable<{ shape: object }>
}

/**
 * Scale spring bone force and collision parameters by `scale` to match a uniformly scaled
 * VRM scene (e.g. ~1000 mm/m), while leaving dimensionless `dragForce` and angle limits intact.
 */
export function scaleSpringBonePhysics(manager: SpringBonePhysicsTarget, scale: number): void {
  const scaledShapes = new Set<object>()
  const scaleShape = (shape: object) => {
    if (scaledShapes.has(shape)) return
    scaledShapes.add(shape)
    if ('radius' in shape && typeof shape.radius === 'number') {
      shape.radius *= scale
    }
  }

  for (const joint of manager.joints) {
    joint.settings.stiffness *= scale
    joint.settings.gravityPower *= scale
    joint.settings.hitRadius *= scale
    if (joint.colliderGroups) {
      for (const group of joint.colliderGroups) {
        for (const collider of group.colliders) {
          scaleShape(collider.shape)
        }
      }
    }
  }
  if (manager.colliders) {
    for (const collider of manager.colliders) {
      scaleShape(collider.shape)
    }
  }
}

export interface SeatingSimulationOptions {
  applyPose(progress: number): void
  updateWorld(): void
  springBoneManager: {
    reset(): void
    update(dt: number): void
  }
  steps?: number
  stepDt?: number
  settleSteps?: number
}

/**
 * Reset spring bones in the standing pose (`progress = 0`), then incrementally bend the
 * legs into the seated pose (`progress -> 1`) and run settling steps so cloth/skirt spring
 * bones collide with and drape over the thighs instead of spawning inside them.
 */
export function simulateSeatingTransition({
  applyPose,
  updateWorld,
  springBoneManager,
  steps = 24,
  stepDt = 1 / 60,
  settleSteps = 12,
}: SeatingSimulationOptions): void {
  applyPose(0)
  updateWorld()
  springBoneManager.reset()

  const totalSteps = Math.max(1, Math.floor(steps))
  for (let i = 1; i <= totalSteps; i++) {
    applyPose(smooth01(i / totalSteps))
    updateWorld()
    springBoneManager.update(stepDt)
  }

  applyPose(1)
  updateWorld()
  const totalSettle = Math.max(0, Math.floor(settleSteps))
  for (let i = 0; i < totalSettle; i++) {
    springBoneManager.update(stepDt)
  }
}

export interface TorsoPoseAngles {
  pitch: number
  yaw: number
  roll: number
}

export interface SeatedTorsoAngles {
  spine: TorsoPoseAngles
  chest: TorsoPoseAngles
  neck: TorsoPoseAngles
  head: TorsoPoseAngles
}

/**
 * Compute seated upper-body rotation deltas (radians) so the pianist stays anchored at the
 * center of the bench while leaning the spine/chest laterally toward far registers, adding a
 * subtle forward reach and shoulder turn, and counter-rolling the neck/head to stay balanced.
 */
export function computeSeatedTorsoAngles(
  leanMm: number,
  bow: number,
  lookYaw: number,
): SeatedTorsoAngles {
  const leanTilt = Math.max(-0.32, Math.min(0.32, leanMm * 0.0018))
  const reachPitch = Math.abs(leanTilt) * 0.14
  return {
    spine: { pitch: bow * 1.1 + 0.08, yaw: 0, roll: -leanTilt * 0.6 },
    chest: { pitch: bow * 1.2 + 0.05 + reachPitch, yaw: -leanTilt * 0.2, roll: -leanTilt * 0.35 },
    neck: { pitch: 0.08, yaw: lookYaw * 0.4, roll: leanTilt * 0.35 },
    head: { pitch: 0.14 + bow * 0.4, yaw: lookYaw * 0.6, roll: leanTilt * 0.4 },
  }
}

/**
 * Resolve the avatar display name from VRM metadata (`name` for VRM 1.0, `title` for VRM 0.x),
 * falling back to the provided name (e.g. filename) when metadata is empty or missing.
 */
export function resolveVrmAvatarName(
  meta: { metaVersion?: string; name?: string; title?: string } | null | undefined,
  fallbackName?: string,
): string {
  const metaName =
    meta?.metaVersion === '1'
      ? meta.name?.trim()
      : meta?.metaVersion === '0'
        ? meta.title?.trim()
        : meta?.name?.trim() || meta?.title?.trim()
  return metaName || fallbackName?.trim() || 'VRM Avatar'
}

/**
 * Un-mirror a stage position from `player.left` (stored in right-hand space with
 * `side = -1`) into true world space.
 */
export function unmirrorPoint(out: Vector3, p: Vector3, side: -1 | 1): Vector3 {
  return out.set(p.x * side, p.y, p.z)
}

/**
 * Un-mirror a quaternion across the YZ plane (X reflection) when `side === -1`.
 */
export function unmirrorQuaternion(out: Quaternion, q: Quaternion, side: -1 | 1): Quaternion {
  if (side === 1) return out.copy(q)
  return out.set(q.x, -q.y, -q.z, q.w)
}

/**
 * Solve an analytical two-bone IK chain in world space using the law of cosines.
 * Returns the solved elbow world position in `outElbow`.
 */
export function solveTwoBoneIK(
  shoulder: Vector3,
  target: Vector3,
  poleHint: Vector3,
  len1: number,
  len2: number,
  outElbow: Vector3,
): Vector3 {
  const eps = 1e-4
  const toTarget = _ikToTarget.subVectors(target, shoulder)
  const rawDist = toTarget.length()
  const minDist = Math.abs(len1 - len2) + eps
  const maxDist = (len1 + len2) * 0.999
  const dist = Math.max(minDist, Math.min(maxDist, rawDist))

  const dir = _ikDir.copy(toTarget)
  if (rawDist > eps) dir.divideScalar(rawDist)
  else dir.set(0, -1, 0)

  // Component of (poleHint - shoulder) perpendicular to shoulder->target axis.
  const poleVec = _ikPole.subVectors(poleHint, shoulder)
  poleVec.addScaledVector(dir, -poleVec.dot(dir))
  if (poleVec.lengthSq() < 1e-6) {
    // Fallback bend direction (outward and down-back) when pole is collinear.
    poleVec.set(0, -1, 1).addScaledVector(dir, -dir.dot(_ikFallback.set(0, -1, 1)))
    if (poleVec.lengthSq() < 1e-6) poleVec.set(0, 0, 1)
  }
  poleVec.normalize()

  const cosA = (len1 * len1 + dist * dist - len2 * len2) / (2 * len1 * dist)
  const clampedCos = Math.max(-1, Math.min(1, cosA))
  const along = len1 * clampedCos
  const perp = len1 * Math.sqrt(Math.max(0, 1 - clampedCos * clampedCos))

  return outElbow.copy(shoulder).addScaledVector(dir, along).addScaledVector(poleVec, perp)
}

const _ikToTarget = V()
const _ikDir = V()
const _ikPole = V()
const _ikFallback = V(0, -1, 1)
const _tcAB = V()
const _tcAP = V()
const _tcClosest = V()
const _tcDiff = V()
const _tcNormal = V()
const _tcPole = V()
const _tcSample = V()
const _tcBestClosest = V()
const _tcBestDiff = V()
const _tcBestElbow = V()
const _tcOutward = V()
const _tcUpperDir = V()

const UPPER_ARM_SAMPLES = [
  { t: 0.35, radiusScale: 0.9 },
  { t: 0.65, radiusScale: 1 },
  { t: 1, radiusScale: 1 },
] as const
const FOREARM_SAMPLES = [
  { t: 0.3, radiusScale: 1 },
  { t: 0.6, radiusScale: 1 },
] as const

function closestPointOnSegment(a: Vector3, b: Vector3, p: Vector3, out: Vector3): Vector3 {
  _tcAB.subVectors(b, a)
  const lenSq = _tcAB.lengthSq()
  if (lenSq < 1e-8) return out.copy(a)
  const t = Math.max(0, Math.min(1, _tcAP.subVectors(p, a).dot(_tcAB) / lenSq))
  return out.copy(a).addScaledVector(_tcAB, t)
}

/**
 * Solve two-bone arm IK while keeping both the upper arm and forearm outside a torso capsule
 * (`torsoA -> torsoB`, `torsoRadius`). Samples multiple points along both segments, penalizes
 * upper-arm directions that angle inward toward the leaned torso axis, deflects the pole hint
 * around the leaned torso's outer/front side, and keeps the least-penetrating valid IK solution.
 */
export function solveArmIKWithTorsoClearance(
  shoulder: Vector3,
  target: Vector3,
  poleHint: Vector3,
  len1: number,
  len2: number,
  torsoA: Vector3,
  torsoB: Vector3,
  torsoRadius: number,
  side: -1 | 1,
  outElbow: Vector3,
): Vector3 {
  solveTwoBoneIK(shoulder, target, poleHint, len1, len2, outElbow)
  if (torsoRadius <= 0) return outElbow

  // Outward lateral direction of the leaned torso at this arm's shoulder.
  closestPointOnSegment(torsoA, torsoB, shoulder, _tcClosest)
  _tcOutward.subVectors(shoulder, _tcClosest)
  if (_tcOutward.lengthSq() > 1e-6) _tcOutward.normalize()
  else _tcOutward.set(side, 0, 0)

  _tcPole.copy(poleHint)
  let bestPen = Infinity
  _tcBestElbow.copy(outElbow)

  for (let i = 0; i < 6; i++) {
    let maxPen = -Infinity
    let bestDist = 0

    for (let s = 0; s < UPPER_ARM_SAMPLES.length; s++) {
      const { t, radiusScale } = UPPER_ARM_SAMPLES[s]
      _tcSample.lerpVectors(shoulder, outElbow, t)
      closestPointOnSegment(torsoA, torsoB, _tcSample, _tcClosest)
      _tcDiff.subVectors(_tcSample, _tcClosest)
      const dist = _tcDiff.length()
      const pen = torsoRadius * radiusScale - dist
      if (pen > maxPen) {
        maxPen = pen
        bestDist = dist
        _tcBestClosest.copy(_tcClosest)
        _tcBestDiff.copy(_tcDiff)
      }
    }

    for (let s = 0; s < FOREARM_SAMPLES.length; s++) {
      const { t, radiusScale } = FOREARM_SAMPLES[s]
      _tcSample.lerpVectors(outElbow, target, t)
      closestPointOnSegment(torsoA, torsoB, _tcSample, _tcClosest)
      _tcDiff.subVectors(_tcSample, _tcClosest)
      const dist = _tcDiff.length()
      const pen = torsoRadius * radiusScale - dist
      if (pen > maxPen) {
        maxPen = pen
        bestDist = dist
        _tcBestClosest.copy(_tcClosest)
        _tcBestDiff.copy(_tcDiff)
      }
    }

    // Penalize upper arms that angle directly inward toward the leaned torso axis
    // so thick sleeves/shoulders deflect outward before visibly piercing the ribs.
    _tcUpperDir.subVectors(outElbow, shoulder)
    if (_tcUpperDir.lengthSq() > 1e-6) {
      _tcUpperDir.normalize()
      const inwardDot = -_tcUpperDir.dot(_tcOutward)
      if (inwardDot > 0.12) {
        const inwardPen = (inwardDot - 0.12) * torsoRadius * 0.5
        if (inwardPen > maxPen) {
          maxPen = inwardPen
          bestDist = Math.max(0, torsoRadius - inwardPen)
          _tcSample.lerpVectors(shoulder, outElbow, 0.5)
          closestPointOnSegment(torsoA, torsoB, _tcSample, _tcBestClosest)
          _tcBestDiff.copy(_tcOutward).multiplyScalar(Math.max(1e-3, bestDist))
        }
      }
    }

    if (maxPen < bestPen) {
      bestPen = maxPen
      _tcBestElbow.copy(outElbow)
    }
    if (maxPen <= 0) break

    if (bestDist > 1e-3) {
      _tcNormal.copy(_tcBestDiff).divideScalar(bestDist)
    } else {
      _tcNormal.copy(_tcOutward)
      _tcNormal.z -= 0.35
      _tcNormal.normalize()
    }
    // Bias push-out toward the leaned torso's outer/front side so elbows avoid snapping behind the back.
    _tcNormal.addScaledVector(_tcOutward, 0.55)
    _tcNormal.z -= 0.25
    if (_tcNormal.lengthSq() < 1e-6) _tcNormal.copy(_tcOutward)
    _tcNormal.normalize()

    const pushDist = torsoRadius + maxPen * 0.8 + 18 + i * 16
    _tcPole.copy(_tcBestClosest).addScaledVector(_tcNormal, pushDist)
    solveTwoBoneIK(shoulder, target, _tcPole, len1, len2, outElbow)
  }

  return outElbow.copy(_tcBestElbow)
}

type FingerChain = readonly [VRMHumanBoneName, VRMHumanBoneName, VRMHumanBoneName]

const FINGER_CHAINS: Record<-1 | 1, readonly FingerChain[]> = {
  [-1]: [
    ['leftThumbMetacarpal', 'leftThumbProximal', 'leftThumbDistal'],
    ['leftIndexProximal', 'leftIndexIntermediate', 'leftIndexDistal'],
    ['leftMiddleProximal', 'leftMiddleIntermediate', 'leftMiddleDistal'],
    ['leftRingProximal', 'leftRingIntermediate', 'leftRingDistal'],
    ['leftLittleProximal', 'leftLittleIntermediate', 'leftLittleDistal'],
  ],
  1: [
    ['rightThumbMetacarpal', 'rightThumbProximal', 'rightThumbDistal'],
    ['rightIndexProximal', 'rightIndexIntermediate', 'rightIndexDistal'],
    ['rightMiddleProximal', 'rightMiddleIntermediate', 'rightMiddleDistal'],
    ['rightRingProximal', 'rightRingIntermediate', 'rightRingDistal'],
    ['rightLittleProximal', 'rightLittleIntermediate', 'rightLittleDistal'],
  ],
}

const REQUIRED_BONES: readonly VRMHumanBoneName[] = [
  'hips',
  'leftUpperArm',
  'leftLowerArm',
  'leftHand',
  'rightUpperArm',
  'rightLowerArm',
  'rightHand',
]

export interface VrmAvatar {
  readonly scene: Group
  readonly vrm: VRM
  readonly name: string
  /** Returns true when head/hair should be hidden from the active camera. */
  update(
    player: Performer,
    t: number,
    dt: number,
    cameraPos: Vector3,
    angle: Angle,
    bodyMode: AvatarBodyMode,
    offset: AvatarOffset,
  ): boolean
  /** Copy the rendered VRM world-space palm, fingertip, and knuckle positions into stage shadow uniforms. */
  syncShadowTargets(palms: Vector3[], pads: Vector3[], knuckles: Vector3[]): void
  dispose(): void
}

function getBone(vrm: VRM, name: VRMHumanBoneName): Object3D | null {
  // Use raw bones inside vrm.scene so world positions/scales inherit root transform,
  // rotation.y = Math.PI, and fitScale directly (normalized bones live in a detached rig).
  return vrm.humanoid.getRawBoneNode(name) ?? null
}

function worldPos(obj: Object3D, out: Vector3): Vector3 {
  return obj.getWorldPosition(out)
}

function setWorldQuat(bone: Object3D, targetWorld: Quaternion, scratchParent: Quaternion) {
  if (bone.parent) {
    bone.parent.getWorldQuaternion(scratchParent)
    bone.quaternion.copy(scratchParent).invert().multiply(targetWorld).normalize()
  } else {
    bone.quaternion.copy(targetWorld).normalize()
  }
}

function buildOrthonormalBasis(out: Matrix4, forward: Vector3, up: Vector3) {
  const f = _basisX.copy(forward).normalize()
  const r = _basisZ.crossVectors(f, up)
  if (r.lengthSq() < 1e-8) r.set(1, 0, 0)
  r.normalize()
  const u = _basisY.crossVectors(r, f).normalize()
  return out.makeBasis(f, u, r)
}

const _basisX = V()
const _basisY = V()
const _basisZ = V()

function applyWorldDeltaRotation(
  bone: Object3D,
  restLocalQ: Quaternion,
  worldDeltaQ: Quaternion,
  scratchParent: Quaternion,
  scratchRestWorld: Quaternion,
  scratchTargetWorld: Quaternion,
) {
  if (bone.parent) {
    bone.parent.getWorldQuaternion(scratchParent)
    scratchRestWorld.multiplyQuaternions(scratchParent, restLocalQ)
    scratchTargetWorld.multiplyQuaternions(worldDeltaQ, scratchRestWorld)
    bone.quaternion.copy(scratchParent).invert().multiply(scratchTargetWorld).normalize()
  } else {
    bone.quaternion.multiplyQuaternions(worldDeltaQ, restLocalQ).normalize()
  }
}

/**
 * Load a `.vrm` file (VRM 0.x or 1.0) via dynamic imports so users who never load
 * an avatar do not pay the `@pixiv/three-vrm` bundle cost at startup.
 */
export async function loadVrmAvatar(
  source: ArrayBuffer | Blob | File,
  displayName?: string,
): Promise<VrmAvatar> {
  const [{ GLTFLoader }, { VRMLoaderPlugin, VRMUtils }] = await Promise.all([
    import('three/examples/jsm/loaders/GLTFLoader.js'),
    import('@pixiv/three-vrm'),
  ])

  const bytes = source instanceof ArrayBuffer ? source : await source.arrayBuffer()
  if (bytes.byteLength < 12) {
    throw new Error('This file is too small to be a valid VRM avatar.')
  }

  const loader = new GLTFLoader()
  loader.register((parser) => new VRMLoaderPlugin(parser))

  const gltf = await loader.parseAsync(bytes, '')
  const vrm = gltf.userData.vrm as VRM | undefined
  if (!vrm || !vrm.humanoid) {
    throw new Error('No VRM humanoid data found in this file. Choose a valid .vrm avatar.')
  }

  for (const boneName of REQUIRED_BONES) {
    if (!getBone(vrm, boneName)) {
      VRMUtils.deepDispose(vrm.scene)
      throw new Error(`This VRM avatar is missing the required "${boneName}" bone.`)
    }
  }

  // Rotate VRM 0.x models to face +Z (matching VRM 1.0 conventions).
  VRMUtils.rotateVRM0(vrm)

  // Disable frustum culling on skinned avatar meshes so reflections/close-ups never clip.
  vrm.scene.traverse((obj) => {
    obj.frustumCulled = false
  })

  // Measure resting T-pose proportions in raw-bone metre space (before scaling/rotating root).
  vrm.scene.updateMatrixWorld(true)
  const lUpper = getBone(vrm, 'leftUpperArm')!
  const lLower = getBone(vrm, 'leftLowerArm')!
  const lHand = getBone(vrm, 'leftHand')!
  const rUpper = getBone(vrm, 'rightUpperArm')!
  const rLower = getBone(vrm, 'rightLowerArm')!
  const rHand = getBone(vrm, 'rightHand')!
  const lMidProx = getBone(vrm, 'leftMiddleProximal')
  const lMidInter = getBone(vrm, 'leftMiddleIntermediate')
  const lMidDist = getBone(vrm, 'leftMiddleDistal')

  const pLU = worldPos(lUpper, V())
  const pLL = worldPos(lLower, V())
  const pLH = worldPos(lHand, V())
  const pRU = worldPos(rUpper, V())

  const upperArmLenM = pLU.distanceTo(pLL)
  const forearmLenM = pLL.distanceTo(pLH)
  const shoulderWidthM = pLU.distanceTo(pRU)
  let handLenM = 0
  if (lMidProx && lMidDist) {
    const pMP = worldPos(lMidProx, V())
    const pMD = worldPos(lMidDist, V())
    const distalEstM = lMidInter ? worldPos(lMidInter, V()).distanceTo(pMD) * 0.75 : 0.022
    handLenM = pLH.distanceTo(pMP) + pMP.distanceTo(pMD) + distalEstM
  }

  // Record each raw bone's T-pose local rest direction (in its OWN local space)
  // so arbitrary bone rolls across VRM 0.x / 1.0 / VRoid / Blender rigs work accurately.
  const restLocalDirs = new Map<VRMHumanBoneName, Vector3>()
  const restLocalQuats = new Map<VRMHumanBoneName, Quaternion>()
  const distalTipLensM = new Map<VRMHumanBoneName, number>()
  const captureBoneRest = (
    name: VRMHumanBoneName,
    childName: VRMHumanBoneName | null,
    fallbackWorldDir: Vector3,
  ) => {
    const bone = getBone(vrm, name)
    if (!bone) return
    restLocalQuats.set(name, bone.quaternion.clone())
    const pA = worldPos(bone, V())
    const qWorldInv = bone.getWorldQuaternion(Q()).invert()
    const child = childName ? getBone(vrm, childName) : null
    if (child) {
      const pB = worldPos(child, V())
      const delta = pB.sub(pA)
      if (delta.lengthSq() > 1e-8) {
        restLocalDirs.set(name, delta.normalize().applyQuaternion(qWorldInv).normalize())
        return
      }
    }
    restLocalDirs.set(name, fallbackWorldDir.clone().normalize().applyQuaternion(qWorldInv).normalize())
  }
  const leftFallback = V(1, 0, 0)
  const rightFallback = V(-1, 0, 0)
  // Derive true world left/right arm directions from the avatar's T-pose shoulders->elbows.
  const lArmWorldDir = pLL.clone().sub(pLU).normalize()
  const rArmWorldDir = worldPos(rLower, V()).sub(pRU).normalize()
  captureBoneRest('leftUpperArm', 'leftLowerArm', lArmWorldDir.lengthSq() > 0.5 ? lArmWorldDir : leftFallback)
  captureBoneRest('leftLowerArm', 'leftHand', lArmWorldDir.lengthSq() > 0.5 ? lArmWorldDir : leftFallback)
  captureBoneRest('rightUpperArm', 'rightLowerArm', rArmWorldDir.lengthSq() > 0.5 ? rArmWorldDir : rightFallback)
  captureBoneRest('rightLowerArm', 'rightHand', rArmWorldDir.lengthSq() > 0.5 ? rArmWorldDir : rightFallback)
  for (const side of [-1, 1] as const) {
    const fallback = side === -1 ? leftFallback : rightFallback
    for (const chain of FINGER_CHAINS[side]) {
      captureBoneRest(chain[0], chain[1], fallback)
      const parentBone = getBone(vrm, chain[0])
      const prevWorld =
        parentBone && restLocalDirs.has(chain[0])
          ? restLocalDirs.get(chain[0])!.clone().applyQuaternion(parentBone.getWorldQuaternion(Q()))
          : fallback
      captureBoneRest(chain[1], chain[2], prevWorld)
      const interBone = getBone(vrm, chain[1])
      const interWorld =
        interBone && restLocalDirs.has(chain[1])
          ? restLocalDirs.get(chain[1])!.clone().applyQuaternion(interBone.getWorldQuaternion(Q()))
          : prevWorld
      captureBoneRest(chain[2], null, interWorld)
      const dist = getBone(vrm, chain[2])
      if (interBone && dist) {
        const segLen = worldPos(interBone, V()).distanceTo(worldPos(dist, V()))
        distalTipLensM.set(chain[2], Math.max(0.012, segLen * 0.75))
      } else {
        distalTipLensM.set(chain[2], 0.02)
      }
    }
  }

  // Capture each arm bone's T-pose bind offset relative to a canonical (boneDir, worldUp) basis
  // so 2-bone IK controls both swing AND twist cleanly (eliminates forearm/wrist candy-wrapping).
  const armBindOffsets = new Map<VRMHumanBoneName, Quaternion>()
  const captureArmBind = (name: VRMHumanBoneName, childName: VRMHumanBoneName) => {
    const bone = getBone(vrm, name)!
    const child = getBone(vrm, childName)!
    const restDirW = worldPos(child, V()).sub(worldPos(bone, V())).normalize()
    const restBasisQ = Q().setFromRotationMatrix(
      buildOrthonormalBasis(new Matrix4(), restDirW, V(0, 1, 0)),
    )
    const rawWorldQ = bone.getWorldQuaternion(Q())
    armBindOffsets.set(name, restBasisQ.invert().multiply(rawWorldQ).normalize())
  }
  captureArmBind('leftUpperArm', 'leftLowerArm')
  captureArmBind('leftLowerArm', 'leftHand')
  captureArmBind('rightUpperArm', 'rightLowerArm')
  captureArmBind('rightLowerArm', 'rightHand')

  // Capture each hand's T-pose bind offset relative to a canonical (fingers, up) orthonormal basis.
  const handBindOffsets: Record<-1 | 1, Quaternion> = { [-1]: Q(), 1: Q() }
  const captureHandBind = (side: -1 | 1) => {
    const handBone = side === -1 ? lHand : rHand
    const midProx = getBone(vrm, side === -1 ? 'leftMiddleProximal' : 'rightMiddleProximal')
    const idxProx = getBone(vrm, side === -1 ? 'leftIndexProximal' : 'rightIndexProximal')
    const litProx = getBone(vrm, side === -1 ? 'leftLittleProximal' : 'rightLittleProximal')
    const pW = worldPos(handBone, V())
    const restFingers = midProx
      ? worldPos(midProx, V()).sub(pW).normalize()
      : (side === -1 ? leftFallback : rightFallback).clone()
    let restUp = V(0, 1, 0)
    if (idxProx && litProx) {
      const vIdx = worldPos(idxProx, V()).sub(pW)
      const vLit = worldPos(litProx, V()).sub(pW)
      const n = side === -1 ? vIdx.clone().cross(vLit) : vLit.clone().cross(vIdx)
      if (n.lengthSq() > 1e-8) {
        n.normalize()
        if (n.y < 0) n.negate()
        restUp = n
      }
    }
    const restBasisQ = Q().setFromRotationMatrix(buildOrthonormalBasis(new Matrix4(), restFingers, restUp))
    const rawHandWorldQ = handBone.getWorldQuaternion(Q())
    handBindOffsets[side].copy(restBasisQ).invert().multiply(rawHandWorldQ).normalize()
  }
  captureHandBind(-1)
  captureHandBind(1)

  // Enable VRM's built-in first-person / third-person mesh layer tagging when available.
  try {
    vrm.firstPerson?.setup()
  } catch {
    // Some custom VRM exports omit firstPerson annotations; head bone scaling handles fallback.
  }

  const hips = getBone(vrm, 'hips')
  const spine = getBone(vrm, 'spine')
  const chest = getBone(vrm, 'chest')
  const neck = getBone(vrm, 'neck')
  const head = getBone(vrm, 'head')
  const leftUpperLeg = getBone(vrm, 'leftUpperLeg')
  const rightUpperLeg = getBone(vrm, 'rightUpperLeg')
  const leftLowerLeg = getBone(vrm, 'leftLowerLeg')
  const rightLowerLeg = getBone(vrm, 'rightLowerLeg')
  const leftFoot = getBone(vrm, 'leftFoot')
  const rightFoot = getBone(vrm, 'rightFoot')

  for (const name of [
    'spine',
    'chest',
    'neck',
    'head',
    'leftUpperLeg',
    'rightUpperLeg',
    'leftLowerLeg',
    'rightLowerLeg',
    'leftFoot',
    'rightFoot',
  ] as const) {
    const b = getBone(vrm, name)
    if (b) restLocalQuats.set(name, b.quaternion.clone())
  }

  const fitScale = computeVrmFitScale({
    shoulderWidth: shoulderWidthM,
    forearmLength: forearmLenM,
    upperArmLength: upperArmLenM,
    handLength: handLenM,
  })

  // Put avatar inside a facing wrapper rotated PI around Y so both VRM 0.x (after rotateVRM0)
  // and VRM 1.0 face the keyboard (-Z) without overwriting vrm.scene.rotation.y.
  const root = new Group()
  const facing = new Group()
  facing.rotation.y = Math.PI
  vrm.scene.scale.setScalar(fitScale)
  facing.add(vrm.scene)
  root.add(facing)

  // Apply seated lower-body pose using world-space deltas (independent of raw bone rolls).
  const worldX = V(1, 0, 0)
  const tmpP = Q()
  const tmpR = Q()
  const tmpT = Q()
  const deltaQ = Q()
  const applyLegPitch = (bone: Object3D | null, name: VRMHumanBoneName, radians: number) => {
    if (!bone) return
    const restQ = restLocalQuats.get(name)
    if (!restQ) return
    deltaQ.setFromAxisAngle(worldX, radians)
    applyWorldDeltaRotation(bone, restQ, deltaQ, tmpP, tmpR, tmpT)
    bone.updateMatrixWorld(true)
  }
  const applySeatedLegPose = (progress: number) => {
    applyLegPitch(leftUpperLeg, 'leftUpperLeg', SEATED_UPPER_LEG_PITCH * progress)
    applyLegPitch(rightUpperLeg, 'rightUpperLeg', SEATED_UPPER_LEG_PITCH * progress)
    applyLegPitch(leftLowerLeg, 'leftLowerLeg', SEATED_LOWER_LEG_PITCH * progress)
    applyLegPitch(rightLowerLeg, 'rightLowerLeg', SEATED_LOWER_LEG_PITCH * progress)
    applyLegPitch(leftFoot, 'leftFoot', SEATED_FOOT_PITCH * progress)
    applyLegPitch(rightFoot, 'rightFoot', SEATED_FOOT_PITCH * progress)
  }

  // Align the avatar's real stage-space shoulder midpoint to OpenPiano's shoulder rig (mm).
  root.updateMatrixWorld(true)
  const shoulderMid = V()
    .addVectors(worldPos(lUpper, V()), worldPos(rUpper, V()))
    .multiplyScalar(0.5)
  const baseRootPos = V(
    -shoulderMid.x,
    STAGE_SHOULDER_Y_MM - shoulderMid.y,
    STAGE_SHOULDER_Z_MM - shoulderMid.z,
  )
  root.position.copy(baseRootPos)
  root.updateMatrixWorld(true)

  // Compensate spring bone forces and collision radii for fitScale (~1000x mm/m), since
  // @pixiv/three-vrm applies stiffness, gravityPower, hitRadius, and collider radius unscaled.
  // Capture init state in the standing pose (progress = 0) so cloth starts outside the legs.
  if (vrm.springBoneManager) {
    scaleSpringBonePhysics(vrm.springBoneManager, fitScale)
    vrm.springBoneManager.setInitState()
    vrm.springBoneManager.reset()
  }
  applySeatedLegPose(1)
  root.updateMatrixWorld(true)

  const upperArmLen = upperArmLenM * fitScale
  const forearmLen = forearmLenM * fitScale
  const torsoRadius = Math.max(85, Math.min(165, shoulderWidthM * fitScale * 0.42))

  // Pre-allocate scratch objects to avoid per-frame allocations.
  const sPos = V()
  const wTarget = V()
  const poleHint = V()
  const elbowSolved = V()
  const torsoA = V()
  const torsoB = V()
  const otherSPos = V()
  const segDir = V()
  const handQuatStage = Q()
  const targetFingers = V()
  const targetUp = V()
  const handBasis = new Matrix4()
  const targetWorldQ = Q()
  const parentWorldQ = Q()
  const upperWorldQ = Q()
  const lowerWorldQ = Q()
  const boneWorldQ = Q()
  const restWorldQ = Q()
  const stepQ = Q()
  const restDir = V()
  const currentDir = V()
  const jA = V()
  const jB = V()
  const headPos = V()
  const contactErr = V()
  const smoothedWeights: Record<-1 | 1, number[]> = {
    [-1]: [0, 0, 0, 0, 0],
    1: [0, 0, 0, 0, 0],
  }
  const shadowPalms: [Vector3, Vector3] = [V(), V()]
  const shadowPads: Vector3[] = Array.from({ length: 10 }, () => V())
  const shadowKnuckles: Vector3[] = Array.from({ length: 10 }, () => V())
  const targetTips = Array.from({ length: 5 }, () => V())
  const actualTips = Array.from({ length: 5 }, () => V())
  const contactWeights: number[] = [0, 0, 0, 0, 0]
  const avgHandX = { value: 0 }
  const leftFallbackVec = V(1, 0, 0)
  const rightFallbackVec = V(-1, 0, 0)
  const torsoDeltaQ = Q()
  const torsoPitchQ = Q()
  const torsoYawQ = Q()
  const torsoRollQ = Q()
  const worldY = V(0, 1, 0)
  const worldZ = V(0, 0, 1)

  function alignBoneToWorldDir(
    bone: Object3D,
    boneName: VRMHumanBoneName,
    targetDir: Vector3,
    fallbackLocalDir: Vector3,
    outWorldQ: Quaternion,
  ) {
    const restLocalQ = restLocalQuats.get(boneName) ?? bone.quaternion
    const restLocalDir = restLocalDirs.get(boneName) ?? fallbackLocalDir
    if (bone.parent) bone.parent.getWorldQuaternion(parentWorldQ)
    else parentWorldQ.identity()
    restWorldQ.multiplyQuaternions(parentWorldQ, restLocalQ)
    currentDir.copy(restLocalDir).applyQuaternion(restWorldQ).normalize()
    stepQ.setFromUnitVectors(currentDir, targetDir)
    outWorldQ.multiplyQuaternions(stepQ, restWorldQ).normalize()
    bone.quaternion.copy(parentWorldQ).invert().multiply(outWorldQ).normalize()
    bone.updateMatrixWorld(true)
  }

  const armBasis = new Matrix4()
  const armBindFallback = Q()
  const armUpVec = V()
  const upperDirVec = V()
  const lowerDirVec = V()

  function solveArmAndFingers(
    side: -1 | 1,
    hand: HandPose,
    wristTarget: Vector3,
    elbowHint: Vector3,
  ) {
    const upperName: VRMHumanBoneName = side === -1 ? 'leftUpperArm' : 'rightUpperArm'
    const lowerName: VRMHumanBoneName = side === -1 ? 'leftLowerArm' : 'rightLowerArm'
    const upper = side === -1 ? lUpper : rUpper
    const lower = side === -1 ? lLower : rLower
    const wrist = side === -1 ? lHand : rHand
    const fallback = side === -1 ? leftFallbackVec : rightFallbackVec

    upper.getWorldPosition(sPos)
    ;(side === -1 ? rUpper : lUpper).getWorldPosition(otherSPos)
    torsoB.addVectors(sPos, otherSPos).multiplyScalar(0.5)
    if (hips) hips.getWorldPosition(torsoA)
    else torsoA.copy(torsoB).setY(torsoB.y - 420)
    solveArmIKWithTorsoClearance(
      sPos,
      wristTarget,
      elbowHint,
      upperArmLen,
      forearmLen,
      torsoA,
      torsoB,
      torsoRadius,
      side,
      elbowSolved,
    )

    // Precompute hand orientation frame so the forearm's twist matches the back of the hand.
    unmirrorQuaternion(handQuatStage, hand.rot, side)
    targetFingers.set(0, 0, -1).applyQuaternion(handQuatStage).normalize()
    targetUp.set(0, 1, 0).applyQuaternion(handQuatStage).normalize()

    // Upper arm: twist-free orthonormal basis keeping the top of the arm facing upward.
    upperDirVec.subVectors(elbowSolved, sPos).normalize()
    armUpVec.set(0, 1, 0)
    if (Math.abs(upperDirVec.dot(armUpVec)) > 0.95) armUpVec.set(0, 0, 1)
    buildOrthonormalBasis(armBasis, upperDirVec, armUpVec)
    upperWorldQ
      .setFromRotationMatrix(armBasis)
      .multiply(armBindOffsets.get(upperName) ?? armBindFallback)
      .normalize()
    setWorldQuat(upper, upperWorldQ, parentWorldQ)
    upper.updateMatrixWorld(true)

    // Forearm: align forearm's back/up axis smoothly with the back of the hand to prevent wrist twist.
    lowerDirVec.subVectors(wristTarget, elbowSolved).normalize()
    armUpVec.copy(targetUp)
    if (Math.abs(lowerDirVec.dot(armUpVec)) > 0.95) armUpVec.set(0, 1, 0)
    if (Math.abs(lowerDirVec.dot(armUpVec)) > 0.95) armUpVec.set(0, 0, 1)
    buildOrthonormalBasis(armBasis, lowerDirVec, armUpVec)
    lowerWorldQ
      .setFromRotationMatrix(armBasis)
      .multiply(armBindOffsets.get(lowerName) ?? armBindFallback)
      .normalize()
    setWorldQuat(lower, lowerWorldQ, parentWorldQ)
    lower.updateMatrixWorld(true)

    // Hand/wrist: align canonical (fingers, up) basis multiplied by T-pose bind offset.
    buildOrthonormalBasis(handBasis, targetFingers, targetUp)
    targetWorldQ.setFromRotationMatrix(handBasis).multiply(handBindOffsets[side]).normalize()
    setWorldQuat(wrist, targetWorldQ, parentWorldQ)
    wrist.updateMatrixWorld(true)

    // Retarget 5 fingers (3 phalanges each) using each raw bone's measured T-pose rest frame.
    const handIdx = side === -1 ? 0 : 1
    const chains = FINGER_CHAINS[side]
    for (let f = 0; f < 5; f++) {
      const chain = chains[f]
      const joints = hand.handJoints[f]
      unmirrorPoint(targetTips[f], joints[3], side)
      const tip = hand.tips[f]
      // Smoothly ramp contact compensation as the finger approaches and leaves the key.
      contactWeights[f] = tip?.touch ? 1 : smooth01(((tip?.pin ?? 0) - 0.55) / 0.45)
      for (let j = 0; j < 3; j++) {
        const boneName = chain[j]
        const bone = getBone(vrm!, boneName)
        if (!bone) continue
        unmirrorPoint(jA, joints[j], side)
        unmirrorPoint(jB, joints[j + 1], side)
        segDir.subVectors(jB, jA)
        if (segDir.lengthSq() < 1e-6) continue
        segDir.normalize()

        alignBoneToWorldDir(bone, boneName, segDir, fallback, boneWorldQ)

        if (j === 1) {
          bone.getWorldPosition(shadowKnuckles[handIdx * 5 + f])
        }

        // Estimate actual world fingertip position from the distal bone's real world position & axis.
        if (j === 2) {
          bone.getWorldPosition(actualTips[f])
          restDir.copy(restLocalDirs.get(boneName) ?? fallback)
          const tipLenMm = (distalTipLensM.get(boneName) ?? 0.02) * fitScale
          actualTips[f].addScaledVector(currentDir.copy(restDir).applyQuaternion(boneWorldQ).normalize(), tipLenMm)
          shadowPads[handIdx * 5 + f].copy(actualTips[f])
        }
      }
    }

    // Track the rendered palm center so contact shadows follow the actual VRM hand.
    const midProx = getBone(vrm!, side === -1 ? 'leftMiddleProximal' : 'rightMiddleProximal')
    wrist.getWorldPosition(jA)
    if (midProx) {
      midProx.getWorldPosition(jB)
      shadowPalms[handIdx].addVectors(jA, jB).multiplyScalar(0.5)
    } else {
      shadowPalms[handIdx].copy(jA).addScaledVector(targetFingers, 68)
    }
  }

  function updateArm(
    side: -1 | 1,
    hand: HandPose,
    offset: AvatarOffset,
    lapY: number,
    dt: number,
    snapContact: boolean,
  ) {
    unmirrorPoint(wTarget, hand.origin, side)
    unmirrorPoint(poleHint, hand.elbow, side)
    adjustRestWristAndElbow(wTarget, poleHint, side, lapY)

    // Pass 1: solve arm & fingers to the performer wrist pose.
    solveArmAndFingers(side, hand, wTarget, poleHint)

    // Pass 2: smooth per-finger weights (not a lagged 3D offset) so chord jumps never overshoot.
    smoothContactWeights(smoothedWeights[side], contactWeights, dt, snapContact)
    computeContactOffset(
      targetTips,
      actualTips,
      smoothedWeights[side],
      contactErr,
      MAX_CONTACT_OFFSET_MM,
    )
    const hasContact = contactErr.lengthSq() > 0.25
    if (hasContact) {
      wTarget.add(contactErr)
    }
    // Apply manual finger offset after contact snapping so it is never canceled out.
    const hasOffset = offset.y !== 0 || offset.z !== 0
    if (hasOffset) {
      wTarget.y += offset.y
      wTarget.z += offset.z
    }
    if (hasContact || hasOffset) {
      solveArmAndFingers(side, hand, wTarget, poleHint)
    }
  }

  function poseTorsoBone(
    bone: Object3D | null,
    name: VRMHumanBoneName,
    pitch: number,
    yaw: number,
    roll: number,
  ) {
    if (!bone) return
    const restQ = restLocalQuats.get(name)
    if (!restQ) return
    torsoPitchQ.setFromAxisAngle(worldX, -pitch)
    torsoYawQ.setFromAxisAngle(worldY, yaw)
    torsoRollQ.setFromAxisAngle(worldZ, roll)
    torsoDeltaQ.copy(torsoYawQ).multiply(torsoPitchQ).multiply(torsoRollQ)
    applyWorldDeltaRotation(bone, restQ, torsoDeltaQ, parentWorldQ, restWorldQ, targetWorldQ)
    bone.updateMatrixWorld(true)
  }

  const name = resolveVrmAvatarName(
    vrm.meta,
    displayName || (source instanceof File ? source.name : undefined),
  )
  let needsSpringReset = true
  let prevBodyMode: AvatarBodyMode | undefined
  let prevHideHead: boolean | undefined

  return {
    scene: root,
    vrm,
    name,
    update(
      player: Performer,
      t: number,
      dt: number,
      cameraPos: Vector3,
      angle: Angle,
      bodyMode: AvatarBodyMode,
      offset: AvatarOffset,
    ) {
      // Keep the pianist seated firmly at the center of the bench; express reach and sway
      // through upper-body lean instead of sliding the hips/feet sideways.
      const bow = 0.013 * Math.sin(t * 1.58) + 0.008 * Math.cos(t * 2.34)
      root.position.copy(baseRootPos)

      avgHandX.value = (-player.left.origin.x + player.right.origin.x) * 0.5
      const lookYaw = Math.max(-0.35, Math.min(0.35, -avgHandX.value * 0.0006))
      const torso = computeSeatedTorsoAngles(player.lean, bow, lookYaw)

      // Restore head/leg scale before measuring head world position for camera-distance check.
      if (head) head.scale.setScalar(1)
      if (neck) neck.scale.setScalar(1)
      const legScale = bodyMode === 'arms' ? 0.0001 : 1
      if (leftUpperLeg) leftUpperLeg.scale.setScalar(legScale)
      if (rightUpperLeg) rightUpperLeg.scale.setScalar(legScale)

      root.updateMatrixWorld(true)

      poseTorsoBone(spine, 'spine', torso.spine.pitch, torso.spine.yaw, torso.spine.roll)
      poseTorsoBone(chest, 'chest', torso.chest.pitch, torso.chest.yaw, torso.chest.roll)
      poseTorsoBone(neck, 'neck', torso.neck.pitch, torso.neck.yaw, torso.neck.roll)
      poseTorsoBone(head, 'head', torso.head.pitch, torso.head.yaw, torso.head.roll)

      let headDist = Infinity
      if (head) {
        head.getWorldPosition(headPos)
        headDist = headPos.distanceTo(cameraPos)
      }
      const hideHead = shouldHideHeadForCamera(bodyMode, angle, headDist)
      if (hideHead) {
        // Fallback for VRMs without firstPerson annotations: collapse head/neck (arms stay intact).
        if (head) head.scale.setScalar(0.0001)
        if (neck) neck.scale.setScalar(0.0001)
      }

      // Estimate seated lap height from the avatar's actual upper-leg world position (fallback -135 mm).
      let lapY = -135
      if (leftUpperLeg && rightUpperLeg) {
        lapY =
          0.5 *
            (worldPos(leftUpperLeg, jA).y + worldPos(rightUpperLeg, jB).y) +
          55
      }

      const jumped = !Number.isFinite(dt) || dt < 0 || dt >= 0.2
      const snapContact = needsSpringReset || jumped
      updateArm(-1, player.left, offset, lapY, dt, snapContact)
      updateArm(1, player.right, offset, lapY, dt, snapContact)

      // Update constraints, expressions, and spring bones directly (do NOT call vrm.humanoid.update(),
      // which would overwrite raw bones from the detached normalized rig).
      vrm.expressionManager?.update()
      vrm.nodeConstraintManager?.update()

      const visibilityChanged =
        prevBodyMode !== bodyMode || prevHideHead !== hideHead
      if (needsSpringReset || visibilityChanged || jumped) {
        if (vrm.springBoneManager && bodyMode !== 'arms') {
          simulateSeatingTransition({
            applyPose: applySeatedLegPose,
            updateWorld: () => root.updateMatrixWorld(true),
            springBoneManager: vrm.springBoneManager,
          })
        } else {
          applySeatedLegPose(1)
          root.updateMatrixWorld(true)
          vrm.springBoneManager?.reset()
        }
        needsSpringReset = false
        prevBodyMode = bodyMode
        prevHideHead = hideHead
      } else if (dt > 0) {
        vrm.springBoneManager?.update(Math.min(0.05, dt))
      }
      return hideHead
    },
    syncShadowTargets(palms: Vector3[], pads: Vector3[], knuckles: Vector3[]) {
      for (let i = 0; i < 2; i++) palms[i].copy(shadowPalms[i])
      for (let i = 0; i < 10; i++) {
        pads[i].copy(shadowPads[i])
        knuckles[i].copy(shadowKnuckles[i])
      }
    },
    dispose() {
      VRMUtils.deepDispose(vrm.scene)
    },
  }
}
