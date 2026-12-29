export { imageUrl } from './assets'
export { createStage, detectMobileTier } from './stage'
export type { QualityTier, Stage, StageOptions } from './stage'
export {
  adjustRestWristAndElbow,
  computeContactOffset,
  computeVrmFitScale,
  resolveVrmAvatarName,
  shouldHideHeadForCamera,
  solveTwoBoneIK,
  unmirrorPoint,
  unmirrorQuaternion,
} from './vrm-avatar'
export type { AvatarBodyMode, AvatarOffset, VrmAvatar, VrmDimensions } from './vrm-avatar'
