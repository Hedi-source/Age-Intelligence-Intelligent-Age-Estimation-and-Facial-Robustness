// Display-only heuristic in CSS pixels. This is not a model-risk threshold.
export const LOW_RESOLUTION_LONG_EDGE = 640;
export const NOTICE_ENLARGEMENT = 1.25;

export function isEnlargedLowResolution(width, height, renderedWidth, renderedHeight) {
  if (![width, height, renderedWidth, renderedHeight].every(value => Number.isFinite(value) && value > 0)) return false;
  return Math.max(width, height) < LOW_RESOLUTION_LONG_EDGE &&
    Math.min(renderedWidth / width, renderedHeight / height) >= NOTICE_ENLARGEMENT;
}
