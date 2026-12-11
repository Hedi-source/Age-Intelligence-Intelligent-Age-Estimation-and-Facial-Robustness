// Coordinates belong to the EXIF-oriented original image, not the viewfinder.
export function faceAtPoint(faces, frame, rect, clientX, clientY) {
  if (!rect.width || !rect.height || !frame?.width || !frame?.height) return null;
  const x = (clientX - rect.left) * frame.width / rect.width;
  const y = (clientY - rect.top) * frame.height / rect.height;
  if (x < 0 || y < 0 || x > frame.width || y > frame.height) return null;
  return faces.filter(({ box: b }) => x >= b.x && y >= b.y && x <= b.x + b.width && y <= b.y + b.height)
    .sort((a, b) => a.box.width * a.box.height - b.box.width * b.box.height || a.id.localeCompare(b.id))[0] ?? null;
}

export function nextFace(faces, selectedId, direction) {
  if (!faces.length) return null;
  const index = Math.max(0, faces.findIndex(face => face.id === selectedId));
  return faces[(index + direction + faces.length) % faces.length];
}
