const photoUrls = new WeakMap();

export function createFrame(source, width, height, mirror = false, maxDimension = 1280) {
  const scale = Math.min(1, maxDimension / Math.max(width, height));
  const frame = document.createElement("canvas");
  frame.width = Math.max(1, Math.round(width * scale));
  frame.height = Math.max(1, Math.round(height * scale));
  const context = frame.getContext("2d");
  if (mirror) {
    context.translate(frame.width, 0);
    context.scale(-1, 1);
  }
  context.drawImage(source, 0, 0, frame.width, frame.height);
  return frame;
}

export async function readPhoto(file) {
  if (file.size > 8 * 1024 * 1024) throw new Error("Image exceeds 8 MiB.");
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    if (image.naturalWidth * image.naturalHeight > 16000000) throw new Error("Image exceeds 16 million pixels.");
    // Keep the decoded original as the preview/drawing source. Inference still
    // receives the original File; no preview canvas or JPEG encoding is needed.
    image.width = image.naturalWidth;
    image.height = image.naturalHeight;
    photoUrls.set(image, url);
    return image;
  } catch (error) {
    URL.revokeObjectURL(url);
    throw error;
  }
}

export function releasePhoto(photo) {
  const url = photo && photoUrls.get(photo);
  if (!url) return;
  URL.revokeObjectURL(url);
  photoUrls.delete(photo);
}

export function previewOf(frame) {
  return {
    // Uploaded photos use the exact original bytes. Canvas captures retain the
    // existing camera/report behavior; they never become an uploaded preview.
    src: photoUrls.get(frame) ?? frame.toDataURL("image/jpeg", 0.92),
    width: frame.width,
    height: frame.height,
  };
}
