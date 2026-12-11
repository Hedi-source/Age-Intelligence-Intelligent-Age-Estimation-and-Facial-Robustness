let pendingPhoto;

export function storePhoto(photo) {
  pendingPhoto = photo;
}

export function takePhoto() {
  const photo = pendingPhoto;
  pendingPhoto = undefined;
  return photo;
}
