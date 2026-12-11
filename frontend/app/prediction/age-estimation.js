import { scientificIntervals } from "./scientific-details.js";
// Original bytes are forwarded to the explicitly selected calibrated Python backend.
export async function estimateAge(image, originalFile, { faceId, signal } = {}) {
  const blob = originalFile ?? await new Promise((resolve, reject) =>
    image.toBlob(value => value ? resolve(value) : reject(new Error("Image encoding failed.")), "image/png"));
  const form = new FormData();
  form.append("image", blob, originalFile?.name ?? "frame.png");
  if (faceId) form.append("face_id", faceId);
  const response = await fetch(faceId ? "/api/select-face" : "/api/predict", { method: "POST", body: form,
    signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(60000)]) : AbortSignal.timeout(60000) });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Prediction service unavailable.");
  if (data.status === "no_face_detected") return null;
  if (data.status !== "prediction_ready" || !data.calibration_applied) throw new Error("Calibrated prediction unavailable.");
  if (!Number.isFinite(data.age_years) || !data.selected_face) throw new Error("Invalid age prediction.");
  if (faceId && (data.selected_face_id !== faceId || data.selection_mode !== "user_selected")) throw new Error("The service did not confirm the selected face.");
  if (image && data.image && (data.image.width !== image.width || data.image.height !== image.height)) throw new Error("Image orientation does not match the analyzed photo. Try another image.");
  const intervals = scientificIntervals(data);
  const ninety = intervals.find(interval => interval.level === "90");
  return { age: Number(data.age_years.toFixed(1)), group: data.age_group,
    interval: ninety?.bounds ?? null, intervalWidth: ninety?.width ?? null, scientificIntervals: intervals,
    modelId: data.model_id ?? "coral_seed43_backup",
    flags: data.review_flags, uncertainty: data.uncertainty,
    box: data.selected_face, faceCount: data.face_count,
    detectorScore: data.selected_face.detector_score, raw: data };
}
