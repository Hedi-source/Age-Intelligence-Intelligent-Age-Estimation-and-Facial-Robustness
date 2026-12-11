
const LIMIT = 8 * 1024 * 1024 + 65536;
function error(detail, status) {
  return Response.json({ detail }, { status, headers: { "Cache-Control": "no-store" } });
}

export async function forwardPrediction(request, endpoint) {
  const type = request.headers.get("content-type") || "";
  if (!type.startsWith("multipart/form-data;")) return error("Send one image file.", 400);
  if (Number(request.headers.get("content-length")) > LIMIT) return error("Image exceeds 8 MiB.", 413);
  if (!request.body) return error("Image is empty.", 400);
  const reader = request.body.getReader();
  const chunks = [];
  let size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > LIMIT) {
        await reader.cancel();
        return error("Image exceeds 8 MiB.", 413);
      }
      chunks.push(value);
    }
    const backend = process.env.AGELENS_BACKEND_URL || "http://127.0.0.1:8000";
    const response = await fetch(new URL(endpoint, backend), {
      method: "POST", headers: { "Content-Type": type }, body: Buffer.concat(chunks),
      cache: "no-store", signal: AbortSignal.any([request.signal, AbortSignal.timeout(55000)]),
    });
    const data = await response.json();
    return Response.json(data, { status: response.status, headers: { "Cache-Control": "no-store" } });
  } catch {
    return error("The age service is unavailable. Start the Python backend and try again.", 502);
  } finally {
    reader.releaseLock();
  }
}
