import test from "node:test";
import assert from "node:assert/strict";
import { faceAtPoint, nextFace } from "../app/prediction/face-selection.js";
import { estimateAge } from "../app/prediction/age-estimation.js";
import { POST } from "../app/api/select-face/route.js";

const faces = [{ id: "a", box: { x: 100, y: 50, width: 200, height: 200 } },
  { id: "b", box: { x: 400, y: 100, width: 100, height: 150 } }];

test("click mapping uses image container, responsive scale and letterbox offset", () => {
  for (const scale of [1, .5, .15]) {
    const rect = { left: 80, top: 200, width: 1000 * scale, height: 600 * scale };
    assert.equal(faceAtPoint(faces, { width: 1000, height: 600 }, rect, 80 + 450 * scale, 200 + 150 * scale).id, "b");
    assert.equal(faceAtPoint(faces, { width: 1000, height: 600 }, rect, 80 + 800 * scale, 200 + 300 * scale), null);
    assert.equal(faceAtPoint(faces, { width: 1000, height: 600 }, rect, 70, 190), null);
  }
});

test("overlap prefers smaller detected region, then stable ID; keyboard wraps", () => {
  const overlap = [...faces, { id: "c", box: { x: 120, y: 70, width: 20, height: 20 } }];
  assert.equal(faceAtPoint(overlap, { width: 1000, height: 600 }, { left: 0, top: 0, width: 1000, height: 600 }, 130, 80).id, "c");
  assert.equal(nextFace(faces, "a", 1).id, "b"); assert.equal(nextFace(faces, "b", 1).id, "a");
  assert.equal(nextFace(faces, "a", -1).id, "b"); assert.equal(nextFace([], "a", 1), null);
});

test("selected-face client resends same image bytes and requires confirmed selection", async () => {
  const original = global.fetch; const blob = new Blob(["original bytes"]); const id = "a".repeat(64);
  try {
    global.fetch = async (url, options) => {
      assert.equal(url, "/api/select-face"); assert.equal(options.body.get("face_id"), id);
      assert.equal(await options.body.get("image").text(), "original bytes");
      return Response.json({ status: "prediction_ready", calibration_applied: true, age_years: 25,
        selected_face: faces[0].box, age_group: "20-39", selected_face_id: id, selection_mode: "user_selected" });
    };
    assert.equal((await estimateAge(null, blob, { faceId: id })).age, 25);
    global.fetch = async () => Response.json({ status: "prediction_ready", calibration_applied: true, age_years: 25,
      selected_face: faces[0].box, selected_face_id: "wrong", selection_mode: "largest_face_default" });
    await assert.rejects(estimateAge(null, blob, { faceId: id }), /did not confirm/);
  } finally { global.fetch = original; }
});

test("selection proxy forwards only to selected-face backend endpoint", async () => {
  const original = global.fetch;
  try {
    global.fetch = async url => { assert.equal(new URL(url).pathname, "/api/v1/select-face"); return Response.json({ ok: true }); };
    const response = await POST(new Request("http://localhost/api/select-face", { method: "POST", body: "bytes", headers: { "content-type": "multipart/form-data; boundary=x" } }));
    assert.equal(response.status, 200);
  } finally { global.fetch = original; }
});
