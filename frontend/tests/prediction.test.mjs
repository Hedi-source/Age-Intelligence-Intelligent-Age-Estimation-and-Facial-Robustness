import test from "node:test";
import assert from "node:assert/strict";
import { groupForAge, groupForResult } from "../app/prediction/age-groups.js";
import { estimateAge } from "../app/prediction/age-estimation.js";
import { POST } from "../app/api/predict/route.js";

test("uses backend group even when expected age belongs to another band", () => {
  assert.equal(groupForResult({ age: 39, group: "40-59" }).min, 40);
  assert.equal(groupForAge(12).id, "0-12");
  assert.equal(groupForAge(13).id, "13-19");
  assert.equal(groupForAge(120).id, "60+");
  assert.equal(groupForAge(121), null);
});

test("adapter uploads the original blob and preserves backend calibration", async () => {
  const original = global.fetch;
  try {
    const photo = new Blob(["original pixels"], { type: "image/png" });
    global.fetch = async (url, options) => {
      assert.equal(url, "/api/predict");
      assert.equal(await options.body.get("image").text(), "original pixels");
      return Response.json({ status: "prediction_ready", calibration_applied: true,
        age_years: 39.04, age_group: "40-59", calibrated_interval_years: [20, 81],
        interval_width_years: 61, selected_face: { x: 1, detector_score: .9 } });
    };
    const result = await estimateAge(null, photo);
    assert.equal(result.age, 39);
    assert.deepEqual(result.interval, [20, 81]);
    global.fetch = async () => Response.json({ status: "no_face_detected" });
    assert.equal(await estimateAge(null, photo), null);
    global.fetch = async () => Response.json({ status: "prediction_ready", calibration_applied: false });
    await assert.rejects(estimateAge(null, photo), /Calibrated/);
  } finally { global.fetch = original; }
});

test("proxy rejects oversized and nonmultipart requests before forwarding", async () => {
  assert.equal((await POST(new Request("http://localhost/api/predict", { method: "POST", body: "bad" }))).status, 400);
  const req = new Request("http://localhost/api/predict", { method: "POST", body: "x",
    headers: { "content-type": "multipart/form-data; boundary=x", "content-length": "9999999" } });
  assert.equal((await POST(req)).status, 413);
});

test("proxy forwards data and reports backend unavailability", async () => {
  const original = global.fetch;
  const request = () => new Request("http://localhost/api/predict", { method: "POST", body: "bytes",
    headers: { "content-type": "multipart/form-data; boundary=x" } });
  try {
    global.fetch = async (url, options) => {
      assert.equal(new URL(url).pathname, "/api/v1/predict");
      assert.equal(options.body.toString(), "bytes");
      return Response.json({ status: "no_face_detected" });
    };
    assert.equal((await POST(request())).status, 200);
    global.fetch = async () => { throw new Error("offline"); };
    assert.equal((await POST(request())).status, 502);
  } finally { global.fetch = original; }
});
