import test from "node:test";
import assert from "node:assert/strict";
import { scientificIntervals, displayAge, displayBounds, scientificInterpretation } from "../app/prediction/scientific-details.js";
import { estimateAge } from "../app/prediction/age-estimation.js";

test("completed-year display preserves native prediction and band boundaries", () => {
  const result = {age: 13, raw: {age_years: 12.999}, group: "0-12"};
  assert.equal(displayAge({age: 5.4}), 5);
  assert.equal(displayAge(result), 12);
  assert.equal(result.raw.age_years, 12.999);
  assert.equal(result.group, "0-12");
  assert.equal(displayAge(null), "—");
});

test("both scientific levels preserved and display bounds only round outward", () => {
  const intervals = scientificIntervals({ scientific_intervals: {
    "80": { target_coverage: .8, bounds_years: [1.234, 21.567], width_years: 20.333, empty: false },
    "90": { target_coverage: .9, bounds_years: [0, 25], width_years: 25, empty: false },
  }});
  assert.deepEqual(intervals.map(i => i.level), ["80", "90"]);
  assert.equal(displayBounds(intervals[0].bounds), "1.2–21.6");
  assert.equal(intervals[0].width, 20.333);
  assert.match(scientificInterpretation, /not personal confidence/);
  assert.throws(() => scientificIntervals({scientific_intervals: {}}), /invalid/);
});

test("MiVOLO adapter retains group, multiface notice, empty scientific interval and original bytes", async () => {
  const original = global.fetch;
  try {
    global.fetch = async (_, options) => {
      assert.equal(await options.body.get("image").text(), "native-photo");
      return Response.json({status: "prediction_ready", model_id: "mivolo_v2_absolute_intervals_v1", age_years: 12.999,
        age_group: "0-12", face_count: 2, review_flags: ["multiple_faces_detected"], selected_face: {x: 1}, calibration_applied: true,
        scientific_intervals: {"80": {target_coverage:.8,bounds_years:null,width_years:0,empty:true},
                              "90": {target_coverage:.9,bounds_years:[0,24.5],width_years:24.5,empty:false}}});
    };
    const r = await estimateAge(null, new Blob(["native-photo"]));
    assert.equal(r.age,13);assert.equal(r.group,"0-12");assert.equal(r.faceCount,2);
    assert.equal(r.scientificIntervals[0].bounds,null);assert.deepEqual(r.interval,[0,24.5]);
    assert.equal(r.flags[0],"multiple_faces_detected");
  } finally {global.fetch=original;}
});
