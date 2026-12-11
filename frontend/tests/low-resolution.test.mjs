import test from "node:test";
import assert from "node:assert/strict";
import { isEnlargedLowResolution } from "../app/prediction/low-resolution.js";

test("notice requires a decoded long edge below 640 and both axes enlarged at least 125%", () => {
  assert.equal(isEnlargedLowResolution(320, 224, 560, 392), true);
  assert.equal(isEnlargedLowResolution(320, 224, 400, 280), true);
  assert.equal(isEnlargedLowResolution(320, 224, 399, 279.3), false);
  assert.equal(isEnlargedLowResolution(320, 224, 320, 224), false);
  assert.equal(isEnlargedLowResolution(320, 224, 280, 196), false);
  assert.equal(isEnlargedLowResolution(640, 480, 1280, 960), false);
  assert.equal(isEnlargedLowResolution(3000, 2000, 600, 400), false);
  assert.equal(isEnlargedLowResolution(224, 320, 280, 400), true);
  assert.equal(isEnlargedLowResolution(320, 224, 560, 224), false);
});

test("invalid and unloaded measurements cannot show a notice", () => {
  for (const bad of [0, -1, NaN, Infinity, undefined]) {
    assert.equal(isEnlargedLowResolution(bad, 224, 560, 392), false);
    assert.equal(isEnlargedLowResolution(320, 224, bad, 392), false);
  }
});
