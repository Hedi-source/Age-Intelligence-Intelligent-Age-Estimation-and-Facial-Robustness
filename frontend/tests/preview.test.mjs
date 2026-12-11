import test from "node:test";
import assert from "node:assert/strict";
import { readPhoto, previewOf, releasePhoto } from "../app/prediction/frames.js";

test("uploaded preview uses original blob without canvas or recompression; release is idempotent", async () => {
  const saved = { Image: global.Image, document: global.document, create: URL.createObjectURL, revoke: URL.revokeObjectURL };
  const file = new Blob(["original bytes"]); const revoked = [];
  try {
    global.Image = class { naturalWidth = 3000; naturalHeight = 2000; async decode() {} };
    global.document = { createElement() { throw new Error("Uploaded preview must not create a canvas"); } };
    URL.createObjectURL = blob => { assert.equal(blob, file); return "blob:original"; };
    URL.revokeObjectURL = url => revoked.push(url);
    const photo = await readPhoto(file);
    assert.deepEqual(previewOf(photo), { src: "blob:original", width: 3000, height: 2000 });
    assert.deepEqual(revoked, []);
    releasePhoto(photo); releasePhoto(photo); releasePhoto(null);
    assert.deepEqual(revoked, ["blob:original"]);
  } finally {
    global.Image = saved.Image; global.document = saved.document;
    URL.createObjectURL = saved.create; URL.revokeObjectURL = saved.revoke;
  }
});

test("upload byte/pixel limits and decode failures release resources", async () => {
  const saved = { Image: global.Image, create: URL.createObjectURL, revoke: URL.revokeObjectURL };
  const revoked = []; let created = 0;
  try {
    URL.createObjectURL = () => `blob:${++created}`; URL.revokeObjectURL = url => revoked.push(url);
    await assert.rejects(readPhoto({ size: 8 * 1024 * 1024 + 1 }), /8 MiB/);
    assert.equal(created, 0);
    global.Image = class { naturalWidth = 5000; naturalHeight = 4000; async decode() {} };
    await assert.rejects(readPhoto({ size: 1 }), /16 million pixels/);
    global.Image = class { async decode() { throw new Error("decode failed"); } };
    await assert.rejects(readPhoto({ size: 1 }), /decode failed/);
    assert.deepEqual(revoked, ["blob:1", "blob:2"]);
  } finally {
    global.Image = saved.Image; URL.createObjectURL = saved.create; URL.revokeObjectURL = saved.revoke;
  }
});

test("camera/canvas preview encoding remains unchanged", () => {
  const frame = { width: 640, height: 480, toDataURL(type, quality) {
    assert.equal(type, "image/jpeg"); assert.equal(quality, .92); return "data:camera";
  } };
  assert.deepEqual(previewOf(frame), { src: "data:camera", width: 640, height: 480 });
});
