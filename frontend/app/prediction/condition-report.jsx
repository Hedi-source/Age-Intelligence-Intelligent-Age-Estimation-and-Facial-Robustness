import { useEffect, useRef, useState } from "react";
import { ScanLine, X } from "lucide-react";
import { estimateAge } from "./age-estimation";
import { groupForAge, groupForResult } from "./age-groups";
import { createFrame } from "./frames";

function dimImage(source) {
  const frame = createFrame(source, source.width, source.height);
  const context = frame.getContext("2d");
  context.fillStyle = "rgba(0, 0, 0, .55)";
  context.fillRect(0, 0, frame.width, frame.height);
  return frame;
}

function reduceDetail(source) {
  const small = createFrame(source, source.width, source.height, false, Math.max(source.width, source.height) / 4);
  return createFrame(small, source.width, source.height);
}

const conditions = [
  { name: "Low light", detail: "45% brightness", apply: dimImage },
  { name: "Lower resolution", detail: "¼ width and height, then enlarged", apply: reduceDetail },
];

function summaryRow(name, detail, frame, result, issue) {
  const thumb = createFrame(frame, frame.width, frame.height, false, 160);
  return { name, detail, image: thumb.toDataURL("image/jpeg", .85), result, issue };
}

function sameRegion(a, b) {
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
  const intersection = Math.max(0, width) * Math.max(0, height);
  return intersection >= .25 * (a.width * a.height + b.width * b.height - intersection);
}

function ConditionSample({ row, baseline, knownAge }) {
  const { name, detail, image, result, issue } = row;
  const delta = result && baseline ? Number((result.age - baseline.age).toFixed(1)) : null;
  const group = groupForResult(result);
  return (
    <li className="condition-sample">
      <div className="condition-source">
        <img src={image} alt="" width="64" height="64" />
        <div><h3>{name}</h3><small>{detail}</small></div>
      </div>
      {result ? <>
        <p className="condition-age">{result.age} <small>years</small></p>
        <p>{group?.label}</p>
        {name !== "Original" && delta !== null && <p className="condition-delta">
          {delta === 0 ? "Same age as original" : `${delta > 0 ? "+" : "−"}${Math.abs(delta)} ${Math.abs(delta) === 1 ? "year" : "years"} vs. original`}
        </p>}
        {knownAge !== null && <p className="reference-result">
          Absolute error: {Math.abs(result.age - knownAge).toFixed(1)} yr · {group === groupForAge(knownAge) ? "Group matches" : "Group differs"}
        </p>}
      </> : <p className="condition-issue">{issue || "No face detected"}</p>}
    </li>
  );
}

export function ConditionReport({ camera, canCompare, getCapture }) {
  const [rows, setRows] = useState([]);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [reference, setReference] = useState("");
  const dialog = useRef(null);
  const version = useRef(0);
  useEffect(() => () => { version.current += 1; }, []);

  async function compare() {
    const capture = getCapture();
    if (!capture?.result || busy) return;
    const run = ++version.current;
    const original = capture.singleFrame ?? capture.result;
    setBusy(true);
    setRows([]);
    setProblem("");
    setReference("");
    try {
      setRows([summaryRow("Original", camera ? "Captured camera frame" : "Uploaded photo", capture.canvas, original)]);
      for (const condition of conditions) {
        const frame = condition.apply(capture.canvas);
        const prediction = await estimateAge(frame);
        if (run !== version.current) return;
        const changed = prediction && !sameRegion(prediction.box, original.box);
        const row = summaryRow(condition.name, condition.detail, frame, changed ? null : prediction,
          changed ? "Face region changed" : undefined);
        setRows((previous) => [...previous, row]);
      }
    } catch {
      if (run === version.current) setProblem("Comparison interrupted. Run the check again.");
    } finally {
      if (run === version.current) setBusy(false);
    }
  }

  const knownAge = /^\d+$/.test(reference) && Number.isSafeInteger(Number(reference)) ? Number(reference) : null;
  const report = (
    <>
      <div className="condition-header">
        <div>
          <h2 id="conditions-title">Image condition check</h2>
          <p>{camera ? "Compare one camera frame" : "Compare your photo"} under artificial dimming and reduced detail. This is an illustration, not a benchmark or a calibrated robustness guarantee.</p>
        </div>
        <button type="button" className="button button-secondary" onClick={compare} disabled={!canCompare || busy}>
          <ScanLine aria-hidden="true" /> {busy ? "Comparing…" : rows.length && camera ? "Check latest frame" : "Compare conditions"}
        </button>
      </div>
      <form method="dialog">
        <button className="condition-close" aria-label="Close comparison" autoFocus><X aria-hidden="true" /></button>
      </form>
      {rows.length > 0 && <>
        {camera && <p className="snapshot-note">These readings use one captured frame. The live result above is also a single frame.</p>}
        <ul className="condition-samples" aria-label="Estimates by image condition" aria-busy={busy}>
          {rows.map((row) => <ConditionSample key={row.name} row={row} baseline={rows[0].result} knownAge={knownAge} />)}
        </ul>
        <label className="reference-age">
          <span>Known age <small>(optional)</small></span>
          <input type="number" min="0" step="1" inputMode="numeric" value={reference}
            aria-describedby="reference-hint" onChange={(event) => setReference(event.target.value)} />
          <small id="reference-hint">Enter the age at capture to see the error in years and check the predicted group.</small>
        </label>
        {reference && knownAge === null && <small role="status">Enter the age in whole years, starting at zero.</small>}
      </>}
      {problem && <p role="alert" className="condition-issue">{problem}</p>}
    </>
  );

  return (
    <>
      <button type="button" className="button button-secondary" aria-haspopup="dialog" disabled={!canCompare}
        onClick={() => { dialog.current.showModal(); void compare(); }}>
        <ScanLine aria-hidden="true" /> Compare Conditions
      </button>
      <dialog ref={dialog} className="condition-report condition-dialog" aria-labelledby="conditions-title">
        {report}
      </dialog>
    </>
  );
}
