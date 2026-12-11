import { Activity, CalendarDays, ChartNoAxesColumn, ChevronDown, CircleCheck, Info, ShieldCheck, TriangleAlert } from "lucide-react";
import { ageGroups, groupForResult } from "./age-groups";
import { displayAge, displayBounds, scientificInterpretation } from "./scientific-details";

function ResultCard({ icon: Icon, tone, label, children }) {
  return (
    <div className={`result-card ${tone}`}>
      <span className="metric-icon" aria-hidden="true"><Icon /></span>
      <div className="result-copy"><span>{label}</span>{children}</div>
    </div>
  );
}

export function ResultNotice({ result, status, camera }) {
  const notice = result
    ? camera ? "Live detection is running." : "Your photo has been analyzed."
    : status;
  const NoticeIcon = result ? CircleCheck : Activity;
  return (
    <p className={`result-notice ${result ? "" : "waiting"}`} role="status">
      <NoticeIcon aria-hidden="true" />
      {notice}
    </p>
  );
}

export function ResultDetails({ result, error, scanning, camera }) {
  const ageGroup = groupForResult(result);
  const canSelect = !camera && result?.raw?.detected_faces?.length > 1;
  const hasWarning = Boolean(error || result?.faceCount > 1 || result?.flags?.includes("point_outside_intended_age_domain"));
  const note = error ? "Check the message under the preview." : result
    ? result.faceCount > 1 ? camera ? "Multiple faces found. The largest face was used. Use Photo Detection for manual selection." : result.raw?.selection_mode === "user_selected" ? "Showing the selected face. Click another face in the photo to switch." : canSelect ? "Multiple faces found. The largest face was used. Click another face in the photo to switch." : "Multiple faces found. The largest face was used."
      : result.flags?.includes("point_outside_intended_age_domain") ? "Estimate is outside the intended age range; no age group is assigned."
      : "Approximate age estimate. See Scientific Details for uncertainty and limitations."
    : scanning ? "Looking for a face…" : "Keep one face in view.";


  return (
    <div className="result-details" data-multiple-faces={result?.faceCount > 1 ? "" : undefined}>
      <ResultCard icon={CalendarDays} tone="age" label="Estimated Age">
        <strong className="result-reading">{result && <small>About </small>}{displayAge(result)}<small> years</small></strong>
        {camera && result && <small className="reading-detail">Single frame · camera conditions are not independently calibrated.</small>}
      </ResultCard>
      <ResultCard icon={ChartNoAxesColumn} tone="group" label="Age Group">
        <strong>{ageGroup?.label ?? "—"}</strong>
        {ageGroup && <small className="age-range">
          {Number.isFinite(ageGroup.max) ? `${ageGroup.min}–${ageGroup.max}` : `${ageGroup.min}+`} years
        </small>}
        <div className="age-group-scale" aria-hidden="true">
          {ageGroups.map((group) => (
            <span
              key={group.min}
              data-filled={ageGroup && group.min <= ageGroup.min ? "" : undefined}
              className={group === ageGroup ? "selected" : undefined}
            />
          ))}
        </div>
      </ResultCard>
      <div className="result-card scientific">
        <details>
          <summary><ShieldCheck aria-hidden="true" /><span>Scientific Details<small className="scientific-hint">Open to view age intervals and limitations</small></span><ChevronDown className="scientific-chevron" aria-hidden="true" /></summary>
          <p className="reading-detail">{scientificInterpretation}</p>
          {result?.scientificIntervals?.map(interval => <div key={interval.level} className="scientific-interval">
            <span>{interval.level}% population target{interval.legacy ? " · seed43 backup" : ""}</span>
            <strong>{displayBounds(interval.bounds)}{interval.bounds ? " years" : ""}</strong>
            <small className="reading-detail">Full-precision width: {Number.isFinite(interval.width) ? interval.width.toFixed(2) + " years" : "Unavailable"}. Display bounds round outward.</small>
          </div>)}
          {!result && <p className="reading-detail">Analyze a photo to inspect scientific intervals.</p>}
          <p className="reading-detail">The main age is shown in completed years; calculations and age groups use the unrounded estimate. Camera conditions and individual age groups are not separately calibrated.</p>
          {result?.modelId?.startsWith("mivolo") && <p className="reading-detail">MiVOLO v2 · noncommercial weights (CC BY-NC 4.0). Pretraining overlap is unknown.</p>}
          {result?.raw?.selection_mode === "user_selected" && <p className="reading-detail">Intervals use the fixed calibration fitted with the largest-face policy. Coverage for manually selected faces has not been independently evaluated.</p>}
        </details>
      </div>
      <ResultCard icon={hasWarning ? TriangleAlert : Info} tone={hasWarning ? "note warning" : "note"} label={hasWarning ? "Attention" : "About this estimate"}>
        <strong>{note}</strong>
      </ResultCard>
    </div>
  );
}
