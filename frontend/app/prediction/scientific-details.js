export const scientificInterpretation = "Target coverage across comparable people, not personal confidence. Dataset-level observations are reported in About; coverage on arbitrary uploads and webcam conditions is not established.";

// Completed-year presentation only. Never change the native point, band, intervals or metrics.
export function displayAge(result) {
  const age = result?.raw?.age_years ?? result?.age;
  return Number.isFinite(age) ? Math.floor(age) : "—";
}

export function scientificIntervals(data) {
  if (data.scientific_intervals) {
    return ["80", "90"].map(level => {
      const interval = data.scientific_intervals[level];
      if (!interval || interval.target_coverage !== Number(level) / 100 ||
          !Number.isFinite(interval.width_years) || interval.width_years < 0 ||
          (!interval.empty && (!Array.isArray(interval.bounds_years) || interval.bounds_years.length !== 2 ||
            !interval.bounds_years.every(Number.isFinite) || interval.bounds_years[0] > interval.bounds_years[1]))) {
        throw new Error("Scientific interval unavailable or invalid.");
      }
      return { level, bounds: interval.empty ? null : interval.bounds_years, width: interval.width_years, empty: interval.empty };
    });
  }
  // The explicitly launched seed43 backup exposes its pre-existing 90% interval only.
  return [{ level: "90", bounds: data.calibrated_interval_years ?? null,
    width: data.interval_width_years ?? null, empty: data.interval_empty ?? false, legacy: true }];
}

export function displayBounds(bounds) {
  return bounds ? `${(Math.floor(bounds[0] * 10) / 10).toFixed(1)}–${(Math.ceil(bounds[1] * 10) / 10).toFixed(1)}` : "Unavailable";
}
