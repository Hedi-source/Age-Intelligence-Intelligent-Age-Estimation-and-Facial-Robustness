export const ageGroups = [
  { id: "0-12", label: "Children", min: 0, max: 12 },
  { id: "13-19", label: "Adolescents", min: 13, max: 19 },
  { id: "20-39", label: "Young adults", min: 20, max: 39 },
  { id: "40-59", label: "Middle-aged adults", min: 40, max: 59 },
  { id: "60+", label: "Older adults", min: 60, max: 120 },
];
export function groupForAge(age) {
  if (!Number.isFinite(age) || age < 0 || age > 120) return null;
  return ageGroups.find(({ min, max }) => age >= min && age < max + 1) ?? null;
}
export function groupForResult(result) {
  return ageGroups.find(group => group.id === result?.group) ?? null;
}
