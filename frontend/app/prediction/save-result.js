import { groupForResult } from "./age-groups.js";
import { displayAge, displayBounds } from "./scientific-details.js";

export async function saveResult(frame, result) {
  const report = document.createElement("canvas");
  report.width = 1080;
  report.height = 720;
  const context = report.getContext("2d");
  const theme = getComputedStyle(document.documentElement);
  const canvas = theme.getPropertyValue("--canvas").trim();
  const surface = theme.getPropertyValue("--surface").trim();
  const ink = theme.getPropertyValue("--ink").trim();
  const accent = theme.getPropertyValue("--accent").trim();
  context.fillStyle = canvas;
  context.fillRect(0, 0, report.width, report.height);
  context.fillStyle = accent;
  context.fillRect(628, 165, report.width - 628 - 48, 2);

  const image = new Image();
  image.src = frame.src;
  await image.decode();
  const scale = Math.min(532 / frame.width, 480 / frame.height);
  const width = frame.width * scale;
  const height = frame.height * scale;
  context.fillStyle = surface;
  context.beginPath();
  context.roundRect(48, 166, 532, 480, 20);
  context.fill();
  context.save();
  context.clip();
  context.drawImage(image, 48 + (532 - width) / 2, 166 + (480 - height) / 2, width, height);
  if (result.box && result.faceCount > 1) {
    // Same corner-frame language as ScanFrame, on the selected source region.
    const b = result.box;
    const x = 48 + (532 - width) / 2 + Math.max(0, b.x - b.width * .13) * scale;
    const y = 166 + (480 - height) / 2 + Math.max(0, b.y - b.height * .13) * scale;
    const right = 48 + (532 - width) / 2 + Math.min(frame.width, b.x + b.width * 1.13) * scale;
    const bottom = 166 + (480 - height) / 2 + Math.min(frame.height, b.y + b.height * 1.13) * scale;
    const arm = Math.min(right - x, bottom - y) * .24;
    context.strokeStyle = ink; context.lineWidth = 2;
    context.beginPath();
    for (const [cx, cy, dx, dy] of [[x,y,1,1],[right,y,-1,1],[x,bottom,1,-1],[right,bottom,-1,-1]]) {
      context.moveTo(cx + dx * arm, cy); context.lineTo(cx, cy); context.lineTo(cx, cy + dy * arm);
    }
    context.stroke();
  }
  context.restore();

  context.fillStyle = ink;
  context.font = "bold 44px system-ui";
  context.fillText("AgeLens", 48, 97);
  const nickname = sessionStorage.getItem("agelens-nickname");
  if (nickname) {
    context.font = "24px system-ui";
    context.fillText(nickname, 50, 132, 520);
  }

  const readings = [
    { label: "Estimated Age", value: `About ${displayAge(result)} years`, size: 64 },
    { label: "Age Group", value: groupForResult(result)?.label ?? "—", size: 40 },
  ];
  const columnX = 628;
  const columnWidth = report.width - columnX - 48;
  readings.forEach(({ label, value, size }, index) => {
    const labelY = 236 + index * 146;
    context.font = "24px system-ui";
    context.fillText(label, columnX, labelY);
    context.font = `bold ${size}px system-ui`;
    context.fillText(value, columnX, labelY + 62, columnWidth);
  });

  context.font = "18px system-ui";
  context.fillText("Scientific Details · population targets", columnX, 532, columnWidth);
  context.font = "16px system-ui";
  (result.scientificIntervals ?? []).forEach((interval, index) => {
    context.fillText(`${interval.level}% target: ${displayBounds(interval.bounds)}${interval.bounds ? " years" : ""}`,
      columnX, 560 + index * 25, columnWidth);
  });
  if (result.faceCount > 1) context.fillText(result.raw?.selection_mode === "user_selected" ? "Multiple faces: user-selected face." : "Multiple faces: largest face selected.", columnX, 630, columnWidth);

  context.font = "14px system-ui";
  if (result.raw?.selection_mode === "user_selected") context.fillText("Manual face-selection coverage has not been independently evaluated.", 48, 675);
  context.fillText("Population target, not personal confidence. Dataset evidence: About. Webcam coverage unverified.", 48, 696);

  const link = document.createElement("a");
  link.download = "agelens-result.png";
  link.href = report.toDataURL("image/png");
  link.click();
}
