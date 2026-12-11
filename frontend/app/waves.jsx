"use client";

import { useEffect, useRef } from "react";
import { usePathname } from "next/navigation";

function drawRibbon(ctx, length, depth, time, layer, palette) {
  const edge = new Path2D();
  const phase = time * 0.24 + layer * 0.52;

  for (let step = 0; step <= 80; step += 1) {
    const progress = step / 80;
    const taper = Math.pow(1 - progress, 1.7);
    const swell = 0.65
      + 0.22 * Math.sin(progress * Math.PI * 2.4 - phase)
      + 0.09 * Math.sin(progress * Math.PI * 4.2 + time * 0.16 + layer * 0.35);
    const x = progress * length;
    const y = -depth * taper * swell * (1 - layer * 0.12);
    if (step === 0) edge.moveTo(x, y);
    else edge.lineTo(x, y);
  }

  const body = new Path2D(edge);
  body.lineTo(length, 16);
  body.lineTo(0, 16);
  body.closePath();

  const fill = ctx.createLinearGradient(0, -depth, length * 0.72, 12);
  fill.addColorStop(0, "transparent");
  fill.addColorStop(0.25, palette.slate);
  fill.addColorStop(1, "transparent");
  ctx.globalAlpha = 0.12;
  ctx.fillStyle = fill;
  ctx.fill(body);

  const light = ctx.createLinearGradient(0, 0, length, 0);
  light.addColorStop(0, palette.umber);
  light.addColorStop(0.18, palette.sand);
  light.addColorStop(1, "transparent");
  ctx.globalAlpha = 0.68;
  ctx.strokeStyle = light;
  ctx.lineWidth = 1.4;
  ctx.stroke(edge);
}

function drawWaves(ctx, width, height, time, palette, home) {
  ctx.clearRect(0, 0, width, height);
  const depth = Math.min(height * 0.2, 180);
  const top = {
    x: width, y: 0, flipX: -1, flipY: -1, phase: 5,
    length: home ? width : width * 0.62,
    depth: home ? height * 0.92 : Math.min(height * 0.24, width * 0.19, 215),
    lines: home ? 3 : 9,
  };
  const corners = [top];
  if (!home) {
    corners.push(
      { x: 0, y: height, flipX: 1, flipY: 1, length: width * 0.47, depth, phase: 0, lines: 5 },
      { x: width, y: height, flipX: -1, flipY: 1, length: width * 0.29, depth: depth * 0.65, phase: 10, lines: 5 },
    );
  }

  for (const corner of corners) {
    ctx.save();
    ctx.translate(corner.x, corner.y);
    ctx.scale(corner.flipX, corner.flipY);
    for (let line = 0; line < corner.lines; line += 1) {
      const layer = (corner === top ? 6 : 4) * line / (corner.lines - 1);
      drawRibbon(ctx, corner.length, corner.depth, time + corner.phase, layer, palette);
    }
    ctx.restore();
  }
}

export function Waves() {
  const pathname = usePathname();
  return pathname === "/" ? null : <WaveCanvas />;
}

export function WaveCanvas({ home = false }) {
  const canvas = useRef(null);

  useEffect(() => {
    const element = canvas.current;
    const context = element.getContext("2d");
    if (!context) return;
    const theme = getComputedStyle(element);
    const palette = {
      slate: theme.getPropertyValue("--slate").trim(),
      umber: theme.getPropertyValue("--umber").trim(),
      sand: theme.getPropertyValue("--sand").trim(),
    };
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let width = 0;
    let height = 0;
    let frame;
    let lastDraw;
    let elapsed = 0;

    function animate(now) {
      if (lastDraw === undefined) lastDraw = now;
      if (now - lastDraw >= 1000 / 30) {
        elapsed += Math.min(now - lastDraw, 100) / 1000;
        drawWaves(context, width, height, elapsed, palette, home);
        lastDraw = now;
      }
      frame = requestAnimationFrame(animate);
    }

    function updateAnimation() {
      cancelAnimationFrame(frame);
      lastDraw = undefined;
      drawWaves(context, width, height, elapsed, palette, home);
      if (!motion.matches && !document.hidden) frame = requestAnimationFrame(animate);
    }

    function resize() {
      const ratio = Math.min(window.devicePixelRatio, 2);
      width = element.clientWidth;
      height = element.clientHeight;
      element.width = Math.round(width * ratio);
      element.height = Math.round(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      updateAnimation();
    }

    const observer = new ResizeObserver(resize);
    observer.observe(element);
    motion.addEventListener("change", updateAnimation);
    document.addEventListener("visibilitychange", updateAnimation);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      motion.removeEventListener("change", updateAnimation);
      document.removeEventListener("visibilitychange", updateAnimation);
    };
  }, [home]);

  return <canvas ref={canvas} className={home ? "waves home-top-waves" : "waves"} aria-hidden="true" />;
}
