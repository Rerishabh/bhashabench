import React from "react";

const GRID_SPACING = 28;
const INFLUENCE_RADIUS = 160;
const BASE_RADIUS = 1.15;
const MAX_BAR_HALF_HEIGHT = 11;

export default function WaveformBackground({ theme }) {
  const canvasRef = React.useRef(null);
  const themeRef = React.useRef(theme);
  const pointerRef = React.useRef({
    x: -9999,
    y: -9999,
    smoothX: -9999,
    smoothY: -9999,
    active: false,
    strength: 0,
  });
  const redrawTriggerRef = React.useRef(null);

  React.useEffect(() => {
    themeRef.current = theme;
    if (redrawTriggerRef.current) {
      redrawTriggerRef.current();
    }
  }, [theme]);

  React.useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let reducedMotion = motionQuery.matches;
    let rafId = null;
    let width = window.innerWidth;
    let height = window.innerHeight;
    let phase = 0;

    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const draw = () => {
      const p = pointerRef.current;
      const isLight = themeRef.current === "light";
      const accentRgb = isLight ? "200, 138, 43" : "230, 184, 92";
      const restAlpha = isLight ? 0.16 : 0.13;

      if (!reducedMotion) {
        const targetStrength = p.active ? 1 : 0;
        p.strength += (targetStrength - p.strength) * 0.12;
        if (p.active) {
          if (p.smoothX < -1000) {
            p.smoothX = p.x;
            p.smoothY = p.y;
          } else {
            p.smoothX += (p.x - p.smoothX) * 0.18;
            p.smoothY += (p.y - p.smoothY) * 0.18;
          }
          phase += 0.045;
        } else if (p.strength < 0.005) {
          p.strength = 0;
        }
      } else {
        p.strength = 0;
      }

      ctx.clearRect(0, 0, width, height);

      const cols = Math.ceil(width / GRID_SPACING) + 1;
      const rows = Math.ceil(height / GRID_SPACING) + 1;
      const offsetX = (width % GRID_SPACING) / 2;
      const offsetY = (height % GRID_SPACING) / 2;

      for (let c = 0; c < cols; c += 1) {
        const x = offsetX + c * GRID_SPACING;
        const waveMod = 0.72 + 0.28 * Math.sin(c * 0.55 + phase);

        for (let r = 0; r < rows; r += 1) {
          const y = offsetY + r * GRID_SPACING;
          let factor = 0;

          if (p.strength > 0.005) {
            const dx = x - p.smoothX;
            const dy = y - p.smoothY;
            const dist = Math.hypot(dx, dy);
            if (dist < INFLUENCE_RADIUS) {
              const t = 1 - dist / INFLUENCE_RADIUS;
              const rowMod = 0.8 + 0.2 * Math.cos(r * 0.45 - phase * 0.8);
              factor = t * t * (3 - 2 * t) * p.strength * waveMod * rowMod;
            }
          }

          const alpha = restAlpha + factor * (isLight ? 0.52 : 0.58);
          ctx.fillStyle = `rgba(${accentRgb}, ${alpha.toFixed(3)})`;

          if (factor <= 0.02) {
            ctx.beginPath();
            ctx.arc(x, y, BASE_RADIUS, 0, Math.PI * 2);
            ctx.fill();
          } else {
            const halfH = BASE_RADIUS + factor * MAX_BAR_HALF_HEIGHT;
            const barW = BASE_RADIUS * 2 + factor * 0.9;
            const barX = x - barW / 2;
            const barY = y - halfH;
            const barH = halfH * 2;
            const radius = barW / 2;
            ctx.beginPath();
            ctx.roundRect(barX, barY, barW, barH, radius);
            ctx.fill();
          }
        }
      }

      const settled = !p.active && p.strength === 0;
      if (!reducedMotion && !settled) {
        rafId = window.requestAnimationFrame(draw);
      } else {
        rafId = null;
      }
    };

    const scheduleDraw = () => {
      if (rafId === null) {
        rafId = window.requestAnimationFrame(draw);
      }
    };
    redrawTriggerRef.current = scheduleDraw;

    const handleMouseMove = (e) => {
      pointerRef.current.x = e.clientX;
      pointerRef.current.y = e.clientY;
      pointerRef.current.active = true;
      if (!reducedMotion) scheduleDraw();
    };

    const handleMouseLeave = () => {
      pointerRef.current.active = false;
      if (!reducedMotion) scheduleDraw();
    };

    const handleResize = () => {
      resize();
      draw();
    };

    const handleMotionChange = (e) => {
      reducedMotion = e.matches;
      if (reducedMotion && rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      draw();
    };

    resize();
    draw();

    window.addEventListener("mousemove", handleMouseMove, { passive: true });
    document.addEventListener("mouseleave", handleMouseLeave);
    window.addEventListener("blur", handleMouseLeave);
    window.addEventListener("resize", handleResize);
    motionQuery.addEventListener("change", handleMotionChange);

    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      window.removeEventListener("mousemove", handleMouseMove);
      document.removeEventListener("mouseleave", handleMouseLeave);
      window.removeEventListener("blur", handleMouseLeave);
      window.removeEventListener("resize", handleResize);
      motionQuery.removeEventListener("change", handleMotionChange);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="fixed inset-0 pointer-events-none z-0"
    />
  );
}
