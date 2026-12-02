/**
 * Hero background: particles advected by the Lotka–Volterra vector field
 *   x' = a x - b x y,   y' = c x y - d y
 * integrated with RK4 (the same model as the ODE-integrators project).
 * Respects prefers-reduced-motion and pauses when off-screen.
 */
(function () {
  const canvas = document.getElementById('hero-field');
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext('2d');
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)');

  const a = 1.0, b = 0.6, c = 0.5, d = 0.9;           // equilibrium at (d/c, a/b) = (1.8, 1.67)
  const XMAX = 5, YMAX = 4.2, H = 0.012;
  const f = (x, y) => [a * x - b * x * y, c * x * y - d * y];

  let w = 0, h = 0, dpr = 1, particles = [], running = false, raf = 0;

  function spawn() {
    return { x: 0.2 + Math.random() * (XMAX - 0.4), y: 0.2 + Math.random() * (YMAX - 0.4), age: Math.random() * 400 };
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r = canvas.getBoundingClientRect();
    w = r.width; h = r.height;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = Math.round(Math.min(420, (w * h) / 1600));
    particles = Array.from({ length: n }, spawn);
    ctx.clearRect(0, 0, w, h);
  }

  const toPx = (x, y) => [(x / XMAX) * w, h - (y / YMAX) * h];

  function accent() {
    return getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#1f5f8b';
  }

  function step() {
    const dark = document.documentElement.dataset.theme === 'dark';
    // Fade previous frame to leave short trails.
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillStyle = 'rgba(0,0,0,0.06)';
    ctx.fillRect(0, 0, w, h);
    ctx.globalCompositeOperation = 'source-over';
    ctx.strokeStyle = accent();
    ctx.globalAlpha = dark ? 0.55 : 0.45;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (const p of particles) {
      const [k1x, k1y] = f(p.x, p.y);
      const [k2x, k2y] = f(p.x + H / 2 * k1x, p.y + H / 2 * k1y);
      const [k3x, k3y] = f(p.x + H / 2 * k2x, p.y + H / 2 * k2y);
      const [k4x, k4y] = f(p.x + H * k3x, p.y + H * k3y);
      const nx = p.x + H / 6 * (k1x + 2 * k2x + 2 * k3x + k4x);
      const ny = p.y + H / 6 * (k1y + 2 * k2y + 2 * k3y + k4y);
      const [x0, y0] = toPx(p.x, p.y);
      const [x1, y1] = toPx(nx, ny);
      ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
      p.x = nx; p.y = ny; p.age += 1;
      if (p.age > 600 || nx < 0 || ny < 0 || nx > XMAX * 1.3 || ny > YMAX * 1.3) Object.assign(p, spawn(), { age: 0 });
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
    if (running) raf = requestAnimationFrame(step);
  }

  function drawStatic() {
    // One-off phase portrait for reduced-motion users.
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = accent(); ctx.globalAlpha = 0.35; ctx.lineWidth = 1;
    for (let k = 1; k <= 6; k++) {
      let x = 1.8, y = 1.67 + k * 0.32;
      ctx.beginPath(); ctx.moveTo(...toPx(x, y));
      for (let i = 0; i < 1400; i++) {
        const [k1x, k1y] = f(x, y);
        const [k2x, k2y] = f(x + H / 2 * k1x, y + H / 2 * k1y);
        const [k3x, k3y] = f(x + H / 2 * k2x, y + H / 2 * k2y);
        const [k4x, k4y] = f(x + H * k3x, y + H * k3y);
        x += H / 6 * (k1x + 2 * k2x + 2 * k3x + k4x);
        y += H / 6 * (k1y + 2 * k2y + 2 * k3y + k4y);
        ctx.lineTo(...toPx(x, y));
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function start() {
    if (reduce.matches) { running = false; cancelAnimationFrame(raf); drawStatic(); return; }
    if (!running) { running = true; raf = requestAnimationFrame(step); }
  }
  function stop() { running = false; cancelAnimationFrame(raf); }

  resize();
  new IntersectionObserver(([e]) => (e.isIntersecting ? start() : stop())).observe(canvas);
  window.addEventListener('resize', () => { resize(); if (reduce.matches) drawStatic(); });
  reduce.addEventListener('change', () => { stop(); start(); });
  new MutationObserver(() => { if (reduce.matches) drawStatic(); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
})();
