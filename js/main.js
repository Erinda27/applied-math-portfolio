/**
 * Entry point: loads data/content.json and renders every section.
 */
import {
  renderLinks, renderAbout, renderEducation, renderCoursework,
  renderProjects, renderTheses, renderSkills, renderJsonLd, renderHighlights,
} from './render.js';

function bindText(data) {
  const p = data.person;
  const initials = p.name.split(/\s+/).map((w) => w[0]).join('').slice(0, 2);
  const values = { name: p.name, title: p.title, summary: p.summary, initials };
  document.querySelectorAll('[data-bind]').forEach((node) => {
    const v = values[node.dataset.bind];
    if (v) node.textContent = v;
  });
  const updated = document.getElementById('last-updated');
  const date = data.meta?.lastUpdated || document.lastModified;
  updated.dateTime = data.meta?.lastUpdated || '';
  updated.textContent = new Date(date).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });
}

/** Render inline LaTeX ($...$) once KaTeX's deferred scripts have loaded. */
function renderMath() {
  const run = () => {
    if (typeof window.renderMathInElement !== 'function') return;
    document.querySelectorAll('.math').forEach((node) =>
      window.renderMathInElement(node, {
        delimiters: [{ left: '$', right: '$', display: false }],
        throwOnError: false,
      }),
    );
  };
  if (document.readyState === 'complete') run();
  else window.addEventListener('load', run, { once: true });
}

/** Fade sections in as they scroll into view (skipped for reduced motion). */
function revealOnScroll() {
  if (!('IntersectionObserver' in window)) return;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  document.documentElement.classList.add('js-reveal');
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in-view'); io.unobserve(e.target); } });
  }, { rootMargin: '0px 0px -8% 0px' });
  document.querySelectorAll('.section').forEach((s) => io.observe(s));
}

async function init() {
  try {
    const res = await fetch('data/content.json', { cache: 'no-cache' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    bindText(data);
    renderHighlights(data.highlights);
    renderLinks('hero-links', data.person);
    renderLinks('contact-links', data.person);
    renderAbout(data.about);
    renderEducation(data.education);
    renderCoursework(data.coursework);
    renderProjects(data.projects);
    renderTheses(data.theses);
    renderSkills(data.skills, data.spokenLanguages);
    renderJsonLd(data);
    renderMath();
    revealOnScroll();
  } catch (err) {
    const box = document.getElementById('load-error');
    box.textContent = 'Sorry — the portfolio content could not be loaded. Please refresh the page. '
      + '(If you opened this file directly, run a local server: python3 -m http.server)';
    box.hidden = false;
    console.warn('content.json failed to load:', err);
  }
}

init();
